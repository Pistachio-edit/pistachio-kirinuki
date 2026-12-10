"""진짜 WhisperX 로 짧은 한국어 음성 → SRT (2단계 완료 조건의 자동 시험).

- Mac 음성 합성(say)으로 한국어 문장을 만들어 쓴다 (SPEC.md 7장).
- WhisperX 환경과 모델(large-v3, 한국어 정렬 모델)이 이미 받아져 있을 때만 돈다.
  자동 테스트가 수 GB 를 내려받지 않도록, 없으면 건너뛴다 (GitHub 자동 테스트에서도 건너뜀).
- 인터넷 없이(HF_HUB_OFFLINE) 돌려서, 모델을 받은 뒤에는 밖과 통신하지 않아도 됨을 함께 확인한다.
- 정확도는 따지지 않는다 (규칙 8). 한국어 글자가 나오고, 시간이 음성 길이 안에서 순서대로인지만 본다.
- 4단계: Mac 그래픽 가속 결과가 CPU 와 같은지(정확도 우선 기준), 영어 번역 자막이 만들어지는지.
"""

import platform
import re
import shutil
import subprocess
import sys

import pytest

from clipcaption.common import paths
from clipcaption.engine import audio, envs
from clipcaption.engine.cues import build_cues
from clipcaption.engine.export.srt import cues_to_srt
from clipcaption.engine.transcribe import TranscribeRequest, transcribe

HUB = paths.models_dir() / "huggingface" / "hub"
NEEDED_MODELS = ["models--Systran--faster-whisper-large-v3", "models--kresnik--wav2vec2-large-xlsr-korean"]
SENTENCE = "안녕하세요 여러분. 오늘은 새로운 게임을 처음부터 같이 해 보겠습니다."

pytestmark = [
    pytest.mark.skipif(sys.platform != "darwin" or shutil.which("say") is None, reason="Mac 음성 합성 필요"),
    pytest.mark.skipif(not envs.WHISPERX.is_installed(), reason="WhisperX 환경이 설치되지 않음"),
    pytest.mark.skipif(not all((HUB / m).is_dir() for m in NEEDED_MODELS), reason="모델을 아직 받지 않음"),
    pytest.mark.skipif(audio.find_tool("ffmpeg") is None, reason="ffmpeg 없음"),
]


def test_korean_speech_to_srt(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    speech = tmp_path / "말소리.aiff"
    subprocess.run(["say", "-v", "Yuna", "-o", str(speech), SENTENCE], check=True)
    duration = audio.probe(speech).duration

    events = []
    transcript = transcribe(TranscribeRequest(media=speech, language="ko"), on_event=events.append)

    assert events[-1] == {"event": "done"}
    assert transcript.language == "ko" and transcript.aligned
    words = [w for s in transcript.segments for w in s.words]
    assert words, "단어가 하나도 나오지 않음"
    timed = [w for w in words if w.has_time]
    assert len(timed) >= len(words) * 0.8, "대부분의 단어에 시간이 있어야 함"
    for w in timed:
        assert -0.01 <= w.start <= w.end <= duration + 0.1

    cues = build_cues(transcript)
    srt = cues_to_srt(cues)
    assert re.search(r"[가-힣]", srt), "한국어 글자가 나와야 함"
    assert cues[0].start < 1.5  # 첫 말소리 근처에서 시작
    assert cues[-1].end <= duration + 0.6
    for prev, nxt in zip(cues, cues[1:]):
        assert prev.end <= nxt.start


# ── 4단계: 이 컴퓨터의 실행 방식(Mac 그래픽카드)과 CPU 결과가 같은지, 영어 번역 ──


@pytest.fixture(scope="module")
def korean_speech(tmp_path_factory):
    path = tmp_path_factory.mktemp("real") / "말소리.aiff"
    subprocess.run(["say", "-v", "Yuna", "-o", str(path), SENTENCE], check=True)
    return path


def _words(transcript):
    return [(w.text, w.start, w.end) for s in transcript.segments for w in s.words]


@pytest.mark.skipif(platform.machine() != "arm64", reason="Apple Silicon Mac 에서만")
def test_mac_gpu_gives_same_result_as_cpu(korean_speech, monkeypatch):
    """SPEC.md 3장 정확도 우선: Mac 그래픽 가속(받아 적기·말소리 찾기)은 CPU 와 글자·시간이 같아야 쓴다"""
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    events = []
    gpu = transcribe(TranscribeRequest(media=korean_speech, language="ko"), on_event=events.append)
    cpu = transcribe(TranscribeRequest(media=korean_speech, language="ko", device="cpu"))
    assert events[0]["key"] == "mac-mps"
    assert gpu.info["devices"] == {"transcribe": "mps", "detect_speech": "mps", "align": "cpu",
                                   "compute_type": "float32"}
    assert "fallbacks" not in gpu.info  # 그래픽카드로 끝까지 했다
    assert cpu.info["devices"]["transcribe"] == "cpu"
    assert [s.text for s in gpu.segments] == [s.text for s in cpu.segments]
    assert [(s.start, s.end) for s in gpu.segments] == [(s.start, s.end) for s in cpu.segments]
    assert _words(gpu) == _words(cpu)
    assert gpu.speech == cpu.speech


def test_translate_korean_to_english(korean_speech, monkeypatch):
    """영어 번역 자막: 영어 글자, 문장 시간 (SPEC.md 4.1 번역). 번역 품질은 따지지 않는다 (규칙 8)."""
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    duration = audio.probe(korean_speech).duration
    transcript = transcribe(TranscribeRequest(media=korean_speech, language="ko", translate=True))
    assert transcript.translated and transcript.language == "en"
    assert transcript.info["source_language"] == "ko" and not transcript.aligned
    text = " ".join(s.text for s in transcript.segments)
    assert re.search(r"[A-Za-z]{3}", text) and not re.search(r"[가-힣]", text), text
    cues = build_cues(transcript)
    assert cues and cues[0].start < 1.5 and cues[-1].end <= duration + 0.6
    for prev, nxt in zip(cues, cues[1:]):
        assert prev.end <= nxt.start


@pytest.mark.skipif(not any(paths.models_dir().glob("torch/hub/checkpoints/wav2vec2_fairseq_base_ls960_asr_ls960*")),
                    reason="영어 단어 정렬 모델을 아직 받지 않음")
def test_translate_english_speech_keeps_word_timing(tmp_path, monkeypatch):
    """원래 말이 영어면 번역할 것이 없으므로 보통처럼 단어 시간을 맞춘다"""
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    speech = tmp_path / "english.aiff"
    subprocess.run(["say", "-v", "Samantha", "-o", str(speech), "Hello everyone. Today we will play a new game."],
                   check=True)
    transcript = transcribe(TranscribeRequest(media=speech, translate=True))
    assert transcript.info["source_language"] == "en" and transcript.aligned


# ── 5단계: 화자 구분 (화자 구분 모델을 받아 둔 경우만) ──

DIALOGUE = [
    "안녕하세요, 오늘 인터뷰에 나와 주셔서 감사합니다.",
    "네, 불러 주셔서 고맙습니다. 반갑습니다.",
    "요즘 어떤 게임을 제일 많이 하세요?",
    "요즘은 공포 게임을 자주 합니다. 혼자 하면 정말 무서워요.",
    "그렇군요. 다음 방송도 기대하겠습니다.",
    "네, 많이 봐 주세요. 감사합니다.",
]


def korean_voices() -> list[str]:
    """Mac 음성 합성의 한국어 목소리 이름 (유나 먼저). 영어 목소리는 한국어를 읽지 않으므로 이름으로 고르지 않는다
    (예: "Grandpa" 는 영어 목소리 — 한국어 목소리는 "Grandpa (한국어(한국))")."""
    listing = subprocess.run(["say", "-v", "?"], capture_output=True, text=True, check=True).stdout
    names = [m.group(1).strip() for m in re.finditer(r"^(.+?)\s{2,}ko_KR\b", listing, re.MULTILINE)]
    names = list(dict.fromkeys(names))
    return sorted(names, key=lambda name: name != "Yuna")


@pytest.mark.skipif(not (HUB / "models--pyannote--speaker-diarization-community-1").is_dir(),
                    reason="화자 구분 모델을 아직 받지 않음 (Hugging Face 토큰 필요)")
def test_two_speakers_are_told_apart(tmp_path, monkeypatch):
    """두 한국어 목소리가 번갈아 말하는 대화 → 화자 2명, 문장마다 화자가 맞다.
    인터넷 없이 돌려 모델을 받은 뒤에는 토큰 없이도 됨을 함께 확인한다."""
    from clipcaption.engine.options import CueOptions, RecognitionOptions

    voices = korean_voices()
    if len(voices) < 2:
        pytest.skip("한국어 목소리가 두 개 필요")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    parts = []
    for k, text in enumerate(DIALOGUE):
        part = tmp_path / f"{k}.aiff"
        subprocess.run(["say", "-v", voices[k % 2], "-o", str(part), text], check=True)
        parts.append(part)
    listing = tmp_path / "list.txt"
    listing.write_text("".join(f"file '{p}'\n" for p in parts), encoding="utf-8")
    dialogue = tmp_path / "대화.wav"
    subprocess.run([audio.find_tool("ffmpeg"), "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(listing),
                    str(dialogue)], check=True)

    transcript = transcribe(TranscribeRequest(media=dialogue, language="ko",
                                              recognition=RecognitionOptions(diarize=True)))
    assert transcript.diarized
    assert len({who for _a, _b, who in transcript.speaker_turns}) == 2
    cues = build_cues(transcript, CueOptions(speaker_labels="prefix"))
    assert {c.speaker for c in cues} == {1, 2}
    assert cues[0].text.startswith("[화자1]")

    def speaker_of(fragment):
        return next(c.speaker for c in cues if fragment in c.text.replace("\n", " "))

    assert [speaker_of(t) for t in ("인터뷰", "고맙습니다", "어떤 게임", "무서워요", "기대하겠습니다")] == [1, 2, 1, 2, 1]


# ── 6단계: 대본 참고 — 말한 대본 문장은 대본 글로, 대본 글은 그 자리 소리에 맞춘다 ──


def test_script_text_is_aligned_to_speech(tmp_path, monkeypatch):
    """대본과 조금 다르게 말하고(말끝), 대본에 없는 말(애드리브)을 더하고, 대본 한 문장은 말하지 않는다"""
    from clipcaption.engine.cues import prepared_segments
    from clipcaption.engine.options import CueOptions
    from clipcaption.engine.script import apply_script
    from clipcaption.engine.transcript import Script

    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    speech = tmp_path / "대본 말소리.aiff"
    subprocess.run(["say", "-v", "Yuna", "-o", str(speech),
                    "안녕하세요 여러분. 오늘은 새로운 게임을 처음부터 같이 해 보겠습니다. 와 진짜 대박이다 이거."],
                   check=True)
    duration = audio.probe(speech).duration
    script = Script("대본.txt", ["안녕하세요 여러분.", "오늘은 새로운 게임을 처음부터 같이 해 볼게요.", "끝까지 함께해 주세요."])

    events = []
    transcript = transcribe(TranscribeRequest(media=speech, language="ko", script=script), on_event=events.append)
    assert transcript.script.sentences == script.sentences

    result = apply_script(transcript, prepared_segments(transcript), "use")
    assert result.skipped == ["끝까지 함께해 주세요."]
    text = " ".join(s.text for s in result.segments)
    assert "해 볼게요." in text and "보겠습니다" not in text  # 대본 글
    assert "대박" not in text and result.dropped_words >= 1  # 대본에 없는 말은 넣지 않음 (기본 — 대본 글만)
    with_adlibs = apply_script(transcript, prepared_segments(transcript), "use", " ", True)
    assert "대박" in " ".join(s.text for s in with_adlibs.segments)  # '애드리브 남기기'면 받아 적은 대로
    assert result.aligned_pieces >= 1 and result.mapped_pieces == 0  # 진짜 정렬 모델로 대본 글을 맞춤
    assert "script_align" in [e.get("stage") for e in events]
    for piece in transcript.script.pieces:
        for w in piece.words:
            assert w.start is None or -0.01 <= w.start <= w.end <= duration + 0.1

    cues = build_cues(transcript, CueOptions(script_mode="use"))
    assert "볼게요" in " ".join(c.text for c in cues)
    for prev, nxt in zip(cues, cues[1:]):
        assert prev.end <= nxt.start
