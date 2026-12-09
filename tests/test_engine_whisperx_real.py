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
