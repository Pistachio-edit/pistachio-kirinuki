"""진짜 WhisperX 로 짧은 한국어 음성 → SRT (2단계 완료 조건의 자동 시험).

- Mac 음성 합성(say)으로 한국어 문장을 만들어 쓴다 (SPEC.md 7장).
- WhisperX 환경과 모델(large-v3-turbo, 한국어 정렬 모델)이 이미 받아져 있을 때만 돈다.
  자동 테스트가 수 GB 를 내려받지 않도록, 없으면 건너뛴다 (GitHub 자동 테스트에서도 건너뜀).
- 인터넷 없이(HF_HUB_OFFLINE) 돌려서, 모델을 받은 뒤에는 밖과 통신하지 않아도 됨을 함께 확인한다.
- 정확도는 따지지 않는다 (규칙 8). 한국어 글자가 나오고, 시간이 음성 길이 안에서 순서대로인지만 본다.
"""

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

MODEL = "large-v3-turbo"
HUB = paths.models_dir() / "huggingface" / "hub"
NEEDED_MODELS = ["models--mobiuslabsgmbh--faster-whisper-large-v3-turbo", "models--kresnik--wav2vec2-large-xlsr-korean"]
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
    transcript = transcribe(TranscribeRequest(media=speech, model=MODEL, language="ko"), on_event=events.append)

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
