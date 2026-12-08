"""자막 엔진 명령줄 (engine/cli.py)."""

import argparse
import io

import pytest

from clipcaption.engine import cli
from clipcaption.engine.transcript import Segment, Transcript, Word


@pytest.mark.parametrize(
    "text, seconds",
    [("90", 90), ("1:30", 90), ("01:23:45", 5025), ("0:05.5", 5.5), ("2.25", 2.25)],
)
def test_parse_time(text, seconds):
    assert cli.parse_time(text) == pytest.approx(seconds)


@pytest.mark.parametrize("text", ["abc", "1:2:3:4", "-5", "1:"])
def test_parse_time_rejects(text):
    with pytest.raises(argparse.ArgumentTypeError):
        cli.parse_time(text)


def test_parse_language():
    assert cli.parse_language("auto") is None
    assert cli.parse_language("KO") == "ko"
    with pytest.raises(argparse.ArgumentTypeError):
        cli.parse_language("korean!")


def test_status_runs(data_dir, capsys):
    assert cli.main(["status"]) == 0
    out = capsys.readouterr().out
    assert "whisperx" in out and "설치 안 됨" in out


def test_transcribe_missing_file(tmp_path, capsys):
    assert cli.main(["transcribe", str(tmp_path / "없음.mp4")]) == 1
    assert "찾을 수 없습니다" in capsys.readouterr().err


def test_end_before_start(tmp_path, capsys):
    media = tmp_path / "a.mp4"
    media.write_bytes(b"")
    assert cli.main(["transcribe", str(media), "--start", "10", "--end", "5"]) == 2


def test_transcribe_writes_srt_next_to_media(tmp_path, monkeypatch, capsys):
    media = tmp_path / "게임 방송.mp4"
    media.write_bytes(b"")
    seen = {}

    def fake_transcribe(request, on_event=None):
        seen["request"] = request
        on_event({"event": "stage", "stage": "transcribe"})
        on_event({"event": "progress", "stage": "transcribe", "percent": 100.0})
        on_event({"event": "info", "language": "ko", "device": "cpu", "aligned": True})
        words = [Word("안녕하세요", 1.0, 1.6), Word("여러분", 1.7, 2.2)]
        return Transcript("ko", [Segment(1.0, 2.2, "안녕하세요 여러분", words)], "whisperx", "tiny", True)

    monkeypatch.setattr(cli, "transcribe", fake_transcribe)
    json_path = tmp_path / "raw.json"
    code = cli.main(["transcribe", str(media), "--language", "ko",
                     "--start", "0:01", "--json", str(json_path)])
    assert code == 0
    srt = (tmp_path / "게임 방송.srt").read_text(encoding="utf-8")
    assert srt == "1\n00:00:01,000 --> 00:00:02,200\n안녕하세요 여러분\n"
    assert seen["request"].language == "ko" and seen["request"].start == 1.0
    assert "안녕하세요" in json_path.read_text(encoding="utf-8")
    err = capsys.readouterr().err
    assert "음성 인식 중" in err and "완료: 자막 1개" in err


def test_transcribe_error_is_friendly(tmp_path, monkeypatch, capsys):
    media = tmp_path / "a.mp4"
    media.write_bytes(b"")

    def failing(request, on_event=None):
        raise cli.TranscribeError("whisperx AI 엔진이 설치되어 있지 않습니다. 먼저 설치하세요.")

    monkeypatch.setattr(cli, "transcribe", failing)
    assert cli.main(["transcribe", str(media)]) == 1
    assert "오류: whisperx AI 엔진이 설치되어 있지 않습니다" in capsys.readouterr().err


def test_progress_printer_not_a_screen_prints_every_10_percent():
    stream = io.StringIO()
    printer = cli.ProgressPrinter(stream)
    for p in range(0, 101, 1):
        printer({"event": "progress", "stage": "transcribe", "percent": float(p)})
    lines = [line for line in stream.getvalue().splitlines() if line.strip()]
    assert len(lines) == 11  # 0, 10, … 100


def test_timing_text_explains_precision():
    assert cli.timing_text({"aligned": True}) == "단어 단위"
    assert "정렬 모델이 없음" in cli.timing_text({"aligned": False, "align_error": "no_align_model:xx"})
    assert "덜 정밀함" in cli.timing_text({"aligned": False, "align_error": "no_align_model:xx"})
    assert "인터넷" in cli.timing_text({"aligned": False, "align_error": "load_failed:OSError"})


def test_every_worker_stage_has_korean_text():
    """작업 프로세스가 알리는 단계마다 화면에 보일 한국어 설명이 있다"""
    import re

    from clipcaption.engine.transcribe import WORKERS_DIR

    source = (WORKERS_DIR / "whisperx_worker.py").read_text(encoding="utf-8")
    stages = set(re.findall(r'emit\("stage", stage="(\w+)"\)', source))
    assert stages >= {"load_model", "download_model", "detect_speech", "transcribe", "load_align_model", "align"}
    assert stages <= set(cli.STAGE_TEXT)


def test_no_model_or_engine_choice(tmp_path):
    """SPEC.md 3장: 자막 AI·모델을 고르는 옵션이 없다"""
    media = tmp_path / "a.mp4"
    media.write_bytes(b"")
    for option in (["--model", "large-v3"], ["--engine", "whisperx"]):
        with pytest.raises(SystemExit):
            cli.main(["transcribe", str(media), *option])
