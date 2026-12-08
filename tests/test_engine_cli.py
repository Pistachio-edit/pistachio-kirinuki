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


# ── 3-1단계: 언어 목록, 자막 옵션, 다시 만들기 ──

import json  # noqa: E402

from clipcaption.engine.options import CueOptions  # noqa: E402


def test_parse_language_only_whisper_languages():
    assert cli.parse_language("yue") == "yue"
    for text in ("xx", "kor", "zz"):
        with pytest.raises(argparse.ArgumentTypeError):
            cli.parse_language(text)


def test_languages_command(capsys):
    assert cli.main(["languages"]) == 0
    out = capsys.readouterr().out
    assert "* ko   한국어" in out and "광둥어" in out
    assert out.index("한국어") < out.index("영어") < out.index("일본어")


def options_for(argv):
    parser = cli.build_parser()
    return cli.cue_options_from_args(parser.parse_args(["rebuild", "x.json", *argv]))


def test_option_flags_default_to_cue_options_defaults():
    assert options_for([]) == CueOptions()


def test_option_flags_map_to_options():
    options = options_for([
        "--max-chars", "20", "--max-lines", "1", "--remove-punctuation", ".,", "--no-natural-breaks",
        "--no-balance", "--no-sentence-split", "--shortform", "2", "--pause-split", "0.7", "--lead-in", "150",
        "--lead-out", "250", "--chain", "--chain-gap", "0.8", "--fps", "29.97", "--min-gap", "2",
        "--max-cps", "15", "--min-duration", "0.5", "--max-duration", "5",
    ])
    assert options == CueOptions(
        keep_period=False, keep_comma=False, max_chars_per_line=20, max_lines=1, natural_breaks=False,
        balance_lines=False, sentence_split=False, shortform_words=2, pause_split=0.7, lead_in_ms=150,
        lead_out_ms=250, chain=True, chain_max_gap=0.8, fps="29.97", min_gap_frames=2, max_cps=15,
        min_duration=0.5, max_duration=5,
    )


def test_bad_punctuation_flag_rejected():
    with pytest.raises(SystemExit):
        cli.build_parser().parse_args(["rebuild", "x.json", "--remove-punctuation", ".~"])


def saved_transcript(tmp_path):
    transcript = Transcript("ko", [
        Segment(1.0, 1.6, "어, 그래?", [Word("어,", 1.0, 1.1), Word("그래?", 1.2, 1.6)]),
        Segment(1.7, 2.2, "가자!", [Word("가자!", 1.7, 2.2)]),
    ], "whisperx", "large-v3", True, speech=[(0.9, 2.3)])
    path = tmp_path / "인식 결과.json"
    path.write_text(json.dumps(transcript.to_dict(), ensure_ascii=False), encoding="utf-8")
    return path


def test_rebuild_writes_srt_with_options(tmp_path, capsys):
    source = saved_transcript(tmp_path)
    assert cli.main(["rebuild", str(source)]) == 0
    first = (tmp_path / "인식 결과.srt").read_text(encoding="utf-8")
    # "어, 그래?" 는 다음 문장이 1초 안에 시작해서 최소 표시 시간만큼 보여 줄 수 없으므로 합친다
    assert first == "1\n00:00:01,000 --> 00:00:02,200\n어, 그래? 가자!\n"

    assert cli.main(["rebuild", str(source), "--remove-punctuation", ",?!", "--no-sentence-split"]) == 0
    second = (tmp_path / "인식 결과 (2).srt").read_text(encoding="utf-8")  # 앞 파일은 그대로 두고 번호를 붙임
    assert second == "1\n00:00:01,000 --> 00:00:02,200\n어 그래 가자\n"
    assert "완료: 자막 1개" in capsys.readouterr().err


def test_rebuild_bad_option_value_is_friendly(tmp_path, capsys):
    source = saved_transcript(tmp_path)
    assert cli.main(["rebuild", str(source), "--max-lines", "9"]) == 2
    assert "옵션 오류: 자막당 최대 줄 수" in capsys.readouterr().err
    assert not (tmp_path / "인식 결과.srt").exists()


def test_rebuild_rejects_other_files(tmp_path, capsys):
    bad = tmp_path / "other.json"
    bad.write_text('{"hello": 1}', encoding="utf-8")
    assert cli.main(["rebuild", str(bad)]) == 1
    assert "인식 결과 파일을 읽지 못했습니다" in capsys.readouterr().err
    assert cli.main(["rebuild", str(tmp_path / "없음.json")]) == 1


def test_transcribe_checks_options_before_running_ai(tmp_path, monkeypatch, capsys):
    media = tmp_path / "a.mp4"
    media.write_bytes(b"")
    called = []
    monkeypatch.setattr(cli, "transcribe", lambda *a, **k: called.append(1))
    assert cli.main(["transcribe", str(media), "--max-chars", "0"]) == 2
    assert not called


def test_transcribe_json_can_be_rebuilt(tmp_path, monkeypatch):
    """transcribe --json 으로 저장한 것을 rebuild 가 읽어 같은 자막을 만든다"""
    media = tmp_path / "방송.mp4"
    media.write_bytes(b"")
    words = [Word("안녕하세요", 1.0, 1.6, 0.9), Word("여러분", 1.7, 2.2, 0.8)]
    fake = Transcript("ko", [Segment(1.0, 2.2, "안녕하세요 여러분", words)], "whisperx", "large-v3", True,
                      info={"device": "cpu"}, speech=[(0.9, 2.3)])
    monkeypatch.setattr(cli, "transcribe", lambda request, on_event=None: fake)
    assert cli.main(["transcribe", str(media), "--json", str(tmp_path / "raw.json")]) == 0
    assert cli.main(["rebuild", str(tmp_path / "raw.json"), "-o", str(tmp_path / "again.srt")]) == 0
    assert (tmp_path / "again.srt").read_text(encoding="utf-8") == (tmp_path / "방송.srt").read_text(encoding="utf-8")
    assert Transcript.from_dict(json.loads((tmp_path / "raw.json").read_text(encoding="utf-8"))) == fake


def test_transcript_from_dict_reads_stage2_json():
    """2단계 --json (asdict 모양, format 없음) 도 읽힌다"""
    data = {"language": "ko", "segments": [{"start": 0.3, "end": 0.6, "text": "어",
                                            "words": [{"text": "어", "start": 0.3, "end": 0.6, "score": 0.4}]}],
            "engine": "whisperx", "model": "large-v3", "aligned": True, "info": {}, "speech": [[0.2, 0.7]]}
    transcript = Transcript.from_dict(data)
    assert transcript.segments[0].words[0] == Word("어", 0.3, 0.6, 0.4)
    assert transcript.speech == [(0.2, 0.7)]


def test_transcript_from_newer_format_is_refused():
    with pytest.raises(ValueError, match="업데이트"):
        Transcript.from_dict({"format": 99, "segments": []})


# ── Premiere용 (영상이 키프레임으로 시작하지 않는 파일, SPEC.md 4.3) ──


def keyframe_transcript(offset):
    words = [Word("어", 0.3, 0.6), Word("안녕하세요", 2.0, 2.6), Word("여러분", 2.7, 3.2)]
    segments = [Segment(0.3, 0.6, "어", words[:1]), Segment(2.0, 3.2, "안녕하세요 여러분", words[1:])]
    return Transcript("ko", segments, keyframe_offset=offset)


def test_transcribe_premiere_pulls_subtitles_forward(tmp_path, monkeypatch, capsys):
    media = tmp_path / "방송.mp4"
    media.write_bytes(b"")
    monkeypatch.setattr(cli, "transcribe", lambda request, on_event=None: keyframe_transcript(1.183))
    assert cli.main(["transcribe", str(media), "--premiere", "--min-duration", "0"]) == 0
    srt = (tmp_path / "방송.srt").read_text(encoding="utf-8")
    assert srt == "1\n00:00:00,817 --> 00:00:02,017\n안녕하세요 여러분\n"  # 잘린 부분의 "어" 는 버림
    assert "1.183초를 잘라 내므로" in capsys.readouterr().err


def test_without_premiere_flag_user_is_told(tmp_path, monkeypatch, capsys):
    media = tmp_path / "방송.mp4"
    media.write_bytes(b"")
    monkeypatch.setattr(cli, "transcribe", lambda request, on_event=None: keyframe_transcript(1.183))
    assert cli.main(["transcribe", str(media), "--min-duration", "0"]) == 0
    assert (tmp_path / "방송.srt").read_text(encoding="utf-8").startswith("1\n00:00:00,300 --> 00:00:00,600\n어\n")
    assert "--premiere" in capsys.readouterr().err


def test_normal_video_gets_no_notice(tmp_path, monkeypatch, capsys):
    media = tmp_path / "방송.mp4"
    media.write_bytes(b"")
    monkeypatch.setattr(cli, "transcribe", lambda request, on_event=None: keyframe_transcript(0.0))
    assert cli.main(["transcribe", str(media)]) == 0
    assert cli.main(["transcribe", str(media), "--premiere", "-o", str(tmp_path / "p.srt")]) == 0
    assert "키프레임" not in capsys.readouterr().err
    assert (tmp_path / "p.srt").read_text(encoding="utf-8") == (tmp_path / "방송.srt").read_text(encoding="utf-8")


def test_rebuild_premiere_uses_saved_keyframe(tmp_path, capsys):
    saved = tmp_path / "raw.json"
    saved.write_text(json.dumps(keyframe_transcript(1.0).to_dict()), encoding="utf-8")
    assert cli.main(["rebuild", str(saved), "--premiere", "--min-duration", "0", "-o", str(tmp_path / "p.srt")]) == 0
    assert (tmp_path / "p.srt").read_text(encoding="utf-8").startswith("1\n00:00:01,000 --> 00:00:02,200\n")


def test_rebuild_premiere_without_keyframe_info_is_explained(tmp_path, capsys):
    """2단계에서 저장한 인식 결과에는 키프레임 정보가 없다 → 당기지 않고 알려 준다"""
    saved = tmp_path / "raw.json"
    saved.write_text(json.dumps(keyframe_transcript(None).to_dict()), encoding="utf-8")
    assert cli.main(["rebuild", str(saved), "--premiere", "--min-duration", "0", "-o", str(tmp_path / "p.srt")]) == 0
    assert (tmp_path / "p.srt").read_text(encoding="utf-8").startswith("1\n00:00:00,300 --> 00:00:00,600\n")
    assert "키프레임 정보가 없어서" in capsys.readouterr().err


def test_transcript_keeps_keyframe_offset():
    transcript = keyframe_transcript(1.183)
    assert Transcript.from_dict(json.loads(json.dumps(transcript.to_dict()))).keyframe_offset == 1.183
    assert transcript.shifted(5.0).keyframe_offset == 1.183  # 파일 전체에 대한 값이라 구간 처리와 무관
    assert Transcript.from_dict({"segments": []}).keyframe_offset is None
