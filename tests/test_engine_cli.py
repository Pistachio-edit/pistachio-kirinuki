"""자막 엔진 명령줄 (engine/cli.py)."""

import argparse
import io
import json
from pathlib import Path

import pytest

from clipcaption.engine import accel, cli, envs
from clipcaption.engine.transcript import Script, Segment, Transcript, Word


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
    # 받아 적기와 다시 듣기는 같은 함수가 stage=work 로 알린다
    assert 'work = "transcribe" if regions is None else "relisten"' in source
    stages |= {"transcribe", "relisten"}
    assert stages >= {"load_model", "download_model", "detect_speech", "transcribe", "load_align_model", "align",
                      "relisten", "diarize"}
    assert stages <= set(cli.STAGE_TEXT)


def test_no_model_or_engine_choice(tmp_path):
    """SPEC.md 3장: 자막 AI·모델을 고르는 옵션이 없다"""
    media = tmp_path / "a.mp4"
    media.write_bytes(b"")
    for option in (["--model", "large-v3"], ["--engine", "whisperx"]):
        with pytest.raises(SystemExit):
            cli.main(["transcribe", str(media), *option])


# ── 3-1단계: 언어 목록, 자막 옵션, 다시 만들기 ──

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
    assert cli.main(["transcribe", str(media), "--max-chars", "101"]) == 2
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


# ── 3-2단계: 텍스트 정리·프리셋·목록·고급 옵션 ──


def test_text_cleanup_flags():
    options = options_for(["--fillers", "--repeats", "--profanity", "mask", "--no-replacements",
                           "--numbers", "digits", "--sound-tags", "remove"])
    assert options == CueOptions(remove_fillers=True, remove_repeats=True, profanity="mask", apply_replacements=False,
                                 numbers="digits", sound_tags="remove")


def test_zero_or_off_turns_options_off():
    base = CueOptions(shortform_words=2, max_cps=15, max_chars_per_line=20, fps="60")
    args = cli.build_parser().parse_args(["rebuild", "x.json", "--shortform", "0", "--max-cps", "0",
                                          "--max-chars", "0", "--fps", "off"])
    assert cli.cue_options_from_args(args, base) == CueOptions()


def test_flags_override_preset_and_can_turn_things_off():
    base = CueOptions(chain=True, remove_fillers=True, keep_period=False, lead_in_ms=200)
    args = cli.build_parser().parse_args(["rebuild", "x.json", "--no-chain", "--lead-in", "100"])
    assert cli.cue_options_from_args(args, base) == CueOptions(remove_fillers=True, keep_period=False, lead_in_ms=100)
    args = cli.build_parser().parse_args(["rebuild", "x.json", "--remove-punctuation", ""])
    assert cli.cue_options_from_args(args, base).keep_period  # "" = 모두 넣기


def test_rebuild_with_preset(tmp_path, capsys):
    source = saved_transcript(tmp_path)
    assert cli.main(["rebuild", str(source), "--preset", "인터뷰·대화", "-o", str(tmp_path / "a.srt")]) == 0
    # 인터뷰·대화: 추임새 제거 — "어," 가 빠진다
    assert (tmp_path / "a.srt").read_text(encoding="utf-8") == "1\n00:00:01,200 --> 00:00:02,200\n그래? 가자!\n"
    assert cli.main(["rebuild", str(source), "--preset", "인터뷰·대화", "--no-fillers", "-o", str(tmp_path / "b.srt")]) == 0
    assert "어, 그래?" in (tmp_path / "b.srt").read_text(encoding="utf-8")


def test_unknown_preset_is_friendly(tmp_path, capsys):
    source = saved_transcript(tmp_path)
    assert cli.main(["rebuild", str(source), "--preset", "없는", "프리셋"]) == 1
    assert "'없는 프리셋' 프리셋이 없습니다" in capsys.readouterr().err


def test_preset_commands(tmp_path, capsys):
    assert cli.main(["presets"]) == 0
    assert "게임 방송  (기본)" in capsys.readouterr().out
    assert cli.main(["preset", "show", "게임", "방송"]) == 0
    out = capsys.readouterr().out
    assert "뒤 여분(ms): 300" in out and "이어 붙이기: 켜기" in out and "앞 여분" not in out
    assert cli.main(["preset", "save", "내", "게임", "--from", "게임", "방송", "--fillers", "--fps", "60",
                     "--sensitivity", "low", "--hint", "공포 게임"]) == 0
    assert "저장했습니다" in capsys.readouterr().err
    assert cli.main(["preset", "save", "내", "게임", "--from", "게임", "방송"]) == 0
    assert "바꿨습니다" in capsys.readouterr().err
    assert cli.main(["preset", "save", "게임", "방송"]) == 1
    assert "기본 프리셋 이름" in capsys.readouterr().err
    assert cli.main(["preset", "delete", "내", "게임"]) == 0
    assert cli.main(["preset", "delete", "내", "게임"]) == 1


def test_saved_preset_keeps_recognition_options(tmp_path, monkeypatch):
    from clipcaption.engine import presets

    assert cli.main(["preset", "save", "공포", "--sensitivity", "high", "--hint", "공포 게임", "--repeats"]) == 0
    saved = presets.get_preset("공포")
    assert (saved.recognition.speech_sensitivity, saved.recognition.hint) == ("high", "공포 게임")
    assert saved.cues == CueOptions(remove_repeats=True)

    media = tmp_path / "a.mp4"
    media.write_bytes(b"")
    seen = {}

    def fake_transcribe(request, on_event=None):
        seen["request"] = request
        return Transcript("ko", [Segment(1.0, 2.0, "그 그 그래서", [Word("그", 1.0, 1.2), Word("그", 1.3, 1.5),
                                                                  Word("그래서", 1.6, 2.0)])], aligned=True)

    monkeypatch.setattr(cli, "transcribe", fake_transcribe)
    assert cli.main(["transcribe", str(media), "--preset", "공포", "--sensitivity", "normal"]) == 0
    recognition = seen["request"].recognition
    assert (recognition.speech_sensitivity, recognition.hint) == ("normal", "공포 게임")  # 준 옵션만 덮어씀
    assert "그래서" in (tmp_path / "a.srt").read_text(encoding="utf-8").splitlines()[2]


def test_rebuild_tells_that_recognition_options_are_not_used(tmp_path, capsys):
    source = saved_transcript(tmp_path)
    assert cli.main(["preset", "save", "힌트", "--hint", "게임"]) == 0
    assert cli.main(["rebuild", str(source), "--preset", "힌트"]) == 0
    assert "rebuild 에는 쓰이지 않습니다" in capsys.readouterr().err


def test_bad_hint_is_friendly(tmp_path, capsys):
    media = tmp_path / "a.mp4"
    media.write_bytes(b"")
    assert cli.main(["transcribe", str(media), "--hint", "가" * 201]) == 2
    assert "200자" in capsys.readouterr().err


def test_lists_commands(tmp_path, capsys):
    from clipcaption.engine import textlists

    assert cli.main(["lists"]) == 0
    out = capsys.readouterr().out
    assert "찾아 바꾸기 (0개" in out and "추임새 [ko]" in out
    assert cli.main(["lists", "replace", "--add", "유튭", "유튜브", "--add", "겜", "게임"]) == 0
    assert cli.main(["lists", "replace", "--move", "겜", "1"]) == 0
    assert capsys.readouterr().out.strip().endswith("replace: 겜 → 게임, 유튭 → 유튜브")
    for bad in ("첫째", "0"):  # 순서는 1 이상의 숫자
        assert cli.main(["lists", "replace", "--move", "겜", bad]) == 2
        assert "1 이상의 숫자" in capsys.readouterr().err
    export = tmp_path / "rules.txt"
    assert cli.main(["lists", "replace", "--export", str(export), "--remove", "겜"]) == 0
    assert export.read_text(encoding="utf-8") == "유튭 → 유튜브\n"
    assert cli.main(["lists", "replace", "--reset"]) == 0
    assert cli.main(["lists", "replace", "--import", str(export)]) == 0
    assert [r.find for r in textlists.load_text_lists().replacements] == ["유튭"]

    assert cli.main(["lists", "fillers", "ko", "--add", "막", "--remove", "아"]) == 0
    fillers = textlists.load_text_lists().fillers_for("ko")
    assert "막" in fillers and "아" not in fillers
    assert cli.main(["lists", "fillers", "ko", "--reset"]) == 0
    assert textlists.load_text_lists().fillers_for("ko") == list(textlists.DEFAULT_FILLERS["ko"])
    assert cli.main(["lists", "fillers"]) == 2  # 언어를 적어야 한다

    assert cli.main(["lists", "profanity", "--add", "빡", "--remove", "wtf"]) == 0
    profanity = textlists.load_text_lists().profanity
    assert "빡" in profanity and "wtf" not in profanity
    assert cli.main(["lists", "profanity-exceptions", "--add", "빡치다"]) == 0
    assert "빡치다" in textlists.load_text_lists().profanity_exceptions
    assert cli.main(["lists", "profanity", "--reset"]) == 0
    assert textlists.load_text_lists().profanity == list(textlists.DEFAULT_PROFANITY)


def test_rebuild_notes_cleanup_that_does_not_apply_to_language(tmp_path, capsys):
    source = saved_transcript(tmp_path)
    assert cli.main(["rebuild", str(source), "--numbers", "digits", "--repeats", "-o", str(tmp_path / "a.srt")]) == 0
    assert "참고" not in capsys.readouterr().err  # 한국어: 둘 다 쓰임
    data = json.loads(source.read_text(encoding="utf-8"))
    source.write_text(json.dumps({**data, "language": "ja"}, ensure_ascii=False), encoding="utf-8")
    assert cli.main(["rebuild", str(source), "--numbers", "digits", "--repeats", "-o", str(tmp_path / "b.srt")]) == 0
    err = capsys.readouterr().err
    assert "숫자 표기는 한국어 자막에만" in err and "반복어 제거는 띄어쓰기가 없는 언어" in err


def test_rebuild_uses_saved_lists(tmp_path):
    source = saved_transcript(tmp_path)
    assert cli.main(["lists", "replace", "--add", "가자", "출발"]) == 0
    assert cli.main(["rebuild", str(source), "-o", str(tmp_path / "a.srt")]) == 0
    assert "출발!" in (tmp_path / "a.srt").read_text(encoding="utf-8")
    assert cli.main(["rebuild", str(source), "--no-replacements", "-o", str(tmp_path / "b.srt")]) == 0
    assert "가자!" in (tmp_path / "b.srt").read_text(encoding="utf-8")


@pytest.mark.parametrize("level", ["fast", "balanced", "accurate"])
def test_accuracy_option_is_not_offered(tmp_path, level):
    """정확도/속도는 고를 수 없다 — 늘 가장 정확한 설정 (2026-12-09 사용자 결정)"""
    with pytest.raises(SystemExit):
        cli.build_parser().parse_args(["transcribe", str(tmp_path / "a.mp4"), "--accuracy", level])


def test_transcribe_help_has_no_accuracy_option(capsys):
    with pytest.raises(SystemExit):
        cli.build_parser().parse_args(["transcribe", "--help"])
    help_text = capsys.readouterr().out
    assert "--sensitivity" in help_text and "--accuracy" not in help_text and "정확도" not in help_text


# ── 4단계: 이 컴퓨터의 실행 방식, 영어 번역 ──

NVIDIA_PC = accel.Hardware(os="windows", arch="x86_64", gpus=(
    accel.Gpu(vendor="nvidia", name="NVIDIA GeForce RTX 4070", memory_mb=12282, driver="572.16", compute=8.9, index=0),))


def test_status_shows_computer_and_plan(data_dir, monkeypatch, capsys):
    monkeypatch.setattr(accel, "detect_hardware", lambda: NVIDIA_PC)
    assert cli.main(["status"]) == 0
    out = capsys.readouterr().out
    assert "이 컴퓨터: Windows · NVIDIA GeForce RTX 4070 (메모리 12GB, 드라이버 572.16)" in out
    assert "실행 방식: 그래픽카드 가속 (NVIDIA GeForce RTX 4070)" in out


def test_status_asks_to_reinstall_when_gpu_parts_do_not_match(data_dir, monkeypatch, capsys):
    """CPU용으로 설치했는데 NVIDIA 그래픽카드가 생긴 경우 (SPEC.md 3장: 그래픽카드를 바꾸면 다시 받음)"""
    env = envs.WHISPERX
    env.python.parent.mkdir(parents=True, exist_ok=True)
    env.python.write_text("")
    (env.env_dir / envs.INSTALLED_MARKER).write_text(json.dumps({"lock_hash": env.lock_hash(), "extra": None}))
    monkeypatch.setattr(accel, "detect_hardware", lambda: NVIDIA_PC)
    cli.main(["status"])
    assert "그래픽카드에 맞게 다시 받아야 함" in capsys.readouterr().out
    monkeypatch.setattr(accel, "detect_hardware", lambda: accel.Hardware(os="windows", arch="x86_64"))
    cli.main(["status"])
    out = capsys.readouterr().out
    assert "whisperx: 설치됨\n" in out and "CPU로 실행" in out


def test_status_on_intel_mac(data_dir, monkeypatch, capsys):
    monkeypatch.setattr(accel, "detect_hardware", lambda: accel.Hardware(os="mac", arch="x86_64", cpu="Intel Core i7"))
    assert cli.main(["status"]) == 1
    assert "지원하지 않는 기기" in capsys.readouterr().out


def test_install_picks_parts_for_this_computer(data_dir, monkeypatch, capsys):
    seen = {}
    monkeypatch.setattr(envs, "install", lambda env, on_output=None, extra=None: seen.update(extra=extra))
    monkeypatch.setattr(accel, "current_plan", lambda: accel.choose_plan(NVIDIA_PC))
    assert cli.main(["install", "whisperx"]) == 0
    assert seen["extra"] == "cuda" and "그래픽카드 가속" in capsys.readouterr().err
    monkeypatch.setattr(accel, "current_plan", lambda: accel.mac_plan("Apple M5"))
    cli.main(["install", "whisperx"])
    assert seen["extra"] is None
    cli.main(["install", "whisperx", "--device", "cpu"])
    assert seen["extra"] is None


def test_install_command_adds_extra():
    command = envs.install_command(envs.WHISPERX, Path("uv"), "cuda")
    assert command[-2:] == ["--extra", "cuda"] and "--frozen" in command
    assert "--extra" not in envs.install_command(envs.WHISPERX, Path("uv"))


def test_progress_printer_shows_plan_and_cpu_notice():
    stream = io.StringIO()
    printer = cli.ProgressPrinter(stream)
    printer({"event": "plan", "label": "CPU로 실행 — 느릴 수 있음", "accelerated": False,
             "note": "AMD 그래픽카드에는 CPU와 같은 결과를 내는 가속 방법이 없어 CPU로 실행합니다"})
    printer({"event": "warning", "code": "gpu_fallback", "stage": "align", "device": "cuda", "message": "CUDA error"})
    text = stream.getvalue()
    assert "실행 방식: CPU로 실행" in text and "AMD 그래픽카드" in text and accel.SLOW_NOTE in text
    assert "단어 시간 맞추기을(를) 그래픽카드로 하지 못해 CPU로 합니다" in text and "CUDA error" in text
    stream = io.StringIO()
    cli.ProgressPrinter(stream)({"event": "plan", "label": "그래픽카드 가속 (Apple M5)", "accelerated": True, "note": ""})
    assert accel.SLOW_NOTE not in stream.getvalue()


def test_progress_printer_translation_texts():
    stream = io.StringIO()
    printer = cli.ProgressPrinter(stream, translate=True)
    printer({"event": "stage", "stage": "transcribe"})
    printer({"event": "info", "task": "translate", "language": "en", "source_language": "ko", "device": "mps",
             "align_device": "cpu", "aligned": False, "align_error": "translated"})
    text = stream.getvalue()
    assert "영어로 번역하며 받아 적는 중" in text
    assert "언어: ko → 영어 번역" in text and "문장 단위" in text and "받아 적기 그래픽카드(Mac)" in text


def test_transcribe_translate_flag(tmp_path, monkeypatch, capsys):
    media = tmp_path / "게임 방송.mp4"
    media.write_bytes(b"")
    seen = {}

    def fake_transcribe(request, on_event=None):
        seen["request"] = request
        words = []  # 번역은 단어 시간이 없다 → 문장 시간을 글자 수로 나눔
        return Transcript("en", [Segment(1.0, 3.0, "Is this the way?", words)], "whisperx", "large-v3", False,
                          {"task": "translate", "source_language": "ko"})

    monkeypatch.setattr(cli, "transcribe", fake_transcribe)
    assert cli.main(["transcribe", str(media), "--language", "ko", "--translate"]) == 0
    assert seen["request"].translate and seen["request"].language == "ko"
    srt = (tmp_path / "게임 방송.srt").read_text(encoding="utf-8")
    assert srt == "1\n00:00:01,000 --> 00:00:03,000\nIs this the way?\n"


def test_timing_text_for_translation():
    assert "문장 단위" in cli.timing_text({"aligned": False, "align_error": "translated"})


# ── 5단계: 화자 옵션, 다시 듣기·거르기 알림 ──


def diarized_transcript(tmp_path):
    words = [Word("안녕", 0.0, 0.4, 0.9, 0.9), Word("반가워", 0.5, 0.9, 0.9, 0.9)]
    reply = [Word("나도", 1.1, 1.4, 0.9, 0.9), Word("반가워", 1.5, 1.9, 0.9, 0.9)]
    game = [Word("Are", 3.0, 3.2, 0.9, 0.9), Word("you", 3.2, 3.4, 0.9, 0.9), Word("alive?", 3.4, 3.9, 0.9, 0.9)]
    transcript = Transcript("ko", [
        Segment(0.0, 0.9, "안녕 반가워", words, vad=0.9),
        Segment(1.1, 1.9, "나도 반가워", reply, vad=0.9),
        Segment(3.0, 3.9, "Are you alive?", game, vad=0.9),
        Segment(6.0, 6.5, "됐다", [Word("됐다", 6.0, 6.5, 0.9, 0.02)], vad=0.02),  # 효과음 자리
    ], "whisperx", "large-v3", True,
        speaker_turns=[(0.0, 1.0, "SPEAKER_00"), (1.05, 2.0, "SPEAKER_01"), (2.9, 4.0, "SPEAKER_02")])
    path = tmp_path / "대화.json"
    path.write_text(json.dumps(transcript.to_dict(), ensure_ascii=False), encoding="utf-8")
    return path


def srt_texts(path):
    blocks = path.read_text(encoding="utf-8").strip().split("\n\n")
    return ["\n".join(b.splitlines()[2:]) for b in blocks]


def test_speaker_option_flags():
    options = options_for(["--speaker-labels", "prefix", "--no-speaker-split", "--dash"])
    assert options == CueOptions(speaker_labels="prefix", speaker_split=False, speaker_dash=True)
    args = cli.build_parser().parse_args(["rebuild", "x.json", "--exclude-speaker", "3", "--exclude-speaker", "2",
                                          "--speaker-name", "1=철수", "--speaker-name", "2= 영희 씨 "])
    choices = cli.speaker_choices_from_args(args)
    assert choices.excluded == {2, 3} and choices.names == {1: "철수", 2: "영희 씨"}


@pytest.mark.parametrize("argv", [["--exclude-speaker", "0"], ["--exclude-speaker", "가"], ["--speaker-name", "철수"],
                                  ["--speaker-name", "1="], ["--speaker-labels", "name"]])
def test_bad_speaker_flags_rejected(argv):
    with pytest.raises(SystemExit):
        cli.build_parser().parse_args(["rebuild", "x.json", *argv])


def test_rebuild_with_speakers(tmp_path, capsys):
    source = diarized_transcript(tmp_path)
    out = tmp_path / "a.srt"
    assert cli.main(["rebuild", str(source), "-o", str(out)]) == 0
    err = capsys.readouterr().err
    # 화자 목록 (누가 누구인지), 효과음 자리의 글을 뺀 것을 알려 준다
    assert "화자 3명" in err and '화자1: 말한 시간 0:01, 낱말 2개 "안녕 반가워"' in err
    assert '말소리가 없는 곳(배경음악·효과음)에 적힌 글 1개를 뺐습니다: "됐다"' in err
    assert "--exclude-speaker" in err
    assert srt_texts(out) == ["안녕 반가워", "나도 반가워", "Are you alive?"]

    out = tmp_path / "b.srt"
    assert cli.main(["rebuild", str(source), "-o", str(out), "--exclude-speaker", "3", "--speaker-labels", "prefix",
                     "--speaker-name", "1=철수"]) == 0
    err = capsys.readouterr().err
    assert "화자3: 말한 시간 0:01, 낱말 3개" in err and "자막에서 뺌" in err
    assert srt_texts(out) == ["[철수] 안녕 반가워", "[화자2] 나도 반가워"]

    out = tmp_path / "c.srt"
    assert cli.main(["rebuild", str(source), "-o", str(out), "--dash", "--exclude-speaker", "3",
                     "--exclude-speaker", "7"]) == 0
    assert "이 파일에 없는 화자 번호입니다: 7" in capsys.readouterr().err
    assert srt_texts(out) == ["- 안녕 반가워\n- 나도 반가워"]


def test_speaker_options_without_diarization_are_explained(tmp_path, capsys):
    source = saved_transcript(tmp_path)
    assert cli.main(["rebuild", str(source), "--exclude-speaker", "1", "-o", str(tmp_path / "a.srt")]) == 0
    assert "화자 구분 결과가 없어서" in capsys.readouterr().err
    assert cli.main(["rebuild", str(source), "-o", str(tmp_path / "b.srt")]) == 0
    assert "화자" not in capsys.readouterr().err  # 화자 옵션을 쓰지 않으면 말하지 않는다


def test_transcribe_speakers_flag(tmp_path, monkeypatch, capsys):
    media = tmp_path / "a.mp4"
    media.write_bytes(b"")
    seen = {}

    def fake_transcribe(request, on_event=None):
        seen["request"] = request
        return Transcript.from_dict(json.loads(diarized_transcript(tmp_path).read_text(encoding="utf-8")))

    monkeypatch.setattr(cli, "transcribe", fake_transcribe)
    assert cli.main(["transcribe", str(media), "--speakers", "--exclude-speaker", "3"]) == 0
    assert seen["request"].recognition.diarize is True and seen["request"].relisten is True
    err = capsys.readouterr().err
    assert "토큰이 필요합니다" in err  # 저장한 토큰이 없을 때 알려 준다 (그래도 받아 둔 모델로 시도)
    assert srt_texts(tmp_path / "a.srt") == ["안녕 반가워", "나도 반가워"]
    assert cli.main(["transcribe", str(media), "--no-relisten", "-o", str(tmp_path / "b.srt")]) == 0
    assert seen["request"].recognition.diarize is False and seen["request"].relisten is False


def test_interview_preset_turns_on_speakers(tmp_path, monkeypatch, capsys):
    from clipcaption.engine import presets

    interview = presets.get_preset("인터뷰·대화")
    assert interview.recognition.diarize and interview.cues.speaker_dash and interview.cues.speaker_split
    assert cli.main(["preset", "show", "인터뷰·대화"]) == 0
    out = capsys.readouterr().out
    assert "화자 구분: 켜기" in out and "대시 표시 (대화): 켜기" in out
    media = tmp_path / "a.mp4"
    media.write_bytes(b"")
    seen = {}
    monkeypatch.setattr(cli, "transcribe", lambda request, on_event=None: seen.setdefault("r", request) and
                        Transcript("ko", []))
    assert cli.main(["transcribe", str(media), "--preset", "인터뷰·대화", "--no-speakers"]) == 0
    assert seen["r"].recognition.diarize is False  # 프리셋에서 켠 것을 끌 수 있다


def test_progress_printer_stage5_events():
    stream = io.StringIO()
    printer = cli.ProgressPrinter(stream=stream)
    printer({"event": "stage", "stage": "relisten"})
    printer({"event": "stage", "stage": "diarize"})
    printer({"event": "warning", "code": "diarize_unavailable", "reason": "terms", "message": "403"})
    printer({"event": "warning", "code": "gpu_fallback", "stage": "diarize", "device": "mps", "message": "x"})
    printer({"event": "info", "language": "ko", "device": "mps", "aligned": True, "speakers": 2})
    text = stream.getvalue()
    assert "빠진 말 다시 듣는 중" in text and "화자 구분 중" in text
    assert "약관" in text and "화자 없이 만듭니다" in text
    assert "화자 구분을(를) 그래픽카드로 하지 못해" in text
    assert "화자 구분: 2명" in text


# ── 대본 참고 (6단계) ──


def write_script(tmp_path, text="진행자: 게인아 조금만 기다려.\n(웃으며)\n오늘은 공포 게임 방송입니다.\n"):
    path = tmp_path / "대본.txt"
    path.write_text(text, encoding="utf-8")
    return path


def scripted_transcript(tmp_path, with_script=True):
    words = [Word("게이나", 10.0, 10.3, 0.9, 0.9), Word("조금만", 10.4, 10.7, 0.9, 0.9), Word("기다려", 10.8, 11.1, 0.9, 0.9)]
    transcript = Transcript("ko", [Segment(10.0, 11.1, "게이나 조금만 기다려", words, vad=0.9)], "whisperx", "large-v3",
                            True)
    if with_script:
        transcript.script = Script("대본.txt", ["게인아 조금만 기다려.", "오늘은 공포 게임 방송입니다."])
    path = tmp_path / "대본 방송.json"
    path.write_text(json.dumps(transcript.to_dict(), ensure_ascii=False), encoding="utf-8")
    return path


def test_script_command_shows_how_the_script_was_read(tmp_path, capsys):
    assert cli.main(["script", str(write_script(tmp_path))]) == 0
    out = capsys.readouterr().out
    assert "글이 있는 줄 2개 → 문장 2개" in out
    assert "줄 앞 화자 이름 1개, 괄호 안 지문 1개" in out
    assert "1. 게인아 조금만 기다려." in out and "2. 오늘은 공포 게임 방송입니다." in out


def test_script_command_lists_first_sentences_only(tmp_path, capsys):
    path = write_script(tmp_path, "".join(f"문장 {k}.\n" for k in range(1, 31)))
    assert cli.main(["script", str(path)]) == 0
    out = capsys.readouterr().out
    assert "20. 문장 20." in out and "문장 21." not in out and "--all" in out
    assert cli.main(["script", str(path), "--all"]) == 0
    assert "30. 문장 30." in capsys.readouterr().out


def test_script_command_bad_file(tmp_path, capsys):
    path = tmp_path / "대본.hwp"
    path.write_bytes(b"x")
    assert cli.main(["script", str(path)]) == 1
    assert "오류: 한글 파일(.hwp)은 읽을 수 없습니다" in capsys.readouterr().err


def test_transcribe_sends_script(tmp_path, monkeypatch, capsys):
    media = tmp_path / "a.mp4"
    media.write_bytes(b"")
    seen = {}

    def fake_transcribe(request, on_event=None):
        seen["request"] = request
        return Transcript.from_dict(json.loads(scripted_transcript(tmp_path, with_script=False).read_text("utf-8")))

    monkeypatch.setattr(cli, "transcribe", fake_transcribe)
    out = tmp_path / "a.srt"
    assert cli.main(["transcribe", str(media), "--script", str(write_script(tmp_path)), "-o", str(out)]) == 0
    script = seen["request"].script
    assert script.name == "대본.txt" and script.sentences == ["게인아 조금만 기다려.", "오늘은 공포 게임 방송입니다."]
    assert str(tmp_path) not in json.dumps(script.sentences)  # 파일 이름만 (폴더 경로는 넣지 않음)


def test_transcribe_script_problems_stop_before_ai(tmp_path, monkeypatch, capsys):
    media = tmp_path / "a.mp4"
    media.write_bytes(b"")
    monkeypatch.setattr(cli, "transcribe", lambda *a, **k: pytest.fail("AI 를 돌리기 전에 멈춰야 함"))
    assert cli.main(["transcribe", str(media), "--script", str(tmp_path / "없음.txt")]) == 1
    assert "대본 파일을 찾을 수 없습니다" in capsys.readouterr().err
    assert cli.main(["transcribe", str(media), "--script", str(write_script(tmp_path)), "--translate"]) == 2
    assert "영어 번역 자막에는 대본을 함께 쓸 수 없습니다" in capsys.readouterr().err


def test_rebuild_uses_saved_script_and_reports(tmp_path, capsys):
    source = scripted_transcript(tmp_path)
    out = tmp_path / "a.srt"
    assert cli.main(["rebuild", str(source), "-o", str(out)]) == 0
    err = capsys.readouterr().err
    assert "대본 「대본.txt」 (대본 참고 교정): 문장 2개 중 1개를 말한 것으로 찾았습니다." in err
    assert '건너뛴 대본 문장 1개: "오늘은 공포 게임 방송입니다."' in err
    assert '대본 기준으로 고친 낱말 1곳: 0:10 "게이나" → "게인아"' in err
    assert srt_texts(out) == ["게인아 조금만 기다려"]

    out = tmp_path / "b.srt"
    assert cli.main(["rebuild", str(source), "-o", str(out), "--preset", "대본 그대로"]) == 0
    err = capsys.readouterr().err
    assert "(대본 그대로 사용)" in err and "받아 적은 말의 시간을 옮겨 썼습니다" in err
    assert srt_texts(out) == ["게인아 조금만 기다려."]
    assert cli.main(["rebuild", str(source), "-o", str(out), "--preset", "대본 그대로", "--script-adlibs"]) == 0
    assert srt_texts(out) == ["게인아 조금만 기다려."]
    capsys.readouterr()

    out = tmp_path / "c.srt"
    assert cli.main(["rebuild", str(source), "-o", str(out), "--no-script"]) == 0
    assert "대본" not in capsys.readouterr().err
    assert srt_texts(out) == ["게이나 조금만 기다려"]


def test_rebuild_with_new_script(tmp_path, capsys):
    source = scripted_transcript(tmp_path, with_script=False)
    out = tmp_path / "a.srt"
    assert cli.main(["rebuild", str(source), "-o", str(out), "--script", str(write_script(tmp_path)),
                     "--script-mode", "use"]) == 0
    err = capsys.readouterr().err
    assert "대본을 새로 넣어 AI 없이 만듭니다" in err
    assert srt_texts(out) == ["게인아 조금만 기다려."]


def test_script_mode_without_script_is_explained(tmp_path, capsys):
    source = scripted_transcript(tmp_path, with_script=False)
    assert cli.main(["rebuild", str(source), "-o", str(tmp_path / "a.srt"), "--preset", "대본 그대로"]) == 0
    assert "'대본 그대로 사용'은 대본이 있어야 합니다" in capsys.readouterr().err
    with pytest.raises(SystemExit):  # 둘 중 하나만
        cli.main(["rebuild", str(source), "-o", str(tmp_path / "b.srt"), "--no-script", "--script", "x.txt"])


def test_unrelated_script_is_reported(tmp_path, capsys):
    source = scripted_transcript(tmp_path, with_script=False)
    path = write_script(tmp_path, "내일은 비가 온대요.\n")
    assert cli.main(["rebuild", str(source), "-o", str(tmp_path / "a.srt"), "--script", str(path)]) == 0
    assert "이 영상의 대본인지" in capsys.readouterr().err


def test_script_report_counts_cut_readings():
    from clipcaption.engine.script import ScriptResult

    lines = cli.describe_script(ScriptResult([], mode="use", sentences=3, spoken=2, fragments=2, dropped_words=5),
                                "대본.txt")
    assert "    끊고 다시 읽은 짧은 곳 2곳은 읽은 데까지 대본 글로 넣었습니다." in lines
    assert any("대본에 없는 말 5낱말은 넣지 않았습니다" in line for line in lines)


def test_script_mode_option():
    assert options_for(["--script-mode", "use"]) == CueOptions(script_mode="use")
