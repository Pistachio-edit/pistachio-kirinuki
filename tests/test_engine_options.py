"""자막 옵션 값·허용 범위 (engine/options.py, SPEC.md 4.1 '3-1단계에서 정한 기본값과 동작')."""

from fractions import Fraction

import pytest

from clipcaption.engine.options import FRAME_RATES, CueOptions, OptionError


def test_defaults_match_spec_table():
    o = CueOptions()
    # 마침표는 기본으로 뺀다 (2026-12-10 사용자 결정 — 넷플릭스 한국어 자막처럼)
    assert (o.keep_period, o.keep_comma, o.keep_question, o.keep_exclamation) == (False, True, True, True)
    assert o.max_chars_per_line is None and o.max_lines == 1  # 2026-12-10 사용자 결정: 기본 한 줄
    assert o.natural_breaks and o.balance_lines and o.sentence_split
    assert o.shortform_words is None and o.pause_split == 1.0
    assert (o.lead_in_ms, o.lead_out_ms) == (0, 0)
    assert not o.chain and o.chain_max_gap == 0.5
    assert o.fps is None and o.min_gap_frames == 0 and o.max_cps is None
    assert (o.min_duration, o.max_duration) == (1.0, 7.0)


def test_frame_rates_are_exact():
    assert list(FRAME_RATES) == ["23.976", "24", "25", "29.97", "30", "50", "59.94", "60"]
    assert FRAME_RATES["29.97"] == Fraction(30000, 1001)
    assert FRAME_RATES["23.976"] == Fraction(24000, 1001)


def test_removed_marks():
    assert CueOptions().removed_marks == {"."}
    assert CueOptions(keep_period=True).removed_marks == frozenset()
    assert CueOptions(keep_period=False, keep_question=False).removed_marks == {".", "?"}


def test_min_gap_in_seconds():
    assert CueOptions(min_gap_frames=2, fps="25").min_gap == pytest.approx(0.08)
    assert CueOptions(min_gap_frames=3).min_gap == pytest.approx(0.1)  # 프레임 맞춤을 끄면 1/30초
    assert CueOptions(min_gap_frames=1, fps="29.97").min_gap == pytest.approx(1001 / 30000)


@pytest.mark.parametrize("field, value", [
    ("max_chars_per_line", 0), ("max_chars_per_line", 101), ("max_lines", 4), ("max_lines", 0),
    ("shortform_words", 4), ("shortform_words", 0), ("pause_split", 0.1), ("lead_in_ms", -1),
    ("lead_out_ms", 2001), ("chain_max_gap", 6), ("min_gap_frames", 13), ("max_cps", 2), ("max_cps", 50),
    ("min_duration", -0.5), ("max_duration", 0.5), ("max_duration", 25),
])
def test_out_of_range_is_rejected(field, value):
    with pytest.raises(OptionError):
        CueOptions(**{field: value})


@pytest.mark.parametrize("field, value", [
    ("max_lines", 1.5), ("max_lines", "2"), ("natural_breaks", 1), ("keep_comma", "false"), ("max_lines", True),
])
def test_wrong_type_is_rejected(field, value):
    with pytest.raises(OptionError):
        CueOptions(**{field: value})


def test_error_message_is_korean_and_names_the_option():
    with pytest.raises(OptionError, match="줄당 최대 글자 수 은\\(는\\) 1~100 사이"):
        CueOptions(max_chars_per_line=500)


def test_max_duration_not_shorter_than_min():
    with pytest.raises(OptionError):
        CueOptions(min_duration=3, max_duration=2)


def test_fps_must_be_in_list_but_numbers_are_accepted():
    with pytest.raises(OptionError):
        CueOptions(fps="48")
    assert CueOptions(fps=29.97).fps == "29.97"
    assert CueOptions(fps=25).fps == "25"
    assert CueOptions(fps="59.94").frame_rate == Fraction(60000, 1001)


def test_int_options_accept_whole_floats_from_json():
    assert CueOptions(max_lines=2.0).max_lines == 2
    assert isinstance(CueOptions(lead_in_ms=150.0).lead_in_ms, int)


def test_dict_round_trip():
    options = CueOptions(keep_period=False, max_chars_per_line=20, shortform_words=2, chain=True, fps="30", max_cps=15)
    data = options.to_dict()
    assert data["keep_period"] is False and data["fps"] == "30"
    assert CueOptions.from_dict(data) == options


def test_from_dict_ignores_unknown_names_and_keeps_defaults():
    options = CueOptions.from_dict({"max_lines": 1, "새 버전 옵션": 3})
    assert options.max_lines == 1 and options.min_duration == 1.0


def test_from_dict_rejects_non_dict():
    with pytest.raises(OptionError):
        CueOptions.from_dict(["max_lines", 1])


# ── 3-2단계: 텍스트 정리·고급 옵션 ──


def test_text_cleanup_defaults_change_nothing():
    """기본값은 2단계 결과와 같게: 텍스트 정리는 모두 꺼짐 (찾아 바꾸기 목록은 켜져 있지만 처음엔 비어 있음)"""
    o = CueOptions()
    assert not o.remove_fillers and not o.remove_repeats
    assert (o.profanity, o.numbers, o.sound_tags) == ("off", "keep", "keep")
    assert o.apply_replacements


@pytest.mark.parametrize("field, value", [
    ("profanity", "hide"), ("numbers", "roman"), ("sound_tags", "maybe"), ("remove_fillers", "yes"),
])
def test_text_cleanup_bad_values(field, value):
    with pytest.raises(OptionError):
        CueOptions(**{field: value})


def test_recognition_defaults_are_accuracy_first():
    from clipcaption.engine.options import RecognitionOptions

    o = RecognitionOptions()
    assert (o.speech_sensitivity, o.hint) == ("normal", "")
    assert o.vad_thresholds == (0.5, 0.363)  # WhisperX 기본값
    # 정확도/속도는 고를 수 없다: 늘 가장 정확한 설정 (2026-12-09 사용자 결정 — '빠르게'·'균형' 없음)
    assert "accuracy" not in o.to_dict() and not hasattr(o, "beam_size")
    with pytest.raises(TypeError):
        RecognitionOptions(accuracy="balanced")
    assert RecognitionOptions(speech_sensitivity="high").vad_thresholds[0] < 0.5 < RecognitionOptions(
        speech_sensitivity="low").vad_thresholds[0]


def test_recognition_hint_is_cleaned_and_limited():
    from clipcaption.engine.options import MAX_HINT_CHARS, RecognitionOptions

    assert RecognitionOptions(hint="  마인크래프트\n방송\t크리퍼  ").hint == "마인크래프트 방송 크리퍼"
    with pytest.raises(OptionError, match="200자"):
        RecognitionOptions(hint="가" * (MAX_HINT_CHARS + 1))
    with pytest.raises(OptionError):
        RecognitionOptions(speech_sensitivity="max")


def test_recognition_dict_round_trip():
    from clipcaption.engine.options import RecognitionOptions

    o = RecognitionOptions(speech_sensitivity="low", hint="게임")
    assert RecognitionOptions.from_dict({**o.to_dict(), "unknown": 1}) == o
    # 예전에 저장한 '정확도/속도' 값은 무시한다 (옵션을 없앤 뒤에도 그 프리셋을 읽을 수 있게)
    assert RecognitionOptions.from_dict({"accuracy": "balanced", "hint": "게임"}) == RecognitionOptions(hint="게임")


def test_changed_fields_and_descriptions():
    from clipcaption.engine.options import OPTION_LABELS, changed_fields, describe_value

    assert changed_fields(CueOptions(chain=True, profanity="mask"), CueOptions()) == ["profanity", "chain"]
    assert describe_value("profanity", "mask") == "***로 가리기"
    assert describe_value("chain", True) == "켜기"
    assert describe_value("max_chars_per_line", None) == "언어별 기본값"
    assert describe_value("lead_in_ms", 200) == "200"
    # 모든 옵션에 화면 이름이 있다 (GUI 9단계·명령줄에서 쓴다)
    from dataclasses import fields

    from clipcaption.engine.options import RecognitionOptions
    assert {f.name for f in fields(CueOptions)} | {f.name for f in fields(RecognitionOptions)} <= set(OPTION_LABELS)
