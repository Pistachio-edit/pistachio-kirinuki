"""자막 옵션 값·허용 범위 (engine/options.py, SPEC.md 4.1 '3-1단계에서 정한 기본값과 동작')."""

from fractions import Fraction

import pytest

from clipcaption.engine.options import FRAME_RATES, CueOptions, OptionError


def test_defaults_match_spec_table():
    o = CueOptions()
    assert (o.keep_period, o.keep_comma, o.keep_question, o.keep_exclamation) == (True, True, True, True)
    assert o.max_chars_per_line is None and o.max_lines == 2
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
    assert CueOptions().removed_marks == frozenset()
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
