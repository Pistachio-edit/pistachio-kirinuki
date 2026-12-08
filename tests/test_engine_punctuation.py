"""문장부호 (engine/punctuation.py)."""

import pytest

from clipcaption.engine.punctuation import (
    ends_clause,
    ends_sentence,
    is_punctuation_only,
    remove_marks,
)


@pytest.mark.parametrize("text, marks, expected", [
    ("뭐야?", {"?"}, "뭐야"),
    ("어, 그래.", {","}, "어 그래."),
    ("어, 그래.", {"."}, "어, 그래"),
    ("진짜?!", {"!"}, "진짜?"),
    ("진짜?!", {"?", "!"}, "진짜"),
    ("그게...", {"."}, "그게"),
    ("그게…", {"."}, "그게"),
    ("そうですね。", {"."}, "そうですね"),
    ("はい、そうです", {","}, "はいそうです"),
    ("本当？", {"?"}, "本当"),
    ("好！", {"!"}, "好"),
])
def test_remove_marks(text, marks, expected):
    assert remove_marks(text, marks) == expected


@pytest.mark.parametrize("text", ["3.5", "1,000", "youtube.com", "v1.2.3"])
def test_marks_between_letters_or_digits_stay(text):
    assert remove_marks(text, {".", ","}) == text


def test_number_at_sentence_end_loses_only_the_last_period():
    assert remove_marks("3.5.", {"."}) == "3.5"


def test_nothing_removed_when_no_marks():
    assert remove_marks("어, 그래?", set()) == "어, 그래?"


def test_kept_marks_are_not_touched():
    assert remove_marks("어, 그래? 응!", {"."}) == "어, 그래? 응!"


@pytest.mark.parametrize("text", ["그래.", "뭐야?", "와!", "진짜?!", "そう。", "好！", '말했어."', "끝.)"])
def test_ends_sentence(text):
    assert ends_sentence(text)


@pytest.mark.parametrize("text", ["그래", "어,", "그게...", "그게…", "Mr.", "Dr.", "e.g.", "J.", ""])
def test_not_sentence_end(text):
    assert not ends_sentence(text)


def test_ends_clause():
    assert ends_clause("어,") and ends_clause("はい、") and ends_clause("그게...")
    assert not ends_clause("그래") and not ends_clause("그래.")


def test_punctuation_only():
    assert is_punctuation_only("?") and is_punctuation_only("...") and is_punctuation_only("。")
    assert not is_punctuation_only("a?") and not is_punctuation_only("") and not is_punctuation_only("3")
