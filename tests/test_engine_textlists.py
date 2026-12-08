"""텍스트 정리 목록 (engine/textlists.py) — 추임새·비속어·찾아 바꾸기 목록의 기본값, 고치기, 저장, 가져오기·내보내기."""

import json

import pytest

from clipcaption.common.storage import SettingsError
from clipcaption.engine import textlists as tl


def test_defaults():
    lists = tl.TextLists()
    assert "어" in lists.fillers_for("ko") and "그," in lists.fillers_for("ko") and "그" not in lists.fillers_for("ko")
    assert "um" in lists.fillers_for("en")
    assert lists.fillers_for("fr") == [] and lists.fillers_for(None) == []
    assert "씨발" in lists.profanity and "시발점" in lists.profanity_exceptions
    assert lists.replacements == []
    # 흔한 낱말과 겹치는 것은 기본 비속어 목록에 넣지 않았다
    assert not {"미친", "새끼", "ass", "dick", "hell"} & set(lists.profanity)


def test_missing_file_gives_defaults():
    assert tl.load_text_lists() == tl.TextLists()


def test_save_only_what_changed(isolated_settings):
    lists = tl.TextLists()
    tl.save_text_lists(lists)
    assert json.loads((isolated_settings / tl.FILE_NAME).read_text(encoding="utf-8")) == {"format": 1}

    lists.add_fillers("ko", ["막", "막", " "])
    lists.add_fillers("fr", ["euh"])
    lists.add_replacement(" 유튭 ", "유튜브")
    tl.save_text_lists(lists)
    data = json.loads((isolated_settings / tl.FILE_NAME).read_text(encoding="utf-8"))
    assert set(data) == {"format", "fillers", "replacements"}
    assert data["fillers"]["ko"][-1] == "막" and data["fillers"]["fr"] == ["euh"]
    assert data["replacements"] == [{"find": "유튭", "replace": "유튜브"}]
    assert tl.load_text_lists() == lists


def test_reset_fillers_follows_new_defaults():
    lists = tl.TextLists()
    lists.remove_fillers("ko", ["어"])
    lists.reset_fillers("ko")
    assert lists.fillers_for("ko") == list(tl.DEFAULT_FILLERS["ko"])
    lists.add_fillers("fr", ["euh"])
    lists.reset_fillers("fr")
    assert lists.fillers_for("fr") == []


def test_replacement_rules_add_update_remove_move():
    lists = tl.TextLists()
    lists.add_replacement("a", "1")
    lists.add_replacement("b", "2")
    lists.add_replacement("c", "3")
    lists.add_replacement("a", "9")  # 같은 찾을 말이면 고친다 (자리 그대로)
    assert [(r.find, r.replace) for r in lists.replacements] == [("a", "9"), ("b", "2"), ("c", "3")]
    lists.move_replacement("c", 1)
    assert [r.find for r in lists.replacements] == ["c", "a", "b"]
    lists.move_replacement("c", 99)
    assert [r.find for r in lists.replacements] == ["a", "b", "c"]
    assert lists.remove_replacement("b") and not lists.remove_replacement("b")
    with pytest.raises(SettingsError):
        lists.add_replacement("  ", "x")
    with pytest.raises(SettingsError):
        lists.move_replacement("없음", 1)


def test_export_and_import(tmp_path):
    lists = tl.TextLists()
    lists.add_replacement("유튭", "유튜브")
    lists.add_replacement("ㅋㅋ", "")
    file = tmp_path / "찾아 바꾸기.txt"
    tl.export_replacements(lists, file)
    assert file.read_text(encoding="utf-8") == "유튭 → 유튜브\nㅋㅋ →\n"

    other = tl.TextLists()
    other.add_replacement("유튭", "YouTube")
    other.add_replacement("겜", "게임")
    assert tl.import_replacements(other, file) == 2  # 합치기: 같은 찾을 말은 가져온 것으로
    assert [(r.find, r.replace) for r in other.replacements] == [("유튭", "유튜브"), ("겜", "게임"), ("ㅋㅋ", "")]
    tl.import_replacements(other, file, replace_all=True)
    assert [r.find for r in other.replacements] == ["유튭", "ㅋㅋ"]


def test_import_accepts_other_separators_and_comments():
    rules = tl.parse_replacements("﻿# 메모\n\n겜 -> 게임\n유튭=>유튜브\n왓더 빡\t왓더빡\n")
    assert [(r.find, r.replace) for r in rules] == [("겜", "게임"), ("유튭", "유튜브"), ("왓더 빡", "왓더빡")]


def test_import_bad_line_is_reported():
    with pytest.raises(SettingsError, match="2번째 줄"):
        tl.parse_replacements("겜 → 게임\n그냥 글\n")


def test_broken_or_newer_file_is_reported(isolated_settings):
    isolated_settings.mkdir(parents=True, exist_ok=True)
    path = isolated_settings / tl.FILE_NAME
    path.write_text("[", encoding="utf-8")
    with pytest.raises(SettingsError):
        tl.load_text_lists()
    path.write_text(json.dumps({"format": 5}), encoding="utf-8")
    with pytest.raises(SettingsError, match="업데이트"):
        tl.load_text_lists()
    path.write_text(json.dumps({"format": "abc"}), encoding="utf-8")
    with pytest.raises(SettingsError, match="형식 번호"):
        tl.load_text_lists()
