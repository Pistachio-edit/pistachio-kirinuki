"""옵션 프리셋 (engine/presets.py, SPEC.md 4.1 '옵션 프리셋 저장/불러오기', 4.4)."""

import json

import pytest

from clipcaption.common import paths
from clipcaption.engine import presets
from clipcaption.engine.options import CueOptions, RecognitionOptions


def test_builtin_presets_match_spec():
    names = [p.name for p in presets.BUILTIN_PRESETS]
    assert names == ["일반 영상", "숏폼", "게임 방송", "인터뷰·대화", "대본 그대로", "대본 참고"]
    general = presets.get_preset("일반 영상")
    assert general.cues == CueOptions() and general.recognition == RecognitionOptions()  # 일반 영상 = 기본값
    shortform = presets.get_preset("숏폼")
    assert shortform.cues.shortform_words == 2 and shortform.cues.remove_fillers and shortform.cues.chain
    game = presets.get_preset("게임 방송")
    # 앞 여분 없음 — 말보다 먼저 나오는 것은 게임 방송에 어울리지 않는다 (2026-12-09 사용자 확인)
    assert (game.cues.lead_in_ms, game.cues.lead_out_ms) == (0, 300) and game.cues.chain
    assert not game.cues.remove_fillers and not game.cues.remove_repeats  # 반응·강조는 그대로
    # 대본 프리셋 둘 (6단계): 대본 쓰는 방법 + 대본 영상에 맞는 시간 (뒤 여분 0.5초, 이어 붙이기 — 사용자 확인)
    scripted = presets.get_preset("대본 그대로")
    assert scripted.cues == CueOptions(script_mode="use", lead_out_ms=500, chain=True, long_lines=True)
    assert scripted.recognition == RecognitionOptions()
    assert presets.get_preset("script").name == "대본 그대로"
    assert presets.get_preset("대본 참고").cues == CueOptions(script_mode="correct", lead_out_ms=500, chain=True,
                                                         long_lines=True)
    assert presets.get_preset("script_correct").name == "대본 참고"
    assert CueOptions().script_mode == "correct" and not CueOptions().script_adlibs
    assert all(p.builtin and p.description for p in presets.BUILTIN_PRESETS)


def test_builtin_found_by_id_or_name_ignoring_case_and_spaces():
    assert presets.get_preset("game").name == "게임 방송"
    assert presets.get_preset("  게임   방송 ").name == "게임 방송"
    assert presets.get_preset("SHORTFORM").name == "숏폼"


def test_save_load_and_list(isolated_settings):
    cues = CueOptions(remove_fillers=True, fps="60")
    recognition = RecognitionOptions(speech_sensitivity="low", hint="마인크래프트")
    saved = presets.save_preset("내 게임", recognition, cues)
    assert not saved.builtin
    again = presets.get_preset("내 게임")
    assert again.cues == cues and again.recognition == recognition
    assert [p.name for p in presets.list_presets()][-1] == "내 게임"
    assert (isolated_settings / presets.FILE_NAME).is_file()


def test_save_refuses_duplicates_unless_overwrite():
    presets.save_preset("A", RecognitionOptions(), CueOptions())
    with pytest.raises(presets.PresetError, match="이미 있습니다"):
        presets.save_preset("a", RecognitionOptions(), CueOptions())
    presets.save_preset("B", RecognitionOptions(), CueOptions())
    presets.save_preset("a", RecognitionOptions(), CueOptions(chain=True), overwrite=True)
    user = presets.load_user_presets()
    assert [p.name for p in user] == ["a", "B"]  # 자리는 그대로, 이름은 새로 적은 것
    assert user[0].cues.chain


@pytest.mark.parametrize("name", ["", "   ", "게임 방송", "game", "x" * 41])
def test_bad_names(name):
    with pytest.raises(presets.PresetError):
        presets.save_preset(name, RecognitionOptions(), CueOptions())


def test_delete_and_rename():
    presets.save_preset("A", RecognitionOptions(), CueOptions())
    presets.save_preset("B", RecognitionOptions(), CueOptions())
    renamed = presets.rename_preset("A", "C")
    assert renamed.name == "C"
    assert [p.name for p in presets.load_user_presets()] == ["C", "B"]
    with pytest.raises(presets.PresetError):
        presets.rename_preset("C", "B")  # 이미 있는 이름
    presets.delete_preset("c")
    assert [p.name for p in presets.load_user_presets()] == ["B"]
    with pytest.raises(presets.PresetError):
        presets.delete_preset("없는 것")
    with pytest.raises(presets.PresetError, match="기본 프리셋"):
        presets.delete_preset("숏폼")
    with pytest.raises(presets.PresetError, match="기본 프리셋"):
        presets.rename_preset("숏폼", "내 숏폼")


def test_unknown_preset_lists_what_exists():
    with pytest.raises(presets.PresetError, match="게임 방송"):
        presets.get_preset("없는 프리셋")


def test_old_preset_without_new_options_gets_defaults(isolated_settings):
    """나중 버전에서 옵션이 늘어도 예전에 저장한 프리셋을 읽을 수 있다 (모르는 이름은 무시)"""
    (isolated_settings).mkdir(parents=True, exist_ok=True)
    (isolated_settings / presets.FILE_NAME).write_text(json.dumps({
        "format": 1,
        "presets": [{"name": "옛날 것", "cues": {"chain": True, "future_option": 3}}],
    }), encoding="utf-8")
    old = presets.get_preset("옛날 것")
    assert old.cues == CueOptions(chain=True) and old.recognition == RecognitionOptions()


def test_broken_file_is_reported_not_overwritten(isolated_settings):
    isolated_settings.mkdir(parents=True, exist_ok=True)
    path = isolated_settings / presets.FILE_NAME
    path.write_text("{망가짐", encoding="utf-8")
    with pytest.raises(presets.PresetError):
        presets.list_presets()
    with pytest.raises(presets.PresetError):
        presets.save_preset("A", RecognitionOptions(), CueOptions())
    assert path.read_text(encoding="utf-8") == "{망가짐"  # 사용자가 만든 프리셋이 사라지지 않게 그대로 둔다


def test_bad_option_value_in_file_is_reported(isolated_settings):
    isolated_settings.mkdir(parents=True, exist_ok=True)
    (isolated_settings / presets.FILE_NAME).write_text(json.dumps({
        "presets": [{"name": "이상함", "cues": {"max_lines": 9}}],
    }), encoding="utf-8")
    with pytest.raises(presets.PresetError, match="이상함"):
        presets.list_presets()


def test_newer_format_is_refused(isolated_settings):
    isolated_settings.mkdir(parents=True, exist_ok=True)
    (isolated_settings / presets.FILE_NAME).write_text(json.dumps({"format": 99, "presets": []}), encoding="utf-8")
    with pytest.raises(presets.PresetError, match="업데이트"):
        presets.list_presets()
    (isolated_settings / presets.FILE_NAME).write_text(json.dumps({"format": "abc", "presets": []}), encoding="utf-8")
    with pytest.raises(presets.PresetError, match="형식 번호"):  # 사람이 잘못 고친 파일도 알아듣게 알린다
        presets.list_presets()


def test_presets_file_lives_in_config_folder(data_dir):
    """설정 폴더(GUI 와 Premiere 플러그인이 엔진을 통해 함께 쓰는 곳)에 저장한다"""
    assert paths.config_dir() / presets.FILE_NAME == paths.config_dir() / "presets.json"
    assert data_dir in paths.config_dir().parents
