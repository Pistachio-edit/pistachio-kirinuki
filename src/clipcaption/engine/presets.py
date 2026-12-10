"""옵션 프리셋 (SPEC.md 4.1 '옵션 프리셋 저장/불러오기', 4.4 '프리셋이 먼저').

- 기본 프리셋: 일반 영상 / 숏폼 / 게임 방송 / 인터뷰·대화 / 대본 그대로 / 대본 참고 — 프로그램에 들어 있고 고치거나
  지울 수 없다. (대본 프리셋 둘은 6단계 — 대본 파일은 언어처럼 파일마다 넣는다)
- 내 프리셋: 사용자가 이름을 붙여 저장한다. 설정 폴더의 presets.json (GUI 와 Premiere 플러그인이 엔진을 통해 함께 씀).
- 프리셋 = 인식 고급 옵션(RecognitionOptions) + 자막 옵션(CueOptions). 언어·대본 파일은 파일마다 고르므로 넣지 않는다.
  추임새·비속어·찾아 바꾸기 '목록' 은 프리셋이 아니라 사용자 설정 하나다 (engine/textlists.py).
- 저장할 때는 옵션 전부를 적는다. 나중 버전에서 새 옵션이 생기면 예전 프리셋에서는 그 옵션이 기본값이 된다.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from clipcaption.common import paths
from clipcaption.common.storage import SettingsError, file_format, read_json, write_json
from clipcaption.engine.options import CueOptions, OptionError, RecognitionOptions

FILE_NAME = "presets.json"
FILE_FORMAT = 1
MAX_NAME_LENGTH = 40
DEFAULT_PRESET_ID = "general"


class PresetError(SettingsError):
    """프리셋을 찾거나 저장하지 못했을 때 (메시지는 사용자에게 그대로 보여 줄 수 있는 문장)"""


@dataclass(frozen=True)
class Preset:
    name: str  # 화면에 보이는 이름
    recognition: RecognitionOptions = field(default_factory=RecognitionOptions)
    cues: CueOptions = field(default_factory=CueOptions)
    builtin_id: str | None = None  # 기본 프리셋이면 바뀌지 않는 ID ("game" 등 — 화면 언어가 바뀌어도 같음)
    description: str = ""

    @property
    def builtin(self) -> bool:
        return self.builtin_id is not None

    def to_dict(self) -> dict:
        return {"name": self.name, "recognition": self.recognition.to_dict(), "cues": self.cues.to_dict()}


# 기본 프리셋 (3-2단계에서 정함 — SPEC.md 4.1 '3-2단계에서 정한 기본값과 동작'). 일반 영상 = 옵션 기본값 그대로.
BUILTIN_PRESETS: tuple[Preset, ...] = (
    Preset("일반 영상", builtin_id="general",
           description="옵션 기본값 그대로. 받아 적은 말을 최대한 그대로 자막으로 만듭니다."),
    Preset("숏폼", builtin_id="shortform",
           cues=CueOptions(shortform_words=2, keep_period=False, keep_comma=False, remove_fillers=True,
                           remove_repeats=True, chain=True),
           description="자막 하나에 2단어씩 짧게, 마침표·쉼표 없이, 추임새·말 더듬 정리, 자막 사이를 이어 붙임."),
    Preset("게임 방송", builtin_id="game",
           cues=CueOptions(lead_out_ms=300, chain=True, sound_tags="remove"),
           description="놀람·반응(\"어?\", \"우와\")과 강조 반복은 그대로 두고, 자막을 말이 끝난 뒤 0.3초 더 남기며 "
                       "짧은 틈은 이어 붙임. (음악) 같은 소리 태그는 뺌."),
    Preset("인터뷰·대화", builtin_id="interview",
           recognition=RecognitionOptions(diarize=True),
           cues=CueOptions(remove_fillers=True, remove_repeats=True, sound_tags="remove", speaker_dash=True),
           description="추임새(\"음\", \"어\")와 말 더듬을 정리하고 소리 태그를 뺌. 화자를 구분해(토큰이 있을 때) "
                       "화자가 바뀌면 새 자막, 짧게 주고받는 말은 \"- 안녕\" / \"- 반가워\" 대시 표시."),
    # 대본 영상(낭독)은 줄 사이 쉼이 짧아 자막이 사라졌다 나타나기를 되풀이한다 → 뒤 여분 0.5초 + 이어 붙이기
    # (6단계 사용자 확인: "뒷부분이 너무 짧아서 자막이 뚝뚝 끊어지는 부분이 많은 거 같아"), 한 줄 길게 (4차 확인:
    # "전체적으로 너무 작게 나누고 있고 … 대본영상 특성상 더 긴게 좋겠음")
    Preset("대본 그대로", builtin_id="script",
           cues=CueOptions(script_mode="use", lead_out_ms=500, chain=True, long_lines=True),
           description="대본 파일을 함께 넣으면, 말한 대본 문장을 대본 글 그대로 자막으로 쓰고 시간만 말소리에 맞춥니다. "
                       "대본에 없는 말(말실수·혼잣말·\"음\")은 넣지 않고, 말하지 않은 대본 문장은 건너뜁니다. "
                       "한 줄을 길게(한국어 24자) 쓰고, 자막을 말이 끝난 뒤 0.5초 더 남기고 짧은 틈은 이어 붙임."),
    Preset("대본 참고", builtin_id="script_correct",
           cues=CueOptions(script_mode="correct", lead_out_ms=500, chain=True, long_lines=True),
           description="대본 파일을 함께 넣으면, 받아 적은 말을 그대로 쓰되 발음이 비슷하게 잘못 들은 낱말(이름·용어)만 "
                       "대본대로 고칩니다. 한 줄을 길게(한국어 24자) 쓰고, 자막을 말이 끝난 뒤 0.5초 더 남기고 짧은 틈은 "
                       "이어 붙임."),
)


def presets_path() -> Path:
    return paths.config_dir() / FILE_NAME


def _clean_name(name: str) -> str:
    return " ".join("".join(c if c.isprintable() else " " for c in str(name)).split())


def _builtin(name: str) -> Preset | None:
    key = _clean_name(name).casefold()
    return next((p for p in BUILTIN_PRESETS if key in (p.builtin_id, p.name.casefold())), None)


def _preset_from_dict(data: dict) -> Preset:
    if not isinstance(data, dict) or not _clean_name(data.get("name", "")):
        raise PresetError("프리셋 파일의 모양이 맞지 않습니다 (이름 없는 프리셋).")
    try:
        return Preset(
            name=_clean_name(data["name"]),
            recognition=RecognitionOptions.from_dict(data.get("recognition") or {}),
            cues=CueOptions.from_dict(data.get("cues") or {}),
        )
    except OptionError as error:
        raise PresetError(f"프리셋 '{data['name']}' 의 옵션이 맞지 않습니다: {error}") from None


def load_user_presets(path: Path | None = None) -> list[Preset]:
    try:
        data = read_json(path or presets_path(), {})
        if not isinstance(data, dict) or not isinstance(data.get("presets", []), list):
            raise PresetError("프리셋 파일의 모양이 맞지 않습니다.")
        if file_format(data) > FILE_FORMAT:
            raise PresetError("더 새 버전에서 저장한 프리셋입니다. 프로그램을 업데이트하세요.")
    except PresetError:
        raise
    except SettingsError as error:
        raise PresetError(str(error)) from None
    return [_preset_from_dict(item) for item in data.get("presets", [])]


def _save_user_presets(presets: list[Preset], path: Path | None = None) -> None:
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    write_json(path or presets_path(), {
        "format": FILE_FORMAT,
        "saved": now,
        "presets": [p.to_dict() for p in presets],
    })


def list_presets(path: Path | None = None) -> list[Preset]:
    """기본 프리셋 + 내 프리셋 (화면에 보일 순서)"""
    return list(BUILTIN_PRESETS) + load_user_presets(path)


def get_preset(name: str, path: Path | None = None) -> Preset:
    """이름(또는 기본 프리셋 ID)으로 찾는다. 대소문자·앞뒤 띄어쓰기는 가리지 않는다."""
    builtin = _builtin(name)
    if builtin is not None:
        return builtin
    key = _clean_name(name).casefold()
    for preset in load_user_presets(path):
        if preset.name.casefold() == key:
            return preset
    names = ", ".join(p.name for p in list_presets(path))
    raise PresetError(f"'{_clean_name(name)}' 프리셋이 없습니다. 있는 프리셋: {names}")


def save_preset(name: str, recognition: RecognitionOptions, cues: CueOptions, overwrite: bool = False,
                path: Path | None = None) -> Preset:
    """내 프리셋으로 저장한다. 같은 이름이 있으면 overwrite 일 때만 바꾼다 (자리는 그대로)."""
    clean = _clean_name(name)
    if not clean:
        raise PresetError("프리셋 이름을 적어 주세요.")
    if len(clean) > MAX_NAME_LENGTH:
        raise PresetError(f"프리셋 이름은 {MAX_NAME_LENGTH}자까지 쓸 수 있습니다.")
    if _builtin(clean) is not None:
        raise PresetError(f"'{clean}' 은(는) 기본 프리셋 이름이라 쓸 수 없습니다. 다른 이름을 적어 주세요.")
    preset = Preset(clean, recognition, cues)
    presets = load_user_presets(path)
    for k, existing in enumerate(presets):
        if existing.name.casefold() == clean.casefold():
            if not overwrite:
                raise PresetError(f"'{existing.name}' 프리셋이 이미 있습니다.")
            presets[k] = preset
            break
    else:
        presets.append(preset)
    _save_user_presets(presets, path)
    return preset


def delete_preset(name: str, path: Path | None = None) -> None:
    if _builtin(name) is not None:
        raise PresetError("기본 프리셋은 지울 수 없습니다.")
    key = _clean_name(name).casefold()
    presets = load_user_presets(path)
    kept = [p for p in presets if p.name.casefold() != key]
    if len(kept) == len(presets):
        raise PresetError(f"'{_clean_name(name)}' 프리셋이 없습니다.")
    _save_user_presets(kept, path)


def rename_preset(old: str, new: str, path: Path | None = None) -> Preset:
    """내 프리셋 이름 바꾸기 (자리는 그대로)"""
    if _builtin(old) is not None:
        raise PresetError("기본 프리셋은 이름을 바꿀 수 없습니다.")
    preset = get_preset(old, path)
    clean = _clean_name(new)
    if clean.casefold() != preset.name.casefold():
        if not clean or len(clean) > MAX_NAME_LENGTH or _builtin(clean) is not None:
            raise PresetError("쓸 수 없는 프리셋 이름입니다.")
        if any(p.name.casefold() == clean.casefold() for p in load_user_presets(path)):
            raise PresetError(f"'{clean}' 프리셋이 이미 있습니다.")
    presets = [Preset(clean, p.recognition, p.cues) if p.name == preset.name else p for p in load_user_presets(path)]
    _save_user_presets(presets, path)
    return Preset(clean, preset.recognition, preset.cues)
