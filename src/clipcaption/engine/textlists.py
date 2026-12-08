"""텍스트 정리에 쓰는 목록 (SPEC.md 4.1 '텍스트 정리') — 추임새·비속어·찾아 바꾸기 목록.

- 목록은 프리셋마다가 아니라 사용자 한 명에 하나다 (설정 파일 하나, SPEC.md 13장 '설정 내보내기'에서 따로 다룸).
  프리셋에는 켜기/끄기·방식만 들어간다 (options.CueOptions).
- 추임새는 언어별 기본 목록이 있고 사용자가 고칠 수 있다. 비속어도 기본 목록 + 사용자 편집.
  찾아 바꾸기 목록은 처음엔 비어 있다 (추가·삭제·순서 바꾸기, 가져오기·내보내기).
- 파일에는 기본값과 다른 것만 저장한다: 고치지 않은 목록은 프로그램이 업데이트되면 새 기본값을 따른다.
  '기본값으로 되돌리기' = 파일에서 그 목록을 지움.

저장 위치: 설정 폴더(common/paths.config_dir)의 text-lists.json.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

from clipcaption.common import paths
from clipcaption.common.storage import SettingsError, file_format, read_json, write_json

FILE_NAME = "text-lists.json"
FILE_FORMAT = 1

# ── 기본 목록 ──
#
# 추임새: 낱말 하나 전체가 이것일 때만 뺀다 (띄어쓰기가 없는 일본어·중국어는 문장부호 사이 전체가 이것일 때).
#   - 끝이 ? 나 ! 인 것("어?", "아!")은 놀람·반응이라 남긴다.
#   - 같은 글자를 늘인 것도 같은 말로 본다 ("어어", "음~", "umm").
#   - 부호까지 적은 항목("그,")은 그 부호까지 같을 때만 뺀다: "그 사람"의 '그'는 남기고 "그, 그러니까"의 '그,'만 뺀다.
# 목록에 없는 언어는 빈 목록 (사용자가 넣으면 동작한다).
DEFAULT_FILLERS: dict[str, tuple[str, ...]] = {
    "ko": ("음", "으음", "어", "아", "에", "엄", "흠", "으", "그,", "그..."),
    "en": ("um", "uh", "uhm", "er", "erm", "hm", "hmm", "mm"),
    "ja": ("えー", "えーと", "えっと", "ええと", "あのー", "うーん", "んー"),
    "zh": ("嗯", "呃", "额", "啊", "唔"),
}

# 비속어: 낱말 안에 이 글자가 들어 있으면 찾는다 (대소문자 구분 없음). 흔한 낱말과 겹치는 것은 넣지 않았다
# ('미친 듯이', '새끼 고양이', 'class' 의 ass 등). 예외 목록의 낱말 안에 있으면 비속어로 보지 않는다 ('시발점').
DEFAULT_PROFANITY: tuple[str, ...] = (
    "씨발", "시발", "씨바", "씨빨", "씨팔", "시팔", "존나", "졸라", "좆", "개새끼", "개새기", "개색기", "개색끼",
    "병신", "븅신", "빙신", "지랄", "염병", "썅", "느금마", "니애미", "미친놈", "미친년",
    "fuck", "shit", "bitch", "bastard", "asshole", "cunt", "wtf",
)
DEFAULT_PROFANITY_EXCEPTIONS: tuple[str, ...] = ("시발점", "시발역")

# 찾아 바꾸기 목록 파일(가져오기·내보내기) 한 줄: "찾을 말 → 바꿀 말". 가져올 때는 ->, =>, 탭도 된다.
EXPORT_ARROW = " → "
_IMPORT_SEPARATOR = re.compile(r"\t|\s*(?:→|->|=>)\s*")


@dataclass(frozen=True)
class Replacement:
    find: str
    replace: str


def _clean_entry(text: str) -> str:
    """목록 항목: 앞뒤 띄어쓰기·제어 문자를 뺀다"""
    return " ".join("".join(c if c.isprintable() else " " for c in str(text)).split())


def unique_entries(items) -> list[str]:
    seen, result = set(), []
    for item in (_clean_entry(i) for i in items):
        if item and item not in seen:
            seen.add(item)
            result.append(item)
    return result


@dataclass
class TextLists:
    """지금 쓰는 목록 전체 (기본값 + 사용자가 고친 것)"""

    fillers: dict[str, list[str]] = field(default_factory=lambda: {k: list(v) for k, v in DEFAULT_FILLERS.items()})
    profanity: list[str] = field(default_factory=lambda: list(DEFAULT_PROFANITY))
    profanity_exceptions: list[str] = field(default_factory=lambda: list(DEFAULT_PROFANITY_EXCEPTIONS))
    replacements: list[Replacement] = field(default_factory=list)

    def fillers_for(self, language: str | None) -> list[str]:
        return list(self.fillers.get(language or "", []))

    # ── 고치기 (GUI 9단계·명령줄 lists 가 쓴다) ──

    def set_fillers(self, language: str, words) -> None:
        self.fillers[language] = unique_entries(words)

    def add_fillers(self, language: str, words) -> None:
        self.set_fillers(language, self.fillers_for(language) + list(words))

    def remove_fillers(self, language: str, words) -> None:
        drop = set(unique_entries(words))
        self.set_fillers(language, [w for w in self.fillers_for(language) if w not in drop])

    def reset_fillers(self, language: str) -> None:
        if language in DEFAULT_FILLERS:
            self.fillers[language] = list(DEFAULT_FILLERS[language])
        else:
            self.fillers.pop(language, None)

    def add_replacement(self, find: str, replace: str) -> None:
        """찾아 바꾸기 규칙 추가. 같은 '찾을 말' 이 이미 있으면 바꿀 말만 고친다 (순서는 그대로)."""
        find, replace = _clean_entry(find), _clean_entry(replace)
        if not find:
            raise SettingsError("찾을 말이 비어 있습니다.")
        for k, rule in enumerate(self.replacements):
            if rule.find == find:
                self.replacements[k] = Replacement(find, replace)
                return
        self.replacements.append(Replacement(find, replace))

    def remove_replacement(self, find: str) -> bool:
        before = len(self.replacements)
        self.replacements = [r for r in self.replacements if r.find != _clean_entry(find)]
        return len(self.replacements) != before

    def move_replacement(self, find: str, position: int) -> None:
        """규칙의 순서 바꾸기 (position: 1부터). 위에 있는 규칙이 먼저 적용된다."""
        find = _clean_entry(find)
        rule = next((r for r in self.replacements if r.find == find), None)
        if rule is None:
            raise SettingsError(f"찾아 바꾸기 목록에 없습니다: {find}")
        self.replacements.remove(rule)
        index = min(max(int(position), 1), len(self.replacements) + 1) - 1
        self.replacements.insert(index, rule)

    # ── 파일 ──

    def to_file_dict(self) -> dict:
        """기본값과 다른 것만"""
        data: dict = {"format": FILE_FORMAT}
        fillers = {
            lang: words for lang, words in self.fillers.items()
            if list(DEFAULT_FILLERS.get(lang, ())) != words and (words or lang in DEFAULT_FILLERS)
        }
        if fillers:
            data["fillers"] = fillers
        if self.profanity != list(DEFAULT_PROFANITY):
            data["profanity"] = self.profanity
        if self.profanity_exceptions != list(DEFAULT_PROFANITY_EXCEPTIONS):
            data["profanity_exceptions"] = self.profanity_exceptions
        if self.replacements:
            data["replacements"] = [{"find": r.find, "replace": r.replace} for r in self.replacements]
        return data

    @classmethod
    def from_file_dict(cls, data: dict) -> TextLists:
        if not isinstance(data, dict):
            raise SettingsError("목록 파일의 모양이 맞지 않습니다.")
        if file_format(data) > FILE_FORMAT:
            raise SettingsError("더 새 버전에서 저장한 목록입니다. 프로그램을 업데이트하세요.")
        lists = cls()
        for lang, words in (data.get("fillers") or {}).items():
            if isinstance(words, list):
                lists.fillers[str(lang)] = unique_entries(words)
        for name in ("profanity", "profanity_exceptions"):
            if isinstance(data.get(name), list):
                setattr(lists, name, unique_entries(data[name]))
        for rule in data.get("replacements") or []:
            if isinstance(rule, dict) and _clean_entry(rule.get("find", "")):
                lists.add_replacement(rule.get("find", ""), rule.get("replace", ""))
        return lists


def text_lists_path() -> Path:
    return paths.config_dir() / FILE_NAME


def load_text_lists(path: Path | None = None) -> TextLists:
    """저장한 목록 (파일이 없으면 기본 목록)"""
    return TextLists.from_file_dict(read_json(path or text_lists_path(), {}))


def save_text_lists(lists: TextLists, path: Path | None = None) -> None:
    write_json(path or text_lists_path(), lists.to_file_dict())


# ── 찾아 바꾸기 목록 가져오기·내보내기 ──


def format_replacements(rules: list[Replacement]) -> str:
    return "".join(f"{r.find}{EXPORT_ARROW}{r.replace}".rstrip() + "\n" for r in rules)


def parse_replacements(text: str) -> list[Replacement]:
    """한 줄에 규칙 하나: "찾을 말 → 바꿀 말" (->, =>, 탭도 됨). 빈 줄과 # 으로 시작하는 줄은 건너뛴다.
    바꿀 말이 비어 있으면 찾은 말을 지운다."""
    rules = []
    for number, line in enumerate(text.lstrip("﻿").splitlines(), start=1):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        parts = _IMPORT_SEPARATOR.split(line, maxsplit=1)
        if len(parts) != 2 or not _clean_entry(parts[0]):
            raise SettingsError(f"{number}번째 줄을 읽지 못했습니다 (형식: 찾을 말 → 바꿀 말): {line.strip()}")
        rules.append(Replacement(_clean_entry(parts[0]), _clean_entry(parts[1])))
    return rules


def import_replacements(lists: TextLists, file: Path, replace_all: bool = False) -> int:
    """파일에서 규칙을 가져온다. replace_all 이면 지금 목록을 지우고, 아니면 합친다
    (같은 '찾을 말' 은 가져온 것으로 고침). 가져온 규칙 수를 돌려준다."""
    try:
        text = Path(file).read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as error:
        raise SettingsError(f"파일을 읽지 못했습니다: {file} ({error})") from None
    rules = parse_replacements(text)
    if replace_all:
        lists.replacements = []
    for rule in rules:
        lists.add_replacement(rule.find, rule.replace)
    return len(rules)


def export_replacements(lists: TextLists, file: Path) -> None:
    try:
        Path(file).write_text(format_replacements(lists.replacements), encoding="utf-8")
    except OSError as error:
        raise SettingsError(f"파일을 저장하지 못했습니다: {file} ({error})") from None
