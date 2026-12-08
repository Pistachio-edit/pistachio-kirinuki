"""문장부호: 문장 끝 알아보기, 부호 빼기 (SPEC.md 4.1 '문장부호 개별 on/off').

- 부호 빼기는 낱말 끝의 부호만 뺀다. 숫자·주소 사이의 부호(3.5, 1,000, youtube.com)는 남긴다.
- 빼기 옵션 하나가 같은 종류의 일본어·중국어 부호도 함께 뺀다 ('.' → '。' '．' '…').
- 자막 나누기·줄바꿈은 빼기 전의 글자로 문장 끝을 판단한다 (cues.py).
"""

from __future__ import annotations

import re

# 옵션 부호 → 함께 빼는 부호들
MARK_GROUPS: dict[str, frozenset[str]] = {
    ".": frozenset(".。．…"),
    ",": frozenset(",、，"),
    "?": frozenset("?？"),
    "!": frozenset("!！"),
}

SENTENCE_END = frozenset(".?!。？！．")
CLAUSE_END = frozenset(",、，;；:：")
# 문장부호 뒤에 붙어도 되는 닫는 따옴표·괄호
CLOSERS = "\"'”’)]}）」』】〉》"

# '.' 로 끝나도 문장 끝이 아닌 영어 줄임말
ABBREVIATIONS = frozenset({
    "mr.", "mrs.", "ms.", "dr.", "prof.", "sr.", "jr.", "st.", "vs.", "etc.", "e.g.", "i.e.", "no.", "inc.", "ltd.",
})


def _core(text: str) -> str:
    """끝의 닫는 따옴표·괄호를 뺀 글자"""
    return text.strip().rstrip(CLOSERS)


def is_ellipsis(text: str) -> bool:
    core = _core(text)
    return core.endswith("...") or core.endswith("…") or core.endswith("‥")


def ends_sentence(text: str) -> bool:
    """이 낱말이 문장의 끝인가 ('.', '?', '!' 로 끝남). '...' 과 'Mr.' 같은 줄임말·이니셜은 아니다."""
    core = _core(text)
    if not core or core[-1] not in SENTENCE_END or is_ellipsis(core):
        return False
    if core.lower() in ABBREVIATIONS or re.fullmatch(r"[A-Z]\.", core):
        return False
    return True


def ends_clause(text: str) -> bool:
    """쉼표·말줄임표처럼 문장 중간에서 끊기 좋은 부호로 끝나는가"""
    core = _core(text)
    return bool(core) and (core[-1] in CLAUSE_END or is_ellipsis(core))


def is_punctuation_only(text: str) -> bool:
    """글자·숫자 없이 부호만 있는 낱말 ('?', '...' 등)"""
    stripped = text.strip()
    return bool(stripped) and not any(c.isalnum() for c in stripped)


def remove_marks(text: str, marks: frozenset[str] | set[str]) -> str:
    """marks('.', ',', '?', '!' 중 빼기로 한 것)에 해당하는 부호를 뺀다. 글자·숫자 사이의 부호는 남긴다."""
    if not marks:
        return text
    remove = frozenset().union(*(MARK_GROUPS[m] for m in marks if m in MARK_GROUPS))
    kept = []
    for i, char in enumerate(text):
        if char in remove:
            before = text[i - 1] if i > 0 else ""
            after = text[i + 1] if i + 1 < len(text) else ""
            if not (_is_ascii_alnum(before) and _is_ascii_alnum(after)):
                continue
        kept.append(char)
    return "".join(kept).strip()


def _is_ascii_alnum(char: str) -> bool:
    """영문·숫자 (3.5, youtube.com 의 부호는 남긴다. 일본어 'はい、そう' 의 、 는 글자 사이여도 뺀다)"""
    return char.isascii() and char.isalnum()
