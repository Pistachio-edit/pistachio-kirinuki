"""텍스트 정리 (SPEC.md 4.1 '텍스트 정리', 4.1 '3-2단계에서 정한 기본값과 동작').

문장(Whisper 가 나눈 구간) 하나의 단어 목록을 받아 글자를 정리한다. 단어마다 시간이 있으므로
글자를 빼거나 바꿔도 남은 말의 시간은 그대로다 (뺀 말 자리에는 자막이 늦게 나오거나 일찍 사라짐).

순서: 소리 태그 → 추임새 → 반복어 → 숫자 표기 → 찾아 바꾸기 목록 → 비속어
  - 찾아 바꾸기는 자동 정리가 끝난 글자에 한다 (사용자가 자막에서 보는 글자 기준).
  - 비속어는 마지막: 찾아 바꾸기로 고친 낱말까지 걸러 낸다.
목록(추임새·비속어·찾아 바꾸기)은 engine/textlists.py, 켜기/끄기는 options.CueOptions.
띄어쓰기가 없는 언어(일본어·중국어 등)는 단어 하나가 글자 하나라서, 추임새는 문장부호 사이 전체가 추임새일 때만
빼고, 반복어 제거는 하지 않는다 ('ここ', '谢谢' 같은 낱말을 망가뜨리지 않게). 숫자 표기는 한국어만.
"""

from __future__ import annotations

import re

from clipcaption.engine import numbers_ko
from clipcaption.engine.options import CueOptions
from clipcaption.engine.punctuation import ends_sentence
from clipcaption.engine.textlists import Replacement, TextLists
from clipcaption.engine.transcript import Word

# 소리 태그: 괄호 안의 짧은 글 "(웃음)" "[음악]" "【拍手】", 음표 "♪"
SOUND_TAG = re.compile(r"[(（\[【［][^()（）\[\]【】［］]{0,30}[)）\]】］]|[♪♫🎵🎶]+")
REACTION_MARKS = "?!？！"  # 끝이 이것이면 놀람·반응 ("어?", "아!") — 추임새로 보지 않는다
CLOSERS = "\"'”’)]}）」』】〉》"
# 일본어·중국어에서 말 덩어리를 나누는 부호
_CJK_PHRASE = re.compile(r"[^\s、。，．,.!?！？…・~〜「」『』（）()\[\]]+")
_CJK_DELIMITERS = re.compile(r"[\s、。，．,.…・~〜]*")
_END_MARKS = re.compile(r"[.?!。？！．]+$")  # 문장 끝 부호 (punctuation.SENTENCE_END)


def clean_words(words: list[Word], options: CueOptions, lists: TextLists, language: str | None,
                joiner: str = " ") -> list[Word]:
    """문장 하나의 단어 목록 → 정리한 단어 목록 (모든 단어에 시간이 있어야 한다: cues.timed_words)"""
    if options.sound_tags == "remove":
        words = remove_sound_tags(words, joiner)
    if options.remove_fillers:
        words = remove_fillers(words, lists.fillers_for(language), joiner)
    if options.remove_repeats and joiner:
        words = remove_repeats(words)
    if options.numbers != "keep" and language == "ko":
        words = convert_numbers(words, options.numbers)
    if options.apply_replacements and lists.replacements:
        words = apply_replacements(words, lists.replacements, joiner)
    if options.profanity != "off" and lists.profanity:
        words = filter_profanity(words, lists.profanity, lists.profanity_exceptions, options.profanity, joiner)
    return words


# ── 공통: 단어 바꾸기 (시간 유지) ─────────────────────────────────


def is_syllable_char(char: str) -> bool:
    """글자 하나가 한 음절쯤 되는 문자 (한글·한자·가나)"""
    code = ord(char)
    return (
        0xAC00 <= code <= 0xD7A3  # 한글 음절
        or 0x3040 <= code <= 0x30FF  # 히라가나·가타카나
        or 0x4E00 <= code <= 0x9FFF  # 한자
        or 0x3400 <= code <= 0x4DBF
    )


def core(text: str) -> str:
    """앞뒤의 문장부호·괄호를 뺀 글자 ("어," → "어", "(웃음)" → "웃음")"""
    stripped = text.strip()
    start, end = 0, len(stripped)
    while start < end and not stripped[start].isalnum():
        start += 1
    while end > start and not stripped[end - 1].isalnum():
        end -= 1
    return stripped[start:end]


def _lower(text: str) -> str:
    """소문자로 (글자 수가 바뀌지 않게 — 위치를 그대로 쓰기 위해)"""
    return "".join(c.lower() if len(c.lower()) == 1 else c for c in text)


def _collapse(text: str) -> str:
    """같은 글자를 늘인 것을 하나로: "어어" → "어", "umm" → "um", "えーー" → "えー" """
    return re.sub(r"(.)\1+", r"\1", text)


def _score(words: list[Word]) -> float | None:
    scores = [w.score for w in words if w.score is not None]
    return min(scores) if scores else None


def _replace(words: list[Word], i: int, j: int, text: str, joiner: str) -> list[Word]:
    """words[i:j] 를 text 로 바꾼다. 시간은 words[i] 시작 ~ words[j-1] 끝. 빈 글자면 지운다.
    띄어쓰기 언어에서 text 에 띄어쓰기가 있으면 낱말 여러 개로 나누고 시간은 글자 수 비율로 나눈다."""
    start, end, score = words[i].start, words[j - 1].end, _score(words[i:j])
    text = text.strip()
    pieces = (text.split() if joiner else [text]) if text else []
    new: list[Word] = []
    if pieces:
        total = sum(len(p) for p in pieces)
        t = start
        for piece in pieces:
            step = (end - start) * len(piece) / total
            new.append(Word(piece, round(t, 3), round(t + step, 3), score))
            t += step
        new[-1].end = end
    return words[:i] + new + words[j:]


def _offsets(words: list[Word], joiner: str) -> list[int]:
    offsets, position = [], 0
    for word in words:
        offsets.append(position)
        position += len(word.text) + len(joiner)
    return offsets


def _replace_spans(words: list[Word], spans: list[tuple[int, int, str]], joiner: str) -> list[Word]:
    """이어 붙인 글자(joiner.join(단어들))의 [a, b) 구간들을 새 글자로 바꾼다. 구간은 서로 겹치지 않아야 한다.
    오른쪽부터 바꿔서 왼쪽 구간의 위치가 바뀌지 않게 한다.
    - 바꾸기: 걸친 단어들을 '앞 단어의 앞부분 + 새 글자 + 뒷 단어의 뒷부분' 하나로 (사용자가 띄어쓰기까지 바꾼 경우)
    - 지우기(새 글자가 빈 것): 앞 단어의 앞부분과 뒷 단어의 뒷부분은 각자의 시간으로 따로 남긴다"""
    for a, b, text in sorted(spans, reverse=True):
        offsets = _offsets(words, joiner)
        first = next((k for k in range(len(words)) if offsets[k] + len(words[k].text) > a), None)
        last = next((k for k in reversed(range(len(words))) if offsets[k] < b), None)
        if first is None or last is None or first > last:
            continue  # 띄어쓰기만 걸친 구간
        prefix = words[first].text[: max(0, a - offsets[first])]
        suffix = words[last].text[max(0, b - offsets[last]):]
        if text or first == last:
            words = _replace(words, first, last + 1, prefix + text + suffix, joiner)
            continue
        kept = []
        if prefix.strip():
            kept.append(Word(prefix.strip(), words[first].start, words[first].end, words[first].score))
        if suffix.strip():
            kept.append(Word(suffix.strip(), words[last].start, words[last].end, words[last].score))
        words = words[:first] + kept + words[last + 1:]
    return words


def _drop_words(words: list[Word], drop: set[int]) -> list[Word]:
    """drop(위치 모음)의 낱말을 통째로 뺀다. 뺀 낱말이 문장 끝 부호로 끝나면('음.') 그 부호를 바로 앞에 남은
    낱말로 옮긴다 — 마침표와 문장 끝(자막 나누기)이 함께 사라지지 않게 ("알았어 음. 가자." → "알았어. 가자.").
    앞 낱말이 이미 부호로 끝나거나 앞에 남은 낱말이 없으면 옮기지 않는다."""
    kept: list[Word] = []
    for k, word in enumerate(words):
        if k not in drop:
            kept.append(word)
            continue
        mark = _END_MARKS.search(word.text.strip().rstrip(CLOSERS)) if ends_sentence(word.text) else None
        if mark and kept and kept[-1].text.rstrip()[-1:].isalnum():
            last = kept[-1]
            kept[-1] = Word(last.text.rstrip() + mark.group(), last.start, last.end, last.score)
    return kept


def _find_all(haystack: str, needle: str) -> list[tuple[int, int]]:
    found, position = [], 0
    while needle and (k := haystack.find(needle, position)) >= 0:
        found.append((k, k + len(needle)))
        position = k + len(needle)
    return found


# ── 소리 태그 ──────────────────────────────────────────────────────


def remove_sound_tags(words: list[Word], joiner: str = " ") -> list[Word]:
    joined = joiner.join(w.text for w in words)
    spans = [(m.start(), m.end(), "") for m in SOUND_TAG.finditer(joined)]
    return _replace_spans(words, spans, joiner) if spans else words


# ── 추임새 ─────────────────────────────────────────────────────────


def _is_reaction(text: str) -> bool:
    stripped = text.strip().rstrip(CLOSERS)
    return bool(stripped) and stripped[-1] in REACTION_MARKS


def _filler_sets(fillers: list[str]) -> tuple[set[str], set[str]]:
    """(부호 없이 적은 항목 — 늘인 글자를 하나로 줄여 비교, 부호까지 적은 항목 — 그대로 비교)"""
    plain, exact = set(), set()
    for entry in fillers:
        entry = _lower(entry.strip()).replace("…", "...")
        if not entry:
            continue
        if core(entry) == entry:
            plain.add(_collapse(entry))
        else:
            exact.add(entry)
    return plain, exact


def remove_fillers(words: list[Word], fillers: list[str], joiner: str = " ") -> list[Word]:
    plain, exact = _filler_sets(fillers)
    if not plain and not exact:
        return words
    if not joiner:
        return _remove_phrase_fillers(words, plain, exact)
    drop = set()
    for k, word in enumerate(words):
        text = _lower(word.text.strip()).replace("…", "...")
        if text in exact or (not _is_reaction(text) and core(text) and _collapse(core(text)) in plain):
            drop.add(k)
    return _drop_words(words, drop)


def _remove_phrase_fillers(words: list[Word], plain: set[str], exact: set[str]) -> list[Word]:
    """띄어쓰기가 없는 언어: 문장부호 사이 전체가 추임새일 때 (뒤따르는 쉼표 등도 함께) 뺀다"""
    joined = "".join(w.text for w in words)
    lowered = _lower(joined)
    spans = []
    for match in _CJK_PHRASE.finditer(lowered):
        after = lowered[match.end():]
        delimiter = _CJK_DELIMITERS.match(after).group()
        if after[len(delimiter):len(delimiter) + 1] in tuple(REACTION_MARKS):
            continue
        phrase = match.group()
        if _collapse(phrase) in plain or (phrase + delimiter[:1]).replace("…", "...") in exact:
            spans.append((match.start(), match.end() + len(delimiter), ""))
    return _replace_spans(words, spans, "") if spans else words


# ── 반복어 (말 더듬) ───────────────────────────────────────────────


def _is_short(text: str) -> bool:
    """말 더듬으로 볼 만큼 짧은 낱말: 한글·한자·가나 한 글자, 알파벳 두 글자까지"""
    if not text or not text.isalpha():
        return False
    if all(is_syllable_char(c) for c in text):
        return len(text) == 1
    return len(text) <= 2


def remove_repeats(words: list[Word]) -> list[Word]:
    """짧은 낱말을 되풀이한 것을 하나로: "뭐 뭐 뭐?" → "뭐?", "I I think" → "I think".
    두 번 이상 되풀이한 뒤 그것으로 시작하는 낱말이 오면 모두 뺀다: "그 그 그래서" → "그래서".
    긴 낱말의 되풀이("맞아 맞아", "간다 간다")는 강조라서 그대로 둔다.
    남는 낱말은 되풀이가 시작된 때부터 보인다 (말을 시작한 때 자막이 나오도록)."""
    result: list[Word] = []
    i = 0
    while i < len(words):
        key = _lower(core(words[i].text))
        k = i
        if _is_short(key):
            while k + 1 < len(words) and _lower(core(words[k + 1].text)) == key:
                k += 1
        if k == i:
            result.append(words[i])
            i += 1
            continue
        start = words[i].start
        following = words[k + 1] if k + 1 < len(words) else None
        next_key = _lower(core(following.text)) if following else ""
        if following is not None and len(next_key) > len(key) and next_key.startswith(key):
            result.append(Word(following.text, start, following.end, following.score))
            i = k + 2
        else:
            last = words[k]  # 마지막 것을 남긴다 (그 낱말의 부호 '?' 를 살리려고)
            result.append(Word(last.text, start, last.end, last.score))
            i = k + 1
    return result


# ── 숫자 표기 (한국어) ─────────────────────────────────────────────


def convert_numbers(words: list[Word], style: str) -> list[Word]:
    if style == "digits":
        for i, j, text in reversed(numbers_ko.to_digits([w.text for w in words])):
            words = _replace(words, i, j, text, " ")
    elif style == "hangul":
        for k in reversed(range(len(words))):
            following = words[k + 1].text if k + 1 < len(words) else None
            text = numbers_ko.to_hangul(words[k].text, following)
            if text is not None and text != words[k].text:
                words = _replace(words, k, k + 1, text, " ")
    return words


# ── 찾아 바꾸기 목록 ───────────────────────────────────────────────


def apply_replacements(words: list[Word], rules: list[Replacement], joiner: str = " ") -> list[Word]:
    """목록의 위에서부터 차례로: 찾을 말과 글자가 정확히 같은 곳을 바꾼다 (낱말 일부도, 띄어쓰기를 넘어서도)."""
    for rule in rules:
        joined = joiner.join(w.text for w in words)
        spans = [(a, b, rule.replace) for a, b in _find_all(joined, rule.find)]
        if spans:
            words = _replace_spans(words, spans, joiner)
    return words


# ── 비속어 ─────────────────────────────────────────────────────────


def find_profanity(text: str, profanity: list[str], exceptions: list[str]) -> list[tuple[int, int]]:
    """비속어가 있는 곳 [(시작, 끝)] — 대소문자 구분 없음, 예외 낱말 안에 있는 것은 뺀다. 겹치면 합친다."""
    lowered = _lower(text)
    allowed = [span for entry in exceptions for span in _find_all(lowered, _lower(entry.strip()))]
    hits = sorted(
        (a, b) for entry in profanity for a, b in _find_all(lowered, _lower(entry.strip()))
        if not any(x <= a and b <= y for x, y in allowed)
    )
    merged: list[list[int]] = []
    for a, b in hits:
        if merged and a <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    return [(a, b) for a, b in merged]


def filter_profanity(words: list[Word], profanity: list[str], exceptions: list[str], mode: str,
                     joiner: str = " ") -> list[Word]:
    """mask: 비속어 글자를 * 로 ("씨발놈아" → "**놈아"). remove: 비속어가 든 낱말을 통째로 뺀다
    (띄어쓰기가 없는 언어는 그 글자만)."""
    joined = joiner.join(w.text for w in words)
    hits = find_profanity(joined, profanity, exceptions)
    if not hits:
        return words
    if mode == "mask":
        spans = [(a, b, "".join(c if c.isspace() else "*" for c in joined[a:b])) for a, b in hits]
        return _replace_spans(words, spans, joiner)
    if joiner:  # 비속어가 걸친 낱말을 통째로
        offsets = _offsets(words, joiner)
        drop = {k for k, (o, w) in enumerate(zip(offsets, words)) if any(o < b and a < o + len(w.text) for a, b in hits)}
        return _drop_words(words, drop)
    return _replace_spans(words, [(a, b, "") for a, b in hits], joiner)
