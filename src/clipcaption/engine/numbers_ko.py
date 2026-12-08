"""한국어 숫자 표기 바꾸기 (SPEC.md 4.1 텍스트 정리 '숫자 표기') — 한국어 자막에만 쓴다.

한글 숫자는 흔한 낱말과 겹치는 것이 많아서('이 분', '이번', '구분', '백골', '만일', '열기', '세대')
확실히 숫자인 것만 바꾼다:

아라비아 숫자로 (to_digits):
  - 한자어 숫자 두 글자 이상 + 단위 글자(십·백·천·만·억·조)가 들어 있는 것: "삼십" → 30, "이백오십" → 250
    (뒤에 단위 명사·조사가 붙어도 됨: "삼십분" "삼십이야"). "삼만 오천"처럼 만 단위로 띄어 쓴 것은 합친다.
  - 단위 글자 하나("십" "백" "천" "만")는 뒤에 단위 명사가 올 때만: "백 원" → "100원"
  - 고유어 숫자(한·두·세·네·다섯 … 아흔아홉)는 뒤에 단위 명사가 올 때만: "두 개" → "2개", "스물다섯 살" → "25살"
    (붙여 쓴 "두개"는 개·명·마리·살·시간·가지·번째만 — '세대' '한시' 같은 낱말이 있어서)
  - 바꾸지 않는 것: 한 글자 한자어 숫자("삼 층" — '이 분'과 구별할 수 없음), 단위 명사 없는 고유어("하나도"),
    '번'("한 번 해 봐"의 '한 번'은 숫자가 아님)
  - 만 이상은 만 단위로 띄어 쓴다 (국립국어원 표기): 35000 → "3만 5000"
한글로 (to_hangul):
  - 숫자로 시작하고 뒤가 한글(단위 명사·조사)이거나 없는 낱말: "30분" → "삼십 분", "3개" → "세 개",
    "25살" → "스물다섯 살", "3시" → "세 시"(12시까지), "1번" → "일 번", "6월" → "유월"
  - 소수("3.5"), 0으로 시작하는 번호("007"), 뒤가 한글이 아닌 것("3D", "50%")은 그대로
"""

from __future__ import annotations

import re

SINO_DIGITS = {"영": 0, "공": 0, "일": 1, "이": 2, "삼": 3, "사": 4, "오": 5, "육": 6, "륙": 6, "칠": 7, "팔": 8, "구": 9}
SMALL_UNITS = {"십": 10, "백": 100, "천": 1000}
LARGE_UNITS = {"만": 10**4, "억": 10**8, "조": 10**12}

NATIVE_TENS = {"열": 10, "스물": 20, "스무": 20, "서른": 30, "마흔": 40, "쉰": 50, "예순": 60, "일흔": 70, "여든": 80,
               "아흔": 90}
NATIVE_ONES = {"하나": 1, "한": 1, "둘": 2, "두": 2, "셋": 3, "세": 3, "넷": 4, "네": 4, "다섯": 5, "여섯": 6,
               "일곱": 7, "여덟": 8, "아홉": 9}

# 고유어 숫자와 함께 쓰는 단위 명사 (한글로 바꿀 때 1~99 는 고유어로 읽음: 3개 → 세 개)
NATIVE_COUNTERS = ("번째", "시간", "마리", "가지", "군데", "그릇", "켤레", "개", "명", "살", "시", "달", "잔", "병",
                   "권", "장", "곳", "대", "벌")
# 붙여 써도 숫자로 보는 것 ("두개"). '세대' '한시' '한잔해' 같은 낱말 때문에 나머지는 띄어 썼을 때만
NATIVE_ATTACHED_OK = ("번째", "시간", "마리", "가지", "개", "명", "살")
# 한자어 숫자와 함께 쓰는 단위 명사 (+ 위의 것 전부)
SINO_COUNTERS = ("킬로미터", "킬로그램", "퍼센트", "개월", "킬로", "미터", "그램", "센티", "레벨", "단계", "골드",
                 "프로", "원", "분", "초", "년", "월", "일", "층", "등", "위", "회", "점", "번", "주", "호", "배",
                 "렙", "판", "킬")
ALL_COUNTERS = tuple(sorted(set(NATIVE_COUNTERS) | set(SINO_COUNTERS), key=len, reverse=True))

# 숫자 바로 뒤에 붙는 조사·어미의 첫 글자 ("30이야", "100에서", "3만큼")
_PARTICLE_START = frozenset("이가은는을를의에로으도만까부나랑하와과쯤정씩야예째인입요죠지네다엔")
_HANGUL = re.compile(r"[가-힣]*")
_TRAILING = re.compile(r"[^0-9A-Za-z가-힣]+$")  # 낱말 끝의 문장부호 ("30분이야?" 의 ?)


# ── 읽기 ──


def parse_sino(text: str) -> int | None:
    """한자어 숫자 → 값 ("삼십오" → 35, "이천이십육" → 2026, "삼만오천" → 35000). 숫자가 아니면 None."""
    if not text:
        return None
    total, group, digit = 0, 0, None
    last_small, last_large = 10**5, 10**13
    for char in text:
        if char in SINO_DIGITS:
            if digit is not None:  # 숫자 두 개가 잇달아 ("삼일", "사이") — 숫자가 아님
                return None
            digit = SINO_DIGITS[char]
        elif char in SMALL_UNITS:
            unit = SMALL_UNITS[char]
            if unit >= last_small or digit == 0:
                return None
            group += (digit or 1) * unit
            digit, last_small = None, unit
        elif char in LARGE_UNITS:
            unit = LARGE_UNITS[char]
            if unit >= last_large:
                return None
            total += (group + (digit or 0) or 1) * unit
            group, digit, last_small, last_large = 0, None, 10**5, unit
        else:
            return None
    return total + group + (digit or 0)


def parse_native(text: str) -> int | None:
    """고유어 숫자 → 값 ("스물다섯" → 25, "두" → 2, "열한" → 11). 숫자가 아니면 None."""
    tens, rest = 0, text
    for word, value in sorted(NATIVE_TENS.items(), key=lambda kv: -len(kv[0])):
        if text.startswith(word):
            tens, rest = value, text[len(word):]
            if word == "스무" and rest:  # '스무'는 홀로만 (스물다섯)
                return None
            break
    if not rest:
        return tens or None
    ones = NATIVE_ONES.get(rest)
    return tens + ones if ones else None


def _has_unit(text: str) -> bool:
    return any(c in SMALL_UNITS or c in LARGE_UNITS for c in text)


def _particle_rest(rest: str) -> bool:
    """숫자 뒤에 붙어도 되는 것: 없음, 또는 조사·어미 (짧은 한글)"""
    return rest == "" or (len(rest) <= 4 and rest[0] in _PARTICLE_START and _HANGUL.fullmatch(rest) is not None)


def _counter(rest: str, counters) -> str | None:
    """rest 가 단위 명사(+조사)로 시작하면 그 단위 명사"""
    for counter in counters:
        if rest.startswith(counter) and _particle_rest(rest[len(counter):]):
            return counter
    return None


# ── 아라비아 숫자로 ──


def format_digits(value: int) -> str:
    """35000 → "3만 5000", 120000000 → "1억 2000만", 2026 → "2026" (만 단위로 띄어 씀)"""
    if value < 10**4:
        return str(value)
    parts = []
    for unit, name in ((10**12, "조"), (10**8, "억"), (10**4, "만")):
        if value >= unit:
            parts.append(f"{value // unit}{name}")
            value %= unit
    if value:
        parts.append(str(value))
    return " ".join(parts)


def _split_number(word: str):
    """낱말 앞부분의 숫자 → (값, 숫자 글자, 나머지, 고유어인가). 숫자로 시작하지 않으면 None. 긴 것부터 본다."""
    for end in range(len(word), 0, -1):
        head, rest = word[:end], word[end:]
        value = parse_sino(head)
        if value is not None:
            return value, head, rest, False
        value = parse_native(head)
        if value is not None:
            return value, head, rest, True
    return None


def to_digits(words: list[str]) -> list[tuple[int, int, str]]:
    """한글 숫자 → 아라비아 숫자. 바꿀 곳을 [(시작 낱말, 끝 낱말(포함 안 함), 새 글자)] 로 돌려준다.
    낱말 끝의 문장부호는 그대로 둔다."""
    edits = []
    i = 0
    while i < len(words):
        found = _number_at(words, i)
        if found is None:
            i += 1
            continue
        end, text = found
        edits.append((i, end, text))
        i = end
    return edits


def _strip_trailing(word: str) -> tuple[str, str]:
    match = _TRAILING.search(word)
    return (word[: match.start()], match.group()) if match else (word, "")


def _number_at(words: list[str], i: int):
    core, tail = _strip_trailing(words[i])
    split = _split_number(core)
    if split is None:
        return None
    value, head, rest, native = split
    nxt = i + 1
    if native:
        counter = _counter(rest, NATIVE_ATTACHED_OK) if rest else None
        if rest and counter is None:
            return None
        if not rest:  # 단위 명사가 다음 낱말이어야 한다 ("두 개")
            if tail or nxt >= len(words):
                return None
            next_core, next_tail = _strip_trailing(words[nxt])
            if _counter(next_core, NATIVE_COUNTERS) is None:
                return None
            return nxt + 1, f"{value}{next_core}{next_tail}"
        return nxt, f"{value}{rest}{tail}"

    if head[0] in LARGE_UNITS and len(head) > 1:  # '만일'(혹시) 같은 낱말
        return None
    # 단위 글자 바로 뒤의 '일'은 날짜로 본다: "백일" → 100일 (101 이 아님), "십일" → 10일
    if len(head) >= 2 and head[-1] == "일" and (head[-2] in SMALL_UNITS or head[-2] in LARGE_UNITS):
        value, head, rest = value - 1, head[:-1], "일" + rest
    # 한자어: 두 글자 이상 + 단위 글자, 또는 단위 글자 하나 + 단위 명사
    long_number = len(head) >= 2 and _has_unit(head)
    if not long_number and not (head in SMALL_UNITS or head in LARGE_UNITS):
        return None
    if rest:
        if not (_counter(rest, ALL_COUNTERS) or (long_number and _particle_rest(rest))):
            return None
        return nxt, f"{format_digits(value)}{rest}{tail}"
    # 만 단위로 띄어 쓴 다음 낱말 합치기 ("삼만 오천")
    while not tail and head[-1] in LARGE_UNITS and nxt < len(words):
        next_core, next_tail = _strip_trailing(words[nxt])
        next_split = _split_number(next_core)
        if next_split is None or next_split[3] or next_split[0] >= LARGE_UNITS[head[-1]] or not _has_unit_or_digit(next_split[1]):
            break
        value += next_split[0]
        head, rest, tail = next_split[1], next_split[2], next_tail
        nxt += 1
        if rest:
            if not (_counter(rest, ALL_COUNTERS) or _particle_rest(rest)):
                return None
            return nxt, f"{format_digits(value)}{rest}{tail}"
    if not tail and nxt < len(words):  # 다음 낱말이 단위 명사면 붙인다 ("삼십 분" → "30분")
        next_core, next_tail = _strip_trailing(words[nxt])
        if _counter(next_core, ALL_COUNTERS):
            return nxt + 1, f"{format_digits(value)}{next_core}{next_tail}"
    if not long_number:  # 단위 글자 하나는 단위 명사가 있어야 숫자
        return None
    return nxt, f"{format_digits(value)}{tail}"


def _has_unit_or_digit(head: str) -> bool:
    return bool(head) and all(c in SINO_DIGITS or c in SMALL_UNITS or c in LARGE_UNITS for c in head)


# ── 한글로 ──

_DIGIT_NAMES = "영일이삼사오육칠팔구"
_NATIVE_TENS_READ = {1: "열", 2: "스물", 3: "서른", 4: "마흔", 5: "쉰", 6: "예순", 7: "일흔", 8: "여든", 9: "아흔"}
_NATIVE_ONES_READ = {1: "한", 2: "두", 3: "세", 4: "네", 5: "다섯", 6: "여섯", 7: "일곱", 8: "여덟", 9: "아홉"}
_MONTHS = {6: "유", 10: "시"}  # 유월, 시월
_NUMBER = re.compile(r"(\d{1,3}(?:,\d{3})+|\d+)(.*)", re.S)
_SENTENCE_MARKS = frozenset(".,?!…~。、，？！\"'”’)]}」』")


def sino_reading(value: int) -> str:
    """35000 → "삼만 오천", 2026 → "이천이십육", 10 → "십", 10000 → "만" """
    if value == 0:
        return "영"
    parts = []
    for unit, name in ((10**12, "조"), (10**8, "억"), (10**4, "만"), (1, "")):
        group = value // unit % 10**4
        if not group:
            continue
        text = ""
        for size, unit_name in ((1000, "천"), (100, "백"), (10, "십")):
            digit = group // size % 10
            if digit:
                text += ("" if digit == 1 else _DIGIT_NAMES[digit]) + unit_name
        if group % 10:
            text += _DIGIT_NAMES[group % 10]
        if name == "만" and group == 1 and not parts:
            text = ""  # "일만" 이 아니라 "만"
        parts.append(text + name)
    return " ".join(parts)


def native_reading(value: int) -> str:
    """1~99 를 단위 명사 앞에 쓰는 고유어로: 3 → "세", 20 → "스무", 25 → "스물다섯" """
    tens, ones = divmod(value, 10)
    if tens == 2 and not ones:
        return "스무"
    return _NATIVE_TENS_READ.get(tens, "") + _NATIVE_ONES_READ.get(ones, "")


def to_hangul(word: str, next_word: str | None = None) -> str | None:
    """숫자로 시작하는 낱말 → 한글 읽기 ("30분이야?" → "삼십 분이야?"). 바꿀 수 없으면 None.
    next_word: 바로 뒤 낱말 — 숫자만 따로 쓴 "3 개" 도 "세 개" 로 읽으려고 본다."""
    core, tail = _strip_trailing(word)
    match = _NUMBER.fullmatch(core)
    if match is None or not set(tail) <= _SENTENCE_MARKS:  # "50%" 처럼 기호가 붙은 것은 그대로
        return None
    digits, rest = match.group(1), match.group(2)
    if _HANGUL.fullmatch(rest) is None or (len(digits) > 1 and digits.startswith("0")):
        return None
    value = int(digits.replace(",", ""))
    if value > 10**16:
        return None
    if not rest and not tail and next_word:  # 단위 명사를 띄어 쓴 것 ("3 개" → "세 개")
        native = _counter(_strip_trailing(next_word.strip())[0], NATIVE_COUNTERS)
        if native and 1 <= value <= 99 and not (native == "시" and value > 12):
            return "첫" if native == "번째" and value == 1 else native_reading(value)
    native = _counter(rest, NATIVE_COUNTERS)
    if native and 1 <= value <= 99 and not (native == "시" and value > 12):
        if native == "번째" and value == 1:
            return f"첫 {rest}{tail}"
        return f"{native_reading(value)} {rest}{tail}"
    counter = _counter(rest, ALL_COUNTERS)
    if counter == "월" and 1 <= value <= 12:  # 달 이름은 붙여 쓴다 (유월, 시월)
        return f"{_MONTHS.get(value, sino_reading(value))}{rest}{tail}"
    if counter:
        return f"{sino_reading(value)} {rest}{tail}"
    return f"{sino_reading(value)}{rest}{tail}"
