"""자연스러운 줄바꿈·자막 나누기 (SPEC.md 4.1 '줄바꿈').

낱말 중간에서는 끊지 않는다 (낱말 사이에서만 끊는다). 그 위에서 '끊을 자리' 마다 점수(비용)를 매긴다:
낮을수록 끊기 좋은 자리.
  - 좋은 자리: 문장 끝(. ? !) 뒤, 쉼표·말줄임표 뒤, 말이 잠깐 쉰 곳, 한국어 연결 어미(-고, -서, -는데 …) 뒤,
    '그리고/그래서' 같은 접속어 앞, 영어 접속사(and, but …) 앞
  - 나쁜 자리: 숫자와 단위 사이(3 | 개), 꾸미는 말 바로 뒤(이 | 게임, 안 | 돼, 같은 | 독물을, 않는 | 몸이),
    붙어 다니는 말(할 | 수, 수 | 있어, 해 | 봐, 술 | 속에, 두꺼비 | 같은, 둥글게 | 말고), 영어 관사·전치사 뒤(the | game),
    일본어·중국어에서 줄 첫머리에 오면 안 되는 글자(、。」ー っ 등) 앞, 여는 괄호 뒤
  - 일본어는 같은 종류 글자(한자-한자, 가나-가나) 사이를 피하고 히라가나 → 한자로 바뀌는 곳을 좋아한다
    (형태소 분석 없이 하는 간단한 방법이라 완벽하지 않다)

나누기(best_breaks)는 '묶음 수(줄 수·자막 수)를 가장 적게' 가 먼저이고, 그 안에서 길이 균형 + 끊을 자리 점수가
가장 좋은 것을 고른다. 그래서 자연스러운 자리를 따르느라 줄이나 자막이 늘어나지는 않는다.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence

from clipcaption.engine.punctuation import CLOSERS, ends_clause, ends_sentence

# 점수 (길이 균형 벌점과 같은 단위: 한 줄 16자 기준으로 남는 글자 수의 제곱 — best_breaks)
BALANCE_SCALE = 256.0
SENTENCE_END = -60.0
CLAUSE_END = -35.0
PAUSE_PER_SECOND = -100.0  # 말이 쉰 시간 1초당 (최대 PAUSE_MAX)
PAUSE_MAX = -40.0
GOOD = -20.0
SLIGHTLY_GOOD = -10.0
SLIGHTLY_BAD = 40.0
BAD = 80.0
LIST_ITEM_CHARS = 4  # 늘어놓은 말 하나로 볼 길이 (부호 빼고)

_PUNCT_STRIP = ".,?!…~。、，．？！;:；：-–—" + CLOSERS + "\"'“‘(（「『"


def _bare(text: str) -> str:
    return text.strip().strip(_PUNCT_STRIP)


# ── 한국어 ──

# 바로 뒤 낱말을 꾸미는 말 — 뒤에서 끊으면 어색하다 (이 | 게임, 안 | 돼)
KO_MODIFIERS = frozenset({
    "이", "그", "저", "요", "이런", "그런", "저런", "요런", "어떤", "무슨", "어느", "모든", "온갖", "각", "몇",
    "한", "두", "세", "새", "첫", "헌", "옛", "딴", "별", "제", "내", "안", "못",
})
# 한 글자 꾸밈말(부사) — 조금 어색하다 (좀 | 해 줘)
KO_SHORT_ADVERBS = frozenset({"좀", "더", "덜", "잘", "꼭", "또", "막", "딱", "확", "쭉", "다", "왜", "꽤", "참", "늘"})
# 앞말에 기대어 쓰는 말(의존 명사) — 앞에서 끊으면 어색하다 (할 | 수, 먹을 | 거야)
_KO_DEPENDENT_BASES = ("수", "것", "거", "줄", "적", "데", "뿐", "듯", "척", "체", "채", "때", "정도", "만큼", "대로", "동안", "중")
_KO_ENDINGS = (
    "", "가", "이", "은", "는", "을", "를", "도", "만", "에", "에서", "에는", "으로", "로", "밖에", "야", "지", "죠",
    "요", "네", "고", "면", "니까", "잖아", "예요", "에요", "이야", "이지", "이죠", "인데", "인가", "인지", "이고",
    "였어", "였다", "였네", "든", "든요", "랑", "처럼", "까지", "문에", "문이야",
)
KO_DEPENDENT = frozenset({base + ending for base in _KO_DEPENDENT_BASES for ending in _KO_ENDINGS}) | frozenset({
    "건", "걸", "게", "건데", "건가", "건지", "걸까", "걸로", "건데요", "게요",
})
# 뒤의 서술어와 붙어 다니는 의존 명사 — 그 사이에서 끊으면 어색하다 (수 | 있어, 거 | 같아, 줄 | 몰랐어).
# '다른 거 | 활성화' 처럼 뒤에 다른 말이 오면 괜찮다.
KO_DEPENDENT_BARE = frozenset({"수", "줄", "적", "척", "체", "듯", "뿐", "거", "것"})
_KO_DEPENDENT_PREDICATES = ("같", "있", "없", "알", "몰", "하", "해", "했", "아니", "이야", "이에", "이다", "인", "일", "이었")
# 보조 용언 — '-어/-고/-지' 뒤에 붙어 다닌다 (해 | 봐, 하고 | 있어, 하지 | 마)
KO_AUXILIARIES = frozenset({
    "보다", "봐", "봐요", "봤어", "봤다", "봤는데", "볼까", "볼게", "보자", "보고", "보니", "보면", "봅시다", "보세요",
    "있어", "있다", "있는", "있고", "있어요", "있었어", "있네", "있지", "있음", "있는데",
    "싶어", "싶다", "싶은", "싶네", "싶어요", "싶었어",
    "주세요", "줘", "줘요", "줬어", "줄게", "주고", "주자", "줄래",
    "버려", "버렸어", "버렸다", "버릴", "놓고", "놔", "놨어", "놓은", "둬", "두고", "뒀어",
    "않아", "않고", "않은", "않을", "않게", "않았어", "말고", "마", "마요", "마세요", "못해", "못하고", "못했어",
})
_KO_AUX_LEFT_ENDINGS = ("어", "아", "여", "해", "워", "와", "고", "게", "지", "러", "봐", "줘", "놔")
# 앞 명사와 붙어 다니는 '하다/되다' (게임 | 하자, 활성화 | 되어있는). 말로 할 때 띄어 쓰는 일이 많다.
_KO_LIGHT_VERB_DOE = ("되", "돼", "됐", "된", "될", "됩")  # '되다' 는 거의 항상 앞 명사에 붙는다
_KO_LIGHT_VERB_HA = ("하", "해", "했", "한", "할", "합")  # '하다' 는 홀로 쓰는 경우도 있어 조금만
_KO_NOT_LIGHT_VERB = frozenset({
    "되게", "하나", "하나도", "하나만", "하나씩", "한번", "한테", "한테서", "한국", "한국어", "하늘", "하지만", "한편",
    "하필", "하루", "한참", "한계", "해외", "한잔", "해가",
})
# 뒤의 말을 꾸미는 꼴(관형형)로 흔히 끝나는 말 — 뒤에서 끊으면 어색하다 (같은 | 독물을, 통하지 않는 | 몸이).
# 형태소 분석 없이 낱말 끝만 보므로 '-은/-는' 하나로는 고르지 않는다 (사람들은 | 처럼 주제를 나타내는 말과 같은 꼴)
_KO_ADNOMINAL_ENDINGS = (
    "같은", "다른", "있는", "없는", "있던", "없던", "않는", "않은", "않던", "하는", "되는", "되던", "했던", "됐던",
    "지닌", "가진", "품은", "많은", "적은", "좋은", "나쁜", "작은", "높은", "낮은", "깊은", "넓은", "새로운", "무서운",
    "어려운", "쉬운", "뜨거운", "차가운", "위험한", "강한", "약한", "이상한", "특별한", "유명한", "기괴한",
)
# 앞 명사에 붙어 자리를 나타내는 말 — 앞에서 끊으면 어색하다 (술 | 속에, 무협지 | 속, 병 | 안에)
_KO_POSITION_BASES = ("속", "안", "밖", "위", "아래", "앞", "뒤", "옆", "사이")
_KO_POSITION_ENDINGS = ("에", "의", "에서", "에는", "으로", "로", "까지", "처럼")
KO_POSITIONS = frozenset({base + ending for base in _KO_POSITION_BASES for ending in _KO_POSITION_ENDINGS} | {"속"}) - {
    "앞으로", "뒤로", "위로", "안으로",  # 홀로 쓰는 말 (앞으로 잘 부탁해)
}
# '-게' 로 뒤의 말을 꾸민다 (둥글게 | 말고). '-ㄹ게'(할게, 기다릴게)는 말끝이라, '이렇게·어떻게'는 뒤에서 끊어도
# 괜찮아서(근데 왜 이렇게 | 다 맘마를 — 3-1단계 사용자 확인) 뺀다
_KO_PROMISE_ENDINGS = ("할게", "줄게", "볼게", "갈게", "올게", "될게", "둘게", "살게", "릴게", "을게", "낼게", "칠게", "울게",
                       "렇게", "떻게")

# 이 말 앞에서 끊으면 좋다 (접속어)
KO_CONJUNCTIONS = frozenset({
    "그리고", "그래서", "그런데", "근데", "그러니까", "그니까", "하지만", "그러면", "그럼", "그래도", "아니면", "또는", "그러나",
})
# 연결 어미 — 이 낱말 뒤에서 끊으면 좋다 (하고 | 나서)
_KO_CONNECTIVE_ENDINGS = ("고", "서", "며", "면", "데", "지만", "니까", "는데", "면서", "거나", "든지", "도록", "려고")
# "서" 로 끝나도 장소 조사(꿈에서, 거기서)는 이어 주는 말이 아니다
_KO_PLACE_PARTICLES = ("에서", "기서")


def _has_hangul(text: str) -> bool:
    return any("가" <= c <= "힣" for c in text)


def _korean_cost(left: str, right: str) -> float:
    lb, rb = _bare(left), _bare(right)
    if not lb or not rb:
        return 0.0
    left_has_mark = _bare(left) != left.strip()  # 부호로 끝나면 꾸밈말이 아니다
    cost = 0.0
    if not left_has_mark:
        if lb in KO_MODIFIERS:
            cost += BAD
        elif lb in KO_SHORT_ADVERBS:
            cost += SLIGHTLY_BAD
        if lb in KO_DEPENDENT_BARE and rb.startswith(_KO_DEPENDENT_PREDICATES):
            cost += BAD
        if len(lb) >= 2 and lb.endswith(_KO_ADNOMINAL_ENDINGS):
            cost += BAD
        elif len(lb) >= 2 and lb.endswith("던"):  # '-던' 은 뒤의 말을 꾸민다 (봤던 | 게임, 하던 | 거)
            cost += SLIGHTLY_BAD
        if (len(lb) >= 3 and lb.endswith("게") and not lb.endswith(_KO_PROMISE_ENDINGS)
                and lb not in KO_DEPENDENT and lb not in _KO_NOT_LIGHT_VERB):
            cost += SLIGHTLY_BAD
        if lb in KO_CONJUNCTIONS:
            cost += SLIGHTLY_BAD
        if rb in KO_AUXILIARIES and lb.endswith(_KO_AUX_LEFT_ENDINGS):
            cost += SLIGHTLY_BAD
        elif (len(lb) >= 2 and lb not in KO_CONJUNCTIONS and lb.endswith(_KO_CONNECTIVE_ENDINGS)
              and not lb.endswith(_KO_PLACE_PARTICLES)):
            cost += SLIGHTLY_GOOD
        if rb not in _KO_NOT_LIGHT_VERB and lb not in KO_MODIFIERS:
            if rb.startswith(_KO_LIGHT_VERB_DOE):
                cost += BAD
            elif rb.startswith(_KO_LIGHT_VERB_HA):
                cost += SLIGHTLY_BAD
    if rb in KO_DEPENDENT or rb in KO_POSITIONS or (rb.startswith("같") and rb != "같이"):
        cost += BAD  # '같은·같아'는 앞 명사에 붙는다 (두꺼비 | 같은 — '같이'는 '함께'로도 써서 뺌)
    if rb in KO_CONJUNCTIONS:
        cost += GOOD
    return cost


# ── 영어 ──

EN_BAD_AFTER = frozenset({
    "a", "an", "the", "to", "of", "in", "on", "at", "for", "with", "by", "from", "into", "onto", "about", "over",
    "my", "your", "his", "her", "its", "our", "their", "this", "that", "these", "those", "mr", "mrs", "ms", "dr",
})
EN_SLIGHTLY_BAD_AFTER = frozenset({
    "i", "you", "he", "she", "we", "they", "it", "is", "are", "was", "were", "be", "been", "am", "will", "would",
    "can", "could", "should", "must", "not", "don't", "can't", "won't", "didn't", "very", "so", "i'm", "it's",
})
EN_GOOD_BEFORE = frozenset({"and", "but", "or", "so", "because", "which", "who", "when", "while", "if", "then"})


def _english_cost(left: str, right: str) -> float:
    if _bare(left) != left.strip():  # 부호로 끝나면 부호 점수만
        return 0.0
    lb, rb = _bare(left).lower(), _bare(right).lower()
    cost = 0.0
    if lb in EN_BAD_AFTER:
        cost += BAD
    elif lb in EN_SLIGHTLY_BAD_AFTER:
        cost += SLIGHTLY_BAD
    if rb in EN_GOOD_BEFORE:
        cost += GOOD
    return cost


# ── 일본어·중국어 (글자 하나씩) ──

# 줄 첫머리에 오면 안 되는 글자 (금칙 처리)
NO_LINE_START = frozenset(
    "、。，．・：；？！?!,.)）」』】〉》〕］｝ーぁぃぅぇぉっゃゅょゎゕゖァィゥェォッャュョヮヵヶ…‥々ゝゞヽヾ"
)
# 줄 끝에 오면 안 되는 글자
NO_LINE_END = frozenset("(（「『【〈《〔［｛")
JA_PARTICLES = frozenset("はがをにでとのもへやかねよなぞさわ")


def _script(char: str) -> str:
    code = ord(char)
    if 0x3040 <= code <= 0x309F:
        return "hiragana"
    if 0x30A0 <= code <= 0x30FF:
        return "katakana"
    if 0x4E00 <= code <= 0x9FFF or 0x3400 <= code <= 0x4DBF:
        return "kanji"
    if char.isdigit():
        return "digit"
    if char.isalpha():
        return "latin"
    return "other"


def _cjk_cost(left: str, right: str, language: str | None) -> float:
    if not left or not right:
        return 0.0
    last, first = left.strip()[-1:], right.strip()[:1]
    if not last or not first:
        return 0.0
    cost = 0.0
    if first in NO_LINE_START or last in NO_LINE_END:
        cost += BAD
    if language == "ja":
        a, b = _script(last), _script(first)
        if a == b and a in ("hiragana", "katakana", "kanji", "latin", "digit"):
            cost += SLIGHTLY_BAD
        elif a == "kanji" and b == "hiragana":  # 送り仮名·조사
            cost += SLIGHTLY_BAD * 0.75
        elif a == "hiragana" and b in ("kanji", "katakana"):
            cost += SLIGHTLY_GOOD * 1.5
        if b == "hiragana" and first in JA_PARTICLES and a != "hiragana":
            cost += SLIGHTLY_BAD * 0.5
    return cost


# ── 전체 ──


def _list_item(word: str) -> bool:
    """쉼표로 끝나는 짧은 말 — 늘어놓은 말의 하나 ("뱀, 전갈, 지네,")"""
    return word.strip().endswith((",", "，", "、")) and 0 < len(_bare(word)) <= LIST_ITEM_CHARS


def break_cost(left: str, right: str, gap: float = 0.0, language: str | None = None, joins_without_spaces: bool = False,
               before: str = "") -> float:
    """낱말 left 와 right 사이에서 끊는 비용 (낮을수록 좋은 자리). gap: 두 낱말 사이 말이 쉰 시간(초).
    left/right 는 문장부호를 빼기 전의 글자. before: left 바로 앞 낱말 (늘어놓은 말 가운데인지 보려고)."""
    cost = 0.0
    if ends_sentence(left):
        cost += SENTENCE_END
    elif not joins_without_spaces and _list_item(left) and (_list_item(right) or _list_item(before)):
        cost += SLIGHTLY_BAD  # 늘어놓은 말 가운데의 쉼표 (뱀, 전갈, | 지네,) — 한 덩어리로 둔다
    elif ends_clause(left):
        cost += CLAUSE_END
    if gap > 0.05:
        cost += max(PAUSE_MAX, PAUSE_PER_SECOND * gap)
    lb, rb = _bare(left), _bare(right)
    if lb[-1:].isdigit() and rb[:1].isalpha() and lb == left.strip():  # 숫자와 단위 사이 (3 | 개)
        cost += BAD
    if joins_without_spaces:
        cost += _cjk_cost(left, right, language)
    elif language == "ko" or (language is None and _has_hangul(left + right)):
        cost += _korean_cost(left, right)
    elif language == "en" or (language is None and left.isascii() and right.isascii()):
        cost += _english_cost(left, right)
    return cost


def greedy_count(lengths: Sequence[int], limit: int, joiner_len: int) -> int:
    """앞에서부터 꽉 채워 나눌 때의 묶음 수 = 나눌 수 있는 가장 적은 묶음 수"""
    count, width = 0, None
    for length in lengths:
        if width is not None and width + joiner_len + length <= limit:
            width += joiner_len + length
        else:
            count += 1
            width = length
    return count


def best_breaks(
    lengths: Sequence[int],
    limit: int,
    joiner_len: int,
    costs: Sequence[float] | None = None,
    balance: bool = True,
    allowed: Callable[[int, int], bool] | None = None,
) -> list[int]:
    """낱말 길이 목록을 limit 글자 이하 묶음(줄 또는 자막)으로 나눈다. 반환: 각 묶음의 시작 위치 목록.

    - 묶음 수를 가장 적게 하는 것이 먼저다. (한 낱말이 limit 보다 길면 그 낱말 혼자 한 묶음)
    - 그 안에서 벌점이 가장 작은 나누기를 고른다:
        balance=True: 묶음마다 (남는 자리 비율)² → 길이가 비슷해짐
        balance=False: 마지막을 뺀 묶음의 남는 자리 비율 → 앞 묶음부터 꽉 채움
      + costs[k]: 낱말 k 앞에서 끊는 비용 (break_cost). costs[0] 은 쓰지 않는다.
    - allowed(a, b): 낱말 a..b-1 을 한 묶음으로 해도 되는지 (줄 수·표시 시간 등 추가 조건).
      b 가 커질수록 더 어려워지는 조건이어야 한다 (안 되면 더 긴 묶음도 안 된다고 보고 멈춘다).
    """
    n = len(lengths)
    if n == 0:
        return []
    prefix = [0]
    for length in lengths:
        prefix.append(prefix[-1] + length)

    def width(a: int, b: int) -> int:
        return prefix[b] - prefix[a] + joiner_len * (b - a - 1)

    inf = (math.inf, math.inf, -1)
    best: list[tuple[float, float, int]] = [inf] * (n + 1)
    best[n] = (0, 0.0, n)
    for a in range(n - 1, -1, -1):
        enter = costs[a] if costs is not None and a > 0 else 0.0
        for b in range(a + 1, n + 1):
            w = width(a, b)
            single = b == a + 1
            if not single and (w > limit or (allowed is not None and not allowed(a, b))):
                break
            # 남는 자리를 줄 길이에 대한 비율로 본다 (한 줄 16자인 한국어든 42자인 영어든 같은 무게로).
            # 16자 줄에서 남는 글자 수의 제곱과 같은 크기가 되도록 BALANCE_SCALE 을 곱한다.
            slack = (limit - min(w, limit)) / limit
            if balance:
                penalty = BALANCE_SCALE * slack * slack
            else:
                penalty = BALANCE_SCALE / 2 * slack if b < n else 0.0
            count, rest, _ = best[b]
            if count == math.inf:
                continue
            candidate = (count + 1, rest + penalty + enter, b)
            if candidate[:2] < best[a][:2]:
                best[a] = candidate
    breaks, a = [], 0
    while a < n:
        breaks.append(a)
        a = best[a][2]
    return breaks
