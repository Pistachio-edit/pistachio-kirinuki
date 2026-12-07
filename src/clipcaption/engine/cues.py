"""인식 결과(단어별 시간) → 자막 블록.

2단계는 기본 규칙만 둔다:
  - AI 가 비정상적으로 길게 늘여 놓은 단어는 말소리 구간에 맞춰 줄인다
  - 문장(구간)이 바뀌거나, 말 사이가 일정 시간 이상 비면 새 자막
  - 한 자막 = 최대 줄 수 × 줄당 글자 수 이하. 길면 비슷한 길이로 나눈다
  - 줄바꿈은 단어 사이에서만, 두 줄이면 길이를 비슷하게
  - 자막끼리 겹치지 않게, 너무 짧게 깜빡이지 않게
3-1단계에서 이 규칙들을 옵션(글자 수, 줄 수, 여분, 이어 붙이기, 프레임 맞춤 …)으로 넓힌다.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

from clipcaption.engine.transcript import Segment, Transcript, Word

# 언어별 기본 줄당 글자 수 (넷플릭스 자막 기준과 비슷한 값). 없는 언어는 DEFAULT_MAX_CHARS.
DEFAULT_MAX_CHARS_BY_LANGUAGE = {"ko": 16, "ja": 13, "zh": 16, "yue": 16}
DEFAULT_MAX_CHARS = 42


@dataclass
class Cue:
    start: float
    end: float
    text: str  # 줄바꿈은 "\n"


@dataclass(frozen=True)
class CueOptions:
    max_chars_per_line: int | None = None  # None → 언어별 기본값
    max_lines: int = 2
    pause_split: float = 1.0  # 말 사이가 이 초 이상 비면 새 자막
    # 자막이 최소 이 초는 보이게 (다음 자막과 겹치지 않는 범위에서). 단어 정렬은 단어를 0.2초 안팎으로
    # 짧게 잡아서, 이게 없으면 짧은 말("오케이")의 자막이 읽기도 전에 사라진다.
    min_duration: float = 1.0


def default_max_chars(language: str | None) -> int:
    return DEFAULT_MAX_CHARS_BY_LANGUAGE.get(language or "", DEFAULT_MAX_CHARS)


# ── 단어 시간 채우기 ──────────────────────────────────────────────


def _spread(texts: list[str], start: float, end: float) -> list[Word]:
    """시간이 없는 글자 조각들에 start~end 를 글자 수 비율로 나눠 준다"""
    weights = [max(1, len(t)) for t in texts]
    total = sum(weights)
    words, t = [], start
    for text, weight in zip(texts, weights):
        step = (end - start) * weight / total
        words.append(Word(text, round(t, 3), round(t + step, 3)))
        t += step
    return words


def _split_text(text: str, joiner: str) -> list[str]:
    return [c for c in text if not c.isspace()] if joiner == "" else text.split()


def timed_words(segment: Segment, joiner: str = " ") -> list[Word]:
    """구간의 단어 목록 — 모든 단어에 시작·끝 시간이 있게 채운다.

    정렬에 실패한 단어(숫자 등)는 앞뒤 단어 사이 시간을 나눠 갖는다.
    단어 정보가 아예 없으면 구간 시간을 글자 수 비율로 나눈다. 시간을 전혀 알 수 없으면 빈 목록.
    """
    words = [w for w in segment.words if w.text.strip()]
    if not any(w.has_time for w in words):
        if segment.start is None or segment.end is None or segment.end <= segment.start:
            return []
        texts = [w.text.strip() for w in words] or _split_text(segment.text, joiner)
        return _spread(texts, segment.start, segment.end) if texts else []

    filled: list[Word] = []
    i = 0
    while i < len(words):
        word = words[i]
        if word.has_time:
            filled.append(Word(word.text.strip(), word.start, max(word.end, word.start), word.score))
            i += 1
            continue
        # 시간이 없는 단어들이 이어진 구간 [i, j)
        j = i
        while j < len(words) and not words[j].has_time:
            j += 1
        left = filled[-1].end if filled else segment.start
        right = words[j].start if j < len(words) else segment.end
        if left is None:
            left = right
        if right is None or right < left:
            right = left
        filled.extend(_spread([w.text.strip() for w in words[i:j]], left, right))
        i = j
    return filled


# ── 늘어진 단어 고치기 ───────────────────────────────────────────
#
# WhisperX 의 단어 정렬은 게임 소리·음악이 섞인 곳에서 단어 하나를 몇 초~수십 초로 늘여 놓을 때가 있다
# (특히 문장의 마지막 단어 끝이 다음 말소리 직전까지 늘어남). 그대로 두면 자막이 말이 끝난 뒤에도
# 오래 남는다. 사람이 그 단어를 말하는 데 걸릴 수 있는 시간보다 길면 줄인다.
#   - 위치: 단어 안에서 말소리(VAD)가 처음 나오는 곳. 말소리 정보가 없으면 단어의 시작은 그대로 둔다.
#     (2단계 테스트 영상에서 늘어진 단어 30개 대부분이 시작은 맞고 끝만 늘어나 있었다)
#   - 길이: 그 말소리 구간의 끝과 '말할 수 있는 최대 시간' 중 짧은 쪽.

MIN_WORD_LIMIT = 1.0  # 아무리 짧은 단어라도 이 정도는 허용 (감탄사를 길게 끄는 경우)


def _is_syllable_char(char: str) -> bool:
    """글자 하나가 한 음절쯤 되는 문자 (한글·한자·가나)"""
    code = ord(char)
    return (
        0xAC00 <= code <= 0xD7A3  # 한글 음절
        or 0x3040 <= code <= 0x30FF  # 히라가나·가타카나
        or 0x4E00 <= code <= 0x9FFF  # 한자
        or 0x3400 <= code <= 0x4DBF
    )


def max_word_duration(text: str) -> float:
    """이 단어를 말하는 데 걸릴 수 있는 넉넉한 최대 시간(초): 0.8초 + 음절 문자 0.4초씩, 알파벳 등 0.1초씩.
    (보통 말하기는 한국어 초당 5~7음절이라 이보다 훨씬 짧다. 감탄사를 길게 끄는 경우까지 넉넉히 둔 값)"""
    spoken = sum(0.4 if _is_syllable_char(c) else 0.1 for c in text if c.isalnum())
    return max(MIN_WORD_LIMIT, 0.8 + spoken)


def fix_stretched_words(words: list[Word], speech: list[tuple[float, float]]) -> list[Word]:
    fixed: list[Word] = []
    for word in words:
        limit = max_word_duration(word.text)
        if word.end - word.start <= limit:
            fixed.append(word)
            continue
        start = word.start
        end = word.start + limit
        inside = [(max(a, word.start), min(b, word.end)) for a, b in speech if b > word.start and a < word.end]
        if inside:
            start, speech_end = inside[0]
            end = min(speech_end, start + limit)
        fixed.append(Word(word.text, round(start, 3), round(max(end, start), 3), word.score))
    return fixed


# ── 나누기 ────────────────────────────────────────────────────────


def _join(texts: list[str], joiner: str) -> str:
    return joiner.join(texts)


def _balanced_breaks(
    lengths: list[int], limit: int, joiner_len: int, fits: Callable[[int, int], bool] | None = None
) -> list[int]:
    """단어 길이 목록을 limit 글자 이하 묶음으로, 묶음 길이가 비슷하도록 나눈다.
    반환: 각 묶음의 시작 위치 목록. (한 단어가 limit 보다 길면 그 단어 혼자 한 묶음)
    fits(a, b): 단어 a..b-1 을 한 묶음으로 해도 되는지 추가로 따질 때.

    방법: 묶음 수를 최소로 하면서, 그 안에서 묶음 길이의 차이를 가장 작게 하는 나누기를 고른다.
    """
    n = len(lengths)
    if n == 0:
        return []

    def width(a: int, b: int) -> int:  # 단어 a..b-1 을 한 묶음으로 했을 때 글자 수
        return sum(lengths[a:b]) + joiner_len * (b - a - 1)

    # best[i] = (묶음 수, 길이 차이 벌점, 다음 묶음 시작) — 단어 i 부터 끝까지
    inf = (math.inf, math.inf, -1)
    best = [inf] * (n + 1)
    best[n] = (0, 0, n)
    for a in range(n - 1, -1, -1):
        for b in range(a + 1, n + 1):
            w = width(a, b)
            single = b == a + 1
            if w > limit and not single:
                break
            if fits is not None and not single and not fits(a, b):
                continue
            count, penalty, _ = best[b]
            candidate = (count + 1, penalty + (limit - min(w, limit)) ** 2, b)
            if candidate[:2] < best[a][:2]:
                best[a] = candidate
    breaks, a = [], 0
    while a < n:
        breaks.append(a)
        a = best[a][2]
    return breaks


def _groups(items: list, breaks: list[int]) -> list[list]:
    bounds = breaks + [len(items)]
    return [items[bounds[k]:bounds[k + 1]] for k in range(len(breaks))]


def wrap_lines(texts: list[str], max_chars: int, max_lines: int, joiner: str = " ") -> str:
    """단어들을 줄당 max_chars 이하로 줄바꿈한다. 두 줄 이상이면 줄 길이를 비슷하게.
    max_lines 안에 다 들어가지 않으면 마지막 줄에 이어 붙인다 (내용을 버리지 않는다)."""
    lines = [_join(g, joiner) for g in _groups(texts, _balanced_breaks([len(t) for t in texts], max_chars, len(joiner)))]
    if len(lines) > max_lines:
        lines = lines[: max_lines - 1] + [joiner.join(lines[max_lines - 1:])]
    return "\n".join(lines)


def split_words(
    words: list[Word], max_chars: int, max_lines: int, pause_split: float, joiner: str = " "
) -> list[list[Word]]:
    """한 구간의 단어들을 자막 하나 분량으로 나눈다: 먼저 긴 쉼에서 끊고, 그래도 길면 비슷한 길이로.
    자막 하나는 줄당 max_chars 글자로 줄바꿈했을 때 max_lines 줄 안에 들어가야 한다."""
    runs: list[list[Word]] = []
    for word in words:
        if runs and word.start - runs[-1][-1].end < pause_split:
            runs[-1].append(word)
        else:
            runs.append([word])
    chunks: list[list[Word]] = []
    for run in runs:
        lengths = [len(w.text) for w in run]

        def fits(a: int, b: int) -> bool:
            return len(_balanced_breaks(lengths[a:b], max_chars, len(joiner))) <= max_lines

        breaks = _balanced_breaks(lengths, max_chars * max_lines + len(joiner) * (max_lines - 1), len(joiner), fits)
        chunks.extend(_groups(run, breaks))
    return chunks


# ── 시간 정리 ─────────────────────────────────────────────────────


def fix_timing(cues: list[Cue], min_duration: float) -> list[Cue]:
    """시간 순서로 정렬하고, 너무 짧은 자막은 늘리고, 겹치는 자막은 앞 자막의 끝을 당긴다."""
    cues = sorted(cues, key=lambda c: (c.start, c.end))
    for k, cue in enumerate(cues):
        next_start = cues[k + 1].start if k + 1 < len(cues) else math.inf
        end = max(cue.end, cue.start + min_duration)
        end = min(end, next_start)
        if end <= cue.start:  # 다음 자막과 시작이 같을 만큼 붙어 있으면 아주 짧게라도 보이게
            end = cue.start + 0.001
        cue.start = round(cue.start, 3)
        cue.end = round(end, 3)
    return cues


def build_cues(transcript: Transcript, options: CueOptions = CueOptions()) -> list[Cue]:
    joiner = "" if transcript.joins_without_spaces else " "
    max_line = options.max_chars_per_line or default_max_chars(transcript.language)
    max_lines = max(1, options.max_lines)
    cues: list[Cue] = []
    for segment in transcript.segments:
        words = fix_stretched_words(timed_words(segment, joiner), transcript.speech)
        for chunk in split_words(words, max_line, max_lines, options.pause_split, joiner):
            text = wrap_lines([w.text for w in chunk], max_line, max_lines, joiner)
            if text.strip():
                cues.append(Cue(chunk[0].start, chunk[-1].end, text))
    return fix_timing(cues, options.min_duration)
