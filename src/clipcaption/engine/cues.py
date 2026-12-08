"""인식 결과(단어별 시간) → 자막 블록 (SPEC.md 4.1).

흐름:
  1. 단어 시간 채우기 — 정렬에 실패한 단어(숫자 등)에 앞뒤 시간을 나눠 줌
  2. 늘어진 단어 고치기 — AI 가 비정상적으로 길게 늘여 놓은 단어를 말소리 구간에 맞춰 줄임 (2단계)
  3. 낱말 만들기 — 문장부호 옵션 적용 (punctuation.py). 문장 끝은 빼기 전의 부호로 판단
  4. 반드시 끊는 곳 — 말이 오래 끊긴 곳, (문장 단위 분리를 켜면) 문장 끝
  5. 자막 하나 분량으로 나누기 — 글자 수·줄 수(숏폼이면 단어 수)·최대 표시 시간 안에서,
     자막 수를 가장 적게 + 길이를 비슷하게 + 끊기 좋은 자리 (linebreak.py)
  6. 줄바꿈 — 같은 방법으로 줄을 나눔 (줄 길이 균형을 끄면 윗줄부터 채움)
  7. 시간 정리 — 여분, 최소·최대 표시 시간, 읽기 속도, 이어 붙이기, 프레임 맞춤, 최소 간격 (timing.py)
옵션과 기본값은 options.py.
"""

from __future__ import annotations

from dataclasses import dataclass

from clipcaption.engine import linebreak
from clipcaption.engine.options import CueOptions
from clipcaption.engine.punctuation import ends_sentence, is_punctuation_only, remove_marks
from clipcaption.engine.transcript import Segment, Transcript, Word

__all__ = ["Cue", "CueOptions", "build_cues", "default_max_chars", "timed_words", "fix_stretched_words", "wrap_lines"]

# 언어별 기본 줄당 글자 수 (넷플릭스 자막 기준과 비슷한 값). 없는 언어는 DEFAULT_MAX_CHARS.
DEFAULT_MAX_CHARS_BY_LANGUAGE = {"ko": 16, "ja": 13, "zh": 16, "yue": 16}
DEFAULT_MAX_CHARS = 42


@dataclass
class Cue:
    start: float
    end: float
    text: str  # 줄바꿈은 "\n"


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


# ── 낱말 만들기 ───────────────────────────────────────────────────

# 숏폼 모드에서 띄어쓰기가 없는 언어(일본어·중국어 등)는 1단어를 이 글자 수로 친다
SHORTFORM_CHARS_PER_WORD = 4


@dataclass
class Token:
    """자막에 들어갈 낱말 하나 (띄어쓰기가 없는 언어는 글자 하나)"""

    text: str  # 화면에 보일 글자 (문장부호 옵션 적용 후)
    raw: str  # AI 가 낸 원래 글자 (문장 끝·끊을 자리 판단용)
    start: float
    end: float
    segment: int  # 몇 번째 문장(Whisper 가 나눈 구간)인가
    sentence_end: bool = False


def make_tokens(transcript: Transcript, options: CueOptions, joiner: str) -> list[Token]:
    marks = options.removed_marks
    segments = sorted(transcript.segments, key=lambda s: (s.start is None, s.start or 0.0))
    tokens: list[Token] = []
    for index, segment in enumerate(segments):
        for word in fix_stretched_words(timed_words(segment, joiner), transcript.speech):
            raw = word.text.strip()
            if not raw:
                continue
            if is_punctuation_only(raw) and tokens and tokens[-1].segment == index:
                # 부호만 따로 온 낱말('?', '。')은 앞 낱말에 붙인다 ("그래 ?" 가 되지 않게)
                last = tokens[-1]
                last.raw += raw
                last.text = remove_marks(last.raw, marks)
                last.end = max(last.end, word.end)
                continue
            text = remove_marks(raw, marks)
            if text:
                tokens.append(Token(text, raw, word.start, word.end, index))
        if tokens and tokens[-1].segment == index:
            tokens[-1].sentence_end = True  # Whisper 가 나눈 구간의 끝 = 문장 끝
    for token in tokens:
        token.sentence_end = token.sentence_end or ends_sentence(token.raw)
    return tokens


def _gap(left: Token, right: Token) -> float:
    return max(0.0, right.start - left.end)


def split_runs(tokens: list[Token], options: CueOptions) -> list[list[Token]]:
    """반드시 끊는 곳에서 나눈다: 말이 pause_split 초 이상 끊긴 곳, (문장 단위 분리) 문장 끝"""
    runs: list[list[Token]] = []
    for token in tokens:
        if runs:
            prev = runs[-1][-1]
            hard = token.start - prev.end >= options.pause_split or (options.sentence_split and prev.sentence_end)
            if not hard:
                runs[-1].append(token)
                continue
        runs.append([token])
    return runs


def break_costs(run: list[Token], language: str | None, joins_without_spaces: bool) -> list[float]:
    """costs[k] = 낱말 k 앞에서 끊는 비용 (linebreak.break_cost). costs[0] 은 0."""
    costs = [0.0]
    for left, right in zip(run, run[1:]):
        cost = linebreak.break_cost(left.raw, right.raw, _gap(left, right), language, joins_without_spaces)
        if left.segment != right.segment and not ends_sentence(left.raw):
            cost += linebreak.SENTENCE_END  # 부호가 없어도 Whisper 가 나눈 문장의 끝
        costs.append(cost)
    return costs


# ── 나누기·줄바꿈 ─────────────────────────────────────────────────


@dataclass(frozen=True)
class Layout:
    max_chars: int  # 줄당 최대 글자 수
    max_lines: int
    joiner: str  # 낱말 사이 ("" 또는 " ")
    shortform_words: int | None
    max_duration: float

    @property
    def joiner_len(self) -> int:
        return len(self.joiner)


def split_run(run: list[Token], layout: Layout, costs: list[float] | None) -> list[list[Token]]:
    """끊김 없는 말 한 덩어리를 자막 하나 분량씩 나눈다."""
    if layout.shortform_words:
        if layout.joiner:
            lengths, limit, joiner_len = [1] * len(run), layout.shortform_words, 0
        else:
            lengths = [len(t.text) for t in run]
            limit, joiner_len = layout.shortform_words * SHORTFORM_CHARS_PER_WORD, 0
        line_check = None
    else:
        lengths = [len(t.text) for t in run]
        joiner_len = layout.joiner_len
        limit = layout.max_chars * layout.max_lines + joiner_len * (layout.max_lines - 1)

        def line_check(a: int, b: int) -> bool:
            return linebreak.greedy_count(lengths[a:b], layout.max_chars, joiner_len) <= layout.max_lines

    def allowed(a: int, b: int) -> bool:
        if run[b - 1].end - run[a].start > layout.max_duration:
            return False
        return line_check is None or line_check(a, b)

    breaks = linebreak.best_breaks(lengths, limit, joiner_len, costs, balance=True, allowed=allowed)
    bounds = breaks + [len(run)]
    return [run[bounds[k]:bounds[k + 1]] for k in range(len(breaks))]


def wrap_lines(
    texts: list[str], max_chars: int, max_lines: int, joiner: str = " ",
    costs: list[float] | None = None, balance: bool = True,
) -> str:
    """낱말들을 줄당 max_chars 이하로 줄바꿈한다. balance 면 줄 길이를 비슷하게, 아니면 윗줄부터 채운다.
    max_lines 안에 다 들어가지 않으면 마지막 줄에 이어 붙인다 (내용을 버리지 않는다)."""
    breaks = linebreak.best_breaks([len(t) for t in texts], max_chars, len(joiner), costs, balance=balance)
    bounds = breaks + [len(texts)]
    lines = [joiner.join(texts[bounds[k]:bounds[k + 1]]) for k in range(len(breaks))]
    if len(lines) > max_lines:
        lines = lines[: max_lines - 1] + [joiner.join(lines[max_lines - 1:])]
    return "\n".join(lines)


def build_cues(transcript: Transcript, options: CueOptions = CueOptions()) -> list[Cue]:
    from clipcaption.engine.timing import apply_timing  # timing.py 가 이 파일의 Cue 를 쓰므로 여기서 불러온다

    joiner = "" if transcript.joins_without_spaces else " "
    layout = Layout(
        max_chars=options.max_chars_per_line or default_max_chars(transcript.language),
        max_lines=1 if options.shortform_words else options.max_lines,
        joiner=joiner,
        shortform_words=options.shortform_words,
        max_duration=options.max_duration,
    )
    cues: list[Cue] = []
    for run in split_runs(make_tokens(transcript, options, joiner), options):
        costs = break_costs(run, transcript.language, transcript.joins_without_spaces) if options.natural_breaks else None
        position = 0
        for chunk in split_run(run, layout, costs):
            chunk_costs = None if costs is None else [0.0] + costs[position + 1: position + len(chunk)]
            position += len(chunk)
            texts = [t.text for t in chunk]
            if layout.shortform_words:
                text = joiner.join(texts)
            else:
                text = wrap_lines(texts, layout.max_chars, layout.max_lines, joiner, chunk_costs, options.balance_lines)
            if text.strip():
                cues.append(Cue(min(t.start for t in chunk), max(t.end for t in chunk), text))
    return apply_timing(cues, options)
