"""인식 결과(단어별 시간) → 자막 블록 (SPEC.md 4.1).

흐름:
  0. 쓸 문장 고르기 — 말소리가 없는 곳(배경음악·효과음)의 말 빼기, 다시 듣기 후보 고르기 (speechcheck.py, 5단계)
  1. 단어 시간 채우기 — 정렬에 실패한 단어(숫자 등)에 앞뒤 시간을 나눠 줌
  2. 늘어진 단어 고치기 — AI 가 비정상적으로 길게 늘여 놓은 단어를 말소리 구간에 맞춰 줄임 (2단계)
  2-1. 대본 반영 (대본을 넣었을 때 — script.py, 6단계): 대본 그대로 사용이면 말한 대본 문장을 대본 글로 바꾸고,
     대본 참고 교정이면 발음이 비슷하게 틀린 낱말만 대본 글로 고친다
  3. 텍스트 정리 — 소리 태그·추임새·반복어·숫자 표기·찾아 바꾸기·비속어 (textclean.py, 3-2단계)
  4. 낱말 만들기 — 문장부호 옵션 적용 (punctuation.py). 문장 끝은 빼기 전의 부호로 판단.
     화자 구분을 한 결과면 낱말마다 화자를 붙이고 뺄 화자의 말은 뺀다 (speakers.py, 5단계)
     (Premiere용이면 여기서 앞부분을 잘라 내고 시간을 당김 — cut_tokens)
  5. 반드시 끊는 곳 — 말이 오래 끊긴 곳, (문장 단위 분리를 켜면) 문장 끝, (화자가 바뀌면 새 자막) 화자가 바뀐 곳.
     최소 표시 시간만큼 보여 줄 수 없는 짧은 문장은 다음 문장과 합침
  6. 자막 하나 분량으로 나누기 — 글자 수·줄 수(숏폼이면 N단어 또는 N×4자)·최대 표시 시간 안에서,
     자막 수를 가장 적게 + 길이를 비슷하게(숏폼은 보지 않음) + 끊기 좋은 자리 (linebreak.py)
  7. 줄바꿈 — 같은 방법으로 줄을 나눔 (줄 길이 균형을 끄면 윗줄부터 채움). 화자 표시를 켜면 "[화자1] "
     (대시 표시를 켜면 짧게 주고받는 두 화자의 한 줄짜리 자막을 "- 안녕\n- 반가워" 한 자막으로)
  8. 시간 정리 — 여분, 최소·최대 표시 시간, 읽기 속도, 이어 붙이기, 프레임 맞춤, 최소 간격 (timing.py)
옵션과 기본값은 options.py.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass

from clipcaption.engine import linebreak
from clipcaption.engine.options import CueOptions
from clipcaption.engine.punctuation import ends_sentence, is_punctuation_only, remove_marks
from clipcaption.engine.script import apply_script
from clipcaption.engine.speakers import SpeakerChoices, SpeakerMap, speaker_numbers
from clipcaption.engine.speechcheck import select_segments
from clipcaption.engine.textclean import clean_words, is_syllable_char
from clipcaption.engine.textlists import TextLists
from clipcaption.engine.transcript import Segment, Transcript, Word
from clipcaption.engine.voice import fit_to_voice

__all__ = ["Cue", "CueOptions", "SpeakerChoices", "build_cues", "default_max_chars", "timed_words",
           "fix_stretched_words", "prepared_segments", "wrap_lines"]

# 언어별 기본 줄당 글자 수 (넷플릭스 자막 기준과 비슷한 값). 없는 언어는 DEFAULT_MAX_CHARS.
DEFAULT_MAX_CHARS_BY_LANGUAGE = {"ko": 16, "ja": 13, "zh": 16, "yue": 16}
DEFAULT_MAX_CHARS = 42
# '한 줄 길게' (대본 영상 — 2026-12-10 사용자 확인: 16자면 "같은 / 독물을"처럼 어색하게, 너무 잘게 나뉨). 한 줄
# 자막의 1.5배. 다른 언어는 기본값(42자)이 이미 한 줄로 쓰는 최대 길이라 그대로
LONG_MAX_CHARS_BY_LANGUAGE = {"ko": 24, "ja": 20, "zh": 24, "yue": 24}


@dataclass
class Cue:
    start: float
    end: float
    text: str  # 줄바꿈은 "\n"
    speaker: int | None = None  # 화자 번호 (화자 구분을 했을 때. 여러 화자가 섞였거나 모르면 None)


def default_max_chars(language: str | None, long: bool = False) -> int:
    if long and (language or "") in LONG_MAX_CHARS_BY_LANGUAGE:
        return LONG_MAX_CHARS_BY_LANGUAGE[language or ""]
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


def max_word_duration(text: str) -> float:
    """이 단어를 말하는 데 걸릴 수 있는 넉넉한 최대 시간(초): 0.8초 + 음절 문자 0.4초씩, 알파벳 등 0.1초씩.
    (보통 말하기는 한국어 초당 5~7음절이라 이보다 훨씬 짧다. 감탄사를 길게 끄는 경우까지 넉넉히 둔 값)"""
    spoken = sum(0.4 if is_syllable_char(c) else 0.1 for c in text if c.isalnum())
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

# 숏폼 모드: 자막 하나에 N단어 이하, 또는 띄어쓰기를 뺀 글자가 N×이 값 이하 (짧은 낱말 여러 개는 한 단어처럼 친다:
# 2단어면 8자 — '이거 좀 보자', '시체인 것 같아'). 띄어쓰기가 없는 언어(일본어·중국어 등)는 글자 수로만 (SPEC.md 4.1)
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
    speaker: int | None = None  # 화자 번호 (화자 구분을 하지 않았거나 모르면 None)


def prepared_segments(transcript: Transcript, joiner: str | None = None) -> list[Segment]:
    """자막에 쓸 문장들 (시간 순서) — 단어마다 시간을 채우고 늘어진 단어를 고친 것 (흐름 0~2).
    대본 맞추기(script.py)도 이것을 쓴다 (받아 적을 때 대본 글을 소리에 맞출 조각을 정할 때도 — transcribe.py)."""
    joiner = joiner if joiner is not None else ("" if transcript.joins_without_spaces else " ")
    chosen = select_segments(transcript).segments
    prepared = []
    for segment in sorted(chosen, key=lambda s: (s.start is None, s.start or 0.0)):
        words = fix_stretched_words(timed_words(segment, joiner), transcript.speech)
        prepared.append(Segment(segment.start, segment.end, segment.text, words, segment.vad, segment.relisten,
                                dict(segment.confidence)))
    return prepared


def make_tokens(transcript: Transcript, options: CueOptions, joiner: str, lists: TextLists | None = None,
                speakers: SpeakerChoices | None = None) -> list[Token]:
    marks = options.removed_marks
    lists = lists if lists is not None else TextLists()
    speakers = speakers or SpeakerChoices()
    chosen = select_segments(transcript).segments
    segments = prepared_segments(transcript, joiner)
    open_ends: set[int] = set()  # 끝이 문장 끝이 아닌 문장 (대본 문장을 애드리브가 나눈 앞부분 등)
    if transcript.script is not None:
        applied = apply_script(transcript, segments, options.script_mode, joiner, options.script_adlibs)
        segments, open_ends = applied.segments, applied.open_ends
    mapping = SpeakerMap(transcript.speaker_turns) if transcript.diarized else None
    numbers = speaker_numbers(transcript, chosen) if mapping else {}
    tokens: list[Token] = []
    for index, segment in enumerate(segments):
        words = clean_words(segment.words, options, lists, transcript.language, joiner)
        who = mapping.word_speakers(words) if mapping else [None] * len(words)
        for word, label in zip(words, who):
            speaker = numbers.get(label) if label is not None else None
            if speaker is not None and speaker in speakers.excluded:
                continue  # 뺄 화자의 말 (게임 캐릭터 대사 등)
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
                tokens.append(Token(text, raw, word.start, word.end, index, speaker=speaker))
        if tokens and tokens[-1].segment == index and index not in open_ends:
            tokens[-1].sentence_end = True  # Whisper 가 나눈 구간(대본 문장)의 끝 = 문장 끝
    for token in tokens:
        token.sentence_end = token.sentence_end or ends_sentence(token.raw)
    return tokens


def cut_tokens(tokens: list[Token], seconds: float) -> list[Token]:
    """앞 seconds 초를 잘라 낸다: 그 안에서 끝나는 낱말은 버리고, 나머지는 그만큼 당긴다 (0초보다 앞으로 가지 않음).
    Premiere 가 영상 앞부분을 버리는 파일에 맞춘 'Premiere용' 자막에 쓴다 (SPEC.md 4.3)."""
    kept = []
    for token in tokens:
        if token.end <= seconds:
            continue
        token.start = round(max(0.0, token.start - seconds), 3)
        token.end = round(token.end - seconds, 3)
        kept.append(token)
    return kept


def _gap(left: Token, right: Token) -> float:
    return max(0.0, right.start - left.end)


def speaker_changed(left: Token, right: Token) -> bool:
    """두 낱말의 화자가 다른가 (한쪽이라도 모르면 같은 것으로 본다)"""
    return left.speaker is not None and right.speaker is not None and left.speaker != right.speaker


def split_runs(tokens: list[Token], options: CueOptions) -> list[list[Token]]:
    """반드시 끊는 곳에서 나눈다: 말이 pause_split 초 이상 끊긴 곳, (문장 단위 분리) 문장 끝,
    (화자가 바뀌면 새 자막 또는 대시 표시) 화자가 바뀐 곳.

    문장 끝이라도 그 덩어리를 최소 표시 시간만큼 보여 줄 수 없으면(다음 말이 덩어리 시작부터 최소 표시 시간 안에
    시작) 끊지 않고 다음 문장과 합친다 — '헉! / 시험체?' 처럼 잠깐 보였다 사라지는 자막이 생기지 않게 (SPEC.md 4.1).
    합친 덩어리가 자막 하나에 다 들어가지 않으면 split_run 이 다시 나눈다 (문장 끝을 먼저 고름)."""
    runs: list[list[Token]] = []
    for token in tokens:
        if runs:
            run = runs[-1]
            prev = run[-1]
            pause = token.start - prev.end >= options.pause_split
            sentence = (options.sentence_split and prev.sentence_end
                        and token.start - run[0].start >= options.min_duration)
            speaker = (options.speaker_split or options.speaker_dash) and speaker_changed(prev, token)
            if not (pause or sentence or speaker):
                run.append(token)
                continue
        runs.append([token])
    return runs


def break_costs(run: list[Token], language: str | None, joins_without_spaces: bool) -> list[float]:
    """costs[k] = 낱말 k 앞에서 끊는 비용 (linebreak.break_cost). costs[0] 은 0."""
    costs = [0.0]
    for k, (left, right) in enumerate(zip(run, run[1:])):
        before = run[k - 1].raw if k > 0 else ""
        cost = linebreak.break_cost(left.raw, right.raw, _gap(left, right), language, joins_without_spaces, before)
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
        words, chars = layout.shortform_words, layout.shortform_words * SHORTFORM_CHARS_PER_WORD
        lengths = [len(t.text.replace(" ", "")) for t in run]
        prefix = [0]
        for length in lengths:
            prefix.append(prefix[-1] + length)
        # 길이 균형은 보지 않는다 (한 단어짜리 자막도 괜찮다): 끝없는 한도 + 아래 조건으로만 나눈다
        limit, joiner_len = sys.maxsize, 0

        def line_check(a: int, b: int) -> bool:
            return (bool(layout.joiner) and b - a <= words) or prefix[b] - prefix[a] <= chars
    else:
        lengths = [len(t.text) for t in run]
        joiner_len = layout.joiner_len
        limit = layout.max_chars * layout.max_lines + joiner_len * (layout.max_lines - 1)

        def line_check(a: int, b: int) -> bool:
            return linebreak.greedy_count(lengths[a:b], layout.max_chars, joiner_len) <= layout.max_lines

    def allowed(a: int, b: int) -> bool:
        if run[b - 1].end - run[a].start > layout.max_duration:
            return False
        return line_check(a, b)

    balance = not layout.shortform_words
    breaks = linebreak.best_breaks(lengths, limit, joiner_len, costs, balance=balance, allowed=allowed)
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


def label_texts(chunk: list[Token], texts: list[str], speakers: SpeakerChoices) -> list[str]:
    """화자 표시: 자막 첫 낱말과 화자가 바뀌는 낱말 앞에 "[화자1] " """
    labeled = list(texts)
    for k, token in enumerate(chunk):
        if token.speaker is not None and (k == 0 or speaker_changed(chunk[k - 1], token)
                                          or chunk[k - 1].speaker is None):
            labeled[k] = f"[{speakers.label(token.speaker)}] {labeled[k]}"
    return labeled


def chunk_speaker(chunk: list[Token]) -> int | None:
    found = {t.speaker for t in chunk}
    return found.pop() if len(found) == 1 else None


def dash_dialogue(cues: list[Cue], options: CueOptions) -> list[Cue]:
    """대시 표시: 짧게 주고받는 두 화자의 한 줄짜리 자막을 한 자막으로 "- 안녕\n- 반가워".
    다음 말이 '말이 끊기면 새 자막' 기준보다 빨리 이어지고, 합쳐도 최대 표시 시간 안일 때만.
    자막당 최대 줄 수가 1이어도(기본값 — 2026-12-10) 화자마다 한 줄씩 두 줄로 쓴다 (대시 표시를 켠 것이 그 뜻)."""
    merged: list[Cue] = []
    k = 0
    while k < len(cues):
        cur = cues[k]
        nxt = cues[k + 1] if k + 1 < len(cues) else None
        if (nxt is not None and cur.speaker is not None and nxt.speaker is not None and cur.speaker != nxt.speaker
                and "\n" not in cur.text and "\n" not in nxt.text
                and nxt.start - cur.end < options.pause_split
                and nxt.end - cur.start <= options.max_duration):
            merged.append(Cue(cur.start, nxt.end, f"- {cur.text}\n- {nxt.text}"))
            k += 2
        else:
            merged.append(cur)
            k += 1
    return merged


def build_cues(transcript: Transcript, options: CueOptions = CueOptions(), cut_front: float = 0.0,
               lists: TextLists | None = None, speakers: SpeakerChoices | None = None) -> list[Cue]:
    """인식 결과 → 자막 블록. cut_front 초를 주면 앞부분을 잘라 낸 시간 기준으로 만든다 (Premiere용:
    transcript.keyframe_offset). 자르기는 여분·프레임 맞춤 같은 시간 처리 전에 해서 Premiere 타임라인 기준으로 맞춘다.
    lists: 텍스트 정리 목록 (추임새·비속어·찾아 바꾸기 — 저장한 것은 textlists.load_text_lists()). 없으면 기본 목록.
    speakers: 파일마다 정하는 화자 이름·뺄 화자 (화자 구분을 한 결과에만 — speakers.py)."""
    from clipcaption.engine.timing import apply_timing  # timing.py 가 이 파일의 Cue 를 쓰므로 여기서 불러온다

    joiner = "" if transcript.joins_without_spaces else " "
    layout = Layout(
        max_chars=options.max_chars_per_line or default_max_chars(transcript.language, options.long_lines),
        max_lines=1 if options.shortform_words else options.max_lines,
        joiner=joiner,
        shortform_words=options.shortform_words,
        max_duration=options.max_duration,
    )
    cues: list[Cue] = []
    speakers = speakers or SpeakerChoices()
    tokens = make_tokens(transcript, options, joiner, lists, speakers)
    if cut_front > 0:
        tokens = cut_tokens(tokens, cut_front)
    for run in split_runs(tokens, options):
        costs = break_costs(run, transcript.language, transcript.joins_without_spaces) if options.natural_breaks else None
        position = 0
        for chunk in split_run(run, layout, costs):
            chunk_costs = None if costs is None else [0.0] + costs[position + 1: position + len(chunk)]
            position += len(chunk)
            texts = [t.text for t in chunk]
            if options.speaker_labels == "prefix":
                texts = label_texts(chunk, texts, speakers)
            if layout.shortform_words:
                text = joiner.join(texts)
            else:
                text = wrap_lines(texts, layout.max_chars, layout.max_lines, joiner, chunk_costs, options.balance_lines)
            if text.strip():
                cues.append(Cue(min(t.start for t in chunk), max(t.end for t in chunk), text, chunk_speaker(chunk)))
    if options.speaker_dash and not layout.shortform_words:
        cues = dash_dialogue(sorted(cues, key=lambda c: c.start), options)
    if transcript.voice is not None and cues:
        # 단어 시간 → 실제 목소리 시작·끝 (단어 정렬은 목소리보다 늦게 시작하고 일찍 끝남 — engine/voice.py)
        cues.sort(key=lambda c: (c.start, c.end))
        for cue, (start, end) in zip(cues, fit_to_voice([(c.start, c.end) for c in cues], transcript.voice,
                                                        cut_front)):
            cue.start, cue.end = start, end
    return apply_timing(cues, options)
