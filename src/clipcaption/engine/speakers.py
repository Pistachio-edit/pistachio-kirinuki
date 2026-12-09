"""화자 (5단계 — SPEC.md 4.1 '화자분리', '화자').

화자 구분 결과(누가 언제 말했는지 — Transcript.speaker_turns)를 받아 적은 단어에 붙인다. AI 를 다시 돌리지 않고
바꿀 수 있게 앱에서 한다 (rebuild, 9단계 미리보기).

- 단어의 화자: 단어 시간과 가장 많이 겹치는 화자. 겹치는 화자가 없으면(화자 구분이 그 소리를 말로 보지 않은 곳)
  같은 문장의 다른 단어들 중 가장 많은 화자, 그것도 없으면 NEAREST 초 안의 가장 가까운 화자. 그래도 없으면 모름(None).
- 한 문장 안에서 화자가 바뀌어도 바뀐 말이 MIN_TURN 초보다 짧으면 옆 말의 화자로 맞춘다 (화자 구분은 1초 안쪽에서
  화자를 잘못 바꾸곤 한다 — 테스트 영상 "아 그래?"가 "아"/"그래?" 두 화자로 나뉘어 자막이 둘로 쪼개짐).
- 화자 번호: 자막에 쓰는 말에 처음 나오는 순서대로 1, 2, 3 … (pyannote 가 붙인 SPEAKER_00 같은 이름의 순서는
  뜻이 없다). 화면에는 "화자1" 또는 사용자가 붙인 이름.
- 화자 이름·제외는 파일마다 정한다 (SpeakerChoices) — 프리셋에 넣지 않는다 (화자 번호는 파일마다 다르다).
"""

from __future__ import annotations

from bisect import bisect_left
from collections import Counter
from dataclasses import dataclass, field

from clipcaption.engine.transcript import Segment, Transcript, Word

NEAREST = 1.0  # 화자 구간과 겹치지 않는 단어는 이 초 안의 가장 가까운 화자로
MIN_TURN = 1.0  # 한 문장 안에서 이보다 짧게 바뀐 화자는 옆 말의 화자로 (화자 구분의 잔떨림)
DEFAULT_LABEL = "화자{n}"  # 화자 이름을 붙이지 않았을 때 (화면 문구)


@dataclass(frozen=True)
class SpeakerChoices:
    """파일마다 정하는 화자 설정 (프리셋에 넣지 않는다)"""

    names: dict[int, str] = field(default_factory=dict)  # 화자 번호 → 화면에 보일 이름
    excluded: frozenset[int] = frozenset()  # 자막에서 뺄 화자 번호 (게임 캐릭터 대사 등)

    def label(self, number: int) -> str:
        name = " ".join(str(self.names.get(number, "")).split())
        return name or DEFAULT_LABEL.format(n=number)


class SpeakerMap:
    """화자 구간 → 단어의 화자 찾기"""

    def __init__(self, turns: list[tuple[float, float, str]]):
        self.turns = sorted(turns)
        self.starts = [t[0] for t in self.turns]

    def overlaps(self, start: float, end: float) -> Counter:
        """start~end 와 겹치는 시간을 화자마다 더한 것"""
        found: Counter = Counter()
        k = bisect_left(self.starts, end)
        for a, b, who in self.turns[:k]:
            overlap = min(b, end) - max(a, start)
            if overlap > 0:
                found[who] += overlap
        return found

    def nearest(self, time: float, limit: float = NEAREST) -> str | None:
        best, distance = None, limit
        for a, b, who in self.turns:
            gap = 0.0 if a <= time <= b else min(abs(a - time), abs(b - time))
            if gap <= distance:
                best, distance = who, gap
        return best

    def word_speakers(self, words: list[Word]) -> list[str | None]:
        """단어마다 화자 (모르면 None). 단어 시간이 없으면 같은 문장의 화자를 따른다."""
        direct: list[str | None] = []
        for word in words:
            if not word.has_time:
                direct.append(None)
                continue
            end = max(word.end, word.start + 0.01)
            found = self.overlaps(word.start, end)
            direct.append(found.most_common(1)[0][0] if found else None)
        known = Counter(who for who in direct if who is not None)
        majority = known.most_common(1)[0][0] if known else None
        result = []
        for word, who in zip(words, direct):
            if who is None:
                who = majority or (self.nearest((word.start + word.end) / 2) if word.has_time else None)
            result.append(who)
        # 가까운 화자로 찾은 단어와 못 찾은 단어가 섞이면 못 찾은 단어는 그 문장에서 가장 많은 화자로
        # (아래 다듬기에서 아는 화자가 '모름'으로 바뀌지 않게)
        found = Counter(who for who in result if who is not None)
        if found and None in result:
            fill = found.most_common(1)[0][0]
            result = [fill if who is None else who for who in result]
        return smooth_short_turns(words, result)


def _run_length(words: list[Word]) -> float:
    timed = [w for w in words if w.has_time]
    return max(w.end for w in timed) - min(w.start for w in timed) if timed else 0.0


def smooth_short_turns(words: list[Word], speakers: list, min_turn: float = MIN_TURN) -> list:
    """한 문장 안에서 MIN_TURN 초보다 짧게 이어진 화자를 옆(더 길게 말한 쪽) 화자로 바꾼다.
    가장 짧은 것부터 하나씩 — 남은 화자 바뀜은 모두 MIN_TURN 이상 이어진 말 사이에만 있다."""
    runs: list[list] = []  # [화자, 첫 단어 번호, 끝 단어 번호]
    for k, who in enumerate(speakers):
        if runs and runs[-1][0] == who:
            runs[-1][2] = k
        else:
            runs.append([who, k, k])

    def length(run) -> float:
        return _run_length(words[run[1]:run[2] + 1])

    while len(runs) > 1:
        short = min(range(len(runs)), key=lambda i: length(runs[i]))
        if length(runs[short]) >= min_turn:
            break
        side = max((i for i in (short - 1, short + 1) if 0 <= i < len(runs)), key=lambda i: length(runs[i]))
        runs[short][0] = runs[side][0]
        merged: list[list] = []
        for run in runs:
            if merged and merged[-1][0] == run[0]:
                merged[-1][2] = run[2]
            else:
                merged.append(run)
        runs = merged
    result = list(speakers)
    for who, first, last in runs:
        result[first:last + 1] = [who] * (last - first + 1)
    return result


def speaker_numbers(transcript: Transcript, segments: list[Segment] | None = None) -> dict[str, int]:
    """pyannote 화자 이름 → 화자 번호 (자막에 쓰는 말에 처음 나오는 순서대로 1부터)"""
    if not transcript.speaker_turns:
        return {}
    mapping = SpeakerMap(transcript.speaker_turns)
    segments = transcript.segments if segments is None else segments
    first: dict[str, float] = {}
    for seg in segments:
        words = [w for w in seg.words if w.has_time]
        for word, who in zip(words, mapping.word_speakers(words)):
            if who is not None and who not in first:
                first[who] = word.start
            elif who is not None:
                first[who] = min(first[who], word.start)
    order = sorted(first, key=lambda who: first[who])
    numbers = {who: k + 1 for k, who in enumerate(order)}
    # 자막에 쓰는 말이 하나도 없는 화자도 번호는 준다 (뒤쪽에, 처음 말한 순서로)
    for a, _b, who in transcript.speaker_turns:
        if who not in numbers:
            numbers[who] = len(numbers) + 1
    return numbers


@dataclass
class SpeakerSummary:
    number: int
    talk_time: float  # 화자 구분이 찾은 말한 시간 (초)
    words: int = 0  # 자막에 쓰는 낱말 수
    sample: str = ""  # 처음 몇 마디


def summarize(transcript: Transcript, segments: list[Segment] | None = None) -> list[SpeakerSummary]:
    """화자마다 말한 시간·자막 낱말 수·처음 몇 마디 (명령줄·화면에서 누가 누구인지 알아보게)"""
    numbers = speaker_numbers(transcript, segments)
    if not numbers:
        return []
    mapping = SpeakerMap(transcript.speaker_turns or [])
    summary = {n: SpeakerSummary(n, 0.0) for n in numbers.values()}
    for a, b, who in transcript.speaker_turns or []:
        summary[numbers[who]].talk_time += b - a
    samples: dict[int, list[str]] = {n: [] for n in summary}
    for seg in (transcript.segments if segments is None else segments):
        words = [w for w in seg.words if w.has_time]
        for word, who in zip(words, mapping.word_speakers(words)):
            if who is None:
                continue
            item = summary[numbers[who]]
            item.words += 1
            if len(samples[item.number]) < 6:
                samples[item.number].append(word.text.strip())
    for number, words in samples.items():
        summary[number].sample = " ".join(words)
    return sorted(summary.values(), key=lambda s: s.number)
