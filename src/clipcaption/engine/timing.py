"""자막 시간 정리 (SPEC.md 4.1 '타이밍', 처리 순서는 '3-1단계에서 정한 기본값과 동작').

처리 순서:
  1. 앞/뒤 여분 — 앞뒤 자막과 겹치면 빈 시간을 나눠 가짐, 0초보다 앞으로 가지 않음
  2. 최소 표시 시간(끝을 늘림) · 읽기 속도(끝을 늘리고, 모자라면 시작을 당김)
  3. 이어 붙이기 — 간격이 기준 이하면 끝을 다음 자막 시작(− 최소 간격)까지
  4. 최대 표시 시간
  5. 프레임 맞춤 — 가장 가까운 프레임으로
  6. 겹침 없애기·최소 간격 (항상 마지막) — 앞 자막의 끝을 당긴다. 그래도 안 되면 뒤 자막을 민다.
늘릴 때는 다음 자막 시작(− 최소 간격)을 넘지 않는다.
"""

from __future__ import annotations

import math
from fractions import Fraction
from typing import TYPE_CHECKING

from clipcaption.engine.options import CueOptions

if TYPE_CHECKING:  # cues.py 가 이 파일을 불러오므로 여기서는 이름만 쓴다
    from clipcaption.engine.cues import Cue

TINY = 0.001  # 프레임 맞춤을 안 할 때 자막의 가장 짧은 길이 (초)


def visible_chars(text: str) -> int:
    """읽기 속도 계산에 쓰는 글자 수: 띄어쓰기·줄바꿈을 뺀 글자"""
    return sum(1 for c in text if not c.isspace())


def reading_speed(cue: Cue) -> float:
    """초당 글자 수"""
    duration = cue.end - cue.start
    return visible_chars(cue.text) / duration if duration > 0 else math.inf


def _add_lead(cues: list[Cue], lead_in: float, lead_out: float, gap: float) -> None:
    if lead_in <= 0 and lead_out <= 0:
        return
    starts = [c.start for c in cues]
    ends = [c.end for c in cues]
    for k, cue in enumerate(cues):
        cue.start = max(0.0, starts[k] - lead_in)
        cue.end = ends[k] + lead_out
    for k in range(len(cues) - 1):
        free = starts[k + 1] - ends[k]
        if free >= lead_out + lead_in + gap:
            continue
        scale = max(0.0, free - gap) / (lead_out + lead_in)
        cues[k].end = max(ends[k], ends[k] + lead_out * scale)
        cues[k + 1].start = max(0.0, min(starts[k + 1], starts[k + 1] - lead_in * scale))


def _extend(cues: list[Cue], options: CueOptions, gap: float) -> None:
    for k, cue in enumerate(cues):
        next_limit = cues[k + 1].start - gap if k + 1 < len(cues) else math.inf
        end_limit = min(next_limit, cue.start + options.max_duration)
        # 최소 표시 시간: 끝만 늘린다 (말보다 먼저 나타나지 않게)
        if cue.end - cue.start < options.min_duration:
            cue.end = max(cue.end, min(cue.start + options.min_duration, end_limit))
        if options.max_cps is None:
            continue
        need = math.ceil(visible_chars(cue.text) / options.max_cps * 1000) / 1000  # 밀리초 올림 (반올림해도 넘지 않게)
        if cue.end - cue.start >= need:
            continue
        cue.end = max(cue.end, min(cue.start + need, end_limit))
        if cue.end - cue.start < need:  # 끝을 더 늘릴 수 없으면 시작을 앞 자막 뒤까지 당긴다
            prev_limit = cues[k - 1].end + gap if k > 0 else 0.0
            start_limit = max(prev_limit, cue.end - options.max_duration)
            cue.start = min(cue.start, max(start_limit, cue.end - need))


def _chain(cues: list[Cue], options: CueOptions, gap: float) -> None:
    for k in range(len(cues) - 1):
        cue, nxt = cues[k], cues[k + 1]
        distance = nxt.start - cue.end
        if 0 < distance <= options.chain_max_gap:
            cue.end = max(cue.end, nxt.start - gap)


def _limit_duration(cues: list[Cue], max_duration: float) -> None:
    for cue in cues:
        cue.end = min(cue.end, cue.start + max_duration)


def _settle(starts: list, ends: list, gap, unit) -> None:
    """겹침 없애기·최소 간격·길이 0 막기. starts/ends 는 같은 단위(초 또는 프레임 번호)."""
    for k in range(len(starts)):
        starts[k] = max(starts[k], 0)
        if k > 0 and starts[k] < ends[k - 1] + gap:
            # 앞 자막을 당겨도 자리가 없었던 경우 (아래에서 앞 자막 길이를 지키느라 밀림)
            starts[k] = ends[k - 1] + gap
        if ends[k] < starts[k] + unit:
            ends[k] = starts[k] + unit
        if k + 1 < len(starts):
            latest = starts[k + 1] - gap
            if ends[k] > latest:
                ends[k] = max(latest, starts[k] + unit)


def frame_time(frame: int, fps: Fraction) -> float:
    """프레임 번호 → 초. 밀리초를 올림한다: Premiere 처럼 프레임 단위로 내림하는 프로그램에서도
    같은 프레임이 되도록 (SPEC.md 4.3, 30fps 400번째 프레임 = 13.333… → 13.334)."""
    return math.ceil(Fraction(frame) * 1000 / fps) / 1000


def apply_timing(cues: list[Cue], options: CueOptions = CueOptions()) -> list[Cue]:
    """자막 시간을 옵션대로 정리한다. 시간 순서로 정렬해 돌려준다 (cues 의 시간을 바꾼다)."""
    cues = sorted((c for c in cues if c.text.strip()), key=lambda c: (c.start, c.end))
    if not cues:
        return []
    gap = options.min_gap
    _add_lead(cues, options.lead_in_ms / 1000, options.lead_out_ms / 1000, gap)
    _extend(cues, options, gap)
    if options.chain:
        _chain(cues, options, gap)
    _limit_duration(cues, options.max_duration)

    fps = options.frame_rate
    if fps is not None:
        starts = [round(c.start * fps) for c in cues]
        ends = [round(c.end * fps) for c in cues]
        _settle(starts, ends, options.min_gap_frames, 1)
        for cue, start, end in zip(cues, starts, ends):
            cue.start, cue.end = frame_time(start, fps), frame_time(end, fps)
    else:
        starts = [c.start for c in cues]
        ends = [c.end for c in cues]
        _settle(starts, ends, gap, TINY)
        for cue, start, end in zip(cues, starts, ends):
            cue.start, cue.end = round(start, 3), round(end, 3)
            if cue.end <= cue.start:  # 반올림으로 길이가 0 이 되지 않게
                cue.end = round(cue.start + TINY, 3)
    return cues
