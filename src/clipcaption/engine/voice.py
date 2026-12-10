"""목소리 크기로 자막 시간 맞추기 (6단계 사용자 확인 — SPEC.md 4.1 '타이밍').

단어 정렬(wav2vec2)이 정한 단어 시간은 실제 목소리보다 보통 조금 늦게 시작하고 일찍 끝난다 (사용자 대본용 영상
131문장: 시작 0.03초 늦음, 끝 0.15초 이름 — 문장 끝 "…니다", "…요?"의 약해지는 소리를 놓침. 게임 방송
"얘넨가봐"도 0.5초 일찍 끝남). 받아 적을 때 0.01초마다 목소리 대역 소리 크기(dB)를 재 두고(Transcript.voice —
작업 프로세스의 voice_levels), 자막을 만들 때:

  1. 자막의 시작·끝을 목소리가 시작·끝나는 곳으로 옮긴다 (fit_to_voice). 시작은 앞으로 0.3초까지, 끝은 뒤로
     0.6초까지, 앞뒤 자막의 말을 넘지 않게.
  2. 소리가 없는 곳에 몰아 붙인 낱말을 찾는다 (unvoiced) — Whisper 가 끊긴 말 뒤에 다음에 다시 읽은 말까지 적어
     두고, 정렬이 그 낱말들을 문장 끝의 조용한 곳에 몰아 넣은 것 ("사람이 정말 무협지 속 만독불침처럼" —
     "만독불침처럼"은 말하지 않음, 0.2초에 6음절).

목소리인지는 그 자리 앞뒤의 배경 소리보다 확실히 클 때만 본다: 배경(앞 또는 뒤 1초의 낮은 쪽 20%)보다 10dB 넘게,
그리고 그 말의 큰 소리(위쪽 10%)보다 30dB 안. 말이 배경보다 12dB 넘게 크지 않으면(게임 소리가 큰 곳) 옮기지 않는다
— 배경음악을 목소리로 보고 자막을 일찍 띄우지 않게.
"""

from __future__ import annotations

import base64
from functools import lru_cache

from clipcaption.engine.transcript import VoiceLevels

EARLIER = 0.3  # 자막 시작을 목소리 시작으로 당기는 최대 시간 (초)
LATER = 0.6  # 자막 끝을 목소리 끝으로 늘이는 최대 시간
ONSET_BRIDGE = 0.03  # 시작을 찾을 때 이보다 짧게 조용한 곳은 목소리가 이어진 것으로 본다
OFFSET_BRIDGE = 0.06  # 끝을 찾을 때 (받침·된소리 앞의 짧은 멈춤 — "얘넨가봐"의 0.05초)
BACKGROUND_SPAN = 1.0  # 배경 소리를 재는 범위 (말 앞 또는 뒤 몇 초)
BACKGROUND_PERCENT = 20  # 그 범위의 낮은 쪽 몇 %를 배경으로
PEAK_PERCENT = 90  # 말의 큰 소리 (위쪽 10%)
PEAK_SPAN = 2.0  # 말의 큰 소리는 자막이 짧아도 이만큼(초)의 말로 잰다 — 같은 말을 자막 하나로 쓰든 둘로 나누든
#                  시작·끝이 같게 ("사람이 정말"만 따로 자막이면 기준이 높아져 2프레임 늦게 떴음 — 6단계 사용자 확인)
MIN_RISE = 12.0  # 말이 배경보다 이만큼(dB) 크지 않으면 옮기지 않는다
ABOVE_BACKGROUND = 10.0  # 목소리 = 배경보다 이만큼 큰 소리
BELOW_PEAK = 30.0  # 그리고 말의 큰 소리보다 이만큼 안 (문장 끝의 약해지는 소리까지)


@lru_cache(maxsize=8)
def _decode(levels: str) -> bytes:
    return base64.b64decode(levels)


def percentile(values: list[float], percent: float) -> float:
    """값들의 percent% 지점 (사이 값은 비율로 — numpy.percentile 과 같은 방식)"""
    ordered = sorted(values)
    if not ordered:
        return -100.0
    position = (len(ordered) - 1) * percent / 100
    low = int(position)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


class Levels:
    """목소리 크기 읽기. offset: 자막 시각에 더하면 원본 파일 시각이 되는 값 (Premiere용으로 앞을 자른 만큼)"""

    def __init__(self, voice: VoiceLevels, offset: float = 0.0):
        self.data = _decode(voice.levels)
        self.start = voice.start - offset  # 자막 시각 기준 첫 값의 시각
        self.step = voice.step

    def index(self, t: float) -> int:
        return min(len(self.data) - 1, max(0, round((t - self.start) / self.step)))

    def time(self, k: int) -> float:
        return self.start + k * self.step

    def db(self, k: int) -> float:
        return self.data[k] - 100.0

    def values(self, t0: float, t1: float) -> list[float]:
        """t0~t1 의 dB 값들 (적어도 하나)"""
        a, b = self.index(t0), self.index(t1)
        return [self.data[k] - 100.0 for k in range(a, max(b, a) + 1)]

    def peak(self, t0: float, t1: float) -> float:
        return percentile(self.values(t0, t1), PEAK_PERCENT)

    def background(self, t0: float, t1: float) -> float:
        return percentile(self.values(t0, t1), BACKGROUND_PERCENT)


def _threshold(peak: float, background: float) -> float | None:
    """목소리로 볼 크기 (말이 배경보다 충분히 크지 않으면 None — 옮기지 않음)"""
    if peak - background < MIN_RISE:
        return None
    return max(background + ABOVE_BACKGROUND, peak - BELOW_PEAK)


def voice_start(levels: Levels, start: float, end: float, earliest: float) -> float:
    """start 에서 시작하는 말(start~end)의 실제 목소리 시작 (earliest 보다 앞으로 가지 않음)"""
    threshold = _threshold(levels.peak(start, max(end, start + PEAK_SPAN)),
                           levels.background(start - BACKGROUND_SPAN, start))
    if threshold is None:
        return start
    first = levels.index(start)
    low = max(levels.index(start - EARLIER), levels.index(earliest) + 1)
    bridge = max(1, round(ONSET_BRIDGE / levels.step))
    k = first
    while k > low and any(levels.db(m) >= threshold for m in range(max(low, k - bridge), k)):
        k -= 1
    while k < first and levels.db(k) < threshold:
        k += 1
    return min(start, round(levels.time(k), 3))


def voice_end(levels: Levels, start: float, end: float, latest: float) -> float:
    """end 에서 끝나는 말(start~end)의 실제 목소리 끝 (latest 를 넘지 않음)"""
    threshold = _threshold(levels.peak(min(start, end - PEAK_SPAN), end), levels.background(end, end + BACKGROUND_SPAN))
    if threshold is None:
        return end
    last = levels.index(end)
    high = min(levels.index(end + LATER), levels.index(latest) - 1)
    bridge = max(1, round(OFFSET_BRIDGE / levels.step))
    k = last
    while k < high and any(levels.db(m) >= threshold for m in range(k, min(high, k + bridge))):
        k += 1
    while k > last and levels.db(k - 1) < threshold:
        k -= 1
    return max(end, round(levels.time(k), 3))


def fit_to_voice(spans: list[tuple[float, float]], voice: VoiceLevels | None,
                 offset: float = 0.0) -> list[tuple[float, float]]:
    """자막마다 (말 시작, 말 끝) → 목소리 시작·끝 (시간 순서로 준 것). 앞 자막의 말 끝 뒤, 다음 자막의 말 시작 앞에서만
    옮긴다. 목소리 크기를 모르면 그대로."""
    if voice is None or not spans:
        return list(spans)
    levels = Levels(voice, offset)
    if not levels.data:
        return list(spans)
    starts, ends = [], []
    for n, (start, end) in enumerate(spans):
        before = spans[n - 1][1] if n > 0 else start - EARLIER - 1
        after = spans[n + 1][0] if n + 1 < len(spans) else end + LATER + 1
        starts.append(voice_start(levels, start, end, max(before, 0.0)) if start > before else start)
        ends.append(voice_end(levels, start, end, after) if end < after else end)
    for n in range(len(spans) - 1):
        # 앞 자막의 목소리 끝이 다음 자막의 목소리 시작을 넘으면 거기까지 (두 말 사이가 이어진 소리)
        ends[n] = max(spans[n][1], min(ends[n], starts[n + 1]))
    return list(zip(starts, ends))


# ── 소리가 없는 곳의 낱말 ─────────────────────────────────────────

QUIET_RISE = 30.0  # 말이 배경보다 이만큼(dB) 클 때만 (조용한 곳에서 녹음한 것). 게임 방송처럼 배경 소리가 큰 곳에서는
#                   작은 목소리("이건 없네요" — 배경보다 7dB 큼)와 구별하지 못하므로 빼지 않는다
UNVOICED_MARGIN = 0.05  # 낱말 앞뒤 이만큼까지 함께 본다 (몰아 붙인 짧은 낱말이 실제 소리의 끝자락에 걸쳐 있을 수 있음)
UNVOICED_SHARE = 0.2  # 그 범위에서 목소리인 값이 이 비율보다 적으면 목소리가 없는 곳


def unvoiced(levels: Levels, start: float, end: float, context: tuple[float, float]) -> bool:
    """start~end 에 목소리가 (거의) 없는가 — context(그 말이 든 문장의 시간)의 큰 소리와 앞뒤 배경으로 기준을 잡는다.
    조용한 곳에서 녹음한 말만 본다 (QUIET_RISE). 앞뒤 0.05초까지 보고 목소리인 값이 20%보다 적을 때: "무협지 속 만독불침처럼"의 "속"(0.02초, 말소리 끝자락)은
    목소리, "만독불침처럼"(0.2초, 조용한 곳)은 목소리 없음"""
    c0, c1 = context
    peak, background = levels.peak(c0, c1), levels.background(c0 - BACKGROUND_SPAN, c1 + BACKGROUND_SPAN)
    threshold = _threshold(peak, background)
    if threshold is None or peak - background < QUIET_RISE:
        return False
    values = levels.values(start - UNVOICED_MARGIN, end + UNVOICED_MARGIN)
    return sum(1 for v in values if v >= threshold) < UNVOICED_SHARE * len(values)


VOICED_BRIDGE = 0.1  # 이보다 짧게 조용하면 같은 목소리로 이어 본다
VOICED_LIMIT = 0.5  # 낱말 끝 뒤로 이만큼까지만 본다


def voiced_seconds(levels: Levels, start: float, end: float, context: tuple[float, float]) -> float | None:
    """start 에서 시작하는 목소리의 길이(초) — 낱말 끝 뒤로도 목소리가 이어지면 조용해질 때까지(VOICED_LIMIT 까지) 센다.
    조용한 곳에서 녹음한 말이 아니면 None (QUIET_RISE). 끊긴 소리에 지어 붙인 긴 낱말을 알아보는 데 쓴다
    (사용자 대본용 영상 2:56 "야망이 [반… 끊김]"의 0.14초 소리를 Whisper 가 "발생합니다"(5음절)로 적음)"""
    c0, c1 = context
    peak, background = levels.peak(c0, c1), levels.background(c0 - BACKGROUND_SPAN, c1 + BACKGROUND_SPAN)
    threshold = _threshold(peak, background)
    if threshold is None or peak - background < QUIET_RISE:
        return None
    k, word_end, stop = levels.index(start - UNVOICED_MARGIN), levels.index(end + UNVOICED_MARGIN), levels.index(end + VOICED_LIMIT)
    bridge = max(1, round(VOICED_BRIDGE / levels.step))
    voiced = quiet = 0
    while k <= stop:
        if levels.db(k) >= threshold:
            voiced, quiet = voiced + 1, 0
        else:
            quiet += 1
            if k > word_end and quiet >= bridge:
                break
        if k == len(levels.data) - 1:
            break
        k += 1
    return voiced * levels.step
