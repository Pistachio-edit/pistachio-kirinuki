"""자막 시간 정리 (engine/timing.py) — SPEC.md 4.1 '타이밍'."""

import math
from fractions import Fraction

import pytest

from clipcaption.engine.cues import Cue
from clipcaption.engine.options import FRAME_RATES, CueOptions
from clipcaption.engine.timing import apply_timing, frame_time, reading_speed, visible_chars

NO_MIN = dict(min_duration=0.0)  # 최소 표시 시간 없이 한 가지 옵션만 볼 때


def times(cues):
    return [(c.start, c.end) for c in cues]


def run(spec, **options):
    """spec: [(시작, 끝), …] → 옵션 적용 후 [(시작, 끝), …]"""
    return times(apply_timing([Cue(s, e, f"자막{k}") for k, (s, e) in enumerate(spec)], CueOptions(**options)))


# ── 기본 ──


def test_sorted_and_overlap_removed():
    cues = apply_timing([Cue(2.0, 3.0, "둘"), Cue(0.0, 2.5, "하나")], CueOptions(**NO_MIN))
    assert [c.text for c in cues] == ["하나", "둘"]
    assert times(cues) == [(0.0, 2.0), (2.0, 3.0)]


def test_empty_cues_dropped():
    assert apply_timing([Cue(0, 1, "  "), Cue(1, 2, "a")]) [0].text == "a"
    assert apply_timing([]) == []


def test_same_start_gets_pushed_not_overlapped():
    result = run([(1.0, 1.0), (1.0, 2.0)], **NO_MIN)
    assert result[0][1] > result[0][0]
    assert result[0][1] <= result[1][0]


# ── 앞/뒤 여분 ──


def test_lead_in_and_out_with_room():
    assert run([(1.0, 2.0), (5.0, 6.0)], lead_in_ms=200, lead_out_ms=300, **NO_MIN) == [(0.8, 2.3), (4.8, 6.3)]


def test_lead_never_before_zero():
    assert run([(0.1, 1.0)], lead_in_ms=500, **NO_MIN) == [(0.0, 1.0)]


def test_lead_in_comes_first_in_small_gap():
    """두 자막 사이가 0.25초뿐이면 뒤 자막이 앞 여분(0.2초)만큼 먼저 나오고, 앞 자막은 그때 사라진다"""
    result = run([(1.0, 2.0), (2.25, 3.0)], lead_in_ms=200, lead_out_ms=300, **NO_MIN)
    assert result == [(0.8, 2.05), (2.05, 3.3)]


def test_lead_keeps_min_gap():
    result = run([(1.0, 2.0), (2.25, 3.0)], lead_in_ms=200, lead_out_ms=300, min_gap_frames=3, **NO_MIN)
    assert result[1][0] - result[0][1] == pytest.approx(0.1)  # 3프레임 (1/30초 기준)


# ── 최소 표시 시간 ──


def test_min_duration_extends_end_only():
    assert run([(1.0, 1.2), (5.0, 5.2)], min_duration=1.0) == [(1.0, 2.0), (5.0, 6.0)]


def test_min_duration_stops_at_next_cue():
    assert run([(1.0, 1.2), (1.5, 2.0)], min_duration=1.0) == [(1.0, 1.5), (1.5, 2.5)]


def test_min_duration_option_changes_result():
    assert run([(1.0, 1.2)], min_duration=2.5) == [(1.0, 3.5)]
    assert run([(1.0, 1.2)], min_duration=0.0) == [(1.0, 1.2)]


# ── 읽기 속도 ──


def test_visible_chars_ignores_spaces_and_line_breaks():
    assert visible_chars("안녕 하세요\n여러분") == 8


def test_reading_speed_extends_end():
    cues = apply_timing([Cue(1.0, 1.5, "가나다라마바사아자차카타")], CueOptions(max_cps=12, **NO_MIN))  # 12글자
    assert cues[0].end == pytest.approx(2.0)
    assert reading_speed(cues[0]) <= 12


def test_reading_speed_moves_start_when_end_is_blocked():
    cues = apply_timing(
        [Cue(0.0, 0.5, "앞"), Cue(2.0, 2.5, "가나다라마바사아자차카타"), Cue(2.6, 3.0, "뒤")],
        CueOptions(max_cps=12, **NO_MIN),
    )
    assert cues[1].end == pytest.approx(2.6)  # 다음 자막 전까지 늘리고
    assert cues[1].start == pytest.approx(1.6)  # 모자란 만큼 시작을 당김
    assert reading_speed(cues[1]) <= 12


def test_reading_speed_left_as_is_without_room():
    cues = apply_timing(
        [Cue(0.0, 2.0, "앞"), Cue(2.0, 2.5, "가나다라마바사아자차카타"), Cue(2.5, 3.0, "뒤")],
        CueOptions(max_cps=12, **NO_MIN),
    )
    assert times(cues)[1] == (2.0, 2.5)


def test_reading_speed_off_by_default():
    cues = apply_timing([Cue(1.0, 1.5, "가나다라마바사아자차카타")], CueOptions(**NO_MIN))
    assert cues[0].end == 1.5


# ── 이어 붙이기 ──


def test_chain_closes_small_gaps_only():
    spec = [(1.0, 2.0), (2.3, 3.0), (4.0, 5.0)]
    assert run(spec, chain=True, chain_max_gap=0.5, **NO_MIN) == [(1.0, 2.3), (2.3, 3.0), (4.0, 5.0)]
    assert run(spec, chain=True, chain_max_gap=1.0, **NO_MIN) == [(1.0, 2.3), (2.3, 4.0), (4.0, 5.0)]
    assert run(spec, **NO_MIN) == spec  # 기본은 꺼짐


def test_chain_keeps_min_gap():
    result = run([(1.0, 2.0), (2.3, 3.0)], chain=True, min_gap_frames=3, **NO_MIN)
    assert result[0][1] == pytest.approx(2.2)


# ── 최대 표시 시간 ──


def test_max_duration_caps_extensions():
    assert run([(1.0, 3.0), (6.0, 7.0)], chain=True, chain_max_gap=5, max_duration=4, **NO_MIN)[0] == (1.0, 5.0)
    assert run([(1.0, 9.0)], max_duration=7, **NO_MIN) == [(1.0, 8.0)]


# ── 프레임 맞춤 ──


@pytest.mark.parametrize("fps_name", list(FRAME_RATES))
def test_frame_time_survives_premiere_rounding_down(fps_name):
    """파일에 적은 밀리초를 Premiere 처럼 프레임 단위로 내림해도 같은 프레임 (SPEC.md 4.3)"""
    fps = FRAME_RATES[fps_name]
    for frame in [0, 1, 2, 3, 29, 30, 399, 400, 1799, 12345, 107892]:
        ms = round(frame_time(frame, fps) * 1000)
        assert math.floor(Fraction(ms, 1000) * fps) == frame
        assert round(Fraction(ms, 1000) * fps) == frame  # 가까운 프레임으로 반올림하는 프로그램에서도


def test_frame_time_example():
    assert frame_time(400, Fraction(30)) == 13.334  # 13.333… → 올림
    assert frame_time(10, Fraction(25)) == 0.4


def test_frame_snap_moves_to_nearest_frame():
    cues = apply_timing([Cue(1.01, 2.03, "a")], CueOptions(fps="25", **NO_MIN))
    assert times(cues) == [(1.0, 2.04)]


def test_frame_snap_never_zero_length_and_no_overlap():
    cues = apply_timing([Cue(1.0, 1.005, "a"), Cue(1.01, 2.0, "b")], CueOptions(fps="30", **NO_MIN))
    fps = 30
    starts = [round(c.start * fps) for c in cues]
    ends = [round(c.end * fps) for c in cues]
    assert all(e > s for s, e in zip(starts, ends))
    assert ends[0] <= starts[1]


def test_frame_snap_with_min_gap_in_frames():
    cues = apply_timing([Cue(1.0, 2.0, "a"), Cue(2.0, 3.0, "b")], CueOptions(fps="25", min_gap_frames=2, **NO_MIN))
    assert round(cues[1].start * 25) - round(cues[0].end * 25) == 2


def test_snapped_times_are_on_frames():
    cues = apply_timing([Cue(0.123, 1.456, "a"), Cue(2.789, 3.111, "b")], CueOptions(fps="29.97", **NO_MIN))
    fps = Fraction(30000, 1001)
    for cue in cues:
        for t in (cue.start, cue.end):
            assert math.floor(Fraction(round(t * 1000), 1000) * fps) == round(t * fps)


# ── 최소 간격 ──


def test_min_gap_trims_previous_end():
    assert run([(1.0, 2.0), (2.0, 3.0)], min_gap_frames=6, **NO_MIN) == [(1.0, 1.8), (2.0, 3.0)]


def test_min_gap_off_by_default():
    assert run([(1.0, 2.0), (2.0, 3.0)], **NO_MIN) == [(1.0, 2.0), (2.0, 3.0)]


# ── 순서 ──


def test_everything_together_stays_ordered():
    spec = [(0.05, 0.3), (0.35, 0.5), (0.52, 3.0), (3.0, 3.1), (10.0, 18.0)]
    cues = apply_timing(
        [Cue(s, e, "가나다라마바사") for s, e in spec],
        CueOptions(lead_in_ms=300, lead_out_ms=400, chain=True, fps="23.976", min_gap_frames=2, max_cps=15,
                   min_duration=0.8, max_duration=6),
    )
    fps = Fraction(24000, 1001)
    for cue in cues:
        assert cue.end > cue.start >= 0
        assert cue.end - cue.start <= 6 + 1 / float(fps)
    for prev, nxt in zip(cues, cues[1:]):
        assert round(nxt.start * fps) - round(prev.end * fps) >= 2


# ── 여분: 최소 표시 시간을 먼저 채우고, 앞 여분이 먼저 (2026-12-09 사용자 확인 두 번) ──


def test_own_lead_in_does_not_make_cue_end_earlier():
    """앞 여분만큼 일찍 나와도 최소 표시 시간은 말 기준이라 일찍 사라지지 않는다 (처음 만든 방식의 문제)"""
    assert run([(5.0, 5.3)], lead_in_ms=200) == [(4.8, 6.0)]


def test_lead_in_takes_previous_spare_time():
    """앞 자막의 남는 시간(최소 표시 시간을 채우는 부분)보다 다음 자막의 앞 여분이 먼저다"""
    assert run([(0.0, 0.3), (1.2, 2.0)]) == [(0.0, 1.0), (1.2, 2.2)]
    assert run([(0.0, 0.3), (1.2, 2.0)], lead_in_ms=500) == [(0.0, 0.7), (0.7, 2.2)]


def test_lead_in_never_takes_previous_speech():
    """앞 자막을 말하는 동안은 빼앗지 않는다: 다음 자막은 앞 말이 끝날 때까지만 당겨진다"""
    assert run([(0.0, 1.0), (1.1, 2.0)], lead_in_ms=500, **NO_MIN) == [(0.0, 1.0), (1.0, 2.0)]


def test_lead_out_adds_after_min_duration():
    assert run([(0.0, 0.3)], lead_out_ms=300) == [(0.0, 1.3)]  # 1초(최소) + 뒤 여분 0.3초
    assert run([(5.0, 5.3)], lead_in_ms=200, lead_out_ms=300) == [(4.8, 6.3)]


def test_lead_stays_within_max_duration():
    (start, end), = run([(10.0, 16.9)], lead_in_ms=500, lead_out_ms=500)
    assert end - start == pytest.approx(7.0) and start <= 10.0 and end >= 16.9


@pytest.mark.parametrize("fps", [None, "29.97", "60"])
def test_padding_only_moves_cues_earlier_or_longer(fps):
    """여분을 켜면: 모든 자막이 같거나 더 일찍 나온다. 기본보다 일찍 사라지는 건 다음 자막이 나타날 때뿐이고,
    말하는 동안은 계속 보인다."""
    import random

    rng = random.Random(7)
    spec, t = [], 0.0
    for _ in range(80):
        t += rng.choice([0.0, 0.05, 0.2, 0.5, 1.5])
        length = rng.choice([0.1, 0.3, 0.8, 2.0, 5.0])
        spec.append((round(t, 3), round(t + length, 3)))
        t += length
    frame = 1 / float(FRAME_RATES[fps]) if fps else 0.001
    for extra in [{}, {"max_cps": 10}]:
        base = run(spec, fps=fps, **extra)  # 여분·이어 붙이기를 끈 결과와 비교한다
        for lead_in, lead_out, chain in [(200, 300, False), (1000, 0, False), (0, 1000, False), (2000, 2000, False),
                                         (200, 300, True)]:
            padded = run(spec, fps=fps, lead_in_ms=lead_in, lead_out_ms=lead_out, chain=chain, **extra)
            for k, ((bs, be), (ps, pe)) in enumerate(zip(base, padded)):
                assert ps <= bs + 1e-9
                if pe < be - 1e-9:
                    assert k + 1 < len(padded) and padded[k + 1][0] <= pe + 1e-9  # 다음 자막이 나올 때 사라짐
                    assert pe >= min(spec[k][1], be) - frame - 1e-9  # 말하는 동안은 보임
