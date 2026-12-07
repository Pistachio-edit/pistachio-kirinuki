"""Premiere 플러그인의 순수 계산 (자막 시간, 클립 정리, 겹침 처리, 위치 확인) — 1단계."""

from __future__ import annotations

import json
import math
import re

import pytest

SRT = "/lib/srt.js"
CLIPS = "/lib/clips.js"


def parse_srt(text: str) -> list[dict]:
    """SRT 글자 → [{index, start_ms, end_ms, text}]"""
    blocks = []
    for chunk in text.strip().split("\n\n"):
        lines = chunk.split("\n")
        m = re.fullmatch(r"(\d\d):(\d\d):(\d\d),(\d\d\d) --> (\d\d):(\d\d):(\d\d),(\d\d\d)", lines[1])
        assert m, lines[1]
        h1, m1, s1, ms1, h2, m2, s2, ms2 = map(int, m.groups())
        blocks.append(
            {
                "index": int(lines[0]),
                "start_ms": ((h1 * 60 + m1) * 60 + s1) * 1000 + ms1,
                "end_ms": ((h2 * 60 + m2) * 60 + s2) * 1000 + ms2,
                "text": "\n".join(lines[2:]),
            }
        )
    return blocks


def clip(name, start, end, **extra):
    base = {
        "name": name,
        "kind": "video",
        "trackIndex": 0,
        "start": start,
        "end": end,
        "inPoint": 0,
        "outPoint": end - start,
        "speed": 1,
        "mediaPath": f"/media/{name}",
        "readErrors": [],
    }
    base.update(extra)
    return base


# ── 모든 플러그인 JS 파일이 문법 오류 없이 읽히는지 ─────────────────


def test_all_plugin_files_parse(plugin_js):
    # conftest 가 모든 .js 를 한 번에 읽어 들이므로, 여기까지 오면 문법 오류가 없다
    for module in [SRT, CLIPS, "/lib/korean.js", "/lib/captions.js", "/lib/selftest.js", "/lib/connection.js"]:
        assert plugin_js.eval(f"typeof load({module!r})") == "object"


# ── srt.js ──────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("seconds", "expected"),
    [(0, "00:00:00,000"), (1.5, "00:00:01,500"), (3661.25, "01:01:01,250"), (-3, "00:00:00,000")],
)
def test_format_srt_time(plugin_js, seconds, expected):
    assert plugin_js.call(SRT, "formatSrtTime", seconds) == expected


def test_clean_label(plugin_js):
    assert plugin_js.call(SRT, "cleanLabel", "  a\nb\t c  ") == "a b c"
    long = plugin_js.call(SRT, "cleanLabel", "x" * 50)
    assert len(long) == 40 and long.endswith("…")


def test_test_blocks_cover_whole_duration(plugin_js):
    blocks = plugin_js.call(SRT, "makeTestBlocks", 5, 2)
    assert [(b["start"], b["end"]) for b in blocks] == [(0, 1.667), (1.667, 3.333), (3.333, 5)]
    assert all(b["count"] == 3 for b in blocks)
    assert plugin_js.call(SRT, "makeTestBlocks", 0, 2) == []
    assert len(plugin_js.call(SRT, "makeTestBlocks", 0.4, 2)) == 1


def test_cues_to_srt_sorts_and_numbers(plugin_js):
    text = plugin_js.call(SRT, "cuesToSrt", [{"start": 2, "end": 3, "text": "둘"}, {"start": 0, "end": 1, "text": "하나"}])
    assert text == "1\n00:00:00,000 --> 00:00:01,000\n하나\n\n2\n00:00:02,000 --> 00:00:03,000\n둘\n"


def test_timeline_srt_starts_at_zero(plugin_js):
    """Premiere 는 SRT 맨 앞 빈 시간을 없애므로, 첫 자막을 0초로 당기고 placeAt 에 올린다"""
    cues = [{"start": 13, "end": 15, "text": "b"}, {"start": 10, "end": 12, "text": "a"}]
    result = plugin_js.call(SRT, "makeTimelineSrt", cues)
    assert result["placeAt"] == 10 and result["end"] == 15 and result["count"] == 2
    blocks = parse_srt(result["text"])
    assert [(b["start_ms"], b["end_ms"], b["text"]) for b in blocks] == [(0, 2000, "a"), (3000, 5000, "b")]


@pytest.mark.parametrize("fps", [23.976023976, 24, 25, 29.97002997, 30, 50, 59.94005994, 60])
def test_timeline_srt_survives_premiere_frame_rounding(plugin_js, fps):
    """Premiere 는 SRT 시간을 프레임 단위로 내림한다 → 내림해도 원하는 프레임이 되어야 한다"""
    cues = []
    t = 7.0
    for i in range(40):
        length = 0.37 + (i % 7) * 0.61
        cues.append({"start": t, "end": t + length, "text": f"자막 {i}"})
        t += length + (0.25 if i % 5 == 0 else 0)
    result = plugin_js.call(SRT, "makeTimelineSrt", cues, fps)
    place_frame = round(result["placeAt"] * fps)
    blocks = parse_srt(result["text"])
    assert len(blocks) == len(result["cues"]) == len(cues)
    for block, cue in zip(blocks, result["cues"]):
        for ms, seconds in ((block["start_ms"], cue["start"]), (block["end_ms"], cue["end"])):
            premiere_frame = math.floor(ms * fps / 1000)  # Premiere 처럼 내림
            assert premiere_frame == round(seconds * fps) - place_frame


def test_timeline_srt_drops_cues_shorter_than_a_frame(plugin_js):
    cues = [{"start": 1, "end": 1.01, "text": "너무 짧음"}, {"start": 2, "end": 3, "text": "보통"}]
    result = plugin_js.call(SRT, "makeTimelineSrt", cues, 30)
    assert result["count"] == 1 and result["placeAt"] == 2
    assert plugin_js.call(SRT, "makeTimelineSrt", [], 30)["count"] == 0


# ── clips.js ────────────────────────────────────────────────────────


def test_merge_linked_video_and_audio(plugin_js):
    raw = [
        clip("a.mp4", 0, 8, kind="video", trackIndex=0),
        clip("a.mp4", 0, 8, kind="audio", trackIndex=0),
        clip("a.mp4", 10, 12, kind="video", trackIndex=0),  # 같은 파일이지만 다른 위치
        clip("b.wav", 3, 5, kind="audio", trackIndex=1),
    ]
    merged = plugin_js.call(CLIPS, "mergeLinkedItems", raw)
    assert [(c["name"], c["start"], c["tracks"]) for c in merged] == [
        ("a.mp4", 0, ["V1", "A1"]),
        ("b.wav", 3, ["A2"]),
        ("a.mp4", 10, ["V1"]),
    ]


@pytest.mark.parametrize(
    ("extra", "word"),
    [
        ({"isSequence": True}, "중첩 시퀀스"),
        ({"isMulticam": True}, "멀티캠"),
        ({"isMerged": True}, "병합 클립"),
        ({"reversed": True}, "거꾸로"),
        ({"speed": 0.5}, "50%"),
        ({"mediaPath": ""}, "원본 파일이 없는"),
        ({"isOffline": True}, "오프라인"),
    ],
)
def test_unsupported_reasons(plugin_js, extra, word):
    reasons = plugin_js.call(CLIPS, "unsupportedReasons", clip("x.mp4", 0, 5, **extra))
    assert any(word in r for r in reasons), reasons


def test_normal_clip_is_supported(plugin_js):
    assert plugin_js.call(CLIPS, "unsupportedReasons", clip("x.mp4", 0, 5)) == []
    assert plugin_js.call(CLIPS, "unsupportedReasons", clip("x.mp4", 0, 5, speed=1.00001)) == []
    assert plugin_js.call(CLIPS, "unsupportedReasons", clip("x.mp4", 5, 5))  # 길이 0


def test_overlap_pairs(plugin_js):
    clips = [clip("a", 0, 8), clip("b", 10, 15), clip("c", 12, 18), clip("d", 18, 20)]
    pairs = plugin_js.call(CLIPS, "findOverlapPairs", clips)
    assert [(p[0]["name"], p[1]["name"]) for p in pairs] == [("b", "c")]  # 맞닿기만 한 c·d 는 겹침 아님


def test_overlapping_part_goes_to_the_clip_that_starts_first(plugin_js):
    expr = 'Array.from(load("/lib/clips.js").captionRanges(clips)).map(([c, r]) => [c.name, r])'
    clips = [clip("b", 10, 15), clip("c", 12, 18), clip("inside", 13, 14), clip("long", 0, 30)]
    plugin_js.ctx.eval("var clips = " + json.dumps(clips))
    owned = dict(plugin_js.eval(expr))
    assert owned["long"] == [[0, 30]]  # 가장 먼저 시작 → 전부
    assert owned["b"] == [] and owned["c"] == [] and owned["inside"] == []

    plugin_js.ctx.eval("var clips = " + json.dumps([clip("c", 12, 18), clip("b", 10, 15), clip("e", 14, 16)]))
    owned = dict(plugin_js.eval(expr))
    assert owned == {"b": [[10, 15]], "c": [[15, 18]], "e": []}


def test_timeline_cues_match_selftest_expectation(plugin_js):
    """자동 점검(selftest.js)이 기대하는 자막 위치가 실제 계산과 같은지"""
    expected = plugin_js.eval('load("/lib/selftest.js").EXPECTED_CUES')
    cues = plugin_js.eval(
        """(() => {
          const { buildTimelineCues } = load("/lib/clips.js");
          const { makeTestCues, makeTimelineSrt } = load("/lib/srt.js");
          const clips = [
            { name: "b", start: 10, end: 15 },
            { name: "c", start: 12, end: 18 },
          ];
          const cues = buildTimelineCues(clips, (c) => makeTestCues(c.name, c.end - c.start, 2));
          return makeTimelineSrt(cues, 30).cues;
        })()"""
    )
    assert len(cues) == len(expected)
    for cue, (start, end) in zip(cues, expected):
        assert cue["start"] == pytest.approx(start, abs=0.01)
        assert cue["end"] == pytest.approx(end, abs=0.01)
    assert [c["clipIndex"] for c in cues] == [0, 0, 0, 1, 1]


def test_check_placed_cues(plugin_js):
    expected = [{"start": 10, "end": 12}, {"start": 12, "end": 15}]
    tracks = [
        {"index": 0, "items": [{"start": 10, "end": 12}]},
        {"index": 1, "items": [{"start": 10.01, "end": 12}, {"start": 12, "end": 15}, {"start": 20, "end": 21}]},
    ]
    result = plugin_js.call(CLIPS, "checkPlacedCues", tracks, expected, 0.02)
    assert result["ok"] and result["trackIndex"] == 1 and result["matched"] == 2
    assert result["maxDiff"] == pytest.approx(0.01)

    result = plugin_js.call(CLIPS, "checkPlacedCues", tracks[:1], expected, 0.02)
    assert not result["ok"] and result["matched"] == 1 and result["missing"] == [{"start": 12, "end": 15}]

    assert not plugin_js.call(CLIPS, "checkPlacedCues", [], expected, 0.02)["ok"]
    assert not plugin_js.call(CLIPS, "checkPlacedCues", tracks, [], 0.02)["ok"]


def test_analyze_selection(plugin_js):
    raw = [
        clip("a.mp4", 0, 8, kind="video"),
        clip("a.mp4", 0, 8, kind="audio"),
        clip("slow.mp4", 8, 12, speed=0.5),
        clip("b.mp4", 5, 10),
    ]
    result = plugin_js.call(CLIPS, "analyzeSelection", raw)
    assert result["supportedCount"] == 2 and result["unsupportedCount"] == 1
    assert len(result["overlapPairs"]) == 1  # a(0~8) 와 b(5~10). 지원 안 하는 slow 는 빼고 계산


@pytest.mark.parametrize(
    ("seconds", "expected"),
    [(0, "00:00:00.000"), (61.5, "00:01:01.500"), (-1.25, "-00:00:01.250"), (None, "?")],
)
def test_format_time(plugin_js, seconds, expected):
    assert plugin_js.call(CLIPS, "formatTime", seconds) == expected


# ── korean.js ───────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("word", "subject", "obj"),
    [("사과", "사과가", "사과를"), ("수박", "수박이", "수박을"), ("Studio", "Studio가", "Studio를"), ("App", "App이", "App을")],
)
def test_korean_particles(plugin_js, word, subject, obj):
    assert plugin_js.call("/lib/korean.js", "subject", word) == subject
    assert plugin_js.call("/lib/korean.js", "object", word) == obj
