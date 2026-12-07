"""SRT 내보내기 (engine/export)."""

import re

import pytest

from clipcaption.engine.cues import Cue
from clipcaption.engine.export import default_output_path
from clipcaption.engine.export.srt import cues_to_srt, format_timestamp, write_srt

SRT_BLOCK = re.compile(
    r"(\d+)\n(\d\d):(\d\d):(\d\d),(\d{3}) --> (\d\d):(\d\d):(\d\d),(\d{3})\n((?:.+\n)+)"
)


def parse_srt(text):
    """SRT 글자 → [(번호, 시작초, 끝초, 글자)] — 형식이 틀리면 실패"""
    blocks = text.split("\n\n")
    parsed = []
    for block in blocks:
        match = SRT_BLOCK.fullmatch(block if block.endswith("\n") else block + "\n")
        assert match, f"SRT 형식이 아님: {block!r}"
        g = match.groups()
        start = int(g[1]) * 3600 + int(g[2]) * 60 + int(g[3]) + int(g[4]) / 1000
        end = int(g[5]) * 3600 + int(g[6]) * 60 + int(g[7]) + int(g[8]) / 1000
        parsed.append((int(g[0]), start, end, g[9].rstrip("\n")))
    return parsed


@pytest.mark.parametrize(
    "seconds, expected",
    [
        (0, "00:00:00,000"),
        (1.5, "00:00:01,500"),
        (61.25, "00:01:01,250"),
        (3661.234, "01:01:01,234"),
        (59.9996, "00:01:00,000"),  # 반올림이 분으로 넘어감
        (-1, "00:00:00,000"),
        (36000, "10:00:00,000"),
    ],
)
def test_format_timestamp(seconds, expected):
    assert format_timestamp(seconds) == expected


def test_cues_to_srt_numbers_and_orders():
    text = cues_to_srt([Cue(3.0, 4.0, "둘째"), Cue(1.0, 2.5, "첫째\n두 줄")])
    assert parse_srt(text) == [(1, 1.0, 2.5, "첫째\n두 줄"), (2, 3.0, 4.0, "둘째")]


def test_cues_to_srt_removes_blank_lines_and_empty_cues():
    """자막 안의 빈 줄은 SRT 를 깨뜨리므로 없앤다. 빈 자막은 뺀다."""
    text = cues_to_srt([Cue(0, 1, "가\n\n나"), Cue(1, 2, "  "), Cue(2, 3, "다")])
    assert parse_srt(text) == [(1, 0.0, 1.0, "가\n나"), (2, 2.0, 3.0, "다")]


def test_empty_srt():
    assert cues_to_srt([]) == ""


def test_write_srt_utf8(tmp_path):
    path = write_srt([Cue(0.5, 1.5, "안녕하세요 😀")], tmp_path / "sub" / "결과.srt")
    raw = path.read_bytes()
    assert not raw.startswith(b"\xef\xbb\xbf")  # BOM 없음
    assert b"\r\n" not in raw
    assert parse_srt(raw.decode("utf-8")) == [(1, 0.5, 1.5, "안녕하세요 😀")]
    assert not list(tmp_path.rglob("*.tmp"))


def test_default_output_path_numbers_existing(tmp_path):
    media = tmp_path / "게임 방송.mp4"
    media.write_bytes(b"")
    first = default_output_path(media, ".srt")
    assert first.name == "게임 방송.srt"
    first.write_text("")
    second = default_output_path(media, ".srt")
    assert second.name == "게임 방송 (2).srt"
    second.write_text("")
    assert default_output_path(media, ".srt").name == "게임 방송 (3).srt"
