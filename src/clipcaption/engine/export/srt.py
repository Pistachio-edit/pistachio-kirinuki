"""SRT 자막 파일 쓰기.

형식:
    1
    00:00:01,000 --> 00:00:02,500
    첫째 줄
    둘째 줄

    2
    ...
글자는 UTF-8. 나머지 내보내기 형식(VTT, XML, iTT, FCPXML)은 7단계에서 이 폴더에 추가한다.
"""

from __future__ import annotations

from pathlib import Path

from clipcaption.engine.cues import Cue


def format_timestamp(seconds: float) -> str:
    """초 → "HH:MM:SS,mmm" (밀리초는 반올림)"""
    total_ms = max(0, round(seconds * 1000))
    hours, rest = divmod(total_ms, 3_600_000)
    minutes, rest = divmod(rest, 60_000)
    secs, ms = divmod(rest, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{ms:03d}"


def _clean_text(text: str) -> str:
    """자막 한 블록 안에 빈 줄이 있으면 SRT 가 깨지므로 빈 줄을 없앤다"""
    lines = [line.strip() for line in text.replace("\r\n", "\n").replace("\r", "\n").split("\n")]
    return "\n".join(line for line in lines if line)


def cues_to_srt(cues: list[Cue]) -> str:
    blocks = []
    for cue in sorted(cues, key=lambda c: (c.start, c.end)):
        text = _clean_text(cue.text)
        if not text:
            continue
        blocks.append(
            f"{len(blocks) + 1}\n{format_timestamp(cue.start)} --> {format_timestamp(cue.end)}\n{text}\n"
        )
    return "\n".join(blocks)


def write_srt(cues: list[Cue], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(cues_to_srt(cues), encoding="utf-8", newline="\n")
    tmp.replace(path)
    return path
