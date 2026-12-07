"""자막 파일 내보내기. 2단계: SRT. 7단계: VTT, XML(TTML), iTT, FCPXML."""

from __future__ import annotations

from pathlib import Path


def default_output_path(media: Path, suffix: str) -> Path:
    """기본 저장 위치: 원본과 같은 폴더, 원본이름.확장자. 이미 있으면 '원본이름 (2).확장자'처럼 번호를 붙인다
    (SPEC.md 4.2)."""
    media = Path(media)
    candidate = media.with_suffix(suffix)
    number = 2
    while candidate.exists():
        candidate = media.with_name(f"{media.stem} ({number}){suffix}")
        number += 1
    return candidate
