"""ffmpeg 로 영상·오디오 파일에서 AI 가 읽을 소리를 뽑는다 (16kHz 모노 WAV).

ffmpeg 는 다운로더와 자막 생성이 함께 쓰는 외부 프로그램이다 (SPEC.md 2장).
찾는 순서: 이 프로그램이 받은 것(tools/ffmpeg, 8단계) → PATH → 흔한 설치 위치(Homebrew, winget 등).
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

from clipcaption.common import paths
from clipcaption.engine.process import hidden_window_flags

SAMPLE_RATE = 16000  # Whisper 계열 모델이 받는 소리 형식: 16kHz, 모노


class AudioError(RuntimeError):
    """소리를 뽑을 수 없을 때 (메시지는 사용자에게 그대로 보여 줄 수 있는 문장)"""


def _common_tool_dirs() -> list[Path]:
    home = Path.home()
    if sys.platform == "win32":
        local = Path(os.environ.get("LOCALAPPDATA", home / "AppData" / "Local"))
        program_data = Path(os.environ.get("ProgramData", "C:/ProgramData"))
        program_files = Path(os.environ.get("ProgramFiles", "C:/Program Files"))
        return [
            local / "Microsoft" / "WinGet" / "Links",
            program_data / "chocolatey" / "bin",
            home / "scoop" / "shims",
            program_files / "ffmpeg" / "bin",
            Path("C:/ffmpeg/bin"),
        ]
    return [Path("/opt/homebrew/bin"), Path("/usr/local/bin"), home / ".local" / "bin"]


def find_tool(name: str) -> Path | None:
    """ffmpeg / ffprobe 실행 파일 위치. 없으면 None."""
    exe = f"{name}.exe" if sys.platform == "win32" else name
    candidates = [paths.tools_dir() / "ffmpeg" / exe]
    which = shutil.which(name)
    if which:
        candidates.append(Path(which))
    candidates += [d / exe for d in _common_tool_dirs()]
    for path in candidates:
        if path.is_file() and os.access(path, os.X_OK):
            return path
    return None


def require_ffmpeg() -> Path:
    ffmpeg = find_tool("ffmpeg")
    if ffmpeg is None:
        raise AudioError("ffmpeg 를 찾을 수 없습니다. ffmpeg 를 설치한 뒤 다시 시도하세요.")
    return ffmpeg


@dataclass(frozen=True)
class MediaInfo:
    duration: float | None  # 초 (알 수 없으면 None)
    has_audio: bool


def probe(media: Path) -> MediaInfo | None:
    """파일 길이와 소리 유무. ffprobe 가 없거나 읽지 못하면 None (그래도 소리 뽑기는 시도한다)."""
    ffprobe = find_tool("ffprobe")
    if ffprobe is None:
        return None
    result = subprocess.run(
        [str(ffprobe), "-v", "error", "-show_entries", "format=duration:stream=codec_type",
         "-of", "json", str(media)],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
        stdin=subprocess.DEVNULL, creationflags=hidden_window_flags(),
    )
    if result.returncode != 0:
        return None
    try:
        data = json.loads(result.stdout)
    except ValueError:
        return None
    streams = data.get("streams") or []
    try:
        duration = float(data.get("format", {}).get("duration"))
    except (TypeError, ValueError):
        duration = None
    return MediaInfo(duration=duration, has_audio=any(s.get("codec_type") == "audio" for s in streams))


def extract_audio(media: Path, wav_out: Path, start: float | None = None, end: float | None = None) -> Path:
    """media 의 첫 번째 소리를 16kHz 모노 WAV 로 저장한다. start·end(초)를 주면 그 구간만."""
    media = Path(media)
    if not media.is_file():
        raise AudioError(f"파일을 찾을 수 없습니다: {media}")
    if start is not None and start < 0:
        raise AudioError("시작 시간은 0 이상이어야 합니다.")
    if start is not None and end is not None and end <= start:
        raise AudioError("끝 시간은 시작 시간보다 뒤여야 합니다.")

    info = probe(media)
    if info is not None and not info.has_audio:
        raise AudioError(f"이 파일에는 소리가 없습니다: {media.name}")

    command = [str(require_ffmpeg()), "-nostdin", "-hide_banner", "-loglevel", "error", "-y"]
    if start:
        command += ["-ss", f"{start:.3f}"]
    command += ["-i", str(media)]
    if end is not None:
        command += ["-t", f"{end - (start or 0):.3f}"]
    command += ["-map", "0:a:0", "-vn", "-ac", "1", "-ar", str(SAMPLE_RATE), "-c:a", "pcm_s16le",
                "-f", "wav", str(wav_out)]

    wav_out.parent.mkdir(parents=True, exist_ok=True)
    result = subprocess.run(
        command, capture_output=True, text=True, encoding="utf-8", errors="replace",
        stdin=subprocess.DEVNULL, creationflags=hidden_window_flags(),
    )
    if result.returncode != 0 or not wav_out.is_file():
        detail = (result.stderr or "").strip().splitlines()[-3:]
        raise AudioError(f"소리를 뽑지 못했습니다: {media.name}\n" + "\n".join(detail))
    return wav_out
