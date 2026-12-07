"""다른 프로그램(ffmpeg, uv, AI 작업 프로세스) 실행에 쓰는 공통 도우미."""

from __future__ import annotations

import subprocess
import sys


def hidden_window_flags() -> int:
    """Windows에서 다른 프로그램을 실행할 때 검은 명령 창이 잠깐 떴다 사라지지 않게 한다"""
    if sys.platform == "win32":
        return subprocess.CREATE_NO_WINDOW
    return 0
