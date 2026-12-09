"""자막 AI 가상환경 만들기·확인 (CLAUDE.md 규칙 9: 앱과 별도 환경. 자막 AI는 whisperx 하나).

환경 정의(무엇을 어떤 버전으로 설치할지)는 engine/env_definitions/<엔진>/pyproject.toml + uv.lock 에 있고,
실제 환경은 사용자 컴퓨터의 저장 폴더 engines/<엔진>/ 에 uv 로 만든다.
앱 자체 환경에는 torch 같은 AI 라이브러리를 넣지 않는다.

설치 관리 화면·자동 감지·삭제는 8단계에서 이 모듈 위에 만든다.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from clipcaption.common import paths
from clipcaption.engine.process import hidden_window_flags

ENV_DEFINITIONS_DIR = Path(__file__).resolve().parent / "env_definitions"
INSTALLED_MARKER = ".installed.json"


class EngineEnvError(RuntimeError):
    """엔진 환경을 만들거나 쓸 수 없을 때 (메시지는 사용자에게 그대로 보여 줄 수 있는 문장)"""


@dataclass(frozen=True)
class EngineEnv:
    name: str  # 엔진 내부 이름 (예: "whisperx") — 폴더 이름으로도 쓴다

    @property
    def definition_dir(self) -> Path:
        return ENV_DEFINITIONS_DIR / self.name

    @property
    def env_dir(self) -> Path:
        return paths.engines_dir() / self.name

    @property
    def python(self) -> Path:
        if sys.platform == "win32":
            return self.env_dir / "Scripts" / "python.exe"
        return self.env_dir / "bin" / "python"

    def lock_hash(self) -> str:
        """환경 정의의 지문 — 정의가 바뀌면(버전 업데이트) 다시 설치해야 한다"""
        digest = hashlib.sha256()
        for name in ("pyproject.toml", "uv.lock"):
            digest.update((self.definition_dir / name).read_bytes())
        return digest.hexdigest()

    def _marker(self) -> dict | None:
        try:
            return json.loads((self.env_dir / INSTALLED_MARKER).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None

    def is_installed(self) -> bool:
        """설치가 끝까지 완료된 적이 있는가 (중간에 실패했으면 False)"""
        return self.python.is_file() and self._marker() is not None

    def installed_extra(self) -> str | None:
        """설치할 때 고른 부품 묶음 (Windows NVIDIA 는 "cuda", 그 밖은 None — engine/accel.py)"""
        marker = self._marker() or {}
        return marker.get("extra") or None

    def is_up_to_date(self, extra: str | None = None) -> bool:
        """설치된 환경이 지금 정의(버전)·이 컴퓨터에 맞는 부품 묶음(extra)과 같은가"""
        marker = self._marker()
        return (self.is_installed() and marker is not None and marker.get("lock_hash") == self.lock_hash()
                and self.installed_extra() == (extra or None))


WHISPERX = EngineEnv("whisperx")
ENGINE_ENVS = {env.name: env for env in [WHISPERX]}


def get_env(name: str) -> EngineEnv:
    try:
        return ENGINE_ENVS[name]
    except KeyError:
        raise EngineEnvError(f"알 수 없는 AI 엔진입니다: {name}") from None


def find_uv() -> Path | None:
    """uv 실행 파일 위치. 설치용으로 묶은 앱에 들어 있는 uv → PATH → 기본 설치 위치 순서."""
    exe = "uv.exe" if sys.platform == "win32" else "uv"
    bundle_dir = getattr(sys, "_MEIPASS", None)  # 12단계: 설치용으로 묶은 앱
    candidates = [Path(bundle_dir) / exe] if bundle_dir else []
    which = shutil.which("uv")
    if which:
        candidates.append(Path(which))
    candidates.append(Path.home() / ".local" / "bin" / exe)
    for path in candidates:
        if path.is_file():
            return path
    return None


def uv_environment(env: EngineEnv) -> dict[str, str]:
    """uv 를 돌릴 때 쓰는 환경 변수 — 이 프로그램이 받는 것은 전부 이 프로그램의 저장 폴더 안에 둔다
    (그래야 '저장공간 관리'에서 정확히 지울 수 있다. SPEC.md 5장)"""
    environ = dict(os.environ)
    for key in ("VIRTUAL_ENV", "UV_PROJECT", "PYTHONHOME", "PYTHONPATH"):
        environ.pop(key, None)  # 개발 중 앱 환경이 섞이지 않게
    environ.update(
        UV_PROJECT_ENVIRONMENT=str(env.env_dir),
        UV_PYTHON_INSTALL_DIR=str(paths.python_dir()),
        UV_CACHE_DIR=str(paths.cache_dir() / "uv"),
        UV_PYTHON_PREFERENCE="only-managed",  # 컴퓨터에 원래 있던 파이썬은 쓰지 않는다 (SPEC.md 5장)
        UV_NO_PROGRESS="1",
    )
    return environ


def install_command(env: EngineEnv, uv: Path, extra: str | None = None) -> list[str]:
    command = [
        str(uv), "sync",
        "--project", str(env.definition_dir),
        "--frozen",      # uv.lock 에 적힌 버전 그대로
        "--no-config",   # 사용자 컴퓨터의 uv 설정 파일에 영향받지 않게
        "--no-dev",
    ]
    if extra:  # 이 컴퓨터에 맞는 부품 묶음 (Windows NVIDIA: "cuda" → CUDA용 torch). 없으면 기본(CPU용)
        command += ["--extra", extra]
    return command


def install(env: EngineEnv, on_output: Callable[[str], None] | None = None, extra: str | None = None) -> None:
    """엔진 환경을 만든다 (이미 있으면 정의에 맞게 고친다). 중간에 실패하면 다시 부르면 이어서 된다.
    extra: 이 컴퓨터에 맞는 부품 묶음 (engine/accel.py 의 RunPlan.env_extra — 설치 화면은 자동으로 정한다)."""
    uv = find_uv()
    if uv is None:
        raise EngineEnvError("설치 도구(uv)를 찾을 수 없습니다.")
    env.env_dir.parent.mkdir(parents=True, exist_ok=True)
    (env.env_dir / INSTALLED_MARKER).unlink(missing_ok=True)

    process = subprocess.Popen(
        install_command(env, uv, extra),
        env=uv_environment(env),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        stdin=subprocess.DEVNULL,
        text=True,
        encoding="utf-8",
        errors="replace",
        creationflags=hidden_window_flags(),
    )
    tail: list[str] = []
    assert process.stdout is not None
    for line in process.stdout:
        line = line.rstrip()
        tail = (tail + [line])[-20:]
        if on_output:
            on_output(line)
    if process.wait() != 0:
        detail = "\n".join(tail[-5:])
        raise EngineEnvError(f"{env.name} 환경을 만들지 못했습니다. 인터넷 연결을 확인하고 다시 시도하세요.\n{detail}")

    if not env.python.is_file():
        raise EngineEnvError(f"{env.name} 환경을 만들었지만 파이썬을 찾을 수 없습니다: {env.python}")
    marker = {"engine": env.name, "lock_hash": env.lock_hash(), "extra": extra or None}
    (env.env_dir / INSTALLED_MARKER).write_text(json.dumps(marker, indent=2), encoding="utf-8")
