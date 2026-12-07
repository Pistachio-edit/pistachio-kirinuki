"""이 프로그램이 쓰는 저장 폴더 위치 (Windows·Mac 공통).

    Mac:     ~/Library/Application Support/<data_dir_name>        (설정·모델·AI 엔진 환경·캐시 전부)
    Windows: %APPDATA%\\<data_dir_name>       (설정)
             %LOCALAPPDATA%\\<data_dir_name>  (모델·AI 엔진 환경·캐시 — 크고 PC마다 다른 것)
    Linux:   ~/.config/<name>, ~/.local/share/<name>  (자동 테스트용 — 지원 OS는 아님)

폴더 이름은 app-identity.toml 의 data_dir_name. 개발·테스트 중에는 환경 변수
<CODENAME>_DATA_DIR (예: CLIPCAPTION_DATA_DIR) 로 전체 위치를 바꿀 수 있다.

data_dir() 아래 구성:
    engines/<엔진>/   AI 엔진별 가상환경 (whisperx …)
    models/           AI 모델 파일 (huggingface/, torch/)
    python/           AI 엔진 환경이 쓰는 파이썬 (uv 가 받아 둠)
    tools/            이 프로그램이 받은 도구 (ffmpeg 등, 8단계)
    cache/            지워도 되는 것 (오디오 추출 임시 파일, 설치 파일 캐시)
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

from clipcaption.identity import get_identity


def override_env_var() -> str:
    """저장 폴더 위치를 바꾸는 환경 변수 이름 (예: CLIPCAPTION_DATA_DIR)"""
    return f"{get_identity().codename.upper()}_DATA_DIR"


def _override() -> Path | None:
    value = os.environ.get(override_env_var(), "").strip()
    return Path(value).expanduser() if value else None


def _windows_dir(env_name: str, fallback: str) -> Path:
    value = os.environ.get(env_name, "").strip()
    return Path(value) if value else Path.home() / fallback


def data_dir() -> Path:
    """모델·AI 엔진 환경·캐시처럼 크고 이 컴퓨터에만 의미 있는 것"""
    override = _override()
    if override:
        return override
    name = get_identity().data_dir_name
    if sys.platform == "win32":
        return _windows_dir("LOCALAPPDATA", "AppData/Local") / name
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / name
    base = os.environ.get("XDG_DATA_HOME", "").strip()
    return (Path(base) if base else Path.home() / ".local" / "share") / name


def config_dir() -> Path:
    """설정·프리셋·사용자 사전처럼 작은 것 (Windows는 로밍 폴더)"""
    override = _override()
    if override:
        return override / "config"
    name = get_identity().data_dir_name
    if sys.platform == "win32":
        return _windows_dir("APPDATA", "AppData/Roaming") / name
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / name
    base = os.environ.get("XDG_CONFIG_HOME", "").strip()
    return (Path(base) if base else Path.home() / ".config") / name


def engines_dir() -> Path:
    return data_dir() / "engines"


def models_dir() -> Path:
    return data_dir() / "models"


def python_dir() -> Path:
    return data_dir() / "python"


def tools_dir() -> Path:
    return data_dir() / "tools"


def cache_dir() -> Path:
    return data_dir() / "cache"
