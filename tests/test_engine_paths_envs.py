"""저장 폴더 위치(common/paths.py)와 AI 엔진 환경(engine/envs.py)."""

import json
import sys
import tomllib
from pathlib import Path

import pytest

from clipcaption.common import paths
from clipcaption.engine import envs
from clipcaption.identity import get_identity

REPO_ROOT = Path(__file__).resolve().parents[1]


# ── 저장 폴더 ──


def test_override_env_var_moves_everything(data_dir):
    assert paths.data_dir() == data_dir
    for sub in (paths.engines_dir(), paths.models_dir(), paths.python_dir(), paths.tools_dir(), paths.cache_dir()):
        assert data_dir in sub.parents
    assert data_dir in paths.config_dir().parents


@pytest.fixture
def no_override(monkeypatch):
    monkeypatch.delenv(paths.override_env_var(), raising=False)


def test_mac_location(no_override, monkeypatch):
    monkeypatch.setattr(sys, "platform", "darwin")
    name = get_identity().data_dir_name
    assert paths.data_dir() == Path.home() / "Library" / "Application Support" / name
    assert paths.config_dir() == paths.data_dir()


def test_windows_locations(no_override, monkeypatch, tmp_path):
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "Local"))
    monkeypatch.setenv("APPDATA", str(tmp_path / "Roaming"))
    name = get_identity().data_dir_name
    assert paths.data_dir() == tmp_path / "Local" / name  # 모델·엔진 환경 (큼)
    assert paths.config_dir() == tmp_path / "Roaming" / name  # 설정 (작음)


def test_folder_name_is_internal_id_not_display_name(no_override):
    """이름이 바뀌어도 저장 폴더는 그대로여야 한다 (SPEC.md 11장)"""
    assert paths.data_dir().name == get_identity().data_dir_name
    assert get_identity().app_name not in str(paths.data_dir())


# ── AI 엔진 환경 정의 ──


def test_whisperx_definition_is_pinned_and_locked():
    definition = envs.WHISPERX.definition_dir
    project = tomllib.loads((definition / "pyproject.toml").read_text(encoding="utf-8"))
    pins = [d for d in project["project"]["dependencies"] if d.startswith("whisperx")]
    assert len(pins) == 1 and "==" in pins[0], "WhisperX 버전은 하나로 고정한다"
    pinned_version = pins[0].split("==")[1]
    lock = tomllib.loads((definition / "uv.lock").read_text(encoding="utf-8"))
    locked = {p["name"]: p["version"] for p in lock["package"] if "version" in p}
    assert locked["whisperx"] == pinned_version
    assert "torch" in locked


def test_whisperx_lock_covers_mac_and_windows():
    lock = (envs.WHISPERX.definition_dir / "uv.lock").read_text(encoding="utf-8")
    assert "macosx_" in lock and "arm64" in lock
    assert "win_amd64" in lock


def test_app_environment_has_no_ai_libraries():
    """규칙 9: 앱 자체 환경에 torch 같은 AI 라이브러리를 넣지 않는다"""
    project = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    deps = " ".join(project["project"]["dependencies"]).lower()
    for heavy in ("torch", "whisperx", "faster-whisper", "transformers", "pyannote", "ctranslate2"):
        assert heavy not in deps


def test_env_paths(data_dir):
    env = envs.WHISPERX
    assert env.env_dir == data_dir / "engines" / "whisperx"
    if sys.platform == "win32":
        assert env.python == env.env_dir / "Scripts" / "python.exe"
    else:
        assert env.python == env.env_dir / "bin" / "python"


def test_install_command_uses_lock_exactly(tmp_path):
    command = envs.install_command(envs.WHISPERX, tmp_path / "uv")
    assert command[:2] == [str(tmp_path / "uv"), "sync"]
    assert "--frozen" in command and "--no-config" in command
    assert command[command.index("--project") + 1] == str(envs.WHISPERX.definition_dir)


def test_uv_environment_keeps_downloads_in_data_dir(data_dir, monkeypatch):
    monkeypatch.setenv("VIRTUAL_ENV", "/somewhere/else")
    environ = envs.uv_environment(envs.WHISPERX)
    for key in ("UV_PROJECT_ENVIRONMENT", "UV_PYTHON_INSTALL_DIR", "UV_CACHE_DIR"):
        assert data_dir in Path(environ[key]).parents, key
    assert environ["UV_PYTHON_PREFERENCE"] == "only-managed"  # 원래 있던 파이썬은 쓰지 않음
    assert "VIRTUAL_ENV" not in environ


def fake_installed(env: envs.EngineEnv, lock_hash: str | None = None) -> None:
    env.python.parent.mkdir(parents=True, exist_ok=True)
    env.python.write_text("")
    marker = {"engine": env.name, "lock_hash": lock_hash or env.lock_hash()}
    (env.env_dir / envs.INSTALLED_MARKER).write_text(json.dumps(marker))


def test_installed_state(data_dir):
    env = envs.WHISPERX
    assert not env.is_installed()
    env.python.parent.mkdir(parents=True)
    env.python.write_text("")
    assert not env.is_installed(), "설치가 끝까지 되지 않았으면(표시 파일 없음) 설치 안 됨"
    fake_installed(env)
    assert env.is_installed() and env.is_up_to_date()
    fake_installed(env, lock_hash="old")
    assert env.is_installed() and not env.is_up_to_date()


def test_install_runs_uv_and_marks_done(data_dir, monkeypatch, tmp_path):
    """uv 대신 가짜 프로그램으로 설치 흐름만 확인한다 (진짜 설치는 용량이 커서 자동 테스트에서 하지 않음)"""
    env = envs.WHISPERX
    calls = []

    class FakeProcess:
        def __init__(self, command, env, **kwargs):
            calls.append((command, env))
            self.stdout = iter(["Resolved 119 packages\n", "Installed 119 packages\n"])
            fake_installed_python = Path(env["UV_PROJECT_ENVIRONMENT"]) / env_python_rel
            fake_installed_python.parent.mkdir(parents=True, exist_ok=True)
            fake_installed_python.write_text("")

        def wait(self):
            return 0

    env_python_rel = env.python.relative_to(env.env_dir)
    monkeypatch.setattr(envs, "find_uv", lambda: tmp_path / "uv")
    monkeypatch.setattr(envs.subprocess, "Popen", FakeProcess)
    lines = []
    envs.install(env, on_output=lines.append)
    assert lines == ["Resolved 119 packages", "Installed 119 packages"]
    assert env.is_installed() and env.is_up_to_date()
    assert calls[0][1]["UV_PROJECT_ENVIRONMENT"] == str(env.env_dir)


def test_install_failure_is_reported(data_dir, monkeypatch, tmp_path):
    class FailingProcess:
        def __init__(self, *args, **kwargs):
            self.stdout = iter(["error: network unreachable\n"])

        def wait(self):
            return 2

    monkeypatch.setattr(envs, "find_uv", lambda: tmp_path / "uv")
    monkeypatch.setattr(envs.subprocess, "Popen", FailingProcess)
    with pytest.raises(envs.EngineEnvError, match="인터넷 연결"):
        envs.install(envs.WHISPERX)
    assert not envs.WHISPERX.is_installed()


def test_install_without_uv(monkeypatch, data_dir):
    monkeypatch.setattr(envs, "find_uv", lambda: None)
    with pytest.raises(envs.EngineEnvError, match="uv"):
        envs.install(envs.WHISPERX)


def test_unknown_engine():
    with pytest.raises(envs.EngineEnvError):
        envs.get_env("nope")
