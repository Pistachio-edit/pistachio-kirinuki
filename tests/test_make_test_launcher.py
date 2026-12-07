"""[앱 실행] 버튼 시험용 가짜 앱 (scripts/make_test_launcher.py) — 만들지는 않고 내용만 확인."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from clipcaption.identity import get_identity

from conftest import load_script

launcher = load_script("make_test_launcher")


def test_names_come_from_identity():
    ident = get_identity()
    assert launcher.launcher_bundle_id(ident) == f"{ident.macos_bundle_id}.uxp-test-launcher"
    path = launcher.launcher_path(ident)
    assert path.name == f"{ident.app_name} Test Launcher.app"
    assert "build" in path.parts  # git 에 올라가지 않는 곳에 만든다


@pytest.mark.skipif(sys.platform != "darwin", reason="Mac 전용 개발 도구 (AppleScript)")
def test_applescript_quotes_paths():
    repo = Path('/tmp/my "repo" folder')
    script = launcher.applescript_text(repo, "/opt/uv bin/uv", Path("/tmp/log file.log"))
    assert "on open location theURL" in script and "on run" in script
    # AppleScript 문자열 안의 " 는 \" 로, 셸에는 quoted form of 로 넘긴다
    assert '"/tmp/my \\"repo\\" folder"' in script
    assert script.count("quoted form of") == 3
    assert "scripts/uxp_test_server.py" in script
