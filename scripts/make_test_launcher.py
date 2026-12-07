"""[앱 실행] 버튼 시험용 "가짜 앱" 만들기 (Mac 전용, 1단계).

진짜 앱은 9·12단계에서 만든다. 지금은 Premiere 플러그인의 [앱 실행] 버튼이
앱 열기 주소(app-identity.toml 의 url_scheme, 예: clipcaption://start)로 앱을 켤 수 있는지만 확인한다.

이 스크립트는 그 주소를 받으면 테스트 서버(scripts/uxp_test_server.py)를 켜는 작은 Mac 앱을
build/uxp-test/launcher/ 에 만들고 Mac 에 등록한다.

    uv run python scripts/make_test_launcher.py           # 만들고 등록
    uv run python scripts/make_test_launcher.py --remove  # 등록 해제하고 지우기

Windows 에서는 12단계 설치 프로그램이 주소를 등록한다 (레지스트리). 여기서는 만들지 않는다.
"""

from __future__ import annotations

import argparse
import plistlib
import shutil
import subprocess
import sys
from pathlib import Path

from clipcaption.identity import AppIdentity, get_identity

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = REPO_ROOT / "build" / "uxp-test" / "launcher"
LSREGISTER = Path(
    "/System/Library/Frameworks/CoreServices.framework/Frameworks/LaunchServices.framework/Support/lsregister"
)


def launcher_path(ident: AppIdentity) -> Path:
    return OUT_DIR / f"{ident.app_name} Test Launcher.app"


def launcher_bundle_id(ident: AppIdentity) -> str:
    return f"{ident.macos_bundle_id}.uxp-test-launcher"


def find_uv() -> str:
    found = shutil.which("uv")
    if found:
        return found
    candidate = Path.home() / ".local" / "bin" / "uv"
    if candidate.is_file():
        return str(candidate)
    raise FileNotFoundError("uv 를 찾을 수 없습니다")


def applescript_text(repo: Path, uv: str, log_file: Path) -> str:
    def q(text: str) -> str:
        return '"' + text.replace("\\", "\\\\").replace('"', '\\"') + '"'

    command = (
        f'"cd " & quoted form of {q(str(repo))} & " && nohup " & quoted form of {q(uv)} & '
        f'" run python scripts/uxp_test_server.py > " & quoted form of {q(str(log_file))} & " 2>&1 &"'
    )
    return f"""on run
\tstartServer()
end run

on open location theURL
\tstartServer()
end open location

on startServer()
\tdo shell script {command}
end startServer
"""


def make_launcher(ident: AppIdentity) -> Path:
    if sys.platform != "darwin":
        raise SystemExit("Mac 에서만 만듭니다.")
    app = launcher_path(ident)
    if app.exists():
        remove_launcher(ident)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    log_file = REPO_ROOT / "build" / "uxp-test" / "server.log"
    script = OUT_DIR / "launcher.applescript"
    script.write_text(applescript_text(REPO_ROOT, find_uv(), log_file), encoding="utf-8")
    subprocess.run(["osacompile", "-o", str(app), str(script)], check=True)

    info_path = app / "Contents" / "Info.plist"
    with info_path.open("rb") as f:
        info = plistlib.load(f)
    info["CFBundleIdentifier"] = launcher_bundle_id(ident)
    info["CFBundleName"] = f"{ident.app_name} Test Launcher"
    info["LSUIElement"] = True  # Dock 에 아이콘을 띄우지 않음
    info["CFBundleURLTypes"] = [
        {"CFBundleURLName": launcher_bundle_id(ident), "CFBundleURLSchemes": [ident.url_scheme]}
    ]
    with info_path.open("wb") as f:
        plistlib.dump(info, f)

    # Info.plist 를 고쳤으므로 다시 서명(이 컴퓨터용 임시 서명)하고 주소 형식을 Mac 에 등록
    subprocess.run(["codesign", "--force", "--deep", "--sign", "-", str(app)], check=True)
    subprocess.run([str(LSREGISTER), "-f", str(app)], check=True)
    return app


def remove_launcher(ident: AppIdentity) -> None:
    app = launcher_path(ident)
    if app.exists():
        subprocess.run([str(LSREGISTER), "-u", str(app)], check=False)
        shutil.rmtree(app)


def main() -> None:
    parser = argparse.ArgumentParser(description="[앱 실행] 버튼 시험용 가짜 앱 (Mac)")
    parser.add_argument("--remove", action="store_true", help="등록을 해제하고 지운다")
    args = parser.parse_args()
    ident = get_identity()
    if args.remove:
        remove_launcher(ident)
        print("시험용 실행기를 지웠습니다.")
        return
    app = make_launcher(ident)
    print(f"시험용 실행기를 만들고 등록했습니다: {app}")
    print(f"확인: open '{ident.url_scheme}://start'  → 테스트 서버가 켜집니다")


if __name__ == "__main__":
    main()
