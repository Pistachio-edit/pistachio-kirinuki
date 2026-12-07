"""Premiere 플러그인 빌드: premiere-plugin/ → build/premiere-plugin/

- manifest.json 의 이름·플러그인 ID·접속 주소·앱 열기 주소를 app-identity.toml 에서 채운다.
- 플러그인 코드가 쓸 identity.js (이름·ID·포트)를 만든다.
- 소스 파일을 복사한다. UXP Developer Tool 의 "Load & Watch" 가 계속 동작하도록
  출력 폴더 자체는 지우지 않고 바뀐 파일만 고친다.

사용법:
    uv run python scripts/build_premiere_plugin.py
그다음 UXP Developer Tool 에서 build/premiere-plugin/manifest.json 을 추가(Add Plugin)한다.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from clipcaption.identity import AppIdentity, get_identity

REPO_ROOT = Path(__file__).resolve().parents[1]
PLUGIN_DIR = REPO_ROOT / "premiere-plugin"
SOURCE_DIR = PLUGIN_DIR / "src"
TEMPLATE = PLUGIN_DIR / "manifest.template.json"
DEFAULT_OUT = REPO_ROOT / "build" / "premiere-plugin"
PLACEHOLDER = "__FROM_APP_IDENTITY__"
GENERATED_FILES = {"manifest.json", "identity.js"}


def plugin_engine_hosts(ident: AppIdentity) -> list[str]:
    """플러그인이 앱(엔진)을 찾을 때 쓰는 주소 이름.

    엔진은 127.0.0.1 에서만 받는다. Mac 의 Premiere 는 보안 설정상 http:// 연결을
    "localhost" 이름에만 허용하므로(Premiere Info.plist 의 ATS 예외) localhost 를 먼저 시도한다.
    """
    hosts = ["localhost", ident.engine_host]
    return list(dict.fromkeys(hosts))


def network_domains(ident: AppIdentity) -> list[str]:
    domains = []
    for host in plugin_engine_hosts(ident):
        for port in ident.engine_ports:
            domains += [f"http://{host}:{port}", f"ws://{host}:{port}"]
    return domains


def make_manifest(ident: AppIdentity) -> dict:
    manifest = json.loads(TEMPLATE.read_text(encoding="utf-8"))
    manifest["id"] = ident.uxp_plugin_id
    manifest["name"] = ident.app_name
    permissions = manifest["requiredPermissions"]
    permissions["network"]["domains"] = network_domains(ident)
    permissions["launchProcess"]["schemes"] = [ident.url_scheme]
    for entry in manifest["entrypoints"]:
        entry["label"]["default"] = ident.app_name
    leftover = PLACEHOLDER in json.dumps(manifest)
    if leftover:
        raise ValueError(f"manifest.template.json 에 채우지 못한 {PLACEHOLDER} 가 남아 있습니다")
    return manifest


def make_identity_js(ident: AppIdentity, plugin_version: str) -> str:
    values = {
        "appName": ident.app_name,
        "pluginId": ident.uxp_plugin_id,
        "pluginVersion": plugin_version,
        "urlScheme": ident.url_scheme,
        "engineServiceId": ident.engine_service_id,
        "engineHosts": plugin_engine_hosts(ident),
        "enginePorts": list(ident.engine_ports),
    }
    body = json.dumps(values, ensure_ascii=False, indent=2)
    return (
        "// 빌드할 때 app-identity.toml 에서 만든 파일입니다. 직접 고치지 마세요.\n"
        "// (scripts/build_premiere_plugin.py)\n"
        f'"use strict";\nmodule.exports = {body};\n'
    )


def _write_if_changed(path: Path, data: bytes) -> None:
    if path.exists() and path.read_bytes() == data:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


def build_plugin(out_dir: Path = DEFAULT_OUT) -> Path:
    """플러그인을 out_dir 에 만들고 manifest.json 경로를 돌려준다."""
    ident = get_identity()
    out_dir.mkdir(parents=True, exist_ok=True)

    sources = {p.relative_to(SOURCE_DIR) for p in SOURCE_DIR.rglob("*") if p.is_file() and p.name != ".DS_Store"}
    for rel in sorted(sources):
        _write_if_changed(out_dir / rel, (SOURCE_DIR / rel).read_bytes())

    # 소스에서 지운 파일은 출력에서도 지운다 (만든 파일은 그대로)
    for path in sorted(out_dir.rglob("*"), reverse=True):
        rel = path.relative_to(out_dir)
        if path.is_file() and rel not in sources and str(rel) not in GENERATED_FILES:
            path.unlink()
        elif path.is_dir() and not any(path.iterdir()):
            path.rmdir()

    manifest = make_manifest(ident)
    manifest_bytes = (json.dumps(manifest, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    _write_if_changed(out_dir / "manifest.json", manifest_bytes)
    _write_if_changed(out_dir / "identity.js", make_identity_js(ident, manifest["version"]).encode("utf-8"))
    return out_dir / "manifest.json"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="출력 폴더")
    parser.add_argument("--clean", action="store_true", help="출력 폴더를 지우고 새로 만들기")
    args = parser.parse_args()
    if args.clean and args.out.exists():
        shutil.rmtree(args.out)
    manifest_path = build_plugin(args.out)
    print(f"플러그인 빌드 완료: {manifest_path}")


if __name__ == "__main__":
    main()
