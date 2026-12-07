"""Premiere 플러그인 빌드 (scripts/build_premiere_plugin.py) — 1단계."""

from __future__ import annotations

import json

from clipcaption.identity import get_identity

from conftest import PLUGIN_SRC, load_script

builder = load_script("build_premiere_plugin")


def test_manifest_values_come_from_identity():
    ident = get_identity()
    manifest = builder.make_manifest(ident)
    assert manifest["id"] == ident.uxp_plugin_id
    assert manifest["name"] == ident.app_name
    assert manifest["requiredPermissions"]["launchProcess"]["schemes"] == [ident.url_scheme]
    assert all(e["label"]["default"] == ident.app_name for e in manifest["entrypoints"])
    assert builder.PLACEHOLDER not in json.dumps(manifest)
    assert manifest["host"]["app"] == "premierepro"
    assert manifest["host"]["minVersion"] == "25.6.0"  # SPEC.md 4장: Premiere 25.6 이상


def test_network_domains_use_localhost_for_every_port():
    """Premiere UXP 는 127.0.0.1 주소를 막는다 → localhost 가 반드시 먼저 있어야 한다 (1단계 확인)"""
    ident = get_identity()
    hosts = builder.plugin_engine_hosts(ident)
    assert hosts[0] == "localhost"
    domains = builder.network_domains(ident)
    for port in ident.engine_ports:
        assert f"http://localhost:{port}" in domains
        assert f"ws://localhost:{port}" in domains
    assert len(domains) == len(set(domains))


def test_identity_js(plugin_js):
    ident = get_identity()
    values = plugin_js.eval('load("/identity.js")')
    assert values == {
        "appName": ident.app_name,
        "pluginId": ident.uxp_plugin_id,
        "pluginVersion": "0.0.0-test",
        "urlScheme": ident.url_scheme,
        "engineServiceId": ident.engine_service_id,
        "engineHosts": builder.plugin_engine_hosts(ident),
        "enginePorts": list(ident.engine_ports),
    }


def test_build_output(tmp_path):
    out = tmp_path / "plugin"
    manifest_path = builder.build_plugin(out)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["id"] == get_identity().uxp_plugin_id
    assert (out / "identity.js").is_file()
    assert (out / manifest["main"]).is_file()
    for source in PLUGIN_SRC.rglob("*"):
        if source.is_file() and source.name != ".DS_Store":
            copied = out / source.relative_to(PLUGIN_SRC)
            assert copied.read_bytes() == source.read_bytes(), copied


def test_build_removes_stale_files_but_keeps_folder(tmp_path):
    """Load & Watch 가 계속 되도록 출력 폴더는 그대로 두고, 소스에서 지운 파일만 지운다"""
    out = tmp_path / "plugin"
    builder.build_plugin(out)
    stale = out / "lib" / "old-file.js"
    stale.write_text("// 지워진 파일", encoding="utf-8")
    (out / "empty-dir").mkdir()
    builder.build_plugin(out)
    assert not stale.exists()
    assert not (out / "empty-dir").exists()
    assert (out / "manifest.json").is_file() and (out / "identity.js").is_file()
