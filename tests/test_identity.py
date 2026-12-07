"""app-identity.toml(이름·내부 ID)이 올바른지 확인한다."""

import re
from pathlib import Path

import pytest

from clipcaption.identity import AppIdentity, get_identity, load_identity

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def ident() -> AppIdentity:
    return get_identity()


def test_file_loads(ident):
    assert ident.app_name.strip() == ident.app_name != ""


def test_ids_do_not_contain_app_name(ident):
    """내부 ID는 이름과 무관해야 한다 (이름이 바뀌어도 ID는 그대로)."""
    name_words = [w.lower() for w in ident.app_name.split() if len(w) >= 4]
    id_values = [
        ident.codename, ident.macos_bundle_id, ident.uxp_plugin_id,
        ident.windows_app_user_model_id, ident.data_dir_name,
        ident.keyring_service, ident.url_scheme, ident.engine_service_id,
    ]
    for value in id_values:
        for word in name_words:
            assert word not in value.lower(), f"ID '{value}'에 이름 '{word}'가 들어 있음"


@pytest.mark.parametrize(
    "field", ["macos_bundle_id", "uxp_plugin_id", "windows_app_user_model_id", "keyring_service"]
)
def test_reverse_dns_ids(ident, field):
    value = getattr(ident, field)
    # 소문자·숫자·하이픈, 점으로 구분된 2칸 이상 (Mac 번들 ID / Windows AppUserModelID 둘 다 허용하는 형식)
    assert re.fullmatch(r"[a-z][a-z0-9-]*(\.[a-z][a-z0-9-]*)+", value), value
    assert len(value) <= 128


def test_windows_installer_guid(ident):
    assert re.fullmatch(
        r"\{[0-9A-F]{8}-[0-9A-F]{4}-[0-9A-F]{4}-[0-9A-F]{4}-[0-9A-F]{12}\}",
        ident.windows_installer_guid,
    )


def test_data_dir_name_is_safe_on_windows_and_mac(ident):
    assert re.fullmatch(r"[a-z0-9][a-z0-9-]*", ident.data_dir_name)


def test_url_scheme(ident):
    assert re.fullmatch(r"[a-z][a-z0-9+.-]*", ident.url_scheme)


def test_python_package_uses_codename(ident):
    assert (REPO_ROOT / "src" / ident.codename / "__init__.py").is_file()


def test_engine_listens_only_on_this_computer(ident):
    assert ident.engine_host == "127.0.0.1"  # SPEC.md 2장: 외부 접근 차단


def test_engine_ports(ident):
    ports = ident.engine_ports
    assert len(ports) >= 2, "기본 포트 + 예비 포트가 필요"
    assert len(set(ports)) == len(ports), "포트가 중복됨"
    for port in ports:
        # 1024 이하는 관리자 권한 필요, 49152 이상은 OS가 임시로 쓰는 구간
        assert 1024 < port < 49152, port


def test_missing_item_gives_clear_error(tmp_path):
    broken = tmp_path / "app-identity.toml"
    broken.write_text('[display]\napp_name = "x"\n[ids]\n[engine]\n', encoding="utf-8")
    with pytest.raises(KeyError, match="codename"):
        load_identity(broken)
