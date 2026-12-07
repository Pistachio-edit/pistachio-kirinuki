"""프로그램 이름과 내부 ID를 app-identity.toml 에서 읽어 온다.

이름과 ID는 반드시 이 모듈을 통해 가져다 쓴다. 코드에 직접 적지 않는다.

    from clipcaption.identity import get_identity
    window.setWindowTitle(get_identity().app_name)
"""

from __future__ import annotations

import sys
import tomllib
from dataclasses import dataclass
from functools import cache
from pathlib import Path

IDENTITY_FILE_NAME = "app-identity.toml"


@dataclass(frozen=True)
class AppIdentity:
    # [display] — 사용자에게 보이는 이름
    app_name: str
    # [ids] — 배포 후 바꾸지 않는 내부 ID
    codename: str
    macos_bundle_id: str
    uxp_plugin_id: str
    windows_installer_guid: str
    windows_app_user_model_id: str
    data_dir_name: str
    keyring_service: str
    url_scheme: str
    engine_service_id: str
    # [engine] — 엔진 로컬 서버 접속 정보
    engine_host: str
    engine_ports: tuple[int, ...]


def find_identity_file() -> Path:
    """app-identity.toml 위치를 찾는다."""
    candidates: list[Path] = []
    bundle_dir = getattr(sys, "_MEIPASS", None)  # 설치용으로 묶은 앱에서 실행될 때 (12단계)
    if bundle_dir:
        candidates.append(Path(bundle_dir) / IDENTITY_FILE_NAME)
    # 개발 중: 저장소 최상위 (src/clipcaption/identity.py 기준 두 단계 위)
    candidates.append(Path(__file__).resolve().parents[2] / IDENTITY_FILE_NAME)

    for path in candidates:
        if path.is_file():
            return path
    searched = ", ".join(str(p) for p in candidates)
    raise FileNotFoundError(f"{IDENTITY_FILE_NAME} 파일을 찾을 수 없습니다: {searched}")


def load_identity(path: Path | None = None) -> AppIdentity:
    """파일을 읽어 AppIdentity 로 만든다. 항목이 빠져 있으면 어떤 항목인지 알려 준다."""
    path = path or find_identity_file()
    with path.open("rb") as f:
        data = tomllib.load(f)

    def section(name: str) -> dict:
        if name not in data:
            raise KeyError(f"{path.name}에 [{name}] 구역이 없습니다")
        return data[name]

    display, ids, engine = section("display"), section("ids"), section("engine")
    try:
        return AppIdentity(
            app_name=display["app_name"],
            codename=ids["codename"],
            macos_bundle_id=ids["macos_bundle_id"],
            uxp_plugin_id=ids["uxp_plugin_id"],
            windows_installer_guid=ids["windows_installer_guid"],
            windows_app_user_model_id=ids["windows_app_user_model_id"],
            data_dir_name=ids["data_dir_name"],
            keyring_service=ids["keyring_service"],
            url_scheme=ids["url_scheme"],
            engine_service_id=ids["engine_service_id"],
            engine_host=engine["host"],
            engine_ports=tuple(engine["ports"]),
        )
    except KeyError as missing:
        raise KeyError(f"{path.name}에 {missing} 항목이 없습니다") from None


@cache
def get_identity() -> AppIdentity:
    """앱 전체에서 쓰는 이름·ID (한 번만 읽고 재사용)."""
    return load_identity()
