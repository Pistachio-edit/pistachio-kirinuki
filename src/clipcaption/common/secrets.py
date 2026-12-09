"""비밀 정보 저장 — OS 보안 저장소 (Mac 키체인, Windows 자격 증명 관리자). CLAUDE.md 규칙 5, SPEC.md 2장.

- 이름(service)은 app-identity.toml 의 keyring_service. 항목 이름(account)으로 구분한다 (예: "huggingface-token").
- 같은 컴퓨터의 같은 사용자 계정에서만 풀 수 있게 OS 가 암호화한다. 이 프로그램은 비밀 값을 파일·로그에 남기지 않는다.
- 저장소를 쓸 수 없으면(잠김, 지원하지 않는 컴퓨터) SecretStoreError — 메시지는 사용자에게 그대로 보여 줄 수 있는 문장.
"""

from __future__ import annotations

from clipcaption.identity import get_identity


class SecretStoreError(RuntimeError):
    """보안 저장소를 쓸 수 없을 때"""


def _service() -> str:
    return get_identity().keyring_service


def _keyring():
    import keyring

    return keyring


def get_secret(name: str) -> str | None:
    """저장한 비밀 값 (없으면 None)"""
    try:
        value = _keyring().get_password(_service(), name)
    except Exception as error:  # 저장소 잠김·없음 등
        raise SecretStoreError(f"보안 저장소를 읽지 못했습니다 ({type(error).__name__}).") from None
    return value or None


def set_secret(name: str, value: str) -> None:
    try:
        _keyring().set_password(_service(), name, value)
    except Exception as error:
        raise SecretStoreError(f"보안 저장소에 저장하지 못했습니다 ({type(error).__name__}).") from None


def delete_secret(name: str) -> bool:
    """지웠으면 True, 원래 없었으면 False"""
    keyring = _keyring()
    try:
        if keyring.get_password(_service(), name) is None:
            return False
        keyring.delete_password(_service(), name)
    except Exception as error:
        raise SecretStoreError(f"보안 저장소에서 지우지 못했습니다 ({type(error).__name__}).") from None
    return True
