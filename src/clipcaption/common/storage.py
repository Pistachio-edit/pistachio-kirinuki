"""설정 파일(JSON) 읽기·저장 — 프리셋·찾아 바꾸기 목록 등 작은 설정 파일이 함께 쓴다.

- 저장은 임시 파일에 다 쓴 뒤 바꿔치기한다 (저장 중에 꺼져도 원래 파일이 깨지지 않게).
- 파일이 망가져 읽을 수 없으면 SettingsError (메시지는 사용자에게 그대로 보여 줄 수 있는 문장).
  망가진 파일을 몰래 지우거나 덮어쓰지 않는다 — 사용자가 만든 프리셋·목록이 사라지지 않게.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any


class SettingsError(RuntimeError):
    """설정 파일을 읽거나 저장하지 못했을 때"""


def read_json(path: Path, default: Any) -> Any:
    """JSON 파일을 읽는다. 파일이 없으면 default."""
    path = Path(path)
    if not path.is_file():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, ValueError) as error:
        raise SettingsError(
            f"설정 파일을 읽지 못했습니다: {path}\n파일이 망가졌으면 지우거나 다른 이름으로 바꾼 뒤 다시 시도하세요. ({error})"
        ) from None


def file_format(data: dict) -> int:
    """설정 파일의 형식 번호 (없으면 1). 사람이 고쳐서 숫자가 아니게 됐으면 SettingsError."""
    try:
        return int(data.get("format") or 1)
    except (TypeError, ValueError):
        raise SettingsError(f"설정 파일의 형식 번호가 맞지 않습니다: {data.get('format')!r}") from None


def write_json(path: Path, data: Any) -> None:
    """JSON 파일로 저장한다 (임시 파일에 쓴 뒤 바꿔치기)."""
    path = Path(path)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
        os.replace(tmp, path)
    except OSError as error:
        raise SettingsError(f"설정 파일을 저장하지 못했습니다: {path} ({error})") from None
