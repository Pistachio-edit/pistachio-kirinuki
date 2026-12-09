"""Hugging Face 토큰 — 화자 구분 모델을 받을 때 필요하다 (SPEC.md 4.1 화자분리, 5단계).

- 화자 구분 모델(pyannote/speaker-diarization-community-1)은 무료지만, Hugging Face 계정으로 모델 페이지에서
  약관에 동의한 뒤 그 계정의 토큰으로만 받을 수 있다. 한 번 받으면 토큰 없이도 쓴다 (인터넷 없이도).
- 토큰은 OS 보안 저장소에 저장한다 (common/secrets.py). 파일·로그·화면에 그대로 보여 주지 않는다.
- 확인(check_token): Hugging Face 에 토큰이 맞는지, 그 계정이 모델 약관에 동의했는지 묻는다 (인터넷 — 모델 받기 용도).
  주고받는 내용(계정 이름 등)은 저장하거나 보여 주지 않는다.
"""

from __future__ import annotations

import re
import urllib.error
import urllib.request
from dataclasses import dataclass

from clipcaption.common import secrets

SECRET_NAME = "huggingface-token"
DIARIZATION_MODEL = "pyannote/speaker-diarization-community-1"  # workers/whisperx_worker.py 와 같은 모델
MODEL_PAGE = f"https://huggingface.co/{DIARIZATION_MODEL}"
TOKEN_PAGE = "https://huggingface.co/settings/tokens"
WHOAMI_URL = "https://huggingface.co/api/whoami-v2"
MODEL_FILE_URL = f"https://huggingface.co/{DIARIZATION_MODEL}/resolve/main/config.yaml"
TIMEOUT = 15  # 초

_TOKEN_SHAPE = re.compile(r"hf_[A-Za-z0-9]{20,}")

HOW_TO = (
    "Hugging Face 토큰 만드는 법:\n"
    "  1. https://huggingface.co 에 가입하고 로그인합니다 (무료).\n"
    f"  2. {MODEL_PAGE} 에서 약관에 동의합니다.\n"
    f"  3. {TOKEN_PAGE} 에서 'Create new token' → 'Read' → 만들기 → hf_ 로 시작하는 토큰을 복사합니다."
)


class TokenError(ValueError):
    """토큰 모양이 맞지 않을 때 (메시지는 사용자에게 그대로 보여 줄 수 있는 문장)"""


def clean_token(text: str) -> str:
    """붙여 넣은 글에서 토큰만: 앞뒤 띄어쓰기·줄바꿈·따옴표를 뺀다. 모양이 아니면 TokenError."""
    token = str(text or "").strip().strip("'\"").strip()
    if not _TOKEN_SHAPE.fullmatch(token):
        raise TokenError("Hugging Face 토큰 모양이 아닙니다 (hf_ 로 시작하는 긴 글자). 복사한 토큰을 다시 붙여 넣어 주세요.")
    return token


def load_token() -> str | None:
    return secrets.get_secret(SECRET_NAME)


def save_token(token: str) -> None:
    secrets.set_secret(SECRET_NAME, clean_token(token))


def delete_token() -> bool:
    return secrets.delete_secret(SECRET_NAME)


@dataclass(frozen=True)
class TokenCheck:
    status: str  # ok / invalid(토큰이 틀림) / terms(모델 약관 동의 필요) / offline(확인하지 못함)
    message: str

    @property
    def ok(self) -> bool:
        return self.status == "ok"


def _status(url: str, token: str, method: str, opener) -> int:
    request = urllib.request.Request(url, method=method, headers={"Authorization": f"Bearer {token}"})
    try:
        with opener(request, timeout=TIMEOUT) as response:
            return int(response.status)
    except urllib.error.HTTPError as error:
        return int(error.code)


def check_token(token: str, opener=urllib.request.urlopen) -> TokenCheck:
    """토큰이 맞는지, 화자 구분 모델을 받을 수 있는지 Hugging Face 에 묻는다."""
    try:
        whoami = _status(WHOAMI_URL, token, "GET", opener)
        if whoami == 401:
            return TokenCheck("invalid", "토큰이 맞지 않습니다 (지웠거나 잘못 복사한 토큰). " + TOKEN_PAGE
                              + " 에서 새로 만들어 주세요.")
        model = _status(MODEL_FILE_URL, token, "HEAD", opener)
    except (urllib.error.URLError, OSError) as error:
        return TokenCheck("offline", f"Hugging Face 에 연결하지 못해 확인하지 못했습니다 ({type(error).__name__}).")
    if whoami != 200:
        return TokenCheck("offline", f"Hugging Face 가 응답하지 않아 확인하지 못했습니다 (응답 {whoami}).")
    if model in (401, 403):
        return TokenCheck("terms", f"화자 구분 모델 약관에 아직 동의하지 않았습니다. {MODEL_PAGE} 에서 "
                                   "로그인한 채로 동의해 주세요 (토큰을 만든 계정과 같은 계정).")
    if model >= 400:
        return TokenCheck("offline", f"화자 구분 모델을 확인하지 못했습니다 (응답 {model}).")
    return TokenCheck("ok", "토큰이 맞고, 화자 구분 모델을 받을 수 있습니다.")
