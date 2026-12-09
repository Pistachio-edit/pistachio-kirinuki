"""화자 구분용 Hugging Face 토큰 (engine/hf_token.py, common/secrets.py, 명령줄 token — 5단계).

토큰은 OS 보안 저장소에만 둔다 (테스트에서는 conftest 의 메모리 저장소). 파일·화면·요청 파일에 남지 않는지도 본다.
인터넷 확인(check_token)은 가짜 응답으로 시험한다.
"""

import io
import json
import urllib.error

import pytest

from clipcaption.common import secrets
from clipcaption.engine import cli, hf_token
from clipcaption.engine import transcribe as tr
from clipcaption.identity import get_identity

TOKEN = "hf_" + "Ab1" * 12  # 가짜 토큰 (모양만)


# ── 보안 저장소 ──


def test_secrets_use_app_keyring_service(memory_secrets):
    secrets.set_secret("x", "값")
    assert memory_secrets.values == {(get_identity().keyring_service, "x"): "값"}
    assert secrets.get_secret("x") == "값"
    assert secrets.delete_secret("x") is True
    assert secrets.delete_secret("x") is False
    assert secrets.get_secret("x") is None


def test_secret_store_problem_is_friendly(memory_secrets):
    memory_secrets.fail = True
    for call in (lambda: secrets.get_secret("x"), lambda: secrets.set_secret("x", "y"),
                 lambda: secrets.delete_secret("x")):
        with pytest.raises(secrets.SecretStoreError, match="보안 저장소"):
            call()


# ── 토큰 모양·저장 ──


@pytest.mark.parametrize("pasted", [TOKEN, f"  {TOKEN}\n", f"'{TOKEN}'", f'"{TOKEN}"'])
def test_clean_token_accepts_pasted_text(pasted):
    assert hf_token.clean_token(pasted) == TOKEN


@pytest.mark.parametrize("pasted", ["", "hf_short", "abc" * 20, f"{TOKEN} 그리고 다른 글", "hf_" + "가" * 30])
def test_clean_token_rejects_other_text(pasted):
    with pytest.raises(hf_token.TokenError, match="hf_"):
        hf_token.clean_token(pasted)


def test_save_load_delete_token(memory_secrets):
    assert hf_token.load_token() is None
    hf_token.save_token(f" {TOKEN} ")
    assert hf_token.load_token() == TOKEN
    assert list(memory_secrets.values) == [(get_identity().keyring_service, hf_token.SECRET_NAME)]
    assert hf_token.delete_token() and hf_token.load_token() is None


# ── 인터넷 확인 (가짜 응답) ──


class FakeResponse:
    def __init__(self, status):
        self.status = status

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def fake_opener(whoami=200, model=200, offline=False):
    seen = []

    def opener(request, timeout):
        seen.append((request.full_url, request.get_method(), request.get_header("Authorization"), timeout))
        if offline:
            raise urllib.error.URLError("no network")
        status = whoami if request.full_url == hf_token.WHOAMI_URL else model
        if status >= 400:
            raise urllib.error.HTTPError(request.full_url, status, "error", {}, None)
        return FakeResponse(status)

    opener.seen = seen
    return opener


def test_check_token_ok():
    opener = fake_opener()
    check = hf_token.check_token(TOKEN, opener)
    assert check.ok and check.status == "ok"
    # 토큰은 Hugging Face 에만, 인증 머리글로만 보낸다
    assert [(url, method) for url, method, _auth, _t in opener.seen] == [
        (hf_token.WHOAMI_URL, "GET"), (hf_token.MODEL_FILE_URL, "HEAD")]
    assert all(url.startswith("https://huggingface.co/") for url, *_ in opener.seen)
    assert all(auth == f"Bearer {TOKEN}" for _u, _m, auth, _t in opener.seen)
    assert TOKEN not in check.message


@pytest.mark.parametrize("whoami, model, status", [
    (401, 200, "invalid"), (200, 403, "terms"), (200, 401, "terms"), (500, 200, "offline"), (200, 404, "offline"),
])
def test_check_token_problems(whoami, model, status):
    check = hf_token.check_token(TOKEN, fake_opener(whoami, model))
    assert check.status == status and not check.ok
    if status == "terms":
        assert hf_token.MODEL_PAGE in check.message


def test_check_token_without_internet():
    check = hf_token.check_token(TOKEN, fake_opener(offline=True))
    assert check.status == "offline" and "연결" in check.message


# ── 명령줄: token / token set / check / delete ──


def run_cli(argv, monkeypatch, capsys, stdin_text=None, check=None):
    if stdin_text is not None:
        monkeypatch.setattr("sys.stdin", io.StringIO(stdin_text))
    if check is not None:
        monkeypatch.setattr(hf_token, "check_token", lambda token: check)
    code = cli.main(argv)
    out = capsys.readouterr()
    return code, out.out + out.err


def test_cli_token_set_saves_and_never_prints_token(monkeypatch, capsys):
    ok = hf_token.TokenCheck("ok", "토큰이 맞고, 화자 구분 모델을 받을 수 있습니다.")
    code, output = run_cli(["token", "set"], monkeypatch, capsys, stdin_text=TOKEN + "\n", check=ok)
    assert code == 0 and hf_token.load_token() == TOKEN
    assert TOKEN not in output and "저장했습니다" in output
    code, output = run_cli(["token"], monkeypatch, capsys)
    assert code == 0 and "저장되어 있음" in output and TOKEN not in output


def test_cli_token_set_refuses_wrong_token(monkeypatch, capsys):
    bad = hf_token.TokenCheck("invalid", "토큰이 맞지 않습니다.")
    code, output = run_cli(["token", "set"], monkeypatch, capsys, stdin_text=TOKEN, check=bad)
    assert code == 1 and hf_token.load_token() is None and "저장하지 않았습니다" in output
    code, output = run_cli(["token", "set"], monkeypatch, capsys, stdin_text="아무 글")
    assert code == 2 and hf_token.load_token() is None


def test_cli_token_set_keeps_token_when_terms_needed_or_offline(monkeypatch, capsys):
    terms = hf_token.TokenCheck("terms", "약관에 동의하지 않았습니다.")
    code, output = run_cli(["token", "set"], monkeypatch, capsys, stdin_text=TOKEN, check=terms)
    assert code == 1 and hf_token.load_token() == TOKEN and "약관" in output
    hf_token.delete_token()
    offline = hf_token.TokenCheck("offline", "연결하지 못했습니다.")
    code, _output = run_cli(["token", "set"], monkeypatch, capsys, stdin_text=TOKEN, check=offline)
    assert code == 0 and hf_token.load_token() == TOKEN


def test_cli_token_set_without_check(monkeypatch, capsys):
    monkeypatch.setattr(hf_token, "check_token", lambda token: pytest.fail("인터넷에 묻지 않아야 함"))
    code, _output = run_cli(["token", "set", "--no-check"], monkeypatch, capsys, stdin_text=TOKEN)
    assert code == 0 and hf_token.load_token() == TOKEN


def test_cli_token_status_check_delete(monkeypatch, capsys):
    code, output = run_cli(["token"], monkeypatch, capsys)
    assert code == 0 and "저장되어 있지 않음" in output and hf_token.TOKEN_PAGE in output
    code, output = run_cli(["token", "check"], monkeypatch, capsys)
    assert code == 1 and "token set" in output
    hf_token.save_token(TOKEN)
    code, output = run_cli(["token", "check"], monkeypatch, capsys, check=hf_token.TokenCheck("ok", "확인"))
    assert code == 0
    code, output = run_cli(["token", "delete"], monkeypatch, capsys)
    assert code == 0 and hf_token.load_token() is None and "지웠습니다" in output


def test_cli_secret_store_problem(monkeypatch, capsys, memory_secrets):
    memory_secrets.fail = True
    code, output = run_cli(["token"], monkeypatch, capsys)
    assert code == 1 and "보안 저장소" in output


# ── 자막 만들기: 토큰은 요청 파일이 아니라 환경 변수로만 ──


def test_token_goes_to_worker_only_through_environment(monkeypatch, tmp_path):
    hf_token.save_token(TOKEN)
    captured = {}

    class FakePopen:
        def __init__(self, command, env=None, **kwargs):
            captured["env"] = env
            captured["request"] = json.loads(open(command[-1], encoding="utf-8").read())
            self.stdout = io.StringIO(json.dumps({"event": "done"}) + "\n")
            self.stderr = io.StringIO("")
            out = captured["request"]["output"]
            open(out, "w", encoding="utf-8").write(json.dumps({"language": "ko", "segments": []}))

        def wait(self, timeout=None):
            return 0

        def poll(self):
            return 0

    monkeypatch.setattr(tr.subprocess, "Popen", FakePopen)
    monkeypatch.setattr(tr, "worker_command", lambda env, request_file: ["python", str(request_file)])
    job = {"audio": "a.wav", "diarize": True}
    tr.run_worker(object(), job, tmp_path, secret_env={"HF_TOKEN": tr.diarize_token()})
    assert captured["env"]["HF_TOKEN"] == TOKEN
    assert TOKEN not in json.dumps(captured["request"])  # 요청 파일에는 없다
    # 화자 구분을 하지 않으면 환경도 그대로 (토큰을 넘기지 않음)
    tr.run_worker(object(), {"audio": "a.wav"}, tmp_path)
    assert captured["env"] is None


def test_diarize_token_problem_becomes_note(memory_secrets):
    memory_secrets.fail = True
    events = []
    assert tr.diarize_token(events.append) is None
    assert events[0]["event"] == "note" and "토큰" in events[0]["message"]
