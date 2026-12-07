"""1단계 테스트 서버 (scripts/uxp_test_server.py) — 플러그인 ↔ 앱 연결 시험용."""

from __future__ import annotations

import json
import socket
import wave

import pytest
from fastapi.testclient import TestClient

from clipcaption.identity import get_identity

from conftest import load_script

server = load_script("uxp_test_server")


@pytest.fixture
def client(tmp_path):
    with TestClient(server.create_app(tmp_path)) as c:
        yield c


def test_hello_identifies_our_service(client):
    body = client.get("/hello").json()
    assert body["service"] == get_identity().engine_service_id
    assert body["app_name"] == get_identity().app_name
    assert body["test_server"] is True


def test_test_srt_saves_text(client, tmp_path):
    text = "1\n00:00:00,000 --> 00:00:01,000\n안녕하세요\n"
    body = client.post("/test-srt", json={"file_name": "test-1.srt", "text": text}).json()
    saved = tmp_path / "srt" / "test-1.srt"
    assert body["path"] == str(saved.resolve())
    assert saved.read_text(encoding="utf-8") == text


@pytest.mark.parametrize(
    ("file_name", "expected"),
    [("../../evil.srt", "evil.srt"), ("자막 1.srt", "1.srt"), ("noext", None), ("", None), ("/etc/passwd.srt", "etcpasswd.srt")],
)
def test_test_srt_file_name_stays_in_folder(client, tmp_path, file_name, expected):
    body = client.post("/test-srt", json={"file_name": file_name, "text": "x"}).json()
    saved = tmp_path / "srt"
    path = saved.resolve() / (expected or "")
    if expected:
        assert body["path"] == str(path)
    else:
        assert body["path"].startswith(str(saved.resolve())) and body["path"].endswith(".srt")


def test_test_srt_rejects_empty_text(client):
    assert client.post("/test-srt", json={"file_name": "a.srt", "text": ""}).status_code == 422


def test_websocket_ping_and_progress(client):
    with client.websocket_connect("/ws") as ws:
        ws.send_json({"type": "ping"})
        assert ws.receive_json() == {"type": "pong"}
        ws.send_json({"type": "progress-test", "steps": 2})
        first = ws.receive_json()
        second = ws.receive_json()
        done = ws.receive_json()
    assert (first["type"], first["percent"]) == ("progress", 50)
    assert (second["type"], second["percent"]) == ("progress", 100)
    assert done["type"] == "progress-done"


def test_dev_command_reaches_connected_plugin(client):
    assert client.post("/dev/command", json={"cmd": "read"}).status_code == 409  # 연결된 플러그인 없음
    with client.websocket_connect("/ws") as ws:
        ws.send_json({"type": "ping"})
        ws.receive_json()
        body = client.post("/dev/command", json={"cmd": "read"}).json()
        message = ws.receive_json()
    assert body["sent_to"] == 1
    assert message == {"type": "command", "cmd": "read", "id": body["id"]}


def test_dev_report_is_saved(client, tmp_path):
    assert client.get("/dev/reports/latest").status_code == 404
    client.post("/dev/report", json={"kind": "../selftest", "report": {"ok": True}})
    latest = client.get("/dev/reports/latest").json()
    assert latest["report"] == {"ok": True}
    names = [p.name for p in (tmp_path / "reports").iterdir()]
    assert "latest.json" in names
    assert any(n.endswith("-selftest.json") for n in names)


def test_plugin_log_lines_are_written(client, tmp_path):
    with client.websocket_connect("/ws") as ws:
        ws.send_json({"type": "log", "level": "info", "message": "안녕"})
        ws.send_json({"type": "ping"})
        ws.receive_json()
    lines = [json.loads(line) for line in (tmp_path / "plugin-log.jsonl").read_text(encoding="utf-8").splitlines()]
    assert any(e.get("event") == "plugin-log" and e.get("message") == "안녕" for e in lines)


def test_test_media_without_ffmpeg_makes_sound_files(tmp_path, monkeypatch):
    monkeypatch.setattr(server, "find_ffmpeg", lambda: None)
    files = server.ensure_test_media(tmp_path)
    assert [f["key"] for f in files] == [m[0] for m in server.TEST_MEDIA]
    for f, (_, seconds, *_rest) in zip(files, server.TEST_MEDIA):
        assert f["kind"] == "audio"
        with wave.open(f["path"]) as w:
            assert w.getnframes() / w.getframerate() == pytest.approx(seconds, abs=0.01)


def test_choose_port_skips_busy_port():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as busy:
        busy.bind(("127.0.0.1", 0))
        busy.listen()
        busy_port = busy.getsockname()[1]
        assert not server.port_is_free("127.0.0.1", busy_port)
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
            probe.bind(("127.0.0.1", 0))
            free_port = probe.getsockname()[1]
        assert server.choose_port("127.0.0.1", (busy_port, free_port)) == free_port
        assert server.choose_port("127.0.0.1", (busy_port,)) is None


def test_server_listens_only_on_this_computer():
    """앱(엔진)은 내 컴퓨터 안에서만 접속을 받는다 (SPEC.md 2장)"""
    assert get_identity().engine_host == "127.0.0.1"
