"""1단계 테스트 서버 — Premiere 플러그인이 내 컴퓨터 안의 앱(엔진)에 연결되는지 시험한다.

진짜 엔진 서버는 8단계에서 만든다. 여기서는 연결 방식만 확인한다.

    uv run python scripts/uxp_test_server.py

- 127.0.0.1(app-identity.toml 의 engine.host)에서만 받는다.
- 포트는 engine.ports 후보를 차례로 써 본다. 이미 우리 서버가 떠 있으면 새로 띄우지 않는다.
- HTTP:      GET /hello, POST /test-srt (SRT 파일 저장)
- WebSocket: /ws  (ping→pong, 진행률 보내기 시험, 기록 받기, 개발용 원격 명령 전달)
- 개발용:     GET /dev/test-media, POST /dev/command, POST /dev/report, GET /dev/reports/latest

기록·결과는 build/uxp-test/ 에 남는다 (git 에 올라가지 않음).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import shutil
import socket
import struct
import subprocess
import sys
import time
import urllib.request
import wave
from datetime import datetime
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from pydantic import BaseModel, Field

from clipcaption.identity import get_identity

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_STATE_DIR = REPO_ROOT / "build" / "uxp-test"

# 시험 미디어: (key, 길이 초, 영상 포함 여부, 화면 색, 소리 높이 Hz)
TEST_MEDIA = [
    ("a", 8.0, True, "0x2a6fdb", 440),
    ("b", 5.0, False, None, 660),
    ("c", 6.0, True, "0xdb6f2a", 550),
]


# ── 시험 미디어 만들기 ────────────────────────────────────────────────


def write_tone_wav(path: Path, seconds: float, frequency: int, sample_rate: int = 48000) -> None:
    """ffmpeg 없이도 되는 시험용 소리 파일 (사인파)"""
    frames = int(seconds * sample_rate)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sample_rate)
        chunk = bytearray()
        for i in range(frames):
            value = int(0.2 * 32767 * math.sin(2 * math.pi * frequency * i / sample_rate))
            chunk += struct.pack("<h", value)
        w.writeframes(bytes(chunk))


def find_ffmpeg() -> str | None:
    found = shutil.which("ffmpeg")
    if found:
        return found
    candidate = Path.home() / ".local" / "bin" / ("ffmpeg.exe" if sys.platform == "win32" else "ffmpeg")
    return str(candidate) if candidate.is_file() else None


def ensure_test_media(media_dir: Path) -> list[dict]:
    """시험 미디어 3개를 만든다 (이미 있으면 그대로). 영상은 ffmpeg 가 있을 때만, 없으면 소리 파일로 대신."""
    media_dir.mkdir(parents=True, exist_ok=True)
    ffmpeg = find_ffmpeg()
    files = []
    for key, seconds, with_video, color, freq in TEST_MEDIA:
        if with_video and ffmpeg:
            path = media_dir / f"clip_{key}.mp4"
            if not path.is_file():
                cmd = [
                    ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
                    "-f", "lavfi", "-i", f"color=c={color}:s=1280x720:r=30:d={seconds}",
                    "-f", "lavfi", "-i", f"sine=frequency={freq}:sample_rate=48000:duration={seconds}",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(path),
                ]
                subprocess.run(cmd, check=True)
            kind = "video"
        else:
            path = media_dir / f"clip_{key}.wav"
            if not path.is_file():
                write_tone_wav(path, seconds, freq)
            kind = "audio"
        files.append({"key": key, "path": str(path.resolve()), "duration": seconds, "kind": kind})
    return files


# ── 서버 ─────────────────────────────────────────────────────────────


class TestSrtRequest(BaseModel):
    """플러그인이 만든 SRT 글자를 앱의 폴더에 저장 (11단계에서는 앱이 자막을 만들어 저장한다)"""

    text: str = Field(min_length=1, max_length=5_000_000)
    file_name: str = ""


class DevCommand(BaseModel):
    cmd: str


def _safe_name(text: str) -> str:
    """파일 이름에 써도 안전한 글자만 남긴다 (폴더 이동 ../ 같은 것 차단)"""
    return "".join(ch for ch in str(text) if ch.isascii() and (ch.isalnum() or ch in "-_.")).lstrip(".")[:100]


def _safe_file_name(name: str, fallback: str) -> str:
    keep = _safe_name(name)
    return keep if keep.endswith(".srt") else fallback


def create_app(state_dir: Path = DEFAULT_STATE_DIR) -> FastAPI:
    ident = get_identity()
    state_dir.mkdir(parents=True, exist_ok=True)
    app = FastAPI(title=f"{ident.app_name} UXP test server")
    sockets: set[WebSocket] = set()
    started = time.time()

    def write_log(entry: dict) -> None:
        entry = {"time": datetime.now().isoformat(timespec="seconds"), **entry}
        with (state_dir / "plugin-log.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    @app.get("/hello")
    async def hello(request: Request) -> dict:
        received = {
            "origin": request.headers.get("origin"),
            "host": request.headers.get("host"),
            "user_agent": request.headers.get("user-agent"),
            "client": request.client.host if request.client else None,
        }
        write_log({"event": "hello", "received": received})
        return {
            "service": ident.engine_service_id,
            "app_name": ident.app_name,
            "test_server": True,
            "uptime_seconds": round(time.time() - started, 1),
            "received": received,
        }

    @app.post("/test-srt")
    async def test_srt(body: TestSrtRequest) -> dict:
        srt_dir = state_dir / "srt"
        srt_dir.mkdir(parents=True, exist_ok=True)
        name = _safe_file_name(body.file_name, f"test-{int(time.time() * 1000)}.srt")
        path = srt_dir / name
        path.write_text(body.text, encoding="utf-8")
        write_log({"event": "test-srt", "path": str(path), "characters": len(body.text)})
        return {"path": str(path.resolve()), "characters": len(body.text)}

    @app.get("/dev/test-media")
    async def test_media() -> dict:
        files = await asyncio.to_thread(ensure_test_media, state_dir / "media")
        projects = state_dir / "projects"
        projects.mkdir(parents=True, exist_ok=True)
        project_path = projects / f"selftest-{datetime.now():%Y%m%d-%H%M%S}.prproj"
        return {"files": files, "project_path": str(project_path.resolve())}

    @app.post("/dev/command")
    async def dev_command(body: DevCommand) -> dict:
        if not sockets:
            raise HTTPException(status_code=409, detail="연결된 플러그인이 없습니다")
        message = {"type": "command", "cmd": body.cmd, "id": f"{time.time():.3f}"}
        for ws in list(sockets):
            try:
                await ws.send_json(message)
            except Exception:  # noqa: BLE001 — 끊긴 연결은 버린다
                sockets.discard(ws)
        write_log({"event": "command", "cmd": body.cmd})
        return {"sent_to": len(sockets), "id": message["id"]}

    @app.post("/dev/report")
    async def dev_report(request: Request) -> dict:
        body = await request.json()
        body["received_at"] = datetime.now().isoformat(timespec="seconds")
        reports = state_dir / "reports"
        reports.mkdir(parents=True, exist_ok=True)
        kind = _safe_name(body.get("kind", "report")) or "report"
        text = json.dumps(body, ensure_ascii=False, indent=2)
        (reports / f"{datetime.now():%Y%m%d-%H%M%S}-{kind}.json").write_text(text, encoding="utf-8")
        (reports / "latest.json").write_text(text, encoding="utf-8")
        write_log({"event": "report", "kind": kind})
        return {"saved": True}

    @app.get("/dev/reports/latest")
    async def latest_report() -> dict:
        path = state_dir / "reports" / "latest.json"
        if not path.is_file():
            raise HTTPException(status_code=404, detail="아직 결과가 없습니다")
        return json.loads(path.read_text(encoding="utf-8"))

    @app.websocket("/ws")
    async def ws_endpoint(ws: WebSocket) -> None:
        await ws.accept()
        sockets.add(ws)
        write_log({"event": "ws-open", "origin": ws.headers.get("origin"), "user_agent": ws.headers.get("user-agent")})
        try:
            while True:
                message = await ws.receive_json()
                kind = message.get("type")
                if kind == "ping":
                    await ws.send_json({"type": "pong"})
                elif kind == "hello":
                    write_log({"event": "plugin-hello", "plugin": message.get("plugin")})
                elif kind == "log":
                    write_log({"event": "plugin-log", "level": message.get("level"), "message": message.get("message")})
                elif kind == "progress-test":
                    steps = max(1, min(int(message.get("steps", 5)), 20))
                    for i in range(1, steps + 1):
                        await asyncio.sleep(0.3)
                        await ws.send_json({"type": "progress", "percent": i * 100 / steps, "text": f"시험 {i}/{steps}"})
                    await ws.send_json({"type": "progress-done", "text": "진행률 시험 완료"})
        except WebSocketDisconnect:
            pass
        finally:
            sockets.discard(ws)
            write_log({"event": "ws-close"})

    return app


# ── 포트 고르기 (8단계 엔진의 연습판) ─────────────────────────────────


def running_engine_port(host: str, ports: tuple[int, ...], service_id: str) -> int | None:
    """후보 포트 중 이미 우리 서버가 응답하는 포트"""
    for port in ports:
        try:
            with urllib.request.urlopen(f"http://{host}:{port}/hello", timeout=0.5) as response:
                if json.load(response).get("service") == service_id:
                    return port
        except Exception:  # noqa: BLE001 — 응답 없음 = 우리 서버 아님
            continue
    return None


def port_is_free(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        try:
            s.bind((host, port))
        except OSError:
            return False
    return True


def choose_port(host: str, ports: tuple[int, ...]) -> int | None:
    for port in ports:
        if port_is_free(host, port):
            return port
    return None


def main() -> int:
    import uvicorn

    ident = get_identity()
    parser = argparse.ArgumentParser(description="1단계 테스트 서버")
    parser.add_argument("--port", type=int, help="포트를 직접 지정 (기본: app-identity.toml 후보 순서대로)")
    parser.add_argument("--state-dir", type=Path, default=DEFAULT_STATE_DIR)
    args = parser.parse_args()

    host = ident.engine_host
    existing = running_engine_port(host, ident.engine_ports, ident.engine_service_id)
    if existing and not args.port:
        print(f"이미 실행 중입니다: http://{host}:{existing}")
        return 0
    port = args.port or choose_port(host, ident.engine_ports)
    if port is None:
        print("후보 포트가 모두 사용 중입니다:", ", ".join(map(str, ident.engine_ports)))
        return 1
    print(f"{ident.app_name} 테스트 서버: http://{host}:{port}  (기록: {args.state_dir})", flush=True)
    uvicorn.run(create_app(args.state_dir), host=host, port=port, log_level="info")
    return 0


if __name__ == "__main__":
    sys.exit(main())
