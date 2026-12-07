"""자막 생성 흐름: 파일 → (ffmpeg) 소리 뽑기 → (AI 작업 프로세스) 인식 → 인식 결과.

AI 는 엔진 전용 가상환경의 파이썬으로 따로 실행한다 (workers/<엔진>_worker.py).
앱 쪽은 진행 상황(한 줄에 JSON 하나)을 읽어 on_event 로 넘기고, 끝나면 결과 JSON 을 읽는다.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
import threading
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from clipcaption.common import paths
from clipcaption.engine import audio
from clipcaption.engine.envs import EngineEnv, EngineEnvError, get_env
from clipcaption.engine.process import hidden_window_flags
from clipcaption.engine.transcript import Transcript

WORKERS_DIR = Path(__file__).resolve().parent / "workers"

# 엔진별로 고를 수 있는 모델 크기 (SPEC.md 3장)
MODELS = {
    "whisperx": ["tiny", "base", "small", "medium", "large-v3", "large-v3-turbo"],
}
DEFAULT_MODEL = "large-v3-turbo"

EventCallback = Callable[[dict], None]


class TranscribeError(RuntimeError):
    """자막을 만들지 못했을 때 (메시지는 사용자에게 그대로 보여 줄 수 있는 문장)"""


@dataclass(frozen=True)
class TranscribeRequest:
    media: Path
    engine: str = "whisperx"
    model: str = DEFAULT_MODEL
    language: str | None = None  # None 이면 자동 감지
    start: float | None = None  # 초. 주면 그 구간만 처리 (Premiere 클립의 in/out 등)
    end: float | None = None
    device: str = "auto"


def worker_script(engine: str) -> Path:
    return WORKERS_DIR / f"{engine}_worker.py"


def worker_command(env: EngineEnv, request_file: Path) -> list[str]:
    # -I: 사용자 컴퓨터의 파이썬 설정·폴더에 영향받지 않게, -X utf8: 한글 경로·글자가 깨지지 않게 (Windows)
    return [str(env.python), "-I", "-X", "utf8", "-u", str(worker_script(env.name)), str(request_file)]


def _validate(request: TranscribeRequest) -> EngineEnv:
    if request.engine not in MODELS:
        raise TranscribeError(f"알 수 없는 AI 엔진입니다: {request.engine}")
    if request.model not in MODELS[request.engine]:
        choices = ", ".join(MODELS[request.engine])
        raise TranscribeError(f"모델 크기는 다음 중 하나여야 합니다: {choices}")
    env = get_env(request.engine)
    if not env.is_installed():
        raise TranscribeError(f"{request.engine} AI 엔진이 설치되어 있지 않습니다. 먼저 설치하세요.")
    return env


def run_worker(env: EngineEnv, job: dict, job_dir: Path, on_event: EventCallback | None = None) -> dict:
    """AI 작업 프로세스를 실행하고 결과 JSON(dict)을 돌려준다."""
    request_file = job_dir / "request.json"
    output_file = job_dir / "result.json"
    job = {**job, "output": str(output_file)}
    request_file.write_text(json.dumps(job, ensure_ascii=False), encoding="utf-8")

    process = subprocess.Popen(
        worker_command(env, request_file),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        stdin=subprocess.DEVNULL,
        text=True,
        encoding="utf-8",
        errors="replace",
        creationflags=hidden_window_flags(),
    )
    log_tail: deque[str] = deque(maxlen=40)

    def read_stderr() -> None:
        assert process.stderr is not None
        for line in process.stderr:
            log_tail.append(line.rstrip())

    stderr_thread = threading.Thread(target=read_stderr, daemon=True)
    stderr_thread.start()

    error_message = None
    try:
        assert process.stdout is not None
        for line in process.stdout:
            try:
                event = json.loads(line)
            except ValueError:
                continue
            if event.get("event") == "error":
                error_message = event.get("message")
            if on_event:
                on_event(event)
        returncode = process.wait()
    finally:
        if process.poll() is None:  # 중간에 멈춘 경우(취소 등) AI 프로세스도 끝낸다
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
        stderr_thread.join(timeout=5)

    if returncode != 0 or not output_file.is_file():
        detail = error_message or "\n".join(list(log_tail)[-8:]) or f"종료 코드 {returncode}"
        raise TranscribeError(f"AI 인식 중 문제가 생겼습니다.\n{detail}")
    return json.loads(output_file.read_text(encoding="utf-8"))


def transcribe(request: TranscribeRequest, on_event: EventCallback | None = None) -> Transcript:
    """파일 하나를 인식한다. 결과의 시간은 원본 파일 기준 (구간만 처리해도)."""
    env = _validate(request)
    media = Path(request.media)
    jobs_dir = paths.cache_dir() / "jobs"
    jobs_dir.mkdir(parents=True, exist_ok=True)
    job_dir = Path(tempfile.mkdtemp(prefix="job-", dir=jobs_dir))
    try:
        if on_event:
            on_event({"event": "stage", "stage": "extract_audio"})
        wav = audio.extract_audio(media, job_dir / "audio.wav", request.start, request.end)
        job = {
            "audio": str(wav),
            "model": request.model,
            "language": request.language,
            "models_dir": str(paths.models_dir()),
            "device": request.device,
        }
        data = run_worker(env, job, job_dir, on_event)
    except audio.AudioError as error:
        raise TranscribeError(str(error)) from None
    except EngineEnvError as error:
        raise TranscribeError(str(error)) from None
    finally:
        shutil.rmtree(job_dir, ignore_errors=True)  # 뽑은 소리 등 임시 파일은 끝나면 지운다

    transcript = Transcript.from_worker_output(data)
    return transcript.shifted(request.start) if request.start else transcript
