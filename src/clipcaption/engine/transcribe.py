"""자막 생성 흐름: 파일 → (ffmpeg) 소리 뽑기 → (AI 작업 프로세스) 인식 → 인식 결과.

AI 는 엔진 전용 가상환경의 파이썬으로 따로 실행한다 (workers/<엔진>_worker.py).
앱 쪽은 진행 상황(한 줄에 JSON 하나)을 읽어 on_event 로 넘기고, 끝나면 결과 JSON 을 읽는다.
대본을 함께 넣으면 (6단계) 받아 적은 뒤 대본과 맞춰 보고(engine/script.py), 대본 글이 받아 적은 글과 다른 조각만
AI 작업 프로세스를 한 번 더 실행해 대본 글의 단어 시간을 맞춰 인식 결과에 함께 저장한다 ('대본 그대로 사용'에 씀).
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
import threading
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from clipcaption.common import paths
from clipcaption.common.secrets import SecretStoreError
from clipcaption.engine import accel, audio, hf_token
from clipcaption.engine.cues import prepared_segments
from clipcaption.engine.envs import EngineEnv, EngineEnvError, get_env
from clipcaption.engine.options import RecognitionOptions
from clipcaption.engine.process import hidden_window_flags
from clipcaption.engine.script import plan_alignment
from clipcaption.engine.transcript import Script, Transcript, Word

WORKERS_DIR = Path(__file__).resolve().parent / "workers"

# 자막 AI는 Whisper + WhisperX 한 가지, 모델은 large-v3 하나 (SPEC.md 3장: 정확도 우선).
# 사용자가 자막 AI·모델을 고르는 화면·옵션은 없다.
ENGINE = "whisperx"
MODEL = "large-v3"

EventCallback = Callable[[dict], None]


class TranscribeError(RuntimeError):
    """자막을 만들지 못했을 때 (메시지는 사용자에게 그대로 보여 줄 수 있는 문장)"""


@dataclass(frozen=True)
class TranscribeRequest:
    media: Path
    language: str | None = None  # 말소리의 언어. None 이면 자동 감지
    translate: bool = False  # 영어 번역 자막 (SPEC.md 4.1 번역 — 영어로만, 문장 단위 시간)
    start: float | None = None  # 초. 주면 그 구간만 처리 (Premiere 클립의 in/out 등)
    end: float | None = None
    # auto: 컴퓨터에 맞춰 자동 (engine/accel.py, SPEC.md 3장 — 사용자가 고르는 화면 없음). cpu/cuda/mps 는 개발·시험용
    device: str = "auto"
    recognition: RecognitionOptions = RecognitionOptions()  # 화자 구분, 고급 옵션(음성 감지 민감도, 인식 힌트)
    # 빠진 말 다시 듣기 (SPEC.md 3장 — 5단계, 늘 켜짐). 끄는 것은 시험·자동 테스트용
    relisten: bool = True
    # 함께 넣은 대본 (6단계 — script.load_script 로 읽은 것). 번역 자막에는 쓰지 않는다
    script: Script | None = None


def worker_script(engine: str) -> Path:
    return WORKERS_DIR / f"{engine}_worker.py"


def worker_command(env: EngineEnv, request_file: Path) -> list[str]:
    # -I: 사용자 컴퓨터의 파이썬 설정·폴더에 영향받지 않게, -X utf8: 한글 경로·글자가 깨지지 않게 (Windows)
    return [str(env.python), "-I", "-X", "utf8", "-u", str(worker_script(env.name)), str(request_file)]


def _validate(request: TranscribeRequest) -> tuple[EngineEnv, accel.RunPlan]:
    env = get_env(ENGINE)
    if not env.is_installed():
        raise TranscribeError("자막 AI가 설치되어 있지 않습니다. 먼저 설치하세요.")
    try:
        plan = accel.current_plan() if request.device == "auto" else accel.forced_plan(request.device)
    except accel.UnsupportedComputer as error:
        raise TranscribeError(str(error)) from None
    return env, usable_plan(plan, env)


def usable_plan(plan: accel.RunPlan, env: EngineEnv) -> accel.RunPlan:
    """설치된 자막 AI 환경으로 그 실행 방식을 쓸 수 있는가. 그래픽카드용 부품(Windows NVIDIA 의 CUDA용 torch)이
    설치되어 있지 않으면 CPU 로 한다 (그래픽카드를 새로 달았는데 아직 다시 받지 않은 경우 등 — SPEC.md 3장)."""
    if plan.env_extra and env.installed_extra() != plan.env_extra:
        return accel.cpu_plan("그래픽카드용 부품이 설치되어 있지 않아 CPU로 실행합니다 — 자막 AI를 다시 설치하면 가속합니다")
    return plan


def worker_env(secret_env: dict[str, str] | None = None) -> dict[str, str] | None:
    """AI 작업 프로세스의 환경 변수. 비밀(토큰)은 요청 파일이 아니라 여기로만 넘긴다 (파일·로그에 남지 않게)."""
    if not secret_env:
        return None  # 앱과 같은 환경
    return {**os.environ, **secret_env}


def run_worker(env: EngineEnv, job: dict, job_dir: Path, on_event: EventCallback | None = None,
               secret_env: dict[str, str] | None = None) -> dict:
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
        env=worker_env(secret_env),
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


def recognition_job(recognition: RecognitionOptions) -> dict:
    """고급 옵션 → AI 작업 프로세스 요청 값 (workers/whisperx_worker.py 의 asr_settings 가 읽는다)"""
    onset, offset = recognition.vad_thresholds
    return {
        "vad_onset": onset,
        "vad_offset": offset,
        "initial_prompt": recognition.hint or None,
        "diarize": recognition.diarize,
    }


def diarize_token(on_event: EventCallback | None = None) -> str | None:
    """화자 구분에 쓸 Hugging Face 토큰 (보안 저장소). 없으면 None — 모델을 이미 받아 두었으면 토큰 없이도 된다."""
    try:
        return hf_token.load_token()
    except SecretStoreError as error:
        if on_event:
            on_event({"event": "note", "message": f"저장된 Hugging Face 토큰을 읽지 못했습니다: {error}"})
        return None


def transcribe(request: TranscribeRequest, on_event: EventCallback | None = None) -> Transcript:
    """파일 하나를 인식한다. 결과의 시간은 원본 파일 기준 (구간만 처리해도)."""
    env, plan = _validate(request)
    if on_event:  # 이 컴퓨터의 실행 방식 (CPU 면 '느릴 수 있음' 안내 — SPEC.md 3장)
        on_event({"event": "plan", "key": plan.key, "label": plan.label, "accelerated": plan.accelerated,
                  "note": plan.note})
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
            "model": MODEL,
            "language": request.language,
            "task": "translate" if request.translate else "transcribe",
            "models_dir": str(paths.models_dir()),
            **plan.job_fields(),
            **recognition_job(request.recognition),
            "relisten": request.relisten,
        }
        token = diarize_token(on_event) if request.recognition.diarize else None
        data = run_worker(env, job, job_dir, on_event, {"HF_TOKEN": token} if token else None)
        transcript = Transcript.from_worker_output(data)
        if request.script is not None and not request.translate:
            transcript.script = align_script(env, plan, transcript, request.script, wav, job_dir, on_event)
    except audio.AudioError as error:
        raise TranscribeError(str(error)) from None
    except EngineEnvError as error:
        raise TranscribeError(str(error)) from None
    finally:
        shutil.rmtree(job_dir, ignore_errors=True)  # 뽑은 소리 등 임시 파일은 끝나면 지운다

    if request.start:
        transcript = transcript.shifted(request.start)
    transcript.keyframe_offset = audio.keyframe_offset(media)  # Premiere용 자막에 쓴다 (SPEC.md 4.3)
    transcript.info["recognition"] = request.recognition.to_dict()  # 어떤 고급 옵션으로 받아 적었는지 남긴다
    transcript.info["plan"] = {"key": plan.key, "label": plan.label}
    return transcript


def align_script(env: EngineEnv, plan: accel.RunPlan, transcript: Transcript, script: Script, wav: Path,
                 job_dir: Path, on_event: EventCallback | None = None) -> Script:
    """대본을 받아 적은 말과 맞춰 보고, 대본 글이 다른 조각은 그 자리 소리에 대본 글을 맞춰 둔다 (6단계).
    시간은 뽑은 소리 기준 (구간만 처리했으면 transcribe 가 나중에 원본 파일 기준으로 옮긴다).
    맞추지 못해도(정렬 모델이 없는 언어, AI 오류) 대본은 그대로 붙인다 — 자막을 만들 때 받아 적은 말의 시간을 옮겨 쓴다."""
    attached = Script(script.name, list(script.sentences))
    if not transcript.aligned or not transcript.language:
        return attached  # 단어 시간 맞추기 모델이 없는 언어 — '대본 그대로 사용'을 쓸 수 없다 (script.apply_script)
    transcript.script = attached
    joiner = "" if transcript.joins_without_spaces else " "  # 자막을 만들 때와 같게 (script.apply_script)
    pieces = plan_alignment(transcript, prepared_segments(transcript, joiner), joiner)
    if not pieces:
        return attached
    job = {
        "task": "align",
        "audio": str(wav),
        "language": transcript.language,
        "models_dir": str(paths.models_dir()),
        **plan.job_fields(),
        "pieces": [{"start": p.start, "end": p.end, "text": p.text} for p in pieces],
    }
    try:
        data = run_worker(env, job, job_dir, on_event)
    except TranscribeError as error:  # 받아 적은 결과는 살린다
        if on_event:
            on_event({"event": "note", "message": f"대본 글에 시간을 맞추지 못해 받아 적은 말의 시간을 옮겨 씁니다 ({error})"})
        return attached
    results = data.get("pieces") or []
    for piece, result in zip(pieces, results):
        if result.get("ok"):
            piece.words = [Word(str(w.get("word", "")), w.get("start"), w.get("end"), w.get("score"))
                           for w in result.get("words", [])]
    attached.pieces = [p for p in pieces if p.words]
    return attached
