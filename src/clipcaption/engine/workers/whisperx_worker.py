"""WhisperX 작업 프로세스 — WhisperX 전용 가상환경의 파이썬으로 실행된다.

이 파일은 앱 코드(clipcaption)를 불러오지 않는다. 그 환경에는 앱 코드가 없기 때문이다.
표준 라이브러리 + whisperx(와 그 부속: faster-whisper 등)만 쓴다.

흐름:
  1. 말소리 구간 찾기 — WhisperX 의 음성 구간 감지(pyannote)로 말소리를 찾아 30초 이하 묶음으로 합친다.
  2. 음성 인식 — 묶음들을 한꺼번에(batch) Whisper 로 받아 적는다. 이때 Whisper 가 문장마다 시간을 직접
     표시하게 한다(시간 표시 켬) + 단어마다 Whisper 자체 시간.
     ※ WhisperX 기본 방식은 시간 표시를 끄고 30초 묶음 전체를 한 덩어리로 받아 적은 뒤, 정렬 모델이 그 30초 안
       어디에 글자가 있는지 찾게 한다. 게임 소리·배경음악이 많으면 엉뚱한 곳에 붙는다 (2단계 테스트 영상에서
       자막 119개 중 41개가 실제 말과 맞지 않음 — 수 초~13초 어긋남). 그래서 문장 시간은 Whisper 에게 받는다.
  3. 단어 정렬 — 문장(보통 1~8초) 안에서만 WhisperX 정렬 모델(wav2vec2)로 단어 시간을 정밀하게 맞춘다.
     정렬 모델이 없는 언어거나 받지 못했으면 2의 Whisper 단어 시간을 그대로 쓴다.
  영어 번역(task "translate"): 2에서 Whisper 가 영어로 옮겨 적는다. 영어 글자와 원래 말소리는 단어가 맞지 않으므로
     3을 하지 않고 문장 시간만 쓴다 (SPEC.md 4.1 번역). 원래 말이 영어면 번역할 것이 없으므로 보통처럼 정렬한다.

장치 (SPEC.md 3장 — 앱이 컴퓨터에 맞춰 정해서 준다, engine/accel.py):
  받아 적기 device(cpu/cuda/mps), 말소리 찾기 vad_device, 단어 정렬 align_device.
  그래픽카드를 쓸 수 없거나 도중에 실패하면(메모리 부족, 드라이버 문제 등) 그 단계를 CPU 로 다시 한다
  → {"event": "warning", "code": "gpu_fallback", ...} 를 알리고 자막은 그대로 만든다.

실행 (앱이 대신 실행한다 — engine/transcribe.py):
    <whisperx 환경 python> -I -X utf8 -u whisperx_worker.py <요청.json>

요청 JSON:
    audio       16kHz 모노 16비트 WAV 경로 (앱이 ffmpeg 로 미리 뽑아 둔 것)
    output      결과 JSON 을 저장할 경로
    model       large-v3 (SPEC.md 3장: 정확도 우선, 이것 하나)
    language    "ko" 같은 언어 코드, null 이면 자동 감지
    models_dir  모델을 받아 둘 폴더 (이 프로그램의 저장 폴더 안)
    task        "transcribe"(받아 적기, 기본) / "translate"(영어 번역)
    device      받아 적기 장치 "cpu" / "cuda" / "mps" ("auto": NVIDIA 가 있으면 cuda — 개발·시험용)
    device_index  NVIDIA 그래픽카드 번호 (nvidia-smi 순서), compute_type: "float32" / "float16" (null 이면 장치에 맞춰)
    vad_device, align_device   말소리 찾기·단어 정렬 장치 (null 이면 device 와 같음, mps 정렬은 CPU)
    batch_size  null 이면 자동, threads: null 이면 자동
    vad_onset, vad_offset   말소리 구간 감지 기준값 (기본 0.5 / 0.363 = WhisperX 기본. 고급 옵션 '음성 감지 민감도')
    initial_prompt          인식 힌트 문장 (없으면 null. 고급 옵션 '인식 힌트 문장')

표준 출력: 한 줄에 JSON 하나 (앱이 읽는 진행 상황)
    {"event": "stage", "stage": "load_model" | "download_model" | "detect_speech" | "transcribe" | "load_align_model" | "align"}
    {"event": "progress", "stage": "transcribe" | "align", "percent": 12.5}
    {"event": "warning", "code": "gpu_fallback", "stage": "transcribe", "device": "cuda", "message": "..."}
    {"event": "info", "language": "ko", "device": "cpu", "aligned": true, ...}
    {"event": "done"}
    {"event": "error", "message": "..."}
라이브러리가 화면에 찍는 글(경고 등)은 모두 표준 오류로 보낸다.
"""

from __future__ import annotations

import json
import math
import os
import sys
import traceback
import wave
from dataclasses import dataclass, field
from pathlib import Path

SAMPLE_RATE = 16000
# Whisper 가 한 번에 비교하는 후보 수. 늘 가장 정확한 설정 5 (faster-whisper 기본값)로 고정한다 —
# 정확도/속도를 고르는 옵션은 없다 (SPEC.md 3장 정확도 우선, 2026-12-09 사용자 결정).
BEAM_SIZE = 5
DEFAULT_VAD_ONSET = 0.5  # WhisperX 기본값
DEFAULT_VAD_OFFSET = 0.363

_events = None  # main() 에서 진행 상황 전용 통로를 연다 (그 전에는 표준 출력)


def open_event_channel() -> None:
    """진행 상황 전용 통로: 원래 표준 출력은 진행 상황만 쓰고, 라이브러리의 print 는 표준 오류로 돌린다."""
    global _events
    _events = os.fdopen(os.dup(1), "w", encoding="utf-8", buffering=1)
    os.dup2(2, 1)


def emit(event: str, **fields) -> None:
    stream = _events or sys.stdout
    stream.write(json.dumps({"event": event, **fields}, ensure_ascii=False) + "\n")
    stream.flush()


def prepare_environment(models_dir: Path) -> None:
    """라이브러리를 불러오기 전에 해야 하는 설정.

    - 외부 전송 금지 (CLAUDE.md 규칙 7): pyannote 는 기본값으로 사용 통계를 밖으로 보낸다 → 끈다.
      Hugging Face 통계도 끈다.
    - 모델은 이 프로그램의 저장 폴더 안에만 받는다 (저장공간 관리에서 정확히 지울 수 있도록).
    """
    os.environ["PYANNOTE_METRICS_ENABLED"] = "false"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    os.environ["DO_NOT_TRACK"] = "1"
    os.environ["HF_HOME"] = str(models_dir / "huggingface")
    os.environ["TORCH_HOME"] = str(models_dir / "torch")
    os.environ["NLTK_DATA"] = str(models_dir / "nltk")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    # 그래픽카드 번호를 nvidia-smi 와 같은 순서로 (앱이 nvidia-smi 로 고른 번호를 준다 — engine/accel.py)
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    for sub in ("huggingface", "torch", "nltk"):
        (models_dir / sub).mkdir(parents=True, exist_ok=True)


def read_wav(path: Path):
    """16kHz 모노 16비트 WAV → numpy float32 배열 (ffmpeg 없이 읽는다)"""
    import numpy as np

    with wave.open(str(path), "rb") as wav:
        if wav.getframerate() != SAMPLE_RATE or wav.getnchannels() != 1 or wav.getsampwidth() != 2:
            raise ValueError("소리 형식이 16kHz 모노 16비트가 아닙니다")
        frames = wav.readframes(wav.getnframes())
    return np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32768.0


def _number(value):
    """JSON 에 넣을 수 있는 숫자 (NaN·무한대는 없음으로)"""
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def clean_segments(segments: list[dict]) -> list[dict]:
    """WhisperX 결과 → 앱이 읽는 모양 {start, end, text, words: [{word, start, end, score}]}"""
    cleaned = []
    for seg in segments:
        words = [
            {
                "word": str(w.get("word", "")),
                "start": _number(w.get("start")),
                "end": _number(w.get("end")),
                "score": _number(w.get("score")),
            }
            for w in seg.get("words", []) or []
            if str(w.get("word", "")).strip()
        ]
        text = str(seg.get("text", "")).strip()
        if not text and not words:
            continue
        cleaned.append({"start": _number(seg.get("start")), "end": _number(seg.get("end")), "text": text, "words": words})
    return cleaned


def load_cached_first(load):
    """이미 받아 둔 모델이 있으면 인터넷에 묻지 않고 그것을 쓴다. 없으면 그때 내려받는다.
    (매번 모델 서버에 접속하지 않도록 — 규칙 7, 그리고 인터넷이 없어도 동작하도록)"""
    try:
        return load(True)
    except Exception:
        emit("stage", stage="download_model")
        return load(False)


def download_asr_model(model_name: str) -> None:
    """Whisper 모델 파일을 미리 받아 둔다 (이미 받아 두었으면 인터넷에 묻지 않는다).
    그래픽카드에 올리기 전에 따로 하는 이유: 인터넷 문제로 못 받은 것을 그래픽카드 문제로 잘못 알고
    "CPU 로 다시 합니다"라고 알리거나 한 번 더 받으려 하지 않도록. (whisperx.load_model 과 같은 곳에 받는다)"""
    from faster_whisper.utils import download_model

    load_cached_first(lambda cached: download_model(model_name, local_files_only=cached))


def has_align_model(language: str | None) -> bool:
    """WhisperX 에 이 언어용 단어 정렬 모델이 있는가"""
    from whisperx.alignment import DEFAULT_ALIGN_MODELS_HF, DEFAULT_ALIGN_MODELS_TORCH

    return bool(language) and (language in DEFAULT_ALIGN_MODELS_TORCH or language in DEFAULT_ALIGN_MODELS_HF)


def find_speech_chunks(model, audio, chunk_size: int = 30) -> list:
    """말소리 구간을 찾아 chunk_size 초 이하 묶음으로 합친다 (WhisperX transcribe 의 첫 단계와 같은 방법).
    반환: [{"start", "end", "segments": [(말소리 시작, 끝), …]}, …]"""
    vad = model.vad_model
    preprocess = getattr(vad, "preprocess_audio", None)
    merge = getattr(vad, "merge_chunks", None)
    if preprocess is None or merge is None:  # pyannote 모델을 직접 넣은 경우 (WhisperX 도 이렇게 처리한다)
        from whisperx.vads import Pyannote

        preprocess, merge = Pyannote.preprocess_audio, Pyannote.merge_chunks
    found = vad({"waveform": preprocess(audio), "sample_rate": SAMPLE_RATE})
    params = getattr(model, "_vad_params", None) or {}
    return merge(found, chunk_size, onset=params.get("vad_onset", 0.5), offset=params.get("vad_offset", 0.363))


def speech_turns(chunks: list) -> list:
    """묶음들 안의 '말소리가 있는 구간' 목록 (자막 시간 정리 — engine/cues.py — 에 쓴다)"""
    return [tuple(turn) for chunk in chunks for turn in chunk.get("segments", [])]


def asr_settings(request: dict) -> dict:
    """요청의 고급 옵션 → 말소리 찾기·인식 힌트 설정 (없으면 2단계부터 쓰던 기본값)"""
    prompt = str(request.get("initial_prompt") or "").strip()
    return {
        "vad_options": {
            "vad_onset": float(request.get("vad_onset") or DEFAULT_VAD_ONSET),
            "vad_offset": float(request.get("vad_offset") or DEFAULT_VAD_OFFSET),
        },
        "initial_prompt": prompt or None,
    }


def transcribe_chunks(model, audio, chunks: list, language, batch_size: int, on_progress=None,
                      initial_prompt: str | None = None, task: str = "transcribe"):
    """묶음들을 Whisper 로 한꺼번에(batch) 받아 적는다. 문장 시간 표시와 단어 시간(Whisper 자체)을 켠다.
    후보는 늘 BEAM_SIZE(5)개를 비교한다 (가장 정확한 설정).
    한 번에 batch_size 묶음씩 넘긴다 (긴 영상에서 메모리를 너무 쓰지 않고, 진행률도 자주 알리도록).
    언어를 정하지 않았으면 첫 번째에서 감지한 언어를 계속 쓴다. initial_prompt(인식 힌트)는 묶음마다 앞에 붙는다.
    task "translate" 면 영어로 옮겨 적는다 (단어 시간은 쓰지 않으므로 Whisper 단어 시간도 만들지 않는다).
    반환: (구간 목록 [{start, end, text, words}], 말소리의 언어)"""
    from faster_whisper import BatchedInferencePipeline

    clips = [{"start": float(c["start"]), "end": float(c["end"])} for c in chunks if c["end"] > c["start"]]
    if not clips:
        return [], language
    pipeline = BatchedInferencePipeline(model.model)
    total = sum(c["end"] - c["start"] for c in clips)
    done = 0.0
    segments = []
    group = max(1, batch_size)
    for k in range(0, len(clips), group):
        part = clips[k:k + group]
        found, info = pipeline.transcribe(
            audio, language=language, task=task, batch_size=batch_size, beam_size=BEAM_SIZE,
            initial_prompt=initial_prompt, without_timestamps=False, word_timestamps=task == "transcribe",
            clip_timestamps=part,
        )
        for seg in found:
            words = [
                {"word": w.word, "start": w.start, "end": w.end, "score": w.probability}
                for w in (seg.words or [])
            ]
            segments.append({"start": seg.start, "end": seg.end, "text": seg.text, "words": words})
        language = language or getattr(info, "language", None)
        done += sum(c["end"] - c["start"] for c in part)
        if on_progress is not None and total > 0:
            on_progress(min(100.0, done / total * 100))
    return segments, language


def clean_turns(turns: list) -> list:
    """[(시작, 끝), …] → 시간 순서, 겹침 합침, JSON 에 넣을 수 있는 숫자만"""
    cleaned = []
    for turn in sorted(t for t in ((_number(a), _number(b)) for a, b, *_ in turns) if None not in t):
        start, end = turn
        if end <= start:
            continue
        if cleaned and start <= cleaned[-1][1]:
            cleaned[-1][1] = max(cleaned[-1][1], round(end, 3))
        else:
            cleaned.append([round(start, 3), round(end, 3)])
    return cleaned


GPU_DEVICES = ("cuda", "mps")


@dataclass
class Devices:
    """이번 작업에서 쓰는 장치 (그래픽카드를 못 쓰게 되면 그 단계만 cpu 로 바뀐다)"""

    asr: str = "cpu"  # 받아 적기 (faster-whisper)
    index: int = 0  # NVIDIA 그래픽카드 번호
    compute_type: str = "float32"
    vad: str = "cpu"  # 말소리 찾기 (pyannote)
    align: str = "cpu"  # 단어 정렬 (wav2vec2)
    batch_size: int = 8
    fallbacks: list = field(default_factory=list)  # 그래픽카드 대신 CPU 로 한 단계와 이유

    def torch_device(self, device: str) -> str:
        return f"cuda:{self.index}" if device == "cuda" else device

    def fall_back(self, stage: str, error: BaseException | str) -> None:
        """그래픽카드로 못 한 단계를 CPU 로 바꾸고 알린다 (자막은 그대로 만든다)"""
        device = self.asr if stage in ("load_model", "transcribe") else self.vad if stage == "detect_speech" else self.align
        message = error if isinstance(error, str) else f"{type(error).__name__}: {error}"
        self.fallbacks.append({"stage": stage, "device": device, "message": message[:300]})
        emit("warning", code="gpu_fallback", stage=stage, device=device, message=message[:300])
        if stage in ("load_model", "transcribe"):
            # 받아 적기를 CPU 로 하면 말소리 찾기도 CPU 로 (같은 그래픽카드 문제일 수 있어 함께 바꾼다)
            self.asr, self.vad, self.compute_type, self.batch_size = "cpu", "cpu", "float32", min(self.batch_size, 8)
        elif stage == "detect_speech":
            self.vad = "cpu"
        else:
            self.align = "cpu"


def pick_compute_type(device: str) -> str:
    """계산 정밀도 — 정확도 우선 (SPEC.md 3장). 숫자를 줄여 빠르게 계산하는 int8 은 쓰지 않는다.
    NVIDIA 그래픽카드: float16 (Whisper 원본과 같은 정밀도), 그 밖(CPU, Mac 그래픽카드): float32.
    Mac 그래픽카드는 float32 일 때 CPU 와 글자·시간이 완전히 같았다 (4단계, float16 은 조금 달랐음)."""
    return "float16" if device == "cuda" else "float32"


def device_problem(device: str, asr: bool = False) -> str | None:
    """이 장치를 쓸 수 없는 이유 (쓸 수 있으면 None). asr: 받아 적기 부품(CTranslate2)도 확인"""
    if device not in GPU_DEVICES:
        return None
    import torch  # torch 를 먼저 (Windows: CUDA용 torch 가 그래픽카드 계산 파일을 불러 둔다)
    import ctranslate2

    if device == "cuda":
        if not torch.cuda.is_available():
            return "그래픽카드(CUDA)를 쓸 수 없습니다 (드라이버 또는 그래픽카드용 부품이 없음)"
        if asr and ctranslate2.get_cuda_device_count() == 0:
            return "받아 적기 부품이 그래픽카드(CUDA)를 찾지 못했습니다"
    if device == "mps":
        if not torch.backends.mps.is_available():
            return "Mac 그래픽카드(MPS)를 쓸 수 없습니다"
        if asr and ctranslate2.get_mps_device_count() == 0:
            return "받아 적기 부품이 Mac 그래픽카드(MPS)를 찾지 못했습니다"
    return None


def pick_devices(request: dict) -> Devices:
    """요청의 장치 → 실제로 쓸 장치. 쓸 수 없는 그래픽카드는 미리 CPU 로 바꾼다."""
    asr = request.get("device") or "auto"
    if asr == "auto":  # 개발·시험용 (앱은 engine/accel.py 가 정한 장치를 준다)
        import torch

        asr = "cuda" if torch.cuda.is_available() else "cpu"
    devices = Devices(
        asr=asr,
        index=int(request.get("device_index") or 0),
        compute_type=request.get("compute_type") or pick_compute_type(asr),
        vad=request.get("vad_device") or asr,
        align=request.get("align_device") or ("cpu" if asr == "mps" else asr),
    )
    devices.batch_size = int(request.get("batch_size") or (16 if asr == "cuda" else 8))
    if asr == "cpu" and devices.compute_type != "float32":
        devices.compute_type = "float32"  # CPU 는 늘 float32 (int8 등 줄인 계산 안 씀)
    if "cuda" in (devices.asr, devices.vad, devices.align):
        add_cuda_library_dirs()  # 그래픽카드를 확인하기 전에
    for stage, attr in (("load_model", "asr"), ("detect_speech", "vad"), ("align", "align")):
        # 앞 단계가 CPU 로 바뀌며 함께 바뀌었을 수 있어 지금 값을 본다
        problem = device_problem(getattr(devices, attr), asr=attr == "asr")
        if problem:
            devices.fall_back(stage, problem)
    return devices


def add_cuda_library_dirs() -> None:
    """Windows: 받아 적기 부품(CTranslate2)이 그래픽카드 계산 파일(cuBLAS·cuDNN)을 찾도록
    CUDA용 torch 에 들어 있는 폴더를 알려 준다 (따로 설치하지 않아도 되게)."""
    if sys.platform != "win32":
        return
    import torch

    lib = Path(torch.__file__).resolve().parent / "lib"
    if lib.is_dir():
        os.add_dll_directory(str(lib))
        os.environ["PATH"] = str(lib) + os.pathsep + os.environ.get("PATH", "")


def load_asr_model(whisperx, request: dict, devices: Devices, settings: dict, language):
    """Whisper 모델 + 말소리 찾기 모델을 불러온다 (말소리 찾기는 devices.vad 에서)"""
    from whisperx.vads import Pyannote
    import torch

    threads = request.get("threads") or max(1, os.cpu_count() or 4)
    vad_model = Pyannote(torch.device(devices.torch_device(devices.vad)), token=None, **settings["vad_options"])
    return load_cached_first(
        lambda cached: whisperx.load_model(
            request["model"], devices.asr, device_index=devices.index, compute_type=devices.compute_type,
            language=language, vad_model=vad_model, vad_options=settings["vad_options"], threads=threads,
            local_files_only=cached,
        )
    )


def recognize(whisperx, request: dict, devices: Devices, settings: dict, audio, language, task: str):
    """말소리 찾기 + 받아 적기. 그래픽카드에서 실패하면 CPU 로 처음부터 다시 한다.
    반환: (묶음 목록, 구간 목록, 언어)"""
    while True:
        stage = "load_model"
        try:
            emit("stage", stage="load_model")
            model = load_asr_model(whisperx, request, devices, settings, language)
            stage = "detect_speech"
            emit("stage", stage="detect_speech")
            chunks = find_speech_chunks(model, audio)
            stage = "transcribe"
            emit("stage", stage="transcribe")
            segments, detected = transcribe_chunks(
                model, audio, chunks, language, devices.batch_size,
                on_progress=lambda p: emit("progress", stage="transcribe", percent=round(float(p), 1)),
                initial_prompt=settings["initial_prompt"], task=task,
            )
            return chunks, segments, detected
        except Exception as error:
            failed = devices.vad if stage == "detect_speech" else devices.asr
            if failed not in GPU_DEVICES:
                raise
            traceback.print_exc(file=sys.stderr)
            devices.fall_back(stage, error)
        finally:
            model = None  # 그래픽카드 메모리를 비운다
            release_gpu_memory()


def release_gpu_memory() -> None:
    import gc

    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()
    except Exception:
        pass


def align_segments(whisperx, segments: list, audio, language: str, devices: Devices):
    """문장마다 그 문장 시간 안에서만 단어 시간을 맞춘다. 그래픽카드에서 실패하면 CPU 로 다시.
    반환: (구간 목록, 정렬했는가, 정렬 못 한 이유)"""
    emit("stage", stage="load_align_model")
    try:
        align_model, metadata = load_cached_first(
            lambda cached: whisperx.load_align_model(language_code=language, device=devices.torch_device(devices.align),
                                                     model_cache_only=cached)
        )
    except Exception as error:
        if devices.align in GPU_DEVICES:
            traceback.print_exc(file=sys.stderr)
            devices.fall_back("align", error)
            return align_segments(whisperx, segments, audio, language, devices)
        # 정렬 모델을 받지 못함(인터넷 끊김 등) → 인식 결과는 살리고 Whisper 단어 시간으로 계속한다
        traceback.print_exc(file=sys.stderr)
        return segments, False, f"load_failed:{type(error).__name__}"
    emit("stage", stage="align")
    # Whisper 단어 시간은 정렬 모델이 다시 매긴다
    to_align = [{"start": s["start"], "end": s["end"], "text": s["text"]} for s in segments if s["text"].strip()]
    try:
        result = whisperx.align(
            to_align, align_model, metadata, audio, devices.torch_device(devices.align), return_char_alignments=False,
            progress_callback=lambda p: emit("progress", stage="align", percent=round(float(p), 1)),
        )
    except Exception as error:
        if devices.align not in GPU_DEVICES:
            raise
        traceback.print_exc(file=sys.stderr)
        del align_model
        release_gpu_memory()
        devices.fall_back("align", error)
        return align_segments(whisperx, segments, audio, language, devices)
    return result.get("segments", []), True, None


def run(request: dict) -> None:
    models_dir = Path(request["models_dir"])
    prepare_environment(models_dir)

    import whisperx  # 위 설정을 한 다음에 불러와야 한다

    devices = pick_devices(request)
    language = request.get("language") or None
    task = "translate" if request.get("task") == "translate" else "transcribe"
    settings = asr_settings(request)
    download_asr_model(request["model"])  # 못 받으면 여기서 바로 오류 (그래픽카드 탓이 아님)

    audio = read_wav(Path(request["audio"]))
    chunks, segments, detected = recognize(whisperx, request, devices, settings, audio, language, task)

    aligned = False
    align_error = None
    if task == "translate" and detected != "en":
        align_error = "translated"  # 영어 번역: 원래 말소리와 단어가 맞지 않으므로 문장 시간만 쓴다
        segments = [{**s, "words": []} for s in segments]
    elif segments and not has_align_model(detected):
        align_error = f"no_align_model:{detected}"  # 이 언어용 단어 정렬 모델이 없음 → Whisper 단어 시간
    elif segments:
        segments, aligned, align_error = align_segments(whisperx, segments, audio, detected, devices)

    from importlib.metadata import version

    output = {
        "engine": "whisperx",
        "model": request["model"],
        "task": task,
        "language": "en" if task == "translate" else detected,  # 자막 글자의 언어
        "source_language": detected,  # 말소리의 언어
        "device": devices.asr,
        "devices": {"transcribe": devices.asr, "detect_speech": devices.vad, "align": devices.align,
                    "compute_type": devices.compute_type},
        "fallbacks": devices.fallbacks,
        "aligned": aligned,
        "align_error": align_error,
        "versions": {name: version(name) for name in ("whisperx", "torch", "faster-whisper", "ctranslate2")},
        "segments": clean_segments(segments),
        "speech": clean_turns(speech_turns(chunks)),
        "settings": {"beam_size": BEAM_SIZE, **settings["vad_options"],
                     "initial_prompt": bool(settings["initial_prompt"])},
    }
    emit("info", language=output["language"], source_language=detected, task=task, device=devices.asr,
         vad_device=devices.vad, align_device=devices.align, aligned=aligned, align_error=align_error,
         compute_type=devices.compute_type, beam_size=BEAM_SIZE)
    out_path = Path(request["output"])
    tmp_path = out_path.with_suffix(".tmp")
    tmp_path.write_text(json.dumps(output, ensure_ascii=False), encoding="utf-8")
    tmp_path.replace(out_path)
    emit("done")


def main(argv: list[str]) -> int:
    open_event_channel()
    if len(argv) != 2:
        emit("error", message="사용법: whisperx_worker.py <요청.json>")
        return 2
    try:
        request = json.loads(Path(argv[1]).read_text(encoding="utf-8"))
        run(request)
    except Exception as error:  # 어떤 오류든 앱이 알 수 있게 알린다
        traceback.print_exc(file=sys.stderr)
        emit("error", message=f"{type(error).__name__}: {error}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
