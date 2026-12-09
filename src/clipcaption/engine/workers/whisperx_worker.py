"""WhisperX 작업 프로세스 — WhisperX 전용 가상환경의 파이썬으로 실행된다.

이 파일은 앱 코드(clipcaption)를 불러오지 않는다. 그 환경에는 앱 코드가 없기 때문이다.
표준 라이브러리 + whisperx(와 그 부속: faster-whisper 등)만 쓴다.

흐름:
  1. 말소리 구간 찾기 — WhisperX 의 음성 구간 감지(pyannote)로 말소리를 찾아 30초 이하 묶음으로 합친다.
     이때 나오는 '말소리일 확률'(프레임마다)도 받아 둔다 (6에서 단어마다 적는다).
  2. 음성 인식 — 묶음들을 한꺼번에(batch) Whisper 로 받아 적는다. 이때 Whisper 가 문장마다 시간을 직접
     표시하게 한다(시간 표시 켬) + 단어마다 Whisper 자체 시간.
     ※ WhisperX 기본 방식은 시간 표시를 끄고 30초 묶음 전체를 한 덩어리로 받아 적은 뒤, 정렬 모델이 그 30초 안
       어디에 글자가 있는지 찾게 한다. 게임 소리·배경음악이 많으면 엉뚱한 곳에 붙는다 (2단계 테스트 영상에서
       자막 119개 중 41개가 실제 말과 맞지 않음 — 수 초~13초 어긋남). 그래서 문장 시간은 Whisper 에게 받는다.
  3. 단어 정렬 — 문장(보통 1~8초) 안에서만 WhisperX 정렬 모델(wav2vec2)로 단어 시간을 정밀하게 맞춘다.
     정렬 모델이 없는 언어거나 받지 못했으면 2의 Whisper 단어 시간을 그대로 쓴다.
  4. 다시 듣기 (5단계) — 말소리 구간인데 받아 적은 말이 없는 곳(시간이 의심스러운 문장 자리 포함)을 하나씩
     따로 다시 받아 적는다. Whisper 는 긴 묶음에서 짧은 외침("헉!", "와우!")을 빼먹거나 문장 시간을 엉뚱하게
     표시할 때가 있는데("아 그래?"를 10초 일찍), 그 자리만 따로 들으면 찾는다. 결과는 '후보'(relisten)로 표시해
     돌려주고, 쓸지 말지(지어낸 말·다른 언어 거르기, 의심스러운 문장 대신 쓰기)는 앱이 정한다 (engine/speechcheck.py).
  5. 화자 구분 (켰을 때, 5단계) — pyannote 화자 구분 모델로 '누가 언제 말했는지'를 찾는다 (Hugging Face 토큰 필요).
     단어에 화자를 붙이는 일은 앱이 한다 (engine/speakers.py — AI 를 다시 돌리지 않고 바꿀 수 있게).
  6. 단어마다 말소리일 확률(vad)을 적는다 — 앱이 배경음악·효과음만 있는 곳에 지어낸 말을 거른다.
  영어 번역(task "translate"): 2에서 Whisper 가 영어로 옮겨 적는다. 영어 글자와 원래 말소리는 단어가 맞지 않으므로
     3·4를 하지 않고 문장 시간만 쓴다 (SPEC.md 4.1 번역). 원래 말이 영어면 번역할 것이 없으므로 보통처럼 정렬한다.

장치 (SPEC.md 3장 — 앱이 컴퓨터에 맞춰 정해서 준다, engine/accel.py):
  받아 적기 device(cpu/cuda/mps), 말소리 찾기 vad_device, 단어 정렬 align_device, 화자 구분 diarize_device.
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
    relisten    다시 듣기 (기본 true. 번역에서는 하지 않음)
    diarize     화자 구분 (기본 false). 토큰은 요청 파일이 아니라 환경 변수 HF_TOKEN 으로 받는다 (파일에 남지 않게)

표준 출력: 한 줄에 JSON 하나 (앱이 읽는 진행 상황)
    {"event": "stage", "stage": "load_model" | "download_model" | "detect_speech" | "transcribe" | "load_align_model"
                                | "align" | "relisten" | "diarize"}
    {"event": "progress", "stage": "transcribe" | "align" | "relisten" | "diarize", "percent": 12.5}
    {"event": "warning", "code": "gpu_fallback", "stage": "transcribe", "device": "cuda", "message": "..."}
    {"event": "warning", "code": "diarize_unavailable", "reason": "token" | "terms" | "download", "message": "..."}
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


# Whisper 가 문장(묶음)마다 매기는 값 — 다시 듣기 후보를 고를 때 앱이 쓴다 (engine/speechcheck.py).
# 여러 문장을 한 묶음으로 받아 적으면 그 묶음의 문장들이 같은 값을 갖는다.
CONFIDENCE_KEYS = ("avg_logprob", "no_speech_prob", "compression_ratio", "language_prob")


def whisper_confidence(seg) -> dict:
    return {key: _number(getattr(seg, key, None)) for key in CONFIDENCE_KEYS if getattr(seg, key, None) is not None}


def clean_segments(segments: list[dict]) -> list[dict]:
    """WhisperX 결과 → 앱이 읽는 모양 {start, end, text, words: [{word, start, end, score, vad}], vad, ...}
    다시 듣기 후보는 relisten: true 와 Whisper 의 확신 값(avg_logprob 등)을 함께 둔다."""
    cleaned = []
    for seg in segments:
        words = []
        for w in seg.get("words", []) or []:
            if not str(w.get("word", "")).strip():
                continue
            word = {"word": str(w.get("word", "")), "start": _number(w.get("start")), "end": _number(w.get("end")),
                    "score": _number(w.get("score"))}
            if w.get("vad") is not None:
                word["vad"] = _number(w["vad"])
            words.append(word)
        text = str(seg.get("text", "")).strip()
        if not text and not words:
            continue
        item = {"start": _number(seg.get("start")), "end": _number(seg.get("end")), "text": text, "words": words}
        if seg.get("vad") is not None:
            item["vad"] = _number(seg["vad"])
        if seg.get("relisten"):
            item["relisten"] = True
            item.update({key: _number(seg[key]) for key in CONFIDENCE_KEYS if seg.get(key) is not None})
        cleaned.append(item)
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


def find_speech_chunks(model, audio, chunk_size: int = 30) -> tuple[list, tuple | None]:
    """말소리 구간을 찾아 chunk_size 초 이하 묶음으로 합친다 (WhisperX transcribe 의 첫 단계와 같은 방법).
    반환: (묶음 [{"start", "end", "segments": [(말소리 시작, 끝), …]}, …], 말소리일 확률 곡선 — speech_curve)"""
    vad = model.vad_model
    preprocess = getattr(vad, "preprocess_audio", None)
    merge = getattr(vad, "merge_chunks", None)
    if preprocess is None or merge is None:  # pyannote 모델을 직접 넣은 경우 (WhisperX 도 이렇게 처리한다)
        from whisperx.vads import Pyannote

        preprocess, merge = Pyannote.preprocess_audio, Pyannote.merge_chunks
    found = vad({"waveform": preprocess(audio), "sample_rate": SAMPLE_RATE})
    params = getattr(model, "_vad_params", None) or {}
    chunks = merge(found, chunk_size, onset=params.get("vad_onset", 0.5), offset=params.get("vad_offset", 0.363))
    return chunks, speech_curve(found)


def speech_curve(found) -> tuple | None:
    """음성 구간 감지가 낸 프레임별 점수 → (시각 배열, 말소리일 확률 배열). 모양이 다르면 None (확률 없이 계속)."""
    try:
        import numpy as np

        window = found.sliding_window
        data = np.asarray(found.data, dtype=np.float32)
        probs = data[:, 0] if data.ndim == 2 else data
        times = window.start + window.duration / 2 + np.arange(len(probs)) * window.step
        return times, probs
    except Exception:
        return None


VAD_WORD_MARGIN = 0.03  # 단어 앞뒤 이만큼까지 말소리 확률을 본다 (프레임 하나 정도)


def max_speech_prob(curve, start, end) -> float | None:
    """start~end 사이에서 말소리일 확률의 가장 큰 값 (곡선이 없으면 None)"""
    if curve is None or start is None or end is None:
        return None
    import numpy as np

    times, probs = curve
    lo = int(np.searchsorted(times, start - VAD_WORD_MARGIN, side="left"))
    hi = int(np.searchsorted(times, end + VAD_WORD_MARGIN, side="right"))
    if hi <= lo:  # 아주 짧은 단어: 가장 가까운 프레임
        if not len(probs):
            return None
        k = min(max(lo, 0), len(probs) - 1)
        return round(float(probs[k]), 3)
    return round(float(probs[lo:hi].max()), 3)


def add_speech_probs(segments: list, curve) -> None:
    """단어와 문장마다 말소리일 확률(vad)을 적는다 — 앱이 배경음악·효과음만 있는 곳에 지어낸 말을 거른다"""
    if curve is None:
        return
    for seg in segments:
        seg["vad"] = max_speech_prob(curve, _number(seg.get("start")), _number(seg.get("end")))
        for word in seg.get("words", []) or []:
            word["vad"] = max_speech_prob(curve, _number(word.get("start")), _number(word.get("end")))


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
            segments.append({"start": seg.start, "end": seg.end, "text": seg.text, "words": words,
                             **whisper_confidence(seg)})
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
    diarize: str = "cpu"  # 화자 구분 (pyannote)
    batch_size: int = 8
    fallbacks: list = field(default_factory=list)  # 그래픽카드 대신 CPU 로 한 단계와 이유

    def torch_device(self, device: str) -> str:
        return f"cuda:{self.index}" if device == "cuda" else device

    def fall_back(self, stage: str, error: BaseException | str) -> None:
        """그래픽카드로 못 한 단계를 CPU 로 바꾸고 알린다 (자막은 그대로 만든다)"""
        device = {"load_model": self.asr, "transcribe": self.asr, "detect_speech": self.vad,
                  "diarize": self.diarize}.get(stage, self.align)
        message = error if isinstance(error, str) else f"{type(error).__name__}: {error}"
        self.fallbacks.append({"stage": stage, "device": device, "message": message[:300]})
        emit("warning", code="gpu_fallback", stage=stage, device=device, message=message[:300])
        if stage in ("load_model", "transcribe"):
            # 받아 적기를 CPU 로 하면 말소리 찾기도 CPU 로 (같은 그래픽카드 문제일 수 있어 함께 바꾼다)
            self.asr, self.vad, self.compute_type, self.batch_size = "cpu", "cpu", "float32", min(self.batch_size, 8)
        elif stage == "detect_speech":
            self.vad = "cpu"
        elif stage == "diarize":
            self.diarize = "cpu"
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
        diarize=request.get("diarize_device") or ("cuda" if asr == "cuda" else "cpu"),
    )
    devices.batch_size = int(request.get("batch_size") or (16 if asr == "cuda" else 8))
    if asr == "cpu" and devices.compute_type != "float32":
        devices.compute_type = "float32"  # CPU 는 늘 float32 (int8 등 줄인 계산 안 씀)
    if "cuda" in (devices.asr, devices.vad, devices.align, devices.diarize):
        add_cuda_library_dirs()  # 그래픽카드를 확인하기 전에
    stages = [("load_model", "asr"), ("detect_speech", "vad"), ("align", "align")]
    if request.get("diarize"):
        stages.append(("diarize", "diarize"))
    for stage, attr in stages:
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


def recognize(whisperx, request: dict, devices: Devices, settings: dict, audio, language, task: str,
              regions: list | None = None):
    """말소리 찾기 + 받아 적기. 그래픽카드에서 실패하면 CPU 로 처음부터 다시 한다.
    regions 를 주면 말소리 찾기 없이 그 구간들만 하나씩 따로 받아 적고 (다시 듣기 — 진행 단계 이름 relisten),
    긴 말은 그 자리 말소리가 자막 언어인지도 확인한다 (add_language_probs).
    반환: (묶음 목록, 구간 목록, 언어, 말소리일 확률 곡선 — 다시 듣기면 None)"""
    work = "transcribe" if regions is None else "relisten"
    while True:
        stage = "load_model"
        try:
            emit("stage", stage="load_model")
            model = load_asr_model(whisperx, request, devices, settings, language)
            if regions is None:
                stage = "detect_speech"
                emit("stage", stage="detect_speech")
                chunks, curve = find_speech_chunks(model, audio)
            else:
                chunks, curve = [{"start": a, "end": b} for a, b in regions], None
            stage = "transcribe"
            emit("stage", stage=work)
            segments, detected = transcribe_chunks(
                model, audio, chunks, language, devices.batch_size,
                on_progress=lambda p: emit("progress", stage=work, percent=round(float(p), 1)),
                initial_prompt=settings["initial_prompt"], task=task,
            )
            if regions is not None and task == "transcribe":
                add_language_probs(model, audio, segments, language)
            return chunks, segments, detected, curve
        except Exception as error:
            failed = devices.vad if stage == "detect_speech" else devices.asr
            if failed not in GPU_DEVICES:
                raise
            traceback.print_exc(file=sys.stderr)
            devices.fall_back(stage, error)
        finally:
            model = None  # 그래픽카드 메모리를 비운다
            release_gpu_memory()


# 언어를 정해 두고 받아 적으면 Whisper 는 다른 언어의 말(게임 캐릭터의 영어 대사)을 자막 언어로 번역해 적는다
# ("이 녀석의 digestive 시스템이…", "여기 나가야겠다"). 그래서 다시 들은 말 중 긴 것은 그 자리 소리만 들려주고
# Whisper 에게 말소리의 언어를 따로 묻는다. 짧은 외침("오!", "하하하")은 언어를 알 수 없어서 묻지 않는다
# (5단계 테스트 영상: 5음절 이상 진짜 한국어는 모두 한국어일 확률 0.9 이상, 번역된 대사·지어낸 말은 0.25 이하.
# 4음절 이하는 진짜 한국어도 0.6~0.8로 내려가 묻지 않는다).
LANGUAGE_CHECK_UNITS = 5
# 언어를 물어도 소용없는 후보 — 앱이 Whisper 자신의 기준으로 어차피 빼는 것 (engine/speechcheck.py 와 같은 값).
# 한 번 묻는 데 약 1초라 건너뛴다.
WHISPER_LOW_LOGPROB = -1.0
WHISPER_REPETITIVE = 2.4


def add_language_probs(model, audio, segments: list, language: str | None) -> None:
    """다시 들은 말마다 '그 자리 말소리가 자막 언어일 확률'(language_prob)을 적는다. 거르는 것은 앱이 한다."""
    if not language:
        return
    for seg in segments:
        start, end = _number(seg.get("start")), _number(seg.get("end"))
        if start is None or end is None or spoken_units(str(seg.get("text", ""))) < LANGUAGE_CHECK_UNITS:
            continue
        logprob, repeat = _number(seg.get("avg_logprob")), _number(seg.get("compression_ratio"))
        if (logprob is not None and logprob < WHISPER_LOW_LOGPROB) or (repeat is not None and repeat > WHISPER_REPETITIVE):
            continue
        clip = audio[max(0, int((start - RELISTEN_PAD) * SAMPLE_RATE)):int((end + RELISTEN_PAD) * SAMPLE_RATE)]
        if len(clip) < SAMPLE_RATE // 10:
            continue
        _language, _prob, probs = model.model.detect_language(audio=clip)
        seg["language_prob"] = round(float(dict(probs).get(language, 0.0)), 3)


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


def align_segments(whisperx, segments: list, audio, language: str, devices: Devices, cache: dict | None = None,
                   quiet: bool = False):
    """문장마다 그 문장 시간 안에서만 단어 시간을 맞춘다. 그래픽카드에서 실패하면 CPU 로 다시.
    cache: 불러온 정렬 모델을 넣어 두고 다시 쓰는 곳 (다시 듣기 후보를 하나씩 맞출 때 매번 불러오지 않게).
    quiet: 진행 단계·진행률을 알리지 않는다 (다시 듣기 후보).
    반환: (구간 목록, 정렬했는가, 정렬 못 한 이유)"""
    cache = {} if cache is None else cache
    if "model" not in cache:
        if not quiet:
            emit("stage", stage="load_align_model")
        try:
            cache["model"] = load_cached_first(
                lambda cached: whisperx.load_align_model(language_code=language,
                                                         device=devices.torch_device(devices.align),
                                                         model_cache_only=cached)
            )
        except Exception as error:
            if devices.align in GPU_DEVICES:
                traceback.print_exc(file=sys.stderr)
                devices.fall_back("align", error)
                return align_segments(whisperx, segments, audio, language, devices, cache, quiet)
            # 정렬 모델을 받지 못함(인터넷 끊김 등) → 인식 결과는 살리고 Whisper 단어 시간으로 계속한다
            traceback.print_exc(file=sys.stderr)
            return segments, False, f"load_failed:{type(error).__name__}"
    align_model, metadata = cache["model"]
    if not quiet:
        emit("stage", stage="align")
    # Whisper 단어 시간은 정렬 모델이 다시 매긴다
    to_align = [{"start": s["start"], "end": s["end"], "text": s["text"]} for s in segments if s["text"].strip()]
    progress = None if quiet else (lambda p: emit("progress", stage="align", percent=round(float(p), 1)))
    try:
        result = whisperx.align(
            to_align, align_model, metadata, audio, devices.torch_device(devices.align), return_char_alignments=False,
            progress_callback=progress,
        )
    except Exception as error:
        if devices.align not in GPU_DEVICES:
            raise
        traceback.print_exc(file=sys.stderr)
        del align_model
        cache.pop("model", None)
        release_gpu_memory()
        devices.fall_back("align", error)
        return align_segments(whisperx, segments, audio, language, devices, cache, quiet)
    return result.get("segments", []), True, None


# ── 다시 듣기 (5단계 — SPEC.md 3장) ─────────────────────────────
#
# 말소리 구간(VAD)인데 받아 적은 단어가 없는 곳을 따로 다시 받아 적는다. 시간이 의심스러운 문장(정렬이 실패해
# 단어가 한곳에 몰렸거나 말이 안 되게 빠름)의 단어는 '받아 적은 것'으로 치지 않아서 그 자리도 다시 듣는다.
# 다시 들을 조각은 짧게(긴 것은 말 사이에서 나눔) 만들어 조각마다 따로 받아 적고, 조각 안에서 단어 정렬을 다시 한다.
# 조각들을 조용한 틈을 두고 이어 붙여 한 번에 받아 적으면 빠르지만(2분 53초 → 약 1분), Whisper 가 같은 말을
# 수십 번 되풀이해 적어서("여기" 35번) 쓰지 않는다 (5단계 확인 — SPEC.md 3장).
# 결과는 후보(relisten)로만 돌려준다 — 쓸지는 앱이 정한다 (engine/speechcheck.py 가 같은 기준값을 쓴다).

RELISTEN_MARGIN = 0.25  # 받아 적은 단어 앞뒤 이만큼은 이미 들은 것으로 본다 (초)
RELISTEN_MIN = 0.3  # 이보다 짧은 빈 말소리는 다시 듣지 않는다
RELISTEN_JOIN = 0.5  # 빈 곳 사이가 이보다 가깝고 그 사이에 받아 적은 말이 없으면 한 번에 듣는다
RELISTEN_PAD = 0.2  # 다시 들을 때 앞뒤로 더 넣는 소리
RELISTEN_WHOLE_REGION = 8.0  # 이보다 짧은 구간은 후보 글을 구간 전체에서 정렬한다 (짧은 소리에서 Whisper 가 표시한
#                              시간은 거칠다 — 테스트 영상 "헉!"이 1.4초 범위로 표시됨)
RELISTEN_ALIGN_SLACK = 1.0  # 긴 구간에서는 Whisper 가 표시한 시간 앞뒤 이만큼 안에서 정렬한다
SUSPECT_RATE = 15.0  # 음절을 초당 이보다 빨리 말한 것으로 정렬된 문장은 시간이 의심스럽다
SUSPECT_SCORE = 0.1  # 정렬 점수 평균이 이보다 낮아도 (정렬에 실패해 단어가 한곳에 몰림)

_SYLLABLE_RANGES = (("\uac00", "\ud7a3"), ("\u3040", "\u30ff"), ("\u4e00", "\u9fff"), ("\u3400", "\u4dbf"))  # 앱의 textclean.is_syllable_char 와 같게
_VOWELS = set("aeiouyàáâãäåæèéêëìíîïòóôõöøùúûüýÿ")


def spoken_units(text: str) -> int:
    """대략적인 음절 수: 한글·가나·한자는 글자마다 하나, 로마자 등은 모음 덩어리마다 하나"""
    count, in_vowels = 0, False
    for ch in str(text).lower():
        if any(a <= ch <= b for a, b in _SYLLABLE_RANGES):
            count, in_vowels = count + 1, False
        elif ch in _VOWELS:
            count += 0 if in_vowels else 1
            in_vowels = True
        else:
            in_vowels = False
    return count


def is_suspect(segment: dict) -> bool:
    """단어 시간이 의심스러운 문장인가 (정렬 실패로 단어가 한곳에 몰림, 말이 안 되게 빠름)"""
    words = [w for w in segment.get("words") or [] if _number(w.get("start")) is not None
             and _number(w.get("end")) is not None]
    if not words:
        return False
    scores = [w["score"] for w in words if _number(w.get("score")) is not None]
    if scores and sum(scores) / len(scores) < SUSPECT_SCORE:
        return True
    units = spoken_units(segment.get("text", ""))
    span = max(w["end"] for w in words) - min(w["start"] for w in words)
    return units >= 2 and units / max(span, 1e-3) > SUSPECT_RATE


def relisten_regions(segments: list, speech: list) -> list:
    """다시 들을 곳: 말소리 구간에서 (의심스럽지 않은) 받아 적은 단어가 덮지 않는 부분 [(시작, 끝), …]"""
    covered = sorted(
        (w["start"] - RELISTEN_MARGIN, w["end"] + RELISTEN_MARGIN)
        for seg in segments if not is_suspect(seg)
        for w in seg.get("words") or []
        if _number(w.get("start")) is not None and _number(w.get("end")) is not None
    )
    gaps = []
    for a, b in speech:
        cursor = a
        for s, e in covered:
            if e <= cursor or s >= b:
                continue
            if s - cursor >= RELISTEN_MIN:
                gaps.append((cursor, s))
            cursor = max(cursor, e)
        if b - cursor >= RELISTEN_MIN:
            gaps.append((cursor, b))
    joined: list = []
    for a, b in sorted(gaps):
        if joined and a - joined[-1][1] < RELISTEN_JOIN and not any(
                s < a and e > joined[-1][1] for s, e in covered):
            joined[-1] = (joined[-1][0], b)
        else:
            joined.append((a, b))
    return [(round(a, 3), round(b, 3)) for a, b in joined]


def split_long_regions(regions: list, curve, longest: float = None) -> list:
    """긴 다시 듣기 구간을 말소리일 확률이 가장 낮은 곳(말과 말 사이)에서 나눠 longest 초 이하로 만든다.
    긴 구간에서는 Whisper 가 표시하는 문장 시간이 거칠어 엉뚱한 곳에 붙기 때문 (테스트 영상 "아 그래?":
    14.7초 구간에서 4초 일찍). 나눈 조각은 짧으므로 후보를 조각 전체에서 정렬할 수 있다.
    curve 가 없으면(말소리 확률을 모름) 그대로 둔다."""
    longest = RELISTEN_WHOLE_REGION if longest is None else longest
    if curve is None:
        return list(regions)
    from bisect import bisect_left, bisect_right

    times, probs = curve
    edge = RELISTEN_MIN * 2  # 너무 짧은 조각이 생기지 않게 양 끝 근처에서는 나누지 않는다
    result = []
    pending = list(regions)
    while pending:
        a, b = pending.pop(0)
        if b - a <= longest:
            result.append((a, b))
            continue
        lo, hi = bisect_left(times, a + edge), bisect_right(times, b - edge)
        if hi <= lo:
            result.append((a, b))
            continue
        k = min(range(lo, hi), key=lambda j: (float(probs[j]), abs(float(times[j]) - (a + b) / 2)))
        cut = round(float(times[k]), 3)
        pending[:0] = [(a, cut), (cut, b)]
    return result


def align_windows(candidates: list, regions: list, duration: float) -> list:
    """다시 듣기 후보마다 단어를 정렬할 범위 [(시작, 끝), …]: 후보가 나온 구간 안에서, 같은 구간의 다른 후보와
    나눠 갖는다. 짧은 구간이면 구간 전체, 긴 구간이면 Whisper 가 표시한 시간 앞뒤 RELISTEN_ALIGN_SLACK 안."""
    def region_of(seg):
        mid = (seg["start"] + seg["end"]) / 2
        inside = [k for k, (a, b) in enumerate(regions) if a - RELISTEN_PAD <= mid <= b + RELISTEN_PAD]
        if inside:
            return inside[0]
        return min(range(len(regions)), key=lambda k: abs((regions[k][0] + regions[k][1]) / 2 - mid))

    owner = [region_of(seg) for seg in candidates]
    windows = []
    for k, seg in enumerate(candidates):
        a, b = regions[owner[k]]
        lo, hi = max(0.0, a - RELISTEN_PAD), min(duration, b + RELISTEN_PAD)
        prev = [c for j, c in enumerate(candidates) if owner[j] == owner[k] and c["start"] < seg["start"]]
        nxt = [c for j, c in enumerate(candidates) if owner[j] == owner[k] and c["start"] > seg["start"]]
        if prev:
            lo = max(lo, (max(c["end"] for c in prev) + seg["start"]) / 2)
        if nxt:
            hi = min(hi, (seg["end"] + min(c["start"] for c in nxt)) / 2)
        if b - a > RELISTEN_WHOLE_REGION:
            lo, hi = max(lo, seg["start"] - RELISTEN_ALIGN_SLACK), min(hi, seg["end"] + RELISTEN_ALIGN_SLACK)
        windows.append((round(lo, 3), round(max(hi, lo + 0.05), 3)))
    return windows


def relisten(whisperx, request: dict, devices: Devices, settings: dict, audio, language: str, segments: list,
             speech: list, align_cache: dict | None, curve=None) -> list:
    """말소리인데 받아 적지 못한 곳을 따로 다시 받아 적어 후보로 돌려준다 (relisten: true).
    align_cache 가 있으면(단어 정렬을 한 경우) 후보도 단어 정렬을 한다. curve: 말소리일 확률 (긴 조각 나누기)"""
    regions = split_long_regions(relisten_regions(segments, speech), curve)
    if not regions:
        return []
    duration = len(audio) / SAMPLE_RATE
    clips = [(max(0.0, a - RELISTEN_PAD), min(duration, b + RELISTEN_PAD)) for a, b in regions]
    # 인식 힌트는 쓰지 않는다: 짧은 조각에서는 Whisper 가 게임 소리뿐인 곳에 힌트 문장을 그대로 적거나("흡입 반사,
    # 님들아, 웁스") 영어 대사를 번역해 적는다 (5단계 최종 검토 — SPEC.md 3장). 다시 듣는 말은 주로 짧은 외침이다.
    plain = {**settings, "initial_prompt": None}
    _chunks, found, _language, _curve = recognize(whisperx, request, devices, plain, audio, language,
                                                  "transcribe", regions=clips)
    found = [s for s in found if str(s.get("text", "")).strip() and s.get("start") is not None]
    candidates = []
    windows = align_windows(found, regions, duration) if found else []
    for seg, (lo, hi) in zip(found, windows):
        meta = {"relisten": True, **{key: seg[key] for key in CONFIDENCE_KEYS if seg.get(key) is not None}}
        if align_cache is None:
            candidates.append({**seg, **meta})
            continue
        aligned, ok, _error = align_segments(whisperx, [{"start": lo, "end": hi, "text": seg["text"]}], audio,
                                             language, devices, align_cache, quiet=True)
        candidates.extend({**part, **meta} for part in (aligned if ok else [seg]))
    return candidates


# ── 화자 구분 (5단계 — SPEC.md 4.1 화자분리) ─────────────────────

DIARIZATION_MODEL = "pyannote/speaker-diarization-community-1"  # WhisperX 3.8 기본 화자 구분 모델 (약관 동의 필요)


def diarize_problem(error: BaseException, token: str | None) -> str:
    """화자 구분 모델을 받지 못한 이유: token(토큰 없음·틀림) / terms(모델 약관 동의 안 함) / download(인터넷 등)"""
    name = type(error).__name__
    status = getattr(getattr(error, "response", None), "status_code", None)
    if not token or status == 401:
        return "token"
    if name == "GatedRepoError" or status == 403:
        return "terms"
    return "download"


def prepare_diarization(token: str | None) -> str | None:
    """화자 구분 모델을 받아 둔다 (이미 받았으면 인터넷에 묻지 않는다). 받은 폴더를 돌려준다.
    못 받으면 이유를 알리고 None — 자막은 화자 없이 그대로 만든다 (SPEC.md 4.1: 토큰이 없어도 나머지는 정상)."""
    from huggingface_hub import snapshot_download

    try:
        return load_cached_first(lambda cached: snapshot_download(DIARIZATION_MODEL, token=token,
                                                                  local_files_only=cached))
    except Exception as error:
        traceback.print_exc(file=sys.stderr)
        emit("warning", code="diarize_unavailable", reason=diarize_problem(error, token),
             message=f"{type(error).__name__}: {str(error)[:200]}")
        return None


def diarize(model_path: str, audio, devices: Devices) -> list:
    """누가 언제 말했는지 → [[시작, 끝, "SPEAKER_00"], …] (시간 순서). 두 사람이 겹쳐 말한 곳은 한 사람만
    (pyannote 의 exclusive 결과 — 받아 적은 단어에 화자를 붙이기 좋게). 그래픽카드에서 실패하면 CPU 로 다시."""
    from pyannote.audio import Pipeline
    import torch

    emit("stage", stage="diarize")
    steps = {"segmentation": (0.0, 50.0), "embeddings": (50.0, 99.0)}
    last = [0.0]

    def hook(step_name, step_artifact, file=None, total=None, completed=None):
        if total and completed is not None:
            low, high = steps.get(step_name, (0.0, 99.0))
            percent = low + min(completed / total, 1.0) * (high - low)
            if percent >= last[0] + 1:
                last[0] = percent
                emit("progress", stage="diarize", percent=round(percent, 1))

    while True:
        pipeline = None
        try:
            pipeline = Pipeline.from_pretrained(model_path)
            pipeline.to(torch.device(devices.torch_device(devices.diarize)))
            output = pipeline({"waveform": torch.from_numpy(audio[None, :]), "sample_rate": SAMPLE_RATE}, hook=hook)
            annotation = getattr(output, "exclusive_speaker_diarization", None)
            if annotation is None:
                annotation = getattr(output, "speaker_diarization", output)
            turns = [[round(float(turn.start), 3), round(float(turn.end), 3), str(label)]
                     for turn, _track, label in annotation.itertracks(yield_label=True) if turn.end > turn.start]
            emit("progress", stage="diarize", percent=100.0)
            return sorted(turns)
        except Exception as error:
            if devices.diarize not in GPU_DEVICES:
                raise
            traceback.print_exc(file=sys.stderr)
            devices.fall_back("diarize", error)
        finally:
            pipeline = None
            release_gpu_memory()


def run(request: dict) -> None:
    # 화자 구분 토큰은 요청 파일이 아니라 환경 변수로 받는다. 꺼내고 지워서 다른 곳(로그·다른 다운로드)에 쓰이지 않게.
    token = os.environ.pop("HF_TOKEN", "").strip() or None
    models_dir = Path(request["models_dir"])
    prepare_environment(models_dir)

    import whisperx  # 위 설정을 한 다음에 불러와야 한다

    devices = pick_devices(request)
    language = request.get("language") or None
    task = "translate" if request.get("task") == "translate" else "transcribe"
    settings = asr_settings(request)
    download_asr_model(request["model"])  # 못 받으면 여기서 바로 오류 (그래픽카드 탓이 아님)
    # 화자 구분 모델도 미리 받는다: 못 받으면 받아 적기 전에 알리고 화자 없이 계속한다
    diarize_model = prepare_diarization(token) if request.get("diarize") else None

    audio = read_wav(Path(request["audio"]))
    chunks, segments, detected, curve = recognize(whisperx, request, devices, settings, audio, language, task)
    speech = clean_turns(speech_turns(chunks))

    aligned = False
    align_error = None
    align_cache: dict = {}
    if task == "translate" and detected != "en":
        align_error = "translated"  # 영어 번역: 원래 말소리와 단어가 맞지 않으므로 문장 시간만 쓴다
        segments = [{**s, "words": []} for s in segments]
    elif segments and not has_align_model(detected):
        align_error = f"no_align_model:{detected}"  # 이 언어용 단어 정렬 모델이 없음 → Whisper 단어 시간
    elif segments:
        segments, aligned, align_error = align_segments(whisperx, segments, audio, detected, devices, align_cache)

    relistened = 0
    if task == "transcribe" and detected and request.get("relisten", True):
        candidates = relisten(whisperx, request, devices, settings, audio, detected, segments, speech,
                              align_cache if aligned else None, curve)
        relistened = len(candidates)
        segments = segments + candidates
    align_cache.clear()
    release_gpu_memory()
    add_speech_probs(segments, curve)

    turns = None
    if diarize_model:
        try:
            turns = diarize(diarize_model, audio, devices)
        except Exception as error:  # 화자 구분이 안 되어도 자막은 만든다
            traceback.print_exc(file=sys.stderr)
            emit("warning", code="diarize_unavailable", reason="failed",
                 message=f"{type(error).__name__}: {str(error)[:200]}")

    from importlib.metadata import version

    output = {
        "engine": "whisperx",
        "model": request["model"],
        "task": task,
        "language": "en" if task == "translate" else detected,  # 자막 글자의 언어
        "source_language": detected,  # 말소리의 언어
        "device": devices.asr,
        "devices": {"transcribe": devices.asr, "detect_speech": devices.vad, "align": devices.align,
                    "compute_type": devices.compute_type,
                    **({"diarize": devices.diarize} if request.get("diarize") else {})},
        "fallbacks": devices.fallbacks,
        "aligned": aligned,
        "align_error": align_error,
        "versions": {name: version(name) for name in ("whisperx", "torch", "faster-whisper", "ctranslate2")},
        "segments": clean_segments(segments),
        "speech": speech,
        "settings": {"beam_size": BEAM_SIZE, **settings["vad_options"],
                     "initial_prompt": bool(settings["initial_prompt"]),
                     "relisten": task == "transcribe" and bool(request.get("relisten", True))},
    }
    if turns is not None:
        output["speaker_turns"] = turns
        output["versions"]["pyannote.audio"] = version("pyannote.audio")
    emit("info", language=output["language"], source_language=detected, task=task, device=devices.asr,
         vad_device=devices.vad, align_device=devices.align, aligned=aligned, align_error=align_error,
         compute_type=devices.compute_type, beam_size=BEAM_SIZE, relistened=relistened,
         speakers=len({t[2] for t in turns}) if turns is not None else None)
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
