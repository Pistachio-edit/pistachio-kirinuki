"""WhisperX 작업 프로세스 — WhisperX 전용 가상환경의 파이썬으로 실행된다.

이 파일은 앱 코드(clipcaption)를 불러오지 않는다. 그 환경에는 앱 코드가 없기 때문이다.
표준 라이브러리 + whisperx(와 그 부속)만 쓴다.

실행 (앱이 대신 실행한다 — engine/transcribe.py):
    <whisperx 환경 python> -I -X utf8 -u whisperx_worker.py <요청.json>

요청 JSON:
    audio       16kHz 모노 16비트 WAV 경로 (앱이 ffmpeg 로 미리 뽑아 둔 것)
    output      결과 JSON 을 저장할 경로
    model       tiny / base / small / medium / large-v3 / large-v3-turbo
    language    "ko" 같은 언어 코드, null 이면 자동 감지
    models_dir  모델을 받아 둘 폴더 (이 프로그램의 저장 폴더 안)
    device      "auto" / "cpu" / "cuda"
    batch_size  null 이면 자동, threads: null 이면 자동

표준 출력: 한 줄에 JSON 하나 (앱이 읽는 진행 상황)
    {"event": "stage", "stage": "load_model" | "download_model" | "transcribe" | "load_align_model" | "align"}
    {"event": "progress", "stage": "transcribe" | "align", "percent": 12.5}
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
from pathlib import Path

SAMPLE_RATE = 16000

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


def has_align_model(language: str | None) -> bool:
    """WhisperX 에 이 언어용 단어 정렬 모델이 있는가"""
    from whisperx.alignment import DEFAULT_ALIGN_MODELS_HF, DEFAULT_ALIGN_MODELS_TORCH

    return bool(language) and (language in DEFAULT_ALIGN_MODELS_TORCH or language in DEFAULT_ALIGN_MODELS_HF)


def capture_speech_turns(model) -> list:
    """음성 구간 감지(VAD)가 찾은 '말소리가 있는 구간' 목록을 받아 둔다.

    WhisperX 는 이 구간들을 30초 묶음으로 합친 뒤 버리는데, 자막 시간 정리(engine/cues.py)에 쓸모가 있어
    합치는 함수(merge_chunks)를 감싸서 합치기 전 구간을 모은다. WhisperX 구조가 바뀌어 못 모으면 빈 목록.
    """
    turns: list = []
    vad = getattr(model, "vad_model", None)
    original = getattr(vad, "merge_chunks", None)
    if original is None:
        return turns

    def merge_and_capture(*args, **kwargs):
        merged = original(*args, **kwargs)
        try:
            for chunk in merged or []:
                turns.extend(tuple(turn) for turn in chunk.get("segments", []))
        except Exception:  # 모으기에 실패해도 인식은 계속한다
            traceback.print_exc(file=sys.stderr)
        return merged

    vad.merge_chunks = merge_and_capture
    return turns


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


def pick_device(requested: str) -> str:
    import torch

    if requested == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return requested


def run(request: dict) -> None:
    models_dir = Path(request["models_dir"])
    prepare_environment(models_dir)

    import whisperx  # 위 설정을 한 다음에 불러와야 한다

    device = pick_device(request.get("device") or "auto")
    compute_type = "float16" if device == "cuda" else "int8"
    batch_size = request.get("batch_size") or (16 if device == "cuda" else 8)
    threads = request.get("threads") or max(1, os.cpu_count() or 4)
    language = request.get("language") or None

    audio = read_wav(Path(request["audio"]))

    emit("stage", stage="load_model")
    model = load_cached_first(
        lambda cached: whisperx.load_model(
            request["model"], device, compute_type=compute_type, language=language,
            vad_method="pyannote", threads=threads, local_files_only=cached,
        )
    )

    speech_turns = capture_speech_turns(model)
    emit("stage", stage="transcribe")
    result = model.transcribe(
        audio, batch_size=batch_size, language=language,
        progress_callback=lambda p: emit("progress", stage="transcribe", percent=round(float(p), 1)),
    )
    detected = result.get("language") or language
    segments = result.get("segments", [])
    del model

    aligned = False
    align_error = None
    if segments and not has_align_model(detected):
        align_error = f"no_align_model:{detected}"  # 이 언어용 단어 정렬 모델이 없음 → 문장 단위 시간
    elif segments:
        emit("stage", stage="load_align_model")
        try:
            align_model, metadata = load_cached_first(
                lambda cached: whisperx.load_align_model(language_code=detected, device=device, model_cache_only=cached)
            )
        except Exception as error:
            # 정렬 모델을 받지 못함(인터넷 끊김 등) → 인식 결과는 살리고 문장 단위 시간으로 계속한다
            traceback.print_exc(file=sys.stderr)
            align_error = f"load_failed:{type(error).__name__}"
        else:
            emit("stage", stage="align")
            aligned_result = whisperx.align(
                segments, align_model, metadata, audio, device, return_char_alignments=False,
                progress_callback=lambda p: emit("progress", stage="align", percent=round(float(p), 1)),
            )
            segments = aligned_result.get("segments", [])
            aligned = True

    from importlib.metadata import version

    output = {
        "engine": "whisperx",
        "model": request["model"],
        "language": detected,
        "device": device,
        "aligned": aligned,
        "align_error": align_error,
        "versions": {name: version(name) for name in ("whisperx", "torch", "faster-whisper")},
        "segments": clean_segments(segments),
        "speech": clean_turns(speech_turns),
    }
    emit("info", language=detected, device=device, aligned=aligned, align_error=align_error, compute_type=compute_type)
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
