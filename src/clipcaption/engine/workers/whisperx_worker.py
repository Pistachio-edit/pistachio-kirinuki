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

실행 (앱이 대신 실행한다 — engine/transcribe.py):
    <whisperx 환경 python> -I -X utf8 -u whisperx_worker.py <요청.json>

요청 JSON:
    audio       16kHz 모노 16비트 WAV 경로 (앱이 ffmpeg 로 미리 뽑아 둔 것)
    output      결과 JSON 을 저장할 경로
    model       large-v3 (SPEC.md 3장: 정확도 우선, 이것 하나)
    language    "ko" 같은 언어 코드, null 이면 자동 감지
    models_dir  모델을 받아 둘 폴더 (이 프로그램의 저장 폴더 안)
    device      "auto" / "cpu" / "cuda"
    batch_size  null 이면 자동, threads: null 이면 자동
    vad_onset, vad_offset   말소리 구간 감지 기준값 (기본 0.5 / 0.363 = WhisperX 기본. 고급 옵션 '음성 감지 민감도')
    initial_prompt          인식 힌트 문장 (없으면 null. 고급 옵션 '인식 힌트 문장')

표준 출력: 한 줄에 JSON 하나 (앱이 읽는 진행 상황)
    {"event": "stage", "stage": "load_model" | "download_model" | "detect_speech" | "transcribe" | "load_align_model" | "align"}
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
                      initial_prompt: str | None = None):
    """묶음들을 Whisper 로 한꺼번에(batch) 받아 적는다. 문장 시간 표시와 단어 시간(Whisper 자체)을 켠다.
    후보는 늘 BEAM_SIZE(5)개를 비교한다 (가장 정확한 설정).
    한 번에 batch_size 묶음씩 넘긴다 (긴 영상에서 메모리를 너무 쓰지 않고, 진행률도 자주 알리도록).
    언어를 정하지 않았으면 첫 번째에서 감지한 언어를 계속 쓴다. initial_prompt(인식 힌트)는 묶음마다 앞에 붙는다.
    반환: (구간 목록 [{start, end, text, words}], 언어)"""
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
            audio, language=language, batch_size=batch_size, beam_size=BEAM_SIZE, initial_prompt=initial_prompt,
            without_timestamps=False, word_timestamps=True, clip_timestamps=part,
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


def pick_device(requested: str) -> str:
    import torch

    if requested == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return requested


def pick_compute_type(device: str) -> str:
    """계산 정밀도 — 정확도 우선 (SPEC.md 3장). 숫자를 줄여 빠르게 계산하는 int8 은 쓰지 않는다.
    그래픽카드: float16 (Whisper 원본과 같은 정밀도), CPU: float32."""
    return "float16" if device == "cuda" else "float32"


def run(request: dict) -> None:
    models_dir = Path(request["models_dir"])
    prepare_environment(models_dir)

    import whisperx  # 위 설정을 한 다음에 불러와야 한다

    device = pick_device(request.get("device") or "auto")
    compute_type = pick_compute_type(device)
    batch_size = request.get("batch_size") or (16 if device == "cuda" else 8)
    threads = request.get("threads") or max(1, os.cpu_count() or 4)
    language = request.get("language") or None
    settings = asr_settings(request)

    audio = read_wav(Path(request["audio"]))

    emit("stage", stage="load_model")
    model = load_cached_first(
        lambda cached: whisperx.load_model(
            request["model"], device, compute_type=compute_type, language=language,
            vad_method="pyannote", vad_options=settings["vad_options"], threads=threads, local_files_only=cached,
        )
    )

    emit("stage", stage="detect_speech")
    chunks = find_speech_chunks(model, audio)
    emit("stage", stage="transcribe")
    segments, detected = transcribe_chunks(
        model, audio, chunks, language, batch_size,
        on_progress=lambda p: emit("progress", stage="transcribe", percent=round(float(p), 1)),
        initial_prompt=settings["initial_prompt"],
    )
    del model

    aligned = False
    align_error = None
    if segments and not has_align_model(detected):
        align_error = f"no_align_model:{detected}"  # 이 언어용 단어 정렬 모델이 없음 → Whisper 단어 시간
    elif segments:
        emit("stage", stage="load_align_model")
        try:
            align_model, metadata = load_cached_first(
                lambda cached: whisperx.load_align_model(language_code=detected, device=device, model_cache_only=cached)
            )
        except Exception as error:
            # 정렬 모델을 받지 못함(인터넷 끊김 등) → 인식 결과는 살리고 Whisper 단어 시간으로 계속한다
            traceback.print_exc(file=sys.stderr)
            align_error = f"load_failed:{type(error).__name__}"
        else:
            emit("stage", stage="align")
            # 문장마다 그 문장 시간 안에서만 맞춘다 (Whisper 단어 시간은 정렬 모델이 다시 매김)
            to_align = [{"start": s["start"], "end": s["end"], "text": s["text"]} for s in segments if s["text"].strip()]
            aligned_result = whisperx.align(
                to_align, align_model, metadata, audio, device, return_char_alignments=False,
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
        "speech": clean_turns(speech_turns(chunks)),
        "settings": {"beam_size": BEAM_SIZE, **settings["vad_options"],
                     "initial_prompt": bool(settings["initial_prompt"])},
    }
    emit("info", language=detected, device=device, aligned=aligned, align_error=align_error, compute_type=compute_type,
         beam_size=BEAM_SIZE)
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
