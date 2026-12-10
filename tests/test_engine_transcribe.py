"""자막 생성 흐름 (engine/transcribe.py) 과 WhisperX 작업 프로세스(workers/whisperx_worker.py).

진짜 AI 는 무겁기 때문에, 여기서는 같은 약속(요청 JSON → 진행 상황 → 결과 JSON)을 지키는
가짜 작업 프로세스로 흐름을 시험한다. 진짜 WhisperX 실행은 test_engine_whisperx_real.py.
"""

import dataclasses
import json
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from clipcaption.engine import accel, audio, envs
from clipcaption.engine import transcribe as tr
from clipcaption.engine.cues import build_cues
from clipcaption.engine.options import CueOptions
from clipcaption.engine.transcript import Script, Transcript
from conftest import load_worker, make_tone_wav

REPO_ROOT = Path(__file__).resolve().parents[1]
WORKER_PATH = REPO_ROOT / "src" / "clipcaption" / "engine" / "workers" / "whisperx_worker.py"

needs_ffmpeg = pytest.mark.skipif(audio.find_tool("ffmpeg") is None, reason="ffmpeg 가 없는 컴퓨터")

FAKE_WORKER = textwrap.dedent(
    """
    import json, sys, wave
    request = json.load(open(sys.argv[1], encoding="utf-8"))
    def emit(**e):
        print(json.dumps(e, ensure_ascii=False), flush=True)
    print("라이브러리 경고 같은 글", file=sys.stderr)
    with wave.open(request["audio"], "rb") as w:
        seconds = w.getnframes() / w.getframerate()
        assert (w.getframerate(), w.getnchannels()) == (16000, 1)
    emit(event="stage", stage="load_model")
    emit(event="progress", stage="transcribe", percent=50.0)
    if request.get("language") == "fail":
        emit(event="error", message="가짜 오류")
        sys.exit(1)
    if request.get("task") == "align":  # 대본 글 맞추기 (6단계): 조각 범위를 낱말 수로 나눔
        emit(event="stage", stage="script_align")
        if any("실패" in p["text"] for p in request["pieces"]):
            emit(event="error", message="정렬 오류")
            sys.exit(1)
        pieces = []
        for p in request["pieces"]:
            words = p["text"].split()
            step = (p["end"] - p["start"]) / len(words)
            pieces.append({"ok": True, "words": [{"word": w, "start": round(p["start"] + k * step, 3),
                                                  "end": round(p["start"] + (k + 1) * step, 3), "score": 0.9}
                                                 for k, w in enumerate(words)]})
        json.dump({"task": "align", "language": request["language"], "aligned": True, "pieces": pieces},
                  open(request["output"], "w", encoding="utf-8"), ensure_ascii=False)
        emit(event="done")
        sys.exit(0)
    result = {
        "engine": "whisperx", "model": request["model"], "language": request.get("language") or "ko",
        "aligned": True, "device": request.get("device"),
        "segments": [{"start": 0.2, "end": seconds - 0.2, "text": "안녕 하세요",
                      "words": [{"word": "안녕", "start": 0.2, "end": 0.6, "score": 0.9},
                                {"word": "하세요", "start": 0.7, "end": seconds - 0.2, "score": 0.8}]}],
    }
    if request.get("task") == "translate":  # 영어 번역: 단어 시간 없이 문장 시간만
        result.update(task="translate", language="en", source_language=request.get("language") or "ko",
                      aligned=False, align_error="translated",
                      segments=[{"start": 0.2, "end": seconds - 0.2, "text": "Hello everyone", "words": []}])
    json.dump(result, open(request["output"], "w", encoding="utf-8"), ensure_ascii=False)
    emit(event="done")
    """
)


@pytest.fixture
def fake_engine(data_dir, tmp_path, monkeypatch):
    """WhisperX 가 설치된 것처럼 하고, 작업 프로세스는 가짜로 바꾼다"""
    env = envs.WHISPERX
    env.python.parent.mkdir(parents=True, exist_ok=True)
    env.python.write_text("")
    (env.env_dir / envs.INSTALLED_MARKER).write_text(json.dumps({"lock_hash": env.lock_hash()}))
    script = tmp_path / "fake_worker.py"
    script.write_text(FAKE_WORKER, encoding="utf-8")
    monkeypatch.setattr(tr, "worker_command", lambda env, request_file: [sys.executable, "-X", "utf8", str(script), str(request_file)])
    monkeypatch.setattr(tr.accel, "current_plan", lambda: accel.cpu_plan())  # 시험은 어느 컴퓨터에서나 같게
    return env


# ── 요청 확인 ──


def test_rejects_when_engine_not_installed(data_dir, tmp_path):
    with pytest.raises(tr.TranscribeError, match="설치되어 있지 않습니다"):
        tr.transcribe(tr.TranscribeRequest(media=tmp_path / "a.wav"))


def test_model_list_matches_spec():
    """SPEC.md 3장: 정확도 우선, 가장 큰 모델 하나만"""
    assert tr.ENGINE == "whisperx" and tr.MODEL == "large-v3"
    # 자막 AI·모델을 고르는 옵션이 없다
    fields = {f.name for f in dataclasses.fields(tr.TranscribeRequest)}
    assert "model" not in fields and "engine" not in fields


def test_worker_uses_full_precision():
    """정확도 우선: int8 로 줄여 계산하지 않는다"""
    worker = load_worker("whisperx")
    assert worker.pick_compute_type("cpu") == "float32"
    assert worker.pick_compute_type("cuda") == "float16"


def test_real_worker_command_is_isolated(data_dir):
    command = tr.worker_command(envs.WHISPERX, Path("req.json"))
    assert command[0] == str(envs.WHISPERX.python)
    assert "-I" in command  # 사용자 컴퓨터의 파이썬 설정에 영향받지 않게
    assert Path(command[-2]) == WORKER_PATH and WORKER_PATH.is_file()


# ── 흐름 (가짜 작업 프로세스) ──


@needs_ffmpeg
def test_transcribe_flow(fake_engine, tmp_path, data_dir):
    media = make_tone_wav(tmp_path / "소리.wav", 3.0)
    events = []
    transcript = tr.transcribe(tr.TranscribeRequest(media=media, language="ko"), on_event=events.append)
    assert transcript.language == "ko" and transcript.aligned
    assert [w.text for w in transcript.segments[0].words] == ["안녕", "하세요"]
    stages = [e.get("stage") for e in events if e["event"] == "stage"]
    assert stages == ["extract_audio", "load_model"]
    assert {"event": "progress", "stage": "transcribe", "percent": 50.0} in events
    assert events[-1] == {"event": "done"}
    # 임시 작업 폴더(뽑은 소리 등)는 지워진다
    assert not any((data_dir / "cache" / "jobs").iterdir())


@needs_ffmpeg
def test_transcribe_range_gives_original_file_times(fake_engine, tmp_path):
    """구간만 처리해도 결과 시간은 원본 파일 기준 (Premiere 클립 in/out 용)"""
    media = make_tone_wav(tmp_path / "긴 소리.wav", 6.0)
    transcript = tr.transcribe(tr.TranscribeRequest(media=media, start=2.0, end=5.0))
    first = transcript.segments[0]
    assert first.start == pytest.approx(2.2)
    assert first.words[0].start == pytest.approx(2.2)
    assert first.end == pytest.approx(4.8, abs=0.05)


@needs_ffmpeg
def test_worker_error_is_reported(fake_engine, tmp_path, data_dir):
    media = make_tone_wav(tmp_path / "a.wav", 1.0)
    with pytest.raises(tr.TranscribeError, match="가짜 오류"):
        tr.transcribe(tr.TranscribeRequest(media=media, language="fail"))
    assert not any((data_dir / "cache" / "jobs").iterdir())


def test_audio_error_becomes_transcribe_error(fake_engine, tmp_path):
    with pytest.raises(tr.TranscribeError, match="찾을 수 없습니다"):
        tr.transcribe(tr.TranscribeRequest(media=tmp_path / "없는 파일.mp4"))


def test_worker_crash_shows_log_tail(fake_engine, tmp_path, monkeypatch):
    crash = tmp_path / "crash.py"
    crash.write_text("import sys\nprint('메모리가 부족합니다', file=sys.stderr)\nsys.exit(3)\n", encoding="utf-8")
    monkeypatch.setattr(tr, "worker_command", lambda env, request_file: [sys.executable, "-X", "utf8", str(crash), str(request_file)])
    job_dir = tmp_path / "job"
    job_dir.mkdir()
    with pytest.raises(tr.TranscribeError, match="메모리가 부족합니다"):
        tr.run_worker(fake_engine, {"audio": "x"}, job_dir)


# ── 진짜 작업 프로세스 파일 (AI 라이브러리 없이 시험할 수 있는 부분) ──


def test_worker_does_not_use_app_code():
    """작업 프로세스는 AI 환경에서 돌아가므로 앱 코드(clipcaption)를 불러오면 안 된다"""
    source = WORKER_PATH.read_text(encoding="utf-8")
    assert "import clipcaption" not in source and "from clipcaption" not in source


def test_worker_turns_off_outside_sending_before_loading_ai():
    """규칙 7: pyannote 사용 통계 전송 등은 AI 라이브러리를 불러오기 전에 끈다"""
    source = WORKER_PATH.read_text(encoding="utf-8")
    run_body = source[source.index("def run(") :]
    assert run_body.index("prepare_environment(") < run_body.index("import whisperx")


def test_prepare_environment(tmp_path, monkeypatch):
    worker = load_worker("whisperx")
    environ = {"PYANNOTE_METRICS_ENABLED": "true"}
    monkeypatch.setattr(worker.os, "environ", environ)
    worker.prepare_environment(tmp_path / "models")
    assert environ["PYANNOTE_METRICS_ENABLED"] == "false"  # 켜져 있어도 끈다
    assert environ["HF_HUB_DISABLE_TELEMETRY"] == "1"
    for key in ("HF_HOME", "TORCH_HOME", "NLTK_DATA"):
        assert Path(environ[key]).parent == tmp_path / "models"
        assert Path(environ[key]).is_dir()


def test_worker_clean_segments():
    worker = load_worker("whisperx")
    raw = [
        {"start": 0.0, "end": 1.0, "text": " 안녕 2024 ", "words": [
            {"word": "안녕", "start": 0.0, "end": 0.5, "score": 0.9},
            {"word": "2024"},  # 정렬 실패 → 시간 없음
            {"word": "  "},  # 빈 단어는 뺀다
        ]},
        {"start": 1.0, "end": float("nan"), "text": "", "words": []},  # 빈 구간은 뺀다
        {"start": 2.0, "end": 3.0, "text": "끝", "words": [{"word": "끝", "start": 2.0, "end": float("inf")}]},
    ]
    cleaned = worker.clean_segments(raw)
    assert cleaned[0]["text"] == "안녕 2024"
    assert cleaned[0]["words"] == [
        {"word": "안녕", "start": 0.0, "end": 0.5, "score": 0.9},
        {"word": "2024", "start": None, "end": None, "score": None},
    ]
    assert len(cleaned) == 2
    assert cleaned[1]["words"][0]["end"] is None  # 무한대 → 없음
    json.dumps(cleaned, allow_nan=False)  # 올바른 JSON 으로 저장 가능


def test_worker_reports_bad_usage():
    result = subprocess.run([sys.executable, "-I", "-X", "utf8", str(WORKER_PATH)], capture_output=True, text=True, encoding="utf-8")
    assert result.returncode == 2
    assert json.loads(result.stdout.strip())["event"] == "error"


def test_worker_reports_errors_as_events(tmp_path):
    """AI 라이브러리가 없는 환경에서 실행 → 멈추지 않고 오류를 진행 상황 통로로 알린다"""
    request = tmp_path / "request.json"
    request.write_text(json.dumps({
        "audio": str(tmp_path / "a.wav"), "output": str(tmp_path / "out.json"),
        "model": "tiny", "models_dir": str(tmp_path / "models"),
    }), encoding="utf-8")
    result = subprocess.run(
        [sys.executable, "-I", "-X", "utf8", str(WORKER_PATH), str(request)],
        capture_output=True, text=True, encoding="utf-8",
    )
    assert result.returncode == 1
    events = [json.loads(line) for line in result.stdout.splitlines()]
    assert events[-1]["event"] == "error"
    assert "Traceback" in result.stderr  # 자세한 내용은 표준 오류(기록)로
    assert "Traceback" not in result.stdout  # 진행 상황 통로는 깨끗하게


def test_worker_uses_downloaded_model_without_asking_internet(capsys):
    """받아 둔 모델이 있으면 인터넷에 묻지 않는다 (cached=True 로 한 번만 부름)"""
    worker = load_worker("whisperx")
    calls = []
    assert worker.load_cached_first(lambda cached: calls.append(cached) or "model") == "model"
    assert calls == [True]
    assert "download_model" not in capsys.readouterr().out


def test_worker_downloads_when_model_missing(capsys):
    worker = load_worker("whisperx")
    calls = []

    def load(cached):
        calls.append(cached)
        if cached:
            raise OSError("not in cache")
        return "model"

    assert worker.load_cached_first(load) == "model"
    assert calls == [True, False]
    events = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert {"event": "stage", "stage": "download_model"} in events


class FakeVad:
    """WhisperX 음성 구간 감지(pyannote)를 흉내: 말소리 구간을 30초 이하 묶음으로"""

    def __init__(self):
        self.calls = []

    @staticmethod
    def preprocess_audio(audio):
        return ("waveform", len(audio))

    def __call__(self, data):
        self.calls.append(("detect", data["sample_rate"]))
        return "found"

    def merge_chunks(self, found, chunk_size, onset, offset):
        self.calls.append(("merge", found, chunk_size, onset, offset))
        return [{"start": 0.0, "end": 9.0, "segments": [(0.0, 2.0), (3.0, 9.0)]},
                {"start": 20.0, "end": 25.0, "segments": [(20.0, 25.0)]}]


def test_worker_finds_speech_chunks_like_whisperx():
    """WhisperX 와 같은 방법(같은 설정값)으로 말소리 묶음을 만든다"""
    worker = load_worker("whisperx")

    class FakeModel:
        vad_model = FakeVad()
        _vad_params = {"vad_onset": 0.5, "vad_offset": 0.363}

    model = FakeModel()
    chunks, curve = worker.find_speech_chunks(model, [0.0] * 16000)
    assert curve is None  # 점수 모양이 아니면 말소리 확률 없이 계속한다
    assert [c["start"] for c in chunks] == [0.0, 20.0]
    assert model.vad_model.calls == [("detect", 16000), ("merge", "found", 30, 0.5, 0.363)]
    assert worker.clean_turns(worker.speech_turns(chunks)) == [[0.0, 2.0], [3.0, 9.0], [20.0, 25.0]]


def test_worker_speech_turns_of_no_chunks():
    worker = load_worker("whisperx")
    assert worker.speech_turns([]) == []
    assert worker.speech_turns([{"start": 0.0, "end": 1.0}]) == []


class FakeBatched:
    """faster-whisper 의 BatchedInferencePipeline 흉내 — 넘겨받은 설정을 기록한다"""

    calls: list = []

    def __init__(self, model):
        self.model = model

    def transcribe(self, audio, **options):
        from types import SimpleNamespace as NS

        FakeBatched.calls.append(options)
        segments = [
            NS(start=c["start"] + 0.5, end=c["end"] - 0.5, text=f" 말 {c['start']:g}",
               words=[NS(word=" 말", start=c["start"] + 0.5, end=c["start"] + 1.0, probability=0.9)])
            for c in options["clip_timestamps"]
        ]
        return iter(segments), NS(language=options["language"] or "ko")


def test_worker_transcribes_chunks_with_timestamps(monkeypatch):
    """Whisper 가 문장마다 시간을 표시하게 하고(시간 표시 켬), 단어 시간도 받는다.
    묶음은 batch_size 개씩 나눠 넘기고, 처음 감지한 언어를 계속 쓴다."""
    import types

    worker = load_worker("whisperx")
    FakeBatched.calls = []
    monkeypatch.setitem(sys.modules, "faster_whisper", types.SimpleNamespace(BatchedInferencePipeline=FakeBatched))

    class FakeModel:
        model = "whisper"

    chunks = [{"start": float(t), "end": float(t) + 5} for t in (0, 10, 20)] + [{"start": 40.0, "end": 40.0}]
    progress = []
    segments, language = worker.transcribe_chunks(FakeModel(), "audio", chunks, None, 2, on_progress=progress.append)

    assert language == "ko"
    assert [c["language"] for c in FakeBatched.calls] == [None, "ko"]  # 두 번째부터 감지한 언어
    assert [len(c["clip_timestamps"]) for c in FakeBatched.calls] == [2, 1]  # 길이 0 인 묶음은 뺌
    assert all(c["without_timestamps"] is False and c["word_timestamps"] is True for c in FakeBatched.calls)
    assert progress[-1] == 100.0 and progress == sorted(progress)
    assert segments[0] == {"start": 0.5, "end": 4.5, "text": " 말 0",
                           "words": [{"word": " 말", "start": 0.5, "end": 1.0, "score": 0.9}]}
    assert [s["start"] for s in segments] == [0.5, 10.5, 20.5]


def test_worker_transcribes_nothing_without_speech(monkeypatch):
    import types

    worker = load_worker("whisperx")
    FakeBatched.calls = []
    monkeypatch.setitem(sys.modules, "faster_whisper", types.SimpleNamespace(BatchedInferencePipeline=FakeBatched))
    assert worker.transcribe_chunks(object(), "audio", [], "ko", 8) == ([], "ko")
    assert FakeBatched.calls == []


def test_worker_clean_turns_sorts_and_merges():
    worker = load_worker("whisperx")
    raw = [(5.0, 6.0), (0.0, 1.0), (0.5, 2.0), (7.0, 7.0), (float("nan"), 3.0)]
    assert worker.clean_turns(raw) == [[0.0, 2.0], [5.0, 6.0]]


def test_transcript_keeps_speech_and_shifts_it():
    from clipcaption.engine.transcript import Transcript

    data = {"language": "ko", "segments": [], "speech": [[0.5, 1.5]], "aligned": True}
    transcript = Transcript.from_worker_output(data)
    assert transcript.speech == [(0.5, 1.5)]
    assert transcript.shifted(10).speech == [(10.5, 11.5)]


def test_transcript_removes_broken_characters():
    """Whisper 가 한 글자를 다 내지 못하고 끊으면 '�' 가 남는다 → 자막에 넣지 않는다"""
    from clipcaption.engine.transcript import Transcript, clean_text

    assert clean_text("뭐뭐뭐�") == "뭐뭐뭐"
    assert clean_text("줄\n바꿈\x00") == "줄\n바꿈"
    data = {"language": "ko", "segments": [
        {"start": 0.0, "end": 1.0, "text": "뭐뭐�", "words": [{"word": "뭐뭐�", "start": 0.0, "end": 1.0}]},
    ]}
    seg = Transcript.from_worker_output(data).segments[0]
    assert seg.text == "뭐뭐" and seg.words[0].text == "뭐뭐"


# ── 3-2단계: 고급 옵션 (음성 감지 민감도, 인식 힌트). 정확도는 늘 가장 정확한 설정 ──


def test_recognition_options_reach_worker_request():
    from clipcaption.engine.options import RecognitionOptions

    assert tr.recognition_job(RecognitionOptions()) == {"vad_onset": 0.5, "vad_offset": 0.363, "initial_prompt": None,
                                                        "diarize": False}
    job = tr.recognition_job(RecognitionOptions(speech_sensitivity="high", hint="공포 게임", diarize=True))
    assert job == {"vad_onset": 0.35, "vad_offset": 0.25, "initial_prompt": "공포 게임", "diarize": True}


def test_worker_reads_recognition_settings():
    worker = load_worker("whisperx")
    # 값이 없으면 2단계부터 쓰던 기본값
    assert worker.asr_settings({}) == {"vad_options": {"vad_onset": 0.5, "vad_offset": 0.363}, "initial_prompt": None}
    settings = worker.asr_settings({"vad_onset": 0.35, "vad_offset": 0.25, "initial_prompt": " 힌트 "})
    assert settings == {"vad_options": {"vad_onset": 0.35, "vad_offset": 0.25}, "initial_prompt": "힌트"}


def test_worker_always_uses_most_accurate_setting_and_passes_hint(monkeypatch):
    """정확도/속도는 고를 수 없다: Whisper 는 늘 후보 5개를 비교한다 (2026-12-09 사용자 결정)"""
    import types

    worker = load_worker("whisperx")
    FakeBatched.calls = []
    monkeypatch.setitem(sys.modules, "faster_whisper", types.SimpleNamespace(BatchedInferencePipeline=FakeBatched))

    class FakeModel:
        model = "whisper"

    chunks = [{"start": 0.0, "end": 5.0}]
    assert worker.BEAM_SIZE == 5
    worker.transcribe_chunks(FakeModel(), "audio", chunks, "ko", 8, initial_prompt="공포 게임")
    assert FakeBatched.calls[0]["beam_size"] == 5 and FakeBatched.calls[0]["initial_prompt"] == "공포 게임"
    FakeBatched.calls = []
    worker.transcribe_chunks(FakeModel(), "audio", chunks, "ko", 8)
    assert FakeBatched.calls[0]["beam_size"] == 5 and FakeBatched.calls[0]["initial_prompt"] is None
    # 요청에 예전 값(beam_size)이 들어 있어도 쓰지 않는다
    assert "beam_size" not in worker.asr_settings({"beam_size": 1})


@needs_ffmpeg
def test_transcribe_sends_recognition_options_and_records_them(fake_engine, tmp_path, data_dir, monkeypatch):
    from clipcaption.engine.options import RecognitionOptions

    seen = {}
    real_run_worker = tr.run_worker

    def spy(env, job, job_dir, on_event=None, secret_env=None):
        seen.update(job)
        seen["secret_env"] = secret_env
        return real_run_worker(env, job, job_dir, on_event, secret_env)

    monkeypatch.setattr(tr, "run_worker", spy)
    wav = make_tone_wav(tmp_path / "a.wav", 2.0)
    recognition = RecognitionOptions(speech_sensitivity="low", hint="게임")
    transcript = tr.transcribe(tr.TranscribeRequest(media=wav, recognition=recognition))
    assert (seen["vad_onset"], seen["vad_offset"], seen["initial_prompt"]) == (0.65, 0.5, "게임")
    assert "beam_size" not in seen  # 정확도는 고르지 않는다 (작업 프로세스가 늘 가장 정확한 설정)
    assert transcript.info["recognition"] == recognition.to_dict()  # 어떤 옵션으로 받아 적었는지 남긴다


# ── 4단계: 컴퓨터에 맞는 실행 방식 (engine/accel.py), 영어 번역 ──


def spy_on_worker(monkeypatch) -> dict:
    """작업 프로세스에 넘기는 요청을 기록한다 (가짜 작업 프로세스는 그대로 돈다)"""
    seen = {}
    real_run_worker = tr.run_worker

    def spy(env, job, job_dir, on_event=None, secret_env=None):
        seen.update(job)
        seen["secret_env"] = secret_env
        return real_run_worker(env, job, job_dir, on_event, secret_env)

    monkeypatch.setattr(tr, "run_worker", spy)
    return seen


@needs_ffmpeg
def test_transcribe_sends_computer_plan_to_worker(fake_engine, tmp_path, monkeypatch):
    plan = accel.mac_plan("Apple M5")
    monkeypatch.setattr(tr.accel, "current_plan", lambda: plan)
    seen = spy_on_worker(monkeypatch)
    events = []
    transcript = tr.transcribe(tr.TranscribeRequest(media=make_tone_wav(tmp_path / "a.wav", 2.0)), events.append)
    assert (seen["device"], seen["compute_type"], seen["vad_device"], seen["align_device"]) == ("mps", "float32", "mps", "cpu")
    assert seen["task"] == "transcribe"
    # 맨 먼저 실행 방식을 알린다 (CPU 면 '느릴 수 있음' 안내 — SPEC.md 3장)
    assert events[0] == {"event": "plan", "key": "mac-mps", "label": "그래픽카드 가속 (Apple M5)", "accelerated": True,
                         "note": ""}
    assert transcript.info["plan"]["key"] == "mac-mps" and transcript.info["device"] == "mps"


@needs_ffmpeg
def test_device_option_forces_plan_for_development(fake_engine, tmp_path, monkeypatch):
    monkeypatch.setattr(tr.accel, "current_plan", lambda: accel.mac_plan("Apple M5"))
    seen = spy_on_worker(monkeypatch)
    tr.transcribe(tr.TranscribeRequest(media=make_tone_wav(tmp_path / "a.wav", 1.0), device="cpu"))
    assert seen["device"] == "cpu" and seen["compute_type"] == "float32"


@needs_ffmpeg
def test_nvidia_plan_without_gpu_parts_installed_uses_cpu(fake_engine, tmp_path, monkeypatch):
    """그래픽카드용 부품(CUDA용 torch)을 받지 않은 환경이면 CPU 로 하고 이유를 알린다"""
    gpu = accel.Gpu(vendor="nvidia", name="RTX 4070", memory_mb=12282, driver="572.16", compute=8.9, index=0)
    plan = accel.choose_plan(accel.Hardware(os="windows", arch="x86_64", gpus=(gpu,)))
    monkeypatch.setattr(tr.accel, "current_plan", lambda: plan)
    assert fake_engine.installed_extra() is None
    seen = spy_on_worker(monkeypatch)
    events = []
    tr.transcribe(tr.TranscribeRequest(media=make_tone_wav(tmp_path / "a.wav", 1.0)), events.append)
    assert seen["device"] == "cpu"
    assert events[0]["key"] == "cpu" and "다시 설치" in events[0]["note"]
    # 그래픽카드용으로 설치했으면 그대로 그래픽카드
    marker = fake_engine.env_dir / envs.INSTALLED_MARKER
    marker.write_text(json.dumps({"lock_hash": fake_engine.lock_hash(), "extra": "cuda"}))
    tr.transcribe(tr.TranscribeRequest(media=make_tone_wav(tmp_path / "b.wav", 1.0)))
    assert seen["device"] == "cuda" and seen["compute_type"] == "float16" and seen["batch_size"] == 16


def test_unsupported_computer_is_friendly(fake_engine, tmp_path, monkeypatch):
    def intel_mac():
        raise accel.UnsupportedComputer("지원하지 않는 기기입니다.")

    monkeypatch.setattr(tr.accel, "current_plan", intel_mac)
    with pytest.raises(tr.TranscribeError, match="지원하지 않는 기기"):
        tr.transcribe(tr.TranscribeRequest(media=tmp_path / "a.wav"))


@needs_ffmpeg
def test_translate_request(fake_engine, tmp_path, monkeypatch):
    """영어 번역 자막: 작업 프로세스에 translate 를 넘기고, 결과는 영어 글자 + 문장 시간 (SPEC.md 4.1 번역)"""
    from clipcaption.engine.cues import build_cues

    seen = spy_on_worker(monkeypatch)
    media = make_tone_wav(tmp_path / "a.wav", 3.0)
    transcript = tr.transcribe(tr.TranscribeRequest(media=media, language="ko", translate=True))
    assert seen["task"] == "translate" and seen["language"] == "ko"
    assert transcript.translated and transcript.language == "en"
    assert transcript.info["source_language"] == "ko" and not transcript.aligned
    cues = build_cues(transcript)
    assert [c.text for c in cues] == ["Hello everyone"]
    assert cues[0].start == pytest.approx(0.2) and cues[0].end == pytest.approx(2.8, abs=0.05)


def test_transcript_keeps_translation_info_when_saved():
    from clipcaption.engine.transcript import Transcript

    data = {"task": "translate", "language": "en", "source_language": "ko", "segments": [],
            "devices": {"transcribe": "mps"}, "fallbacks": [{"stage": "align"}]}
    transcript = Transcript.from_worker_output(data)
    assert transcript.translated and transcript.info["source_language"] == "ko"
    again = Transcript.from_dict(json.loads(json.dumps(transcript.to_dict())))
    assert again.translated and again.info["devices"] == {"transcribe": "mps"}
    assert not Transcript.from_worker_output({"language": "ko", "segments": []}).translated


# ── 작업 프로세스: 장치 고르기와 그래픽카드 실패 시 CPU 로 다시 하기 ──


def worker_events(capsys) -> list[dict]:
    return [json.loads(line) for line in capsys.readouterr().out.splitlines() if line.startswith("{")]


def test_worker_cpu_is_always_full_precision():
    worker = load_worker("whisperx")
    devices = worker.pick_devices({"device": "cpu", "compute_type": "int8"})
    assert (devices.asr, devices.compute_type, devices.vad, devices.align) == ("cpu", "float32", "cpu", "cpu")
    assert worker.pick_compute_type("mps") == "float32"  # Mac 그래픽카드도 float32 (CPU 와 결과가 같음)


def test_worker_uses_requested_devices(monkeypatch):
    worker = load_worker("whisperx")
    monkeypatch.setattr(worker, "device_problem", lambda device, asr=False: None)
    devices = worker.pick_devices({"device": "mps", "vad_device": "mps", "align_device": "cpu", "batch_size": 8})
    assert (devices.asr, devices.compute_type, devices.vad, devices.align) == ("mps", "float32", "mps", "cpu")
    assert devices.fallbacks == [] and devices.batch_size == 8
    # 장치만 주면 말소리 찾기는 같은 장치, Mac 그래픽카드의 단어 정렬은 CPU
    devices = worker.pick_devices({"device": "mps"})
    assert (devices.vad, devices.align) == ("mps", "cpu")


def test_worker_falls_back_to_cpu_when_gpu_is_missing(monkeypatch, capsys):
    """그래픽카드를 쓸 수 없으면(드라이버 문제 등) 미리 CPU 로 바꾸고 알린다 — 자막은 그대로 만든다"""
    worker = load_worker("whisperx")
    monkeypatch.setattr(worker, "device_problem", lambda device, asr=False: None if device == "cpu" else "그래픽카드 없음")
    monkeypatch.setattr(worker, "add_cuda_library_dirs", lambda: None)
    devices = worker.pick_devices({"device": "cuda", "compute_type": "float16", "vad_device": "cuda",
                                   "align_device": "cuda", "batch_size": 16})
    assert (devices.asr, devices.compute_type, devices.vad, devices.align) == ("cpu", "float32", "cpu", "cpu")
    assert devices.batch_size == 8
    events = worker_events(capsys)
    assert [(e["code"], e["stage"], e["device"]) for e in events] == [
        ("gpu_fallback", "load_model", "cuda"), ("gpu_fallback", "align", "cuda")]
    assert [f["stage"] for f in devices.fallbacks] == ["load_model", "align"]


def test_worker_retries_recognition_on_cpu_when_gpu_fails(monkeypatch, capsys):
    """그래픽카드에서 받아 적다가 실패하면(메모리 부족 등) CPU 로 처음부터 다시 한다"""
    worker = load_worker("whisperx")
    loaded = []

    def load(whisperx, request, devices, settings, language):
        loaded.append((devices.asr, devices.vad))
        return "model"

    def transcribe(model, audio, chunks, language, batch_size, on_progress=None, initial_prompt=None, task="transcribe"):
        if loaded[-1][0] == "cuda":
            raise RuntimeError("CUDA out of memory")
        return [{"start": 0.0, "end": 1.0, "text": "말", "words": []}], "ko"

    monkeypatch.setattr(worker, "load_asr_model", load)
    monkeypatch.setattr(worker, "find_speech_chunks",
                        lambda model, audio: ([{"start": 0.0, "end": 1.0, "segments": []}], None))
    monkeypatch.setattr(worker, "transcribe_chunks", transcribe)
    monkeypatch.setattr(worker, "release_gpu_memory", lambda: None)
    devices = worker.Devices(asr="cuda", compute_type="float16", vad="cuda", align="cuda", batch_size=16)
    settings = worker.asr_settings({})
    chunks, segments, language, curve = worker.recognize(None, {}, devices, settings, "audio", None, "transcribe")
    assert loaded == [("cuda", "cuda"), ("cpu", "cpu")]
    assert segments[0]["text"] == "말" and language == "ko"
    assert devices.align == "cuda"  # 단어 정렬은 따로 해 본다
    warning = [e for e in worker_events(capsys) if e["event"] == "warning"]
    assert warning[0]["stage"] == "transcribe" and "out of memory" in warning[0]["message"]


def test_worker_recognition_error_on_cpu_is_not_hidden(monkeypatch):
    worker = load_worker("whisperx")
    monkeypatch.setattr(worker, "load_asr_model", lambda *a: (_ for _ in ()).throw(OSError("모델 파일 망가짐")))
    monkeypatch.setattr(worker, "release_gpu_memory", lambda: None)
    with pytest.raises(OSError, match="망가짐"):
        worker.recognize(None, {}, worker.Devices(), worker.asr_settings({}), "audio", None, "transcribe")


class FakeWhisperX:
    """whisperx 의 단어 정렬 부분 흉내 — 그래픽카드(cuda)에서는 실패한다"""

    def __init__(self):
        self.devices = []

    def load_align_model(self, language_code, device, model_cache_only):
        self.devices.append(device)
        return "align-model", {"language": language_code}

    def align(self, segments, model, metadata, audio, device, return_char_alignments, progress_callback):
        if device.startswith("cuda"):
            raise RuntimeError("CUDA error: no kernel image")
        return {"segments": [{**s, "words": [{"word": s["text"], "start": s["start"], "end": s["end"]}]}
                             for s in segments]}


def test_worker_retries_alignment_on_cpu_when_gpu_fails(monkeypatch, capsys):
    worker = load_worker("whisperx")
    monkeypatch.setattr(worker, "release_gpu_memory", lambda: None)
    fake = FakeWhisperX()
    devices = worker.Devices(asr="cuda", vad="cuda", align="cuda", index=1)
    segments = [{"start": 0.0, "end": 1.0, "text": "안녕", "words": []}]
    aligned, ok, error = worker.align_segments(fake, segments, "audio", "ko", devices)
    assert ok and error is None and aligned[0]["words"][0]["word"] == "안녕"
    assert fake.devices == ["cuda:1", "cpu"]  # 고른 그래픽카드 번호로 → CPU 로 다시
    assert devices.align == "cpu" and devices.asr == "cuda"
    assert [e["stage"] for e in worker_events(capsys) if e["event"] == "warning"] == ["align"]


def test_worker_translate_asks_whisper_for_english(monkeypatch):
    """영어 번역: Whisper 에 translate 를 넘기고, 단어 시간은 쓰지 않으므로 만들지 않는다"""
    import types

    worker = load_worker("whisperx")
    FakeBatched.calls = []
    monkeypatch.setitem(sys.modules, "faster_whisper", types.SimpleNamespace(BatchedInferencePipeline=FakeBatched))

    class FakeModel:
        model = "whisper"

    worker.transcribe_chunks(FakeModel(), "audio", [{"start": 0.0, "end": 5.0}], "ko", 8, task="translate")
    assert FakeBatched.calls[0]["task"] == "translate" and FakeBatched.calls[0]["word_timestamps"] is False
    FakeBatched.calls = []
    worker.transcribe_chunks(FakeModel(), "audio", [{"start": 0.0, "end": 5.0}], "ko", 8)
    assert FakeBatched.calls[0]["task"] == "transcribe" and FakeBatched.calls[0]["word_timestamps"] is True


@pytest.mark.parametrize("source, aligned", [("ko", False), ("en", True)])
def test_worker_run_translation(monkeypatch, tmp_path, capsys, source, aligned):
    """번역 결과는 영어 + 문장 시간만. 원래 말이 영어면 번역할 것이 없으므로 보통처럼 단어 정렬을 한다."""
    import importlib.metadata
    import types

    worker = load_worker("whisperx")
    monkeypatch.setitem(sys.modules, "whisperx", types.SimpleNamespace())
    monkeypatch.setattr(importlib.metadata, "version", lambda name: "0")
    monkeypatch.setattr(worker, "prepare_environment", lambda models_dir: None)
    monkeypatch.setattr(worker, "read_wav", lambda path: "audio")
    monkeypatch.setattr(worker, "download_asr_model", lambda model: None)
    segments = [{"start": 1.0, "end": 2.0, "text": "Hello", "words": [{"word": "Hello", "start": 1.0, "end": 2.0}]}]
    monkeypatch.setattr(worker, "recognize", lambda *a, **k: ([{"start": 0.0, "end": 3.0, "segments": [(1.0, 2.0)]}],
                                                              segments, source, None))
    monkeypatch.setattr(worker, "has_align_model", lambda language: True)
    monkeypatch.setattr(worker, "align_segments", lambda whisperx, segs, audio, language, devices, *a: (segs, True, None))
    monkeypatch.setattr(worker, "relisten", lambda *a: pytest.fail("번역에서는 다시 듣지 않는다"))
    out = tmp_path / "out.json"
    worker.run({"audio": "a.wav", "output": str(out), "model": "large-v3", "models_dir": str(tmp_path),
                "language": source, "task": "translate", "device": "cpu"})
    result = json.loads(out.read_text(encoding="utf-8"))
    assert result["task"] == "translate" and result["language"] == "en" and result["source_language"] == source
    assert result["aligned"] is aligned
    assert bool(result["segments"][0]["words"]) is aligned  # 번역이면 단어 시간 없이 문장 시간만
    assert result["align_error"] == (None if aligned else "translated")
    assert result["devices"] == {"transcribe": "cpu", "detect_speech": "cpu", "align": "cpu", "compute_type": "float32"}


def test_worker_model_download_problem_is_not_blamed_on_gpu(monkeypatch, tmp_path, capsys):
    """모델을 받지 못하면(인터넷 끊김 등) 그래픽카드 탓으로 CPU 로 다시 하지 않고 바로 오류를 알린다"""
    import types

    worker = load_worker("whisperx")
    monkeypatch.setitem(sys.modules, "whisperx", types.SimpleNamespace())
    monkeypatch.setattr(worker, "prepare_environment", lambda models_dir: None)
    monkeypatch.setattr(worker, "pick_devices", lambda request: worker.Devices(asr="mps", vad="mps"))

    def no_internet(model):
        raise OSError("인터넷 연결 없음")

    monkeypatch.setattr(worker, "download_asr_model", no_internet)
    monkeypatch.setattr(worker, "recognize", lambda *a: pytest.fail("모델이 없는데 받아 적기를 시작함"))
    with pytest.raises(OSError, match="인터넷"):
        worker.run({"audio": "a.wav", "output": str(tmp_path / "out.json"), "model": "large-v3",
                    "models_dir": str(tmp_path), "device": "mps"})
    assert not [e for e in worker_events(capsys) if e["event"] == "warning"]


def test_worker_download_asr_model_uses_cache_first(monkeypatch, capsys):
    """이미 받아 둔 모델이면 인터넷에 묻지 않는다. 없을 때만 받는다 (받는 중이라고 알림)"""
    import types

    worker = load_worker("whisperx")
    calls = []

    def download_model(name, local_files_only=False):
        calls.append(local_files_only)
        if local_files_only and cached is False:
            raise FileNotFoundError("없음")
        return "/models/large-v3"

    fake = types.SimpleNamespace(download_model=download_model)
    monkeypatch.setitem(sys.modules, "faster_whisper", types.SimpleNamespace(utils=fake))
    monkeypatch.setitem(sys.modules, "faster_whisper.utils", fake)
    cached = True
    worker.download_asr_model("large-v3")
    assert calls == [True]
    cached = False
    calls.clear()
    worker.download_asr_model("large-v3")
    assert calls == [True, False]
    assert [e["stage"] for e in worker_events(capsys) if e["event"] == "stage"] == ["download_model"]



# ── 5단계: 다시 듣기, 말소리 확률, 화자 구분 (작업 프로세스) ──


def test_worker_relisten_regions_are_speech_without_words():
    """다시 들을 곳 = 말소리 구간에서 받아 적은 단어(앞뒤 0.25초)가 덮지 않는 부분"""
    worker = load_worker("whisperx")
    segments = [{"text": "가자 가자", "words": [{"word": "가자", "start": 1.0, "end": 1.4, "score": 0.9},
                                              {"word": "가자", "start": 1.5, "end": 1.9, "score": 0.9}]}]
    speech = [[0.0, 3.0], [5.0, 5.2], [8.0, 9.0]]
    # 0~0.75 빈 곳, 2.15~3.0 빈 곳, 5.0~5.2 는 너무 짧음(0.3초 미만), 8~9 전체
    assert worker.relisten_regions(segments, speech) == [(0.0, 0.75), (2.15, 3.0), (8.0, 9.0)]
    assert worker.relisten_regions([], []) == []


def test_worker_relisten_regions_include_suspect_segments():
    """시간이 의심스러운 문장(정렬 실패로 단어가 몰림)의 단어는 받아 적은 것으로 치지 않는다 → 그 자리도 다시 듣는다"""
    worker = load_worker("whisperx")
    suspect = {"text": "아 그래?", "words": [{"word": "아", "start": 1.30, "end": 1.32, "score": 0.02},
                                            {"word": "그래?", "start": 1.32, "end": 1.40, "score": 0.03}]}
    assert worker.is_suspect(suspect)
    assert worker.relisten_regions([suspect], [[1.0, 2.0]]) == [(1.0, 2.0)]


def test_worker_relisten_regions_join_close_gaps():
    worker = load_worker("whisperx")
    # 0~1 과 1.2~2 사이(0.2초)에 받아 적은 말이 없으면 한 번에 듣는다
    assert worker.relisten_regions([], [[0.0, 1.0], [1.2, 2.0]]) == [(0.0, 2.0)]
    word = {"text": "응", "words": [{"word": "응", "start": 1.05, "end": 1.1, "score": 0.9}]}
    # 사이에 받아 적은 말이 있으면 따로
    assert worker.relisten_regions([word], [[0.0, 1.0], [1.2, 2.0]]) == [(0.0, 0.8), (1.35, 2.0)]


def test_worker_relisten_does_not_use_the_hint(monkeypatch):
    """인식 힌트는 다시 듣기에 쓰지 않는다 — 짧은 조각에서 Whisper 가 게임 소리뿐인 곳에 힌트 문장을 그대로 적어 냄
    (5단계 최종 검토). 음성 감지 민감도는 그대로, 처음 받아 적기의 설정도 그대로."""
    worker = load_worker("whisperx")
    seen = {}

    def recognize(whisperx, request, devices, settings, audio, language, task, regions=None):
        seen.update(prompt=settings["initial_prompt"], onset=settings["vad_options"]["vad_onset"], regions=regions)
        return [], [], language, None

    monkeypatch.setattr(worker, "recognize", recognize)
    settings = worker.asr_settings({"initial_prompt": "흡입 반사, 님들아", "vad_onset": 0.6})
    segments = [{"start": 1.0, "end": 1.5, "text": "가", "words": [{"word": "가", "start": 1.0, "end": 1.5, "score": 0.9}]}]
    assert worker.relisten(None, {}, None, settings, [0.0] * 16000 * 10, "ko", segments, [(0.5, 5.0)], None) == []
    assert seen["regions"] and seen["prompt"] is None and seen["onset"] == 0.6
    assert settings["initial_prompt"] == "흡입 반사, 님들아"


def test_worker_align_windows_share_region_between_candidates():
    worker = load_worker("whisperx")
    regions = [(10.0, 12.0), (30.0, 45.0)]
    candidates = [{"start": 10.1, "end": 10.9}, {"start": 11.2, "end": 11.8},  # 짧은 구간의 두 후보
                  {"start": 38.0, "end": 39.0}]  # 긴 구간: 표시한 시간 앞뒤 1초 안
    windows = worker.align_windows(candidates, regions, duration=60.0)
    assert windows[0] == (9.8, 11.05) and windows[1] == (11.05, 12.2)
    assert windows[2] == (37.0, 40.0)


def test_worker_clean_segments_keeps_speech_prob_and_candidates():
    worker = load_worker("whisperx")
    raw = [{"start": 1.0, "end": 2.0, "text": "와우", "vad": 0.8, "relisten": True, "avg_logprob": -0.3,
            "no_speech_prob": 0.1, "compression_ratio": 1.2,
            "words": [{"word": "와우", "start": 1.0, "end": 1.5, "score": 0.7, "vad": 0.8}]}]
    cleaned = worker.clean_segments(raw)[0]
    assert cleaned["vad"] == 0.8 and cleaned["relisten"] is True and cleaned["avg_logprob"] == -0.3
    assert cleaned["words"][0]["vad"] == 0.8
    plain = worker.clean_segments([{"start": 1.0, "end": 2.0, "text": "가", "words": []}])[0]
    assert "relisten" not in plain and "vad" not in plain and "avg_logprob" not in plain


class Boom(Exception):
    def __init__(self, status=None):
        from types import SimpleNamespace as NS

        super().__init__("boom")
        self.response = NS(status_code=status) if status else None


def test_worker_diarize_problem_reasons():
    worker = load_worker("whisperx")
    assert worker.diarize_problem(Boom(), None) == "token"
    assert worker.diarize_problem(Boom(401), "hf_x") == "token"
    assert worker.diarize_problem(Boom(403), "hf_x") == "terms"
    gated = type("GatedRepoError", (Exception,), {})
    assert worker.diarize_problem(gated("gated"), "hf_x") == "terms"
    assert worker.diarize_problem(OSError("network"), "hf_x") == "download"


def test_worker_prepare_diarization_failure_is_a_warning(monkeypatch, capsys):
    """화자 구분 모델을 받지 못하면 이유를 알리고 화자 없이 계속한다 (자막은 만든다)"""
    import types

    worker = load_worker("whisperx")

    def snapshot_download(repo, token=None, local_files_only=False):
        raise Boom(403)

    monkeypatch.setitem(sys.modules, "huggingface_hub", types.SimpleNamespace(snapshot_download=snapshot_download))
    assert worker.prepare_diarization("hf_x") is None
    warning = [e for e in worker_events(capsys) if e["event"] == "warning"]
    assert warning[0]["code"] == "diarize_unavailable" and warning[0]["reason"] == "terms"


def fake_run_setup(monkeypatch, tmp_path, diarize_result=None):
    """worker.run 을 AI 없이 돌리기 위한 가짜들. 기록: calls"""
    import importlib.metadata
    import types

    worker = load_worker("whisperx")
    calls = {}
    monkeypatch.setitem(sys.modules, "whisperx", types.SimpleNamespace())
    monkeypatch.setattr(importlib.metadata, "version", lambda name: "0")
    monkeypatch.setattr(worker, "prepare_environment", lambda models_dir: None)
    monkeypatch.setattr(worker, "read_wav", lambda path: [0.0] * 16000 * 10)
    monkeypatch.setattr(worker, "download_asr_model", lambda model: None)
    monkeypatch.setattr(worker, "release_gpu_memory", lambda: None)
    # 목소리 크기 계산은 numpy 가 필요해 (앱 환경에는 없음) 가짜 값으로: 0.01초마다 -40dB
    monkeypatch.setattr(worker, "voice_levels", lambda audio: {"start": 0.0125, "step": 0.01, "levels": "PDw8"})
    segments = [{"start": 1.0, "end": 2.0, "text": "가자", "words": [{"word": "가자", "start": 1.0, "end": 1.5, "score": 0.9}]}]
    monkeypatch.setattr(worker, "recognize", lambda *a, **k: ([{"start": 0.0, "end": 9.0, "segments": [(0.5, 2.0), (4.0, 5.0)]}],
                                                              [dict(s) for s in segments], "ko", None))
    monkeypatch.setattr(worker, "has_align_model", lambda language: True)
    monkeypatch.setattr(worker, "align_segments", lambda whisperx, segs, audio, language, devices, *a: (segs, True, None))

    def relisten(whisperx, request, devices, settings, audio, language, segs, speech, cache, curve=None):
        calls["relisten_speech"] = speech
        return [{"start": 4.1, "end": 4.6, "text": "와우", "relisten": True, "no_speech_prob": 0.1,
                 "words": [{"word": "와우", "start": 4.1, "end": 4.6, "score": 0.8}]}]

    monkeypatch.setattr(worker, "relisten", relisten)

    def prepare(token):
        calls["token"] = token
        return "/models/diarize"

    monkeypatch.setattr(worker, "prepare_diarization", prepare)
    monkeypatch.setattr(worker, "diarize", lambda path, audio, devices: diarize_result or [[0.9, 5.0, "SPEAKER_00"]])
    return worker, calls


def test_worker_run_relistens_and_diarizes(monkeypatch, tmp_path, capsys):
    worker, calls = fake_run_setup(monkeypatch, tmp_path)
    monkeypatch.setenv("HF_TOKEN", "hf_secret_for_test")
    out = tmp_path / "out.json"
    worker.run({"audio": "a.wav", "output": str(out), "model": "large-v3", "models_dir": str(tmp_path),
                "language": "ko", "device": "cpu", "diarize": True})
    import os

    assert calls["token"] == "hf_secret_for_test"
    assert "HF_TOKEN" not in os.environ  # 꺼낸 뒤 지운다 (다른 곳에 쓰이지 않게)
    assert calls["relisten_speech"] == [[0.5, 2.0], [4.0, 5.0]]
    result = json.loads(out.read_text(encoding="utf-8"))
    assert "hf_secret_for_test" not in out.read_text(encoding="utf-8")
    assert [s["text"] for s in result["segments"]] == ["가자", "와우"] and result["segments"][1]["relisten"]
    assert result["speaker_turns"] == [[0.9, 5.0, "SPEAKER_00"]]
    assert result["devices"]["diarize"] == "cpu" and result["settings"]["relisten"] is True
    info = [e for e in worker_events(capsys) if e["event"] == "info"][0]
    assert info["relistened"] == 1 and info["speakers"] == 1


def test_worker_run_without_diarize_or_relisten(monkeypatch, tmp_path):
    worker, calls = fake_run_setup(monkeypatch, tmp_path)
    monkeypatch.setattr(worker, "prepare_diarization", lambda token: pytest.fail("화자 구분을 켜지 않음"))
    monkeypatch.setattr(worker, "relisten", lambda *a: pytest.fail("다시 듣기를 끔"))
    out = tmp_path / "out.json"
    worker.run({"audio": "a.wav", "output": str(out), "model": "large-v3", "models_dir": str(tmp_path),
                "language": "ko", "device": "cpu", "relisten": False})
    result = json.loads(out.read_text(encoding="utf-8"))
    assert "speaker_turns" not in result and "diarize" not in result["devices"]
    assert result["settings"]["relisten"] is False


def test_worker_run_diarize_failure_still_makes_subtitles(monkeypatch, tmp_path, capsys):
    worker, calls = fake_run_setup(monkeypatch, tmp_path)

    def broken(path, audio, devices):
        raise RuntimeError("pyannote 문제")

    monkeypatch.setattr(worker, "diarize", broken)
    out = tmp_path / "out.json"
    worker.run({"audio": "a.wav", "output": str(out), "model": "large-v3", "models_dir": str(tmp_path),
                "language": "ko", "device": "cpu", "diarize": True})
    result = json.loads(out.read_text(encoding="utf-8"))
    assert "speaker_turns" not in result and result["segments"]
    warning = [e for e in worker_events(capsys) if e["event"] == "warning"][0]
    assert warning["code"] == "diarize_unavailable" and warning["reason"] == "failed"


def test_worker_run_returns_voice_levels(monkeypatch, tmp_path):
    """목소리 크기(자막 시작·끝을 목소리에 맞출 때 씀)를 함께 돌려주고, 앱이 인식 결과에 넣는다"""
    worker, _calls = fake_run_setup(monkeypatch, tmp_path)
    out = tmp_path / "out.json"
    worker.run({"audio": "a.wav", "output": str(out), "model": "large-v3", "models_dir": str(tmp_path),
                "language": "ko", "device": "cpu", "relisten": False})
    result = json.loads(out.read_text(encoding="utf-8"))
    assert result["voice"] == {"start": 0.0125, "step": 0.01, "levels": "PDw8"}
    transcript = Transcript.from_worker_output(result)
    assert transcript.voice.levels == "PDw8" and transcript.shifted(5.0).voice.start == 5.0125


def test_worker_run_without_voice_levels_still_makes_subtitles(monkeypatch, tmp_path, capsys):
    worker, _calls = fake_run_setup(monkeypatch, tmp_path)

    def broken(audio):
        raise MemoryError("메모리 부족")

    monkeypatch.setattr(worker, "voice_levels", broken)
    out = tmp_path / "out.json"
    worker.run({"audio": "a.wav", "output": str(out), "model": "large-v3", "models_dir": str(tmp_path),
                "language": "ko", "device": "cpu", "relisten": False})
    result = json.loads(out.read_text(encoding="utf-8"))
    assert result["voice"] is None and result["segments"]
    assert Transcript.from_worker_output(result).voice is None
    warning = [e for e in worker_events(capsys) if e["event"] == "warning"][0]
    assert warning["code"] == "voice_unavailable"


def test_worker_diarize_device(monkeypatch):
    worker = load_worker("whisperx")
    monkeypatch.setattr(worker, "device_problem", lambda device, asr=False: None)
    assert worker.pick_devices({"device": "mps"}).diarize == "cpu"
    assert worker.pick_devices({"device": "mps", "diarize_device": "mps"}).diarize == "mps"
    monkeypatch.setattr(worker, "add_cuda_library_dirs", lambda: None)
    assert worker.pick_devices({"device": "cuda"}).diarize == "cuda"


@needs_ffmpeg
def test_transcribe_sends_relisten_and_diarize(fake_engine, tmp_path, monkeypatch):
    from clipcaption.engine import hf_token
    from clipcaption.engine.options import RecognitionOptions

    seen = spy_on_worker(monkeypatch)
    wav = make_tone_wav(tmp_path / "a.wav", 1.0)
    tr.transcribe(tr.TranscribeRequest(media=wav))
    assert seen["relisten"] is True and seen["diarize"] is False and seen["secret_env"] is None
    # 화자 구분을 켰지만 토큰이 없으면 토큰 없이 (받아 둔 모델이 있으면 된다)
    tr.transcribe(tr.TranscribeRequest(media=wav, recognition=RecognitionOptions(diarize=True)))
    assert seen["diarize"] is True and seen["secret_env"] is None
    hf_token.save_token("hf_" + "x" * 34)
    tr.transcribe(tr.TranscribeRequest(media=wav, recognition=RecognitionOptions(diarize=True), relisten=False))
    assert seen["secret_env"] == {"HF_TOKEN": "hf_" + "x" * 34} and seen["relisten"] is False


SPEECH_PROB_CHECK = textwrap.dedent(
    """
    import importlib.util, json, sys
    import numpy as np
    spec = importlib.util.spec_from_file_location("w", sys.argv[1])
    w = importlib.util.module_from_spec(spec)
    sys.modules["w"] = w
    spec.loader.exec_module(w)

    class Window:
        start, duration, step = 0.0, 0.02, 0.02

    class Found:  # pyannote 의 프레임별 점수 모양
        sliding_window = Window()
        data = np.array([[0.0]] * 50 + [[0.9]] * 50 + [[0.05]] * 50, dtype=np.float32)  # 0~1초 조용, 1~2초 말, 2~3초 효과음

    curve = w.speech_curve(Found())
    segments = [{"start": 1.2, "end": 1.6, "words": [{"start": 1.2, "end": 1.3}, {"start": None, "end": None}]},
                {"start": 2.3, "end": 2.8, "words": [{"start": 2.3, "end": 2.8}]}]
    w.add_speech_probs(segments, curve)
    print(json.dumps({"curve_none": w.speech_curve("다른 모양") is None, "segments": segments,
                      "short": w.max_speech_prob(curve, 1.5, 1.5)}))
    """
)


@pytest.mark.skipif(not envs.WHISPERX.is_installed(), reason="WhisperX 환경이 설치되지 않음 (numpy 필요)")
def test_worker_speech_probability_per_word(tmp_path):
    """단어·문장마다 '말소리일 확률'(음성 구간 감지의 프레임 점수 중 가장 큰 값)을 적는다 — 엔진 환경에서 실행"""
    script = tmp_path / "check.py"
    script.write_text(SPEECH_PROB_CHECK, encoding="utf-8")
    result = subprocess.run([str(envs.WHISPERX.python), "-I", "-X", "utf8", str(script), str(WORKER_PATH)],
                            capture_output=True, text=True, encoding="utf-8", check=True)
    data = json.loads(result.stdout)
    assert data["curve_none"] is True
    speech, effect = data["segments"]
    assert speech["vad"] == pytest.approx(0.9) and speech["words"][0]["vad"] == pytest.approx(0.9)
    assert speech["words"][1]["vad"] is None  # 시간이 없는 단어
    assert effect["vad"] == pytest.approx(0.05)
    assert data["short"] == pytest.approx(0.9)


def test_worker_split_long_regions_at_quietest_point():
    """긴 다시 듣기 구간은 말소리일 확률이 가장 낮은 곳에서 나눠 8초 이하로"""
    worker = load_worker("whisperx")
    times = [k * 0.5 for k in range(41)]  # 0~20초
    probs = [0.9] * 41
    probs[14] = 0.1  # 7초가 가장 조용함
    probs[30] = 0.2  # 15초
    pieces = worker.split_long_regions([(0.0, 20.0), (30.0, 33.0)], (times, probs))
    assert pieces == [(0.0, 7.0), (7.0, 15.0), (15.0, 20.0), (30.0, 33.0)]
    assert all(b - a <= worker.RELISTEN_WHOLE_REGION for a, b in pieces)
    assert worker.split_long_regions([(0.0, 20.0)], None) == [(0.0, 20.0)]  # 확률을 모르면 그대로


def test_worker_asks_language_of_long_relistened_speech():
    """다시 들은 말 중 6음절 이상만 그 자리 소리의 언어를 Whisper 에게 묻고, 자막 언어일 확률을 적는다"""
    worker = load_worker("whisperx")
    asked = []

    class FakeWhisper:
        def detect_language(self, audio):
            asked.append(len(audio))
            return "en", 0.85, [("en", 0.85), ("ko", 0.004)]

    class FakeModel:
        model = FakeWhisper()

    audio = [0.0] * (worker.SAMPLE_RATE * 50)
    segments = [{"start": 34.8, "end": 39.4, "text": " 이 녀석의 소화 시스템이 껍질을"},
                {"start": 40.0, "end": 40.3, "text": " 오!"},
                {"start": None, "end": None, "text": " 시간이 없는 아주 긴 문장입니다"},
                {"start": 41.0, "end": 43.0, "text": " 안녕히 계세요 여러분", "avg_logprob": -1.17},  # 어차피 빠짐
                {"start": 44.0, "end": 46.0, "text": " 예에에에에에에에", "compression_ratio": 3.1}]
    worker.add_language_probs(FakeModel(), audio, segments, "ko")
    assert segments[0]["language_prob"] == 0.004
    assert not any("language_prob" in s for s in segments[1:])
    assert asked == [int((39.4 + worker.RELISTEN_PAD) * worker.SAMPLE_RATE) - int((34.8 - worker.RELISTEN_PAD) * worker.SAMPLE_RATE)]
    worker.add_language_probs(FakeModel(), audio, segments[1:], None)  # 언어를 모르면 묻지 않음
    assert len(asked) == 1


# ── 대본 참고 (6단계): 받아 적은 뒤 대본 글을 그 자리 소리에 맞추는 두 번째 작업 ──


@needs_ffmpeg
def test_transcribe_with_script_aligns_script_text(fake_engine, tmp_path):
    """가짜 작업 프로세스는 "안녕 하세요"만 받아 적는다 → 대본의 "여러분."까지 소리에 맞춰 둔다"""
    media = make_tone_wav(tmp_path / "소리.wav", 3.0)
    events = []
    request = tr.TranscribeRequest(media=media, language="ko", script=Script("대본.txt", ["안녕 하세요 여러분."]))
    transcript = tr.transcribe(request, on_event=events.append)
    assert transcript.script.name == "대본.txt" and transcript.script.sentences == ["안녕 하세요 여러분."]
    [piece] = transcript.script.pieces
    assert piece.sentence == 0 and piece.text == "안녕 하세요 여러분."
    assert [w.text for w in piece.words] == ["안녕", "하세요", "여러분."]
    stages = [e.get("stage") for e in events if e["event"] == "stage"]
    assert stages[-1] == "script_align"
    assert build_cues(transcript, CueOptions(script_mode="use", keep_period=True))[0].text == "안녕 하세요 여러분."
    assert build_cues(transcript)[0].text == "안녕 하세요"  # 대본 참고 교정: 받아 적지 못한 말은 넣지 않음


@needs_ffmpeg
def test_script_alignment_times_follow_range(fake_engine, tmp_path):
    media = make_tone_wav(tmp_path / "긴 소리.wav", 6.0)
    request = tr.TranscribeRequest(media=media, start=2.0, end=5.0, script=Script("대본.txt", ["안녕 하세요 여러분."]))
    transcript = tr.transcribe(request)
    piece = transcript.script.pieces[0]
    assert piece.start >= 2.0 and piece.words[0].start >= 2.0  # 원본 파일 기준


@needs_ffmpeg
def test_script_alignment_failure_keeps_transcript(fake_engine, tmp_path):
    """대본 글 맞추기가 실패해도 받아 적은 결과와 대본은 살린다 (자막을 만들 때 받아 적은 말의 시간을 옮겨 씀)"""
    media = make_tone_wav(tmp_path / "소리.wav", 3.0)
    events = []
    request = tr.TranscribeRequest(media=media, language="ko", script=Script("대본.txt", ["안녕 하세요 실패."]))
    transcript = tr.transcribe(request, on_event=events.append)
    assert transcript.segments[0].text == "안녕 하세요"
    assert transcript.script.sentences == ["안녕 하세요 실패."] and transcript.script.pieces == []
    notes = [e["message"] for e in events if e["event"] == "note"]
    assert any("받아 적은 말의 시간을 옮겨 씁니다" in n for n in notes)


@needs_ffmpeg
def test_script_that_matches_transcript_needs_no_alignment(fake_engine, tmp_path):
    media = make_tone_wav(tmp_path / "소리.wav", 3.0)
    events = []
    request = tr.TranscribeRequest(media=media, language="ko", script=Script("대본.txt", ["안녕 하세요"]))
    transcript = tr.transcribe(request, on_event=events.append)
    assert transcript.script.pieces == []
    assert "script_align" not in [e.get("stage") for e in events]  # 같은 글이면 AI 를 한 번 더 돌리지 않는다


@needs_ffmpeg
def test_translation_ignores_script(fake_engine, tmp_path):
    media = make_tone_wav(tmp_path / "소리.wav", 3.0)
    request = tr.TranscribeRequest(media=media, language="ko", translate=True, script=Script("대본.txt", ["안녕"]))
    assert tr.transcribe(request).script is None


def test_worker_run_align(monkeypatch, tmp_path, capsys):
    worker, _calls = fake_run_setup(monkeypatch, tmp_path)
    seen = []

    def align(whisperx, segs, audio, language, devices, cache=None, quiet=False):
        seen.append((segs, quiet))
        words = [{"word": w, "start": segs[0]["start"] + k * 0.3, "end": segs[0]["start"] + k * 0.3 + 0.2, "score": 0.9}
                 for k, w in enumerate(segs[0]["text"].split())]
        return [{"words": words + [{"word": " ", "start": None, "end": None}]}], True, None

    monkeypatch.setattr(worker, "align_segments", align)
    out = tmp_path / "out.json"
    worker.run({"task": "align", "audio": "a.wav", "output": str(out), "models_dir": str(tmp_path), "language": "ko",
                "device": "cpu", "pieces": [{"start": 1.0, "end": 3.0, "text": "게인아 조금만"},
                                            {"start": 8.0, "end": 12.0, "text": "끝까지"},  # 소리 끝(10초)에서 자름
                                            {"start": 5.0, "end": 5.0, "text": "빈 범위"}]})
    result = json.loads(out.read_text(encoding="utf-8"))
    assert result["task"] == "align" and result["aligned"] is True
    assert [p["ok"] for p in result["pieces"]] == [True, True, False]
    assert [w["word"] for w in result["pieces"][0]["words"]] == ["게인아", "조금만"]
    assert seen[1][0][0]["end"] == 10.0 and all(quiet for _s, quiet in seen)
    events = worker_events(capsys)
    assert {"event": "stage", "stage": "script_align"} in events and events[-1] == {"event": "done"}


def test_worker_run_align_without_model(monkeypatch, tmp_path):
    """정렬 모델을 받지 못하면 남은 조각은 맞추지 않는다 (앱이 받아 적은 말의 시간을 옮겨 씀)"""
    worker, _calls = fake_run_setup(monkeypatch, tmp_path)
    tries = []

    def align(whisperx, segs, *a, **k):
        tries.append(segs)
        return segs, False, "load_failed:OSError"

    monkeypatch.setattr(worker, "align_segments", align)
    out = tmp_path / "out.json"
    worker.run({"task": "align", "audio": "a.wav", "output": str(out), "models_dir": str(tmp_path), "language": "ko",
                "device": "cpu", "pieces": [{"start": 1.0, "end": 2.0, "text": "가"}, {"start": 3.0, "end": 4.0, "text": "나"}]})
    result = json.loads(out.read_text(encoding="utf-8"))
    assert len(tries) == 1 and result["aligned"] is False
    assert [p["ok"] for p in result["pieces"]] == [False, False]


def test_worker_align_devices(monkeypatch):
    worker = load_worker("whisperx")
    monkeypatch.setattr(worker, "device_problem", lambda device, asr=False: None)
    assert worker.align_devices({"device": "mps"}).align == "cpu"  # Mac 그래픽카드: 정렬은 CPU (4단계 결정)
    monkeypatch.setattr(worker, "add_cuda_library_dirs", lambda: None)
    assert worker.align_devices({"device": "cuda"}).align == "cuda"
    monkeypatch.setattr(worker, "device_problem", lambda device, asr=False: "없음" if device == "cuda" else None)
    devices = worker.align_devices({"device": "cuda"})
    assert devices.align == "cpu" and devices.fallbacks


# ── 다시 읽기 조각 (6단계 사용자 확인 — 편집 전 내레이션 녹음) ──


def voice_dict(parts, total=60.0, background=-75):
    """[(시작, 끝, dB), …] 그 밖은 background → 작업 프로세스의 목소리 크기 모양"""
    import base64

    values = [next((d for a, b, d in parts if a <= k / 100 < b), background) + 100 for k in range(int(total * 100))]
    return {"start": 0.0, "step": 0.01, "levels": base64.b64encode(bytes(values)).decode("ascii")}


def wseg(spec, relisten=False):
    words = [{"word": t, "start": a, "end": b, "score": 0.9} for t, a, b in spec]
    return {"start": words[0]["start"], "end": words[-1]["end"], "text": " ".join(t for t, _a, _b in spec),
            "words": words, **({"relisten": True} if relisten else {})}


def test_retake_plan_for_a_word_stretched_over_two_readings():
    """"흥미진진한 [멈춤] 흥 [멈춤] 흥미진진한 중국과…"을 Whisper 가 "흥미진진한"(2.25초) 하나로 적음 → 끊긴 곳에서 나눔.
    목소리가 짧은 조각("흥" 0.2초 — 혼자 들으면 "음")은 앞 조각에 붙인다"""
    worker = load_worker("whisperx")
    segments = [wseg([("흥미진진한", 49.38, 51.63), ("중국과", 51.74, 52.1)])]
    voice = voice_dict([(49.35, 50.1, -15), (50.55, 50.75, -20), (50.95, 52.1, -15)])
    [(start, clips)] = worker.retake_plans(segments, voice)
    assert start == 49.38 and len(clips) == 2
    assert clips[0][0] < 49.35 and 50.75 <= clips[0][1] <= 50.95  # "흥미진진한 흥"
    assert 50.75 <= clips[1][0] <= 50.95 and clips[1][1] >= 52.1  # "흥미진진한 중국과"


def test_retake_plan_for_words_far_apart_in_a_sentence():
    """"오늘 제가 [멈춤] 오늘 제가 들려드릴…" → Whisper: "오늘(1.7초) 제가(4.4초) 들려드릴…" — 단어 사이 2.5초에 목소리"""
    worker = load_worker("whisperx")
    segments = [wseg([("오늘", 1.69, 1.93), ("제가", 4.40, 4.58), ("들려드릴", 4.68, 5.11)])]
    voice = voice_dict([(1.66, 2.25, -15), (4.05, 5.15, -15)])
    [(_start, clips)] = worker.retake_plans(segments, voice)
    assert len(clips) == 2 and clips[0][1] < 4.05 and clips[1][0] > 2.25


def test_no_retake_plan_for_ordinary_words():
    """받침 앞에서 입을 닫는 짧은 조용한 곳(0.12초)이 있는 보통 길이 낱말, 이어서 말한 문장은 나누지 않는다"""
    worker = load_worker("whisperx")
    segments = [wseg([("잠겨있고", 71.59, 72.15), ("전갈은", 72.3, 72.7)])]
    voice = voice_dict([(71.59, 71.85, -15), (71.97, 72.7, -15)])
    assert worker.retake_plans(segments, voice) == []


def test_no_retake_plan_over_loud_background():
    """게임 방송처럼 배경 소리가 크면 끊긴 곳을 알 수 없어 나누지 않는다"""
    worker = load_worker("whisperx")
    segments = [wseg([("흥미진진한", 49.38, 51.63)])]
    voice = voice_dict([(49.35, 50.1, -15), (50.95, 51.7, -15)], background=-30)
    assert worker.retake_plans(segments, voice) == []
    assert worker.retake_plans(segments, None) == []


def test_relisten_retakes_marks_pieces(monkeypatch):
    """조각마다 따로 받아 적고(언어 확인 없이) 조각 안에서 정렬, 원래 문장 시작 시각을 붙인다"""
    worker = load_worker("whisperx")
    seen = {}

    def recognize(whisperx, request, devices, settings, audio, language, task, regions=None, check_language=True):
        seen["regions"], seen["check_language"] = regions, check_language
        return regions, [{"start": a, "end": b, "text": "흥미진진한"} for a, b in regions], "ko", None

    def align(whisperx, segs, audio, language, devices, cache, quiet=False):
        seen.setdefault("windows", []).append((segs[0]["start"], segs[0]["end"]))
        return [{**segs[0], "words": [{"word": "흥미진진한", "start": segs[0]["start"], "end": segs[0]["end"]}]}], True, None

    monkeypatch.setattr(worker, "recognize", recognize)
    monkeypatch.setattr(worker, "align_segments", align)
    segments = [wseg([("흥미진진한", 49.38, 51.63), ("중국과", 51.74, 52.1)])]
    voice = voice_dict([(49.35, 50.1, -15), (50.95, 52.1, -15)])
    found = worker.relisten_retakes(None, {}, None, {"initial_prompt": "힌트"}, [0.0], "ko", segments, voice, {})
    assert seen["check_language"] is False and len(seen["regions"]) == 2 and seen["windows"] == seen["regions"]
    assert [c["retake_of"] for c in found] == [49.38, 49.38] and all(c["relisten"] for c in found)
    cleaned = worker.clean_segments(found)
    assert cleaned[0]["retake_of"] == 49.38
    assert Transcript.from_worker_output({"segments": cleaned}).segments[0].retake_of == 49.38


def test_retake_plan_reaches_the_end_of_the_voice():
    """받아 적은 문장 끝 뒤에도 목소리가 이어지면 조용해지는 곳까지 함께 다시 듣는다 — 목소리 한가운데서 자르면
    이어 읽은 말이 둘로 갈려 잘못 들린다 ("독의 양과 농도도…"를 "독의 양" / "양과 농도도…"로). 다음 문장은 넘지 않는다"""
    worker = load_worker("whisperx")
    voice = voice_dict([(49.35, 50.1, -15), (50.95, 54.0, -15)])
    alone = [wseg([("흥미진진한", 49.38, 51.63), ("중국과", 51.74, 52.1)])]
    [(_start, clips)] = worker.retake_plans(alone, voice)
    assert clips[-1][1] >= 54.0
    with_next = alone + [wseg([("독", 53.2, 53.5)])]
    [(_start, clips)] = worker.retake_plans(with_next, voice)
    assert clips[-1][1] < 53.2
    with_candidate = alone + [wseg([("독", 53.2, 53.5)], relisten=True)]  # 다시 듣기 후보는 같은 소리일 수 있어 넘는다
    [(_start, clips)] = worker.retake_plans(with_candidate, voice)
    assert clips[-1][1] >= 54.0


def test_sentences_from_one_retake_piece_are_aligned_together(monkeypatch):
    """조각 하나에서 문장 둘이 나오면 조각 전체에서 함께 차례대로 맞추고 문장마다 나눈다 — 따로 맞추면 두 번째 문장이
    조각 처음에 붙었다 (사용자 대본용 영상 5:19 "이씨"가 5:14 로). 확신 값은 문장마다 자기 것"""
    worker = load_worker("whisperx")
    calls = []

    def recognize(whisperx, request, devices, settings, audio, language, task, regions=None, check_language=True):
        a, b = regions[0]
        return regions, [{"start": a, "end": b - 1, "text": "독침을 맞아도...", "avg_logprob": -0.2},
                         {"start": a, "end": a + 0.4, "text": "아, 이씨!", "avg_logprob": -0.6}], "ko", None

    def align(whisperx, segs, audio, language, devices, cache, quiet=False):
        calls.append(segs)
        times = [(314.7, 315.0), (315.1, 315.5), (319.0, 319.2), (319.25, 319.4)]
        words = [{"word": t, "start": a, "end": b, "score": 0.9} for t, (a, b) in zip(segs[0]["text"].split(), times)]
        return [{**segs[0], "words": words}], True, None

    monkeypatch.setattr(worker, "recognize", recognize)
    monkeypatch.setattr(worker, "align_segments", align)
    segments = [wseg([("독침을", 317.56, 318.0), ("맞아도", 318.1, 318.5)])]
    voice = voice_dict([(314.6, 317.2, -15), (317.56, 318.5, -15), (319.0, 319.4, -15)], total=330)
    monkeypatch.setattr(worker, "retake_plans", lambda segs, v: [(317.56, [(314.5, 319.7)])])
    found = worker.relisten_retakes(None, {}, None, {}, [0.0], "ko", segments, voice, {})
    assert len(calls) == 1 and calls[0][0]["text"] == "독침을 맞아도... 아, 이씨!"
    assert [(c["text"], c["start"], c["avg_logprob"]) for c in found] == [("독침을 맞아도...", 314.7, -0.2),
                                                                           ("아, 이씨!", 319.0, -0.6)]
