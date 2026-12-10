"""자막 엔진 명령줄 실행 (2단계, 3-1단계 자막 옵션). 화면(GUI)은 9단계, 로컬 서버는 8단계.

    uv run clipcaption-engine status                     # 준비 상태 확인 (이 컴퓨터의 실행 방식 포함, 4단계)
    uv run clipcaption-engine install whisperx           # 자막 AI(Whisper + WhisperX) 환경 만들기 (컴퓨터에 맞춰 자동)
    uv run clipcaption-engine languages                  # 고를 수 있는 언어 목록
    uv run clipcaption-engine transcribe 영상.mp4        # 같은 폴더에 영상.srt 저장
        [-o 저장할.srt] [--language ko]
        [--start 1:30 --end 2:00] [--json 인식결과.json] [--translate] [자막 옵션…]
    uv run clipcaption-engine rebuild 인식결과.json      # AI 를 다시 돌리지 않고 자막 옵션만 바꿔 다시 만들기
        [-o 저장할.srt] [자막 옵션…]
    uv run clipcaption-engine presets                    # 프리셋 목록 (3-2단계)
    uv run clipcaption-engine preset show 게임 방송      # 프리셋이 기본값에서 바꾼 옵션
    uv run clipcaption-engine preset save 내 설정 [--from 게임 방송] [자막 옵션…] [고급 옵션…]
    uv run clipcaption-engine preset delete 내 설정
    uv run clipcaption-engine lists                      # 추임새·비속어·찾아 바꾸기 목록 보기
    uv run clipcaption-engine lists replace --add 유튭 유튜브   (--remove, --move, --import, --export, --reset)
    uv run clipcaption-engine lists fillers ko --add 그러니까   (profanity, profanity-exceptions 도 같은 방법)
    uv run clipcaption-engine token                      # 화자 구분용 Hugging Face 토큰 상태 (5단계)
    uv run clipcaption-engine token set                  # 토큰 저장 (붙여 넣기 — 화면에 보이지 않음)
    uv run clipcaption-engine token check | delete
    uv run clipcaption-engine script 대본.txt            # 대본 파일을 어떻게 읽었는지 보기 (6단계)
transcribe 에 --script 대본.txt 를 붙이면 대본 참고 (6단계 — .txt .md .rtf .docx .hwpx .srt .vtt). 쓰는 방법은
--script-mode use(대본 그대로 사용) / correct(대본 참고 교정, 기본) — '대본 그대로' 프리셋은 use.
rebuild 는 인식 결과에 저장된 대본을 쓴다 (--no-script 로 빼기, --script 새대본 으로 바꾸기).
transcribe·rebuild 에 --preset 이름 을 주면 그 프리셋에서 시작하고, 함께 준 옵션이 그 위에 덮어쓴다.
transcribe 에 --translate 를 붙이면 영어 번역 자막 (영어로만, 시간은 문장 단위 — SPEC.md 4.1 번역).
transcribe·rebuild 에 --premiere 를 붙이면 Premiere용 (영상이 키프레임으로 시작하지 않아 Premiere가 앞부분을
잘라 내는 파일이면 자막도 그만큼 당김, SPEC.md 4.3).
transcribe 에 --speakers 를 붙이면 화자 구분 (Hugging Face 토큰 필요 — token set). 화자를 빼거나 이름을 붙이는 것은
--exclude-speaker 2, --speaker-name 1=철수 (transcribe·rebuild — 파일마다, 프리셋에는 넣지 않음).
자막 옵션은 --help 로 볼 수 있다 (SPEC.md 4.1, 기본값은 engine/options.py).
"""

from __future__ import annotations

import argparse
import getpass
import json
import re
import sys
import time
from dataclasses import replace
from pathlib import Path

from clipcaption.common import paths
from clipcaption.common.secrets import SecretStoreError
from clipcaption.common.storage import SettingsError
from clipcaption.engine import accel, audio, envs, hf_token, languages, presets, textlists
from clipcaption.engine.cues import build_cues, prepared_segments
from clipcaption.engine.export import default_output_path
from clipcaption.engine.export.srt import write_srt
from clipcaption.engine.options import (
    CHOICE_LABELS, FRAME_RATES, NUMBER_STYLES, OPTION_LABELS, PROFANITY_MODES, PUNCTUATION_OPTIONS, SCRIPT_MODES,
    SOUND_TAG_MODES, SPEAKER_LABEL_MODES, SPEECH_SENSITIVITY_VAD, CueOptions, OptionError, RecognitionOptions,
    changed_fields, describe_value,
)
from clipcaption.engine.script import ScriptError, ScriptResult, apply_script, load_script
from clipcaption.engine.speakers import DEFAULT_LABEL, SpeakerChoices, summarize
from clipcaption.engine.speechcheck import Selection, select_segments
from clipcaption.engine.transcribe import TranscribeError, TranscribeRequest, transcribe
from clipcaption.engine.transcript import Transcript
from clipcaption.identity import get_identity

STAGE_TEXT = {
    "extract_audio": "소리 뽑는 중",
    "load_model": "AI 모델 불러오는 중",
    "download_model": "모델 내려받는 중 (처음 한 번만 — 몇 GB라 몇 분 걸릴 수 있습니다)",
    "detect_speech": "말소리 구간 찾는 중",
    "transcribe": "음성 인식 중",
    "translate": "영어로 번역하며 받아 적는 중",
    "load_align_model": "단어 정렬 모델 불러오는 중",
    "align": "단어마다 시간 맞추는 중",
    "relisten": "빠진 말 다시 듣는 중",
    "diarize": "화자 구분 중 (누가 말했는지)",
    "script_align": "대본 글에 단어 시간 맞추는 중",
}

# 화자 구분을 하지 못한 이유 (작업 프로세스의 diarize_unavailable 경고)
DIARIZE_PROBLEM_TEXT = {
    "token": "Hugging Face 토큰이 없거나 맞지 않아 화자 구분 모델을 받지 못했습니다. token set 으로 토큰을 저장하세요.",
    "terms": f"화자 구분 모델 약관에 동의하지 않은 계정의 토큰입니다. {hf_token.MODEL_PAGE} 에서 동의해 주세요.",
    "download": "화자 구분 모델을 내려받지 못했습니다 (인터넷 연결을 확인하세요).",
    "failed": "화자 구분 중 문제가 생겼습니다.",
}


def parse_time(text: str) -> float:
    """'90', '1:30', '01:23:45.5' → 초"""
    if not re.fullmatch(r"\d+(:\d{1,2}){0,2}(\.\d+)?", text.strip()):
        raise argparse.ArgumentTypeError(f"시간 형식이 아닙니다: {text} (예: 90, 1:30, 01:23:45)")
    seconds = 0.0
    for part in text.strip().split(":"):
        seconds = seconds * 60 + float(part)
    return seconds


def parse_language(text: str) -> str | None:
    value = text.strip().lower()
    if value in ("", "auto"):
        return None
    if not languages.is_supported(value):
        raise argparse.ArgumentTypeError(
            f"고를 수 없는 언어입니다: {text} (예: ko, en, ja, auto — 전체 목록은 languages 명령)"
        )
    return value


def parse_punctuation(text: str) -> frozenset[str]:
    marks = frozenset(text.replace(" ", ""))
    allowed = set(PUNCTUATION_OPTIONS.values())
    if not marks <= allowed:
        raise argparse.ArgumentTypeError(f"뺄 수 있는 문장부호는 {' '.join(sorted(allowed))} 입니다: {text}")
    return marks


def timing_text(info: dict) -> str:
    if info.get("aligned"):
        return "단어 단위"
    if info.get("align_error") == "translated":
        return "문장 단위 (번역 자막은 원래 말과 단어가 맞지 않아 단어 시간을 맞출 수 없음)"
    if str(info.get("align_error") or "").startswith("load_failed"):
        return "단어 단위, 덜 정밀함 (단어 정렬 모델을 받지 못함 — 인터넷 연결을 확인하세요)"
    return "단어 단위, 덜 정밀함 (이 언어는 단어 정렬 모델이 없음)"


DEVICE_TEXT = {"cpu": "CPU", "mps": "그래픽카드(Mac)", "cuda": "그래픽카드(NVIDIA)"}
FALLBACK_STAGE_TEXT = {"load_model": "AI 모델 불러오기", "transcribe": "음성 인식", "detect_speech": "말소리 구간 찾기",
                       "align": "단어 시간 맞추기", "diarize": "화자 구분"}


def device_text(device: str | None) -> str:
    return DEVICE_TEXT.get(device or "", device or "?")


class ProgressPrinter:
    def __init__(self, stream=None, translate: bool = False) -> None:
        self.translate = translate
        self.stream = stream if stream is not None else sys.stderr
        self.inline = self.stream.isatty()
        self.last_percent: dict[str, float] = {}
        self.started = time.monotonic()

    def _elapsed(self) -> str:
        seconds = int(time.monotonic() - self.started)
        return f"{seconds // 60}:{seconds % 60:02d}"

    def __call__(self, event: dict) -> None:
        kind = event.get("event")
        if kind == "plan":
            self._line(f"실행 방식: {event.get('label')}", end="\n")
            if event.get("note"):
                self._line(f"    {event['note']}", end="\n")
            if not event.get("accelerated"):
                self._line(f"    {accel.SLOW_NOTE}", end="\n")
        elif kind == "warning" and event.get("code") == "gpu_fallback":
            if self.inline:
                self._line("", end="\n")
            stage = FALLBACK_STAGE_TEXT.get(event.get("stage"), event.get("stage"))
            self._line(f"    참고: {stage}을(를) 그래픽카드로 하지 못해 CPU로 합니다 (느릴 수 있음). "
                       f"이유: {event.get('message')}", end="\n")
        elif kind == "warning" and event.get("code") == "diarize_unavailable":
            if self.inline:
                self._line("", end="\n")
            text = DIARIZE_PROBLEM_TEXT.get(event.get("reason"), DIARIZE_PROBLEM_TEXT["failed"])
            self._line(f"    참고: {text} 자막은 화자 없이 만듭니다.", end="\n")
        elif kind == "note":
            self._line(f"    참고: {event.get('message')}", end="\n")
        elif kind == "stage":
            stage = "translate" if self.translate and event.get("stage") == "transcribe" else event.get("stage")
            text = STAGE_TEXT.get(stage, stage)
            self._line(f"[{self._elapsed()}] {text}…", end="\n")
        elif kind == "progress":
            stage, percent = event.get("stage"), float(event.get("percent", 0))
            # 화면이 아닌 곳(기록 파일)으로 보낼 때는 10% 단위로만
            if self.inline or percent - self.last_percent.get(stage, -100) >= 10 or percent >= 100:
                self.last_percent[stage] = percent
                self._line(f"    {percent:5.1f}%", end="\r" if self.inline else "\n")
        elif kind == "info":
            if self.inline:
                self._line("", end="\n")
            aligned = timing_text(event)
            language = event.get("language")
            if event.get("task") == "translate":
                language = f"{event.get('source_language')} → 영어 번역"
            devices = f"받아 적기 {device_text(event.get('device'))}"
            if event.get("align_device") and event.get("aligned"):
                devices += f", 단어 시간 {device_text(event.get('align_device'))}"
            self._line(f"    언어: {language} · 장치: {devices} · 시간 맞춤: {aligned}", end="\n")
            if event.get("speakers") is not None:
                self._line(f"    화자 구분: {event['speakers']}명", end="\n")

    def _line(self, text: str, end: str) -> None:
        self.stream.write(text + end)
        self.stream.flush()


def describe_hardware(hardware: accel.Hardware) -> str:
    parts = [{"mac": "Mac", "windows": "Windows", "linux": "Linux"}.get(hardware.os, hardware.os)]
    for gpu in hardware.gpus:
        detail = gpu.name
        extra = []
        if gpu.memory_mb and gpu.vendor != "apple":
            extra.append(f"메모리 {gpu.memory_mb / 1024:.0f}GB")
        if gpu.driver:
            extra.append(f"드라이버 {gpu.driver}")
        parts.append(detail + (f" ({', '.join(extra)})" if extra else ""))
    if len(parts) == 1:
        parts.append(hardware.cpu or "그래픽카드 없음")
    return " · ".join(parts)


def cmd_status(_args) -> int:
    ident = get_identity()
    print(f"{ident.app_name} 자막 엔진 상태")
    print(f"  저장 폴더: {paths.data_dir()}")
    ffmpeg = audio.find_tool("ffmpeg")
    print(f"  ffmpeg: {ffmpeg or '없음 — 설치가 필요합니다'}")
    hardware = accel.detect_hardware()
    print(f"  이 컴퓨터: {describe_hardware(hardware)}")
    try:
        plan = accel.choose_plan(hardware)
    except accel.UnsupportedComputer as error:
        print(f"  실행 방식: {error}")
        return 1
    print(f"  실행 방식: {plan.label}" + (f" — {plan.note}" if plan.note else ""))
    for env in envs.ENGINE_ENVS.values():
        if not env.is_installed():
            state = "설치 안 됨"
        elif not env.is_up_to_date(plan.env_extra):
            if env.installed_extra() != plan.env_extra:
                state = "설치됨 (이 컴퓨터의 그래픽카드에 맞게 다시 받아야 함 — install 을 다시 실행하세요)"
            else:
                state = "설치됨 (업데이트 필요 — install 을 다시 실행하세요)"
        else:
            state = "설치됨"
        print(f"  AI 엔진 {env.name}: {state}")
    return 0


def cmd_install(args) -> int:
    env = envs.get_env(args.engine)
    plan = accel.current_plan() if args.device == "auto" else accel.forced_plan(args.device)
    size = "3GB 이상" if plan.env_extra == "cuda" else "1GB 이상"
    print(f"{env.name} 환경을 만듭니다 — 실행 방식: {plan.label} (처음에는 {size} 내려받습니다)…", file=sys.stderr)
    envs.install(env, on_output=(lambda line: print("  " + line, file=sys.stderr)) if args.verbose else None,
                 extra=plan.env_extra)
    print(f"완료: {env.env_dir}", file=sys.stderr)
    return 0


def cmd_languages(_args) -> int:
    print("고를 수 있는 언어 (auto = 자동 감지). * 표시는 단어 시간을 정밀하게 맞추는 언어")
    for code, name in languages.language_choices():
        mark = "*" if languages.has_word_alignment(code) else " "
        print(f"  {mark} {code:<4} {name}")
    return 0


def cmd_transcribe(args) -> int:
    media = Path(args.media).expanduser()
    if not media.is_file():
        print(f"파일을 찾을 수 없습니다: {media}", file=sys.stderr)
        return 1
    # 오래 걸리는 인식 전에 옵션·프리셋·목록부터 확인한다
    preset = presets.get_preset(" ".join(args.preset)) if args.preset else None
    options = cue_options_from_args(args, preset.cues if preset else None)
    recognition = recognition_from_args(args, preset.recognition if preset else None)
    lists = textlists.load_text_lists()
    speakers = speaker_choices_from_args(args)
    script = load_script(Path(args.script).expanduser()).script if args.script else None
    if script is not None and args.translate:
        print("영어 번역 자막에는 대본을 함께 쓸 수 없습니다 (대본은 말소리의 언어로 된 자막에 씁니다).", file=sys.stderr)
        return 2
    if script is None and options.script_mode == "use":
        print("참고: '대본 그대로 사용'은 대본 파일이 있어야 합니다 (--script 대본.txt). 대본 없이 만듭니다.",
              file=sys.stderr)
    if recognition.diarize and not token_ready():
        print("참고: 화자 구분 모델을 받으려면 Hugging Face 토큰이 필요합니다 (token set). "
              "이미 받아 두었으면 토큰 없이도 됩니다.", file=sys.stderr)
    request = TranscribeRequest(
        media=media, language=args.language, translate=args.translate, start=args.start, end=args.end,
        device=args.device, recognition=recognition, relisten=not args.no_relisten, script=script,
    )
    printer = ProgressPrinter(translate=args.translate)
    transcript = transcribe(request, on_event=printer)
    cleanup_notes(transcript, options)

    if args.json:
        Path(args.json).write_text(json.dumps(transcript.to_dict(), ensure_ascii=False, indent=1), encoding="utf-8")
    report_transcript(transcript, options, speakers)
    report_script(transcript, options)
    cues = build_cues(transcript, options, cut_front=premiere_cut(transcript, args.premiere), lists=lists,
                      speakers=speakers)
    output = Path(args.output).expanduser() if args.output else default_output_path(media, ".srt")
    write_srt(cues, output)
    print(f"[{printer._elapsed()}] 완료: 자막 {len(cues)}개 → {output}", file=sys.stderr)
    return 0


def cmd_rebuild(args) -> int:
    source = Path(args.transcript).expanduser()
    if not source.is_file():
        print(f"파일을 찾을 수 없습니다: {source}", file=sys.stderr)
        return 1
    preset = presets.get_preset(" ".join(args.preset)) if args.preset else None
    options = cue_options_from_args(args, preset.cues if preset else None)
    speakers = speaker_choices_from_args(args)
    lists = textlists.load_text_lists()
    try:
        transcript = Transcript.from_dict(json.loads(source.read_text(encoding="utf-8")))
    except (ValueError, TypeError, AttributeError) as error:
        print(f"인식 결과 파일을 읽지 못했습니다: {error}", file=sys.stderr)
        return 1
    if args.no_script:
        transcript.script = None
    elif args.script:
        transcript.script = load_script(Path(args.script).expanduser()).script
        if options.script_mode == "use" and transcript.aligned:
            print("참고: 대본을 새로 넣어 AI 없이 만듭니다 — 대본 글의 단어 시간은 받아 적은 말에서 옮겨 씁니다. "
                  "소리에 맞춰 더 정밀하게 하려면 transcribe --script 로 받아 적으세요.", file=sys.stderr)
    if transcript.script is None and options.script_mode == "use":
        print("참고: '대본 그대로 사용'은 대본이 있어야 합니다 (이 인식 결과에는 대본이 없음 — --script 대본.txt). "
              "대본 없이 만듭니다.", file=sys.stderr)
    recognition = preset.recognition if preset is not None else RecognitionOptions()
    if replace(recognition, diarize=False) != RecognitionOptions():
        print("참고: 이 프리셋의 고급 옵션(음성 감지 민감도·인식 힌트)은 받아 적을 때 쓰는 것이라 "
              "rebuild 에는 쓰이지 않습니다.", file=sys.stderr)
    cleanup_notes(transcript, options)
    report_transcript(transcript, options, speakers, wanted_speakers=recognition.diarize)
    report_script(transcript, options)
    cues = build_cues(transcript, options, cut_front=premiere_cut(transcript, args.premiere), lists=lists,
                      speakers=speakers)
    output = Path(args.output).expanduser() if args.output else default_output_path(source, ".srt")
    write_srt(cues, output)
    print(f"완료: 자막 {len(cues)}개 → {output}", file=sys.stderr)
    return 0


def cleanup_notes(transcript: Transcript, options: CueOptions) -> None:
    """고른 텍스트 정리가 이 자막의 언어에는 쓰이지 않으면 알려 준다 (SPEC.md 4.1 '3-2단계에서 정한 기본값과 동작')"""
    if options.numbers != "keep" and transcript.language != "ko":
        print("참고: 숫자 표기는 한국어 자막에만 적용됩니다.", file=sys.stderr)
    if options.remove_repeats and transcript.joins_without_spaces:
        print("참고: 반복어 제거는 띄어쓰기가 없는 언어(일본어·중국어 등)에는 적용되지 않습니다.", file=sys.stderr)


def describe_selection(selection: Selection) -> list[str]:
    """빠진 말 다시 듣기·지어낸 말 거르기 결과 (SPEC.md 3장 — 5단계)"""
    lines = []
    if selection.added:
        lines.append(f"빠진 말 {len(selection.added)}개를 다시 들어 넣었습니다: "
                     + ", ".join(f"\"{s.text.strip()}\"" for s in selection.added[:5])
                     + (" …" if len(selection.added) > 5 else ""))
    if selection.retakes:
        lines.append(f"끊고 다시 읽은 곳 {len(selection.retakes)}곳을 나눠 다시 들은 말로 바꿨습니다: "
                     + ", ".join(" / ".join(p.text.strip() for p in parts) for _seg, parts in selection.retakes[:3])
                     + (" …" if len(selection.retakes) > 3 else ""))
    if selection.replaced:
        lines.append(f"시간이 틀렸던 문장 {len(selection.replaced)}개를 다시 들은 시간으로 바꿨습니다: "
                     + ", ".join(f"\"{new.text.strip()}\"" for _old, new in selection.replaced[:5]))
    dropped = selection.no_speech + selection.hallucinations
    if dropped:
        lines.append(f"말소리가 없는 곳(배경음악·효과음)에 적힌 글 {len(dropped)}개를 뺐습니다: "
                     + ", ".join(f"\"{s.text.strip()}\"" for s in dropped[:5]) + (" …" if len(dropped) > 5 else ""))
    if selection.unvoiced:
        lines.append(f"목소리가 없거나 너무 짧은 곳에 붙어 있던 낱말 {len(selection.unvoiced)}개를 뺐습니다 (끊고 다시 읽은 말): "
                     + ", ".join(f"\"{w.text.strip()}\"" for w in selection.unvoiced[:5])
                     + (" …" if len(selection.unvoiced) > 5 else ""))
    return lines


def time_text(seconds: float) -> str:
    seconds = int(round(seconds))
    return f"{seconds // 60}:{seconds % 60:02d}"


def report_transcript(transcript: Transcript, options: CueOptions, speakers: SpeakerChoices,
                      wanted_speakers: bool = False) -> None:
    """자막을 만들기 전에 알려 줄 것: 다시 듣기·거르기 결과, 화자 목록, 화자 옵션을 쓸 수 없는 경우"""
    selection = select_segments(transcript)
    for line in describe_selection(selection):
        print(line, file=sys.stderr)
    speaker_options = (options.speaker_labels != "off" or options.speaker_dash or speakers.names or speakers.excluded)
    if not transcript.diarized:
        if speaker_options or wanted_speakers:
            print("참고: 이 인식 결과에는 화자 구분 결과가 없어서 화자 옵션(화자 표시·대시·화자 빼기·이름)이 쓰이지 "
                  "않습니다. --speakers 를 붙여 다시 받아 적으세요.", file=sys.stderr)
        return
    summary = summarize(transcript, selection.segments)
    print(f"화자 {len(summary)}명 (말한 시간 순서가 아니라 처음 말한 순서):", file=sys.stderr)
    for item in summary:
        mark = " — 자막에서 뺌" if item.number in speakers.excluded else ""
        sample = f" \"{item.sample}\"" if item.sample else ""
        print(f"  {speakers.label(item.number)}: 말한 시간 {time_text(item.talk_time)}, 낱말 {item.words}개{sample}{mark}",
              file=sys.stderr)
    known = {item.number for item in summary}
    unknown = sorted((set(speakers.names) | set(speakers.excluded)) - known)
    if unknown:
        print(f"참고: 이 파일에 없는 화자 번호입니다: {', '.join(map(str, unknown))}", file=sys.stderr)
    if len(summary) > 1 and not speakers.excluded and not speakers.names:
        print("    화자를 빼려면 --exclude-speaker 번호, 이름을 붙이려면 --speaker-name 번호=이름 "
              "(rebuild 로 AI 없이 다시 만들 수 있음)", file=sys.stderr)


def describe_script(result: ScriptResult, name: str) -> list[str]:
    """대본 반영 결과 (SPEC.md 4.1 '6단계에서 정한 기본값과 동작')"""
    mode = CHOICE_LABELS["script_mode"].get(result.mode, result.mode)
    lines = []
    if result.note:
        lines.append(f"참고: {result.note}")
    lines.append(f"대본 「{name}」 ({mode}): 문장 {result.sentences}개 중 {result.spoken}개를 말한 것으로 찾았습니다.")
    if not result.spoken:
        lines.append("    대본과 받아 적은 말이 맞는 곳이 없습니다 — 이 영상의 대본인지, 언어가 맞는지 확인하세요.")
        return lines
    if result.retakes:
        lines.append(f"    같은 문장을 여러 번 읽은 곳(대본 문장 {result.retakes}개)도 읽은 곳마다 대본과 맞췄습니다.")
    if result.skipped:
        lines.append(f"    말하지 않은 것으로 보고 건너뛴 대본 문장 {len(result.skipped)}개: "
                     + ", ".join(f"\"{x}\"" for x in result.skipped[:4]) + (" …" if len(result.skipped) > 4 else ""))
    if result.changes:
        what = "대본 기준으로 고친 낱말" if result.mode == "correct" else "받아 적은 글과 달라 대본 글로 쓴 낱말"
        lines.append(f"    {what} {len(result.changes)}곳: "
                     + ", ".join(f"{time_text(at)} \"{before}\" → \"{after}\"" for at, before, after in result.changes[:6])
                     + (" …" if len(result.changes) > 6 else ""))
    if result.mode == "use" and result.mapped_pieces:
        lines.append(f"    대본 글 {result.aligned_pieces + result.mapped_pieces}조각 중 {result.mapped_pieces}조각은 소리에 맞춘 "
                     "단어 시간이 없어 받아 적은 말의 시간을 옮겨 썼습니다.")
    if result.kept_words:
        lines.append(f"    대본에 없는 말 {result.kept_words}낱말은 받아 적은 대로 두었습니다.")
    if result.fragments:
        lines.append(f"    끊고 다시 읽은 짧은 곳 {result.fragments}곳은 읽은 데까지 대본 글로 넣었습니다.")
    if result.dropped_words:
        lines.append(f"    대본에 없는 말 {result.dropped_words}낱말은 넣지 않았습니다 (대본 글만 — 애드리브를 남기려면 "
                     "--script-adlibs).")
    return lines


def report_script(transcript: Transcript, options: CueOptions) -> None:
    """대본을 넣었으면 대본을 어떻게 반영했는지 알려 준다"""
    if transcript.script is None:
        return
    result = apply_script(transcript, prepared_segments(transcript), options.script_mode,
                          "" if transcript.joins_without_spaces else " ", options.script_adlibs)
    for line in describe_script(result, transcript.script.name):
        print(line, file=sys.stderr)


def cmd_script(args) -> int:
    """대본 파일을 어떻게 읽었는지 보여 준다 (받아 적기 전에 확인용)"""
    loaded = load_script(Path(args.file).expanduser())
    removed = loaded.removed
    print(f"대본 「{loaded.script.name}」: 글이 있는 줄 {loaded.lines}개 → 문장 {len(loaded.script.sentences)}개")
    names = {"speaker": "줄 앞 화자 이름", "direction": "괄호 안 지문", "time": "줄 앞 시간 표시"}
    if removed:
        print("  말하지 않는 글로 보고 뺀 것: " + ", ".join(f"{names[k]} {v}개" for k, v in removed.items()))
    shown = loaded.script.sentences if args.all else loaded.script.sentences[:20]
    for k, sentence in enumerate(shown, start=1):
        print(f"  {k:>4}. {sentence}")
    if len(shown) < len(loaded.script.sentences):
        print("  … (모두 보려면 --all)")
    return 0


def premiere_cut(transcript: Transcript, premiere: bool) -> float:
    """Premiere용이면 당길 초 (SPEC.md 4.3: 키프레임으로 시작하지 않는 영상). 아니면 0 — 필요하면 알려 준다."""
    offset = transcript.keyframe_offset
    if not premiere:
        if offset:
            print(f"참고: 이 영상은 첫 키프레임이 {offset:.3f}초에 있어서 Premiere에서는 그 앞부분이 잘리고 "
                  f"모든 것이 {offset:.3f}초 일찍 나옵니다. Premiere에 올릴 자막은 --premiere 를 붙여 만드세요.",
                  file=sys.stderr)
        return 0.0
    if offset is None:
        print("참고: 이 인식 결과에는 영상의 키프레임 정보가 없어서 Premiere용으로 당기지 못했습니다. "
              "영상 파일로 다시 받아 적으면 들어갑니다.", file=sys.stderr)
        return 0.0
    if offset:
        print(f"Premiere용: Premiere가 영상 앞 {offset:.3f}초를 잘라 내므로 자막을 그만큼 당깁니다.", file=sys.stderr)
    return offset


# ── 자막 옵션 (transcribe·rebuild·preset save 공통) ──
#
# 옵션의 기본값은 None(= 주지 않음): 프리셋(또는 options.py 기본값)에서 시작해 준 것만 덮어쓴다.
# 켜기/끄기 옵션은 --chain / --no-chain 처럼 둘 다 있어서 프리셋에서 켠 것을 끌 수도 있다.

_BOOL = argparse.BooleanOptionalAction


OFF = "off"  # 명령줄에서 '끄기' 를 고른 것 (옵션 값 None 이 된다). 주지 않은 것(None)과 구별하려고 따로 둔다


def _int_or_off(text: str) -> int | str:
    """0 = 끄기 (줄당 글자 수는 언어별 기본값)"""
    value = int(text)
    return OFF if value == 0 else value


def _float_or_off(text: str) -> float | str:
    value = float(text)
    return OFF if value == 0 else value


# (명령줄 이름, 옵션 이름, add_argument 설정)
_CUE_ARGUMENTS: list[tuple[str, str, dict]] = [
    ("--fillers", "remove_fillers", dict(action=_BOOL, help="추임새 제거 (\"음\", \"어\" — 끝이 ? ! 인 \"어?\"는 남김)")),
    ("--repeats", "remove_repeats", dict(action=_BOOL, help="반복어 제거: \"뭐 뭐 뭐\" → \"뭐\", \"그 그 그래서\" → \"그래서\"")),
    ("--profanity", "profanity", dict(choices=PROFANITY_MODES, help="비속어 필터: off 끄기 / mask ***로 가리기 / remove 삭제")),
    ("--replacements", "apply_replacements", dict(action=_BOOL, help="찾아 바꾸기 목록 적용 (기본: 켜짐, 목록은 lists 명령)")),
    ("--numbers", "numbers", dict(choices=NUMBER_STYLES,
                                  help="숫자 표기 (한국어): keep 그대로 / digits \"삼십 분\"→\"30분\" / hangul \"30분\"→\"삼십 분\"")),
    ("--sound-tags", "sound_tags", dict(choices=SOUND_TAG_MODES, help="소리 태그 (웃음)·[음악]·♪: keep 유지 / remove 제거")),
    ("--max-chars", "max_chars_per_line", dict(type=_int_or_off, metavar="N", help="줄당 최대 글자 수 (0 = 언어별 기본 — 한국어 16)")),
    ("--max-lines", "max_lines", dict(type=int, metavar="N", help="자막 하나의 최대 줄 수 (기본 1)")),
    ("--long-lines", "long_lines", dict(action=_BOOL, help="한 줄 길게: 언어별 기본 글자 수를 한국어 16 → 24자로 "
                                                         "(일본어 13 → 20, 중국어 16 → 24. 대본 프리셋은 켜짐)")),
    ("--natural-breaks", "natural_breaks", dict(action=_BOOL, help="자연스러운 줄바꿈 (기본: 켜짐. 끄면 길이만 보고 나눔)")),
    ("--balance", "balance_lines", dict(action=_BOOL, help="줄 길이 균형 (기본: 켜짐. 끄면 윗줄부터 채움)")),
    ("--sentence-split", "sentence_split", dict(action=_BOOL, help="문장 단위 분리 (기본: 켜짐)")),
    ("--shortform", "shortform_words", dict(type=_int_or_off, metavar="N",
                                            help="숏폼 모드: 자막 하나에 N단어(1~3) 또는 띄어쓰기 뺀 N×4자 이하, 한 줄 (0 = 끄기)")),
    ("--pause-split", "pause_split", dict(type=float, metavar="초", help="말이 이 초 이상 끊기면 새 자막 (기본 1.0)")),
    ("--lead-in", "lead_in_ms", dict(type=int, metavar="ms", help="앞 여분: 말보다 먼저 나타남 (기본 0)")),
    ("--lead-out", "lead_out_ms", dict(type=int, metavar="ms", help="뒤 여분: 말이 끝난 뒤 남음 (기본 0)")),
    ("--chain", "chain", dict(action=_BOOL, help="이어 붙이기: 자막 끝을 다음 자막 시작까지 늘림 (기본: 꺼짐)")),
    ("--chain-gap", "chain_max_gap", dict(type=float, metavar="초", help="이어 붙이기는 간격이 이 초 이하일 때만 (기본 0.5)")),
    ("--fps", "fps", dict(choices=[*FRAME_RATES, OFF], help="프레임 맞춤 (기본: off)")),
    ("--min-gap", "min_gap_frames", dict(type=int, metavar="프레임", help="자막 사이 최소 틈 (기본 0)")),
    ("--max-cps", "max_cps", dict(type=_float_or_off, metavar="N", help="읽기 속도 제한: 초당 최대 글자 수 (0 = 끄기, 기본)")),
    ("--min-duration", "min_duration", dict(type=float, metavar="초", help="최소 표시 시간 (기본 1.0)")),
    ("--max-duration", "max_duration", dict(type=float, metavar="초", help="최대 표시 시간 (기본 7.0)")),
    ("--speaker-labels", "speaker_labels", dict(choices=SPEAKER_LABEL_MODES,
                                                help="화자 표시: off 표시 안 함(기본) / prefix 자막 앞에 [화자1]")),
    ("--speaker-split", "speaker_split", dict(action=_BOOL, help="화자가 바뀌면 새 자막 (기본: 켜짐)")),
    ("--dash", "speaker_dash", dict(action=_BOOL,
                                    help="대시 표시: 짧게 주고받는 두 화자의 말을 한 자막에 \"- 안녕\" / \"- 반가워\" (기본: 꺼짐)")),
    ("--script-mode", "script_mode", dict(choices=SCRIPT_MODES,
                                          help="대본 쓰는 방법 (대본을 넣었을 때): use 대본 그대로 사용 / "
                                               "correct 대본 참고 교정 — 틀린 낱말만 고침 (기본)")),
    ("--script-adlibs", "script_adlibs", dict(action=_BOOL,
                                              help="대본 그대로 사용에서 대본에 없는 4음절 이상 말(애드리브)을 받아 적은 "
                                                   "대로 남김 (기본: 꺼짐 — 대본 글만)")),
]

_TEXT_OPTIONS = ("remove_fillers", "remove_repeats", "profanity", "apply_replacements", "numbers", "sound_tags")
_SPEAKER_OPTIONS = ("speaker_labels", "speaker_split", "speaker_dash")
_SCRIPT_OPTIONS = ("script_mode", "script_adlibs")


def _dest(flag: str) -> str:
    return "opt_" + flag.lstrip("-").replace("-", "_").removeprefix("no_")


def add_cue_option_arguments(parser: argparse.ArgumentParser) -> None:
    text = parser.add_argument_group("텍스트 정리 (SPEC.md 4.1)")
    group = parser.add_argument_group("자막 옵션 (SPEC.md 4.1)")
    speaker = parser.add_argument_group("화자 옵션 — 화자 구분을 한 결과에만 (SPEC.md 4.1)")
    script = parser.add_argument_group("대본 — 대본을 넣었을 때만 (SPEC.md 4.1)")
    group.add_argument("--remove-punctuation", type=parse_punctuation, default=None, metavar="부호",
                       help='뺄 문장부호 (기본: "." 마침표만 빼기. 예: ".," → 마침표·쉼표 빼기, ".,?!" → 모두 빼기, "" → 모두 넣기)')
    for flag, name, settings in _CUE_ARGUMENTS:
        target = (text if name in _TEXT_OPTIONS else speaker if name in _SPEAKER_OPTIONS
                  else script if name in _SCRIPT_OPTIONS else group)
        target.add_argument(flag, dest=_dest(flag), default=None, **settings)


def _speaker_number(text: str) -> int:
    if not text.strip().isdigit() or int(text) < 1:
        raise argparse.ArgumentTypeError(f"화자 번호는 1 이상의 숫자입니다: {text}")
    return int(text)


def _speaker_name(text: str) -> tuple[int, str]:
    number, sep, name = text.partition("=")
    if not sep or not " ".join(name.split()):
        raise argparse.ArgumentTypeError(f"번호=이름 모양으로 적어 주세요 (예: 1=철수): {text}")
    return _speaker_number(number), " ".join(name.split())


def add_speaker_choice_arguments(parser: argparse.ArgumentParser) -> None:
    """파일마다 정하는 화자 설정 (프리셋에 넣지 않음 — 화자 번호는 파일마다 다르다)"""
    group = parser.add_argument_group("화자 — 이 파일에만 (화자 번호는 받아 적은 뒤 보여 줌)")
    group.add_argument("--exclude-speaker", type=_speaker_number, action="append", metavar="번호",
                       help="이 화자의 말을 자막에서 뺌 (게임 캐릭터 대사 등). 여러 번 줄 수 있음")
    group.add_argument("--speaker-name", type=_speaker_name, action="append", metavar="번호=이름",
                       help=f"화자 이름 (기본: {DEFAULT_LABEL.format(n=1)}, {DEFAULT_LABEL.format(n=2)} …). 예: 1=철수")


def speaker_choices_from_args(args) -> SpeakerChoices:
    names = dict(getattr(args, "speaker_name", None) or [])
    return SpeakerChoices(names=names, excluded=frozenset(getattr(args, "exclude_speaker", None) or []))


def add_recognition_arguments(parser: argparse.ArgumentParser) -> None:
    # 정확도/속도는 고르지 않는다: 늘 가장 정확한 설정으로 받아 적는다 (SPEC.md 4.1, 2026-12-09 사용자 결정)
    parser.add_argument("--speakers", dest="diarize", action=_BOOL, default=None,
                        help="화자 구분: 누가 말했는지 나눔 (Hugging Face 토큰 필요 — token set. 기본: 꺼짐)")
    group = parser.add_argument_group("고급 옵션 — 받아 적을 때 씀 (SPEC.md 4.1)")
    group.add_argument("--sensitivity", choices=list(SPEECH_SENSITIVITY_VAD), default=None,
                       help="음성 감지 민감도: low 게임 소리·잡음을 덜 잡음 / normal 보통(기본) / high 작은 목소리까지")
    group.add_argument("--hint", default=None, metavar="문장",
                       help="인식 힌트: 영상 주제·용어를 짧게 (예: \"마인크래프트 방송, 크리퍼, 엔더맨\"). \"\" = 없음")


def add_preset_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--preset", default=None, nargs="+", metavar="이름",
                        help="이 프리셋에서 시작 (예: --preset 게임 방송 — 목록은 presets 명령). 함께 준 옵션이 덮어씀")


def cue_options_from_args(args, base: CueOptions | None = None) -> CueOptions:
    """base(프리셋, 없으면 기본값) 위에 명령줄에서 준 옵션만 덮어쓴다"""
    changes = {}
    removed = getattr(args, "remove_punctuation", None)
    if removed is not None:
        changes.update({name: mark not in removed for name, mark in PUNCTUATION_OPTIONS.items()})
    for flag, name, _settings in _CUE_ARGUMENTS:
        value = getattr(args, _dest(flag), None)
        if value is None:
            continue
        changes[name] = None if value == OFF else value
    return replace(base or CueOptions(), **changes)


def recognition_from_args(args, base: RecognitionOptions | None = None) -> RecognitionOptions:
    changes = {}
    for arg, name in (("sensitivity", "speech_sensitivity"), ("hint", "hint"), ("diarize", "diarize")):
        value = getattr(args, arg, None)
        if value is not None:
            changes[name] = value
    return replace(base or RecognitionOptions(), **changes)


# ── 프리셋·목록 명령 ──


def cmd_presets(_args) -> int:
    print("프리셋 (transcribe·rebuild 에 --preset 이름)")
    for preset in presets.list_presets():
        kind = "기본" if preset.builtin else "내 프리셋"
        print(f"  {preset.name}  ({kind})")
        if preset.description:
            print(f"      {preset.description}")
    return 0


def describe_preset(preset: presets.Preset) -> list[str]:
    """프리셋이 기본값에서 바꾼 옵션 (한 줄에 하나)"""
    lines = []
    for options, base in ((preset.recognition, RecognitionOptions()), (preset.cues, CueOptions())):
        for name in changed_fields(options, base):
            lines.append(f"{OPTION_LABELS.get(name, name)}: {describe_value(name, getattr(options, name))}")
    return lines


def cmd_preset(args) -> int:
    args.name = " ".join(args.name)
    if args.action == "show":
        preset = presets.get_preset(args.name)
        print(f"{preset.name}" + (" (기본 프리셋)" if preset.builtin else ""))
        if preset.description:
            print(f"  {preset.description}")
        print("  옵션 기본값에서 바꾼 것:" if describe_preset(preset) else "  옵션 기본값 그대로")
        for line in describe_preset(preset):
            print(f"    {line}")
        return 0
    if args.action == "delete":
        presets.delete_preset(args.name)
        print(f"'{args.name}' 프리셋을 지웠습니다.", file=sys.stderr)
        return 0
    base = presets.get_preset(" ".join(args.base)) if args.base else None
    cues = cue_options_from_args(args, base.cues if base else None)
    recognition = recognition_from_args(args, base.recognition if base else None)
    existed = any(p.name.casefold() == " ".join(args.name.split()).casefold() for p in presets.load_user_presets())
    saved = presets.save_preset(args.name, recognition, cues, overwrite=True)
    print(f"'{saved.name}' 프리셋을 {'바꿨' if existed else '저장했'}습니다.", file=sys.stderr)
    for line in describe_preset(saved):
        print(f"    {line}", file=sys.stderr)
    return 0


def cmd_lists(args) -> int:
    lists = textlists.load_text_lists()
    kind = args.kind
    if kind is None:
        print(f"텍스트 정리 목록 (파일: {textlists.text_lists_path()})")
        print(f"  찾아 바꾸기 ({len(lists.replacements)}개, 위에서부터 차례로 적용):")
        for k, rule in enumerate(lists.replacements, start=1):
            print(f"    {k}. {rule.find}{textlists.EXPORT_ARROW}{rule.replace}")
        for lang in sorted(lists.fillers):
            if lists.fillers[lang]:
                print(f"  추임새 [{lang}]: {', '.join(lists.fillers[lang])}")
        print(f"  비속어: {', '.join(lists.profanity)}")
        print(f"  비속어 예외: {', '.join(lists.profanity_exceptions)}")
        return 0
    if kind == "replace":
        for find, replacement in args.add or []:
            lists.add_replacement(find, replacement)
        for find in args.remove or []:
            if not lists.remove_replacement(find):
                print(f"찾아 바꾸기 목록에 없습니다: {find}", file=sys.stderr)
        if args.move:
            find, position = args.move
            if not position.isdigit() or int(position) < 1:
                print(f"순서는 1 이상의 숫자로 적어 주세요 (1 = 맨 위): {position}", file=sys.stderr)
                return 2
            lists.move_replacement(find, int(position))
        if args.reset:
            lists.replacements = []
        if args.import_file:
            count = textlists.import_replacements(lists, Path(args.import_file), replace_all=args.replace_all)
            print(f"규칙 {count}개를 가져왔습니다.", file=sys.stderr)
        if args.export_file:
            textlists.export_replacements(lists, Path(args.export_file))
            print(f"내보냈습니다: {args.export_file}", file=sys.stderr)
        shown = [f"{r.find}{textlists.EXPORT_ARROW}{r.replace}" for r in lists.replacements]
    else:
        if kind == "fillers":
            if not args.language:
                print("추임새 목록은 언어를 적어 주세요 (예: lists fillers ko --add 그러니까).", file=sys.stderr)
                return 2
            if args.reset:
                lists.reset_fillers(args.language)
            lists.add_fillers(args.language, args.add_words or [])
            lists.remove_fillers(args.language, args.remove_words or [])
            shown = lists.fillers_for(args.language)
        else:
            name = "profanity" if kind == "profanity" else "profanity_exceptions"
            if args.reset:
                setattr(lists, name, list(getattr(textlists, "DEFAULT_" + name.upper())))
            drop = set(args.remove_words or [])
            setattr(lists, name, textlists.unique_entries([w for w in getattr(lists, name) if w not in drop] + (args.add_words or [])))
            shown = getattr(lists, name)
    textlists.save_text_lists(lists)
    print(f"{kind}: " + (", ".join(shown) if shown else "(비어 있음)"))
    return 0


# ── 화자 구분 토큰 (5단계) ──


def token_ready() -> bool:
    try:
        return hf_token.load_token() is not None
    except SecretStoreError:
        return False


def read_secret_input(stream=None) -> str:
    """토큰 입력: 다른 프로그램이 넘겨주면(파이프) 그것을, 아니면 화면에 보이지 않게 붙여 넣기"""
    stream = stream if stream is not None else sys.stdin
    if stream.isatty():
        return getpass.getpass("Hugging Face 토큰을 붙여 넣고 Enter (화면에 보이지 않습니다): ")
    return stream.readline()


def print_check(check: hf_token.TokenCheck) -> None:
    print(("확인됨: " if check.ok else "확인 결과: ") + check.message, file=sys.stderr)


def cmd_token(args) -> int:
    action = args.action or "status"
    if action == "status":
        token = hf_token.load_token()
        if token is None:
            print("화자 구분용 Hugging Face 토큰: 저장되어 있지 않음", file=sys.stderr)
            print(hf_token.HOW_TO, file=sys.stderr)
            print("토큰을 만든 뒤: token set", file=sys.stderr)
        else:
            print("화자 구분용 Hugging Face 토큰: 저장되어 있음 (이 컴퓨터의 보안 저장소). 확인하려면 token check",
                  file=sys.stderr)
        return 0
    if action == "delete":
        removed = hf_token.delete_token()
        print("토큰을 지웠습니다." if removed else "저장된 토큰이 없습니다.", file=sys.stderr)
        return 0
    if action == "check":
        token = hf_token.load_token()
        if token is None:
            print("저장된 토큰이 없습니다. token set 으로 저장하세요.", file=sys.stderr)
            return 1
        check = hf_token.check_token(token)
        print_check(check)
        return 0 if check.ok else 1
    # set
    try:
        token = hf_token.clean_token(read_secret_input())
    except hf_token.TokenError as error:
        print(str(error), file=sys.stderr)
        return 2
    check = hf_token.check_token(token) if not args.no_check else None
    if check is not None and check.status == "invalid":
        print_check(check)
        print("토큰을 저장하지 않았습니다.", file=sys.stderr)
        return 1
    hf_token.save_token(token)
    print("토큰을 이 컴퓨터의 보안 저장소에 저장했습니다.", file=sys.stderr)
    if check is not None:
        print_check(check)
    return 0 if check is None or check.status in ("ok", "offline") else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="clipcaption-engine", description="자막 엔진 (명령줄)")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("status", help="준비 상태 확인").set_defaults(func=cmd_status)
    sub.add_parser("languages", help="고를 수 있는 언어 목록").set_defaults(func=cmd_languages)

    p_install = sub.add_parser("install", help="AI 엔진 환경 만들기")
    p_install.add_argument("engine", choices=sorted(envs.ENGINE_ENVS))
    p_install.add_argument("-v", "--verbose", action="store_true", help="설치 과정 자세히 보기")
    p_install.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"],
                           help="개발·시험용. 기본(auto): 이 컴퓨터에 맞는 부품만 받음 (Windows + NVIDIA 는 그래픽카드용)")
    p_install.set_defaults(func=cmd_install)

    p_tr = sub.add_parser("transcribe", help="영상·오디오 파일 → SRT 자막")
    p_tr.add_argument("media", help="영상 또는 오디오 파일")
    p_tr.add_argument("-o", "--output", help="저장할 SRT 경로 (기본: 원본과 같은 폴더, 원본이름.srt)")
    p_tr.add_argument("--language", type=parse_language, default=None,
                      help="말소리의 언어 코드 (ko, en, ja …). 기본: 자동 감지")
    p_tr.add_argument("--translate", action="store_true",
                      help="영어 번역 자막 (영어로만 번역됨. 시간은 단어가 아니라 문장 단위)")
    p_tr.add_argument("--start", type=parse_time, help="이 시간부터만 (예: 1:30)")
    p_tr.add_argument("--end", type=parse_time, help="이 시간까지만 (예: 2:00)")
    p_tr.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda", "mps"],
                      help="개발·시험용. 기본(auto): 컴퓨터에 맞춰 자동 (SPEC.md 3장)")
    p_tr.add_argument("--json", help="인식 결과(단어별 시간)를 JSON 으로도 저장 (rebuild 로 다시 쓸 수 있음)")
    p_tr.add_argument("--script", metavar="대본", help="대본 파일 (.txt .md .rtf .docx .hwpx .srt .vtt) — 대본 참고 (6단계). "
                                                    "쓰는 방법은 --script-mode")
    p_tr.add_argument("--no-relisten", action="store_true", help=argparse.SUPPRESS)  # 시험용: 빠진 말 다시 듣기 끄기
    add_preset_argument(p_tr)
    add_recognition_arguments(p_tr)
    add_cue_option_arguments(p_tr)
    add_speaker_choice_arguments(p_tr)
    _add_premiere_argument(p_tr)
    p_tr.set_defaults(func=cmd_transcribe)

    p_re = sub.add_parser("rebuild", help="저장한 인식 결과(JSON)로 자막만 다시 만들기 (AI 를 다시 돌리지 않음)")
    p_re.add_argument("transcript", help="transcribe --json 으로 저장한 인식 결과")
    p_re.add_argument("-o", "--output", help="저장할 SRT 경로 (기본: 인식 결과와 같은 폴더, 같은 이름.srt)")
    script_choice = p_re.add_mutually_exclusive_group()
    script_choice.add_argument("--script", metavar="대본",
                               help="이 대본으로 바꿔 만들기 (AI 없이 — 대본 글의 단어 시간은 받아 적은 말에서 옮김)")
    script_choice.add_argument("--no-script", action="store_true", help="저장된 대본을 쓰지 않고 만들기")
    add_preset_argument(p_re)
    add_cue_option_arguments(p_re)
    add_speaker_choice_arguments(p_re)
    _add_premiere_argument(p_re)
    p_re.set_defaults(func=cmd_rebuild)

    sub.add_parser("presets", help="프리셋 목록").set_defaults(func=cmd_presets)
    p_pr = sub.add_parser("preset", help="프리셋 보기·저장·지우기")
    pr_sub = p_pr.add_subparsers(dest="action", required=True)
    pr_show = pr_sub.add_parser("show", help="프리셋이 기본값에서 바꾼 옵션 보기")
    pr_show.add_argument("name", nargs="+", help="프리셋 이름 (띄어쓰기가 있어도 따옴표 없이 됨)")
    pr_del = pr_sub.add_parser("delete", help="내 프리셋 지우기")
    pr_del.add_argument("name", nargs="+", help="프리셋 이름 (띄어쓰기가 있어도 따옴표 없이 됨)")
    pr_save = pr_sub.add_parser("save", help="옵션을 내 프리셋으로 저장 (같은 이름이 있으면 바꿈)")
    pr_save.add_argument("name", nargs="+", help="프리셋 이름 (띄어쓰기가 있어도 따옴표 없이 됨)")
    pr_save.add_argument("--from", dest="base", nargs="+", metavar="프리셋", help="이 프리셋에서 시작 (기본: 옵션 기본값)")
    add_recognition_arguments(pr_save)
    add_cue_option_arguments(pr_save)
    p_pr.set_defaults(func=cmd_preset)

    p_sc = sub.add_parser("script", help="대본 파일을 어떻게 읽었는지 보기 (받아 적기 전에 확인)")
    p_sc.add_argument("file", help="대본 파일 (.txt .md .rtf .docx .hwpx .srt .vtt)")
    p_sc.add_argument("--all", action="store_true", help="문장을 모두 보기 (기본: 앞 20개)")
    p_sc.set_defaults(func=cmd_script)

    p_tok = sub.add_parser("token", help="화자 구분용 Hugging Face 토큰 (보기·저장·확인·지우기)")
    tok_sub = p_tok.add_subparsers(dest="action")
    tok_set = tok_sub.add_parser("set", help="토큰 저장 (붙여 넣기 — 화면에 보이지 않음)")
    tok_set.add_argument("--no-check", action="store_true", help="Hugging Face 에 확인하지 않고 저장")
    tok_sub.add_parser("check", help="저장한 토큰이 맞는지, 화자 구분 모델을 받을 수 있는지 확인 (인터넷)")
    tok_sub.add_parser("delete", help="저장한 토큰 지우기")
    p_tok.set_defaults(func=cmd_token)

    p_li = sub.add_parser("lists", help="텍스트 정리 목록(추임새·비속어·찾아 바꾸기) 보기·고치기")
    li_sub = p_li.add_subparsers(dest="kind")
    li_re = li_sub.add_parser("replace", help="찾아 바꾸기 목록")
    li_re.add_argument("--add", nargs=2, action="append", metavar=("찾을말", "바꿀말"), help="규칙 추가 (같은 찾을 말이면 고침)")
    li_re.add_argument("--remove", action="append", metavar="찾을말", help="규칙 지우기")
    li_re.add_argument("--move", nargs=2, metavar=("찾을말", "순서"), help="규칙 순서 바꾸기 (1 = 맨 위)")
    li_re.add_argument("--import", dest="import_file", metavar="파일", help="파일에서 가져오기 (한 줄에 '찾을 말 → 바꿀 말')")
    li_re.add_argument("--replace-all", action="store_true", help="가져올 때 지금 목록을 지우고 바꿈 (기본: 합치기)")
    li_re.add_argument("--export", dest="export_file", metavar="파일", help="파일로 내보내기")
    li_re.add_argument("--reset", action="store_true", help="목록 비우기")
    for kind, text in (("fillers", "추임새 목록 (언어별)"), ("profanity", "비속어 목록"),
                       ("profanity-exceptions", "비속어 예외 (이 낱말 안에 있으면 비속어로 보지 않음)")):
        li_kind = li_sub.add_parser(kind, help=text)
        if kind == "fillers":
            li_kind.add_argument("language", nargs="?", help="언어 코드 (ko, en, ja …)")
        li_kind.add_argument("--add", dest="add_words", nargs="+", metavar="낱말", help="넣기")
        li_kind.add_argument("--remove", dest="remove_words", nargs="+", metavar="낱말", help="빼기")
        li_kind.add_argument("--reset", action="store_true", help="기본 목록으로 되돌리기")
    p_li.set_defaults(func=cmd_lists)
    return parser


def _add_premiere_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--premiere", action="store_true",
                        help="Premiere용: 영상이 키프레임으로 시작하지 않아 Premiere가 앞부분을 잘라 내면 자막도 그만큼 당김")


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):  # Windows 명령 창에서도 한글이 깨지지 않게
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    args = build_parser().parse_args(argv)
    if getattr(args, "start", None) is not None and getattr(args, "end", None) is not None and args.end <= args.start:
        print("끝 시간은 시작 시간보다 뒤여야 합니다.", file=sys.stderr)
        return 2
    try:
        return args.func(args)
    except OptionError as error:
        print(f"옵션 오류: {error}", file=sys.stderr)
        return 2
    except (SettingsError, SecretStoreError, ScriptError) as error:
        print(f"오류: {error}", file=sys.stderr)
        return 1
    except (TranscribeError, envs.EngineEnvError, accel.UnsupportedComputer) as error:
        print(f"오류: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\n취소했습니다.", file=sys.stderr)
        return 130


if __name__ == "__main__":
    sys.exit(main())
