"""자막 엔진 명령줄 실행 (2단계). 화면(GUI)은 9단계, 로컬 서버는 8단계.

    uv run clipcaption-engine status                     # 준비 상태 확인
    uv run clipcaption-engine install whisperx           # WhisperX 전용 환경 만들기
    uv run clipcaption-engine transcribe 영상.mp4        # 같은 폴더에 영상.srt 저장
        [-o 저장할.srt] [--model large-v3-turbo] [--language ko]
        [--start 1:30 --end 2:00] [--json 인식결과.json]
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from dataclasses import asdict
from pathlib import Path

from clipcaption.common import paths
from clipcaption.engine import audio, envs
from clipcaption.engine.cues import CueOptions, build_cues
from clipcaption.engine.export import default_output_path
from clipcaption.engine.export.srt import write_srt
from clipcaption.engine.transcribe import DEFAULT_MODEL, MODELS, TranscribeError, TranscribeRequest, transcribe
from clipcaption.identity import get_identity

STAGE_TEXT = {
    "extract_audio": "소리 뽑는 중",
    "load_model": "AI 모델 불러오는 중",
    "download_model": "모델 내려받는 중 (처음 한 번만 — 1GB 이상이라 몇 분 걸릴 수 있습니다)",
    "detect_speech": "말소리 구간 찾는 중",
    "transcribe": "음성 인식 중",
    "load_align_model": "단어 정렬 모델 불러오는 중",
    "align": "단어마다 시간 맞추는 중",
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
    if not re.fullmatch(r"[a-z]{2,3}", value):
        raise argparse.ArgumentTypeError(f"언어 코드가 아닙니다: {text} (예: ko, en, ja, auto)")
    return value


def timing_text(info: dict) -> str:
    if info.get("aligned"):
        return "단어 단위"
    if str(info.get("align_error") or "").startswith("load_failed"):
        return "단어 단위, 덜 정밀함 (단어 정렬 모델을 받지 못함 — 인터넷 연결을 확인하세요)"
    return "단어 단위, 덜 정밀함 (이 언어는 단어 정렬 모델이 없음)"


class ProgressPrinter:
    def __init__(self, stream=None) -> None:
        self.stream = stream if stream is not None else sys.stderr
        self.inline = self.stream.isatty()
        self.last_percent: dict[str, float] = {}
        self.started = time.monotonic()

    def _elapsed(self) -> str:
        seconds = int(time.monotonic() - self.started)
        return f"{seconds // 60}:{seconds % 60:02d}"

    def __call__(self, event: dict) -> None:
        kind = event.get("event")
        if kind == "stage":
            text = STAGE_TEXT.get(event.get("stage"), event.get("stage"))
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
            self._line(f"    언어: {event.get('language')} · 장치: {event.get('device')} · 시간 맞춤: {aligned}", end="\n")

    def _line(self, text: str, end: str) -> None:
        self.stream.write(text + end)
        self.stream.flush()


def cmd_status(_args) -> int:
    ident = get_identity()
    print(f"{ident.app_name} 자막 엔진 상태")
    print(f"  저장 폴더: {paths.data_dir()}")
    ffmpeg = audio.find_tool("ffmpeg")
    print(f"  ffmpeg: {ffmpeg or '없음 — 설치가 필요합니다'}")
    for env in envs.ENGINE_ENVS.values():
        if not env.is_installed():
            state = "설치 안 됨"
        elif not env.is_up_to_date():
            state = "설치됨 (업데이트 필요 — install 을 다시 실행하세요)"
        else:
            state = "설치됨"
        print(f"  AI 엔진 {env.name}: {state}")
    return 0


def cmd_install(args) -> int:
    env = envs.get_env(args.engine)
    print(f"{env.name} 환경을 만듭니다 (처음에는 1GB 이상 내려받습니다)…", file=sys.stderr)
    envs.install(env, on_output=(lambda line: print("  " + line, file=sys.stderr)) if args.verbose else None)
    print(f"완료: {env.env_dir}", file=sys.stderr)
    return 0


def cmd_transcribe(args) -> int:
    media = Path(args.media).expanduser()
    if not media.is_file():
        print(f"파일을 찾을 수 없습니다: {media}", file=sys.stderr)
        return 1
    request = TranscribeRequest(
        media=media, engine=args.engine, model=args.model, language=args.language,
        start=args.start, end=args.end, device=args.device,
    )
    printer = ProgressPrinter()
    transcript = transcribe(request, on_event=printer)

    if args.json:
        Path(args.json).write_text(json.dumps(asdict(transcript), ensure_ascii=False, indent=1), encoding="utf-8")
    cues = build_cues(transcript, CueOptions(max_chars_per_line=args.max_chars, max_lines=args.max_lines))
    output = Path(args.output).expanduser() if args.output else default_output_path(media, ".srt")
    write_srt(cues, output)
    print(f"[{printer._elapsed()}] 완료: 자막 {len(cues)}개 → {output}", file=sys.stderr)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="clipcaption-engine", description="자막 엔진 (명령줄)")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("status", help="준비 상태 확인").set_defaults(func=cmd_status)

    p_install = sub.add_parser("install", help="AI 엔진 환경 만들기")
    p_install.add_argument("engine", choices=sorted(envs.ENGINE_ENVS))
    p_install.add_argument("-v", "--verbose", action="store_true", help="설치 과정 자세히 보기")
    p_install.set_defaults(func=cmd_install)

    p_tr = sub.add_parser("transcribe", help="영상·오디오 파일 → SRT 자막")
    p_tr.add_argument("media", help="영상 또는 오디오 파일")
    p_tr.add_argument("-o", "--output", help="저장할 SRT 경로 (기본: 원본과 같은 폴더, 원본이름.srt)")
    p_tr.add_argument("--engine", default="whisperx", choices=sorted(MODELS))
    p_tr.add_argument("--model", default=DEFAULT_MODEL, help=f"모델 크기 (기본 {DEFAULT_MODEL}): " + ", ".join(MODELS["whisperx"]))
    p_tr.add_argument("--language", type=parse_language, default=None, help="언어 코드 (ko, en, ja …). 기본: 자동 감지")
    p_tr.add_argument("--start", type=parse_time, help="이 시간부터만 (예: 1:30)")
    p_tr.add_argument("--end", type=parse_time, help="이 시간까지만 (예: 2:00)")
    p_tr.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    p_tr.add_argument("--max-chars", type=int, default=None, help="줄당 최대 글자 수 (기본: 언어별 값)")
    p_tr.add_argument("--max-lines", type=int, default=2, help="자막 하나의 최대 줄 수 (기본 2)")
    p_tr.add_argument("--json", help="인식 결과(단어별 시간)를 JSON 으로도 저장")
    p_tr.set_defaults(func=cmd_transcribe)
    return parser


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
    except (TranscribeError, envs.EngineEnvError) as error:
        print(f"오류: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\n취소했습니다.", file=sys.stderr)
        return 130


if __name__ == "__main__":
    sys.exit(main())
