"""자막 엔진 명령줄 실행 (2단계, 3-1단계 자막 옵션). 화면(GUI)은 9단계, 로컬 서버는 8단계.

    uv run clipcaption-engine status                     # 준비 상태 확인
    uv run clipcaption-engine install whisperx           # 자막 AI(Whisper + WhisperX) 환경 만들기
    uv run clipcaption-engine languages                  # 고를 수 있는 언어 목록
    uv run clipcaption-engine transcribe 영상.mp4        # 같은 폴더에 영상.srt 저장
        [-o 저장할.srt] [--language ko]
        [--start 1:30 --end 2:00] [--json 인식결과.json] [자막 옵션…]
    uv run clipcaption-engine rebuild 인식결과.json      # AI 를 다시 돌리지 않고 자막 옵션만 바꿔 다시 만들기
        [-o 저장할.srt] [자막 옵션…]
transcribe·rebuild 에 --premiere 를 붙이면 Premiere용 (영상이 키프레임으로 시작하지 않아 Premiere가 앞부분을
잘라 내는 파일이면 자막도 그만큼 당김, SPEC.md 4.3).
자막 옵션은 --help 로 볼 수 있다 (SPEC.md 4.1, 기본값은 engine/options.py).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

from clipcaption.common import paths
from clipcaption.engine import audio, envs, languages
from clipcaption.engine.cues import build_cues
from clipcaption.engine.export import default_output_path
from clipcaption.engine.export.srt import write_srt
from clipcaption.engine.options import FRAME_RATES, PUNCTUATION_OPTIONS, CueOptions, OptionError
from clipcaption.engine.transcribe import TranscribeError, TranscribeRequest, transcribe
from clipcaption.engine.transcript import Transcript
from clipcaption.identity import get_identity

STAGE_TEXT = {
    "extract_audio": "소리 뽑는 중",
    "load_model": "AI 모델 불러오는 중",
    "download_model": "모델 내려받는 중 (처음 한 번만 — 몇 GB라 몇 분 걸릴 수 있습니다)",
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
    options = cue_options_from_args(args)  # 오래 걸리는 인식 전에 옵션부터 확인한다
    request = TranscribeRequest(
        media=media, language=args.language, start=args.start, end=args.end, device=args.device,
    )
    printer = ProgressPrinter()
    transcript = transcribe(request, on_event=printer)

    if args.json:
        Path(args.json).write_text(json.dumps(transcript.to_dict(), ensure_ascii=False, indent=1), encoding="utf-8")
    cues = build_cues(transcript, options, cut_front=premiere_cut(transcript, args.premiere))
    output = Path(args.output).expanduser() if args.output else default_output_path(media, ".srt")
    write_srt(cues, output)
    print(f"[{printer._elapsed()}] 완료: 자막 {len(cues)}개 → {output}", file=sys.stderr)
    return 0


def cmd_rebuild(args) -> int:
    source = Path(args.transcript).expanduser()
    if not source.is_file():
        print(f"파일을 찾을 수 없습니다: {source}", file=sys.stderr)
        return 1
    options = cue_options_from_args(args)
    try:
        transcript = Transcript.from_dict(json.loads(source.read_text(encoding="utf-8")))
    except (ValueError, TypeError, AttributeError) as error:
        print(f"인식 결과 파일을 읽지 못했습니다: {error}", file=sys.stderr)
        return 1
    cues = build_cues(transcript, options, cut_front=premiere_cut(transcript, args.premiere))
    output = Path(args.output).expanduser() if args.output else default_output_path(source, ".srt")
    write_srt(cues, output)
    print(f"완료: 자막 {len(cues)}개 → {output}", file=sys.stderr)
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


# ── 자막 옵션 (transcribe·rebuild 공통) ──


def add_cue_option_arguments(parser: argparse.ArgumentParser) -> None:
    d = CueOptions()
    group = parser.add_argument_group("자막 옵션 (SPEC.md 4.1)")
    group.add_argument("--max-chars", type=int, default=None, help="줄당 최대 글자 수 (기본: 언어별 — 한국어 16)")
    group.add_argument("--max-lines", type=int, default=d.max_lines, help=f"자막 하나의 최대 줄 수 (기본 {d.max_lines})")
    group.add_argument("--remove-punctuation", type=parse_punctuation, default=frozenset(), metavar="부호",
                       help='뺄 문장부호 (예: ".," → 마침표·쉼표 빼기, ".,?!" → 모두 빼기)')
    group.add_argument("--no-natural-breaks", action="store_true", help="자연스러운 줄바꿈 끄기 (길이만 보고 나눔)")
    group.add_argument("--no-balance", action="store_true", help="줄 길이 균형 끄기 (윗줄부터 채움)")
    group.add_argument("--no-sentence-split", action="store_true", help="문장 단위 분리 끄기 (짧은 문장을 한 자막에 모음)")
    group.add_argument("--shortform", type=int, default=None, metavar="N", help="숏폼 모드: 자막 하나에 N단어(1~3) 또는 띄어쓰기 뺀 N×4자 이하, 한 줄")
    group.add_argument("--pause-split", type=float, default=d.pause_split, metavar="초",
                       help=f"말이 이 초 이상 끊기면 새 자막 (기본 {d.pause_split})")
    group.add_argument("--lead-in", type=int, default=d.lead_in_ms, metavar="ms", help="앞 여분: 말보다 먼저 나타남 (기본 0)")
    group.add_argument("--lead-out", type=int, default=d.lead_out_ms, metavar="ms", help="뒤 여분: 말이 끝난 뒤 남음 (기본 0)")
    group.add_argument("--chain", action="store_true", help="이어 붙이기: 자막 끝을 다음 자막 시작까지 늘림")
    group.add_argument("--chain-gap", type=float, default=d.chain_max_gap, metavar="초",
                       help=f"이어 붙이기는 간격이 이 초 이하일 때만 (기본 {d.chain_max_gap})")
    group.add_argument("--fps", choices=list(FRAME_RATES), default=None, help="프레임 맞춤 (기본: 끔)")
    group.add_argument("--min-gap", type=int, default=d.min_gap_frames, metavar="프레임", help="자막 사이 최소 틈 (기본 0)")
    group.add_argument("--max-cps", type=float, default=None, metavar="N", help="읽기 속도 제한: 초당 최대 글자 수 (기본: 끔)")
    group.add_argument("--min-duration", type=float, default=d.min_duration, metavar="초",
                       help=f"최소 표시 시간 (기본 {d.min_duration})")
    group.add_argument("--max-duration", type=float, default=d.max_duration, metavar="초",
                       help=f"최대 표시 시간 (기본 {d.max_duration})")
    parser.add_argument("--premiere", action="store_true",
                        help="Premiere용: 영상이 키프레임으로 시작하지 않아 Premiere가 앞부분을 잘라 내면 자막도 그만큼 당김")


def cue_options_from_args(args) -> CueOptions:
    removed = args.remove_punctuation
    return CueOptions(
        **{name: mark not in removed for name, mark in PUNCTUATION_OPTIONS.items()},
        max_chars_per_line=args.max_chars,
        max_lines=args.max_lines,
        natural_breaks=not args.no_natural_breaks,
        balance_lines=not args.no_balance,
        sentence_split=not args.no_sentence_split,
        shortform_words=args.shortform,
        pause_split=args.pause_split,
        lead_in_ms=args.lead_in,
        lead_out_ms=args.lead_out,
        chain=args.chain,
        chain_max_gap=args.chain_gap,
        fps=args.fps,
        min_gap_frames=args.min_gap,
        max_cps=args.max_cps,
        min_duration=args.min_duration,
        max_duration=args.max_duration,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="clipcaption-engine", description="자막 엔진 (명령줄)")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("status", help="준비 상태 확인").set_defaults(func=cmd_status)
    sub.add_parser("languages", help="고를 수 있는 언어 목록").set_defaults(func=cmd_languages)

    p_install = sub.add_parser("install", help="AI 엔진 환경 만들기")
    p_install.add_argument("engine", choices=sorted(envs.ENGINE_ENVS))
    p_install.add_argument("-v", "--verbose", action="store_true", help="설치 과정 자세히 보기")
    p_install.set_defaults(func=cmd_install)

    p_tr = sub.add_parser("transcribe", help="영상·오디오 파일 → SRT 자막")
    p_tr.add_argument("media", help="영상 또는 오디오 파일")
    p_tr.add_argument("-o", "--output", help="저장할 SRT 경로 (기본: 원본과 같은 폴더, 원본이름.srt)")
    p_tr.add_argument("--language", type=parse_language, default=None, help="언어 코드 (ko, en, ja …). 기본: 자동 감지")
    p_tr.add_argument("--start", type=parse_time, help="이 시간부터만 (예: 1:30)")
    p_tr.add_argument("--end", type=parse_time, help="이 시간까지만 (예: 2:00)")
    p_tr.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"],
                      help="개발·시험용. 기본(auto): 컴퓨터에 맞춰 자동 (SPEC.md 3장)")
    p_tr.add_argument("--json", help="인식 결과(단어별 시간)를 JSON 으로도 저장 (rebuild 로 다시 쓸 수 있음)")
    add_cue_option_arguments(p_tr)
    p_tr.set_defaults(func=cmd_transcribe)

    p_re = sub.add_parser("rebuild", help="저장한 인식 결과(JSON)로 자막만 다시 만들기 (AI 를 다시 돌리지 않음)")
    p_re.add_argument("transcript", help="transcribe --json 으로 저장한 인식 결과")
    p_re.add_argument("-o", "--output", help="저장할 SRT 경로 (기본: 인식 결과와 같은 폴더, 같은 이름.srt)")
    add_cue_option_arguments(p_re)
    p_re.set_defaults(func=cmd_rebuild)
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
    except OptionError as error:
        print(f"옵션 오류: {error}", file=sys.stderr)
        return 2
    except (TranscribeError, envs.EngineEnvError) as error:
        print(f"오류: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\n취소했습니다.", file=sys.stderr)
        return 130


if __name__ == "__main__":
    sys.exit(main())
