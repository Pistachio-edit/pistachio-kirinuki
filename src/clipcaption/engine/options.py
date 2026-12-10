"""자막 옵션 (SPEC.md 4.1) — 기본값과 허용 범위를 이 파일 한 곳에서 정한다.

- CueOptions: 인식 결과(단어별 시간)를 자막 블록으로 만드는 옵션 (텍스트 정리·문장부호·줄바꿈·타이밍).
  AI 를 다시 돌리지 않고 이 옵션만 바꿔 자막을 다시 만들 수 있다 (명령줄 rebuild, 9단계 미리보기).
- RecognitionOptions: AI 가 받아 적을 때 쓰는 옵션 (화자 구분 켜기, 고급 옵션: 음성 감지 민감도, 인식 힌트 문장).
  바꾸면 다시 받아 적어야 한다. 언어는 파일마다 고르므로 engine/transcribe.py 의 TranscribeRequest 에 있다.

GUI(9단계)·Premiere 플러그인(11단계)·프리셋(engine/presets.py)이 모두 이 모양을 쓴다.
JSON 으로 주고받을 때는 to_dict() / from_dict(). 화면에 보일 이름은 OPTION_LABELS / CHOICE_LABELS.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from fractions import Fraction

# 프레임 맞춤에 고를 수 있는 프레임레이트 (SPEC.md 4.1 타이밍). 29.97 같은 값은 정확히 30000/1001.
FRAME_RATES: dict[str, Fraction] = {
    "23.976": Fraction(24000, 1001),
    "24": Fraction(24),
    "25": Fraction(25),
    "29.97": Fraction(30000, 1001),
    "30": Fraction(30),
    "50": Fraction(50),
    "59.94": Fraction(60000, 1001),
    "60": Fraction(60),
}
# 프레임 맞춤을 끄면 '최소 간격' 의 1프레임을 이 값으로 계산한다
DEFAULT_GAP_FPS = Fraction(30)

# 문장부호 옵션 이름 → 부호 (빼기 옵션 하나가 같은 종류의 일본어·중국어 부호도 함께 뺀다 — punctuation.py)
PUNCTUATION_OPTIONS = {"keep_period": ".", "keep_comma": ",", "keep_question": "?", "keep_exclamation": "!"}


# 고르는 옵션의 값 (텍스트 정리 — SPEC.md 4.1 '텍스트 정리')
PROFANITY_MODES = ("off", "mask", "remove")  # 비속어: 끄기 / ***로 가리기 / 삭제
NUMBER_STYLES = ("keep", "digits", "hangul")  # 숫자 표기: 그대로 / 아라비아 숫자로 / 한글로 (한국어만)
SOUND_TAG_MODES = ("keep", "remove")  # 소리 태그 (웃음)·[음악]: 유지 / 제거
SPEAKER_LABEL_MODES = ("off", "prefix")  # 화자 표시: 표시 안 함 / 자막 앞에 [화자1] (SPEC.md 4.1 화자)
# 대본을 쓰는 방법 (SPEC.md 4.1 '대본 파일 참고', 6단계): 대본 그대로 사용 / 대본 참고 교정. 대본 파일은 파일마다 넣는다
SCRIPT_MODES = ("use", "correct")

# 고급 옵션 (SPEC.md 4.1 '고급 옵션').
# '정확도/속도' 옵션은 없다: 늘 가장 정확한 설정(Whisper 가 후보 5개를 비교, workers/whisperx_worker.py
# BEAM_SIZE)으로 받아 적는다 — 정확도 우선 (SPEC.md 3장, 2026-12-09 사용자 결정으로 '빠르게'·'균형' 뺌).
# 음성 감지 민감도 → 말소리 구간 감지(VAD)의 시작·끝 기준값. 낮을수록 작은 소리까지 말소리로 잡는다.
# '보통' 은 WhisperX 기본값 (2단계부터 쓰던 값)
SPEECH_SENSITIVITY_VAD = {"low": (0.65, 0.5), "normal": (0.5, 0.363), "high": (0.35, 0.25)}
MAX_HINT_CHARS = 200  # 인식 힌트 문장 최대 글자 수 (Whisper 는 힌트를 약 220 토큰까지만 본다)

_CHOICES: dict[str, tuple[str, tuple[str, ...]]] = {
    "profanity": ("비속어 필터", PROFANITY_MODES),
    "numbers": ("숫자 표기", NUMBER_STYLES),
    "sound_tags": ("소리 태그", SOUND_TAG_MODES),
    "speaker_labels": ("화자 표시", SPEAKER_LABEL_MODES),
    "script_mode": ("대본 쓰는 방법", SCRIPT_MODES),
}

# 화면·명령줄에 보일 이름 (GUI 9단계도 이것을 쓴다)
OPTION_LABELS: dict[str, str] = {
    "remove_fillers": "추임새 제거",
    "remove_repeats": "반복어 제거",
    "profanity": "비속어 필터",
    "apply_replacements": "찾아 바꾸기 목록 적용",
    "numbers": "숫자 표기",
    "sound_tags": "소리 태그",
    "keep_period": "마침표(.) 넣기",
    "keep_comma": "쉼표(,) 넣기",
    "keep_question": "물음표(?) 넣기",
    "keep_exclamation": "느낌표(!) 넣기",
    "max_chars_per_line": "줄당 최대 글자 수",
    "max_lines": "자막당 최대 줄 수",
    "long_lines": "한 줄 길게 (대본 영상)",
    "natural_breaks": "자연스러운 줄바꿈",
    "balance_lines": "줄 길이 균형",
    "sentence_split": "문장 단위 분리",
    "shortform_words": "숏폼 모드(단어 수)",
    "pause_split": "말이 끊기면 새 자막(초)",
    "lead_in_ms": "앞 여분(ms)",
    "lead_out_ms": "뒤 여분(ms)",
    "chain": "이어 붙이기",
    "chain_max_gap": "이어 붙이기 간격(초)",
    "fps": "프레임 맞춤",
    "min_gap_frames": "최소 간격(프레임)",
    "max_cps": "읽기 속도 제한(초당 글자 수)",
    "min_duration": "최소 표시 시간(초)",
    "max_duration": "최대 표시 시간(초)",
    "speaker_labels": "화자 표시",
    "speaker_split": "화자가 바뀌면 새 자막",
    "speaker_dash": "대시 표시 (대화)",
    "script_mode": "대본 쓰는 방법",
    "script_adlibs": "애드리브 남기기 (대본 그대로 사용)",
    "diarize": "화자 구분",
    "speech_sensitivity": "음성 감지 민감도",
    "hint": "인식 힌트 문장",
}
CHOICE_LABELS: dict[str, dict[str, str]] = {
    "profanity": {"off": "끄기", "mask": "***로 가리기", "remove": "삭제"},
    "numbers": {"keep": "그대로", "digits": "아라비아 숫자로", "hangul": "한글로"},
    "sound_tags": {"keep": "유지", "remove": "제거"},
    "speaker_labels": {"off": "표시 안 함", "prefix": "자막 앞에 [화자1]"},
    "script_mode": {"use": "대본 그대로 사용", "correct": "대본 참고 교정"},
    "speech_sensitivity": {"low": "낮음 (게임 소리·잡음을 덜 잡음)", "normal": "보통",
                           "high": "높음 (작은 목소리까지 잡음)"},
}


class OptionError(ValueError):
    """옵션 값이 허용 범위를 벗어났을 때 (메시지는 사용자에게 그대로 보여 줄 수 있는 문장)"""


# 숫자 옵션의 허용 범위: 이름 → (화면 이름, 최소, 최대)
_RANGES: dict[str, tuple[str, float, float]] = {
    "max_chars_per_line": ("줄당 최대 글자 수", 1, 100),
    "max_lines": ("자막당 최대 줄 수", 1, 3),
    "shortform_words": ("숏폼 단어 수", 1, 3),
    "pause_split": ("말이 끊기면 새 자막(초)", 0.2, 5),
    "lead_in_ms": ("앞 여분(ms)", 0, 2000),
    "lead_out_ms": ("뒤 여분(ms)", 0, 2000),
    "chain_max_gap": ("이어 붙이기 간격(초)", 0.1, 5),
    "min_gap_frames": ("최소 간격(프레임)", 0, 12),
    "max_cps": ("읽기 속도 제한(초당 글자 수)", 5, 40),
    "min_duration": ("최소 표시 시간(초)", 0, 5),
    "max_duration": ("최대 표시 시간(초)", 1, 20),
}
_INT_FIELDS = {"max_chars_per_line", "max_lines", "shortform_words", "lead_in_ms", "lead_out_ms", "min_gap_frames"}
_BOOL_FIELDS = {
    "remove_fillers", "remove_repeats", "apply_replacements",
    "keep_period", "keep_comma", "keep_question", "keep_exclamation",
    "natural_breaks", "balance_lines", "sentence_split", "chain", "speaker_split", "speaker_dash", "script_adlibs",
    "long_lines",
}


@dataclass(frozen=True)
class CueOptions:
    # ── 텍스트 정리 (engine/textclean.py, 목록은 engine/textlists.py) ──
    remove_fillers: bool = False  # 추임새("음", "어") 빼기 — 끝이 ? ! 인 것("어?")은 반응이라 남긴다
    remove_repeats: bool = False  # 말 더듬 정리: "뭐 뭐 뭐" → "뭐", "그 그 그래서" → "그래서"
    profanity: str = "off"  # 비속어: off / mask(***) / remove
    apply_replacements: bool = True  # 찾아 바꾸기 목록 적용 (목록이 비어 있으면 바뀌는 것 없음)
    numbers: str = "keep"  # 숫자 표기: keep / digits("삼십 분" → "30분") / hangul("30분" → "삼십 분"). 한국어만
    sound_tags: str = "keep"  # 소리 태그 (웃음)·[음악]·♪: keep / remove

    # ── 문장부호: 각각 넣기(True) / 빼기(False) ──
    # 2026-12-10 사용자 결정: 모든 프리셋 기본 마침표 없음 (넷플릭스 한국어 자막처럼). 켜면 넣는다
    keep_period: bool = False
    keep_comma: bool = True
    keep_question: bool = True
    keep_exclamation: bool = True

    # ── 글자 수·줄 수 ──
    max_chars_per_line: int | None = None  # None → 언어별 기본값 (cues.default_max_chars)
    max_lines: int = 1  # 2026-12-10 사용자 결정: 모든 프리셋 기본 한 줄 (원하면 2~3줄)
    # 줄당 최대 글자 수가 '언어별 기본값'일 때 한국어·일본어·중국어의 한 줄을 길게 (한국어 16 → 24자 — cues.py).
    # 대본 영상은 말이 길게 이어져 16자면 너무 잘게 나뉜다 (2026-12-10 사용자 확인). 다른 언어는 원래 한 줄 42자
    long_lines: bool = False

    # ── 줄바꿈 ──
    natural_breaks: bool = True  # 끊기 좋은 자리를 골라 줄을 바꾼다 (linebreak.py)
    balance_lines: bool = True  # 두 줄 이상이면 줄 길이를 비슷하게 (끄면 윗줄부터 채움)
    sentence_split: bool = True  # 한 자막에 한 문장만
    shortform_words: int | None = None  # 숏폼 모드: 자막 하나에 N단어(1~3) 또는 N×4자 이하, 한 줄. None = 꺼짐
    pause_split: float = 1.0  # 말 사이가 이 초 이상 비면 새 자막

    # ── 타이밍 ──
    lead_in_ms: int = 0  # 자막이 말소리보다 먼저 나타나는 시간
    lead_out_ms: int = 0  # 자막이 말이 끝난 뒤 남아 있는 시간
    chain: bool = False  # 이어 붙이기: 자막 끝을 다음 자막 시작까지 늘림
    chain_max_gap: float = 0.5  # 이 초 이하로 비어 있을 때만 이어 붙임
    fps: str | None = None  # 프레임 맞춤 ("29.97" 등 FRAME_RATES 의 이름). None = 꺼짐
    min_gap_frames: int = 0  # 자막 사이 최소 틈 (프레임)
    max_cps: float | None = None  # 읽기 속도 제한: 초당 최대 글자 수. None = 꺼짐
    # 자막이 최소 이 초는 보이게 (다음 자막과 겹치지 않는 범위에서). 단어 정렬은 단어를 0.2초 안팎으로
    # 짧게 잡아서, 이게 없으면 짧은 말("오케이")의 자막이 읽기도 전에 사라진다 (2단계).
    min_duration: float = 1.0
    max_duration: float = 7.0

    # ── 화자 (화자 구분을 켜고 받아 적은 결과에만 — SPEC.md 4.1 화자, 5단계) ──
    speaker_labels: str = "off"  # 화자 표시: off / prefix (자막 앞에 "[화자1] ", 한 자막 안에서 바뀌면 그 자리에도)
    speaker_split: bool = True  # 화자가 바뀌면 새 자막 (서로 다른 화자의 말을 한 자막에 섞지 않음)
    speaker_dash: bool = False  # 대시 표시: 짧게 주고받는 두 화자의 말을 한 자막에 "- 안녕\n- 반가워" 로

    # ── 대본 (대본 파일을 넣었을 때만 — SPEC.md 4.1 '대본 파일 참고', 6단계. 대본 파일은 파일마다 넣는다) ──
    # use: 말한 대본 문장은 대본 글을 그대로 쓰고 시간만 말소리에 맞춤, 대본에 없는 말은 뺌 / correct: 받아 적은 글에서
    # 발음이 비슷하게 틀린 낱말만 대본 글로 고침 (대본에 없는 말은 받아 적은 대로). 말하지 않은 대본 문장은 건너뜀
    script_mode: str = "correct"
    # 대본 그대로 사용에서 대본에 없는 4음절 이상 말(애드리브)을 받아 적은 대로 남긴다 (끄면 대본 글만 — 사용자 결정)
    script_adlibs: bool = False

    def __post_init__(self) -> None:
        for name, (label, allowed) in _CHOICES.items():
            if getattr(self, name) not in allowed:
                raise OptionError(f"{label} 은(는) {' / '.join(allowed)} 중 하나여야 합니다: {getattr(self, name)!r}")
        for name in _BOOL_FIELDS:
            if not isinstance(getattr(self, name), bool):
                raise OptionError(f"{OPTION_LABELS.get(name, name)} 은(는) 켜기/끄기(true/false) 값이어야 합니다.")
        for name, (label, low, high) in _RANGES.items():
            value = getattr(self, name)
            if value is None and name in ("max_chars_per_line", "shortform_words", "max_cps"):
                continue
            is_number = isinstance(value, (int, float)) and not isinstance(value, bool)
            if not is_number or (name in _INT_FIELDS and value != int(value)):
                kind = "정수" if name in _INT_FIELDS else "숫자"
                raise OptionError(f"{label} 은(는) {kind}여야 합니다: {value!r}")
            if not low <= value <= high:
                raise OptionError(f"{label} 은(는) {_fmt(low)}~{_fmt(high)} 사이여야 합니다: {_fmt(value)}")
            if name in _INT_FIELDS:
                object.__setattr__(self, name, int(value))
        if isinstance(self.fps, (int, float)) and not isinstance(self.fps, bool):  # 29.97 처럼 숫자로 줘도 된다
            match = [name for name, rate in FRAME_RATES.items() if abs(float(rate) - self.fps) < 0.01]
            object.__setattr__(self, "fps", match[0] if match else str(self.fps))
        if self.fps is not None and self.fps not in FRAME_RATES:
            raise OptionError(f"프레임레이트는 {' / '.join(FRAME_RATES)} 중 하나여야 합니다: {self.fps}")
        if self.max_duration < self.min_duration:
            raise OptionError("최대 표시 시간은 최소 표시 시간보다 짧을 수 없습니다.")

    # ── 계산에 쓰는 값 ──

    @property
    def removed_marks(self) -> frozenset[str]:
        """빼기로 한 문장부호 ('.', ',', '?', '!')"""
        return frozenset(mark for name, mark in PUNCTUATION_OPTIONS.items() if not getattr(self, name))

    @property
    def frame_rate(self) -> Fraction | None:
        return FRAME_RATES[self.fps] if self.fps else None

    @property
    def min_gap(self) -> float:
        """최소 간격(초)"""
        return float(self.min_gap_frames / (self.frame_rate or DEFAULT_GAP_FPS))

    # ── JSON ──

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> CueOptions:
        """JSON 에서 읽은 dict → 옵션. 모르는 이름은 무시한다 (새 버전에서 저장한 프리셋을 읽을 때)."""
        if not isinstance(data, dict):
            raise OptionError("옵션은 이름: 값 목록이어야 합니다.")
        names = {f.name for f in fields(cls)}
        return cls(**{key: value for key, value in data.items() if key in names})


@dataclass(frozen=True)
class RecognitionOptions:
    """AI 가 받아 적을 때 쓰는 옵션: 화자 구분 켜기(간단 모드에도 보임 — SPEC.md 4.4)와
    고급 옵션(음성 감지 민감도·인식 힌트 — SPEC.md 4.1 '고급 옵션', 화면에서는 기본으로 숨김)."""

    speech_sensitivity: str = "normal"  # 음성 감지 민감도 low / normal / high (SPEECH_SENSITIVITY_VAD)
    hint: str = ""  # 인식 힌트 문장: 영상 주제·용어 (Whisper 의 initial prompt)
    # 화자 구분 (WhisperX + pyannote, Hugging Face 토큰 필요 — SPEC.md 4.1 화자분리). 토큰이 없으면 화자 없이 만든다
    diarize: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.diarize, bool):
            raise OptionError("화자 구분은 켜기/끄기(true/false) 값이어야 합니다.")
        if self.speech_sensitivity not in SPEECH_SENSITIVITY_VAD:
            raise OptionError(
                f"음성 감지 민감도는 {' / '.join(SPEECH_SENSITIVITY_VAD)} 중 하나여야 합니다: {self.speech_sensitivity!r}"
            )
        if not isinstance(self.hint, str):
            raise OptionError("인식 힌트 문장은 글자여야 합니다.")
        hint = " ".join("".join(c if c.isprintable() else " " for c in self.hint).split())  # 줄바꿈·제어 문자 → 띄어쓰기
        if len(hint) > MAX_HINT_CHARS:
            raise OptionError(f"인식 힌트 문장은 {MAX_HINT_CHARS}자까지 쓸 수 있습니다 (지금 {len(hint)}자).")
        object.__setattr__(self, "hint", hint)

    @property
    def vad_thresholds(self) -> tuple[float, float]:
        """말소리 구간 감지의 (시작, 끝) 기준값"""
        return SPEECH_SENSITIVITY_VAD[self.speech_sensitivity]

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> RecognitionOptions:
        if not isinstance(data, dict):
            raise OptionError("옵션은 이름: 값 목록이어야 합니다.")
        names = {f.name for f in fields(cls)}
        return cls(**{key: value for key, value in data.items() if key in names})


def changed_fields(options, base) -> list[str]:
    """두 옵션(같은 종류)에서 값이 다른 옵션 이름 (프리셋에서 바꾼 것 '변경됨' 표시 — SPEC.md 4.4)"""
    return [f.name for f in fields(options) if getattr(options, f.name) != getattr(base, f.name)]


def describe_value(name: str, value) -> str:
    """옵션 값을 사람이 읽을 글로 (명령줄 preset show, GUI 9단계)"""
    if name in CHOICE_LABELS:
        return CHOICE_LABELS[name].get(value, str(value))
    if isinstance(value, bool):
        return "켜기" if value else "끄기"
    if value is None:
        return "언어별 기본값" if name == "max_chars_per_line" else "끄기"
    if value == "":
        return "(없음)"
    return _fmt(value) if isinstance(value, (int, float)) else str(value)


def _fmt(value: float) -> str:
    return str(int(value)) if float(value).is_integer() else str(value)
