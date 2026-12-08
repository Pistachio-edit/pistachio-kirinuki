"""자막 옵션 (SPEC.md 4.1) — 기본값과 허용 범위를 이 파일 한 곳에서 정한다.

인식 결과(단어별 시간)를 자막 블록으로 만드는 옵션이다. AI 를 다시 돌리지 않고 이 옵션만 바꿔
자막을 다시 만들 수 있다 (명령줄 rebuild, 9단계 미리보기).
인식 자체에 쓰는 옵션(언어)은 engine/transcribe.py 의 TranscribeRequest 에 있다.

GUI(9단계)·Premiere 플러그인(11단계)·프리셋(3-2단계)이 모두 이 모양을 쓴다.
JSON 으로 주고받을 때는 to_dict() / from_dict().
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
    "keep_period", "keep_comma", "keep_question", "keep_exclamation",
    "natural_breaks", "balance_lines", "sentence_split", "chain",
}


@dataclass(frozen=True)
class CueOptions:
    # ── 문장부호: 각각 넣기(True) / 빼기(False) ──
    keep_period: bool = True
    keep_comma: bool = True
    keep_question: bool = True
    keep_exclamation: bool = True

    # ── 글자 수·줄 수 ──
    max_chars_per_line: int | None = None  # None → 언어별 기본값 (cues.default_max_chars)
    max_lines: int = 2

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

    def __post_init__(self) -> None:
        for name in _BOOL_FIELDS:
            if not isinstance(getattr(self, name), bool):
                raise OptionError(f"{name} 은(는) 켜기/끄기(true/false) 값이어야 합니다.")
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


def _fmt(value: float) -> str:
    return str(int(value)) if float(value).is_integer() else str(value)
