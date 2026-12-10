"""AI 엔진이 돌려준 인식 결과 (엔진 공통 모양).

실행 방식(faster-whisper / whisper.cpp / mlx-whisper 등)이 무엇이든 결과는 이 모양으로 맞춘다.
자막 블록 나누기·후처리·내보내기는 이 모양만 보고 동작한다 (SPEC.md 4.1).
시간은 모두 원본 파일 기준 초.
"""

from __future__ import annotations

import unicodedata
from dataclasses import asdict, dataclass, field, replace

# 단어 사이에 띄어쓰기를 하지 않는 언어 (WhisperX 기준) — 글자 하나가 '단어'로 온다
LANGUAGES_WITHOUT_SPACES = {"ja", "zh", "yue", "th", "lo", "my"}

# 인식 결과 저장 파일(JSON)의 형식 번호. 모양을 바꾸면 올린다.
# 1: 2~4단계. 2: 5단계 — 단어·문장의 말소리 확률(vad), 다시 듣기 후보(relisten), 화자 구분(speaker_turns).
#    예전 프로그램이 2를 읽으면 다시 듣기 후보를 거르지 못해 지어낸 말까지 자막이 되므로 번호를 올렸다.
# 3: 6단계 — 함께 넣은 대본(script: 대본 문장과 대본 글에 맞춘 단어 시간). 예전 프로그램은 대본을 모르고 지나치므로 올렸다.
# 4: 6단계 사용자 확인 — 목소리 크기(voice: 자막 시작·끝을 목소리에 맞추고, 소리 없는 곳에 붙은 낱말을 뺀다),
#    다시 읽기 조각(문장의 retake_of).
#    예전 프로그램은 모르고 지나쳐 자막 시간이 달라지므로 올렸다.
#    새 프로그램은 1~3도 읽는다 (그 결과에는 말소리 확률·후보·화자·대본·목소리 크기가 없을 수 있음).
TRANSCRIPT_FORMAT = 4

# Whisper 가 매긴 값 (다시 듣기 후보를 고를 때 쓴다 — engine/speechcheck.py)
CONFIDENCE_KEYS = ("avg_logprob", "no_speech_prob", "compression_ratio", "language_prob")


def clean_text(text: str) -> str:
    """AI 가 낸 글자에서 깨진 글자를 뺀다. Whisper 는 한 글자를 여러 조각으로 내다가 중간에 끊기면
    '�'(깨진 글자)를 남길 때가 있다 (2단계 테스트 영상: "뭐뭐뭐뭐뭐뭐뭐뭐�"). 보이지 않는 제어 문자도 뺀다."""
    return "".join(c for c in str(text or "") if c != "\ufffd" and (c in "\n\t" or unicodedata.category(c) != "Cc"))


@dataclass
class Word:
    text: str
    start: float | None = None  # 정렬에 실패한 단어(숫자·기호 등)는 시간이 없을 수 있다
    end: float | None = None
    score: float | None = None  # AI 신뢰도 0~1 (불확실한 단어 표시용, 9단계)
    # 이 단어 자리에서 '말소리일 확률'의 가장 큰 값 0~1 (음성 구간 감지 — 5단계). 모르면 None (예전 결과)
    vad: float | None = None

    @property
    def has_time(self) -> bool:
        return self.start is not None and self.end is not None


@dataclass
class Segment:
    start: float | None
    end: float | None
    text: str
    words: list[Word] = field(default_factory=list)
    vad: float | None = None  # 문장 자리에서 말소리일 확률의 가장 큰 값 (모르면 None)
    # 다시 듣기 후보인가 (5단계 — 말소리인데 받아 적지 못한 곳을 따로 다시 받아 적은 것). 쓸지는 speechcheck.py 가 정한다
    relisten: bool = False
    # Whisper 가 매긴 값 (다시 듣기 후보만): avg_logprob, no_speech_prob, compression_ratio,
    # language_prob (그 자리 말소리가 자막 언어일 확률 — 긴 말만)
    confidence: dict = field(default_factory=dict)
    # 다시 읽기 조각 (6단계): 이 시각에 시작한 받아 적은 문장을 끊긴 곳마다 나눠 다시 받아 적은 것. Whisper 는 같은 말을
    # 끊고 다시 읽으면 한 번만 적고 단어 하나를 두 번 읽은 곳에 늘여 붙인다 — 쓸지는 speechcheck.py 가 정한다
    retake_of: float | None = None


@dataclass
class ScriptPiece:
    """대본 문장(또는 그 일부)을 말한 자리에서 WhisperX 정렬 모델로 맞춘 대본 글의 단어 시간 (6단계).
    받아 적을 때 한 번 맞춰 저장해 두고, 자막을 만들 때(engine/script.py) 같은 문장·같은 글이면 쓴다."""

    sentence: int  # 대본의 몇 번째 문장인가 (0부터)
    text: str  # 맞춘 대본 글
    start: float  # 맞춘 범위
    end: float
    words: list[Word] = field(default_factory=list)  # 대본 글의 낱말과 시간 (못 맞춘 낱말은 시간 없음)


@dataclass
class Script:
    """받아 적을 때 함께 넣은 대본 (SPEC.md 4.1 '대본 파일 참고', 6단계). 읽기·맞춰 보기는 engine/script.py."""

    name: str  # 대본 파일 이름 (보여 주기용 — 폴더 경로는 넣지 않는다)
    sentences: list[str]  # 지문·화자 이름 등을 뺀 대본 문장 (차례대로)
    pieces: list[ScriptPiece] = field(default_factory=list)  # 대본 글에 맞춘 단어 시간 (없으면 받아 적은 말의 시간을 옮겨 씀)

    def shifted(self, offset: float) -> Script:
        def add(value: float | None) -> float | None:
            return None if value is None else round(value + offset, 3)

        pieces = [replace(p, start=add(p.start), end=add(p.end),
                          words=[replace(w, start=add(w.start), end=add(w.end)) for w in p.words])
                  for p in self.pieces]
        return Script(self.name, list(self.sentences), pieces)

    @classmethod
    def from_dict(cls, data) -> Script | None:
        if not isinstance(data, dict):
            return None
        pieces = [
            ScriptPiece(int(p.get("sentence", 0)), str(p.get("text", "")), float(p.get("start", 0.0)),
                        float(p.get("end", 0.0)),
                        [Word(str(w.get("text", "")), w.get("start"), w.get("end"), w.get("score"))
                         for w in p.get("words", [])])
            for p in data.get("pieces", []) or []
        ]
        return cls(str(data.get("name", "")), [str(x) for x in data.get("sentences", []) or []], pieces)


@dataclass
class VoiceLevels:
    """목소리 대역(150~4000Hz)의 소리 크기 — step 초마다 dB 한 값 (6단계 사용자 확인: 단어 정렬은 목소리보다 보통
    0.03초 늦게 시작하고 0.15초 일찍 끝난다. 자막 시작·끝을 실제 목소리에 맞출 때 쓴다 — engine/voice.py).
    levels: 값마다 1바이트(dB + 100, 0 = -100dB 이하)를 base64 글자로 (11분 영상에 약 90KB)"""

    start: float  # 첫 값의 시각 (원본 파일 기준 초 — 값마다 그 소리 조각의 가운데)
    step: float
    levels: str

    def shifted(self, offset: float) -> VoiceLevels:
        return VoiceLevels(round(self.start + offset, 4), self.step, self.levels)

    @classmethod
    def from_dict(cls, data) -> VoiceLevels | None:
        if not isinstance(data, dict) or not data.get("levels") or not data.get("step"):
            return None
        return cls(float(data.get("start") or 0.0), float(data["step"]), str(data["levels"]))


@dataclass
class Transcript:
    language: str | None  # 자막 글자의 언어 (영어 번역이면 "en")
    segments: list[Segment]
    engine: str = ""
    model: str = ""
    aligned: bool = False  # 단어 단위 시간 정렬을 했는가
    # 장치, 버전 등 참고 정보. 영어 번역이면 info["task"] == "translate", info["source_language"] = 말소리의 언어
    info: dict = field(default_factory=dict)
    # 음성 구간 감지(VAD)가 찾은 '말소리가 있는 구간' [(시작, 끝), …] — 시간 순서, 겹침 없음. 모르면 빈 목록
    speech: list[tuple[float, float]] = field(default_factory=list)
    # 첫 영상 키프레임 시각(초) — Premiere 는 여기를 0초로 삼고 앞부분을 버린다 (SPEC.md 4.3).
    # 영상이 없으면 0, 모르면 None (2단계에서 저장한 결과 등). build_cues(cut_front=…) 로 Premiere용 자막을 만든다
    keyframe_offset: float | None = None
    # 화자 구분 결과 [(시작, 끝, "SPEAKER_00"), …] — 시간 순서, 겹침 없음. 화자 구분을 하지 않았으면 None (5단계)
    speaker_turns: list[tuple[float, float, str]] | None = None
    # 함께 넣은 대본 (6단계). 없으면 None — 자막을 만들 때 대본을 쓰는 방법은 CueOptions.script_mode
    script: Script | None = None
    # 목소리 크기 (형식 4). 모르면 None — 자막 시간은 단어 시간 그대로
    voice: VoiceLevels | None = None

    @property
    def diarized(self) -> bool:
        """화자 구분을 한 결과인가"""
        return self.speaker_turns is not None

    @property
    def translated(self) -> bool:
        """영어 번역 자막인가 (단어 시간 없이 문장 시간만 있다 — SPEC.md 4.1 번역)"""
        return self.info.get("task") == "translate"

    @property
    def joins_without_spaces(self) -> bool:
        return (self.language or "") in LANGUAGES_WITHOUT_SPACES

    def shifted(self, offset: float) -> Transcript:
        """모든 시간에 offset 초를 더한 사본 (구간만 처리했을 때 원본 파일 기준으로 맞춘다)"""

        def add(value: float | None) -> float | None:
            return None if value is None else round(value + offset, 3)

        segments = [
            replace(s, start=add(s.start), end=add(s.end),
                    words=[replace(w, start=add(w.start), end=add(w.end)) for w in s.words],
                    confidence=dict(s.confidence), retake_of=add(s.retake_of))
            for s in self.segments
        ]
        speech = [(add(a), add(b)) for a, b in self.speech]
        turns = None if self.speaker_turns is None else [(add(a), add(b), who) for a, b, who in self.speaker_turns]
        script = None if self.script is None else self.script.shifted(offset)
        voice = None if self.voice is None else self.voice.shifted(offset)
        return Transcript(self.language, segments, self.engine, self.model, self.aligned, dict(self.info), speech,
                          self.keyframe_offset, turns, script, voice)

    # ── 저장·불러오기: 인식 결과를 저장해 두면 AI 를 다시 돌리지 않고 옵션만 바꿔 자막을 다시 만든다 ──

    def to_dict(self) -> dict:
        return {"format": TRANSCRIPT_FORMAT, **asdict(self)}

    @classmethod
    def from_dict(cls, data: dict) -> Transcript:
        """to_dict() 로 저장한 것 (2단계 --json 으로 저장한 것도 읽힌다)"""
        if not isinstance(data, dict) or not isinstance(data.get("segments"), list):
            raise ValueError("인식 결과 파일이 아닙니다 (segments 가 없음).")
        if int(data.get("format") or 1) > TRANSCRIPT_FORMAT:
            raise ValueError("더 새 버전에서 저장한 인식 결과입니다. 프로그램을 업데이트하세요.")
        segments = [
            Segment(
                start=s.get("start"), end=s.get("end"), text=str(s.get("text", "")),
                words=[Word(str(w.get("text", "")), w.get("start"), w.get("end"), w.get("score"), w.get("vad"))
                       for w in s.get("words", [])],
                vad=s.get("vad"), relisten=bool(s.get("relisten")), confidence=dict(s.get("confidence") or {}),
                retake_of=_optional_float(s.get("retake_of")),
            )
            for s in data["segments"]
        ]
        return cls(
            language=data.get("language"), segments=segments, engine=data.get("engine", ""),
            model=data.get("model", ""), aligned=bool(data.get("aligned")), info=dict(data.get("info") or {}),
            speech=[(float(a), float(b)) for a, b in data.get("speech", [])],
            keyframe_offset=None if data.get("keyframe_offset") is None else float(data["keyframe_offset"]),
            speaker_turns=_turns(data.get("speaker_turns")),
            script=Script.from_dict(data.get("script")),
            voice=VoiceLevels.from_dict(data.get("voice")),
        )

    @classmethod
    def from_worker_output(cls, data: dict) -> Transcript:
        segments = [
            Segment(
                start=s.get("start"), end=s.get("end"), text=clean_text(s.get("text", "")),
                words=[
                    Word(clean_text(w.get("word", "")), w.get("start"), w.get("end"), w.get("score"), w.get("vad"))
                    for w in s.get("words", [])
                ],
                vad=s.get("vad"), relisten=bool(s.get("relisten")),
                confidence={k: s[k] for k in CONFIDENCE_KEYS if s.get(k) is not None},
                retake_of=_optional_float(s.get("retake_of")),
            )
            for s in data.get("segments", [])
        ]
        # 참고 정보: 장치(그래픽카드를 못 써 CPU 로 한 단계 포함), 버전, 번역이면 말소리의 언어 (자막 글자의 언어는 language)
        keys = ("device", "devices", "fallbacks", "versions", "align_error", "settings", "task", "source_language")
        info = {k: data[k] for k in keys if data.get(k)}
        speech = [(float(a), float(b)) for a, b in data.get("speech", [])]
        return cls(
            language=data.get("language"), segments=segments, engine=data.get("engine", ""),
            model=data.get("model", ""), aligned=bool(data.get("aligned")), info=info, speech=speech,
            speaker_turns=_turns(data.get("speaker_turns")), voice=VoiceLevels.from_dict(data.get("voice")),
        )


def _turns(data) -> list[tuple[float, float, str]] | None:
    """화자 구분 결과 읽기 (없으면 None — 화자 구분을 하지 않음)"""
    if data is None:
        return None
    return sorted((float(a), float(b), str(who)) for a, b, who in data)


def _optional_float(value) -> float | None:
    try:
        return None if value is None else float(value)
    except (TypeError, ValueError):
        return None
