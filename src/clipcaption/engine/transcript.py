"""AI 엔진이 돌려준 인식 결과 (엔진 공통 모양).

실행 방식(faster-whisper / whisper.cpp / mlx-whisper 등)이 무엇이든 결과는 이 모양으로 맞춘다.
자막 블록 나누기·후처리·내보내기는 이 모양만 보고 동작한다 (SPEC.md 4.1).
시간은 모두 원본 파일 기준 초.
"""

from __future__ import annotations

import unicodedata
from dataclasses import asdict, dataclass, field

# 단어 사이에 띄어쓰기를 하지 않는 언어 (WhisperX 기준) — 글자 하나가 '단어'로 온다
LANGUAGES_WITHOUT_SPACES = {"ja", "zh", "yue", "th", "lo", "my"}

# 인식 결과 저장 파일(JSON)의 형식 번호. 모양을 바꾸면 올린다.
TRANSCRIPT_FORMAT = 1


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

    @property
    def has_time(self) -> bool:
        return self.start is not None and self.end is not None


@dataclass
class Segment:
    start: float | None
    end: float | None
    text: str
    words: list[Word] = field(default_factory=list)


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
            Segment(
                start=add(s.start), end=add(s.end), text=s.text,
                words=[Word(w.text, add(w.start), add(w.end), w.score) for w in s.words],
            )
            for s in self.segments
        ]
        speech = [(add(a), add(b)) for a, b in self.speech]
        return Transcript(self.language, segments, self.engine, self.model, self.aligned, dict(self.info), speech,
                          self.keyframe_offset)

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
                words=[Word(str(w.get("text", "")), w.get("start"), w.get("end"), w.get("score"))
                       for w in s.get("words", [])],
            )
            for s in data["segments"]
        ]
        return cls(
            language=data.get("language"), segments=segments, engine=data.get("engine", ""),
            model=data.get("model", ""), aligned=bool(data.get("aligned")), info=dict(data.get("info") or {}),
            speech=[(float(a), float(b)) for a, b in data.get("speech", [])],
            keyframe_offset=None if data.get("keyframe_offset") is None else float(data["keyframe_offset"]),
        )

    @classmethod
    def from_worker_output(cls, data: dict) -> Transcript:
        segments = [
            Segment(
                start=s.get("start"), end=s.get("end"), text=clean_text(s.get("text", "")),
                words=[
                    Word(clean_text(w.get("word", "")), w.get("start"), w.get("end"), w.get("score"))
                    for w in s.get("words", [])
                ],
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
        )
