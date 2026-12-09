"""받아 적은 말 고르기 — 게임 소리 처리와 다시 듣기 (5단계, SPEC.md 3장 · 4.1 '게임 소리 처리').

AI 작업 프로세스(workers/whisperx_worker.py)는 받아 적은 문장과 함께 '다시 듣기 후보'(relisten)를 돌려준다
(말소리 구간인데 받아 적은 말이 없는 곳을 따로 다시 받아 적은 것). 자막을 만들기 전에 여기서 쓸 문장을 고른다.
AI 를 다시 돌리지 않고 바꿀 수 있다 (rebuild, 9단계 미리보기).

  1. 말소리가 없는 곳의 말 빼기 — 문장 자리에서 '말소리일 확률'(음성 구간 감지)이 NO_SPEECH 보다 낮으면 뺀다.
     배경음악·효과음만 있는 곳에서 Whisper 가 말을 지어낼 때가 있다. 확률이 조금이라도 있는 곳(작은 목소리를
     음성 구간 감지가 놓친 곳)은 남긴다.
  2. 다시 듣기 후보 거르기 — 다음은 쓰지 않는다:
     - 유튜브·뉴스 자막에서 배운 지어낸 말 ("영상편집 및 자막 제공", "구독과 좋아요", "MBC 뉴스 김지경입니다").
       흔한 인사("감사합니다", "안녕하세요")는 Whisper 가 말소리가 아니라고 본 때(no_speech_prob 높음)만.
     - 자막 언어와 다른 글자 (한국어 자막에 게임 캐릭터의 영어 대사 "Are you alive?"), 자음만 쓴 채팅 말("ㅋㅋ")
     - 다른 언어의 말을 자막 언어로 번역해 적은 것: 긴 말(5음절 이상)은 작업 프로세스가 그 자리 소리의 언어를
       Whisper 에게 따로 묻는다 — 자막 언어일 확률(language_prob)이 0.5 미만이면 뺀다 ("이 녀석의 digestive 시스템이…")
     - Whisper 자신의 기준으로 말소리가 아니거나(no_speech_prob > 0.6 이고 avg_logprob < -1) 받아 적기에 실패한 것
       (같은 글자를 지나치게 되풀이함 — compression_ratio > 2.4, "예에에에에에에에에에에에에" / 확신이 낮음 —
       avg_logprob < -1: Whisper 가 원래 '실패, 다시 받아 적기'로 보는 기준. 숨소리를 "오!"로, 게임 소리를 "오비에토로"로)
     - 말소리가 약한 곳 (말소리일 확률 0.5 미만 — 받아 적은 문장보다 엄격하게), 말이 안 되게 빠른 긴 글
  3. 시간이 의심스러운 문장 바꾸기 — 정렬에 실패해 단어가 한곳에 몰렸거나 말이 안 되게 빠른 문장과 거의 같은 말이
     같은 말소리 구간 안의 후보에 있으면 (그리고 그 후보의 시간은 의심스럽지 않으면), 그 문장을 빼고 후보를 쓴다
     (테스트 영상: "아 그래?"를 Whisper 가 10초 일찍 표시 → 그 자리를 다시 들으니 제자리에서 찾음).
     말소리 구간 밖(말소리일 확률 0.5 미만)에 놓인 문장도 시간이 의심스럽다: 2초 안의 말소리 구간에서 다시 들은
     같은 말이 있으면 그 후보를 쓴다 ("안녕!"을 1.2초 일찍 표시 → 다시 듣기가 제자리에서 찾음).
  4. 받아 적은 문장과 시간이 겹치는 후보(같은 소리를 다르게 들은 것), 2초 안에 같은 말이 이미 있는 후보를 빼고
     (긴 문장은 후보 앞뒤 2초 안의 낱말만 비교한다)
     (후보끼리는 말소리가 더 분명한 것부터), 남은 후보를 더한다 (빠졌던 짧은 외침 "와우!", "헤이!" 등).

예전(4단계까지) 인식 결과에는 말소리 확률·후보가 없다 → 아무것도 바꾸지 않는다.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from difflib import SequenceMatcher

from clipcaption.engine.textclean import is_syllable_char
from clipcaption.engine.transcript import Segment, Transcript

NO_SPEECH = 0.1  # 문장 자리에서 말소리일 확률이 이보다 낮으면 말소리가 없는 곳 (테스트 영상: "됐다" 0.02)
LOW_SPEECH = 0.5  # 지어낸 말 목록에 있는 글은 말소리일 확률이 이보다 낮으면 받아 적은 문장이라도 뺀다
# 다시 들은 후보는 말소리일 확률이 이 이상인 곳의 말만 쓴다 (말소리 구간을 정하는 기준값과 같음). 받아 적은 문장과 달리
# 후보는 Whisper 가 한 번 놓친 소리라, 말소리가 약한 곳의 후보는 게임 소리를 말로 잘못 들은 것이 많다
# (5단계 사용자 확인: "뜨거워!" 0.34 — 없는 말)
CANDIDATE_SPEECH = 0.5
WHISPER_NO_SPEECH = 0.6  # Whisper 의 기본 '말소리 없음' 기준 (no_speech_threshold, log_prob_threshold)
WHISPER_LOW_LOGPROB = -1.0
WHISPER_REPETITIVE = 2.4  # Whisper 의 기본 '같은 글자를 되풀이함(받아 적기 실패)' 기준 (compression_ratio_threshold)
DOUBTFUL_NO_SPEECH = 0.5  # 흔한 인사가 후보로만 나왔을 때 이 이상이면 지어낸 말로 본다
MAX_RATE = 20.0  # 긴 후보(LONG_UNITS 음절 이상)를 초당 이보다 빨리 말한 것으로 정렬되면 지어낸 말
LONG_UNITS = 8
# 시간이 의심스러운 문장 — AI 작업 프로세스의 is_suspect 와 같은 기준 (그 자리를 다시 듣는다)
SUSPECT_RATE = 15.0
SUSPECT_SCORE = 0.1
SAME_TEXT = 0.7  # 글이 이만큼 비슷하면 같은 말
REPLACE_RANGE = 15.0  # 의심스러운 문장의 앞뒤 이 초 안에서 같은 말인 후보를 찾는다 (같은 말소리 구간 안에서만)
# 다시 들은 긴 말의 소리가 자막 언어일 확률이 이보다 낮으면 다른 언어를 번역해 적은 것 (또는 지어낸 말).
# 테스트 영상의 진짜 한국어는 모두 0.9 이상, 번역·지어낸 말은 0.25 이하 ("안녕히계세요" 0.24 — 없는 말)
OTHER_LANGUAGE = 0.5
REPLACE_TEXT = 0.85  # 바꿀 때는 글이 이만큼 같아야 한다 (다시 들은 글이 다르면 어느 쪽이 맞는지 모른다)
DUPLICATE_RANGE = 2.0  # 받아 적은 문장과 이 초 안에 있는 같은 말 후보는 같은 말을 두 번 들은 것

# Whisper 가 말소리 없이 지어내는 말 (유튜브·뉴스 자막에서 배운 것). 글자만 비교한다 (띄어쓰기·부호·대소문자 무시).
# STRONG: 이 글이 들어 있으면 지어낸 말. COMMON: 실제로도 흔히 하는 말이라 의심스러울 때만 (글 전체가 이것일 때).
HALLUCINATIONS_STRONG: dict[str, tuple[str, ...]] = {
    "ko": ("영상편집", "자막제공", "자료조사", "구독과좋아요", "구독좋아요", "좋아요와구독", "구독부탁", "알림설정",
           "시청해주셔서", "시청감사", "다음영상에서", "mbc뉴스", "kbs뉴스", "sbs뉴스", "ytn뉴스", "뉴스스토리",
           "이시각세계", "기상캐스터", "한글자막", "자막by", "광고를포함"),
    "en": ("thanksforwatching", "thankyouforwatching", "pleasesubscribe", "likeandsubscribe", "subtitlesby",
           "amaraorg", "transcribedby"),
    "ja": ("ご視聴ありがとうございました", "チャンネル登録", "字幕"),
    "zh": ("请不吝点赞", "订阅", "字幕由", "感谢观看", "明镜与点点"),
}
HALLUCINATIONS_COMMON: dict[str, tuple[str, ...]] = {
    "ko": ("감사합니다", "고맙습니다", "수고하셨습니다", "안녕하세요", "고마워", "다음시간에", "끝까지봐주셔서감사합니다"),
    "en": ("thankyou", "thanks", "bye", "you"),
    "ja": ("ありがとうございました", "ありがとうございます"),
    "zh": ("谢谢", "谢谢观看"),
}

# 자막 언어의 글자 (다른 글자로 된 후보는 다른 언어 — 한국어 자막에 섞인 게임 캐릭터의 영어 대사 등)
SCRIPTS: dict[str, str] = {
    "ko": "HANGUL", "ja": "JAPANESE", "zh": "HAN", "yue": "HAN", "ru": "CYRILLIC", "uk": "CYRILLIC",
    "be": "CYRILLIC", "bg": "CYRILLIC", "mk": "CYRILLIC", "sr": "CYRILLIC", "kk": "CYRILLIC", "mn": "CYRILLIC",
    "ar": "ARABIC", "fa": "ARABIC", "ur": "ARABIC", "ps": "ARABIC", "he": "HEBREW", "yi": "HEBREW", "th": "THAI",
    "el": "GREEK", "hi": "DEVANAGARI", "mr": "DEVANAGARI", "ne": "DEVANAGARI", "ka": "GEORGIAN", "hy": "ARMENIAN",
}


def normalize(text: str) -> str:
    """비교용 글: 글자·숫자만, 소문자"""
    return "".join(c for c in unicodedata.normalize("NFKC", str(text)).casefold() if c.isalnum())


def spoken_units(text: str) -> int:
    """대략적인 음절 수 (AI 작업 프로세스의 spoken_units 와 같은 방법): 한글·가나·한자는 글자마다,
    로마자 등은 모음 덩어리마다 하나"""
    return sum(1 for c in str(text) if is_syllable_char(c)) + len(re.findall(r"[aeiouyàáâãäåæèéêëìíîïòóôõöøùúûüýÿ]+",
                                                                         str(text).lower()))


def _script(char: str) -> str | None:
    try:
        name = unicodedata.name(char)
    except ValueError:
        return None
    if name.startswith("HANGUL"):
        return "JAMO" if "LETTER" in name and not name.startswith("HANGUL SYLLABLE") else "HANGUL"
    if name.startswith(("HIRAGANA", "KATAKANA")):
        return "KANA"
    if name.startswith("CJK"):
        return "HAN"
    return name.split()[0]


def script_matches(text: str, language: str | None) -> bool:
    """글자의 절반 이상이 자막 언어의 글자인가. 자음·모음만 쓴 채팅 말("ㅋㅋ", "ㄷㄷ")은 말소리를 받아 적은 것이 아니다."""
    letters = [c for c in str(text) if c.isalpha()]
    if not letters:
        return False
    scripts = [_script(c) for c in letters]
    if all(s == "JAMO" for s in scripts):
        return False
    wanted = SCRIPTS.get(language or "", "LATIN")
    if wanted == "JAPANESE":
        ok = sum(1 for s in scripts if s in ("KANA", "HAN"))
    else:
        ok = sum(1 for s in scripts if s == wanted)
    return ok * 2 >= len(letters)


def is_hallucination(segment: Segment, language: str | None, candidate: bool) -> bool:
    """유튜브·뉴스 자막에서 배운 지어낸 말인가. 흔한 인사는 후보이고 Whisper 가 말소리를 의심할 때만."""
    text = normalize(segment.text)
    if not text:
        return False
    lang = "zh" if language == "yue" else (language or "")
    if any(phrase in text for phrase in HALLUCINATIONS_STRONG.get(lang, ())):
        return True
    if candidate and text in HALLUCINATIONS_COMMON.get(lang, ()):
        return (segment.confidence.get("no_speech_prob") or 0.0) >= DOUBTFUL_NO_SPEECH
    return False


def _timed_words(segment: Segment):
    return [w for w in segment.words if w.has_time]


def segment_span(segment: Segment) -> tuple[float, float] | None:
    words = _timed_words(segment)
    if words:
        return min(w.start for w in words), max(w.end for w in words)
    if segment.start is not None and segment.end is not None:
        return segment.start, segment.end
    return None


def speech_prob(segment: Segment) -> float | None:
    """문장 자리에서 말소리일 확률의 가장 큰 값 (모르면 None)"""
    values = [w.vad for w in segment.words if w.vad is not None]
    if segment.vad is not None:
        values.append(segment.vad)
    return max(values) if values else None


def is_suspect(segment: Segment) -> bool:
    """단어 시간이 의심스러운 문장 (정렬에 실패해 단어가 한곳에 몰림, 말이 안 되게 빠름)"""
    words = _timed_words(segment)
    if not words:
        return False
    scores = [w.score for w in words if w.score is not None]
    if scores and sum(scores) / len(scores) < SUSPECT_SCORE:
        return True
    units = spoken_units(segment.text)
    span = max(w.end for w in words) - min(w.start for w in words)
    return units >= 2 and units / max(span, 1e-3) > SUSPECT_RATE


def misplaced(segment: Segment, speech) -> bool:
    """말소리 구간(음성 구간 감지) 밖에 놓인 문장 — 말소리가 약한 곳이라 시간이 틀렸을 수 있다"""
    span = segment_span(segment)
    if not speech or span is None:
        return False
    return _speech_turn(speech, *span) is None and (speech_prob(segment) or 0.0) < CANDIDATE_SPEECH


def no_speech(segment: Segment) -> bool:
    prob = speech_prob(segment)
    return prob is not None and prob < NO_SPEECH


def candidate_problem(segment: Segment, language: str | None) -> str | None:
    """다시 듣기 후보를 쓰지 않는 이유 (쓸 수 있으면 None)"""
    if not normalize(segment.text) or segment_span(segment) is None:
        return "empty"
    if not script_matches(segment.text, language):
        return "language"
    if (segment.confidence.get("language_prob") is not None
            and segment.confidence["language_prob"] < OTHER_LANGUAGE):
        return "language"  # 다른 언어의 말을 자막 언어로 번역해 적은 것 (게임 캐릭터 대사)
    if is_hallucination(segment, language, candidate=True):
        return "hallucination"
    conf = segment.confidence
    if ((conf.get("no_speech_prob") or 0.0) > WHISPER_NO_SPEECH
            and (conf.get("avg_logprob") if conf.get("avg_logprob") is not None else 0.0) < WHISPER_LOW_LOGPROB):
        return "whisper_no_speech"
    if (conf.get("compression_ratio") or 0.0) > WHISPER_REPETITIVE:
        return "repetitive"
    if conf.get("avg_logprob") is not None and conf["avg_logprob"] < WHISPER_LOW_LOGPROB:
        return "unsure"  # Whisper 자신도 받아 적기에 실패했다고 보는 값 (숨소리를 "오!"로 — 5단계 사용자 확인)
    if no_speech(segment):
        return "no_speech"
    if (speech_prob(segment) if speech_prob(segment) is not None else 1.0) < CANDIDATE_SPEECH:
        return "weak_speech"
    units = spoken_units(segment.text)
    start, end = segment_span(segment)
    if units >= LONG_UNITS and units / max(end - start, 1e-3) > MAX_RATE:
        return "too_fast"
    return None


def same_words(longer: str, shorter: str) -> bool:
    """shorter 의 말이 longer 에 다 들어 있거나 거의 같은가 (비교용 글끼리)"""
    if not longer or not shorter:
        return False
    if shorter in longer:
        return True
    return SequenceMatcher(None, longer, shorter).ratio() >= SAME_TEXT


def same_text(candidate: str, original: str) -> bool:
    """다시 들은 글이 원래 글과 (거의) 같은가 — 바꿔도 글은 그대로이고 시간만 고쳐지는 경우"""
    if not candidate or not original or len(candidate) < len(original):
        return False
    return candidate == original or SequenceMatcher(None, candidate, original).ratio() >= REPLACE_TEXT


def text_near(segment: Segment, start: float, end: float) -> str:
    """문장 중 start~end 앞뒤 DUPLICATE_RANGE 초 안의 낱말들 (비교용 글). 단어 시간을 모르면 문장 전체.
    긴 문장 첫머리의 "아"가 몇 초 뒤의 다른 "아!"를 '같은 말'로 만들지 않게 (5단계 최종 검토)"""
    if not _timed_words(segment):
        return normalize(segment.text)
    return normalize(" ".join(w.text for w in segment.words if w.has_time and w.end >= start - DUPLICATE_RANGE
                              and w.start <= end + DUPLICATE_RANGE))


def _speech_turn(speech, start: float, end: float):
    """start~end 와 가장 많이 겹치는 말소리 구간 (모르면 None)"""
    best, overlap = None, 0.0
    for a, b in speech or []:
        o = min(b, end) - max(a, start)
        if o > overlap:
            best, overlap = (a, b), o
    return best


@dataclass
class Selection:
    """고른 결과와, 무엇을 왜 뺐는지 (명령줄·화면에서 알려 줄 때)"""

    segments: list[Segment]
    no_speech: list[Segment] = field(default_factory=list)  # 말소리가 없는 곳이라 뺀 문장
    hallucinations: list[Segment] = field(default_factory=list)  # 지어낸 말이라 뺀 문장
    replaced: list[tuple[Segment, Segment]] = field(default_factory=list)  # (시간이 틀린 문장, 대신 쓴 후보)
    added: list[Segment] = field(default_factory=list)  # 빠졌던 말이라 더한 후보 (바꾼 것은 빼고)
    rejected: list[tuple[Segment, str]] = field(default_factory=list)  # 쓰지 않은 후보와 이유


def _start(segment: Segment) -> float:
    span = segment_span(segment)
    return span[0] if span else (segment.start or 0.0)


def select_segments(transcript: Transcript) -> Selection:
    """자막에 쓸 문장을 고른다 (시간 순서)."""
    language = transcript.language
    main = [s for s in transcript.segments if not s.relisten]
    candidates = [s for s in transcript.segments if s.relisten]
    result = Selection(segments=[])

    kept: list[Segment] = []
    for seg in main:
        if no_speech(seg):
            result.no_speech.append(seg)
        elif is_hallucination(seg, language, candidate=False) and (speech_prob(seg) or 0.0) < LOW_SPEECH:
            result.hallucinations.append(seg)
        else:
            kept.append(seg)

    usable: list[Segment] = []
    for cand in candidates:
        problem = candidate_problem(cand, language)
        if problem:
            result.rejected.append((cand, problem))
        else:
            usable.append(cand)

    # 시간이 의심스러운 문장 → 근처에 같은 말인 후보가 있으면 후보를 쓴다
    kept.sort(key=_start)
    trusted = [s for s in kept if not is_suspect(s)]
    replaced_ids: set[int] = set()
    used: set[int] = set()  # 이미 다른 문장 대신 쓴 후보
    for seg in kept:
        if segment_span(seg) is None:
            continue
        start, end = segment_span(seg)
        if misplaced(seg, transcript.speech) and not is_suspect(seg):
            # 말소리 구간 밖의 문장: 가까이(2초 안)에서 다시 들은 같은 말이면 제자리를 찾은 것
            text = normalize(seg.text)
            for cand in usable:
                c_start, c_end = segment_span(cand)
                if (c_start <= end + DUPLICATE_RANGE and c_end >= start - DUPLICATE_RANGE and not is_suspect(cand)
                        and id(cand) not in used and same_text(normalize(cand.text), text)):
                    result.replaced.append((seg, cand))
                    replaced_ids.add(id(seg))
                    used.add(id(cand))
                    break
            continue
        if not is_suspect(seg):
            continue
        left = max([segment_span(t)[1] for t in trusted if segment_span(t) and segment_span(t)[1] <= start],
                   default=start - REPLACE_RANGE)
        right = min([segment_span(t)[0] for t in trusted if segment_span(t) and segment_span(t)[0] >= end],
                    default=end + REPLACE_RANGE)
        left, right = max(left, start - REPLACE_RANGE), min(right, end + REPLACE_RANGE)
        turn = _speech_turn(transcript.speech, start, end)
        if turn is not None:  # 말소리 구간(VAD)이 끊긴 너머의 말은 다른 말이다
            left, right = max(left, turn[0] - 0.5), min(right, turn[1] + 0.5)
        text = normalize(seg.text)
        for cand in usable:
            c_start, c_end = segment_span(cand)
            if (c_start >= left and c_end <= right and not is_suspect(cand) and id(cand) not in used
                    and same_text(normalize(cand.text), text)):
                result.replaced.append((seg, cand))
                replaced_ids.add(id(seg))
                used.add(id(cand))
                break
    kept = [s for s in kept if id(s) not in replaced_ids]

    # 이미 받아 적은 말을 다시 들은 후보는 뺀다: 가까이(2초 안)에 같은 말이 있거나, 받아 적은 문장과 시간이 겹치면
    # (같은 소리를 다르게 들은 것 — 5단계 사용자 확인: "컸네" 자리의 "큰일이네", "어 뛰어야 된대" 자리의
    # "어떻게 하던데?"는 없는 말). 후보끼리도 같다 — 말소리가 더 분명한 후보부터 넣는다 ("오!"가 1.6초 간격으로 두 번).
    taken = list(kept) + [c for _s, c in result.replaced]
    for cand in sorted((c for c in usable if id(c) not in used), key=lambda c: -(speech_prob(c) or 0.0)):
        c_start, c_end = segment_span(cand)
        text = normalize(cand.text)
        problem = None
        for seg in taken:
            span = segment_span(seg)
            if span is None:
                continue
            if span[0] < c_end and c_start < span[1]:
                problem = "overlap"
                break
            if (span[0] - DUPLICATE_RANGE <= c_end and c_start <= span[1] + DUPLICATE_RANGE
                    and same_words(text_near(seg, c_start, c_end), text)):
                problem = "duplicate"
                break
        if problem:
            result.rejected.append((cand, problem))
        else:
            result.added.append(cand)
            taken.append(cand)
    result.added.sort(key=_start)

    result.segments = sorted(kept + [c for _s, c in result.replaced] + result.added, key=_start)
    return result
