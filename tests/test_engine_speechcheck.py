"""받아 적은 말 고르기 — 게임 소리 처리와 다시 듣기 (engine/speechcheck.py, 5단계).

완료 조건 "BGM/효과음만 있는 구간이 빠짐": 말소리일 확률이 거의 없는 곳의 글, 지어낸 말, 다른 언어의 게임 대사를
자막에 넣지 않는다. 빠졌던 짧은 외침은 다시 들은 후보로 넣고, 시간이 틀린 문장은 제자리 후보로 바꾼다.
"""

import pytest

from clipcaption.engine import speechcheck as sc
from clipcaption.engine.cues import build_cues
from clipcaption.engine.options import CueOptions
from clipcaption.engine.transcript import Segment, Transcript, Word
from conftest import load_worker


def seg(spec, vad=0.9, relisten=False, score=0.8, **confidence):
    """[("아", 1.0, 1.2), ...] → 문장 하나 (단어마다 같은 말소리 확률·정렬 점수)"""
    words = [Word(t, s, e, score, vad) for t, s, e in spec]
    return Segment(words[0].start, words[-1].end, " ".join(w.text for w in words), words, vad=vad,
                   relisten=relisten, confidence=confidence)


def texts(segments):
    return [s.text for s in segments]


# ── 말소리가 없는 곳 (배경음악·효과음) ──


def test_text_where_there_is_no_speech_is_dropped():
    """테스트 영상: 효과음 자리의 "됐다" (말소리 확률 0.02) → 뺀다. 작은 목소리(0.3)는 남긴다."""
    t = Transcript("ko", [seg([("됐다", 5.0, 5.4)], vad=0.02), seg([("헉", 7.0, 7.3)], vad=0.3),
                          seg([("가자", 9.0, 9.4)])])
    selection = sc.select_segments(t)
    assert texts(selection.segments) == ["헉", "가자"]
    assert texts(selection.no_speech) == ["됐다"]
    assert [c.text for c in build_cues(t)] == ["헉", "가자"]


def test_old_transcripts_without_speech_probability_are_unchanged():
    """4단계까지의 인식 결과에는 말소리 확률이 없다 → 아무것도 빼지 않는다"""
    t = Transcript("ko", [seg([("됐다", 5.0, 5.4)], vad=None), seg([("감사합니다", 9.0, 9.6)], vad=None)])
    assert texts(sc.select_segments(t).segments) == ["됐다", "감사합니다"]


def test_known_hallucination_phrases():
    """유튜브·뉴스 자막에서 배운 지어낸 말: 말소리가 약한 곳이면 받아 적은 문장이라도 뺀다"""
    t = Transcript("ko", [seg([("시청해", 1.0, 1.4), ("주셔서", 1.4, 1.8), ("감사합니다", 1.8, 2.4)], vad=0.3),
                          seg([("영상편집", 4.0, 4.6), ("및", 4.6, 4.7), ("자막", 4.7, 5.0), ("제공", 5.0, 5.3)], vad=0.9)])
    selection = sc.select_segments(t)
    assert texts(selection.hallucinations) == ["시청해 주셔서 감사합니다"]
    assert texts(selection.segments) == ["영상편집 및 자막 제공"]  # 말소리가 분명하면 진짜로 말했을 수 있다
    assert sc.is_hallucination(t.segments[1], "ko", candidate=True)


def test_normalize_ignores_spaces_marks_and_case():
    assert sc.normalize("Thanks for watching!") == "thanksforwatching"
    assert sc.normalize("구독과 좋아요, 부탁해요~") == "구독과좋아요부탁해요"


# ── 다시 듣기 후보 거르기 ──


@pytest.mark.parametrize("candidate, reason", [
    (seg([("Are", 40.0, 40.2), ("you", 40.2, 40.4), ("alive?", 40.4, 40.9)], relisten=True), "language"),
    (seg([("ㅋㅋㅋ", 40.0, 40.5)], relisten=True), "language"),
    (seg([("구독과", 40.0, 40.4), ("좋아요", 40.4, 40.9)], relisten=True), "hallucination"),
    (seg([("감사합니다", 40.0, 40.6)], relisten=True, no_speech_prob=0.7), "hallucination"),
    (seg([("안녕히", 40.0, 40.2), ("계세요.", 40.2, 40.3)], relisten=True, no_speech_prob=0.97, avg_logprob=-0.59),
     "hallucination"),  # 대본용 영상(녹음 원본)의 숨소리 자리
    (seg([("날씨였습니다.", 40.0, 40.9)], relisten=True, no_speech_prob=0.96, avg_logprob=-0.72), "hallucination"),
    (seg([("뭐야", 40.0, 40.4)], relisten=True, no_speech_prob=0.8, avg_logprob=-1.4), "whisper_no_speech"),
    (seg([("뭐야", 40.0, 40.4)], vad=0.05, relisten=True), "no_speech"),
    (seg([("예에에에에에에에에에에에에에에", 40.0, 41.4)], relisten=True, compression_ratio=3.06), "repetitive"),
    (seg([("이것은", 40.0, 40.1), ("아주", 40.1, 40.15), ("빠른", 40.15, 40.2), ("문장입니다", 40.2, 40.3)],
         relisten=True), "too_fast"),
])
def test_candidate_problems(candidate, reason):
    assert sc.candidate_problem(candidate, "ko") == reason
    selection = sc.select_segments(Transcript("ko", [seg([("가자", 1.0, 1.4)]), candidate]))
    assert texts(selection.segments) == ["가자"]
    assert [r for _c, r in selection.rejected] == [reason]


def test_common_greeting_candidate_is_kept_when_whisper_heard_speech():
    """흔한 인사는 Whisper 가 말소리라고 본 때(no_speech_prob 낮음)는 쓴다"""
    cand = seg([("고마워", 40.0, 40.4)], relisten=True, no_speech_prob=0.05, avg_logprob=-0.3)
    assert sc.candidate_problem(cand, "ko") is None


def test_missing_short_exclamations_are_added_from_relisten():
    """긴 묶음에서 빠진 짧은 외침("와우!")을 다시 들은 후보로 넣는다 (시간 순서로)"""
    t = Transcript("ko", [seg([("가자", 1.0, 1.4)]), seg([("어디", 5.0, 5.3), ("가?", 5.3, 5.6)]),
                          seg([("와우!", 3.0, 3.4)], relisten=True, no_speech_prob=0.1, avg_logprob=-0.4)])
    selection = sc.select_segments(t)
    assert texts(selection.segments) == ["가자", "와우!", "어디 가?"]
    assert texts(selection.added) == ["와우!"]
    assert [c.text for c in build_cues(t, CueOptions(pause_split=0.5))] == ["가자", "와우!", "어디 가?"]


def test_candidate_heard_twice_is_dropped():
    """이미 받아 적은 말을 다시 들은 후보는 쓰지 않는다"""
    t = Transcript("ko", [seg([("어디", 5.0, 5.3), ("가?", 5.3, 5.6)]),
                          seg([("어디", 5.9, 6.1), ("가", 6.1, 6.3)], relisten=True)])
    selection = sc.select_segments(t)
    assert texts(selection.segments) == ["어디 가?"]
    assert [r for _c, r in selection.rejected] == ["duplicate"]


def test_duplicate_compares_only_words_near_the_candidate():
    """긴 문장 첫머리의 "아"는 2.7초 뒤의 다른 "아!"와 같은 말이 아니다 — 후보 앞뒤 2초 안의 낱말만 비교한다.
    가까이 있는 같은 말은 여전히 중복이다."""
    long = seg([("아", 385.2, 385.4), ("눈깔", 385.5, 385.9), ("왜", 386.0, 386.2), ("저래", 386.3, 386.7),
                ("너무", 387.0, 387.3), ("징그러운데?", 387.4, 387.8)])
    far = seg([("아!", 389.0, 389.2)], relisten=True)  # 마지막 단어와 2초 안, 첫 단어 "아"와는 3.6초
    near = seg([("징그러운데", 388.6, 389.0)], relisten=True)
    selection = sc.select_segments(Transcript("ko", [long, far, near]))
    assert texts(selection.added) == ["아!"]
    assert [(c.text, r) for c, r in selection.rejected] == [("징그러운데", "duplicate")]


def test_suspect_segment_is_replaced_by_candidate_at_right_place():
    """테스트 영상: Whisper 가 "아 그래?"를 10초 일찍(71.3초) 표시해 단어가 한곳에 몰림 →
    그 자리를 다시 들은 후보(81.0초)가 있으면 후보를 쓴다"""
    wrong = seg([("아", 71.30, 71.32), ("그래?", 71.32, 71.40)], score=0.05)
    right = seg([("아", 81.0, 81.2), ("그래?", 81.3, 81.7)], relisten=True, no_speech_prob=0.1, avg_logprob=-0.3)
    t = Transcript("ko", [seg([("가자", 70.0, 70.5)]), wrong, seg([("좋아", 85.0, 85.4)]), right])
    assert sc.is_suspect(wrong) and not sc.is_suspect(right)
    selection = sc.select_segments(t)
    assert texts(selection.segments) == ["가자", "아 그래?", "좋아"]
    assert selection.segments[1].start == pytest.approx(81.0)
    assert selection.replaced == [(wrong, right)] and selection.added == []


def test_sentence_outside_speech_is_replaced_by_nearby_candidate():
    """테스트 영상: 받아 적은 "안녕!"이 말소리 구간 밖(말소리 확률 0.29)에서 1.2초 일찍 나옴 →
    2초 안의 말소리 구간에서 다시 들은 같은 말이 있으면 그 후보를 쓴다 (사용자 확인: 실제는 뒤쪽)"""
    early = seg([("안녕!", 395.56, 395.72)], vad=0.29, score=0.3)
    right = seg([("안녕!", 396.80, 397.43)], vad=0.55, relisten=True, score=0.94)
    speech = [(390.0, 394.0), (396.796, 397.538)]
    t = Transcript("ko", [early, right], speech=speech)
    assert sc.misplaced(early, speech) and not sc.is_suspect(early)
    selection = sc.select_segments(t)
    assert texts(selection.segments) == ["안녕!"] and selection.segments[0].start == pytest.approx(396.80)
    assert selection.replaced == [(early, right)]


@pytest.mark.parametrize("vad, speech, gap", [
    (0.7, [(396.796, 397.538)], 1.2),  # 말소리 확률이 분명하면 제자리일 수 있다 → 후보는 같은 말 중복
    (0.29, [(395.4, 397.538)], 1.2),  # 말소리 구간 안이면 그대로
    (0.29, [(396.796, 400.0)], 3.0),  # 2초보다 먼 같은 말은 다른 때 한 말일 수 있다
    (0.29, [], 1.2),  # 말소리 구간을 모르는 예전 결과
])
def test_sentence_outside_speech_is_kept_otherwise(vad, speech, gap):
    early = seg([("안녕!", 395.56, 395.72)], vad=vad, score=0.3)
    later = seg([("안녕!", 395.72 + gap, 395.72 + gap + 0.6)], vad=0.55, relisten=True, score=0.94)
    selection = sc.select_segments(Transcript("ko", [early, later], speech=speech))
    assert selection.replaced == []
    assert selection.segments[0] is early


def test_suspect_candidate_does_not_replace():
    """후보도 시간이 의심스러우면(단어가 몰림) 바꾸지 않는다 — 나아지지 않으므로"""
    wrong = seg([("뭐였더라?", 118.83, 118.86)], score=0.05)
    also_bad = seg([("뭐였더라?", 119.33, 119.36)], relisten=True, score=0.05)
    selection = sc.select_segments(Transcript("ko", [wrong, also_bad]))
    assert selection.replaced == [] and texts(selection.segments) == ["뭐였더라?"]
    assert [r for _c, r in selection.rejected] == ["duplicate"]


def test_suspect_segment_without_matching_candidate_is_kept():
    wrong = seg([("아", 71.30, 71.32), ("그래?", 71.32, 71.40)], score=0.05)
    other = seg([("뭐야", 81.0, 81.4)], relisten=True)
    selection = sc.select_segments(Transcript("ko", [wrong, other]))
    assert texts(selection.segments) == ["아 그래?", "뭐야"]


def test_too_fast_segment_is_suspect():
    fast = seg([("이거", 1.0, 1.05), ("진짜", 1.05, 1.1), ("뭐야", 1.1, 1.15)])  # 6음절 0.15초
    assert sc.is_suspect(fast)
    assert not sc.is_suspect(seg([("이거", 1.0, 1.3), ("진짜", 1.3, 1.6), ("뭐야", 1.6, 1.9)]))


def test_script_matches():
    assert sc.script_matches("아 그래?", "ko")
    assert not sc.script_matches("Are you alive?", "ko")
    assert sc.script_matches("OK 가자 가자", "ko")  # 절반 이상이 한글
    assert not sc.script_matches("ㅋㅋㅋ", "ko")
    assert sc.script_matches("Are you alive?", "en")
    assert sc.script_matches("ありがとう世界", "ja")
    assert not sc.script_matches("...", "ko")


# ── AI 작업 프로세스와 같은 기준 ──


def test_same_rules_as_worker():
    """다시 들을 곳(작업 프로세스)과 바꿀 문장(앱)이 같은 기준으로 '의심스러운 문장'을 고른다"""
    worker = load_worker("whisperx")
    assert (worker.SUSPECT_RATE, worker.SUSPECT_SCORE) == (sc.SUSPECT_RATE, sc.SUSPECT_SCORE)
    # 언어를 묻지 않고 건너뛰는 후보 = 앱이 어차피 빼는 후보
    assert (worker.WHISPER_LOW_LOGPROB, worker.WHISPER_REPETITIVE) == (sc.WHISPER_LOW_LOGPROB, sc.WHISPER_REPETITIVE)
    for text in ("아 그래?", "헉! 시험체?", "Are you alive?", "ありがとう", "謝謝你", "beautiful queue", "ㅋㅋ 3개"):
        assert worker.spoken_units(text) == sc.spoken_units(text), text
    cases = [
        seg([("아", 71.30, 71.32), ("그래?", 71.32, 71.40)], score=0.05),
        seg([("이거", 1.0, 1.05), ("진짜", 1.05, 1.1), ("뭐야", 1.1, 1.15)]),
        seg([("이거", 1.0, 1.3), ("진짜", 1.3, 1.6), ("뭐야", 1.6, 1.9)]),
        Segment(1.0, 2.0, "말", [Word("말")]),
    ]
    for case in cases:
        as_dict = {"text": case.text, "words": [{"word": w.text, "start": w.start, "end": w.end, "score": w.score}
                                                for w in case.words]}
        assert worker.is_suspect(as_dict) == sc.is_suspect(case)



def test_translated_other_language_candidate_is_dropped():
    """언어를 정해 두면 Whisper 가 게임 캐릭터의 영어 대사를 한국어로 번역해 적는다 — 그 자리 소리가
    한국어일 확률(language_prob)이 낮은 후보는 쓰지 않는다. 확률이 없는(짧은) 후보는 그대로."""
    translated = seg([("이", 34.8, 35.0), ("녀석의", 35.0, 35.6), ("소화", 35.6, 36.0), ("시스템이", 36.0, 36.8),
                      ("껍질을", 36.8, 37.4), ("흡수할", 37.4, 38.0), ("가능성이", 38.0, 38.7), ("있습니다", 38.7, 39.4)],
                     relisten=True, language_prob=0.002)
    korean = seg([("어떻게", 299.4, 299.9), ("하던데?", 299.9, 300.6)], relisten=True, language_prob=0.95)
    short = seg([("헤이!", 385.7, 386.3)], relisten=True)
    assert sc.candidate_problem(translated, "ko") == "language"
    assert sc.candidate_problem(korean, "ko") is None
    assert sc.candidate_problem(short, "ko") is None
    selection = sc.select_segments(Transcript("ko", [seg([("가자", 1.0, 1.4)]), translated, korean, short]))
    assert texts(selection.added) == ["어떻게 하던데?", "헤이!"]


# ── 5단계 사용자 확인으로 고친 것 ──


def test_candidate_overlapping_a_sentence_is_another_reading_of_the_same_sound():
    """받아 적은 "컸네"(시간이 의심스러움) 자리를 다시 들으니 "큰일이네" → 같은 소리를 다르게 들은 것이라 넣지 않는다
    (사용자 확인: 둘 다 아닌 애매한 소리). 겹치지 않는 후보는 넣는다."""
    t = Transcript("ko", [
        seg([("컸네", 211.49, 211.53)], score=0.05),
        seg([("큰일이네", 211.27, 212.26)], relisten=True),
        seg([("어", 299.70, 299.78), ("뛰어야", 299.78, 299.88), ("된대", 299.88, 299.96)], score=0.05),
        seg([("어떻게", 299.40, 299.90), ("하던데?", 299.95, 300.59)], relisten=True),
        seg([("와우!", 137.16, 137.82)], relisten=True),
    ])
    selection = sc.select_segments(t)
    assert texts(selection.added) == ["와우!"]
    assert sorted((c.text, why) for c, why in selection.rejected) == [("어떻게 하던데?", "overlap"), ("큰일이네", "overlap")]
    assert "컸네" in texts(selection.segments) and "어 뛰어야 된대" in texts(selection.segments)


def test_same_candidate_twice_keeps_the_clearer_one():
    """같은 말 후보가 2초 안에 두 번 (테스트 영상 "오!" 1.6초 간격) → 말소리가 더 분명한 쪽만.
    (그 "오!"는 사용자 확인으로 둘 다 숨소리였다 — Whisper 확신이 낮아 따로 빠진다: 아래 unsure)"""
    t = Transcript("ko", [seg([("오!", 60.47, 60.51)], relisten=True, vad=0.91),
                          seg([("오!", 62.10, 62.16)], relisten=True, vad=0.59)])
    selection = sc.select_segments(t)
    assert [(c.text, c.start) for c in selection.added] == [("오!", 60.47)]
    assert [(c.start, why) for c, why in selection.rejected] == [(62.10, "duplicate")]


def test_candidate_where_speech_is_weak_is_dropped():
    """다시 들은 후보는 말소리일 확률 0.5 이상인 곳만 (사용자 확인: "뜨거워!" 0.34 — 없는 말).
    받아 적은 문장은 0.1 이상이면 남긴다 (작은 목소리)."""
    t = Transcript("ko", [seg([("뜨거워!", 365.41, 365.49)], relisten=True, vad=0.34),
                          seg([("삽", 2.68, 2.9), ("버려", 2.9, 3.2)], vad=0.26)])
    selection = sc.select_segments(t)
    assert texts(selection.segments) == ["삽 버려"]
    assert [why for _c, why in selection.rejected] == ["weak_speech"]


def test_greeting_that_is_not_korean_speech_is_dropped():
    """"안녕히계세요"(게임 장면, 그 자리 소리가 한국어일 확률 0.24 — 사용자 확인: 없는 말) → 뺀다"""
    t = Transcript("ko", [seg([("안녕히계세요", 34.10, 34.40)], relisten=True, vad=0.68, language_prob=0.244)])
    assert [why for _c, why in sc.select_segments(t).rejected] == ["language"]


def test_candidate_whisper_itself_is_unsure_about_is_dropped():
    """숨소리를 "오!"로 들은 후보 (사용자 확인) — Whisper 의 평균 로그 확률 -1.14: Whisper 가 원래 '받아 적기 실패'로
    보는 -1 보다 낮다 → 뺀다. 진짜로 확인된 "와우!"는 -0.36."""
    breath = seg([("오!", 60.47, 60.51)], relisten=True, vad=0.91, avg_logprob=-1.14, no_speech_prob=0.58)
    real = seg([("와우!", 137.16, 137.82)], relisten=True, vad=0.95, avg_logprob=-0.36, no_speech_prob=0.09)
    assert sc.candidate_problem(breath, "ko") == "unsure"
    assert sc.candidate_problem(real, "ko") is None


# ── 끊고 다시 읽은 말 (6단계 사용자 대본용 영상 — 편집 전 내레이션 녹음) ──


def test_candidate_in_a_gap_between_words_goes_into_the_sentence():
    """Whisper 는 끊고 다시 읽은 말을 한 번만 적는다: "오늘 제가 [멈춤] 오늘 제가 들려드릴…" → "오늘(1.7초) 제가(4.4초)
    들려드릴…". 그 빈틈을 다시 들은 "제가 오늘"은 받아 적은 낱말과 겹치지 않으므로 문장 안에 시간 순서로 넣는다."""
    main = seg([("오늘", 1.69, 1.93), ("제가", 4.40, 4.58), ("들려드릴", 4.68, 5.11), ("이야기는", 5.17, 5.61),
                ("세", 5.79, 5.89), ("가지입니다.", 5.93, 6.27)])
    gap = seg([("제가", 2.02, 2.22), ("오늘", 4.07, 4.25)], relisten=True)
    t = Transcript("ko", [main, gap])
    selection = sc.select_segments(t)
    assert texts(selection.segments) == ["오늘 제가 오늘 제가 들려드릴 이야기는 세 가지입니다."]
    assert texts(selection.added) == ["제가 오늘"] and selection.rejected == []
    cues = build_cues(t, CueOptions(max_lines=2))
    assert [c.text.replace("\n", " ") for c in cues] == ["오늘 제가", "오늘 제가 들려드릴 이야기는 세 가지입니다."]


def test_repeated_word_in_a_gap_is_not_a_duplicate():
    """빈틈에서 다시 읽은 짧은 말은 같은 문장에 같은 낱말이 있어도 넣는다 ("무서운 [멈춤] 무서운 자연을")"""
    main = seg([("담금주에는", 627.5, 628.4), ("무서운", 628.85, 629.75), ("자연을", 631.07, 631.39)])
    gap = seg([("무서운", 630.62, 630.90)], relisten=True)
    selection = sc.select_segments(Transcript("ko", [main, gap]))
    assert texts(selection.segments) == ["담금주에는 무서운 무서운 자연을"]


def test_candidate_inside_a_word_is_still_an_overlap():
    """빈틈이 아니라 받아 적은 낱말 자리에 든 후보는 같은 소리를 다시 들은 것 ("우와" 자리의 "와")"""
    main = seg([("어", 14.9, 15.1), ("우와", 15.77, 15.81), ("가자", 16.5, 16.8)])
    inside = seg([("와", 15.77, 15.79)], relisten=True)
    selection = sc.select_segments(Transcript("ko", [main, inside]))
    assert texts(selection.segments) == ["어 우와 가자"]
    assert [why for _c, why in selection.rejected] == ["overlap"]


def test_candidate_without_word_times_is_an_overlap():
    """단어 시간 맞추기 모델이 없는 언어는 낱말 시간이 없어 빈틈을 알 수 없다 → 겹치는 후보는 예전처럼 같은 소리
    (6단계 최종 검토: 빈틈에 넣으려다 낱말이 없어 멈추던 것)"""
    main = Segment(10.0, 14.0, "받아 적은 문장", [], vad=0.9)
    cand = Segment(12.0, 12.8, "다시 들은 말", [], vad=0.9, relisten=True,
                   confidence={"avg_logprob": -0.2, "no_speech_prob": 0.1})
    selection = sc.select_segments(Transcript("ko", [main, cand], aligned=False))
    assert texts(selection.segments) == ["받아 적은 문장"]
    assert [why for _c, why in selection.rejected] == ["overlap"]


def test_long_repeated_sentence_is_another_reading():
    """8음절 이상인 후보는 2초 안에 같은 말이 있어도 넣는다 — 같은 문장을 다시 읽은 것
    ("전갈독의 주요 성분은 단백질입니다."를 두 번). 짧은 외침은 여전히 같은 말을 두 번 들은 것 (위)."""
    first = seg([("전갈독의", 337.0, 337.6), ("주요", 337.7, 337.9), ("성분은", 338.0, 338.4),
                 ("단백질입니다.", 338.6, 340.5)])
    again = seg([("전갈독의", 340.64, 341.29), ("주요", 341.49, 341.67), ("성분은", 341.73, 342.17),
                 ("단백질입니다.", 342.53, 344.07)], relisten=True)
    selection = sc.select_segments(Transcript("ko", [first, again]))
    assert texts(selection.segments) == ["전갈독의 주요 성분은 단백질입니다."] * 2


def quiet_recording(parts, total=30.0):
    """조용한 녹음의 목소리 크기: [(시작, 끝, dB), …] 그 밖은 -75dB"""
    import base64

    from clipcaption.engine.transcript import VoiceLevels

    values = [next((d for a, b, d in parts if a <= k / 100 < b), -75) + 100 for k in range(int(total * 100))]
    return VoiceLevels(0.0, 0.01, base64.b64encode(bytes(values)).decode("ascii"))


def test_words_squeezed_into_silence_are_dropped():
    """Whisper 가 끊긴 말 뒤에 다시 읽은 말까지 적어 두면, 정렬이 그 낱말을 문장 끝 조용한 곳에 몰아 넣는다:
    "사람이 정말 무협지 속 만독불침처럼" — 말한 것은 "…무협지 속"까지, "만독불침처럼"은 0.2초에 6음절 (소리 없음).
    목소리가 없는 곳의 그 낱말을 빼고, 다시 읽은 곳(17.6초~)의 후보를 넣는다."""
    main = Segment(15.11, 17.0, "사람이 정말 무협지 속 만독불침처럼.", [
        Word("사람이", 15.11, 15.43, 1.0), Word("정말", 15.49, 15.88, 0.95), Word("무협지", 16.26, 16.64, 0.92),
        Word("속", 16.76, 16.78, 0.0), Word("만독불침처럼.", 16.80, 17.0, 0.13)], vad=1.0)
    retake = seg([("사람이", 17.57, 17.91), ("정말", 17.97, 18.31), ("무협지", 18.61, 18.97), ("속", 19.07, 19.15),
                  ("만독불침", 19.27, 19.88)], relisten=True)
    voice = quiet_recording([(15.1, 16.75, -15), (17.55, 19.9, -15)])
    t = Transcript("ko", [main, retake], voice=voice)
    selection = sc.select_segments(t)
    assert texts(selection.segments) == ["사람이 정말 무협지 속.", "사람이 정말 무협지 속 만독불침"]
    assert [w.text for w in selection.unvoiced] == ["만독불침처럼."]
    from clipcaption.engine.cli import describe_selection
    assert any("목소리가 없거나 너무 짧은 곳에 붙어 있던 낱말 1개" in line and "만독불침처럼" in line
               for line in describe_selection(selection))
    t.voice = None  # 목소리 크기를 모르면 (예전 결과) 빼지 않는다
    assert texts(sc.select_segments(t).segments)[0] == "사람이 정말 무협지 속 만독불침처럼."


def test_well_timed_words_in_silence_are_kept():
    """정렬이 제대로 된(빠르지 않고 점수가 높은) 낱말은 목소리 크기가 낮아도 빼지 않는다 (작게 말한 끝말)"""
    main = seg([("그래서", 1.0, 1.4), ("그랬구나", 1.5, 2.1)], score=0.9)
    t = Transcript("ko", [main], voice=quiet_recording([(1.0, 1.4, -15)]))
    assert texts(sc.select_segments(t).segments) == ["그래서 그랬구나"]


# ── 다시 읽기 조각 (끊고 다시 읽은 곳을 나눠 다시 받아 적은 것) ──


def piece(spec, of, **confidence):
    s = seg(spec, relisten=True, **{"avg_logprob": -0.2, "no_speech_prob": 0.1, **confidence})
    s.retake_of = of
    return s


def test_retake_pieces_replace_a_sentence_that_dropped_a_repeat():
    """"흥미진진한"을 두 번 읽었는데 Whisper 는 한 번만 적음 (사용자 확인 0:49) → 나눠 다시 들은 조각들을 쓴다.
    같은 낱말은 받아 적은 글자를 쓴다 ("독..." — 조각은 "돕구,"로 잘못 들음)"""
    main = seg([("흥미진진한", 49.38, 51.63), ("중국과", 51.74, 52.1), ("독...", 52.18, 52.28)])
    first = piece([("흥미진진한", 49.35, 50.06)], 49.38)
    second = piece([("흥미진진한", 50.95, 51.63), ("중국과", 51.74, 52.1), ("돕구,", 52.18, 52.40)], 49.38)
    selection = sc.select_segments(Transcript("ko", [main, first, second]))
    assert texts(selection.segments) == ["흥미진진한", "흥미진진한 중국과 독..."]
    assert [(m.text, len(p)) for m, p in selection.retakes] == [("흥미진진한 중국과 독...", 2)]
    assert selection.segments[1].words[0].start == 50.95
    from clipcaption.engine.cli import describe_selection
    assert any(line.startswith("끊고 다시 읽은 곳 1곳") and "흥미진진한 / 흥미진진한 중국과 독..." in line
               for line in describe_selection(selection))


def test_retake_pieces_may_leave_out_a_word_stretched_into_the_pause():
    """"…하는 야망이..." — 실제로는 "…하는"에서 끊고 "그들의 힘을…"부터 다시 읽음. 끝 낱말 하나는 조각에 없어도 된다"""
    main = seg([("이용하고자", 171.74, 172.42), ("하는", 172.56, 172.68), ("야망이...", 172.76, 174.12)])
    parts = [piece([("이용하고자", 171.74, 172.40), ("하는", 172.50, 172.70)], 171.74),
             piece([("그들의", 173.80, 174.15)], 171.74)]
    selection = sc.select_segments(Transcript("ko", [main] + parts))
    assert texts(selection.segments) == ["이용하고자 하는", "그들의"]


@pytest.mark.parametrize("pieces, why", [
    ([[("이용하고자", 171.74, 172.40)], [("그들의", 173.80, 174.15)]], "가운데 낱말이 없음"),
    ([[("이용하고자", 171.74, 172.40), ("하는", 172.5, 172.7), ("야망이", 172.8, 173.2)]], "더 들은 말이 없음"),
])
def test_retake_pieces_not_used(pieces, why):
    """조각이 받아 적은 낱말을 (처음·끝 하나 말고) 빠뜨렸거나, 더 들은 말이 없으면 받아 적은 그대로 둔다"""
    main = seg([("이용하고자", 171.74, 172.42), ("하는", 172.56, 172.68), ("야망이", 172.76, 173.2)])
    selection = sc.select_segments(Transcript("ko", [main] + [piece(p, 171.74) for p in pieces]))
    assert texts(selection.segments) == ["이용하고자 하는 야망이"], why
    assert selection.retakes == []


def test_hallucinated_retake_piece_is_dropped():
    """혼자 들으면 지어낸 말이 나오는 조각은 빼고 판단한다 (Whisper 확신 -1 미만)"""
    main = seg([("오늘", 1.69, 1.93), ("제가", 4.40, 4.58)])
    parts = [piece([("오늘", 1.67, 1.9), ("제가", 2.0, 2.2)], 1.69), piece([("시청해", 3.0, 3.3)], 1.69, avg_logprob=-1.5),
             piece([("오늘", 4.07, 4.25), ("제가", 4.4, 4.58)], 1.69)]
    selection = sc.select_segments(Transcript("ko", [main] + parts))
    assert texts(selection.segments) == ["오늘 제가", "오늘 제가"]
    assert [why for _c, why in selection.rejected] == ["unsure"]


def test_relistened_words_right_after_a_retake_piece_are_kept():
    """조각 바로 뒤 빈틈에서 다시 들은 말은 조각과 낱말이 겹치지 않으면 다른 말이다 — 뺄 것이 아니라 넣는다
    (사용자 대본용 영상 7:19 "독의 양 [끊김] 양과 농도도 제각기 다 다르죠")"""
    main = seg([("흥미진진한", 49.38, 51.63), ("중국과", 51.74, 52.1)])
    parts = [piece([("흥미진진한", 49.35, 50.06)], 49.38),
             piece([("흥미진진한", 50.95, 51.63), ("중국과", 51.74, 52.1)], 49.38)]
    after = seg([("이야기", 52.095, 52.5)], relisten=True)
    selection = sc.select_segments(Transcript("ko", [main] + parts + [after]))
    assert " ".join(texts(selection.segments)) == "흥미진진한 흥미진진한 중국과 이야기"
    assert selection.rejected == []


def guessed_case(last_word, voice_parts):
    main = seg([("하는", 172.56, 172.68), ("야망이...", 172.76, 174.12)])
    parts = [piece([("하는", 172.5, 172.7)], 172.56),
             piece([("그들의", 173.84, 174.18), ("야망이", 175.91, 176.33)], 172.56)]
    parts[-1].words.append(last_word)
    t = Transcript("ko", [main] + parts, voice=quiet_recording(voice_parts, total=180))
    return sc.select_segments(t)


def test_word_made_up_from_a_cut_off_sound_is_dropped():
    """조각 끝에 더 들은 낱말인데 그 자리 목소리가 음절에 비해 너무 짧으면 뺀다 — 사용자 대본용 영상 2:56
    "야망이 [반… 끊김]"의 0.14초 소리를 Whisper 가 "발생합니다"(5음절, 0.12초, 정렬 점수 0.17)로 적음"""
    voice = [(172.5, 172.7, -15), (173.84, 174.18, -15), (175.91, 176.33, -15), (176.4, 176.54, -20)]
    selection = guessed_case(Word("발생합니다.", 176.41, 176.53, 0.17, 0.96), voice)
    assert texts(selection.segments) == ["하는", "그들의 야망이..."]
    assert [w.text for w in selection.unvoiced] == ["발생합니다."]


def test_short_word_with_enough_voice_is_kept():
    """정렬이 끝에 몰아 붙였어도 그 뒤로 목소리가 이어지면(정렬은 보통 일찍 끝남) 진짜 말 — 남긴다"""
    voice = [(172.5, 172.7, -15), (173.84, 174.18, -15), (175.91, 176.33, -15), (176.4, 176.75, -20)]
    selection = guessed_case(Word("거죠.", 176.41, 176.47, 0.1, 0.96), voice)
    assert texts(selection.segments) == ["하는", "그들의 야망이... 거죠."]
    assert selection.unvoiced == []
