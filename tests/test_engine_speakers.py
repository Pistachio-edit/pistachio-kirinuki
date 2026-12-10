"""화자 (engine/speakers.py) 와 화자 옵션 (5단계 — SPEC.md 4.1 '화자분리', '화자').

화자 구분 결과(누가 언제 말했는지)를 받아 적은 단어에 붙이고, 화자 옵션(화자가 바뀌면 새 자막, 대시 표시,
화자 표시, 화자 빼기·이름)이 자막에 반영되는지 본다.
"""

import json

import pytest

from clipcaption.engine.cues import build_cues
from clipcaption.engine.options import CueOptions
from clipcaption.engine.speakers import SpeakerChoices, SpeakerMap, speaker_numbers, summarize
from clipcaption.engine.transcript import Segment, Transcript, Word


def seg(spec):
    words = [Word(t, s, e, 0.9, 0.9) for t, s, e in spec]
    return Segment(words[0].start, words[-1].end, " ".join(w.text for w in words), words, vad=0.9)


def texts(cues):
    return [c.text for c in cues]


def dialogue() -> Transcript:
    """두 사람이 주고받는 말. pyannote 이름 순서(SPEAKER_00 이 나중에 말함)와 화자 번호는 상관없다."""
    return Transcript("ko", [
        seg([("안녕", 0.0, 0.4), ("반가워", 0.5, 0.9)]),
        seg([("나도", 1.1, 1.4), ("반가워", 1.5, 1.9)]),
        seg([("오늘", 3.5, 3.8), ("뭐", 3.9, 4.0), ("할까?", 4.1, 4.5)]),
    ], speaker_turns=[(0.0, 1.0, "SPEAKER_01"), (1.05, 2.0, "SPEAKER_00"), (3.4, 4.6, "SPEAKER_01")])


# ── 단어의 화자 ──


def test_word_speaker_is_the_most_overlapping_turn():
    mapping = SpeakerMap([(0.0, 1.5, "A"), (1.5, 3.0, "B")])
    words = [Word("가", 0.1, 0.6), Word("나", 0.7, 1.2), Word("다", 1.3, 2.1), Word("라", 2.2, 2.9)]
    assert mapping.word_speakers(words) == ["A", "A", "B", "B"]


def test_short_speaker_flip_inside_a_sentence_is_smoothed():
    """테스트 영상: 화자 구분이 "아 그래?"를 0.6초씩 두 화자로 나눴다 → 한 문장 안에서 1초도 안 되게 바뀐 화자는
    옆 말(더 길게 말한 쪽)의 화자로. 1초 넘게 이어진 말끼리는 그대로 나눈다."""
    mapping = SpeakerMap([(81.79, 82.48, "SPEAKER_01"), (82.48, 83.14, "SPEAKER_00")])
    assert mapping.word_speakers([Word("아", 81.85, 82.39), Word("그래?", 82.59, 83.19)]) == ["SPEAKER_00"] * 2
    # 가운데 0.3초만 다른 화자 → 앞뒤 화자로
    mapping = SpeakerMap([(0.0, 1.5, "A"), (1.5, 1.8, "B"), (1.8, 4.0, "A")])
    words = [Word("가", 0.1, 1.4), Word("나", 1.5, 1.8), Word("다", 1.9, 3.5)]
    assert mapping.word_speakers(words) == ["A", "A", "A"]


def test_word_outside_turns_follows_its_sentence_then_nearest():
    mapping = SpeakerMap([(0.0, 1.0, "A"), (5.0, 6.0, "B")])
    # 화자 구간 밖의 단어(1.2초) → 같은 문장의 다른 단어들의 화자 A
    assert mapping.word_speakers([Word("가", 0.2, 0.6), Word("나", 1.2, 1.4)]) == ["A", "A"]
    # 문장 전체가 밖이면 가까운(1초 안) 화자, 그것도 없으면 모름
    assert mapping.word_speakers([Word("다", 4.5, 4.8)]) == ["B"]
    assert mapping.word_speakers([Word("라", 2.5, 2.8)]) == [None]


def test_speaker_numbers_follow_first_words():
    t = dialogue()
    assert speaker_numbers(t) == {"SPEAKER_01": 1, "SPEAKER_00": 2}
    assert speaker_numbers(Transcript("ko", [])) == {}


def test_summary_shows_who_is_who():
    summary = summarize(dialogue())
    assert [(s.number, s.words, s.sample) for s in summary] == [(1, 5, "안녕 반가워 오늘 뭐 할까?"), (2, 2, "나도 반가워")]
    assert summary[0].talk_time == pytest.approx(2.2)


def test_speaker_label_default_and_name():
    choices = SpeakerChoices(names={1: "  철수 "})
    assert choices.label(1) == "철수" and choices.label(2) == "화자2"


# ── 화자 옵션이 자막에 반영됨 ──


def test_new_cue_when_speaker_changes():
    """화자가 바뀌면 새 자막 (기본 켜짐): 말 사이가 짧아도 나눈다"""
    t = dialogue()
    assert texts(build_cues(t)) == ["안녕 반가워", "나도 반가워", "오늘 뭐 할까?"]
    assert [c.speaker for c in build_cues(t)] == [1, 2, 1]
    mixed = build_cues(t, CueOptions(speaker_split=False, sentence_split=False))
    assert texts(mixed)[0] == "안녕 반가워 나도 반가워"  # 끄면 두 사람의 말이 한 자막에


def test_speaker_labels_prefix_and_names():
    t = dialogue()
    cues = build_cues(t, CueOptions(speaker_labels="prefix"))
    assert texts(cues) == ["[화자1] 안녕 반가워", "[화자2] 나도 반가워", "[화자1] 오늘 뭐 할까?"]
    named = build_cues(t, CueOptions(speaker_labels="prefix"), speakers=SpeakerChoices(names={2: "민수"}))
    assert texts(named)[1] == "[민수] 나도 반가워"
    assert texts(build_cues(t, CueOptions(speaker_labels="off"))) == ["안녕 반가워", "나도 반가워", "오늘 뭐 할까?"]


def test_excluded_speaker_is_left_out():
    """게임 캐릭터 대사를 다른 화자로 잡으면 그 화자를 빼서 자막에 넣지 않는다"""
    t = dialogue()
    assert texts(build_cues(t, speakers=SpeakerChoices(excluded=frozenset({2})))) == ["안녕 반가워", "오늘 뭐 할까?"]
    assert texts(build_cues(t, speakers=SpeakerChoices(excluded=frozenset({1})))) == ["나도 반가워"]


def test_dash_dialogue_for_quick_exchange():
    """대시 표시: 짧게 주고받는 두 화자의 한 줄짜리 말 → "- 안녕 반가워\\n- 나도 반가워" """
    t = dialogue()
    cues = build_cues(t, CueOptions(speaker_dash=True))
    assert texts(cues) == ["- 안녕 반가워\n- 나도 반가워", "오늘 뭐 할까?"]
    assert cues[0].start == pytest.approx(0.0) and cues[0].end == pytest.approx(1.9)
    # 다음 말이 '말이 끊기면 새 자막' 기준(여기서는 0.2초) 이상 뒤에 오면 따로
    assert texts(build_cues(t, CueOptions(speaker_dash=True, pause_split=0.2))) == [
        "안녕 반가워", "나도 반가워", "오늘 뭐 할까?"]
    # 숏폼(한 줄)에서는 대시를 쓰지 않는다
    assert all("- " not in c.text for c in build_cues(t, CueOptions(speaker_dash=True, shortform_words=2)))


def test_dash_keeps_cues_apart_even_without_speaker_split():
    t = dialogue()
    cues = build_cues(t, CueOptions(speaker_dash=True, speaker_split=False))
    assert texts(cues)[0] == "- 안녕 반가워\n- 나도 반가워"


def test_speaker_options_do_nothing_without_diarization():
    t = Transcript("ko", dialogue().segments)
    assert not t.diarized
    plain = texts(build_cues(t))
    assert texts(build_cues(t, CueOptions(speaker_labels="prefix", speaker_dash=True),
                            speakers=SpeakerChoices(excluded=frozenset({1})))) == plain


# ── 인식 결과 파일 (형식 2 — 6단계부터 3, 대본은 test_engine_script.py) ──


def test_transcript_saves_speaker_turns_and_new_fields():
    t = dialogue()
    t.segments.append(Segment(5.0, 5.4, "와우", [Word("와우", 5.0, 5.4, 0.8, 0.7)], vad=0.7, relisten=True,
                              confidence={"avg_logprob": -0.3, "no_speech_prob": 0.1}))
    data = json.loads(json.dumps(t.to_dict()))
    assert data["format"] >= 2
    again = Transcript.from_dict(data)
    assert again.speaker_turns == t.speaker_turns and again.diarized
    last = again.segments[-1]
    assert last.relisten and last.vad == 0.7 and last.words[0].vad == 0.7
    assert last.confidence == {"avg_logprob": -0.3, "no_speech_prob": 0.1}


def test_reads_stage_4_transcript_without_new_fields():
    """4단계까지 저장한 인식 결과(형식 1)도 그대로 읽는다 (화자·말소리 확률·후보 없음)"""
    data = {"format": 1, "language": "ko", "aligned": True, "segments": [
        {"start": 0.0, "end": 1.0, "text": "안녕", "words": [{"text": "안녕", "start": 0.0, "end": 1.0, "score": 0.9}]}]}
    t = Transcript.from_dict(data)
    assert not t.diarized and t.speaker_turns is None
    assert t.segments[0].vad is None and not t.segments[0].relisten
    assert texts(build_cues(t)) == ["안녕"]


def test_newer_transcript_format_is_refused():
    with pytest.raises(ValueError):
        Transcript.from_dict({"format": 99, "language": "ko", "segments": []})


def test_shift_moves_speaker_turns():
    """구간만 처리했을 때 원본 파일 시간으로 옮기면 화자 구간도 함께 옮긴다"""
    moved = dialogue().shifted(10.0)
    assert moved.speaker_turns[0] == (10.0, 11.0, "SPEAKER_01")
    assert texts(build_cues(moved)) == ["안녕 반가워", "나도 반가워", "오늘 뭐 할까?"]


def test_worker_output_with_speakers():
    data = {"language": "ko", "aligned": True, "segments": [
        {"start": 0.0, "end": 1.0, "text": "안녕", "vad": 0.9,
         "words": [{"word": "안녕", "start": 0.0, "end": 1.0, "score": 0.9, "vad": 0.9}]}],
        "speaker_turns": [[0.0, 1.0, "SPEAKER_00"]]}
    t = Transcript.from_worker_output(data)
    assert t.speaker_turns == [(0.0, 1.0, "SPEAKER_00")] and t.segments[0].words[0].vad == 0.9
    # 화자 구분을 하지 않았으면 None (0명과 구별)
    assert Transcript.from_worker_output({"language": "ko", "segments": []}).speaker_turns is None
    assert Transcript.from_worker_output({"language": "ko", "segments": [], "speaker_turns": []}).diarized is True


def test_unknown_words_take_the_sentence_speaker_before_smoothing():
    """화자 구간과 겹치지 않는 문장: 1초 안에서 가까운 화자를 찾은 단어와 못 찾은 단어가 섞이면, 못 찾은 단어도
    그 화자로 (짧은 화자 바뀜 다듬기에서 아는 화자가 '모름'으로 바뀌지 않게)"""
    mapping = SpeakerMap([(0.0, 1.0, "A")])
    words = [Word("가", 1.5, 1.7), Word("나", 2.5, 3.0), Word("다", 3.0, 3.6)]  # 가: A 에서 0.5초, 나·다: 1초 넘게
    assert mapping.word_speakers(words) == ["A", "A", "A"]
