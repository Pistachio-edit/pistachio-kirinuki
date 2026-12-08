"""인식 결과 → 자막 블록 나누기 (engine/cues.py)."""

import pytest

from clipcaption.engine.cues import (
    Cue,
    CueOptions,
    build_cues,
    default_max_chars,
    timed_words,
    wrap_lines,
)
from clipcaption.engine.timing import apply_timing
from clipcaption.engine.transcript import Segment, Transcript, Word


def fix_timing(cues, min_duration):
    """2단계의 시간 정리와 같은 조건 (최소 표시 시간만)"""
    return apply_timing(cues, CueOptions(min_duration=min_duration))


def split_words(words, max_chars, max_lines, pause_split, joiner=" "):
    """단어들 → 자막별 단어 목록 (한 문장으로 보고 build_cues 로 나눔)"""
    segment = Segment(words[0].start, words[-1].end, joiner.join(w.text for w in words), words)
    options = CueOptions(max_chars_per_line=max_chars, max_lines=max_lines, pause_split=pause_split, min_duration=0)
    texts = [c.text.replace("\n", joiner).split(joiner) if joiner else list(c.text.replace("\n", "")) for c in
             build_cues(Transcript("ko" if joiner else "ja", [segment]), options)]
    by_text = iter(words)
    return [[next(by_text) for _ in chunk] for chunk in texts]


def words_from(spec):
    """[("안녕", 0.0, 0.4), ...] → Word 목록"""
    return [Word(text, start, end, 0.9) for text, start, end in spec]


def line_lengths(text):
    return [len(line) for line in text.split("\n")]


# ── 단어 시간 채우기 ──


def test_timed_words_keeps_aligned_words():
    seg = Segment(0.0, 1.0, "안녕 하세요", words_from([("안녕", 0.1, 0.4), ("하세요", 0.5, 0.9)]))
    words = timed_words(seg)
    assert [(w.text, w.start, w.end) for w in words] == [("안녕", 0.1, 0.4), ("하세요", 0.5, 0.9)]


def test_timed_words_fills_missing_between_neighbors():
    """정렬에 실패한 단어(숫자 등)는 앞뒤 단어 사이 시간을 나눠 갖는다"""
    seg = Segment(0.0, 3.0, "a 2024 b", [Word("a", 0.0, 1.0), Word("2024"), Word("b", 2.0, 3.0)])
    words = timed_words(seg)
    assert words[1].text == "2024"
    assert (words[1].start, words[1].end) == (1.0, 2.0)
    assert all(w.has_time for w in words)


def test_timed_words_missing_at_edges_use_segment_bounds():
    seg = Segment(1.0, 4.0, "x y z", [Word("x"), Word("y", 2.0, 3.0), Word("z")])
    words = timed_words(seg)
    assert (words[0].start, words[0].end) == (1.0, 2.0)
    assert (words[2].start, words[2].end) == (3.0, 4.0)


def test_timed_words_without_word_info_spreads_segment_time():
    seg = Segment(10.0, 14.0, "하나 둘셋넷", [])
    words = timed_words(seg)
    assert [w.text for w in words] == ["하나", "둘셋넷"]
    assert words[0].start == 10.0 and words[-1].end == 14.0
    # 글자 수 비율 2:3
    assert abs((words[0].end - words[0].start) - 1.6) < 0.01


def test_timed_words_no_time_at_all_gives_nothing():
    assert timed_words(Segment(None, None, "시간 없음", [])) == []


def test_timed_words_language_without_spaces_splits_characters():
    seg = Segment(0.0, 3.0, "こんにちは", [])
    assert [w.text for w in timed_words(seg, joiner="")] == list("こんにちは")


# ── 줄바꿈 ──


def test_wrap_short_text_stays_one_line():
    assert wrap_lines(["오늘", "날씨"], 16, 2) == "오늘 날씨"


def test_wrap_balances_two_lines():
    texts = ["오늘은", "정말", "재미있는", "게임을", "해볼", "거예요"]  # 전체 26자
    text = wrap_lines(texts, 16, 2)
    lengths = line_lengths(text)
    assert len(lengths) == 2
    assert max(lengths) <= 16
    assert abs(lengths[0] - lengths[1]) <= 4  # 한쪽에 몰리지 않음
    assert text.replace("\n", " ") == " ".join(texts)  # 단어 순서·내용 그대로


def test_wrap_never_drops_words_even_if_too_long():
    texts = ["가" * 10] * 5  # 2줄 × 16자에 들어갈 수 없음
    text = wrap_lines(texts, 16, 2)
    assert len(text.split("\n")) == 2
    assert text.replace("\n", " ") == " ".join(texts)


def test_wrap_without_spaces():
    text = wrap_lines(list("あいうえおかきくけこさしすせそたちつてと"), 13, 2, joiner="")
    assert text.replace("\n", "") == "あいうえおかきくけこさしすせそたちつてと"
    assert max(line_lengths(text)) <= 13


# ── 자막 나누기 ──


def test_split_on_long_pause():
    words = words_from([("하나", 0.0, 0.5), ("둘", 0.6, 1.0), ("셋", 3.0, 3.5)])
    chunks = split_words(words, 16, 2, pause_split=1.0)
    assert [[w.text for w in c] for c in chunks] == [["하나", "둘"], ["셋"]]


def test_split_long_run_into_cues_that_fit():
    texts = ["이번", "보스는", "패턴이", "정말", "까다로워서", "여러", "번", "죽었는데요", "그래도", "포기하지", "않고", "계속", "도전해", "보겠습니다"]
    words = words_from([(t, i * 0.4, i * 0.4 + 0.35) for i, t in enumerate(texts)])
    chunks = split_words(words, 16, 2, pause_split=1.0)
    assert len(chunks) >= 2
    assert [w.text for c in chunks for w in c] == texts  # 순서·내용 그대로
    for chunk in chunks:
        lines = wrap_lines([w.text for w in chunk], 16, 2).split("\n")
        assert len(lines) <= 2 and max(map(len, lines)) <= 16


def test_split_chunks_are_balanced():
    """마지막에 한 단어만 덩그러니 남지 않게 비슷한 길이로 나눈다"""
    texts = ["단어"] * 13  # 2글자 × 13 = 38자 (띄어쓰기 포함) → 한 자막(최대 33자)에 안 들어감
    words = words_from([(t, i * 0.3, i * 0.3 + 0.25) for i, t in enumerate(texts)])
    chunks = split_words(words, 16, 2, pause_split=1.0)
    sizes = [len(c) for c in chunks]
    assert len(sizes) == 2 and abs(sizes[0] - sizes[1]) <= 1


# ── 시간 정리 ──


def test_fix_timing_removes_overlap_and_sorts():
    cues = fix_timing([Cue(2.0, 3.0, "둘"), Cue(0.0, 2.5, "하나")], min_duration=0.5)
    assert [c.text for c in cues] == ["하나", "둘"]
    assert cues[0].end == 2.0  # 다음 자막 시작에서 끝남


def test_fix_timing_extends_very_short_cues():
    cues = fix_timing([Cue(1.0, 1.1, "짧음"), Cue(5.0, 6.0, "다음")], min_duration=0.5)
    assert cues[0].end == 1.5


def test_fix_timing_short_cue_does_not_run_into_next():
    cues = fix_timing([Cue(1.0, 1.1, "짧음"), Cue(1.3, 2.0, "다음")], min_duration=0.5)
    assert cues[0].end == 1.3


def test_short_cue_stays_readable_by_default():
    """기본값: 짧은 말도 1초는 보인다 (다음 자막이 그 전에 시작하면 거기까지만)"""
    transcript = Transcript("ko", [
        Segment(1.0, 1.3, "오케이", words_from([("오케이", 1.0, 1.3)])),
        Segment(5.0, 5.2, "어", words_from([("어", 5.0, 5.2)])),
        Segment(5.6, 6.0, "가자", words_from([("가자", 5.6, 6.0)])),
    ])
    cues = build_cues(transcript)
    # "어" 는 다음 문장이 1초 안에 시작해서 1초를 보여 줄 수 없으므로 "가자" 와 합친다 (SPEC.md 4.1 문장 단위 분리)
    assert [(c.start, c.end, c.text) for c in cues] == [(1.0, 2.0, "오케이"), (5.0, 6.0, "어 가자")]
    # 말이 끊겨서(0.4초 ≥ 0.3초) 따로 나뉘면, 다음 자막이 시작할 때까지만 보인다
    cues = build_cues(transcript, CueOptions(pause_split=0.3))
    assert [(c.start, c.end) for c in cues] == [(1.0, 2.0), (5.0, 5.6), (5.6, 6.6)]


def test_fix_timing_same_start_still_positive_length():
    cues = fix_timing([Cue(1.0, 1.0, "a"), Cue(1.0, 2.0, "b")], min_duration=0.5)
    assert all(c.end > c.start for c in cues)


# ── 전체 ──


def sample_transcript():
    seg1 = Segment(0.5, 2.0, "안녕하세요 여러분", words_from([("안녕하세요", 0.5, 1.2), ("여러분", 1.3, 2.0)]))
    seg2 = Segment(4.0, 9.0, "오늘은 새로 나온 게임을 처음부터 끝까지 같이 해보겠습니다", words_from([
        ("오늘은", 4.0, 4.4), ("새로", 4.5, 4.8), ("나온", 4.9, 5.2), ("게임을", 5.3, 5.8),
        ("처음부터", 5.9, 6.6), ("끝까지", 6.7, 7.2), ("같이", 7.3, 7.6), ("해보겠습니다", 7.7, 9.0),
    ]))
    return Transcript(language="ko", segments=[seg1, seg2], engine="whisperx", model="test", aligned=True)


def test_build_cues_end_to_end():
    cues = build_cues(sample_transcript())
    assert cues[0].text == "안녕하세요 여러분"
    assert (cues[0].start, cues[0].end) == (0.5, 2.0)
    joined = " ".join(c.text.replace("\n", " ") for c in cues)
    assert joined == "안녕하세요 여러분 오늘은 새로 나온 게임을 처음부터 끝까지 같이 해보겠습니다"
    for prev, nxt in zip(cues, cues[1:]):
        assert prev.end <= nxt.start
    for cue in cues:
        assert cue.end > cue.start
        assert all(len(line) <= 16 for line in cue.text.split("\n"))


def test_build_cues_respects_options():
    cues = build_cues(sample_transcript(), CueOptions(max_chars_per_line=10, max_lines=1))
    assert all("\n" not in c.text and len(c.text) <= 10 for c in cues)


def test_default_max_chars_by_language():
    assert default_max_chars("ko") == 16
    assert default_max_chars("en") == 42
    assert default_max_chars(None) == 42


def test_build_cues_skips_segments_without_time():
    transcript = Transcript("ko", [Segment(None, None, "시간 없음", [])])
    assert build_cues(transcript) == []


# ── 늘어진 단어 고치기 (2단계 테스트 영상에서 발견: 문장 끝 단어가 수 초~수십 초로 늘어남) ──

from clipcaption.engine.cues import fix_stretched_words, max_word_duration  # noqa: E402


def test_max_word_duration():
    assert max_word_duration("없네요") == pytest.approx(0.8 + 3 * 0.4)
    assert max_word_duration("뭐였더라?") == pytest.approx(0.8 + 4 * 0.4)  # 문장부호는 세지 않음
    assert max_word_duration("a") == 1.0  # 최소값
    assert max_word_duration("unbelievable") == pytest.approx(0.8 + 12 * 0.1)


def test_normal_words_are_untouched():
    words = words_from([("안녕", 0.0, 0.5), ("우와", 1.0, 2.6)])  # 감탄사를 길게 끈 정도는 그대로
    assert fix_stretched_words(words, [(0.0, 3.0)]) == words


def test_stretched_word_is_cut_to_its_speech():
    """'뭐였더라?' 115.2~138.0 (22.9초) — 말소리는 115.2~115.6 에 있었다"""
    words = words_from([("뭐였더라?", 115.2, 138.0)])
    speech = [(100.0, 115.6), (116.3, 116.7), (135.0, 135.2)]
    [fixed] = fix_stretched_words(words, speech)
    assert (fixed.start, fixed.end) == (115.2, 115.6)


def test_stretched_word_never_longer_than_limit():
    words = words_from([("우유", 195.3, 200.7)])
    [fixed] = fix_stretched_words(words, [(195.3, 199.0)])  # 말소리 구간도 길면 최대 시간까지만
    assert fixed.start == 195.3
    assert fixed.end == pytest.approx(195.3 + max_word_duration("우유"))


def test_stretched_word_moves_to_where_speech_starts():
    """단어 앞부분에 말소리가 없으면 말소리가 처음 나오는 곳으로"""
    words = words_from([("저긴가봐요", 321.1, 328.1)])
    [fixed] = fix_stretched_words(words, [(300.0, 310.0), (327.5, 328.1), (330.0, 331.0)])
    assert (fixed.start, fixed.end) == (327.5, 328.1)


def test_stretched_word_without_speech_info_keeps_start():
    [fixed] = fix_stretched_words(words_from([("오케이", 333.6, 341.7)]), [])
    assert fixed.start == 333.6 and fixed.end == pytest.approx(333.6 + max_word_duration("오케이"))


def test_fixed_word_lets_subtitle_end_and_next_one_start():
    """늘어진 단어를 고치면 그 뒤 쉼에서 자막이 나뉘어, 말이 끝난 뒤 자막이 오래 남지 않는다"""
    seg = Segment(0.9, 13.5, "", words_from([
        ("어", 0.9, 1.0), ("이건", 1.2, 1.6), ("없네요", 1.8, 12.6), ("헉", 12.8, 13.5),
    ]))
    speech = [(0.0, 2.6), (12.4, 14.0)]
    cues = build_cues(Transcript("ko", [seg], speech=speech))
    assert [(c.start, c.end, c.text) for c in cues] == [(0.9, 2.6, "어 이건 없네요"), (12.8, 13.8, "헉")]  # 헉: 최소 1초
