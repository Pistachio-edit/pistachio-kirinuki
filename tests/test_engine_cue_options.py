"""자막 옵션이 실제 자막 결과에 반영되는지 (3-1단계 완료 조건: 옵션 변경이 결과에 반영됨).

인식 결과(단어별 시간) → build_cues(옵션) 로 끝까지 만들어 본다.
"""

import pytest

from clipcaption.engine.cues import build_cues
from clipcaption.engine.options import CueOptions
from clipcaption.engine.transcript import Segment, Transcript, Word


def seg(spec):
    """[("어,", 0.3, 0.4), ...] → 구간 하나"""
    words = [Word(t, s, e, 0.9) for t, s, e in spec]
    return Segment(words[0].start, words[-1].end, " ".join(w.text for w in words), words)


def texts(cues):
    return [c.text for c in cues]


def game_transcript():
    """테스트 영상 앞부분과 비슷한 짧은 말들"""
    return Transcript("ko", [
        seg([("어,", 0.32, 0.42), ("안", 0.47, 0.51), ("되겠다", 0.53, 0.59)]),
        seg([("지린다", 14.4, 14.7), ("지린다", 14.75, 15.0), ("여기", 15.1, 15.3), ("뭘까?", 15.35, 15.7)]),
        seg([("우와", 15.77, 16.1)]),
        seg([("진짜?", 16.2, 16.5), ("대박!", 16.55, 16.9)]),
    ])


# ── 문장부호 ──


def test_punctuation_each_on_off():
    t = game_transcript()
    assert texts(build_cues(t))[0] == "어, 안 되겠다"
    assert texts(build_cues(t, CueOptions(keep_comma=False)))[0] == "어 안 되겠다"
    all_text = " ".join(texts(build_cues(t, CueOptions(keep_question=False))))
    assert "?" not in all_text and "!" in all_text
    all_text = " ".join(texts(build_cues(t, CueOptions(keep_exclamation=False))))
    assert "!" not in all_text and "?" in all_text


def test_removing_punctuation_does_not_change_where_sentences_end():
    """'.' 을 빼도 문장 끝은 원래 부호로 알아본다"""
    t = Transcript("ko", [seg([("그래.", 0.0, 0.3), ("가자.", 0.4, 0.7)])])
    assert texts(build_cues(t, CueOptions(keep_period=False, min_duration=0))) == ["그래", "가자"]


def test_punctuation_only_word_sticks_to_previous():
    t = Transcript("ko", [seg([("그래", 0.0, 0.3), ("?", 0.3, 0.35)])])
    assert texts(build_cues(t)) == ["그래?"]
    assert texts(build_cues(t, CueOptions(keep_question=False))) == ["그래"]


# ── 글자 수·줄 수 ──


def long_sentence():
    words = ["이번", "보스는", "패턴이", "정말", "까다로워서", "여러", "번", "죽었는데요", "그래도", "포기하지", "않고",
             "계속", "도전해", "보겠습니다"]
    return Transcript("ko", [seg([(w, i * 0.35, i * 0.35 + 0.3) for i, w in enumerate(words)])]), words


@pytest.mark.parametrize("max_chars, max_lines", [(16, 2), (10, 1), (20, 1), (12, 3), (30, 2)])
def test_max_chars_and_lines(max_chars, max_lines):
    t, words = long_sentence()
    cues = build_cues(t, CueOptions(max_chars_per_line=max_chars, max_lines=max_lines))
    for cue in cues:
        lines = cue.text.split("\n")
        assert len(lines) <= max_lines
        assert all(len(line) <= max_chars for line in lines)
    assert " ".join(c.text.replace("\n", " ") for c in cues).split() == words  # 순서·내용 그대로


def test_more_room_means_fewer_cues():
    t, _ = long_sentence()
    small = build_cues(t, CueOptions(max_chars_per_line=10, max_lines=1))
    large = build_cues(t, CueOptions(max_chars_per_line=30, max_lines=2))
    assert len(large) < len(small)


# ── 줄바꿈 ──


def test_natural_breaks_on_off():
    t = Transcript("ko", [seg([("근데", 0.0, 0.2), ("왜", 0.25, 0.4), ("이렇게", 0.45, 0.8), ("다", 0.85, 0.9),
                               ("맘마를", 0.95, 1.3), ("좋아하세요", 1.35, 1.9)])])
    assert texts(build_cues(t, CueOptions(max_lines=2))) == ["근데 왜 이렇게\n다 맘마를 좋아하세요"]
    assert texts(build_cues(t, CueOptions(natural_breaks=False, max_lines=2))) == ["근데 왜 이렇게 다\n맘마를 좋아하세요"]
    # 기본은 한 줄 (2026-12-10 사용자 결정) — 끊기 좋은 자리에서 자막을 나눈다
    assert texts(build_cues(t)) == ["근데 왜 이렇게", "다 맘마를 좋아하세요"]


def test_natural_break_prefers_sentence_end_when_splitting_cues():
    """한 구간 안에 두 문장이 있고 자막 두 개로 나눠야 하면, 문장 끝에서 나눈다"""
    t = Transcript("ko", [seg([("잠깐만", 0.0, 0.4), ("기다려.", 0.45, 0.9), ("내가", 0.95, 1.1),
                               ("금방", 1.15, 1.4), ("가서", 1.45, 1.7), ("갖다줄게", 1.75, 2.2)])])
    cues = build_cues(t, CueOptions(max_chars_per_line=9, max_lines=1, sentence_split=False))
    assert texts(cues)[0] == "잠깐만 기다려"  # 마침표는 기본으로 빼도 나누기는 빼기 전의 부호로 정한다
    cues = build_cues(t, CueOptions(max_chars_per_line=10, max_lines=1, sentence_split=False, keep_period=True))
    assert texts(cues)[0] == "잠깐만 기다려."


def test_balance_on_off():
    t = Transcript("ko", [seg([("오늘은", 0.0, 0.3), ("정말", 0.35, 0.5), ("재미있는", 0.55, 0.9),
                               ("게임을", 0.95, 1.2), ("해볼", 1.25, 1.4), ("거예요", 1.45, 1.8)])])
    balanced = build_cues(t, CueOptions(natural_breaks=False, max_lines=2))[0].text.split("\n")
    filled = build_cues(t, CueOptions(natural_breaks=False, balance_lines=False, max_lines=2))[0].text.split("\n")
    assert abs(len(balanced[0]) - len(balanced[1])) < abs(len(filled[0]) - len(filled[1]))
    assert filled == ["오늘은 정말 재미있는 게임을", "해볼 거예요"]


def test_sentence_split_on_off():
    t = game_transcript()
    on = texts(build_cues(t, CueOptions(max_lines=2)))
    off = texts(build_cues(t, CueOptions(sentence_split=False, max_lines=2)))
    assert "지린다 지린다 여기 뭘까?" in on  # 문장마다 따로
    assert "우와 진짜? 대박!" in on  # 1초도 보여 줄 수 없는 짧은 문장들은 합친다
    assert len(off) < len(on)  # 말이 이어지는 짧은 문장들은 한 자막에
    assert any("뭘까?" in text and "우와" in text for text in off)


def test_sentence_split_inside_one_segment():
    t = Transcript("ko", [seg([("진짜?", 0.0, 0.3), ("대박!", 0.35, 0.7)])])
    assert texts(build_cues(t, CueOptions(min_duration=0))) == ["진짜?", "대박!"]
    assert texts(build_cues(t, CueOptions(sentence_split=False, min_duration=0))) == ["진짜? 대박!"]


def test_long_pause_always_splits():
    t = Transcript("ko", [seg([("하나", 0.0, 0.5), ("둘", 0.6, 1.0), ("셋", 3.0, 3.5)])])
    assert texts(build_cues(t, CueOptions(sentence_split=False))) == ["하나 둘", "셋"]
    assert texts(build_cues(t, CueOptions(sentence_split=False, pause_split=3.0))) == ["하나 둘 셋"]


@pytest.mark.parametrize("n", [1, 2, 3])
def test_shortform_words_per_cue(n):
    t, words = long_sentence()
    cues = build_cues(t, CueOptions(shortform_words=n, max_lines=2, max_chars_per_line=40))
    assert all("\n" not in c.text for c in cues)  # 한 줄
    # N단어 이하이거나, 띄어쓰기를 뺀 글자가 N×4자 이하 (짧은 낱말 여러 개는 한 단어처럼)
    assert all(len(c.text.split()) <= n or len(c.text.replace(" ", "")) <= n * 4 for c in cues)
    assert " ".join(c.text for c in cues).split() == words
    assert len(cues) <= -(-len(words) // n)  # 단어 수로만 셀 때보다 많지 않다


def test_shortform_natural_breaks_follow_punctuation():
    t = Transcript("ko", [seg([("어,", 0.0, 0.1), ("안", 0.15, 0.2), ("되겠다", 0.25, 0.6)])])
    assert texts(build_cues(t, CueOptions(shortform_words=1, min_duration=0))) == ["어,", "안 되겠다"]
    assert texts(build_cues(t, CueOptions(shortform_words=2, min_duration=0))) == ["어, 안 되겠다"]  # 5자 ≤ 8자


def test_shortform_language_without_spaces_uses_characters():
    chars = list("今日はとても楽しいゲームをします")
    t = Transcript("ja", [Segment(0.0, 3.2, "".join(chars), [Word(c, i * 0.2, i * 0.2 + 0.18) for i, c in enumerate(chars)])])
    cues = build_cues(t, CueOptions(shortform_words=1, min_duration=0))
    assert all(len(c.text) <= 4 for c in cues)
    assert "".join(c.text for c in cues) == "".join(chars)


def test_japanese_line_never_starts_with_small_kana_or_punctuation():
    chars = list("ちょっと待って、これはすごいですね。")
    t = Transcript("ja", [Segment(0.0, 3.6, "".join(chars), [Word(c, i * 0.2, i * 0.2 + 0.18) for i, c in enumerate(chars)])])
    for cue in build_cues(t, CueOptions(max_chars_per_line=6, max_lines=2)):
        for line in cue.text.split("\n"):
            assert line[0] not in "、。っょ"


def test_max_duration_splits_slow_speech():
    words = [(w, i * 1.0, i * 1.0 + 0.8) for i, w in enumerate(["천천히", "말하면", "자막이", "길어", "지는데", "요"])]
    t = Transcript("ko", [seg(words)])
    default = build_cues(t, CueOptions(pause_split=2.0, max_lines=2))
    short = build_cues(t, CueOptions(pause_split=2.0, max_duration=3.0, max_lines=2))
    assert len(default) == 1 and default[0].end - default[0].start <= 7.0
    assert len(short) > 1 and all(c.end - c.start <= 3.0 for c in short)


# ── 타이밍이 자막에 반영됨 ──


def test_timing_options_reach_the_cues():
    t = game_transcript()
    base = build_cues(t, CueOptions(min_duration=0))
    padded = build_cues(t, CueOptions(min_duration=0, lead_in_ms=100, lead_out_ms=100))
    assert padded[0].start == pytest.approx(base[0].start - 0.1)
    framed = build_cues(t, CueOptions(fps="25"))
    assert all(round(c.start * 25, 6) == round(c.start * 25) for c in framed)
    chained = build_cues(t, CueOptions(chain=True, chain_max_gap=1.0, min_duration=0))
    assert any(a.end == b.start for a, b in zip(chained, chained[1:]))


def test_default_result_has_no_overlap():
    for options in [CueOptions(), CueOptions(sentence_split=False), CueOptions(shortform_words=1),
                    CueOptions(lead_in_ms=500, lead_out_ms=500, chain=True, fps="29.97", min_gap_frames=2, max_cps=10)]:
        cues = build_cues(game_transcript(), options)
        for prev, nxt in zip(cues, cues[1:]):
            assert prev.end <= nxt.start
        assert all(c.end > c.start for c in cues)


def test_english_natural_break_with_long_lines():
    """한 줄이 긴 영어(42자)에서도 줄 길이 균형이 끊을 자리 점수를 덮어쓰지 않는다
    (Mac 음성 합성 시험: 'I think the first boss is in the / basement, …' 가 나왔었다)"""
    words = "I think the first boss is in the basement, so let's be careful.".split()
    t = Transcript("en", [seg([(w, i * 0.3, i * 0.3 + 0.25) for i, w in enumerate(words)])])
    assert texts(build_cues(t, CueOptions(max_lines=2))) == ["I think the first boss is in the basement,\nso let's be careful"]
    assert texts(build_cues(t, CueOptions(natural_breaks=False, max_lines=2))) == [
        "I think the first boss is in the\nbasement, so let's be careful"
    ]


# ── Premiere용: 앞부분 잘라 내기 (SPEC.md 4.3) ──


def test_cut_front_pulls_cues_and_drops_the_cut_part():
    t = game_transcript()
    cues = build_cues(t, CueOptions(min_duration=0), cut_front=1.0)
    base = build_cues(t, CueOptions(min_duration=0))
    assert "어, 안 되겠다" not in texts(cues)  # 0.32~0.59초: Premiere 에서 잘린 부분
    assert texts(cues) == texts(base)[1:]
    assert [c.start for c in cues] == pytest.approx([c.start - 1.0 for c in base[1:]])


def test_cut_front_word_crossing_the_cut_starts_at_zero():
    t = Transcript("ko", [seg([("어어어", 0.8, 1.5), ("가자", 1.6, 2.0)])])
    cues = build_cues(t, CueOptions(min_duration=0, lead_in_ms=500), cut_front=1.0)
    assert texts(cues) == ["어어어 가자"] and cues[0].start == 0.0  # 여분을 줘도 0초보다 앞으로 가지 않음


def test_cut_front_frames_follow_premiere_timeline():
    """프레임 맞춤은 자른 뒤에 한다 — Premiere 타임라인의 프레임과 맞아야 하므로"""
    t = game_transcript()
    cues = build_cues(t, CueOptions(fps="60"), cut_front=1.183)
    assert all(abs(c.start * 60 - round(c.start * 60)) < 0.06 for c in cues)
    assert all(abs(c.end * 60 - round(c.end * 60)) < 0.06 for c in cues)


# ── 숏폼: 짧은 낱말은 한 단어처럼, 자막 수는 가장 적게 (2026-12-09 사용자 확인: 너무 자잘하고 어색함) ──


def shortform(words, n=2):
    t = Transcript("ko", [seg([(w, i * 0.2, i * 0.2 + 0.18) for i, w in enumerate(words)])])
    return texts(build_cues(t, CueOptions(shortform_words=n, min_duration=0)))


def test_shortform_short_words_stay_together():
    assert shortform(["이거", "좀", "보자"]) == ["이거 좀 보자"]
    assert shortform(["시체인", "것", "같아"]) == ["시체인 것 같아"]


def test_shortform_splits_at_natural_place():
    assert shortform(["우유를", "좋아하는", "것", "같아"]) == ["우유를", "좋아하는 것 같아"]
    assert shortform(["거기서", "봤던", "건데", "꿈에서", "봤던", "건데", "이거"]) == [
        "거기서 봤던 건데", "꿈에서 봤던 건데", "이거"]


def test_shortform_long_words_still_follow_word_count():
    assert shortform(["외계인들이", "소들을", "납치한다는"]) == ["외계인들이", "소들을 납치한다는"]


def test_long_lines_for_script_videos():
    """한 줄 길게 (대본 프리셋 — 6단계 사용자 확인: 16자면 "지네, 도마뱀, 두꺼비 같은 / 독물을 술에…"처럼 어색하게,
    너무 잘게 나뉨): 언어별 기본 글자 수만 늘린다 (한국어 16 → 24, 영어는 원래 42 그대로). 직접 정한 글자 수가 먼저"""
    from clipcaption.engine.cues import default_max_chars

    assert (default_max_chars("ko"), default_max_chars("ko", True)) == (16, 24)
    assert default_max_chars("en", True) == default_max_chars("en") == 42
    words = "중국 사람들은 왜 뱀, 전갈, 지네, 도마뱀, 두꺼비 같은 동물을 술에 담궈마셨을까요?".split()
    t = Transcript("ko", [seg([(w, i * 0.4, i * 0.4 + 0.3) for i, w in enumerate(words)])])
    long = texts(build_cues(t, CueOptions(long_lines=True)))
    assert len(long) == 3 and long[-1] == "술에 담궈마셨을까요?"  # "…같은 동물을 / 술에" (사용자가 고른 자리)
    assert not any(c.endswith("같은") or c.startswith("같은") for c in long)
    # 16자에서는 자막 셋으로 나눌 방법이 "…두꺼비 같은 / 동물을…"뿐이라 (자막 수를 가장 적게가 먼저) 어색했다
    assert any(c.endswith("같은") for c in texts(build_cues(t)))
    assert texts(build_cues(t, CueOptions(long_lines=True, max_chars_per_line=16))) == texts(build_cues(t))
