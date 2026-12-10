"""텍스트 정리 (engine/textclean.py, SPEC.md 4.1 '텍스트 정리' · '3-2단계에서 정한 기본값과 동작')."""

import pytest

from clipcaption.engine import textclean as tc
from clipcaption.engine.cues import build_cues
from clipcaption.engine.options import CueOptions
from clipcaption.engine.textlists import Replacement, TextLists
from clipcaption.engine.transcript import Segment, Transcript, Word


def words_of(text: str, start: float = 0.0, step: float = 0.5) -> list[Word]:
    """띄어쓰기로 나눈 낱말마다 0.5초씩 (시험용)"""
    return [Word(w, round(start + k * step, 3), round(start + k * step + step * 0.8, 3)) for k, w in enumerate(text.split())]


def chars_of(text: str, start: float = 0.0, step: float = 0.2) -> list[Word]:
    """띄어쓰기가 없는 언어: 글자 하나가 단어 하나"""
    return [Word(c, round(start + k * step, 3), round(start + k * step + step, 3)) for k, c in enumerate(text)]


def texts(words) -> str:
    return " ".join(w.text for w in words)


def clean(text: str, language: str = "ko", lists: TextLists | None = None, **options) -> str:
    return texts(tc.clean_words(words_of(text), CueOptions(**options), lists or TextLists(), language))


# ── 기본값: 바뀌는 것 없음 (2단계·3-1단계 결과와 같게) ──


def test_defaults_change_nothing():
    text = "어 그 그 그래서 (웃음) 씨발 삼십 분 뭐 뭐"
    assert clean(text) == text


# ── 추임새 ──


@pytest.mark.parametrize("before, after", [
    ("어 맞네", "맞네"),
    ("어, 안 되겠다", "안 되겠다"),
    ("아 그래?", "그래?"),
    ("음... 그러니까", "그러니까"),
    ("음음 어어 좋아", "좋아"),  # 늘인 것도 같은 말
    ("어?", "어?"),  # 끝이 ? ! 이면 놀람·반응 — 남긴다
    ("어!", "어!"),
    ("아! 깜짝이야", "아! 깜짝이야"),
    ("그 사람", "그 사람"),  # '그,' 는 부호까지 같을 때만
    ("그, 그러니까", "그러니까"),
    ("그... 뭐였지", "뭐였지"),
    ("게인아 어디야", "게인아 어디야"),  # 낱말 일부는 건드리지 않는다
])
def test_fillers_korean(before, after):
    assert clean(before, remove_fillers=True) == after


def test_fillers_english_ignore_case():
    assert clean("Um, I think uh we should go", language="en", remove_fillers=True) == "I think we should go"
    assert clean("Umm hmm", language="en", remove_fillers=True) == ""


def test_fillers_language_without_list_does_nothing():
    assert clean("euh je pense", language="fr", remove_fillers=True) == "euh je pense"


def test_fillers_user_list():
    lists = TextLists()
    lists.add_fillers("ko", ["막"])
    lists.remove_fillers("ko", ["아"])
    assert clean("막 아 몰라", remove_fillers=True, lists=lists) == "아 몰라"


def test_fillers_japanese_whole_phrase_only():
    lists = TextLists()
    words = chars_of("えーと、これはえーとね")
    result = tc.clean_words(words, CueOptions(remove_fillers=True), lists, "ja", joiner="")
    # 문장부호 사이 전체가 추임새인 'えーと、' 만 뺀다 (뒤의 'えーとね' 는 그대로)
    assert "".join(w.text for w in result) == "これはえーとね"
    assert result[0].start == pytest.approx(0.8)  # 남은 글자는 원래 시간 그대로


def test_fillers_japanese_reaction_kept():
    result = tc.clean_words(chars_of("えー？"), CueOptions(remove_fillers=True), TextLists(), "ja", joiner="")
    assert "".join(w.text for w in result) == "えー？"


# ── 반복어 ──


@pytest.mark.parametrize("before, after", [
    ("그 그 그래서", "그래서"),
    ("뭐 뭐 뭐 뭐 뭐 뭐", "뭐"),
    ("뭐, 뭐, 뭐?", "뭐?"),  # 마지막 것을 남겨 부호를 살린다
    ("맞아 맞아", "맞아 맞아"),  # 긴 낱말의 되풀이는 강조라서 그대로
    ("지린다 지린다 여기", "지린다 지린다 여기"),
    ("이 이름 뭐야", "이 이름 뭐야"),  # 한 번만 나온 짧은 낱말은 말 더듬으로 보지 않는다
])
def test_repeats_korean(before, after):
    assert clean(before, remove_repeats=True) == after


def test_repeats_english():
    assert clean("I I I think the the game", language="en", remove_repeats=True) == "I think the the game"
    assert clean("we we went home", language="en", remove_repeats=True) == "went home"


def test_repeats_keep_start_time():
    """남는 낱말은 되풀이가 시작된 때부터 보인다"""
    result = tc.remove_repeats(words_of("그 그 그래서 가자", start=1.0))
    assert texts(result) == "그래서 가자"
    assert (result[0].start, result[0].end) == (1.0, pytest.approx(1.0 + 1.4))


def test_repeats_not_for_languages_without_spaces():
    words = chars_of("ここここ")
    assert tc.clean_words(words, CueOptions(remove_repeats=True), TextLists(), "ja", joiner="") == words


# ── 소리 태그 ──


@pytest.mark.parametrize("before, after", [
    ("(웃음) 진짜?", "진짜?"),
    ("[음악]", ""),
    ("그래(웃음) 가자", "그래 가자"),
    ("♪ ♪", ""),
    ("[박수 소리] 감사합니다", "감사합니다"),
])
def test_sound_tags_removed(before, after):
    assert clean(before, sound_tags="remove") == after


def test_sound_tag_across_words_keeps_neighbours_apart():
    result = tc.remove_sound_tags(words_of("좋아(박수 소리)가자"))
    assert texts(result) == "좋아 가자"
    assert result[0].end <= result[1].start


# ── 숫자 표기 ──


def test_numbers_digits_and_hangul():
    assert clean("삼십 분 남았어", numbers="digits") == "30분 남았어"
    assert clean("1번 2번 3번 문", numbers="hangul") == "일 번 이 번 삼 번 문"
    assert clean("이번 주에 이 분이", numbers="digits") == "이번 주에 이 분이"


def test_numbers_hangul_with_spaced_counter():
    assert clean("3 개 남았어", numbers="hangul") == "세 개 남았어"
    assert clean("3 층", numbers="hangul") == "삼 층"


def test_numbers_only_korean():
    assert clean("3 apples", language="en", numbers="hangul") == "3 apples"


def test_numbers_hangul_keeps_time_span():
    result = tc.convert_numbers(words_of("30분 남았어", start=2.0), "hangul")
    assert texts(result) == "삼십 분 남았어"
    assert result[0].start == 2.0 and result[1].end == pytest.approx(2.4)  # 원래 '30분' 의 시간을 나눠 가짐


# ── 찾아 바꾸기 목록 ──


def rules(*pairs):
    lists = TextLists()
    for find, replace in pairs:
        lists.add_replacement(find, replace)
    return lists


def test_replacements_inside_words_and_in_order():
    lists = rules(("유튭", "유튜브"), ("유튜브", "YouTube"))
    assert clean("유튭에서 봤어", lists=lists) == "YouTube에서 봤어"  # 위에서부터 차례로


def test_replacements_across_words_merge_time():
    lists = rules(("왓더 빡", "왓더빡"))
    result = tc.clean_words(words_of("왓더 빡! 진짜"), CueOptions(), lists, "ko")
    assert texts(result) == "왓더빡! 진짜"
    assert (result[0].start, result[0].end) == (0.0, pytest.approx(0.9))


def test_replacement_can_delete_and_add_spaces():
    assert clean("ㅋㅋ 웃기다", lists=rules(("ㅋㅋ", ""))) == "웃기다"
    assert clean("유튜브채널 구독", lists=rules(("유튜브채널", "유튜브 채널"))) == "유튜브 채널 구독"


def test_replacements_can_be_turned_off():
    assert clean("유튭", lists=rules(("유튭", "유튜브")), apply_replacements=False) == "유튭"


def test_replacements_language_without_spaces():
    lists = rules(("ゆーちゅーぶ", "YouTube"))
    result = tc.clean_words(chars_of("ゆーちゅーぶを見る"), CueOptions(), lists, "ja", joiner="")
    assert [w.text for w in result][:2] == ["YouTube", "を"]


# ── 비속어 ──


def test_profanity_mask():
    assert clean("아 씨발놈아 진짜", profanity="mask") == "아 **놈아 진짜"
    assert clean("what the FUCKING hell", language="en", profanity="mask") == "what the ****ING hell"


def test_profanity_remove_whole_word():
    assert clean("아 씨발놈아 진짜", profanity="remove") == "아 진짜"


def test_profanity_exceptions():
    assert clean("시발점이 어디야", profanity="mask") == "시발점이 어디야"


def test_profanity_user_list():
    lists = TextLists()
    lists.profanity = ["빡"]
    assert clean("왓더 빡!", profanity="mask", lists=lists) == "왓더 *!"


def test_profanity_off_by_default_and_runs_after_replacements():
    lists = rules(("ㅅㅂ", "씨발"))
    assert clean("ㅅㅂ", lists=lists, profanity="mask") == "**"


# ── 자막 만들기와 함께 ──


def test_build_cues_with_cleanup_keeps_word_times():
    transcript = Transcript("ko", [
        Segment(1.0, 2.0, "어 맞네", [Word("어", 1.0, 1.3), Word("맞네", 1.5, 2.0)]),
        Segment(4.0, 5.0, "음...", [Word("음...", 4.0, 5.0)]),
        Segment(7.0, 8.0, "어?", [Word("어?", 7.0, 8.0)]),
    ], aligned=True)
    cues = build_cues(transcript, CueOptions(remove_fillers=True))
    assert [(c.start, c.text) for c in cues] == [(1.5, "맞네"), (7.0, "어?")]  # 추임새만 있던 자막은 없어짐


def test_build_cues_uses_given_lists():
    transcript = Transcript("ko", [Segment(0.0, 1.0, "유튭", [Word("유튭", 0.0, 1.0)])], aligned=True)
    lists = TextLists(replacements=[Replacement("유튭", "유튜브")])
    assert build_cues(transcript, CueOptions(), lists=lists)[0].text == "유튜브"
    assert build_cues(transcript, CueOptions())[0].text == "유튭"  # 목록을 안 주면 기본 목록 (찾아 바꾸기 없음)


def test_punctuation_option_still_sees_sentence_end_after_cleanup():
    """비속어를 뺀 낱말의 '!' 는 앞 낱말로 옮겨 가고, 문장 끝(Whisper 가 나눈 구간)도 그대로다"""
    transcript = Transcript("ko", [
        Segment(0.0, 1.5, "가자 씨발!", [Word("가자", 0.0, 0.5), Word("씨발!", 0.6, 1.5)]),
        Segment(3.0, 4.0, "좋아", [Word("좋아", 3.0, 4.0)]),
    ], aligned=True)
    cues = build_cues(transcript, CueOptions(profanity="remove"))
    assert [c.text for c in cues] == ["가자!", "좋아"]
    assert [c.text for c in build_cues(transcript, CueOptions(profanity="remove", keep_exclamation=False))] == [
        "가자", "좋아"]


# ── 뺀 낱말의 문장 끝 부호 ──


@pytest.mark.parametrize("before, options, after", [
    ("알았어 음. 가자.", {"remove_fillers": True}, "알았어. 가자."),
    ("꺼져 씨발. 진짜", {"profanity": "remove"}, "꺼져. 진짜"),
    ("좋아, 음. 가자", {"remove_fillers": True}, "좋아, 가자"),  # 앞 낱말에 이미 부호가 있으면 그대로
    ("음. 가자", {"remove_fillers": True}, "가자"),  # 앞에 남은 낱말이 없음
    ("그게 음... 뭐였지", {"remove_fillers": True}, "그게 뭐였지"),  # 말줄임표는 문장 끝이 아니라 옮기지 않음
    ("알았어 음. 어. 가자", {"remove_fillers": True}, "알았어. 가자"),  # 둘 다 빼도 부호는 하나
])
def test_removed_word_passes_sentence_end_mark_to_previous_word(before, options, after):
    """'음.' 을 빼면서 마침표까지 사라지면 두 문장이 한 자막으로 합쳐지므로, 부호는 앞 낱말로 옮긴다"""
    assert clean(before, **options) == after


def test_sentence_split_kept_after_removing_filler_with_period():
    transcript = Transcript("ko", [Segment(0.0, 3.0, "알았어 음. 가자.", [
        Word("알았어", 0.0, 1.2), Word("음.", 1.3, 1.6), Word("가자.", 1.7, 3.0),
    ])], aligned=True)
    assert [c.text for c in build_cues(transcript, CueOptions(remove_fillers=True, keep_period=True))] == ["알았어.", "가자."]
    assert [c.text for c in build_cues(transcript, CueOptions(remove_fillers=True))] == ["알았어", "가자"]  # 기본: 마침표 빼기
