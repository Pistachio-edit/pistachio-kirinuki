"""자연스러운 줄바꿈 (engine/linebreak.py) — 끊을 자리 점수와 나누기."""

import pytest

from clipcaption.engine.cues import wrap_lines
from clipcaption.engine.linebreak import BAD, SLIGHTLY_BAD, best_breaks, break_cost, greedy_count


def ko(left, right, gap=0.0):
    return break_cost(left, right, gap, "ko")


# ── 끊을 자리 점수: 낮을수록 좋은 자리 ──


def test_after_punctuation_is_good():
    assert ko("그래.", "가자") < ko("그래", "가자")
    assert ko("어,", "그래") < ko("어", "그래")
    assert ko("그래.", "가자") < ko("어,", "그래")  # 문장 끝이 쉼표보다 더 좋은 자리


def test_pause_is_good_place():
    assert ko("그래서", "갔어", gap=0.4) < ko("그래서", "갔어", gap=0.0)


@pytest.mark.parametrize("left, right", [
    ("3", "개"),  # 숫자와 단위
    ("이", "게임"),  # 꾸미는 말
    ("안", "돼"),  # 부정
    ("할", "수"),  # 의존 명사 앞
    ("수", "있어"),  # 의존 명사 뒤
    ("먹을", "거야"),
    ("본", "적이"),
])
def test_korean_bad_places(left, right):
    assert ko(left, right) >= BAD


def test_dependent_noun_only_glues_to_its_predicate():
    assert ko("거", "같아") >= BAD and ko("줄", "몰랐어") >= BAD
    assert ko("거", "활성화") < BAD  # '다른 거 | 활성화' 는 괜찮다


def test_korean_auxiliary_verb_is_somewhat_bad():
    assert ko("해", "봐") > 0
    assert ko("하고", "있어") > 0
    assert ko("하고", "있어") > ko("하고", "나서")


def test_korean_light_verbs_stay_with_noun():
    """'활성화 | 되어있는', '게임 | 하자' 는 어색하다 (테스트 영상: '다른 거 활성화 / 되어있는 건 더 없나?')"""
    assert ko("활성화", "되어있는") >= BAD
    assert ko("게임", "하자") > 0
    assert ko("게임", "하나만") <= 0  # '하나' 는 '하다' 가 아님
    assert ko("진짜", "되게") <= 0  # '되게' (아주) 도 아님
    texts = ["다른", "거", "활성화", "되어있는", "건", "더", "없나?"]
    costs = [0.0] + [ko(a, b) for a, b in zip(texts, texts[1:])]
    assert wrap_lines(texts, 16, 2) == "다른 거 활성화\n되어있는 건 더 없나?"  # 길이만 보면
    assert "활성화\n되어있는" not in wrap_lines(texts, 16, 2, costs=costs)


def test_korean_game_word_is_not_mistaken_for_dependent_noun():
    """'게임' 은 '게'(것이)와 다르다 — 앞에서 끊어도 된다"""
    assert ko("오늘은", "게임") < BAD


def test_korean_conjunction_and_connective_endings():
    assert ko("갔는데", "그래서") < ko("갔는데", "밥을")  # 접속어 앞은 좋은 자리
    assert ko("그래서", "밥을") > ko("먹고", "나서")  # 접속어 바로 뒤는 별로
    assert ko("먹고", "나서") < ko("먹을", "나서")  # 연결 어미 뒤는 조금 좋음


def test_modifier_followed_by_punctuation_is_not_a_modifier():
    assert ko("그,", "뭐냐") < 0


def test_english_rules():
    assert break_cost("the", "game", 0, "en") >= BAD
    assert break_cost("game", "and", 0, "en") < break_cost("game", "is", 0, "en")
    assert break_cost("it.", "Then", 0, "en") < 0


@pytest.mark.parametrize("left, right", [("す", "。"), ("「", "こ"), ("ち", "ょ"), ("ラ", "ー")])
def test_japanese_line_start_rules(left, right):
    assert break_cost(left, right, 0, "ja", joins_without_spaces=True) >= BAD


def test_japanese_prefers_hiragana_to_kanji_boundary():
    good = break_cost("は", "学", 0, "ja", True)  # 私は | 学校
    bad = break_cost("学", "校", 0, "ja", True)  # 学 | 校
    assert good < bad


def test_chinese_punctuation():
    assert break_cost("好", "，", 0, "zh", True) >= BAD
    assert break_cost("好，", "我", 0, "zh", True) < 0


# ── 나누기 ──


def test_greedy_count():
    assert greedy_count([3, 3, 3], 7, 1) == 2
    assert greedy_count([20], 10, 1) == 1
    assert greedy_count([], 10, 1) == 0


def test_best_breaks_minimum_count_first():
    """자연스러운 자리를 따르느라 줄 수가 늘지 않는다"""
    costs = [0, 0, -1000, 0]  # 낱말 2 앞이 아주 좋은 자리여도
    breaks = best_breaks([4, 4, 4, 4], 9, 1, costs)
    assert len(breaks) == 2


def test_best_breaks_follows_costs_within_same_count():
    lengths = [3, 3, 3, 3]
    assert best_breaks(lengths, 11, 1) == [0, 2]  # 균형: 2 + 2
    assert best_breaks(lengths, 11, 1, costs=[0, -200, 0, 0]) == [0, 1]  # 좋은 자리가 있으면 거기서


def test_best_breaks_without_balance_fills_first_group():
    assert best_breaks([3, 3, 3, 3], 11, 1, balance=False) == [0, 3]


def test_best_breaks_allowed_constraint():
    breaks = best_breaks([1, 1, 1, 1], 100, 0, allowed=lambda a, b: b - a <= 2)
    assert breaks == [0, 2]


def test_wrap_lines_natural_break():
    """'근데 왜 이렇게 다 / 맘마를 …' 가 아니라 '근데 왜 이렇게 / 다 맘마를 …' (테스트 영상)"""
    texts = ["근데", "왜", "이렇게", "다", "맘마를", "좋아하세요"]
    costs = [0.0] + [ko(a, b) for a, b in zip(texts, texts[1:])]
    assert wrap_lines(texts, 16, 2, costs=costs) == "근데 왜 이렇게\n다 맘마를 좋아하세요"
    assert wrap_lines(texts, 16, 2) == "근데 왜 이렇게 다\n맘마를 좋아하세요"  # 자연스러운 줄바꿈 없이 길이만


def test_wrap_lines_without_balance():
    texts = ["오늘은", "정말", "재미있는", "게임을", "해볼", "거예요"]
    top, bottom = wrap_lines(texts, 16, 2, balance=False).split("\n")
    assert len(top) >= len(bottom) and len(top) <= 16
    assert (top, bottom) == ("오늘은 정말 재미있는 게임을", "해볼 거예요")


def test_korean_retrospective_modifier_is_slightly_bad():
    assert break_cost("봤던", "게임", language="ko") > 0
    assert break_cost("봤던,", "게임", language="ko") <= 0  # 부호로 끝나면 꾸밈말이 아니다


def test_korean_place_particle_is_not_connective():
    """'꿈에서', '거기서' 의 '서' 는 장소 조사 — '해서' 같은 이어 주는 말처럼 좋은 자리로 보지 않는다"""
    assert break_cost("꿈에서", "봤던", language="ko") == 0
    assert break_cost("먹어서", "좋아", language="ko") < 0


def test_korean_modifier_and_position_words_stay_together():
    """6단계 사용자 확인 (대본용 영상): "두꺼비 같은 / 독물을", "술 / 속에", "무협지 / 속", "둥글게 / 말고"가 어색함"""
    assert ko("같은", "독물을") >= BAD  # 꾸미는 말 뒤
    assert ko("않는", "몸이") >= BAD
    assert ko("독물을", "술에") < ko("같은", "독물을")
    assert ko("술", "속에") >= BAD and ko("무협지", "속") >= BAD  # 앞 명사에 붙는 자리 말 앞
    assert ko("두꺼비", "같은") >= BAD and ko("우리", "같이") < BAD  # '같은'은 앞 명사에 붙음 ('같이'는 '함께'도)
    assert ko("둥글게", "말고") > ko("말고", "잠겨")  # '-게'로 꾸미는 말 뒤
    assert ko("이렇게", "다") < SLIGHTLY_BAD and ko("할게", "그럼") < SLIGHTLY_BAD  # 이렇게·약속하는 말끝은 괜찮음
    assert ko("오늘은", "앞으로") < BAD  # 홀로 쓰는 '앞으로'


def test_list_of_items_is_kept_together():
    """늘어놓은 말 가운데의 쉼표("뱀, 전갈, | 지네,")는 좋은 자리가 아니다. 나열이 끝난 뒤나 다른 쉼표는 그대로"""
    assert break_cost("전갈,", "지네,", language="ko") > 0
    assert break_cost("지네,", "도마뱀", language="ko", before="전갈,") > 0
    assert break_cost("있고,", "전갈은", language="ko") < 0
    assert break_cost("그래서,", "우리는", language="ko") < 0
