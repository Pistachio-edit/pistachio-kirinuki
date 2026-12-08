"""한국어 숫자 표기 (engine/numbers_ko.py, SPEC.md 4.1 텍스트 정리 '숫자 표기')."""

import pytest

from clipcaption.engine import numbers_ko as nk


def digits(text: str) -> str:
    words = text.split()
    for i, j, new in reversed(nk.to_digits(words)):
        words[i:j] = [new]
    return " ".join(words)


@pytest.mark.parametrize("text, value", [
    ("삼십오", 35), ("이천이십육", 2026), ("삼만오천", 35000), ("백", 100), ("십", 10), ("만", 10000),
    ("백만", 1_000_000), ("일억이천만", 120_000_000), ("구십구", 99),
])
def test_parse_sino(text, value):
    assert nk.parse_sino(text) == value


@pytest.mark.parametrize("text", ["삼일", "사이", "천천", "십백", "이게", ""])
def test_parse_sino_rejects(text):
    assert nk.parse_sino(text) is None


@pytest.mark.parametrize("text, value", [("스물다섯", 25), ("두", 2), ("열한", 11), ("스무", 20), ("아흔아홉", 99)])
def test_parse_native(text, value):
    assert nk.parse_native(text) == value


@pytest.mark.parametrize("value, text", [
    (2026, "2026"), (10000, "1만"), (35000, "3만 5000"), (120_000_000, "1억 2000만"), (1_000_000, "100만"),
])
def test_format_digits(value, text):
    assert nk.format_digits(value) == text


@pytest.mark.parametrize("before, after", [
    ("삼십 분 남았어", "30분 남았어"),
    ("이백오십 개", "250개"),
    ("삼십분이야?", "30분이야?"),
    ("두 개 있어", "2개 있어"),
    ("스물다섯 살이야", "25살이야"),
    ("열두 시", "12시"),
    ("두 번째", "2번째"),
    ("두개", "2개"),
    ("삼만 오천 원", "3만 5000원"),
    ("백 원", "100원"),
    ("이천이십육년", "2026년"),
    ("백일 잔치", "100일 잔치"),  # 단위 바로 뒤 '일' 은 날짜
    ("삼십!", "30!"),
])
def test_to_digits(before, after):
    assert digits(before) == after


@pytest.mark.parametrize("text", [
    "이번 주에", "이 분 누구야", "구분해", "백골이 다 됐는데", "만일 그렇다면", "세대 차이", "열기", "한 번 해 봐",
    "하나도 없어", "천천히", "백만장자", "오 분", "십자가", "삼천포", "사이에", "일단 가자", "한시가 급해",
])
def test_to_digits_leaves_ordinary_words(text):
    """한글 숫자와 겹치는 흔한 낱말은 그대로 둔다"""
    assert digits(text) == text


@pytest.mark.parametrize("before, after", [
    ("30분이야?", "삼십 분이야?"),
    ("3개", "세 개"),
    ("25살", "스물다섯 살"),
    ("20명", "스무 명"),
    ("3시", "세 시"),
    ("13시", "십삼 시"),
    ("3시간", "세 시간"),
    ("1번", "일 번"),
    ("1번째", "첫 번째"),
    ("6월", "유월"),
    ("10월", "시월"),
    ("3월에", "삼월에"),
    ("2026년", "이천이십육 년"),
    ("1,000원", "천 원"),
    ("35000원", "삼만 오천 원"),
    ("10000원", "만 원"),
    ("100개", "백 개"),
    ("3이야", "삼이야"),
    ("3", "삼"),
])
def test_to_hangul(before, after):
    assert nk.to_hangul(before) == after


@pytest.mark.parametrize("word, following, after", [
    ("3", "개", "세"), ("25", "살이야", "스물다섯"), ("1", "번째", "첫"), ("12", "시", "열두"),
    ("13", "시", "십삼"), ("3", "층", "삼"), ("3", "개발자", "삼"), ("3", None, "삼"),
])
def test_to_hangul_looks_at_spaced_counter(word, following, after):
    """숫자만 따로 쓴 "3 개" 도 뒤 낱말의 단위 명사를 보고 읽는다"""
    assert nk.to_hangul(word, following) == after


@pytest.mark.parametrize("text", ["3.5", "007", "3D", "50%", "우와x3", "레벨3", "abc"])
def test_to_hangul_leaves_others(text):
    assert nk.to_hangul(text) is None
