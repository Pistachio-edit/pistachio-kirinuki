"""대본 파일 참고 (engine/script.py, 6단계).

완료 조건 "대본을 넣으면 대본 텍스트·용어가 자막에 반영됨":
- 대본 참고 교정: 받아 적은 말 중 대본 낱말과 발음이 비슷한데 틀린 것(고유명사·게임 용어)만 대본 글로 고친다.
- 대본 그대로 사용: 말한 대본 문장은 대본 글을 그대로 쓰고 시간만 말소리에 맞춘다. 애드리브는 받아 적은 대로,
  말하지 않은 대본 문장은 건너뛴다.
"""

import json
import zipfile

import pytest

from clipcaption.engine import script as sc
from clipcaption.engine.cues import build_cues, prepared_segments
from clipcaption.engine.options import CueOptions
from clipcaption.engine.transcript import TRANSCRIPT_FORMAT, Script, ScriptPiece, Segment, Transcript, Word

# ── 대본 파일 읽기 ──

SAMPLE = "진행자: 안녕하세요. 반갑습니다!\n(박수)\n\n[00:01:23] 오늘은 공포 게임입니다\n"
SAMPLE_SENTENCES = ["안녕하세요.", "반갑습니다!", "오늘은 공포 게임입니다"]


@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig", "cp949", "utf-16"])
def test_reads_text_files_in_common_encodings(tmp_path, encoding):
    """한국어 Windows 메모장(cp949), BOM 이 붙은 UTF-8, UTF-16 으로 저장한 대본도 읽는다"""
    path = tmp_path / "대본.txt"
    path.write_bytes(SAMPLE.encode(encoding))
    loaded = sc.load_script(path)
    assert loaded.script.sentences == SAMPLE_SENTENCES
    assert loaded.script.name == "대본.txt"  # 폴더 경로는 넣지 않는다
    assert loaded.lines == 2
    assert loaded.removed == {"speaker": 1, "direction": 1, "time": 1}


def test_cleaning_keeps_only_spoken_text():
    lines, removed = sc.clean_script_lines(
        "철수 : 가자!\n"
        "진행자 1: [작게] 조용히 (웃음) 해\n"
        "10:30에 만나요\n"  # 시간처럼 보여도 콜론 뒤가 붙어 있으면 말하는 글
        "주소는 https://example.com 입니다\n"
        "1:30 - 1:45 다음 장면\n"
        "영희\t어디야?\n"  # 탭으로 나눈 칸
        "【효과음】\n"
    )
    assert lines == ["가자!", "조용히 해", "10:30에 만나요", "주소는 https://example.com 입니다", "다음 장면", "영희",
                     "어디야?"]
    assert removed == {"speaker": 2, "direction": 3, "time": 1}


def test_attached_brackets_join_the_word():
    """괄호가 낱말에 붙어 있었으면 뺀 뒤에도 붙인다 (사용자 대본: "야망(?)이 반영된거죠")"""
    lines, removed = sc.clean_script_lines("야망(?)이 반영된거죠.\n사천당가(四川唐家)의 고향\n안타깝게도(?) 현실에\n"
                                           "자 (웃으며) 가자")
    assert lines == ["야망이 반영된거죠.", "사천당가의 고향", "안타깝게도 현실에", "자 가자"]
    assert removed == {"direction": 4}


# Mac 텍스트 편집기가 저장한 RTF 모양 (사용자 대본에서 줄인 것): 글자는 \uN, 서양 글꼴의 따옴표는 \'91 \'92
MAC_RTF = (
    "{\\rtf1\\ansi\\ansicpg949\\cocoartf2870\n"
    "\\cocoatextscaling0\\cocoaplatform0{\\fonttbl\\f0\\fswiss\\fcharset0 ArialMT;\\f1\\froman\\fcharset0 Times-Roman;}\n"
    "{\\colortbl;\\red255\\green255\\blue255;\\red0\\green0\\blue0;}\n"
    "{\\*\\expandedcolortbl;;\\cssrgb\\c0\\c0\\c0;}\n"
    "\\paperw11900\\paperh16840\\margl1440\\margr1440\\vieww11520\\viewh8400\\viewkind0\n"
    "\\pard\\pardeftab720\\partightenfactor0\n\n"
    "\\f0\\fs29 \\cf0 \\uc0\\u51064 \\u53944 \\u47196 \n\\f1\\fs24 \\\n\\\n\n"  # 인트로
    "\\f0\\fs29 \\'91\\uc0\\u50724 \\u46021 \\'92\\u51060 \\u46972 \\u44256  \\u54364 \\u54788 \\u54633 \\u45768 \\u45796 .\n"
    "\\f1\\fs24 \\\n\n"  # ‘오독’이라고 표현합니다.
    "\\f0\\fs29 \\uc0\\u50556 \\u47581 (?)\\u51060  \\u48152 \\u50689 \\u46108 \\u44144 \\u51424 .}"  # 야망(?)이 반영된거죠.
)


def test_reads_mac_textedit_rtf(tmp_path):
    """Mac 텍스트 편집기의 기본 저장 형식(.rtf) — 사용자가 넣은 대본이 이 형식이었다"""
    path = tmp_path / "대본.rtf"
    path.write_bytes(MAC_RTF.encode("ascii"))
    loaded = sc.load_script(path)
    assert loaded.script.sentences == ["인트로", "‘오독’이라고 표현합니다.", "야망이 반영된거죠."]
    assert loaded.removed == {"direction": 1}


def test_reads_word_style_rtf():
    """Windows Word 모양: 한국어 글꼴(fcharset129)의 글자는 cp949 두 바이트, \\uN 뒤 대체 글자(\\uc1)는 건너뜀.
    글꼴 표·문서 정보·머리글·각주·숨은 필드 명령은 글이 아니다."""
    rtf = (b"{\\rtf1\\ansi\\ansicpg1252\\deff0{\\fonttbl{\\f0\\froman\\fcharset0 Times New Roman;}"
           b"{\\f1\\fnil\\fcharset129 \\'b8\\'bc\\'c0\\'ba \\'b0\\'ed\\'b5\\'f1;}}"
           b"{\\info{\\title \\'c1\\'a6\\'b8\\'f1}{\\author x}}{\\*\\generator Writer;}"
           b"{\\header \\pard \\'b8\\'d3\\'b8\\'ae\\'b1\\'db\\par}"
           b"\\pard\\plain \\f1 \\'be\\'c8\\'b3\\'e7\\'c7\\'cf\\'bc\\'bc\\'bf\\'e4.\\par\n"
           b"\\f0 \\u48152?\\u44049\\'3f\\uc2\\u49845\\'bd\\'c0\\u45768\\'b4\\'cf\\uc1\\u45796?.\\line "
           b"{\\field{\\*\\fldinst HYPERLINK \"https://example.com\"}{\\fldrslt \\f1 \\'b8\\'b5\\'c5\\'a9}}"
           b"{\\footnote \\'b0\\'a2\\'c1\\'d6}\\tab \\{\\\\\\}\\~\\emdash \\ldblquote x\\rdblquote\\par}")
    lines = [line for line in sc.rtf_text(rtf).split("\n") if line.strip()]
    assert lines == ["안녕하세요.", "반갑습니다.", "링크\t{\\} —“x”"]


def test_bad_rtf(tmp_path):
    path = tmp_path / "대본.rtf"
    path.write_bytes(b"not rtf")
    with pytest.raises(sc.ScriptError, match="RTF 파일이 아닙니다"):
        sc.load_script(path)


def test_markdown_marks_are_removed(tmp_path):
    path = tmp_path / "대본.md"
    path.write_text("# 1부\n\n- **게인아** 조금만 기다려.\n1. 님들아!\n", encoding="utf-8")
    assert sc.load_script(path).script.sentences == ["1부", "게인아 조금만 기다려.", "님들아!"]


def test_sentence_split():
    assert sc.split_sentences("음... 그래 알았어. 가자!") == ["음... 그래 알았어.", "가자!"]  # 말줄임표는 문장 끝이 아님
    assert sc.split_sentences("Mr. Kim is here. Hi!") == ["Mr. Kim is here.", "Hi!"]
    assert sc.split_sentences("こんにちは。元気ですか？はい") == ["こんにちは。", "元気ですか？", "はい"]  # 띄어 쓰지 않은 문장
    assert sc.split_sentences("「行こう！」と言った。") == ["「行こう！」と言った。"]  # 따옴표 안의 부호에서는 나누지 않음


W = 'xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"'


def make_docx(path, body):
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("[Content_Types].xml", "<Types/>")
        z.writestr("word/document.xml", f'<?xml version="1.0" encoding="UTF-8"?><w:document {W}><w:body>{body}'
                                        "</w:body></w:document>")
    return path


def test_reads_docx(tmp_path):
    path = make_docx(tmp_path / "대본.docx", (
        "<w:p><w:r><w:t>진행자: 안녕하세요.</w:t></w:r><w:r><w:t xml:space=\"preserve\"> 반갑습니다!</w:t></w:r></w:p>"
        "<w:p><w:r><w:t>(웃으며)</w:t></w:r></w:p>"
        "<w:p><w:r><w:delText>지운 글</w:delText></w:r><w:r><w:t>오늘은</w:t></w:r>"
        "<w:r><w:br/><w:t>게임</w:t><w:tab/><w:t>방송</w:t></w:r></w:p>"
        "<w:tbl><w:tr><w:tc><w:p><w:r><w:t>표 안의 글</w:t></w:r></w:p></w:tc></w:tr></w:tbl>"
    ))
    loaded = sc.load_script(path)
    # 변경 내용 추적으로 지운 글은 넣지 않는다. 줄바꿈은 줄, 탭은 칸
    assert loaded.script.sentences == ["안녕하세요.", "반갑습니다!", "오늘은", "게임", "방송", "표 안의 글"]
    assert loaded.removed == {"speaker": 1, "direction": 1}


HP = 'xmlns:hp="http://www.hancom.co.kr/hwpml/2011/paragraph"'


def test_reads_hwpx_sections_in_order(tmp_path):
    path = tmp_path / "대본.hwpx"
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("mimetype", "application/hwp+zip")
        for n, text in [(0, "첫 줄<hp:lineBreak/>둘째 줄"), (2, "셋째 구역."), (10, "열한째 구역."), (1, "둘째 구역.")]:
            z.writestr(f"Contents/section{n}.xml",
                       f"<hs:sec xmlns:hs=\"x\" {HP}><hp:p><hp:run><hp:t>{text}</hp:t></hp:run></hp:p></hs:sec>")
    assert sc.load_script(path).script.sentences == ["첫 줄", "둘째 줄", "둘째 구역.", "셋째 구역.", "열한째 구역."]


def test_reads_subtitle_files(tmp_path):
    srt = tmp_path / "대본.srt"
    srt.write_text("1\n00:00:01,000 --> 00:00:02,000\n<i>안녕하세요</i>\n\n2\n00:00:03,000 --> 00:00:04,000\n"
                   "반갑습니다\n둘째 줄\n", encoding="utf-8")
    assert sc.load_script(srt).script.sentences == ["안녕하세요", "반갑습니다", "둘째 줄"]
    vtt = tmp_path / "대본.vtt"
    vtt.write_text("WEBVTT\n\nNOTE 메모입니다\n여러 줄 메모\n\nintro\n00:01.000 --> 00:02.000\n<v 철수>안녕하세요\n",
                   encoding="utf-8")
    assert sc.load_script(vtt).script.sentences == ["안녕하세요"]


@pytest.mark.parametrize("name, message", [
    ("대본.hwp", ".hwpx 나 .txt 로 저장"),
    ("대본.pdf", "PDF 는 읽을 수 없습니다"),
    ("대본.doc", ".docx 나 .txt 로 저장"),
    ("대본.xlsx", "대본으로 쓸 수 없는 파일"),
])
def test_unsupported_files_say_what_to_do(tmp_path, name, message):
    path = tmp_path / name
    path.write_bytes(b"x")
    with pytest.raises(sc.ScriptError, match=message):
        sc.load_script(path)


def test_bad_script_files(tmp_path):
    with pytest.raises(sc.ScriptError, match="찾을 수 없습니다"):
        sc.load_script(tmp_path / "없음.txt")
    empty = tmp_path / "빈 대본.txt"
    empty.write_text("(지문만 있음)\n\n", encoding="utf-8")
    with pytest.raises(sc.ScriptError, match="글이 없습니다"):
        sc.load_script(empty)
    broken = tmp_path / "망가진.docx"
    broken.write_bytes(b"not a zip")
    with pytest.raises(sc.ScriptError, match="망가졌을 수 있음"):
        sc.load_script(broken)
    no_body = tmp_path / "본문 없음.docx"
    with zipfile.ZipFile(no_body, "w") as z:
        z.writestr("other.xml", "<a/>")
    with pytest.raises(sc.ScriptError, match="본문을 찾지 못했습니다"):
        sc.load_script(no_body)


def test_too_long_script(tmp_path, monkeypatch):
    monkeypatch.setattr(sc, "MAX_SCRIPT_CHARS", 10)
    path = tmp_path / "긴 대본.txt"
    path.write_text("가" * 11, encoding="utf-8")
    with pytest.raises(sc.ScriptError, match="너무 깁니다"):
        sc.load_script(path)


# ── 발음 비교 ──


def sim(a, b, language="ko"):
    return sc.similarity(sc.sound_key(a, language), sc.sound_key(b, language))


def test_pronunciation_similarity():
    """테스트 영상에서 틀리게 받아 적은 말과 대본 낱말"""
    assert sim("게이나", "게인아") == 1.0  # 받침이 다음 글자로 넘어가 소리가 같다
    assert sim("방사", "반사") >= sc.CORRECT_SIMILAR
    assert sim("윤돌아", "님들아") >= sc.CORRECT_SIMILAR
    assert sim("우쓰", "웁스") >= sc.CORRECT_SIMILAR  # 된소리는 예사소리로 본다
    assert sim("3개", "세 개") == 1.0  # 숫자는 읽는 소리로
    assert sim("사과", "컴퓨터") < sc.SIMILAR
    assert sc.sound_key("カタカナ", "ja") == sc.sound_key("かたかな", "ja")  # 가타카나·히라가나는 같은 소리


# ── 맞춰 보기 (테스트 영상과 비슷한 짧은 예) ──


def seg(start, text, step=0.4):
    """낱말마다 0.4초씩 (0.3초 말하고 0.1초 쉼)"""
    words = [Word(w, round(start + k * step, 3), round(start + k * step + 0.3, 3), 0.9, 0.9)
             for k, w in enumerate(text.split())]
    return Segment(words[0].start, words[-1].end, text, words, vad=0.9)


SEGMENTS = [
    seg(10.0, "게이나 조금만 기다려"),
    seg(20.0, "아 진짜 너무 무섭다 이거"),  # 대본에 없는 말 (애드리브)
    seg(30.0, "하하하 윤돌아!"),
    seg(40.0, "이거 진짜 무섭다 아 저기 뭐야 저거 빨리 나가자"),  # 대본 문장 가운데 애드리브
    seg(50.0, "음 문을 열어 음 보자"),  # 대본 문장 가운데 짧은 "음"
]
SENTENCES = ["오늘은 공포 게임 방송입니다.", "게인아 조금만 기다려.", "하하하 님들아!", "이거 진짜 무섭다 빨리 나가자.",
             "문을 열어 보자."]


def transcript(sentences=SENTENCES, segments=SEGMENTS, aligned=True, pieces=None, language="ko"):
    return Transcript(language, [Segment(s.start, s.end, s.text, list(s.words), s.vad) for s in segments],
                      "whisperx", "large-v3", aligned, script=Script("대본.txt", list(sentences), pieces or []))


def apply(t, mode, adlibs=False):
    return sc.apply_script(t, prepared_segments(t), mode, " ", adlibs)


def texts(result):
    return [s.text for s in result.segments]


def test_correct_mode_fixes_only_misheard_words():
    """대본 참고 교정: 발음이 비슷한 틀린 낱말만 고치고 문장·시간·애드리브는 그대로"""
    result = apply(transcript(), "correct")
    assert result.mode == "correct" and result.note is None
    assert result.sentences == 5 and result.spoken == 4
    assert result.skipped == ["오늘은 공포 게임 방송입니다."]  # 말하지 않은 대본 문장
    assert result.changes == [(10.0, "게이나", "게인아"), (30.4, "윤돌아!", "님들아!")]
    assert texts(result) == ["게인아 조금만 기다려", "아 진짜 너무 무섭다 이거", "하하하 님들아!",
                             "이거 진짜 무섭다 아 저기 뭐야 저거 빨리 나가자", "음 문을 열어 음 보자"]
    first = result.segments[0].words[0]
    assert (first.text, first.start, first.end) == ("게인아", 10.0, 10.3)  # 시간은 받아 적은 그대로
    assert not result.open_ends


def test_correct_mode_keeps_changed_endings():
    """말끝·조사를 바꿔 말한 것은 받아 적기가 틀린 것이 아니므로 고치지 않는다"""
    t = transcript(["이제 다 됐다 문을 열자."], [seg(5.0, "이제 다 됐어 문을 열자")])
    result = apply(t, "correct")
    assert result.spoken == 1 and result.changes == []
    assert texts(result) == ["이제 다 됐어 문을 열자"]


@pytest.mark.parametrize("heard, written, variation", [
    ("됐어", "됐다", True), ("이거", "이게", True), ("찾았어요.", "찾았다!", True), ("스킬", "스킬을", True),
    ("좋아요", "좋아", True),
    ("포탈건", "포탈검", False), ("크레비안", "크레비온", False), ("방사", "반사", False), ("윤돌아!", "님들아!", False),
])
def test_ending_variation(heard, written, variation):
    """말끝·조사만 다르면 바꿔 말한 것, 낱말 앞부분이나 이름·용어가 다르면 받아 적기가 틀린 것"""
    assert sc._ending_variation(heard, written, "ko") is variation


def test_correct_mode_keeps_spoken_ending_of_long_words():
    """Mac 음성 합성 시험: "쿼르탄 검을 찾았어요"를 대본 "찾았다!"로 바꾸지 않는다"""
    t = transcript(["쿼르탄 검을 찾았다!"], [seg(5.0, "쿼르탄 검을 찾았어요.")])
    result = apply(t, "correct")
    assert result.spoken == 1 and result.changes == []
    assert texts(apply(t, "use")) == ["쿼르탄 검을 찾았다!"]  # 대본 그대로 사용은 대본 글


def test_correct_mode_needs_neighbouring_script_words():
    """대본 문장의 다른 낱말과 함께 말했을 때만 고친다 (우연히 비슷한 낱말 하나만으로는 고치지 않음)"""
    t = transcript(["게인아 조금만 기다려."], [seg(5.0, "게이나"), seg(60.0, "조금만 기다려")])
    result = apply(t, "correct")
    assert result.changes == []
    assert texts(result) == ["게이나", "조금만 기다려"]


def test_use_mode_writes_script_text_only():
    """대본 그대로 사용(기본): 말한 대본 문장은 대본 글(문장부호 포함), 대본에 없는 말은 넣지 않음 (2026-12-10 사용자
    결정: "아, 음 이런 말도 다 빼고 완전 대본대로만"), 말하지 않은 문장은 건너뜀. 애드리브 자리에서 대본 문장을 나눈다"""
    result = apply(transcript(), "use")
    assert result.mode == "use" and result.skipped == ["오늘은 공포 게임 방송입니다."]
    assert texts(result) == ["게인아 조금만 기다려.", "하하하 님들아!", "이거 진짜 무섭다", "빨리 나가자.",
                             "문을 열어 보자."]
    assert result.changes == [(10.0, "게이나", "게인아"), (30.4, "윤돌아!", "님들아!")]
    assert 2 in result.open_ends and result.kept_words == 0 and result.dropped_words == 10
    # 대본 줄 가운데의 낱말 하나("무섭다")가 애드리브에 나왔다고 대본을 읽은 것으로 보지 않는다
    assert result.fragments == 0


def test_use_mode_with_adlibs_keeps_them():
    """'애드리브 남기기'를 켜면 대본에 없는 4음절 이상 말은 받아 적은 대로 (처음 동작)"""
    result = apply(transcript(), "use", adlibs=True)
    assert result.mode == "use"
    assert result.skipped == ["오늘은 공포 게임 방송입니다."]
    assert texts(result) == ["게인아 조금만 기다려.", "아 진짜 너무 무섭다 이거", "하하하 님들아!",
                             "이거 진짜 무섭다", "아 저기 뭐야 저거", "빨리 나가자.",
                             "음", "문을 열어 보자."]  # 대본 문장 앞의 "음"은 대본 밖의 말
    assert result.changes == [(10.0, "게이나", "게인아"), (30.4, "윤돌아!", "님들아!")]
    # 대본 문장 가운데의 애드리브(4음절 이상)에서 대본 문장을 나눈다 — 앞부분은 문장 끝이 아님
    assert texts(result)[3] == "이거 진짜 무섭다" and 3 in result.open_ends
    assert 5 not in result.open_ends
    # 받아 적은 말의 시간을 대본 낱말로 옮긴다 (맞춰 둔 단어 시간이 없음)
    assert result.mapped_pieces == 2 and result.aligned_pieces == 0
    words = result.segments[-1].words
    assert [(w.text, w.start, w.end) for w in words] == [("문을", 50.4, 50.7), ("열어", 50.8, 51.1),
                                                         ("보자.", 51.6, 51.9)]
    assert result.kept_words == 10  # 애드리브 5 + 4 + 대본 앞 "음" 1


# ── 다시 읽기 (편집 전 녹음 원본 — 사용자 대본용 영상) ──

NARRATION = ["중국 사람들은 왜", "뱀, 전갈 같은 독물을", "술에 담궈 마셨을까요?",
             "옛사람들은", "독물을 술에 오래 담궈두고", "조금씩만 마신다면", "독의 위험성이 떨어진다고 믿었습니다."]
RETAKES = [
    seg(10.0, "중국 사람들은 왜 뱀, 전갈 같은 동물을 술에 담궈 마셨을까요?"),
    seg(20.0, "옛 사람들은 동물을 술에 오래 담그... 담그..."),  # 끊고 다시 읽음
    seg(25.0, "아 잠시만요"),
    seg(30.0, "옛 사람들은 동물을 술에 오래 담궈두고"),  # 또 끊음
    seg(35.0, "옛 사람들은 동물을 술에 오래 담궈두고 조금씩만 마신다면"),
    seg(42.0, "독의 위험성이 떨어진다고 믿었습니다."),
]


def test_retakes_are_each_matched_to_the_script():
    """같은 대본 문장을 여러 번 읽은 곳마다 대본과 맞춘다: 어느 문장도 건너뛰지 않고, 읽은 곳마다 고친다"""
    t = transcript(NARRATION, RETAKES)
    result = apply(t, "correct")
    assert result.spoken == len(NARRATION) and result.skipped == []
    assert [(at, before, after) for at, before, after in result.changes] == [
        (12.4, "동물을", "독물을"), (20.8, "동물을", "독물을"), (30.8, "동물을", "독물을"), (35.8, "동물을", "독물을")]
    assert texts(result)[1] == "옛 사람들은 독물을 술에 오래 담그... 담그..."  # 더듬은 "담그... 담그..."는 그대로
    assert result.retakes == 2  # 여러 번 읽은 대본 문장 ("옛사람들은", "독물을 술에 오래 담궈두고" — 세 번씩)

    used = apply(t, "use")
    assert texts(used) == [
        "중국 사람들은 왜", "뱀, 전갈 같은 독물을", "술에 담궈 마셨을까요?",
        "옛사람들은", "독물을 술에 오래 담궈두고",  # 끊고 다시 읽은 곳도 대본 글 (더듬은 "담그... 담그..."는 대본 낱말로)
        "옛사람들은", "독물을 술에 오래 담궈두고",  # 혼잣말 "아 잠시만요"는 대본에 없는 말 — 넣지 않음
        "옛사람들은", "독물을 술에 오래 담궈두고", "조금씩만 마신다면",
        "독의 위험성이 떨어진다고 믿었습니다."]
    # 대본 줄 끝이라도 문장 끝(. ? !)이 아니면 자막을 꼭 나누지는 않는다 (짧게 줄을 나눈 대본 — 2026-12-10 사용자 확인:
    # 너무 잘게 나뉨). 끊고 다시 읽은 곳(다시 읽기 앞)과 문장 끝은 나눈다
    assert used.open_ends == {0, 1, 3, 5, 7, 8, 9}


def test_retake_needs_real_rereading():
    """대본과 우연히 비슷한 애드리브는 다시 읽기가 아니다 (게임 방송: "시체인 것 같아" ↔ 대본 "시험체?")"""
    t = transcript(["헉!", "시험체?", "우유를 좋아하는 것 같아."],
                   [seg(10.0, "헉!"), seg(12.0, "시험체?"), seg(20.0, "가축 납치요? 시체인 것 같아 아 그래?"),
                    seg(30.0, "우유를 좋아하는 것 같아.")])
    result = apply(t, "use")
    assert result.changes == [] and result.retakes == 0
    assert texts(result) == ["헉!", "시험체?", "우유를 좋아하는 것 같아."]  # 흔한 말 "것 같아"는 대본을 읽은 것이 아님
    assert "가축 납치요? 시체인 것 같아 아 그래?" in texts(apply(t, "use", adlibs=True))


def test_misheard_term_reread_alone_joins_the_next_line():
    """잘못 들은 용어만 다시 읽어도 바로 뒤 대본 줄로 이어지면 다시 읽기 ("동물담금주는" ↔ "독물 담금주는")"""
    t = transcript(["독물 담금주는", "무협지 속 세계의 만능 비약이 아니었습니다."],
                   [seg(10.0, "동물 담금주는 무협지 속 세계의 만능 비약이 아니었습니다."),
                    seg(20.0, "동물담금주는 무협지 속 세계의 만능 비약이 아니었습니다.")])
    result = apply(t, "correct")
    assert [after for _at, _before, after in result.changes] == ["독물", "독물담금주는"]  # 띄어쓰기는 받아 적은 대로


def test_retake_first_word_same_as_an_earlier_line():
    """다시 읽은 곳의 첫 낱말이 몇 줄 앞 대본 낱말과 글자가 똑같아도 ("동물을" ↔ "독을 지닌 동물을")
    다시 읽은 문장의 대본 낱말("독물을")과 잇는다 (사용자 대본용 영상 3:44)"""
    t = transcript(["독을 지닌 동물을", "통째로 넣습니다.", "옛사람들은", "독물을 술에 오래 담궈두고",
                    "조금씩만 마신다면"],
                   [seg(10.0, "독을 지닌 동물을 통째로 넣습니다."), seg(15.0, "옛사람들은"),
                    seg(17.0, "동물을 술에 오래 담궈두고 조금씩만 마신다면"),  # 처음 읽음 (다시 읽기로 찾아야 함)
                    seg(25.0, "옛사람들은 독물을 술에 오래 담궈두고 조금씩만 마신다면")])
    result = apply(t, "correct")
    assert result.changes == [(17.0, "동물을", "독물을")]
    assert texts(apply(t, "use"))[3:5] == ["독물을 술에 오래 담궈두고", "조금씩만 마신다면"]


def test_heading_is_not_spoken_because_of_one_similar_word():
    """녹음 원본 첫머리: "오늘 제가 [멈춤] 오늘 제가 들려드릴…" — 처음 "오늘"이 대본 소제목 "인트로"와 발음이 0.6 비슷해
    말한 것으로 보면 '대본 그대로 사용'이 "인트로 제가"를 만든다. 글자가 같은 낱말 없이 발음만 비슷한 문장은
    그 낱말의 음절 수가 같거나 아주 비슷해야(0.8) 말한 것 — 받아 적기가 틀린 "윤돌아!"(대본 "님들아!")는 그대로 찾는다."""
    t = transcript(["인트로", "오늘 제가 들려드릴 이야기는 세 가지입니다.", "님들아!"],
                   [seg(1.7, "오늘 제가 오늘 제가 들려드릴 이야기는 세 가지입니다."), seg(10.0, "윤돌아!")])
    result = apply(t, "use")
    assert result.spoken == 2 and "인트로" not in texts(result)[0]
    assert texts(result)[0].startswith("오늘 제가")
    assert apply(t, "correct").changes == [(10.0, "윤돌아!", "님들아!")]


def test_use_mode_stops_where_the_reading_was_cut():
    """'대본 그대로 사용': 끊고 다시 읽은 곳은 끊긴 데까지만 대본 글로 (사용자 확인 0:19 — "만독불침"에서 끊었는데
    "'만독불침'처럼"이 나옴). 대본 줄 "사람이 정말" / "무협지 속 '만독불침'처럼"을 앞 줄부터 다시 읽었다."""
    t = transcript(["사람이 정말", "무협지 속 '만독불침'처럼", "독이 통하지 않는"],
                   [seg(17.5, "사람이 정말 무협지 속 만독불침"),
                    seg(25.0, "사람이 정말 무협지 속 만독불침처럼 독이 통하지 않는")])
    result = apply(t, "use")
    assert texts(result) == ["사람이 정말", "무협지 속 '만독불침'", "사람이 정말", "무협지 속 '만독불침'처럼",
                             "독이 통하지 않는"]
    assert sc._script_prefix("'만독불침'처럼", 4) == "'만독불침'" and sc._script_prefix("만독불침처럼", 4) == "만독불침"


def test_correct_mode_changes_letters_only():
    """대본 참고 교정은 글자만 고친다: 띄어쓰기·따옴표만 다른 곳, 음절 수가 다른 곳(다르게 말함)은 그대로.
    사용자 대본: "생각이었던거죠"(받아 적은 "생각이었던 거죠"가 맞음), "'만독불침'처럼", "상상력의"(말은 "상상의")"""
    t = transcript(["뭐 이런 생각이었던거죠.", "무협지 속 '만독불침'처럼", "왜 이런 상상력의 무대가"],
                   [seg(10.0, "뭐 이런 생각이었던 거죠."), seg(15.0, "무협지 속 만독불침처럼"),
                    seg(20.0, "왜 이런 상상의 무대가")])
    result = apply(t, "correct")
    assert result.spoken == 3 and result.changes == []
    assert texts(result) == ["뭐 이런 생각이었던 거죠.", "무협지 속 만독불침처럼", "왜 이런 상상의 무대가"]


def test_correct_mode_keeps_spacing_and_word_times():
    """두 낱말로 받아 적은 것을 고칠 때 받아 적은 띄어쓰기와 낱말마다의 시간(사이 쉼)을 지킨다"""
    words = [Word("비범하고", 10.0, 10.5), Word("영엄한", 10.6, 11.0), Word("줄", 14.0, 14.2), Word("알았던", 14.3, 14.7)]
    t = transcript(["비범하고 영험한줄 알았던"], [Segment(10.0, 14.7, "비범하고 영엄한 줄 알았던", words, vad=0.9)])
    result = apply(t, "correct")
    assert result.changes == [(10.6, "영엄한 줄", "영험한 줄")]
    assert [(w.text, w.start, w.end) for w in result.segments[0].words] == [
        ("비범하고", 10.0, 10.5), ("영험한", 10.6, 11.0), ("줄", 14.0, 14.2), ("알았던", 14.3, 14.7)]


def test_use_mode_without_word_alignment_falls_back_to_correct():
    """단어 시간 맞추기 모델이 없는 언어는 대본 글에 시간을 줄 수 없어 '대본 참고 교정'으로 만든다"""
    result = apply(transcript(aligned=False), "use")
    assert result.mode == "correct" and "대본 참고 교정" in result.note
    assert texts(result)[0] == "게인아 조금만 기다려"


def test_unrelated_script_changes_nothing():
    """대본과 맞는 말이 하나도 없으면 '대본 그대로 사용'도 받아 적은 그대로 (대본 글만 쓰면 자막이 비어 버림) + 알림"""
    result = apply(transcript(["오늘 날씨가 정말 좋네요.", "내일은 비가 온대요."]), "use")
    assert result.spoken == 0 and result.changes == []
    assert texts(result) == [s.text for s in SEGMENTS]
    assert "대본과 맞는 말을 찾지 못해" in result.note


def test_unspoken_word_is_dropped_when_there_is_no_time_for_it():
    """받아 적은 말에 빈틈 없이 끼어 있는 대본 낱말(3음절 이상)은 말하지 않은 것으로 보고 뺀다"""
    t = transcript(["문을 천천히 열어 보자."], [seg(5.0, "문을 열어 보자", step=0.3)])
    assert texts(apply(t, "use")) == ["문을 열어 보자."]
    t = transcript(["문을 천천히 열어 보자."], [seg(5.0, "문을 열어 보자", step=1.0)])  # 말할 틈이 있음
    result = apply(t, "use")
    assert texts(result) == ["문을 천천히 열어 보자."]
    slow = result.segments[0].words[1]
    assert (slow.text, slow.start, slow.end) == ("천천히", 5.3, 6.0)  # 앞뒤 낱말 사이 시간


# ── 대본 글을 소리에 맞추기 (받아 적을 때 한 번 — transcribe.py) ──


def test_plan_alignment_lists_only_pieces_that_differ():
    pieces = sc.plan_alignment(transcript(), prepared_segments(transcript()))
    assert [(p.sentence, p.text) for p in pieces] == [(1, "게인아 조금만 기다려."), (2, "하하하 님들아!")]
    assert pieces[0].start <= 10.0 and pieces[0].end >= 10.9  # 받아 적은 말을 덮는 범위 (조금 넉넉히)
    assert sc.plan_alignment(transcript(aligned=True, sentences=["상관없는 말."]), prepared_segments(transcript())) == []


def aligned_pieces(offset=0.0):
    t = transcript()
    pieces = sc.plan_alignment(t, prepared_segments(t))
    pieces[0].words = [Word("게인아", 10.05 + offset, 10.35 + offset), Word("조금만", 10.4 + offset, 10.7 + offset),
                       Word("기다려.", 10.8 + offset, 11.1 + offset)]
    return pieces


def test_use_mode_uses_stored_alignment():
    result = apply(transcript(pieces=aligned_pieces()), "use")
    assert result.aligned_pieces == 1 and result.mapped_pieces == 1
    first = result.segments[0].words[0]
    assert (first.text, first.start, first.end) == ("게인아", 10.05, 10.35)


def test_alignment_stuck_to_the_window_edge_is_trimmed():
    """정렬 모델이 첫·마지막 낱말을 맞춰 본 범위 끝까지 늘인 것은 받아 적은 같은 낱말의 시간까지 줄인다"""
    pieces = aligned_pieces()
    piece = pieces[0]
    piece.words[0] = Word("게인아", piece.start, 10.35)
    piece.words[-1] = Word("기다려.", 10.8, piece.end)
    words = apply(transcript(pieces=pieces), "use").segments[0].words
    assert (words[0].start, words[0].end) == (10.0, 10.35)  # 받아 적은 "게이나" 10.0 부터
    assert (words[-1].start, words[-1].end) == (10.8, 11.1)  # 받아 적은 "기다려" 11.1 까지


def test_use_mode_ignores_alignment_that_drifted():
    """맞춘 시간이 받아 적은 같은 낱말의 시간과 크게 다르면(정렬 실패) 받아 적은 말의 시간을 옮겨 쓴다"""
    result = apply(transcript(pieces=aligned_pieces(offset=3.0)), "use")
    assert result.aligned_pieces == 0 and result.mapped_pieces == 2
    assert result.segments[0].words[0].start == 10.0


def test_stored_alignment_for_other_text_is_not_used():
    pieces = aligned_pieces()
    pieces[0].text = "게인아 조금만 더 기다려."  # 대본을 고쳐 다른 글
    result = apply(transcript(pieces=pieces), "use")
    assert result.aligned_pieces == 0


# ── 저장·자막 만들기 ──


def test_transcript_keeps_script_when_saved():
    t = transcript(pieces=aligned_pieces())
    data = json.loads(json.dumps(t.to_dict(), ensure_ascii=False))
    assert data["format"] == TRANSCRIPT_FORMAT
    loaded = Transcript.from_dict(data)
    assert loaded.script == t.script
    assert loaded.script.pieces[0].words[0] == Word("게인아", 10.05, 10.35)


def test_old_transcripts_have_no_script():
    data = transcript().to_dict()
    del data["script"]
    data["format"] = 2
    assert Transcript.from_dict(data).script is None


def test_script_times_move_with_range():
    """구간만 처리했으면 대본 글에 맞춘 시간도 원본 파일 기준으로 옮긴다"""
    t = transcript(pieces=aligned_pieces()).shifted(100.0)
    piece = t.script.pieces[0]
    assert piece.start == pytest.approx(109.8) and piece.words[0].start == pytest.approx(110.05)
    assert t.script.sentences == SENTENCES


def cue_texts(t, **options):
    return [c.text for c in build_cues(t, CueOptions(**options))]


def test_build_cues_with_script():
    t = transcript()
    assert "게인아 조금만 기다려" in cue_texts(t)[0]  # 기본은 대본 참고 교정
    assert cue_texts(t, script_mode="use", keep_period=True)[0].startswith("게인아 조금만 기다려.")  # 대본 글 그대로
    assert cue_texts(t, script_mode="use")[0].startswith("게인아 조금만 기다려")  # 마침표는 기본으로 뺌
    t.script = None
    assert "게이나" in cue_texts(t, script_mode="use")[0]  # 대본이 없으면 받아 적은 그대로


def test_script_sentence_split_by_adlib_is_not_a_sentence_end():
    """애드리브가 나눈 대본 문장의 앞부분 뒤는 문장 끝이 아니다 — 자막을 거기서 억지로 나누지 않는다"""
    t = transcript(["이거 진짜 무섭다 빨리 나가자."], [seg(40.0, "이거 진짜 무섭다 아 저기 뭐야 저거 빨리 나가자")])
    cues = cue_texts(t, script_mode="use", script_adlibs=True, max_lines=2)
    assert [c.replace("\n", " ") for c in cues] == ["이거 진짜 무섭다 아 저기 뭐야 저거 빨리 나가자"]


def test_script_preset_uses_script_text():
    from clipcaption.engine.presets import get_preset

    assert get_preset("대본 그대로").cues.script_mode == "use" and not get_preset("대본 그대로").cues.script_adlibs
    assert get_preset("대본 참고").cues.script_mode == "correct"
    for name in ("대본 그대로", "대본 참고"):  # 대본 영상은 줄 사이 쉼이 짧아 자막이 끊겨 보인다 (사용자 확인)
        assert get_preset(name).cues.lead_out_ms == 500 and get_preset(name).cues.chain
    assert sc.ScriptPiece is ScriptPiece  # 저장 모양은 transcript.py 한 곳


# ── 대본 그대로 사용 = 대본 글만 (2026-12-10 사용자 확인 — 대본용 영상) ──

CUT_SCRIPT = ["오늘 제가 들려드릴 이야기는 세 가지입니다.", "흥미진진한 중국과 독 이야기.", "하필 '사천당가'의 '사천'과",
              "남방의 축축한 땅이었을까요?", "비범하고 영험한줄 알았던 독물 담금주는", "그냥 술이었습니다."]
CUT_READINGS = [
    seg(1.0, "오늘 제가..."),  # 끊고 다시 읽음 (대본 줄 첫머리)
    seg(4.0, "오늘 제가 들려드릴 이야기는 세 가지입니다."),
    seg(10.0, "흥미진진한"),
    seg(12.0, "흥미진진한 중국과 독 이야기"),
    seg(20.0, "하필 사천당가의 사천과 남봉일"),  # 말실수 "남봉일" (발음이 조금 비슷한 "남방의")
    seg(24.0, "남방의 축축한 땅이었을까요?"),
    seg(30.0, "아아 잠시만"),  # 혼잣말
    seg(33.0, "비범하고 영엄한 줄 알..."),  # 잘못 들은 낱말, 띄어쓰기 다름, 앞부분만 읽고 끊음
    seg(37.0, "비범하고 영엄한 줄 알았던 독물 담금주는"),
    seg(42.0, "그냥 술이었습니다. 죄송합니다"),
    seg(46.0, "응?", step=0.3), seg(46.35, "그냥?", step=0.3), seg(46.7, "아니야", step=0.3),  # 혼잣말 사이에 낀 짧은 말
    seg(50.0, "그냥"),  # 따로 다시 읽기 시작한 대본 줄 첫머리 — 끊긴 읽기
]


def test_use_mode_keeps_cut_readings_of_the_script_and_drops_the_rest():
    """대본 글만: 끊고 다시 읽은 대본 줄은 (짧아도) 대본 글로 넣고, 대본에 없는 말은 넣지 않는다
    (사용자: "아, 음 이런 말도 다 빼고 완전 대본대로만" — 0:46 "남봉일"은 빼고, "흥미진진한" 두 번은 그대로)"""
    t = transcript(CUT_SCRIPT, CUT_READINGS)
    result = apply(t, "use")
    joined = " / ".join(texts(result))
    assert "남봉일" not in joined and "아아" not in joined and "잠시만" not in joined and "죄송합니다" not in joined
    assert texts(result).count("흥미진진한") == 1 and "흥미진진한 중국과 독 이야기." in texts(result)
    assert texts(result)[0] == "오늘 제가"  # 끊긴 읽기 — 대본 글 ("..." 없이)
    assert "비범하고 영험한줄 알" in texts(result)  # 대본 글자·띄어쓰기, 끊긴 낱말은 앞부분만
    assert "하필 '사천당가'의 '사천'과" in texts(result)
    assert texts(result)[-1] == "그냥" and texts(result).count("그냥") == 1  # "응? 그냥? 아니야"의 "그냥?"은 뺌
    assert result.dropped_words >= 6


def test_script_fragment_rules():
    """대본을 읽은 것으로 보는 짧은 말: 줄 첫머리부터 말을 새로 시작함, 앞에서 말한 대본의 다음 낱말부터 이어 읽음,
    따로 한 말 전체가 대본 낱말. 애드리브 끝에 나온 줄 첫 낱말("…무섭다 이거"), 흔한 말("것 같아")은 아니다"""
    line = sc._script_units(["이거 진짜 무섭다 빨리 나가자.", "우유를 좋아하는 것 같아."], "ko")
    heard = sc._transcript_units([seg(1.0, "아 진짜 너무 무섭다 이거 것 같아 이거 진짜")], "ko")
    first, second = list(range(5)), list(range(5, 9))
    word = {u.text: [k for k, x in enumerate(heard) if x.text == u.text] for u in heard}
    this = [heard[word["이거"][0]]]
    assert sc._fragment_texts(this, line, first + second, 5, None, fresh=False, whole=False) is None
    # 따로 말한 줄 첫머리 낱말은 끊긴 읽기 ("하필 [끊김] 하필 사천과…")
    assert sc._fragment_texts(this, line, first + second, 5, None, fresh=True, whole=True) == ([["이거"]], 0)
    two = [heard[word["이거"][1]], heard[word["진짜"][1]]]
    assert sc._fragment_texts(two, line, first + second, 5, None, fresh=True, whole=True) == ([["이거"], ["진짜"]], 0)
    common = [heard[word["것"][0]], heard[word["같아"][0]]]
    assert sc._fragment_texts(common, line, second, 4, None, fresh=False, whole=False) is None
    scared = [heard[word["무섭다"][0]]]
    assert sc._fragment_texts(scared, line, first, 5, follow=2, fresh=False, whole=False) == ([["무섭다"]], 2)  # 이어 읽음


def test_dropped_words_keep_the_cue_on_screen():
    """대본 글만: 뺀 말 자리에서 자막이 비지 않게 — 같은 문장에서 대본 글 바로 뒤에 이어 말한 뺀 말("남봉일")이 끝날 때까지
    앞 자막을 남긴다 (2026-12-10 사용자: "글자만 비우고 자막 길이는 유지"). 따로 떨어진 혼잣말 자리는 그대로 비움"""
    result = apply(transcript(CUT_SCRIPT, CUT_READINGS), "use")
    held = next(s for s in result.segments if s.text == "하필 '사천당가'의 '사천'과")
    assert held.end == held.words[-1].end == 21.5  # "남봉일" 21.2~21.5까지
    assert not [s for s in result.segments if 30.0 <= s.start < 33.0]  # "아아 잠시만" 자리
    assert result.held >= 1
    plain = apply(transcript(CUT_SCRIPT, CUT_READINGS), "use", adlibs=True)
    assert plain.held == 0


SHORT_LINES = ["사람이 정말", "무협지 속 '만독불침'처럼", "독이 통하지 않는 몸이 될 수 있을까요?"]


def test_short_script_lines_share_a_cue():
    """대본을 짧은 줄로 나눠 써도 문장 끝(. ? !)이 아니면 한 자막에 함께 쓴다 (2026-12-10 사용자 확인: '대본 그대로'가
    더 잘게 나뉨 — "사람이 정말" / "무협지 속 '만독불침'처럼"). 나눠야 하면 대본 줄 끝에서"""
    t = transcript(SHORT_LINES, [seg(1.0, "사람이 정말"), seg(1.9, "무협지 속 만독불침처럼"),
                                 seg(3.6, "독이 통하지 않는 몸이 될 수 있을까요?")])
    assert cue_texts(t, script_mode="use", long_lines=True) == [
        "사람이 정말 무협지 속 '만독불침'처럼", "독이 통하지 않는 몸이 될 수 있을까요?"]


def test_cut_reading_ends_the_cue_before_the_reread():
    """이어 읽다 끊고 처음부터 다시 읽은 곳: 끊긴 데까지는 한 자막 ("사람이 정말 / 무협지 속 [끊김]"), 다시 읽기 앞에서 나눔"""
    t = transcript(SHORT_LINES, [seg(1.0, "사람이 정말"), seg(1.9, "무협지 속"),
                                 seg(3.2, "사람이 정말 무협지 속 만독불침처럼"),
                                 seg(5.5, "독이 통하지 않는 몸이 될 수 있을까요?")])
    assert cue_texts(t, script_mode="use", long_lines=True) == [
        "사람이 정말 무협지 속", "사람이 정말 무협지 속 '만독불침'처럼", "독이 통하지 않는 몸이 될 수 있을까요?"]
