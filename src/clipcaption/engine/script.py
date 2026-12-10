"""대본 파일 참고 (SPEC.md 4.1 '대본 파일 참고' — 6단계).

대본 파일(.txt .md .rtf .docx .hwpx .srt .vtt)을 읽어 받아 적은 말과 맞춰 보고, 자막을 만들 때 대본을 반영한다.
대본을 쓰는 방법은 두 가지다 (CueOptions.script_mode — 프리셋에 들어감. 대본 파일은 언어처럼 파일마다 넣는다):

  - use (대본 그대로 사용): 말한 대본 문장은 대본 글을 그대로 자막으로 쓰고 시간만 말소리에 맞춘다.
    단어 시간은 받아 적을 때 WhisperX 정렬 모델로 대본 글을 그 자리 소리에 맞춰 둔 것(Script.pieces —
    engine/transcribe.py)을 쓰고, 없으면 받아 적은 낱말의 시간을 대본 낱말로 옮긴다.
    단어 시간 맞추기 모델이 없는 언어에서는 쓸 수 없다 (참고 교정으로 만든다).
  - correct (대본 참고 교정): 받아 적은 글은 그대로 두고, 대본 문장을 말한 자리에서 발음이 비슷하게 틀린 낱말만
    대본 글로 고친다 ("흡입 방사" → "흡입 반사"). 모든 언어에서 된다 (AI 없이).
대본에 없는 말은 참고 교정에서는 받아 적은 대로 두고, 그대로 사용에서는 뺀다 (adlibs 를 켜면 4음절 이상 말은 남김 —
2026-12-10 사용자 결정). 말하지 않은 대본 문장은 건너뛴다.

맞춰 보기:
  1. 받아 적은 낱말과 대본 낱말을 차례대로 잇는다. 글자가 같은 낱말을 먼저 잇고(difflib), 그 사이에서는 발음이
     비슷한 것끼리 잇는다 (한글은 자모로 나눠 비교. "할 수 있어" ↔ "할수있어"처럼 띄어쓰기가 달라도 잇는다).
  2. 대본 문장마다 이어진 글자의 비율을 보고 말한 문장인지 정한다 (절반 이상).
대본은 사용자가 쓴 글이라 맞춰 볼 뿐 AI 에게 주지 않는다 (인식 힌트로 주면 말하지 않은 곳에도 대본 글을 적을 수 있다 —
3-2단계 확인, SPEC.md 4.1).
"""

from __future__ import annotations

import codecs
import re
from collections import Counter
import unicodedata
import zipfile
from dataclasses import dataclass, field, replace
from difflib import SequenceMatcher
from pathlib import Path
from statistics import median
from xml.etree import ElementTree

from clipcaption.engine import numbers_ko
from clipcaption.engine.punctuation import ends_sentence
from clipcaption.engine.speechcheck import normalize, spoken_units
from clipcaption.engine.transcript import LANGUAGES_WITHOUT_SPACES, Script, ScriptPiece, Segment, Transcript, Word

# ── 대본 파일 읽기 ─────────────────────────────────────────────────

SCRIPT_SUFFIXES = (".txt", ".md", ".rtf", ".docx", ".hwpx", ".srt", ".vtt")
MAX_FILE_BYTES = 50 * 1024 * 1024  # .docx 는 그림이 들어 있으면 크다 (글만 읽는다)
MAX_PART_BYTES = 50 * 1024 * 1024  # .docx·.hwpx 안의 글 파일 하나 (압축을 풀었을 때)
MAX_SCRIPT_CHARS = 500_000  # 대본 글자 수 (몇 시간짜리 방송 대본도 들어감)
TEXT_ENCODINGS = ("utf-8", "cp949", "shift_jis", "gb18030")  # BOM 이 없는 글 파일 (한국어 Windows 메모장은 cp949)

UNSUPPORTED_HINTS = {
    ".hwp": "한글 파일(.hwp)은 읽을 수 없습니다. 한글에서 [다른 이름으로 저장]으로 .hwpx 나 .txt 로 저장해 넣어 주세요.",
    ".doc": "예전 Word 파일(.doc)은 읽을 수 없습니다. Word 에서 .docx 나 .txt 로 저장해 넣어 주세요.",
    ".pdf": "PDF 는 읽을 수 없습니다. 글을 복사해 .txt 파일로 저장해 넣어 주세요.",
}


class ScriptError(ValueError):
    """대본 파일을 읽지 못했을 때 (메시지는 사용자에게 그대로 보여 줄 수 있는 문장)"""


@dataclass
class LoadedScript:
    """읽은 대본과 읽으면서 뺀 것 (명령줄 script 명령·화면에서 '이렇게 읽었습니다'를 보여 주기용)"""

    script: Script
    lines: int  # 글이 있는 줄 수
    removed: dict[str, int] = field(default_factory=dict)  # speaker(화자 이름) / direction(괄호 지문) / time(시간 표시)


def load_script(path: Path) -> LoadedScript:
    """대본 파일을 읽어 문장으로 나눈다. 지문·화자 이름·시간 표시는 뺀다 (말하는 글만 남김)."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix in UNSUPPORTED_HINTS:
        raise ScriptError(UNSUPPORTED_HINTS[suffix])
    if suffix not in SCRIPT_SUFFIXES:
        raise ScriptError(f"대본으로 쓸 수 없는 파일입니다: {path.name} ({', '.join(SCRIPT_SUFFIXES)} 파일을 넣어 주세요)")
    if not path.is_file():
        raise ScriptError(f"대본 파일을 찾을 수 없습니다: {path}")
    if path.stat().st_size > MAX_FILE_BYTES:
        raise ScriptError(f"대본 파일이 너무 큽니다 ({MAX_FILE_BYTES // (1024 * 1024)}MB까지): {path.name}")
    try:
        if suffix == ".docx":
            text = "\n".join(_zip_paragraphs(path, ["word/document.xml"], "p", "t", "tab", ("br", "cr")))
        elif suffix == ".hwpx":
            text = "\n".join(_zip_paragraphs(path, None, "p", "t", "tab", ("lineBreak",)))
        elif suffix == ".rtf":
            text = rtf_text(path.read_bytes())
        else:
            text = decode_text(path.read_bytes())
            if suffix in (".srt", ".vtt"):
                text = "\n".join(subtitle_lines(text))
    except OSError as error:
        raise ScriptError(f"대본 파일을 읽지 못했습니다: {path.name} ({error})") from None
    if len(text) > MAX_SCRIPT_CHARS:
        raise ScriptError(f"대본이 너무 깁니다 ({MAX_SCRIPT_CHARS:,}자까지 — 지금 {len(text):,}자). 영상 부분만 넣어 주세요.")
    lines, removed = clean_script_lines(text, markdown=suffix == ".md")
    sentences = [sentence for line in lines for sentence in split_sentences(line)]
    if not sentences:
        raise ScriptError(f"대본 파일에 글이 없습니다: {path.name}")
    return LoadedScript(Script(path.name, sentences), len(lines), removed)


def decode_text(data: bytes) -> str:
    """글 파일의 글자 읽기: BOM(UTF-8·UTF-16)을 보고, 없으면 UTF-8 → 한국어 Windows(cp949) → 일본어 → 중국어 순서"""
    if data.startswith(codecs.BOM_UTF8):
        return data[len(codecs.BOM_UTF8):].decode("utf-8", errors="replace")
    if data.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
        return data.decode("utf-16", errors="replace")
    for encoding in TEXT_ENCODINGS:
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    raise ScriptError("대본 파일의 글자를 읽지 못했습니다 (글자 인코딩을 알 수 없음). UTF-8 로 저장해 다시 넣어 주세요.")


def _local(tag) -> str:
    return str(tag).rsplit("}", 1)[-1]


def _zip_paragraphs(path: Path, parts: list[str] | None, para: str, text: str, tab: str,
                    breaks: tuple[str, ...]) -> list[str]:
    """.docx·.hwpx (압축 파일 안의 XML)에서 문단 글을 차례대로 꺼낸다. parts 가 None 이면 .hwpx 의 본문(section0.xml…)."""
    try:
        with zipfile.ZipFile(path) as archive:
            names = parts
            if names is None:
                found = [n for n in archive.namelist() if re.fullmatch(r"Contents/section\d+\.xml", n)]
                names = sorted(found, key=lambda n: int(re.search(r"(\d+)\.xml$", n).group(1)))
            paragraphs: list[str] = []
            for name in names:
                info = archive.getinfo(name)
                if info.file_size > MAX_PART_BYTES:
                    raise ScriptError(f"대본 파일 안의 글이 너무 큽니다: {path.name}")
                paragraphs.extend(_xml_paragraphs(archive.read(info), para, text, tab, breaks))
    except KeyError:
        raise ScriptError(f"대본 파일의 본문을 찾지 못했습니다 (파일이 망가졌을 수 있음): {path.name}") from None
    except (zipfile.BadZipFile, ElementTree.ParseError, ValueError) as error:
        if isinstance(error, ScriptError):
            raise
        raise ScriptError(f"대본 파일을 읽지 못했습니다 (파일이 망가졌을 수 있음): {path.name}") from None
    return paragraphs


def _xml_paragraphs(data: bytes, para: str, text: str, tab: str, breaks: tuple[str, ...]) -> list[str]:
    """XML 에서 문단(para) 마다 글(text 안의 글)을 모은다. 표 안의 문단도 문단 하나씩.
    지운 글(.docx 변경 내용 추적의 delText)·필드 코드는 text 가 아니라서 들어가지 않는다."""
    root = ElementTree.fromstring(data)
    paragraphs: list[str] = []

    def walk(element, buffer: list[str], inside_text: bool = False) -> None:
        for child in element:
            name = _local(child.tag)
            if name == para:
                inner: list[str] = []
                walk(child, inner)
                paragraphs.append("".join(inner))
            elif name == text:
                buffer.append(child.text or "")
                walk(child, buffer, inside_text=True)
            elif name == tab:
                buffer.append("\t")
            elif name in breaks:
                buffer.append("\n")
            else:
                walk(child, buffer, inside_text)
            if inside_text and child.tail:  # .hwpx: <t>글<lineBreak/>글</t> 의 뒷 글
                buffer.append(child.tail)

    walk(root, [])
    return paragraphs


# ── RTF (Mac 텍스트 편집기의 기본 형식, Word 의 '서식 있는 텍스트') ─────────────
_RTF_TOKEN = re.compile(rb"\\([a-zA-Z]{1,32})(-?\d{1,10})? ?|\\'([0-9a-fA-F]{2})|\\(.)|([{}])|([^\\{}\r\n]+)|[\r\n]+",
                        re.DOTALL)
# 글이 아닌 묶음 (글꼴·색 표, 문서 정보, 그림, 머리글·바닥글, 각주, 목록 번호 글)
_RTF_SKIP = frozenset((
    "fonttbl", "colortbl", "stylesheet", "info", "pict", "object", "objdata", "header", "headerl", "headerr", "headerf",
    "footer", "footerl", "footerr", "footerf", "footnote", "listtable", "listoverridetable", "rsidtbl", "revtbl",
    "generator", "xmlnstbl", "themedata", "colorschememapping", "datastore", "latentstyles", "filetbl", "pgdsctbl",
    "fldinst", "listtext", "pntext", "pntxta", "pntxtb", "shppict", "nonshppict", "bkmkstart", "bkmkend", "xe", "tc",
))
_RTF_PARAGRAPH = frozenset(("par", "line", "row", "sect", "page", "outlinelevel0"))
_RTF_SYMBOLS = {"tab": "\t", "cell": "\t", "emdash": "—", "endash": "–", "lquote": "‘", "rquote": "’",
                "ldblquote": "“", "rdblquote": "”", "bullet": "•", "emspace": " ", "enspace": " ", "qmspace": " "}
_RTF_CHARSETS = {128: "cp932", 129: "cp949", 130: "johab", 134: "gbk", 136: "cp950", 161: "cp1253", 162: "cp1254",
                 163: "cp1258", 177: "cp1255", 178: "cp1256", 186: "cp1257", 204: "cp1251", 222: "cp874", 238: "cp1250"}


def rtf_text(data: bytes) -> str:
    """RTF → 글. 글자는 \\uN(유니코드)과 \\'hh(문서 코드 페이지 — 글꼴에 글자 방식이 있으면 그것)를 읽는다."""
    if not data.lstrip().startswith(b"{\\rtf"):
        raise ScriptError("RTF 파일이 아닙니다 (파일이 망가졌을 수 있음)")
    out: list[str] = []
    pending = bytearray()  # \'hh 로 온 바이트 (한국어 글자 하나가 두 바이트)
    codepage = "cp1252"
    fonts: dict[int, str] = {}  # 글꼴 번호 → 글자 방식
    state = {"skip": False, "uc": 1, "font": None, "fonttbl": False}
    stack: list[dict] = []
    skip_chars = 0  # \uN 뒤에 따라오는 대체 글자 (그 글자를 못 읽는 프로그램용 — 건너뛴다)
    font_number: int | None = None
    star = False  # \* : 모르는 묶음이면 통째로 건너뛴다

    def flush() -> None:
        if not pending:
            return
        encoding = fonts.get(state["font"], codepage) if state["font"] is not None else codepage
        # 서양 글꼴(fcharset0)의 \'91 같은 따옴표는 문서 코드 페이지(cp949)로는 읽히지 않는다 → cp1252 로
        for candidate, errors in ((encoding, "strict"), ("cp1252", "strict"), (encoding, "replace")):
            try:
                out.append(pending.decode(candidate, errors=errors))
                break
            except (UnicodeDecodeError, LookupError):
                continue
        else:
            out.append(pending.decode("cp1252", errors="replace"))
        pending.clear()

    def emit(text: str) -> None:
        nonlocal skip_chars
        if state["skip"]:
            return
        if skip_chars:
            cut = min(skip_chars, len(text))
            skip_chars -= cut
            text = text[cut:]
        if text:
            flush()
            out.append(text)

    for match in _RTF_TOKEN.finditer(data):
        word, number, hexbyte, symbol, brace, text = match.groups()
        if brace == b"{":
            stack.append(dict(state))
            star = False
        elif brace == b"}":
            flush()
            if state["fonttbl"] and font_number is not None and not stack[-1]["fonttbl"]:
                font_number = None
            state = stack.pop() if stack else state
            skip_chars = 0
        elif word is not None:
            name = word.decode("ascii")
            value = int(number) if number is not None else None
            if star or name in _RTF_SKIP:
                if name == "fonttbl":
                    state["fonttbl"] = True
                else:
                    state["skip"] = True
                star = False
                continue
            if state["fonttbl"]:  # 글꼴 표: 글꼴 번호와 글자 방식만 본다
                if name == "f" and value is not None:
                    font_number = value
                elif name == "fcharset" and value in _RTF_CHARSETS and font_number is not None:
                    fonts[font_number] = _RTF_CHARSETS[value]
                continue
            if name == "ansicpg" and value:
                codepage = f"cp{value}"
            elif name == "uc" and value is not None:
                state["uc"] = max(0, value)
            elif name == "f" and value is not None:
                flush()
                state["font"] = value
            elif name == "u" and value is not None:
                skip_chars = 0
                emit(chr(value + 65536 if value < 0 else value))
                skip_chars = state["uc"]
            elif name in _RTF_PARAGRAPH:
                emit("\n")
            elif name in _RTF_SYMBOLS:
                emit(_RTF_SYMBOLS[name])
            elif name == "bin" and value:
                state["skip"] = True  # 그림 등의 바이너리 — 드묾 (묶음 끝까지 건너뜀)
        elif hexbyte is not None:
            if state["skip"] or state["fonttbl"]:
                continue
            if skip_chars:
                skip_chars -= 1
                continue
            pending.append(int(hexbyte, 16))
        elif symbol is not None:
            if symbol == b"*":
                star = True
            elif symbol in (b"\n", b"\r"):
                emit("\n")
            elif symbol in (b"\\", b"{", b"}"):
                emit(symbol.decode())
            elif symbol == b"~":
                emit(" ")
            elif symbol == b"_":
                emit("-")
            # \- (끊어도 되는 자리) 등은 글이 아니다
        elif text is not None:
            if state["fonttbl"]:
                continue
            emit(text.decode("latin-1"))
    flush()
    return "".join(out)


_TIMECODE = re.compile(r"\d{1,2}:\d{2}(?::\d{2})?(?:[.,]\d{1,3})?")


def subtitle_lines(text: str) -> list[str]:
    """자막 파일(.srt .vtt)의 글만: 번호·시간·WEBVTT 머리·메모·꾸밈 태그를 뺀다"""
    raw = [line.strip() for line in text.splitlines()]
    lines: list[str] = []
    skip_block = False
    for k, line in enumerate(raw):
        if not line:
            skip_block = False
            continue
        if skip_block or line.startswith("WEBVTT"):
            continue
        if line.split(" ", 1)[0] in ("NOTE", "STYLE", "REGION"):
            skip_block = True
            continue
        if "-->" in line:
            continue
        following = raw[k + 1] if k + 1 < len(raw) else ""
        if "-->" in following:  # 자막 번호 (.vtt 는 글자로 된 이름일 수도 있음)
            continue
        line = re.sub(r"<[^>]*>|\{\\[^}]*\}", "", line).strip()
        if line:
            lines.append(line)
    return lines


# 지문: 괄호 안의 글 "(웃으며)" "[효과음]" — 말하지 않는 글이다
_DIRECTION = re.compile(r"\([^()]*\)|\[[^\[\]]*\]|（[^（）]*）|［[^［］]*］|【[^【】]*】")
# 줄 앞의 시간 표시 "00:01:23", "[1:30]", "1:30 - 1:45"
_LEADING_TIME = re.compile(rf"^[\[(]?{_TIMECODE.pattern}[\])]?(?:\s*[-~–]\s*[\[(]?{_TIMECODE.pattern}[\])]?)?\s+")
# 줄 앞의 화자 이름 "철수: ", "진행자 1 : " (콜론 뒤에 띄어쓰기가 있어야 — "10:30", "https://" 는 아님)
_SPEAKER = re.compile(r"^([^\s:：.?!。？！,，][^:：.?!。？！,，\t]{0,14}?)\s*[:：]\s+(?=\S)")
# 마크다운·목록 표시 "# 제목", "- 항목", "1. 항목"
_LIST_MARK = re.compile(r"^(?:#{1,6}\s+|[-*•·▶►>]\s+|\d{1,3}[.)]\s+)")


def _direction_gap(match: re.Match, line: str) -> str:
    """괄호를 뺀 자리: 앞뒤 낱말에 붙어 있었으면 붙인다 ("야망(?)이" → "야망이", "사천당가(四川唐家)의" → "사천당가의")"""
    before = line[match.start() - 1] if match.start() else " "
    after = line[match.end()] if match.end() < len(line) else " "
    return "" if not before.isspace() and not after.isspace() else " "


def clean_script_lines(text: str, markdown: bool = False) -> tuple[list[str], dict[str, int]]:
    """대본 글 → 말하는 글만 남긴 줄들. 뺀 것의 수도 돌려준다."""
    removed = {"speaker": 0, "direction": 0, "time": 0}
    lines: list[str] = []
    for raw in text.replace("\r\n", "\n").replace("\r", "\n").split("\n"):
        for part in raw.split("\t"):  # 탭으로 나눈 칸(화자 이름 칸 등)은 따로
            line = " ".join(part.split())
            if not line:
                continue
            line, count = _LIST_MARK.subn("", line)
            if markdown:
                line = line.replace("**", "").replace("__", "")
            line, count = _LEADING_TIME.subn("", line)
            removed["time"] += count
            line, count = _SPEAKER.subn("", line)
            removed["speaker"] += count
            line, count = _DIRECTION.subn(lambda m: _direction_gap(m, line), line)
            removed["direction"] += count
            line = " ".join(line.split())
            if any(c.isalnum() for c in line):
                lines.append(line)
    return lines, {k: v for k, v in removed.items() if v}


_CJK_SENTENCE_END = re.compile(r"(?<=[。？！?!])(?=[^\s。？！?!.」』）)\]\"'”’])")


def split_sentences(line: str) -> list[str]:
    """한 줄 → 문장들 (. ? ! 로 끝나는 낱말 뒤에서 나눔. '...'·'Mr.' 는 아님. 띄어 쓰지 않은 일본어·중국어 문장도)"""
    sentences: list[str] = []
    current: list[str] = []
    for word in line.split():
        current.append(word)
        if ends_sentence(word):
            sentences.append(" ".join(current))
            current = []
    if current:
        sentences.append(" ".join(current))
    result = []
    for sentence in sentences:
        result.extend(p.strip() for p in _CJK_SENTENCE_END.split(sentence) if any(c.isalnum() for c in p))
    return result


# ── 맞춰 보기 ─────────────────────────────────────────────────────

SIMILAR = 0.5  # 발음이 이보다 비슷하면 서로 이어 본다 (자모 비교 — difflib 비율)
SPOKEN = 0.5  # 대본 문장의 글자 중 이만큼 이상이 받아 적은 말과 이어지면 말한 문장
# 글자가 같은 낱말 없이 발음만 비슷한 낱말로 이어진 대본 문장은, 그 낱말이 이만큼 비슷하거나 음절 수가 같아야 말한 것
# (받아 적기가 틀린 낱말은 음절 수가 같다 — "윤돌아"↔"님들아" 0.62. 녹음 원본 첫머리에 다시 읽은 "오늘"이 대본 소제목
# "인트로"와 0.6으로 이어져, '대본 그대로 사용'에서 "인트로 제가"가 되던 것 — 6단계 사용자 대본용 영상)
SPOKEN_SOUND_ONLY = 0.8
MAX_GAP_CELLS = 60_000  # 사이 맞추기 표의 칸 수 한도 (넘으면 그 사이는 잇지 않음 — 애드리브와 말하지 않은 대본이 길게 마주친 곳)
MERGE_MOVES = ((1, 1), (1, 2), (2, 1), (1, 3), (3, 1), (2, 2))  # 받아 적은 낱말 n개 ↔ 대본 낱말 m개 (띄어쓰기 차이)

# 대본 참고 교정 (correct): 이 조건을 모두 맞을 때만 고친다 (말한 대본 문장 안, 바로 옆이 대본과 같은 낱말)
CORRECT_SIMILAR = 0.6  # 발음이 이만큼 비슷 ("방사"↔"반사" 0.8, "윤돌아"↔"님들아" 0.63, "우쓰"↔"웁스" 0.89)
CORRECT_MAX_WORDS = 3  # 한 번에 고치는 낱말 수 (양쪽 모두)
ANCHOR_RANGE = 6.0  # 옆의 같은 낱말이 이 초 안에 있어야 한다 (대본의 다음 줄을 몇 초 뒤에 말하기도 한다)

# 대본 그대로 사용 (use)
ADLIB_SYLLABLES = 4  # 대본 문장 사이에 끼어든, 대본에 없는 말이 이 음절 이상이면 애드리브로 남긴다 (짧은 "음", "아"는 대본 글로 덮음)
MIN_SYLLABLE_TIME = 0.06  # 받아 적지 못한 대본 낱말(3음절 이상)을 말할 틈이 음절당 이보다 짧으면 말하지 않은 것
SYLLABLE_TIME = 0.25  # 받아 적지 못한 대본 낱말에 줄 시간 (음절당 — 맞춰 볼 범위를 넓힐 때)
PIECE_PAD = 0.2  # 대본 글을 소리에 맞출 때 앞뒤로 더 보는 소리 (다시 듣기와 같은 값)
MAX_SPAN_BASE, MAX_SPAN_PER_SYLLABLE = 5.0, 0.6  # 말한 대본 문장이 이보다 길게 퍼져 있으면 잘못 이은 것
ALIGN_DRIFT = 0.5  # 대본 글에 맞춘 시간이 같은 낱말의 받아 적은 시간과 (가운데 값으로) 이만큼 넘게 다르면 쓰지 않는다
EDGE_STUCK = 0.02  # 맞춘 낱말이 맞춰 본 범위의 끝에서 이 초 안이면 범위 끝에 붙은 것 (정렬 모델이 늘인 것)

# 발음 비교용 자모: 받침은 같은 소리의 첫소리 글자로 ("윤돌아"의 ㄴ 받침과 "님들아"의 첫 ㄴ 이 같게,
# "게이나"·"게인아" 가 같게), 된소리는 예사소리로 ("우쓰"·"웁스"), 소리 없는 첫 ㅇ 은 뺀다.
# 받침 ㅇ(ng)은 첫소리에 없는 소리라 그대로 둔다.
_FINAL_AS_INITIAL = dict(zip(
    "ᆨᆩᆪᆫᆬᆭᆮᆯᆰᆱᆲᆳᆴᆵᆶᆷᆸᆹᆺᆻᆽᆾᆿᇀᇁᇂ",
    ["ᄀ", "ᄀ", "ᄀᄉ", "ᄂ", "ᄂᄌ", "ᄂᄒ", "ᄃ", "ᄅ", "ᄅᄀ", "ᄅᄆ", "ᄅᄇ", "ᄅᄉ", "ᄅᄐ", "ᄅᄑ", "ᄅᄒ", "ᄆ", "ᄇ",
     "ᄇᄉ", "ᄉ", "ᄉ", "ᄌ", "ᄎ", "ᄏ", "ᄐ", "ᄑ", "ᄒ"],
))
_SOUND_MAP = str.maketrans({"ᄁ": "ᄀ", "ᄄ": "ᄃ", "ᄈ": "ᄇ", "ᄊ": "ᄉ", "ᄍ": "ᄌ", "ᄋ": None, **_FINAL_AS_INITIAL})


def sound_key(text: str, language: str | None) -> str:
    """발음 비교용 글: 한글은 자모로 나누고(받침은 같은 소리의 첫소리로, 된소리는 예사소리로, 소리 없는 ㅇ 은 빼고),
    한국어 숫자는 한글로 읽고("3개" → "세개"), 가타카나는 히라가나로. 그 밖은 글자·숫자만 소문자로."""
    key = normalize(text)
    if language == "ko" and any(c.isdigit() for c in key):
        reading = numbers_ko.to_hangul(text.strip())
        if reading:
            key = normalize(reading)
    if language == "ja":
        key = "".join(chr(ord(c) - 0x60) if "ァ" <= c <= "ヶ" else c for c in key)
    return unicodedata.normalize("NFD", key).translate(_SOUND_MAP)


def similarity(a: str, b: str) -> float:
    if not a or not b:
        return 0.0
    if a == b:
        return 1.0
    if 2 * min(len(a), len(b)) / (len(a) + len(b)) <= SIMILAR:
        return 0.0  # 길이만으로 비슷할 수 없음 (빠르게 건너뜀)
    return SequenceMatcher(None, a, b, autojunk=False).ratio()


@dataclass
class _Unit:
    """맞춰 볼 낱말 하나 (띄어쓰기가 없는 언어는 글자 하나)"""

    text: str  # 원래 글 (부호 포함)
    key: str  # 비교용 글자 (글자·숫자, 소문자)
    sound: str  # 발음 비교용
    syllables: int
    sentence: int = -1  # 대본 낱말: 몇 번째 문장
    segment: int = -1  # 받아 적은 낱말: 몇 번째 문장(구간)의
    words: tuple[int, ...] = ()  # 몇 번째 단어들 (첫째가 낱말, 나머지는 따로 온 부호)
    start: float = 0.0
    end: float = 0.0


@dataclass
class _Link:
    """받아 적은 낱말들(t) ↔ 대본 낱말들(s). 한쪽이 비면 그쪽에 없는 말"""

    kind: str  # equal(글자가 같음) / similar(발음이 비슷) / t_only(대본에 없는 말) / s_only(받아 적지 못한 대본 낱말)
    t: tuple[int, ...] = ()
    s: tuple[int, ...] = ()
    sim: float = 1.0
    retake: bool = False  # 다시 읽은 곳으로 다시 맞춰 본 연결 (_relink_retakes)
    # 끊긴 읽기의 마지막 낱말이 대본 낱말의 앞부분만 말한 것일 때, 말한 앞부분의 대본 글 ("'만독불침'처럼" → "'만독불침'")
    said: str | None = None


def _link_texts(link: _Link, s: list[_Unit]) -> list[str]:
    """자막에 쓸 대본 글 (낱말마다)"""
    return [link.said] if link.said is not None else [s[j].text for j in link.s]


def _transcript_units(segments: list[Segment], language: str | None) -> list[_Unit]:
    units: list[_Unit] = []
    for seg_index, segment in enumerate(segments):
        last = None
        for word_index, word in enumerate(segment.words):
            key = normalize(word.text)
            if not key:
                if last is not None:  # 따로 온 부호 ('?') 는 앞 낱말과 함께
                    last.words += (word_index,)
                    last.text += word.text.strip()
                    last.end = max(last.end, word.end if word.end is not None else last.end)
                continue
            last = _Unit(word.text.strip(), key, sound_key(word.text, language), spoken_units(word.text),
                         segment=seg_index, words=(word_index,), start=float(word.start), end=float(word.end))
            units.append(last)
    units.sort(key=lambda u: (u.start, u.end))
    return units


def _script_units(sentences: list[str], language: str | None) -> list[_Unit]:
    spaced = language not in LANGUAGES_WITHOUT_SPACES
    space = " " if spaced else ""
    units: list[_Unit] = []
    for index, sentence in enumerate(sentences):
        pieces = sentence.split() if spaced else [c for c in sentence if not c.isspace()]
        pending = ""  # 다음 낱말 앞에 붙일 부호 (문장 첫머리의 따옴표·대시 등)
        first = len(units)
        for piece in pieces:
            key = normalize(piece)
            if not key:  # 부호만 있는 것은 앞 낱말에 붙인다 ("그래 …", 일본어 '。')
                if len(units) > first:
                    units[-1].text += space + piece
                else:
                    pending += piece + space
                continue
            units.append(_Unit(pending + piece, key, sound_key(piece, language), spoken_units(piece), sentence=index))
            pending = ""
    return units


def _spacing_groups(units: list[_Unit], other_keys: set[str], same_sentence: bool) -> list[tuple[int, ...]]:
    """띄어쓰기만 다른 낱말: 붙인 글자가 상대쪽 낱말과 같은 이웃 두 낱말을 하나로 묶는다
    ("옛 사람들은" ↔ 대본 "옛사람들은" — 묶지 않으면 글자가 같은 다른 줄의 "사람들은"과 먼저 이어진다)"""
    groups: list[tuple[int, ...]] = []
    i = 0
    while i < len(units):
        if (i + 1 < len(units) and units[i].key + units[i + 1].key in other_keys
                and (not same_sentence or units[i].sentence == units[i + 1].sentence)):
            groups.append((i, i + 1))
            i += 2
        else:
            groups.append((i,))
            i += 1
    return groups


def _link_units(t: list[_Unit], s: list[_Unit]) -> list[_Link]:
    """받아 적은 낱말 ↔ 대본 낱말을 차례대로 잇는다 (글자가 같은 것 먼저 — 띄어쓰기만 다른 것도, 그 사이는 발음이
    비슷한 것끼리)"""
    t_groups = _spacing_groups(t, {u.key for u in s}, same_sentence=False)
    s_groups = _spacing_groups(s, {u.key for u in t}, same_sentence=True)
    t_keys = ["".join(t[i].key for i in g) for g in t_groups]
    s_keys = ["".join(s[j].key for j in g) for g in s_groups]
    matcher = SequenceMatcher(None, t_keys, s_keys, autojunk=False)
    links: list[_Link] = []
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            links.extend(_Link("equal", t_groups[a], s_groups[b]) for a, b in zip(range(i1, i2), range(j1, j2)))
        else:
            ti1 = t_groups[i1][0] if i1 < len(t_groups) else len(t)
            ti2 = t_groups[i2][0] if i2 < len(t_groups) else len(t)
            sj1 = s_groups[j1][0] if j1 < len(s_groups) else len(s)
            sj2 = s_groups[j2][0] if j2 < len(s_groups) else len(s)
            links.extend(_link_gap(t, s, ti1, ti2, sj1, sj2))
    return links


def _link_gap(t: list[_Unit], s: list[_Unit], i1: int, i2: int, j1: int, j2: int) -> list[_Link]:
    """글자가 같은 낱말 사이: 발음이 비슷한 것끼리 잇는다. 비슷한 정도 × 글자 수의 합이 가장 크게 (점수 계산표).
    띄어쓰기가 달라도 되게 낱말 여러 개끼리도 이어 본다 (대본 쪽은 한 문장 안에서만)."""
    n, m = i2 - i1, j2 - j1
    if n == 0 or m == 0 or n * m > MAX_GAP_CELLS:
        return ([_Link("t_only", (i,)) for i in range(i1, i2)] + [_Link("s_only", s=(j,)) for j in range(j1, j2)])

    t_sound = {}
    s_sound = {}
    for di in range(1, 4):
        for i in range(i1, i2 - di + 1):
            t_sound[i, di] = "".join(t[k].sound for k in range(i, i + di))
    for dj in range(1, 4):
        for j in range(j1, j2 - dj + 1):
            if len({s[k].sentence for k in range(j, j + dj)}) == 1:
                s_sound[j, dj] = "".join(s[k].sound for k in range(j, j + dj))

    NEG = float("-inf")
    best = [[NEG] * (m + 1) for _ in range(n + 1)]
    back: list[list[tuple | None]] = [[None] * (m + 1) for _ in range(n + 1)]
    best[0][0] = 0.0
    for a in range(n + 1):
        for b in range(m + 1):
            cur = best[a][b]
            if cur == NEG:
                continue
            if a < n and cur > best[a + 1][b]:
                best[a + 1][b], back[a + 1][b] = cur, (a, b, 0.0)
            if b < m and cur > best[a][b + 1]:
                best[a][b + 1], back[a][b + 1] = cur, (a, b, 0.0)
            for di, dj in MERGE_MOVES:
                if a + di > n or b + dj > m:
                    continue
                ts, ss = t_sound.get((i1 + a, di)), s_sound.get((j1 + b, dj))
                if not ts or not ss:
                    continue
                sim = similarity(ts, ss)
                if sim <= SIMILAR:
                    continue
                score = cur + (2 * sim - 1) * (len(ts) + len(ss)) / 2
                if score > best[a + di][b + dj]:
                    best[a + di][b + dj], back[a + di][b + dj] = score, (a, b, sim)

    links: list[_Link] = []
    a, b = n, m
    while (a, b) != (0, 0):
        pa, pb, sim = back[a][b]
        tt = tuple(range(i1 + pa, i1 + a))
        ss = tuple(range(j1 + pb, j1 + b))
        if tt and ss:
            same = "".join(t[k].key for k in tt) == "".join(s[k].key for k in ss)
            links.append(_Link("equal" if same else "similar", tt, ss, 1.0 if same else sim))
        elif tt:
            links.append(_Link("t_only", tt))
        else:
            links.append(_Link("s_only", s=ss))
        a, b = pa, pb
    links.reverse()
    # 여러 낱말짜리 '없는 말' 은 낱말 하나씩으로
    result: list[_Link] = []
    for link in links:
        if link.kind == "t_only" and len(link.t) > 1:
            result.extend(_Link("t_only", (i,)) for i in link.t)
        elif link.kind == "s_only" and len(link.s) > 1:
            result.extend(_Link("s_only", s=(j,)) for j in link.s)
        else:
            result.append(link)
    return result


@dataclass
class _Occurrence:
    """대본 문장을 말한 한 번 (같은 문장을 다시 읽었으면 읽은 곳마다 하나): links[first..last] 가 이 문장의 연결"""

    sentence: int
    first: int
    last: int
    last_s: int  # 지금까지 이은 마지막 대본 낱말
    spoken: bool = False


@dataclass
class _Match:
    t: list[_Unit]
    s: list[_Unit]
    links: list[_Link]  # 받아 적은 낱말 차례 (다시 읽은 곳은 대본 쪽이 앞으로 되돌아간다)
    spoken: list[bool]  # 대본 문장마다 말했는가 (한 번이라도)
    occurrences: list[_Occurrence] = field(default_factory=list)

    def spoken_occurrences(self) -> list[_Occurrence]:
        return [occ for occ in self.occurrences if occ.spoken]


def _match(segments: list[Segment], sentences: list[str], language: str | None) -> _Match:
    t = _transcript_units(segments, language)
    s = _script_units(sentences, language)
    if not (t and s):
        links = [_Link("t_only", (i,)) for i in range(len(t))] + [_Link("s_only", s=(j,)) for j in range(len(s))]
        return _Match(t, s, links, [False] * len(sentences), _occurrences(links, s))
    links = _relink_retakes(t, s, _link_units(t, s), sentences)
    occurrences = _spoken_check(_occurrences(links, s), links, t, s, sentences)
    spoken = [False] * len(sentences)
    for occ in occurrences:
        spoken[occ.sentence] = spoken[occ.sentence] or occ.spoken
    return _Match(t, s, links, spoken, occurrences)


def _spoken_check(occurrences: list[_Occurrence], links: list[_Link], t: list[_Unit], s: list[_Unit],
                  sentences: list[str]) -> list[_Occurrence]:
    """말한 것인가: 대본 문장 글자의 절반 이상이 이어지고, 이어진 말이 너무 길게 퍼져 있지 않을 때"""
    total = [0] * len(sentences)
    for unit in s:
        total[unit.sentence] += len(unit.key)
    for occ in occurrences:
        k = occ.sentence
        matched = 0.0
        times: list[tuple[float, float]] = []
        span_links = links[occ.first:occ.last + 1]
        for link in span_links:
            if link.kind in ("equal", "similar"):
                matched += link.sim * sum(len(s[j].key) for j in link.s)
                times.extend((t[i].start, t[i].end) for i in link.t)
        # 한 글자짜리 문장("네.")은 글자가 같아야 한다 (발음이 비슷한 것만으로는 우연히 이어질 수 있음)
        ok = total[k] > 0 and matched / total[k] >= SPOKEN and matched >= min(1.0, total[k])
        if ok and not any(link.kind == "equal" for link in span_links):
            ok = any(link.sim >= SPOKEN_SOUND_ONLY
                     or sum(t[i].syllables for i in link.t) == sum(s[j].syllables for j in link.s)
                     for link in span_links if link.kind == "similar")
        if ok and times:
            span = max(e for _s, e in times) - min(b for b, _e in times)
            ok = span <= MAX_SPAN_BASE + MAX_SPAN_PER_SYLLABLE * spoken_units(sentences[k])
        occ.spoken = ok
    # 다시 읽은 곳은 가까운 대본과 따로 맞춰 본 것이라 우연히 이어지기 쉽다 ("시체인 것 같아" ↔ "시험체?"):
    # 이어진 말이 몇 음절 이상이고, 글자가 같은 낱말이 있어야 한다 (없으면 바로 앞뒤 줄을 이어 읽은 곳에 있어야 —
    # "동물담금주는 / 무협지 속 세계의…" ↔ "독물 담금주는 / 무협지 속 세계의…")
    retake = [any(link.retake for link in links[o.first:o.last + 1]) for o in occurrences]
    sure = []  # 처음 맞춰 보기에서 말한 것으로 찾은 곳, 또는 글자가 같은 낱말이 있는 다시 읽기
    for n, o in enumerate(occurrences):
        span_links = links[o.first:o.last + 1]
        heard = sum(t[i].syllables * link.sim for link in span_links if link.kind in ("equal", "similar")
                    for i in link.t)
        sure.append(o.spoken and (not retake[n] or (heard >= RETAKE_MIN_SYLLABLES
                                                    and any(link.kind == "equal" for link in span_links))))
    for n, o in enumerate(occurrences):
        if not retake[n] or not o.spoken or sure[n]:
            continue
        neighbours = []
        if n > 0 and occurrences[n - 1].last_s + 1 == links[o.first].s[0]:
            neighbours.append(n - 1)
        if n + 1 < len(occurrences) and o.last_s + 1 == links[occurrences[n + 1].first].s[0]:
            neighbours.append(n + 1)
        heard = sum(t[i].syllables * link.sim for link in links[o.first:o.last + 1]
                    if link.kind in ("equal", "similar") for i in link.t)
        o.spoken = heard >= RETAKE_MIN_SYLLABLES and any(sure[x] for x in neighbours)
    return occurrences


def _occurrences(links: list[_Link], s: list[_Unit]) -> list[_Occurrence]:
    """연결을 대본 문장을 말한 한 번씩으로 묶는다: 같은 문장의 대본 낱말이 앞으로 나아가는 동안은 한 번,
    다른 문장으로 넘어가거나 같은 문장의 앞 낱말로 되돌아가면(다시 읽기) 새로 한 번."""
    occurrences: list[_Occurrence] = []
    current: _Occurrence | None = None
    for index, link in enumerate(links):
        if not link.s:
            continue
        k = s[link.s[0]].sentence
        if current is not None and current.sentence == k and link.s[0] > current.last_s:
            current.last, current.last_s = index, link.s[-1]
        else:
            current = _Occurrence(k, index, index, link.s[-1])
            occurrences.append(current)
    return occurrences


# 다시 읽기 (편집 전 녹음 원본: 같은 대본 문장을 여러 번 읽음 — 사용자 시험 영상, SPEC.md 4.1)
RETAKE_BACK_LINES = 4  # 대본과 이어지지 않은 말을 이만큼 앞 문장(줄)부터 다시 맞춰 본다
RETAKE_AHEAD_LINES = 2
RETAKE_MIN_SYLLABLES = 4  # 다시 읽은 것으로 보려면 이어진 음절이 이만큼 이상
RETAKE_DENSITY = 0.5  # 그리고 이어진 범위 안의 받아 적은 말 중 이만큼 이상이 대본과 이어져야 (사이 애드리브는 괜찮음)
RETAKE_ROUNDS = 4  # 한 덩어리 안에 여러 번 다시 읽은 것까지 (되풀이 횟수)
RETAKE_MAX_CELLS = 400_000  # 받아 적은 낱말 수 × 대본 낱말 수 한도 (긴 애드리브 구간은 건너뜀)


def _relink_retakes(t: list[_Unit], s: list[_Unit], links: list[_Link], sentences: list[str]) -> list[_Link]:
    """처음 맞춰 보기는 대본 문장 하나를 한 곳에만 잇는다. 같은 문장을 다시 읽은 곳은 '대본에 없는 말'로 남으므로,
    대본과 이어지지 않은 말 덩어리마다 가까운 대본 문장들과 다시 맞춰 본다. 이어지면 그 자리도 대본 문장을 말한
    한 번이 된다 (_occurrences). 덩어리 안에 또 다시 읽은 곳이 있을 수 있어 몇 번 되풀이한다.
    되풀이마다 말한 것으로 보지 않은 다시 읽기 연결은 되돌린다 — 처음 맞춰 보기의 문장을 사이에서 끊지 않고,
    그 말을 다음 되풀이에서 다른 줄과 다시 맞춰 보게 (여러 번 읽은 덩어리에서 엉뚱한 줄과 먼저 이어진 것)."""
    tried: set[tuple[int, ...]] = set()
    for _round in range(RETAKE_ROUNDS):
        changed = False
        out: list[_Link] = []
        k = 0
        while k < len(links):
            if links[k].kind in ("equal", "similar"):
                out.append(links[k])
                k += 1
                continue
            j = k
            while j < len(links) and links[j].kind not in ("equal", "similar"):
                j += 1
            run_t = tuple(i for link in links[k:j] for i in link.t)
            local = None
            if run_t and run_t not in tried:
                local = _retake_links(t, s, links, k, j, run_t)
                tried.add(run_t)
            if local is None:
                out.extend(links[k:j])
            else:
                out.extend(local)
                changed = True
            k = j
        links = _drop_unspoken_retakes(out, t, s, sentences)
        if not changed:
            break
    return links


def _drop_unspoken_retakes(links: list[_Link], t: list[_Unit], s: list[_Unit], sentences: list[str]) -> list[_Link]:
    """말한 것으로 보지 않은 대본 문장에 이은 '다시 읽기' 연결을 '대본에 없는 말'로 되돌린다"""
    occurrences = _spoken_check(_occurrences(links, s), links, t, s, sentences)
    used = {index for occ in occurrences if occ.spoken for index in range(occ.first, occ.last + 1)}
    if all(not link.retake or index in used for index, link in enumerate(links)):
        return links
    kept: list[_Link] = []
    for index, link in enumerate(links):
        if not link.retake or index in used:
            kept.append(link)
        else:
            kept.extend(_Link("t_only", (i,)) for i in link.t)
    return kept


def _retake_links(t: list[_Unit], s: list[_Unit], links: list[_Link], k: int, j: int,
                  run_t: tuple[int, ...]) -> list[_Link] | None:
    """links[k:j] (대본과 이어지지 않은 말 덩어리)를 앞뒤 대본 문장들과 맞춰 본다. 다시 읽은 것이면 바꿀 연결들."""
    if sum(t[i].syllables for i in run_t) < RETAKE_MIN_SYLLABLES:
        return None
    before = next((links[x].s[-1] for x in range(k - 1, -1, -1) if links[x].s), None)
    after = next((links[x].s[0] for x in range(j, len(links)) if links[x].s), None)
    last_sentence = s[-1].sentence
    low = max(0, (s[before].sentence if before is not None else 0) - RETAKE_BACK_LINES)
    high = min(last_sentence, (s[after].sentence if after is not None else last_sentence) + RETAKE_AHEAD_LINES)
    window = [x for x in range(len(s)) if low <= s[x].sentence <= high]
    if not window or len(run_t) * len(window) > RETAKE_MAX_CELLS:
        return None
    # 받아 적은 문장(구간)마다 따로 맞춰 본다: 다시 읽은 곳은 보통 구간이 따로라, 한꺼번에 맞추면 첫째 읽기의 앞부분과
    # 셋째 읽기의 뒷부분이 섞여 이어진다 ("옛 사람들은 동물을 술에 오래…"를 네 번 읽은 곳)
    parts: list[list[int]] = []
    for i in run_t:
        if parts and t[parts[-1][-1]].segment == t[i].segment:
            parts[-1].append(i)
        else:
            parts.append([i])
    out: list[_Link] = []
    found = False
    for part in parts:
        links_part = _retake_part(t, s, part, window, before, after)
        found = found or any(link.retake for link in links_part)
        out.extend(links_part)
    if not found:
        return None
    # 처음 맞춰 보기에서 받아 적지 못한 대본 낱말(s_only)은 그대로 둔다: 뒤 문장의 것은 덩어리 뒤에, 나머지는 앞에
    next_sentence = s[after].sentence if after is not None else None
    unheard = [link for link in links[k:j] if link.kind == "s_only"]
    head = [link for link in unheard if s[link.s[0]].sentence != next_sentence]
    tail = [link for link in unheard if s[link.s[0]].sentence == next_sentence]
    return head + out + tail


def _retake_part(t: list[_Unit], s: list[_Unit], part: list[int], window: list[int], before: int | None,
                 after: int | None) -> list[_Link]:
    """받아 적은 문장 하나의 말(part)을 가까운 대본(window)과 맞춰 본다. 다시 읽은 덩어리는 retake 연결로,
    나머지는 '대본에 없는 말'로 (다음 되풀이에서 다시 맞춰 본다)."""
    if sum(t[i].syllables for i in part) < 2:
        return [_Link("t_only", (i,)) for i in part]
    local = _link_units([t[i] for i in part], [s[x] for x in window])
    # 대본을 끊김 없이 이어 읽은 부분(덩어리)만 다시 읽기로 본다: 받아 적지 못한 대본 낱말(s_only)이 끼면 거기서 끊는다
    # (덩어리 끝의 "독…"이 앞 줄의 "독이"와, 뒤의 "독침을"이 두 줄 뒤 "독공을"과 우연히 이어지는 것을 떼어 냄)
    clusters: list[list[int]] = []
    current: list[int] = []
    for n, link in enumerate(local):
        if link.kind == "s_only":
            if current:
                clusters.append(current)
            current = []
        elif link.kind in ("equal", "similar") or current:
            current.append(n)
    if current:
        clusters.append(current)
    accepted: set[int] = set()
    kept: list[list[_Link]] = []  # 받아들인 덩어리의 이어진 연결들
    for cluster in clusters:
        while cluster and local[cluster[-1]].kind == "t_only":
            cluster.pop()  # 덩어리 뒤의 대본에 없는 말은 덩어리가 아니다
        linked = [local[n] for n in cluster if local[n].kind in ("equal", "similar")]
        if not linked:
            continue
        matched = sum(t[part[i]].syllables * link.sim for link in linked for i in link.t)
        heard = sum(t[part[i]].syllables for n in cluster for i in local[n].t)
        if matched < RETAKE_MIN_SYLLABLES or matched < RETAKE_DENSITY * heard:
            continue
        # 글자가 같은 낱말이 있거나, 처음 맞춰 보기에서 찾은 바로 앞뒤 대본 낱말에 이어지는 것 (잘못 들은 용어만
        # 다시 읽은 "동물담금주는" ↔ "독물 담금주는" 뒤에 "무협지 속…"을 처음 맞춰 보기에서 찾음)
        first_s, last_s = window[linked[0].s[0]], window[linked[-1].s[-1]]
        joined = (before is not None and before + 1 == first_s) or (after is not None and last_s + 1 == after)
        if any(link.kind == "equal" for link in linked) or joined:
            accepted.update(cluster)
            kept.append(linked)
    # 덩어리 바로 앞뒤의 낱말이 덩어리 대본 문장의 바로 앞뒤 낱말과 발음이 비슷하면 덩어리에 넣는다 (첫 낱말
    # "동물을"이 글자가 똑같은 몇 줄 앞 대본 "독을 지닌 동물을"에 먼저 이어져 덩어리에서 빠진 것 — 대본은 "독물을")
    extra: dict[int, tuple[int, float]] = {}  # part 안 위치 → (window 안 위치, 비슷한 정도)
    used_t = {i for n in accepted for i in local[n].t}
    used_s = {x for n in accepted for x in local[n].s}
    for linked in kept:
        for step, ti, si in ((-1, linked[0].t[0] - 1, linked[0].s[0] - 1),
                             (1, linked[-1].t[-1] + 1, linked[-1].s[-1] + 1)):
            while (0 <= ti < len(part) and 0 <= si < len(window) and ti not in used_t and si not in used_s
                   and s[window[si]].sentence == s[window[si - step]].sentence):
                sim = similarity(t[part[ti]].sound, s[window[si]].sound)
                if sim <= SIMILAR:
                    break
                extra[ti] = (si, sim)
                used_t.add(ti)
                used_s.add(si)
                ti += step
                si += step
    out: list[_Link] = []
    for n, link in enumerate(local):
        if n in accepted:
            out.append(_Link(link.kind, tuple(part[i] for i in link.t), tuple(window[x] for x in link.s), link.sim,
                             retake=True))
            continue
        for i in link.t:
            if i in extra:
                x, sim = extra[i]
                out.append(_Link("similar", (part[i],), (window[x],), sim, retake=True))
            else:
                out.append(_Link("t_only", (part[i],)))
    return out


# ── 결과 ──────────────────────────────────────────────────────────


@dataclass
class ScriptResult:
    """대본을 반영한 문장들과 알려 줄 것 (명령줄·화면에서 보여 줌)"""

    segments: list[Segment]
    open_ends: set[int] = field(default_factory=set)  # 끝이 문장 끝이 아닌 문장(구간) 번호 (대본 문장을 나눈 앞부분 등)
    mode: str = "correct"  # 실제로 쓴 방법
    note: str | None = None  # 고른 방법을 쓸 수 없어 바꾼 이유 등
    sentences: int = 0  # 대본 문장 수
    spoken: int = 0  # 말한 것으로 찾은 대본 문장 수
    skipped: list[str] = field(default_factory=list)  # 말하지 않은 것으로 보고 건너뛴 대본 문장
    retakes: int = 0  # 두 번 이상 읽은 대본 문장 수 (녹음 원본의 다시 읽기 — 읽은 곳마다 대본을 반영함)
    changes: list[tuple[float, str, str]] = field(default_factory=list)  # (시각, 받아 적은 글, 대본 글) — 바꾼 낱말
    kept_words: int = 0  # 대본에 없어 받아 적은 대로 둔 낱말 수 (애드리브)
    dropped_words: int = 0  # 대본 그대로: 대본에 없어 뺀 낱말 수
    fragments: int = 0  # 대본 그대로: 끊고 다시 읽은 짧은 곳을 대본 글로 넣은 수 (_script_fragments)
    held: int = 0  # 대본 글만: 뺀 말 자리까지 앞 자막을 남긴 곳 (_hold_over_dropped)
    aligned_pieces: int = 0  # 대본 그대로: 대본 글에 맞춘 단어 시간을 쓴 조각 수
    mapped_pieces: int = 0  # 대본 그대로: 받아 적은 말의 시간을 옮겨 쓴 조각 수 (대본 글에 맞춘 시간이 없거나 맞지 않음)


def apply_script(transcript: Transcript, segments: list[Segment], mode: str, joiner: str = " ",
                 adlibs: bool = False) -> ScriptResult:
    """자막에 쓸 문장들(단어마다 시간이 있음 — cues.prepared_segments)에 대본을 반영한다.
    adlibs: 대본 그대로 사용에서 대본에 없는 말을 받아 적은 대로 남긴다 (끄면 대본 글만)"""
    script = transcript.script
    if script is None or not script.sentences:
        return ScriptResult(list(segments), mode=mode)
    note = None
    if mode == "use" and not transcript.aligned:
        mode = "correct"
        note = ("이 언어는 단어 시간 맞추기 모델이 없어(또는 받지 못해) '대본 그대로 사용'을 할 수 없습니다. "
                "'대본 참고 교정'으로 만듭니다.")
    match = _match(segments, script.sentences, transcript.language)
    reads = Counter(occ.sentence for occ in match.spoken_occurrences())
    result = ScriptResult([], mode=mode, note=note, sentences=len(script.sentences), spoken=sum(match.spoken),
                          skipped=[x for x, ok in zip(script.sentences, match.spoken) if not ok],
                          retakes=sum(1 for n in reads.values() if n > 1))
    if mode == "use" and not any(match.spoken):
        # 대본과 맞는 말이 하나도 없으면 (다른 영상의 대본 등) 대본 글만 쓰면 자막이 비어 버린다 — 받아 적은 그대로
        result.segments = list(segments)
        result.note = "대본과 맞는 말을 찾지 못해 받아 적은 그대로 만들었습니다 (이 영상의 대본인지 확인해 주세요)."
    elif mode == "use":
        _use_script(match, segments, script, joiner, result, adlibs)
    else:
        _correct(match, segments, joiner, result, transcript.language)
    return result


# ── 대본 참고 교정 ─────────────────────────────────────────────────


def _core_span(text: str) -> tuple[int, int]:
    start, end = 0, len(text)
    while start < end and not text[start].isalnum():
        start += 1
    while end > start and not text[end - 1].isalnum():
        end -= 1
    return start, end


def _core(text: str) -> str:
    a, b = _core_span(text)
    return text[a:b]


def _hangul_syllables(text: str) -> list[str]:
    return [c for c in text if "가" <= c <= "힣"]


# 한국어 말끝·조사에 흔히 쓰는 글자 (낱말의 같은 앞부분 뒤에 이 글자들만 다르면 바꿔 말한 것으로 본다)
_ENDING_SYLLABLES = frozenset("다어아요여에예이야지죠네니냐나자세셔셨습읍까게거걸건고구군는은데대래였었았겠을를의도만로으서면며랑"
                              "하해했할한함돼됐되될줘가께든던잖")


def _ending_variation(before: str, after: str, language: str | None) -> bool:
    """말끝·조사를 바꿔 말한 것 같은가 — 그러면 고치지 않는다 (받아 적기가 틀린 것이 아니라 말이 다른 것).
    한국어: 첫 글자가 같고, 같은 앞부분 뒤의 다른 글자(양쪽 3글자 이하)가 모두 말끝·조사에 흔한 글자
    ("됐어"/"됐다", "이거"/"이게", "찾았어요"/"찾았다", "스킬"/"스킬을"). 이름·용어는 고친다 ("포탈건"/"포탈검").
    그 밖의 언어: 한쪽이 다른 쪽으로 시작함 ("walk"/"walked")."""
    a, b = normalize(before), normalize(after)
    if not a or not b:
        return False
    if language == "ko":
        sa, sb = _hangul_syllables(a), _hangul_syllables(b)
        if not sa or not sb or sa[0] != sb[0]:
            return False
        same = 0
        while same < min(len(sa), len(sb)) and sa[same] == sb[same]:
            same += 1
        ta, tb = sa[same:], sb[same:]
        return len(ta) <= 3 and len(tb) <= 3 and all(c in _ENDING_SYLLABLES for c in ta + tb)
    return a.startswith(b) or b.startswith(a)


def _anchored(links: list[_Link], index: int, t: list[_Unit]) -> bool:
    """바로 앞이나 뒤가 대본과 글자가 같은 낱말인가 (가까운 시간에) — 대본 문장을 말하는 중이라는 근거"""
    here = t[links[index].t[0]].start
    for k in (index - 1, index + 1):
        if 0 <= k < len(links) and links[k].kind == "equal":
            if abs(t[links[k].t[0]].start - here) <= ANCHOR_RANGE:
                return True
    return False


def _correct(match: _Match, segments: list[Segment], joiner: str, result: ScriptResult,
             language: str | None) -> None:
    """대본 참고 교정: 말한 대본 문장 안에서, 발음이 비슷하게 틀린 받아 적은 낱말을 대본 글로 바꾼다."""
    t, s, links = match.t, match.s, match.links
    replacements: dict[tuple[int, int], tuple[list[str], tuple[int, ...]]] = {}  # (구간, 첫 단어) → (새 글들, 단어들)
    for occ in match.spoken_occurrences():  # 다시 읽은 곳도 모두
        for index in range(occ.first, occ.last + 1):
            link = links[index]
            if link.kind not in ("equal", "similar"):
                continue
            texts = _corrected_texts(link, links, index, t, s, language)
            if texts is None:
                continue
            first = t[link.t[0]]
            words = tuple(w for i in link.t for w in t[i].words)
            replacements[(first.segment, first.words[0])] = (texts, words)
            result.changes.append((first.start, joiner.join(t[i].text for i in link.t), joiner.join(texts)))

    for seg_index, segment in enumerate(segments):
        result.segments.append(_replaced_segment(segment, seg_index, replacements, joiner))
    result.kept_words = sum(1 for link in links if link.kind == "t_only")


_QUOTES = re.compile(r"[\"'‘’“”「」『』«»]")


def _alnum(text: str) -> str:
    return "".join(c for c in text if c.isalnum())


def _reading_syllables(text: str) -> int:
    """한국어로 읽은 음절 수 ("3차원" → 삼차원 → 3)"""
    if any(c.isdigit() for c in text):
        text = numbers_ko.to_hangul(text.strip()) or text
    return len(_hangul_syllables(text))


def _corrected_texts(link: _Link, links: list[_Link], index: int, t: list[_Unit], s: list[_Unit],
                     language: str | None) -> list[str] | None:
    """이 연결의 받아 적은 낱말들을 고친 글 (고치지 않으면 None). 고치는 것은 글자뿐 — 띄어쓰기·문장부호는
    받아 적은 대로 둔다 (사용자 대본의 띄어쓰기가 받아 적은 것보다 틀린 곳이 많았음: "생각이었던거죠", "안되는")."""
    before = [t[i].text for i in link.t]
    after = [_QUOTES.sub("", _core(s[j].text)) for j in link.s]  # 대본의 따옴표는 넣지 않는다 (한쪽만 들어가기 쉬움)
    if link.kind == "equal":
        # 글자(소리)가 같다: 대소문자만 다르면 대본대로 ("iphone" → "iPhone"). 띄어쓰기·부호만 다르면 그대로
        if _alnum("".join(before)) == _alnum("".join(after)):
            return None
    else:
        if (link.sim < CORRECT_SIMILAR or len(link.t) > CORRECT_MAX_WORDS or len(link.s) > CORRECT_MAX_WORDS
                or not _anchored(links, index, t)):
            return None
        syl_t = sum(t[i].syllables for i in link.t)
        syl_s = sum(s[j].syllables for j in link.s)
        if abs(syl_t - syl_s) > max(1, round(0.3 * max(syl_t, syl_s))):
            return None
        if language == "ko":
            # 받아 적기가 틀린 것은 음절 수가 같다 ("독물"/"동물", "영험한"/"영엄한", "3차원"/"삼차원").
            # 음절 수가 다르면 실제로 다르게 말한 것 ("상상의"/"상상력의", "무협지 속에서"/"무협지에서")
            ht, hs = _reading_syllables("".join(before)), _reading_syllables("".join(after))
            if ht and hs and ht != hs:
                return None
        # 소리가 같으면(맞춤법만 다름 — "게이나"/"게인아") 고친다. 아니면 말끝만 바꿔 말한 것은 그대로 둔다
        if (link.sim < 1.0 and len(link.t) == 1 and len(link.s) == 1
                and _ending_variation(before[0], after[0], language)):
            return None
    if len({t[i].segment for i in link.t}) != 1:
        return None  # 받아 적은 문장 두 개에 걸친 것은 고치지 않는다
    if len({t[i].key for i in link.t}) < len(link.t):
        return None  # 더듬어 되풀이한 말 ("담그... 담그...") — 대본 낱말을 읽다 만 것
    texts = _respaced(after, [_core(x) for x in before]) if len(before) != len(after) else after
    texts = list(texts)
    if not all(texts):
        return None
    lead, trail = _core_span(before[0])[0], _core_span(before[-1])[1]
    texts[0] = before[0][:lead] + texts[0]
    texts[-1] = texts[-1] + before[-1][trail:]
    return texts


def _respaced(after: list[str], before: list[str]) -> list[str]:
    """대본 글을 받아 적은 낱말의 띄어쓰기대로 나눈다 (글자 수가 같을 때 — "영험한줄" + ["영엄한", "줄"] → "영험한 줄").
    글자 수가 다르면 대본대로."""
    joined = "".join(after)
    lengths = [len(x) for x in before]
    if len(joined) != sum(lengths) or not all(lengths):
        return after
    parts, at = [], 0
    for n in lengths:
        parts.append(joined[at:at + n])
        at += n
    return parts


def _replaced_segment(segment: Segment, seg_index: int, replacements: dict, joiner: str) -> Segment:
    words = list(segment.words)
    starts = sorted((first, texts, group) for (seg, first), (texts, group) in replacements.items() if seg == seg_index)
    if not starts:
        return segment
    new_words: list[Word] = []
    k = 0
    skip: set[int] = set()
    by_first = {first: (texts, group) for first, texts, group in starts}
    while k < len(words):
        if k in skip:
            k += 1
            continue
        if k in by_first:
            texts, group = by_first[k]
            span = [words[i] for i in group]
            if len(texts) == len(span):  # 낱말 수가 같으면 낱말마다 원래 시간 ("영엄한 … 줄" 사이 쉼을 지킨다)
                new_words.extend(Word(text, w.start, w.end, w.score) for text, w in zip(texts, span))
            else:
                start, end = span[0].start, max(w.end for w in span)
                new_words.extend(_spread_words(texts, start, end, min((w.score for w in span if w.score is not None),
                                                                      default=None)))
            skip.update(group)
            k += 1
            continue
        new_words.append(words[k])
        k += 1
    text = joiner.join(w.text for w in new_words)
    return Segment(segment.start, segment.end, text, new_words, segment.vad, segment.relisten, dict(segment.confidence))


def _spread_words(texts: list[str], start: float, end: float, score: float | None = None) -> list[Word]:
    """start~end 를 글자 수 비율로 나눠 낱말들에 준다"""
    weights = [max(1, len(normalize(x))) for x in texts]
    total = sum(weights)
    words, at = [], start
    for text, weight in zip(texts, weights):
        step = (end - start) * weight / total
        words.append(Word(text, round(at, 3), round(at + step, 3), score))
        at += step
    if words:
        words[-1].end = round(end, 3)
    return words


# ── 대본 그대로 사용 ───────────────────────────────────────────────


@dataclass
class _Piece:
    """대본 문장(또는 애드리브로 나뉜 그 일부) 하나를 자막에 쓸 조각"""

    sentence: int
    links: list[_Link]  # 이 조각의 대본 낱말이 든 연결 (차례대로, s_only 포함)
    final: bool  # 대본 문장의 끝인가
    cut: bool = False  # 끊긴 읽기의 끝 조각 (바로 다음에 같은 줄이나 앞 줄부터 다시 읽음)
    start: float = 0.0  # 대본 글을 소리에 맞춰 볼 범위
    end: float = 0.0
    text: str = ""

    @property
    def needs_alignment(self) -> bool:
        """받아 적은 말과 글자가 다른 곳이 있어 대본 글을 소리에 다시 맞춰야 하는가"""
        return any(link.kind != "equal" for link in self.links)


def _is_adlib(t: list[_Unit], run: list[int]) -> bool:
    syllables = sum(t[i].syllables for i in run)
    return syllables >= ADLIB_SYLLABLES


def _use_pieces(match: _Match, joiner: str) -> tuple[list[_Piece], set[int]]:
    """말한 대본 문장 → 조각들, 그리고 대본 글로 덮을(자막에서 뺄) 받아 적은 낱말들"""
    t, s, links = match.t, match.s, match.links
    pieces: list[_Piece] = []
    covered: set[int] = set()
    for occ in match.spoken_occurrences():  # 다시 읽은 곳마다 따로
        k = occ.sentence
        groups: list[list[_Link]] = []
        current: list[_Link] = []
        run: list[int] = []  # 대본 문장 안에 끼어든, 대본에 없는 말
        for index in range(occ.first, occ.last + 1):
            link = links[index]
            if not link.s:
                run.extend(link.t)
                continue
            if run:
                if _is_adlib(t, run):  # 애드리브는 받아 적은 대로 남기고 대본 문장을 거기서 나눈다
                    if current:
                        groups.append(current)
                    current = []
                else:
                    covered.update(run)
                run = []
            current.append(link)
            covered.update(link.t)
        if current:
            groups.append(current)
        # 끊긴 읽기: 바로 다음에 같은 대본 문장이나 그 앞 문장(줄)부터 다시 읽음 (사용자 대본용 영상: "사람이 정말 /
        # 무협지 속 만독불침 [끊김] 사람이 정말 / 무협지 속 '만독불침'처럼") — 끊긴 뒤의 대본 글은 넣지 않는다
        later = [o for o in match.occurrences if o.first > occ.last]
        cut = bool(later) and min(later, key=lambda o: o.first).sentence <= k
        made = [p for p in (_make_piece(k, group, t, s, joiner, cut=cut and n == len(groups) - 1)
                            for n, group in enumerate(groups)) if p is not None]
        for n, piece in enumerate(made):
            # 문장 끝: 마지막 조각 (끊고 다시 읽은 곳도 — 다시 읽기 전에서 자막을 나눈다)
            piece.final = n == len(made) - 1
        pieces.extend(made)
    return pieces, covered


def _make_piece(sentence: int, group: list[_Link], t: list[_Unit], s: list[_Unit], joiner: str,
                cut: bool = False) -> _Piece | None:
    """조각의 대본 낱말 고르기(말할 틈이 없는 받아 적지 못한 낱말은 뺌)와 맞춰 볼 범위.
    cut: 끊긴 읽기의 끝 조각 — 마지막으로 들은 낱말 뒤의 대본 낱말은 넣지 않고, 마지막 낱말이 대본 낱말의 앞부분만
    말한 것이면 그 앞부분만 쓴다 (사용자 확인: "만독불침"에서 끊었는데 "'만독불침'처럼"이 나옴)"""
    heard = [k for k, link in enumerate(group) if link.t]
    if not heard:
        return None  # 받아 적은 말과 하나도 이어지지 않은 조각 (애드리브 뒤의 대본 글 등) — 말했는지 알 수 없음
    if cut:
        group = list(group[:heard[-1] + 1])
        last = group[-1]
        if last.kind == "similar" and len(last.t) == 1 and len(last.s) == 1:
            said, word = t[last.t[0]].key, s[last.s[0]]
            if len(said) >= 2 and len(said) < len(word.key) and word.key.startswith(said):
                group[-1] = replace(last, kind="equal", sim=1.0, said=_script_prefix(word.text, len(said)))
    first_t = min(i for link in group for i in link.t)
    last_t = max(i for link in group for i in link.t)
    prev_end = t[first_t - 1].end if first_t > 0 else 0.0
    next_start = t[last_t + 1].start if last_t + 1 < len(t) else t[last_t].end + 2.0
    kept: list[_Link] = []
    k = 0
    while k < len(group):
        link = group[k]
        if link.kind != "s_only":
            kept.append(link)
            k += 1
            continue
        j = k
        while j < len(group) and group[j].kind == "s_only":
            j += 1
        run = group[k:j]
        syllables = sum(s[x].syllables for link_ in run for x in link_.s)
        left = max((t[i].end for link_ in group[:k] for i in link_.t), default=prev_end)
        right = min((t[i].start for link_ in group[j:] for i in link_.t), default=next_start)
        if syllables < 3 or right - left >= MIN_SYLLABLE_TIME * syllables:
            kept.extend(run)
        k = j
    lead = sum(s[x].syllables for link in kept[:_first_heard(kept)] for x in link.s)
    trail = sum(s[x].syllables for link in kept[_last_heard(kept) + 1:] for x in link.s)
    start = min(t[i].start for i in range(first_t, last_t + 1))
    end = max(t[i].end for i in range(first_t, last_t + 1))
    piece = _Piece(sentence, kept, final=False, cut=cut)
    piece.start = round(max(min(prev_end, start), start - PIECE_PAD - SYLLABLE_TIME * lead, 0.0), 3)
    piece.end = round(max(end, min(next_start, end + PIECE_PAD + SYLLABLE_TIME * trail)), 3)
    piece.text = joiner.join(text for link in kept for text in _link_texts(link, s))
    return piece


def _script_prefix(text: str, letters: int) -> str:
    """대본 낱말의 앞 글자 letters 개 (따옴표는 그대로 — "'만독불침'처럼", 4 → "'만독불침'")"""
    count = 0
    for n, ch in enumerate(text):
        if ch.isalnum():
            count += 1
            if count == letters:
                rest = text[n + 1:]
                return text[:n + 2] if rest and _QUOTES.match(rest[0]) else text[:n + 1]
    return text


def _first_heard(links: list[_Link]) -> int:
    return next(k for k, link in enumerate(links) if link.t)


def _last_heard(links: list[_Link]) -> int:
    return max(k for k, link in enumerate(links) if link.t)


def plan_alignment(transcript: Transcript, segments: list[Segment], joiner: str = " ") -> list[ScriptPiece]:
    """대본 글을 소리에 맞춰야 할 조각들 (받아 적을 때 WhisperX 정렬 모델로 맞춘다 — engine/transcribe.py).
    받아 적은 말과 글자가 모두 같은 조각은 받아 적은 낱말의 시간을 그대로 쓰면 되므로 맞추지 않는다."""
    script = transcript.script
    if script is None or not script.sentences:
        return []
    match = _match(segments, script.sentences, transcript.language)
    pieces, _covered = _use_pieces(match, joiner)
    return [ScriptPiece(p.sentence, p.text, p.start, p.end) for p in pieces if p.needs_alignment]


def _stored_piece(piece: _Piece, script: Script) -> ScriptPiece | None:
    """받아 적을 때 맞춰 둔 이 조각 (같은 문장·같은 글이고 범위가 겹칠 때)"""
    for stored in script.pieces:
        if (stored.sentence == piece.sentence and stored.text == piece.text and stored.words
                and stored.start < piece.end and piece.start < stored.end):
            return stored
    return None


def _unstick_edges(times: list[tuple[float | None, float | None]], mapped: list[tuple[float | None, float | None]],
                   window: tuple[float, float]) -> list[tuple[float | None, float | None]]:
    """정렬 모델은 첫·마지막 낱말을 맞춰 본 범위의 끝까지 늘이곤 한다 (테스트 영상: "웁스!" 끝이 0.2초 늦음).
    범위 끝에 붙은 첫·마지막 낱말이 받아 적은 낱말과 이어져 있으면, 받아 적은 시간까지 줄인다 (늘이지는 않음)."""
    times = list(times)
    a, b = times[0]
    if a is not None and b is not None and a <= window[0] + EDGE_STUCK and mapped[0][0] is not None:
        times[0] = (round(min(max(a, mapped[0][0]), b), 3), b)
    a, b = times[-1]
    if a is not None and b is not None and b >= window[1] - EDGE_STUCK and mapped[-1][1] is not None:
        times[-1] = (a, round(max(min(b, mapped[-1][1]), a), 3))
    return times


def _unit_times_from_words(texts: list[str], words: list[Word]) -> list[tuple[float | None, float | None]]:
    """대본 낱말들 ↔ 맞춘 단어들 (같은 글을 나눈 것) — 글자 순서로 짝지어 낱말마다 시간"""
    char_times: list[tuple[float | None, float | None]] = []
    for word in words:
        chars = normalize(word.text)
        char_times.extend([(word.start, word.end)] * len(chars))
    if len(char_times) != sum(len(normalize(text)) for text in texts):
        return [(None, None)] * len(texts)  # 다른 글을 맞춘 것
    result = []
    at = 0
    for text in texts:
        n = len(normalize(text))
        span = [ct for ct in char_times[at:at + n] if ct[0] is not None and ct[1] is not None]
        at += n
        result.append((min(a for a, _b in span), max(b for _a, b in span)) if span else (None, None))
    return result


def _mapped_times(piece: _Piece, t: list[_Unit], s: list[_Unit]) -> list[tuple[float | None, float | None]]:
    """받아 적은 낱말의 시간을 이어진 대본 낱말로 옮긴다 (여러 낱말이면 글자 수 비율로). 받아 적지 못한 낱말은 비움."""
    times: list[tuple[float | None, float | None]] = []
    for link in piece.links:
        if not link.t:
            times.extend([(None, None)] * len(link.s))
            continue
        start, end = min(t[i].start for i in link.t), max(t[i].end for i in link.t)
        spread = _spread_words(_link_texts(link, s), start, end)
        times.extend((w.start, w.end) for w in spread)
    return times


def _fill_times(times: list[tuple[float | None, float | None]], syllables: list[int], window: tuple[float, float]
                ) -> list[tuple[float, float]]:
    """시간이 없는 낱말(받아 적지 못한 대본 낱말)에 앞뒤 낱말 사이의 시간을 나눠 준다.
    첫머리·끝의 낱말은 맞춰 볼 범위 안에서 음절당 SYLLABLE_TIME 만큼."""
    n = len(times)
    known = [k for k in range(n) if times[k][0] is not None]
    if not known:
        return _pairs(_spread_words(["x" * max(1, y) for y in syllables], window[0], window[1]))
    filled: list[tuple[float, float] | None] = [t if t[0] is not None else None for t in times]  # type: ignore[misc]
    k = 0
    while k < n:
        if filled[k] is not None:
            k += 1
            continue
        j = k
        while j < n and filled[j] is None:
            j += 1
        weights = syllables[k:j]
        if k == 0:
            right = filled[j][0]
            left = max(window[0], right - SYLLABLE_TIME * sum(weights))
        elif j == n:
            left = filled[k - 1][1]
            right = min(window[1], left + SYLLABLE_TIME * sum(weights))
        else:
            left, right = filled[k - 1][1], filled[j][0]
        right = max(right, left)
        for offset, (a, b) in enumerate(_pairs(_spread_words(["x" * max(1, y) for y in weights], left, right))):
            filled[k + offset] = (a, b)
        k = j
    return [(round(a, 3), round(max(a, b), 3)) for a, b in filled]  # type: ignore[misc]


def _pairs(words: list[Word]) -> list[tuple[float, float]]:
    return [(w.start, w.end) for w in words]


def _aligned_ok(piece: _Piece, times: list[tuple[float | None, float | None]], t: list[_Unit]) -> bool:
    """맞춘 시간이 믿을 만한가: 받아 적은 말과 글자가 같은 낱말의 시간과 크게 다르지 않아야 한다"""
    drift = []
    position = 0
    for link in piece.links:
        for _j in link.s:
            if link.kind == "equal" and len(link.t) == 1 and len(link.s) == 1 and times[position][0] is not None:
                drift.append(abs(times[position][0] - t[link.t[0]].start))
            position += 1
    if sum(1 for a, _b in times if a is not None) < max(1, len(times) // 2):
        return False
    return not drift or median(drift) <= ALIGN_DRIFT


def _use_script(match: _Match, segments: list[Segment], script: Script, joiner: str, result: ScriptResult,
                adlibs: bool = False) -> None:
    t, s = match.t, match.s
    pieces, covered = _use_pieces(match, joiner)
    output: list[tuple[Segment, bool]] = []  # (문장, 끝이 문장 끝이 아님)
    ends_at: dict[int, list[int]] = {}  # 조각의 마지막 대본 낱말 번호 → output 번호
    for piece in pieces:
        texts = [text for link in piece.links for text in _link_texts(link, s)]
        syllables = [max(1, spoken_units(text)) if link.said is not None else max(1, s[j].syllables)
                     for link in piece.links for j, text in zip(link.s, _link_texts(link, s))]
        times = None
        if piece.needs_alignment:
            stored = _stored_piece(piece, script)
            if stored is not None:
                candidate = _unit_times_from_words(texts, stored.words)
                if _aligned_ok(piece, candidate, t):
                    times = _unstick_edges(candidate, _mapped_times(piece, t, s), (stored.start, stored.end))
                    result.aligned_pieces += 1
            if times is None:
                result.mapped_pieces += 1
        if times is None:
            times = _mapped_times(piece, t, s)
        filled = _fill_times(times, syllables, (piece.start, piece.end))
        words = [Word(text, a, b) for text, (a, b) in zip(texts, filled)]
        # 대본 줄 끝이라도 문장 끝(. ? !)이 아니면 자막을 꼭 나누지는 않는다 — 줄을 짧게 나눠 쓴 대본("사람이 정말" /
        # "무협지 속 '만독불침'처럼")도 한 자막에 들어가면 함께 쓴다 (6단계 사용자 확인: 너무 잘게 나뉨). 자막을 나눠야
        # 하면 대본 줄 끝을 먼저 고른다. 끊고 다시 읽은 곳은 늘 나눈다
        line = script.sentences[piece.sentence] if 0 <= piece.sentence < len(script.sentences) else ""
        soft = piece.final and not piece.cut and not ends_sentence(line)
        output.append((Segment(words[0].start, words[-1].end, joiner.join(texts), words), not piece.final or soft))
        ends_at.setdefault(max((j for link in piece.links for j in link.s), default=-1), []).append(len(output) - 1)
        for link in piece.links:
            if link.kind == "similar":
                result.changes.append((t[link.t[0]].start, joiner.join(t[i].text for i in link.t),
                                       joiner.join(s[j].text for j in link.s)))

    # 대본 글로 덮지 않은 받아 적은 말 (애드리브 등) — 원래 문장별로, 덮인 곳에서 나눈다. adlibs 가 꺼져 있으면 넣지 않는다
    covered_words = {(t[i].segment, w) for i in covered for w in t[i].words}
    uncovered = sum(1 for unit_index, unit in enumerate(t) if unit_index not in covered)
    if not adlibs:
        spoken = set(covered)
        for fragment, used, first_word in _script_fragments(match, [i for i in range(len(t)) if i not in covered],
                                                            joiner):
            # 바로 앞 조각의 다음 대본 낱말부터 이어 읽다 끊은 것 ("사람이 정말 / 무협지 속 [끊김]") — 끊긴 곳은 조각 뒤.
            # 앞 조각에서 자막을 꼭 나누지 않는다
            before = [k for k in ends_at.get(first_word - 1, [])
                      if output[k][0].end is not None and fragment.start is not None
                      and 0 <= fragment.start - output[k][0].end < CONTINUE_GAP]
            if before:
                k = max(before, key=lambda n: output[n][0].end)
                output[k] = (output[k][0], True)
            output.append((fragment, False))
            result.fragments += 1
            uncovered -= len(used)
            spoken.update(used)
        output.sort(key=lambda item: (item[0].start if item[0].start is not None else 0.0))
        result.held = _hold_over_dropped([seg for seg, _open in output], t,
                                         [i for i in range(len(t)) if i not in spoken], spoken)
    for seg_index, segment in enumerate(segments if adlibs else []):
        part: list[Word] = []
        for w_index, word in enumerate(segment.words):
            if (seg_index, w_index) in covered_words:
                if part:
                    output.append((_segment_of(segment, part, joiner), True))
                    part = []
                continue
            part.append(word)
        if part:
            output.append((_segment_of(segment, part, joiner), False))
    if adlibs:
        result.kept_words = uncovered
    else:
        result.dropped_words = uncovered

    output.sort(key=lambda item: (item[0].start if item[0].start is not None else 0.0))
    result.segments = [seg for seg, _open in output]
    result.open_ends = {k for k, (_seg, open_end) in enumerate(output) if open_end}


HOLD_MAX = 2.0  # 뺀 말 자리에 앞 자막을 더 남기는 최대 시간 (초)
CONTINUE_GAP = 1.0  # 이어 읽은 것으로 보는 앞 조각과의 틈 (초)


def _hold_over_dropped(output: list[Segment], t: list[_Unit], dropped: list[int], spoken: set[int]) -> int:
    """대본 글만 쓸 때 뺀 말 자리에서 자막이 비지 않게: 받아 적은 같은 문장에서 대본 글 바로 뒤에 이어 나온 뺀 말은
    그 말이 끝날 때까지 앞 자막을 남긴다 (2026-12-10 사용자: "글자만 비우고 자막 길이는 유지" — 0:46 "하필 '사천당가'의
    '사천'과 [남봉일]"). 따로 떨어진 혼잣말("아아 잠시만")은 그대로 비운다. output: 시간 순서. 반환: 늘인 자막 수"""
    runs: list[list[int]] = []
    for i in sorted(dropped):
        if runs and runs[-1][-1] == i - 1 and t[i].segment == t[i - 1].segment:
            runs[-1].append(i)
        else:
            runs.append([i])
    held = 0
    for run in runs:
        before = run[0] - 1
        if before < 0 or before not in spoken or t[before].segment != t[run[0]].segment:
            continue
        starts = [seg.start for seg in output]
        k = max((n for n, at in enumerate(starts) if at is not None and at <= t[run[0]].start), default=None)
        if k is None or not output[k].words or output[k].end is None or output[k].end < t[before].start:
            continue
        holder = output[k]
        until = min(t[run[-1]].end, holder.end + HOLD_MAX)
        if k + 1 < len(output) and output[k + 1].start is not None:
            until = min(until, output[k + 1].start)
        last = holder.words[-1]
        if last.end is not None and until > last.end:
            last.end = round(until, 3)
            holder.end = last.end
            held += 1
    return held


FRAGMENT_SIMILAR = 0.6  # 잘못 들은 대본 낱말로 볼 발음 비슷함 (대본 참고 교정과 같은 값, 음절 수도 같아야)
# 대본 줄 가운데부터 읽은 것은 대본 낱말 둘 이상을 이어 읽고 글자가 같은 낱말이 이 음절 이상일 때 ("독의 양과").
# 낱말 하나("무섭다")나 흔한 말("것 같아")은 애드리브에도 나온다
FRAGMENT_SYLLABLES = 4
FRAGMENT_WEDGED = 0.2  # 앞뒤 대본 밖 말과 이만큼(초) 안으로 붙어 있으면 혼잣말의 일부
FRAGMENT_NEAR = 3  # 앞뒤로 말한 대본 줄에서 이만큼 떨어진 줄까지 본다
FRAGMENT_LINES = 3  # 대본 줄 몇 개에 걸쳐 이어 읽은 것까지 (줄을 짧게 나눈 대본 — "중국에서는 뱀," / "전갈," / "지네,")


def _script_fragments(match: _Match, uncovered: list[int], joiner: str) -> list[tuple[Segment, list[int], int]]:
    """대본 그대로 사용(대본 글만): 대본에 이어지지 않은 받아 적은 말 가운데 가까운 대본 줄의 낱말을 차례대로
    읽다 끊은 곳 — 짧아서 '다시 읽은 곳'으로 보지 않은 것 ("흥미진진한 [끊김] 흥미진진한 중국과…", "오늘 제가 [끊김]",
    "비범하고 영엄한 줄 알… [끊김]") — 을 대본 글로 만든다. 대본에 없는 말("남봉일", "아아 잠시만", 말끝을 바꿔 한
    "중국에는")은 넣지 않는다. 대본을 읽은 것으로 보는 때: 대본 줄 첫머리부터 2음절 이상 읽었거나, 바로 앞에서
    말한 대본 문장의 다음 낱말부터 이어 읽었거나 ("옛사람들은 / 독물을…"), 줄 가운데부터 대본 낱말 둘 이상을 이어
    읽고 글자가 같은 낱말이 4음절 이상일 때 ("독의 양과").
    반환: (대본 글 문장, 쓴 받아 적은 낱말 번호들, 읽기 시작한 대본 낱말 번호)"""
    t, s = match.t, match.s
    spans = []  # 말한 대본 문장마다 (첫 받아 적은 낱말, 마지막, 대본 문장, 이은 마지막 대본 낱말)
    for occ in match.spoken_occurrences():
        heard = [i for link in match.links[occ.first:occ.last + 1] for i in link.t]
        said = [j for link in match.links[occ.first:occ.last + 1] if link.t for j in link.s]
        if heard:
            spans.append((min(heard), max(heard), occ.sentence, max(said) if said else -1))
    lines: dict[int, list[int]] = {}
    for j, unit in enumerate(s):
        lines.setdefault(unit.sentence, []).append(j)
    runs: list[list[int]] = []
    for i in sorted(uncovered):
        if runs and runs[-1][-1] == i - 1 and t[i].segment == t[i - 1].segment:
            runs[-1].append(i)
        else:
            runs.append([i])
    found: list[tuple[Segment, list[int], int]] = []
    off_script = set(uncovered)
    for run in runs:
        # 대본 밖 말 사이에 바로 끼어 있는 짧은 말은 혼잣말의 일부 ("응? / 전해? / 아니야" — 앞뒤 0.1초 안)
        first, last = run[0], run[-1]
        wedged = (first - 1 in off_script and last + 1 in off_script
                  and t[first].start - t[first - 1].end <= FRAGMENT_WEDGED
                  and t[last + 1].start - t[last].end <= FRAGMENT_WEDGED)
        after = min((span for span in spans if span[0] > run[-1]), default=None)
        before = max((span for span in spans if span[1] < run[0]), key=lambda span: span[1], default=None)
        near: list[int] = []  # 다시 읽기 전의 끊긴 읽기는 보통 다음에 말한 줄 — 그 줄부터 가까운 차례로
        for distance in range(FRAGMENT_NEAR + 1):
            for span in (after, before):
                if span is None:
                    continue
                for k in (span[2] - distance, span[2] + distance):
                    if k in lines and k not in near:
                        near.append(k)
        follow = before[3] + 1 if before is not None and before[3] >= 0 else None
        start = 0
        while start < len(run):
            for end in range(len(run), start, -1):  # 가장 길게 이어지는 것부터
                heard = [t[i] for i in run[start:end]]
                matched = None
                for k in near:
                    sequence = [j for n in range(FRAGMENT_LINES) for j in lines.get(k + n, [])]
                    matched = _fragment_texts(heard, s, sequence, len(lines[k]), follow, start == 0 and not wedged,
                                              start == 0 and end == len(run) and not wedged)
                    if matched is not None:
                        break
                if matched is not None:
                    texts, first_word = matched
                    found.append((_fragment_segment(heard, texts, joiner), run[start:end], first_word))
                    start = end
                    break
            else:
                start += 1
    return found


def _fragment_texts(heard: list[_Unit], s: list[_Unit], sequence: list[int], starts: int,
                    follow: int | None, fresh: bool, whole: bool) -> tuple[list[list[str]], int] | None:
    """받아 적은 낱말들이 대본 낱말 sequence 를 (앞 starts 개 가운데 한 곳부터) 차례대로 읽은 것이면 받아 적은
    낱말마다 쓸 대본 글. 띄어쓰기가 다른 것("영엄한 줄" ↔ "영험한줄"), 잘못 들은 것(음절 수가 같고 발음이 비슷),
    조사만 붙거나 빠진 것("고농도의" ↔ "고농도"), 마지막 낱말을 앞부분만 읽고 끊은 것("알…" ↔ "알았던",
    "독단백질…" ↔ "독 단백질은")도 같은 낱말로 본다. follow: 바로 앞에서 말한 대본 문장의 다음 낱말 번호.
    fresh: 받아 적은 말의 첫머리인가 — 대본 줄 첫머리의 짧은 말(4음절 미만)은 말을 새로 시작할 때만 대본을 읽은 것
    (애드리브 끝의 "…무섭다 이거"는 대본 줄 "이거 진짜…"를 읽은 것이 아님. 대본 밖 말 사이에 바로 끼어 있는 말도
    아님 — "응? / 전해? / 아니야"는 대본 줄 "전해져왔습니다."를 읽은 것이 아님).
    whole: 받아 적은 말 전체인가 — 따로 한 말 전체가 대본 낱말 그대로(3음절 이상)면 어디를 읽었든 대본 (줄 끝만 다시
    읽은 "믿었습니다.")
    반환: (받아 적은 낱말마다 쓸 대본 글, 읽기 시작한 대본 낱말 번호)"""

    def same(a_key: str, a_sound: str, b_key: str, b_sound: str) -> str | None:
        if a_key == b_key:
            return "equal"
        if spoken_units(a_key) == spoken_units(b_key):
            close = similarity(a_sound, b_sound)
            if close >= SPOKEN_SOUND_ONLY:
                return "close"  # 받아 적기가 틀린 것 ("동물을" ↔ "독물을" 0.88, "무협집" ↔ "무협지" 0.93)
            if close >= FRAGMENT_SIMILAR:
                return "similar"  # 말실수일 수도 ("남봉일" ↔ "남방의" 0.67)
        short, long = sorted((a_key, b_key), key=len)
        if len(short) >= 2 and long.startswith(short) and len(long) - len(short) <= 2:
            return "ending"  # 조사·말끝만 다름
        return None

    for first in range(starts):
        line = [s[j] for j in sequence]
        texts: list[list[str]] = []
        # 글자가 같은 낱말의 음절 수, 앞부분만 읽었거나 조사만 다르거나 발음이 아주 비슷한(0.8 이상) 낱말의 음절 수.
        # 발음이 조금 비슷한 낱말은 대본을 읽은 증거로 치지 않는다 (말실수 "남봉일" ↔ "남방의" 0.67) — 다른 증거가 있을 때만
        # 잘못 들은 것으로 보고 대본 글로 쓴다
        equal = weak = 0
        i, j = 0, first
        while i < len(heard) and j < len(line):
            a, b = heard[i], line[j]
            nxt = line[j + 1] if j + 1 < len(line) else None
            last = i == len(heard) - 1
            if last and len(a.key) < len(b.key) and b.key.startswith(a.key):
                texts.append([_script_prefix(b.text, len(a.key))])  # 앞부분만 읽고 끊음 ("비범" ↔ "비범하고")
                weak += a.syllables
                i += 1
            elif (last and nxt is not None and len(b.key) < len(a.key) < len(b.key + nxt.key)
                  and (b.key + nxt.key).startswith(a.key)):
                texts.append([b.text, _script_prefix(nxt.text, len(a.key) - len(b.key))])  # "독단백질…" ↔ "독 단백질은"
                weak += a.syllables
                i += 1
            elif (kind := same(a.key, a.sound, b.key, b.sound)):
                texts.append([b.text])
                equal += b.syllables if kind == "equal" else 0
                weak += min(a.syllables, b.syllables) if kind in ("ending", "close") else 0
                i, j = i + 1, j + 1
            elif i + 1 < len(heard) and (kind := same(a.key + heard[i + 1].key, a.sound + heard[i + 1].sound,
                                                      b.key, b.sound)):
                texts.extend([[b.text], []])  # 받아 적은 두 낱말 = 대본 한 낱말
                equal += b.syllables if kind == "equal" else 0
                weak += b.syllables if kind in ("ending", "close") else 0
                i, j = i + 2, j + 1
            elif nxt is not None and (kind := same(a.key, a.sound, b.key + nxt.key, b.sound + nxt.sound)):
                texts.append([b.text, nxt.text])  # 받아 적은 한 낱말 = 대본 두 낱말
                both = b.syllables + nxt.syllables
                equal += both if kind == "equal" else 0
                weak += min(a.syllables, both) if kind in ("ending", "close") else 0
                i, j = i + 1, j + 2
            else:
                break
        if i < len(heard):
            continue
        line_start = first == 0 or s[sequence[first]].sentence != s[sequence[first - 1]].sentence
        heard_syllables = equal + weak
        if ((line_start and (heard_syllables >= 4 or (fresh and heard_syllables >= 2)))
                or (follow is not None and sequence[first] == follow and heard_syllables >= 1)
                or (j - first >= 2 and equal >= FRAGMENT_SYLLABLES) or (whole and equal >= 3)):
            return texts, sequence[first]
    return None


def _fragment_segment(heard: list[_Unit], texts: list[list[str]], joiner: str) -> Segment:
    """받아 적은 낱말마다의 시간으로 대본 글 낱말들을 놓는다 (한 낱말에 대본 낱말이 둘이면 음절 수로 나눔)"""
    words: list[Word] = []
    for unit, parts in zip(heard, texts):
        if not parts:  # 앞 낱말과 함께 대본 한 낱말 — 시간만 늘린다
            words[-1] = Word(words[-1].text, words[-1].start, unit.end)
            continue
        weights = [max(1, spoken_units(p)) for p in parts]
        at = unit.start
        for part, weight in zip(parts, weights):
            end = at + (unit.end - unit.start) * weight / sum(weights)
            words.append(Word(part, at, end))
            at = end
    return Segment(words[0].start, words[-1].end, joiner.join(w.text for w in words), words)


def _segment_of(original: Segment, words: list[Word], joiner: str) -> Segment:
    return Segment(words[0].start, words[-1].end, joiner.join(w.text for w in words), list(words), original.vad,
                   original.relisten, dict(original.confidence))
