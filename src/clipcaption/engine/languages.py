"""자막 언어 목록 (SPEC.md 4.1 '감지 언어 선택').

Whisper(large-v3)가 받아 적을 수 있는 100개 언어. 언어 코드 → (한국어 이름, 영어 이름).
- 목록은 엔진 환경의 faster-whisper 와 같다 (tests/test_engine_languages.py 가 엔진 환경이 있으면 비교한다).
- ALIGN_LANGUAGES: WhisperX 단어 정렬 모델이 있어 단어 시간을 정밀하게 맞출 수 있는 언어.
  나머지 언어는 Whisper 자체 단어 시간으로 만든다 (덜 정밀함 — SPEC.md 3장).
앱 화면(9단계)·Premiere 플러그인(11단계)의 언어 고르기 목록이 이것을 쓴다.
"""

from __future__ import annotations

# Whisper 의 언어 순서 그대로 (yue 는 large-v3 에서 추가됨)
LANGUAGES: dict[str, tuple[str, str]] = {
    "en": ("영어", "English"),
    "zh": ("중국어", "Chinese"),
    "de": ("독일어", "German"),
    "es": ("스페인어", "Spanish"),
    "ru": ("러시아어", "Russian"),
    "ko": ("한국어", "Korean"),
    "fr": ("프랑스어", "French"),
    "ja": ("일본어", "Japanese"),
    "pt": ("포르투갈어", "Portuguese"),
    "tr": ("튀르키예어", "Turkish"),
    "pl": ("폴란드어", "Polish"),
    "ca": ("카탈루냐어", "Catalan"),
    "nl": ("네덜란드어", "Dutch"),
    "ar": ("아랍어", "Arabic"),
    "sv": ("스웨덴어", "Swedish"),
    "it": ("이탈리아어", "Italian"),
    "id": ("인도네시아어", "Indonesian"),
    "hi": ("힌디어", "Hindi"),
    "fi": ("핀란드어", "Finnish"),
    "vi": ("베트남어", "Vietnamese"),
    "he": ("히브리어", "Hebrew"),
    "uk": ("우크라이나어", "Ukrainian"),
    "el": ("그리스어", "Greek"),
    "ms": ("말레이어", "Malay"),
    "cs": ("체코어", "Czech"),
    "ro": ("루마니아어", "Romanian"),
    "da": ("덴마크어", "Danish"),
    "hu": ("헝가리어", "Hungarian"),
    "ta": ("타밀어", "Tamil"),
    "no": ("노르웨이어", "Norwegian"),
    "th": ("태국어", "Thai"),
    "ur": ("우르두어", "Urdu"),
    "hr": ("크로아티아어", "Croatian"),
    "bg": ("불가리아어", "Bulgarian"),
    "lt": ("리투아니아어", "Lithuanian"),
    "la": ("라틴어", "Latin"),
    "mi": ("마오리어", "Maori"),
    "ml": ("말라얄람어", "Malayalam"),
    "cy": ("웨일스어", "Welsh"),
    "sk": ("슬로바키아어", "Slovak"),
    "te": ("텔루구어", "Telugu"),
    "fa": ("페르시아어", "Persian"),
    "lv": ("라트비아어", "Latvian"),
    "bn": ("벵골어", "Bengali"),
    "sr": ("세르비아어", "Serbian"),
    "az": ("아제르바이잔어", "Azerbaijani"),
    "sl": ("슬로베니아어", "Slovenian"),
    "kn": ("칸나다어", "Kannada"),
    "et": ("에스토니아어", "Estonian"),
    "mk": ("마케도니아어", "Macedonian"),
    "br": ("브르타뉴어", "Breton"),
    "eu": ("바스크어", "Basque"),
    "is": ("아이슬란드어", "Icelandic"),
    "hy": ("아르메니아어", "Armenian"),
    "ne": ("네팔어", "Nepali"),
    "mn": ("몽골어", "Mongolian"),
    "bs": ("보스니아어", "Bosnian"),
    "kk": ("카자흐어", "Kazakh"),
    "sq": ("알바니아어", "Albanian"),
    "sw": ("스와힐리어", "Swahili"),
    "gl": ("갈리시아어", "Galician"),
    "mr": ("마라티어", "Marathi"),
    "pa": ("펀자브어", "Punjabi"),
    "si": ("싱할라어", "Sinhala"),
    "km": ("크메르어", "Khmer"),
    "sn": ("쇼나어", "Shona"),
    "yo": ("요루바어", "Yoruba"),
    "so": ("소말리어", "Somali"),
    "af": ("아프리칸스어", "Afrikaans"),
    "oc": ("오크어", "Occitan"),
    "ka": ("조지아어", "Georgian"),
    "be": ("벨라루스어", "Belarusian"),
    "tg": ("타지크어", "Tajik"),
    "sd": ("신디어", "Sindhi"),
    "gu": ("구자라트어", "Gujarati"),
    "am": ("암하라어", "Amharic"),
    "yi": ("이디시어", "Yiddish"),
    "lo": ("라오어", "Lao"),
    "uz": ("우즈베크어", "Uzbek"),
    "fo": ("페로어", "Faroese"),
    "ht": ("아이티 크리올어", "Haitian Creole"),
    "ps": ("파슈토어", "Pashto"),
    "tk": ("투르크멘어", "Turkmen"),
    "nn": ("노르웨이어(뉘노르스크)", "Nynorsk"),
    "mt": ("몰타어", "Maltese"),
    "sa": ("산스크리트어", "Sanskrit"),
    "lb": ("룩셈부르크어", "Luxembourgish"),
    "my": ("미얀마어", "Myanmar"),
    "bo": ("티베트어", "Tibetan"),
    "tl": ("타갈로그어", "Tagalog"),
    "mg": ("말라가시어", "Malagasy"),
    "as": ("아삼어", "Assamese"),
    "tt": ("타타르어", "Tatar"),
    "haw": ("하와이어", "Hawaiian"),
    "ln": ("링갈라어", "Lingala"),
    "ha": ("하우사어", "Hausa"),
    "ba": ("바시키르어", "Bashkir"),
    "jw": ("자바어", "Javanese"),
    "su": ("순다어", "Sundanese"),
    "yue": ("광둥어", "Cantonese"),
}

# WhisperX 3.8.6 의 단어 정렬 모델이 있는 언어 (DEFAULT_ALIGN_MODELS_TORCH + DEFAULT_ALIGN_MODELS_HF)
ALIGN_LANGUAGES: frozenset[str] = frozenset({
    "ar", "ca", "cs", "da", "de", "el", "en", "es", "eu", "fa", "fi", "fr", "gl", "he", "hi", "hr", "hu",
    "id", "it", "ja", "ka", "ko", "lv", "ml", "nl", "nn", "no", "pl", "pt", "ro", "ru", "sk", "sl", "sv",
    "te", "tl", "tr", "uk", "ur", "vi", "zh",
})

# 목록 맨 위에 둘 자주 쓰는 언어
COMMON_LANGUAGES = ("ko", "en", "ja", "zh")


def is_supported(code: str | None) -> bool:
    return code in LANGUAGES


def language_name(code: str | None, ui_language: str = "ko") -> str:
    """언어 코드 → 화면에 보일 이름. None 이면 '자동 감지'."""
    if not code:
        return "자동 감지" if ui_language == "ko" else "Auto detect"
    korean, english = LANGUAGES.get(code, (code, code))
    return korean if ui_language == "ko" else english


def has_word_alignment(code: str | None) -> bool:
    """이 언어는 단어 시간을 정밀하게 맞출 수 있는가 (WhisperX 정렬 모델이 있는가)"""
    return code in ALIGN_LANGUAGES


def language_choices(ui_language: str = "ko") -> list[tuple[str, str]]:
    """언어 고르기 목록 [(코드, 이름), …]: 자주 쓰는 언어 먼저, 나머지는 이름 순"""
    rest = sorted((c for c in LANGUAGES if c not in COMMON_LANGUAGES), key=lambda c: language_name(c, ui_language))
    return [(code, language_name(code, ui_language)) for code in (*COMMON_LANGUAGES, *rest)]
