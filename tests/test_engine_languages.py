"""언어 목록 (engine/languages.py)."""

import subprocess

import pytest

from clipcaption.engine import envs, languages


def test_hundred_whisper_languages_with_names():
    assert len(languages.LANGUAGES) == 100
    for code, (korean, english) in languages.LANGUAGES.items():
        assert code == code.lower() and 2 <= len(code) <= 3
        assert korean and english


def test_names_and_auto():
    assert languages.language_name("ko") == "한국어"
    assert languages.language_name("ko", "en") == "Korean"
    assert languages.language_name(None) == "자동 감지"
    assert languages.language_name("yue") == "광둥어"


def test_supported():
    assert languages.is_supported("ko") and languages.is_supported("haw")
    assert not languages.is_supported("xx") and not languages.is_supported(None)


def test_word_alignment_languages():
    assert languages.has_word_alignment("ko") and languages.has_word_alignment("ja") and languages.has_word_alignment("en")
    assert not languages.has_word_alignment("th") and not languages.has_word_alignment("yue")
    assert languages.ALIGN_LANGUAGES <= set(languages.LANGUAGES)


def test_choices_start_with_common_languages():
    choices = languages.language_choices()
    assert [code for code, _ in choices[:4]] == ["ko", "en", "ja", "zh"]
    assert len(choices) == 100 and len({c for c, _ in choices}) == 100
    rest = [name for _, name in choices[4:]]
    assert rest == sorted(rest)


@pytest.mark.skipif(not envs.WHISPERX.is_installed(), reason="WhisperX 환경이 설치되지 않음")
def test_lists_match_installed_engine():
    """엔진 환경의 faster-whisper·WhisperX 와 목록이 같은가 (버전을 올리면 여기서 알 수 있다)"""
    code = (
        "from faster_whisper.tokenizer import _LANGUAGE_CODES as L;"
        "from whisperx.alignment import DEFAULT_ALIGN_MODELS_HF as H, DEFAULT_ALIGN_MODELS_TORCH as T;"
        "print(','.join(sorted(L))); print(','.join(sorted(set(H) | set(T))))"
    )
    out = subprocess.run([str(envs.WHISPERX.python), "-I", "-c", code], capture_output=True, text=True, check=True)
    whisper_codes, align_codes = out.stdout.strip().splitlines()[-2:]
    assert set(whisper_codes.split(",")) == set(languages.LANGUAGES)
    assert set(align_codes.split(",")) == languages.ALIGN_LANGUAGES
