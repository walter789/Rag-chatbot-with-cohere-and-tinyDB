"""
Tests for src/language.py
"""

from unittest.mock import patch

from src.language import detect_language, get_language_name


# ---------------------------------------------------------------------------
# detect_language
# ---------------------------------------------------------------------------

def test_detect_english():
    with patch("langdetect.detect", return_value="en"):
        assert detect_language("What books are about space exploration?") == "en"


def test_detect_french():
    with patch("langdetect.detect", return_value="fr"):
        assert detect_language("Quels livres parlent de l'espace?") == "fr"


def test_detect_short_text_defaults_to_english():
    # Texts under 10 chars skip detection and return "en"
    assert detect_language("Hi") == "en"
    assert detect_language("") == "en"


def test_detect_defaults_to_english_on_error():
    with patch("langdetect.detect", side_effect=Exception("detection failed")):
        assert detect_language("Some longer text that would normally be detected") == "en"


# ---------------------------------------------------------------------------
# get_language_name
# ---------------------------------------------------------------------------

def test_known_languages():
    assert get_language_name("en") == "English"
    assert get_language_name("fr") == "French"
    assert get_language_name("de") == "German"
    assert get_language_name("ja") == "Japanese"
    assert get_language_name("ar") == "Arabic"


def test_unknown_language_falls_back_to_english():
    assert get_language_name("xx") == "English"
    assert get_language_name("") == "English"
