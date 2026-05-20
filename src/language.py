"""
src/language.py
Language detection for multilingual query support.
"""

import logging

logger = logging.getLogger(__name__)

LANGUAGE_NAMES = {
    "en": "English", "fr": "French", "de": "German", "es": "Spanish",
    "it": "Italian", "pt": "Portuguese", "nl": "Dutch", "pl": "Polish",
    "ru": "Russian", "zh-cn": "Chinese", "zh-tw": "Chinese",
    "ja": "Japanese", "ko": "Korean", "ar": "Arabic", "tr": "Turkish",
    "sv": "Swedish", "da": "Danish", "fi": "Finnish", "no": "Norwegian",
    "cs": "Czech", "ro": "Romanian", "hu": "Hungarian",
}


def detect_language(text: str) -> str:
    """
    Returns ISO 639-1 language code for the given text.
    Defaults to 'en' for short or ambiguous input.
    """
    try:
        from langdetect import detect, DetectorFactory
        DetectorFactory.seed = 0  # reproducible across requests
        if not text or len(text.strip()) < 10:
            return "en"
        code = detect(text.strip())
        logger.debug(f"Detected language: {code}")
        return code
    except Exception as e:
        logger.warning(f"Language detection failed: {e}. Defaulting to 'en'.")
        return "en"


def get_language_name(code: str) -> str:
    """ISO 639-1 code → human-readable English name. Falls back to 'English'."""
    return LANGUAGE_NAMES.get(code, "English")
