"""
Reply-language selection.

The bot replies in the first language the person really writes in, and keeps that language for
the rest of the conversation. It changes language only when the person explicitly asks for it
(for example "please reply in English" or "Telugu lo cheppandi"); the extractor LLM reports such
a request as UnderstandOutput.requested_language.

Very short Latin-script messages ("hi", "ok", "12000") carry little language signal, so they do
not lock the language: the conversation's language is fixed by the first message that does.
"""

import re

DEFAULT_LANGUAGE = "English"

# Latin-script messages with this many words or fewer are treated as language-neutral
_NEUTRAL_MAX_WORDS = 2

_WORD_RE = re.compile(r"[^\W\d_]+", re.UNICODE)


def is_language_neutral(message: str) -> bool:
    """True when a message is too short or plain to say which language the person is using."""
    text = (message or "").strip()
    words = _WORD_RE.findall(text)
    if not words:
        # Only numbers, punctuation or emoji
        return True
    if not text.isascii():
        # Any non-Latin script (Devanagari, Telugu, Tamil, ...) is a strong signal, however short
        return False
    return len(words) <= _NEUTRAL_MAX_WORDS


def pick_reply_language(
    message: str,
    detected: str | None,
    previous: str | None,
    locked: bool,
    requested: str | None = None,
) -> tuple[str, bool]:
    """
    Chooses the language for this turn's reply.

    Args:
        message: The text the person typed this turn (without any attached document text).
        detected: The language detected for this message, if any.
        previous: The conversation's language before this message, if known.
        locked: Whether the conversation's language has already been fixed.
        requested: A language the person explicitly asked the bot to use in this message, if any.

    Returns:
        (reply_language, locked) for this turn.
    """
    detected = (detected or "").strip()
    previous = (previous or "").strip()
    requested = (requested or "").strip()

    # An explicit request always wins, and becomes the new conversation language
    if requested:
        return requested, True

    # Once fixed, the language only changes on request
    if locked and previous:
        return previous, True

    # Not fixed yet: the first message with a clear language fixes it
    if not detected:
        return previous or DEFAULT_LANGUAGE, False
    if is_language_neutral(message):
        return previous or detected, False
    return detected, True


# ---------------------------------------------------------------------------
# Speech-to-text language codes (used by src/voice_service.py)
#
# Ported unchanged from Backend_Legal_QA services/language.py so voice messages are
# transcribed and labelled exactly as they are there.
# ---------------------------------------------------------------------------

# Supported ISO-639-1 language codes mapped to human names
SUPPORTED_LANGUAGES: dict[str, str] = {
    "te": "Telugu",
    "hi": "Hindi",
    "ta": "Tamil",
    "kn": "Kannada",
    "mr": "Marathi",
    "bn": "Bengali",
    "gu": "Gujarati",
    "ml": "Malayalam",
    "pa": "Punjabi",
    "or": "Odia",
    "en": "English",
}

# Regex ranges for Indian native scripts
_SCRIPT_PATTERNS: list[tuple[re.Pattern, str]] = [
    (re.compile(r"[ఀ-౿]"), "te"),  # Telugu
    (re.compile(r"[஀-௿]"), "ta"),  # Tamil
    (re.compile(r"[ಀ-೿]"), "kn"),  # Kannada
    (re.compile(r"[ঀ-৿]"), "bn"),  # Bengali
    (re.compile(r"[઀-૿]"), "gu"),  # Gujarati
    (re.compile(r"[ഀ-ൿ]"), "ml"),  # Malayalam
    (re.compile(r"[਀-੿]"), "pa"),  # Gurmukhi / Punjabi
    (re.compile(r"[଀-୿]"), "or"),  # Odia
    (re.compile(r"[ऀ-ॿ]"), "hi"),  # Devanagari (Hindi / Marathi)
    (re.compile(r"[؀-ۿݐ-ݿ]"), "hi"),  # Perso-Arabic (Urdu/Hindi)
]

# Common Latin-script transliterated Indic tokens
_TELUGLISH_TOKENS = {
    "nenu", "naa", "naaku", "chesanu", "chesaru", "ivvaledhu", "ledhu",
    "jeetham", "cheyali", "meeru", "undhi", "unnaru", "teliyadhu", "daggara",
    "pani", "manishi", "raavadam", "emiti", "evaru", "ippudu",
}

_HINGLISH_TOKENS = {
    "mera", "meri", "mere", "mujhe", "kya", "nahin", "nahi", "diya", "kiye",
    "karein", "karna", "hoga", "raha", "rahe", "chahiye", "paisa", "paise",
    "nokri", "naukri", "kaam", "saal", "mahine", "aap", "hum",
}

_TAMGLISH_TOKENS = {
    "naan", "enakku", "pannanum", "pannanga", "sambalam", "theriyathu",
    "irukku", "illa", "illai", "kudukkala", "velai", "solranga",
}


def detect_language(text: str, default: str = "en") -> str:
    """
    Detect the primary language of the input text, as an ISO code.

    1. Checks for Indic Unicode script characters first (highest confidence).
    2. Checks for transliterated Indic tokens in Latin script.
    3. Falls back to default (English).
    """
    if not text or not text.strip():
        return default

    cleaned = text.strip()

    # 1. Check Unicode script ranges
    for pattern, lang_code in _SCRIPT_PATTERNS:
        # If there are at least 2 script characters or significant presence
        matches = pattern.findall(cleaned)
        if len(matches) >= 2 or (len(cleaned) <= 10 and len(matches) >= 1):
            return lang_code

    # 2. Check transliterated tokens in Latin script
    words = set(re.findall(r"\b[a-zA-Z]+\b", cleaned.lower()))
    if not words:
        return default

    telugu_overlap = words & _TELUGLISH_TOKENS
    if len(telugu_overlap) >= 2 or (len(words) <= 5 and len(telugu_overlap) >= 1):
        return "te"

    hinglish_overlap = words & _HINGLISH_TOKENS
    if len(hinglish_overlap) >= 2 or (len(words) <= 5 and len(hinglish_overlap) >= 1):
        return "hi"

    tamglish_overlap = words & _TAMGLISH_TOKENS
    if len(tamglish_overlap) >= 2 or (len(words) <= 5 and len(tamglish_overlap) >= 1):
        return "ta"

    return default


def normalize_language_code(code: str | None, default: str = "en") -> str:
    """Normalize input language code or return default."""
    if not code or code.strip().lower() in ("auto", "none", ""):
        return default
    c = code.strip().lower()
    return c if c in SUPPORTED_LANGUAGES else default


def get_language_name(code: str) -> str:
    """Get human-readable language name from ISO code."""
    return SUPPORTED_LANGUAGES.get(code, "English")


def is_indic_language(code: str) -> bool:
    """Check if the language is an Indian regional language."""
    return code in SUPPORTED_LANGUAGES and code != "en"
