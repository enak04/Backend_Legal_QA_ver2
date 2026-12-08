"""
Reply-language selection.

The bot replies in the language the person is writing in. The language is re-detected on every
message (by the extractor and affect LLM steps), so if the person switches language the bot
switches with them. Very short Latin-script messages ("ok", "yes", "thanks", "12000") carry
little language signal, so for those the language of the conversation so far is kept: a
Tamil conversation does not flip to English because the person typed "ok".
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
        # Any non-Latin script (Devanagari, Tamil, Bengali, ...) is a strong signal, however short
        return False
    return len(words) <= _NEUTRAL_MAX_WORDS


def pick_reply_language(
    message: str,
    detected: str | None,
    previous: str | None,
) -> str:
    """
    Chooses the language for this turn's reply.

    Args:
        message: The text the person typed this turn (without any attached document text).
        detected: The language detected for this message, if any.
        previous: The language the conversation was in before this message, if known.
    """
    detected = (detected or "").strip()
    previous = (previous or "").strip()

    if not detected:
        return previous or DEFAULT_LANGUAGE
    if previous and is_language_neutral(message):
        return previous
    return detected
