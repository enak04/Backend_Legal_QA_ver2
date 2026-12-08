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
