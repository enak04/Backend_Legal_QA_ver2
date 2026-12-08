"""
src/voice.py - Speech-to-text for voice messages.

Providers, in order:
1. OpenAI Whisper (whisper-1): used when PROVIDER=openai with a real LLM_API_KEY. This is the
   reliable path: it handles English, Hindi and the other Indian languages, and detects the
   language itself when none is given.
2. IIT Madras Indic ASR (https://asr.iitm.ac.in/asr/v1/recognize/): no key needed. Kept only as
   a fallback: as of December 2026 that URL answers 404, so do not rely on it alone.
"""

from __future__ import annotations

import logging
from typing import Any

import httpx

from src.config import get_settings

logger = logging.getLogger(__name__)

IITM_ASR_URL = "https://asr.iitm.ac.in/asr/v1/recognize/"
WHISPER_URL = "https://api.openai.com/v1/audio/transcriptions"
ASR_TIMEOUT_SECONDS = 60.0

# ISO 639-1 code -> language name expected by the IIT Madras ASR form field
IITM_LANGUAGES: dict[str, str] = {
    "en": "english",
    "hi": "hindi",
    "te": "telugu",
    "ta": "tamil",
    "kn": "kannada",
    "mr": "marathi",
    "bn": "bengali",
    "gu": "gujarati",
    "ml": "malayalam",
    "or": "odia",
    "pa": "punjabi",
}


class TranscriptionError(Exception):
    """Raised when no provider could turn the audio into text."""


def _normalise_language(language: str | None) -> str | None:
    """Returns a lowercase two-letter code such as 'hi', or None for auto-detect."""
    if not language:
        return None
    code = language.strip().lower().replace("_", "-").split("-")[0]
    return None if code in ("", "auto", "none") else code


def whisper_available() -> bool:
    """Whisper needs a real OpenAI key; the LLM key doubles as one when PROVIDER=openai."""
    settings = get_settings()
    key = settings.llm_api_key
    return settings.provider == "openai" and bool(key) and not key.startswith("mock_")


async def transcribe_with_iitm(audio: bytes, filename: str, language: str) -> str:
    """Sends the audio to IIT Madras ASR. Raises on HTTP errors or an empty result."""
    async with httpx.AsyncClient(timeout=ASR_TIMEOUT_SECONDS) as client:
        resp = await client.post(
            IITM_ASR_URL,
            data={"language": IITM_LANGUAGES[language]},
            files={"audio": (filename, audio, "audio/wav")},
        )
        resp.raise_for_status()
        body = resp.json()
    if isinstance(body, dict):
        text = body.get("body") or body.get("text") or body.get("transcription") or ""
    else:
        text = body if isinstance(body, str) else ""
    text = str(text).strip()
    if not text or text == "null":
        raise TranscriptionError(f"IIT Madras ASR returned no text: {str(body)[:200]}")
    return text


async def transcribe_with_whisper(audio: bytes, filename: str, content_type: str, language: str | None) -> str:
    """Sends the audio to OpenAI Whisper; retries without the language hint if it is rejected."""
    key = get_settings().llm_api_key
    async with httpx.AsyncClient(timeout=ASR_TIMEOUT_SECONDS) as client:
        for lang in ([language, None] if language else [None]):
            resp = await client.post(
                WHISPER_URL,
                headers={"Authorization": f"Bearer {key}"},
                files={"file": (filename, audio, content_type)},
                data={"model": "whisper-1", **({"language": lang} if lang else {})},
            )
            if resp.status_code == 400 and lang:
                logger.warning("Whisper rejected language '%s'; retrying with auto-detect.", lang)
                continue
            resp.raise_for_status()
            text = str(resp.json().get("text", "")).strip()
            if not text:
                raise TranscriptionError("Whisper returned no text.")
            return text
    raise TranscriptionError("Whisper could not transcribe the audio.")


async def transcribe(
    audio: bytes,
    filename: str | None = None,
    content_type: str | None = None,
    language: str | None = None,
) -> dict[str, Any]:
    """
    Transcribes audio with the best available provider.
    Returns {"text", "language", "provider"}; raises TranscriptionError if every provider fails.
    """
    if not audio:
        raise TranscriptionError("The audio file is empty.")

    filename = filename or "audio.wav"
    content_type = content_type or "application/octet-stream"
    lang = _normalise_language(language)

    # IIT Madras needs a language; for auto-detect, assume Hindi
    iitm_lang = lang if lang in IITM_LANGUAGES else ("hi" if lang is None else None)

    attempts: list[str] = []
    if whisper_available():
        attempts.append("whisper")
    else:
        logger.warning("Whisper is not configured (needs PROVIDER=openai and a real LLM_API_KEY); "
                       "voice input depends on IIT Madras ASR alone.")
    if iitm_lang:
        attempts.append("iitm")

    if not attempts:
        raise TranscriptionError(
            "No speech-to-text provider is available for this language. "
            "Set PROVIDER=openai with a real LLM_API_KEY to enable Whisper."
        )

    errors: list[str] = []
    for name in attempts:
        try:
            if name == "iitm":
                text = await transcribe_with_iitm(audio, filename, iitm_lang)  # type: ignore[arg-type]
                return {"text": text, "language": iitm_lang, "provider": name}
            text = await transcribe_with_whisper(audio, filename, content_type, lang)
            return {"text": text, "language": lang or "en", "provider": name}
        except Exception as exc:  # network errors, HTTP errors, empty results
            logger.warning("Transcription via %s failed: %s", name, exc)
            errors.append(f"{name}: {exc}")

    raise TranscriptionError("Could not transcribe the audio. " + "; ".join(errors))
