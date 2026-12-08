"""
tests/test_language.py - The bot keeps the first language the person writes in, and changes it
only when they explicitly ask.

Verifies:
- The first message with a clear language fixes (locks) the conversation's language.
- Short Latin-script messages ("hi", "ok", numbers) do not lock it.
- Once locked, messages in another language do not change it.
- An explicit request ("please reply in English") changes it, and the new language then sticks.
- End to end: the talker is told the right reply language, it is stored on the case file, and an
  extractor patch cannot override it.
"""

import pytest

from src.db import create_session, get_session
from src.language import is_language_neutral, pick_reply_language
from src.llm import FakeLLM
from src.pipeline import handle_turn
from src.schemas import AffectReading, CasePatch, Intent, UnderstandOutput


# ---------------------------------------------------------------------------
# Unit tests
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("message", ["ok", "yes", "Ok thanks", "12000", "15/03/2024", "👍", "", "  "])
def test_short_latin_or_symbol_messages_are_neutral(message):
    assert is_language_neutral(message) is True


@pytest.mark.parametrize("message", [
    "हाँ",  # Hindi "yes"
    "சரி",  # Tamil "okay"
    "হ্যাঁ",  # Bengali "yes"
    "My landlord is not returning my deposit",
])
def test_non_latin_or_longer_messages_are_not_neutral(message):
    assert is_language_neutral(message) is False


def test_first_clear_message_fixes_language():
    assert pick_reply_language("నా ఇంటి యజమాని డిపాజిట్ ఇవ్వడం లేదు", "Telugu", None, locked=False) == ("Telugu", True)


def test_locked_language_is_kept_when_person_writes_in_another_language():
    assert pick_reply_language("What happens next with my deposit?", "English", "Telugu", locked=True) == ("Telugu", True)


def test_explicit_request_changes_language():
    assert pick_reply_language(
        "Please reply in English from now on", "English", "Telugu", locked=True, requested="English"
    ) == ("English", True)


def test_request_wins_even_if_written_in_old_language():
    assert pick_reply_language(
        "ఇంగ్లీష్ లో చెప్పండి", "Telugu", "Telugu", locked=True, requested="English"
    ) == ("English", True)


def test_short_greeting_does_not_lock_language():
    # "hi" is detected as English but must not fix the language
    assert pick_reply_language("hi", "English", None, locked=False) == ("English", False)
    # The first real message then decides
    assert pick_reply_language("నా ఇంటి యజమాని డిపాజిట్ ఇవ్వడం లేదు", "Telugu", "English", locked=False) == ("Telugu", True)


def test_short_non_latin_message_locks_language():
    assert pick_reply_language("సరే", "Telugu", None, locked=False) == ("Telugu", True)


def test_no_detection_falls_back_to_previous_then_english():
    assert pick_reply_language("hello there friend", None, "Bengali", locked=False) == ("Bengali", False)
    assert pick_reply_language("hello there friend", "", None, locked=False) == ("English", False)


# ---------------------------------------------------------------------------
# Pipeline tests
# ---------------------------------------------------------------------------

def _fake(language: str) -> FakeLLM:
    return FakeLLM(responses={
        "extractor": UnderstandOutput(intent=Intent.provides_info, language=language, patch=CasePatch()),
        "affect": AffectReading(distress=1, language=language),
        "talker": "reply",
    })


def _set_language(fake: FakeLLM, language: str) -> None:
    fake.responses["extractor"] = UnderstandOutput(intent=Intent.provides_info, language=language, patch=CasePatch())
    fake.responses["affect"] = AffectReading(distress=1, language=language)


def _last_talker_system(fake: FakeLLM) -> str:
    """System prompt of the last reply-writing step (talker, recap or presenter)."""
    reply_calls = [c for c in fake.call_history if "Reply language:" in c["system"]]
    assert reply_calls, "no reply-writing step was called"
    return reply_calls[-1]["system"]


TELUGU = "నా ఇంటి యజమాని నా డిపాజిట్ తిరిగి ఇవ్వడం లేదు"


@pytest.mark.asyncio
async def test_pipeline_replies_in_first_language_and_stores_it():
    fake = _fake("Telugu")
    session = await create_session()
    sid = session["_id"]

    await handle_turn(session=session, user_message=TELUGU, llm=fake)

    assert "Reply language: Telugu" in _last_talker_system(fake)
    stored = await get_session(sid)
    assert stored["case_file"]["hard_core"]["language"] == "Telugu"
    assert stored["language_locked"] is True


@pytest.mark.asyncio
async def test_pipeline_ignores_one_english_message_but_follows_a_request():
    fake = _fake("Telugu")
    session = await create_session()
    sid = session["_id"]

    for _ in range(3):
        await handle_turn(session=session, user_message=TELUGU, llm=fake)
        session = await get_session(sid)

    # A full English sentence, but no request to switch: stay in Telugu
    _set_language(fake, "English")
    await handle_turn(session=session, user_message="What happens next with my deposit money?", llm=fake)
    assert "Reply language: Telugu" in _last_talker_system(fake)

    # An explicit request switches to English
    fake.responses["extractor"] = UnderstandOutput(
        intent=Intent.other, language="English", requested_language="English", patch=CasePatch()
    )
    session = await get_session(sid)
    await handle_turn(session=session, user_message="Please reply in English from now on", llm=fake)
    assert "Reply language: English" in _last_talker_system(fake)

    # ...and English then sticks, even when they write in Telugu again
    _set_language(fake, "Telugu")
    session = await get_session(sid)
    await handle_turn(session=session, user_message=TELUGU, llm=fake)
    assert "Reply language: English" in _last_talker_system(fake)
    stored = await get_session(sid)
    assert stored["case_file"]["hard_core"]["language"] == "English"


@pytest.mark.asyncio
async def test_extractor_patch_cannot_override_reply_language():
    fake = FakeLLM(responses={
        "extractor": UnderstandOutput(
            intent=Intent.provides_info,
            language="Bengali",
            patch=CasePatch(set_hard_core={"language": "English"}),
        ),
        "affect": AffectReading(distress=1, language="Bengali"),
        "talker": "reply",
    })
    session = await create_session()
    sid = session["_id"]

    await handle_turn(session=session, user_message="আমার বাড়িওয়ালা আমার জমা টাকা ফেরত দিচ্ছেন না", llm=fake)

    assert "Reply language: Bengali" in _last_talker_system(fake)
    stored = await get_session(sid)
    assert stored["case_file"]["hard_core"]["language"] == "Bengali"
