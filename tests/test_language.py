"""
tests/test_language.py - The bot replies in the language the person is writing in.

Verifies:
- pick_reply_language follows the detected language of each message.
- Short Latin-script messages ("ok", "yes", numbers) keep the conversation's language.
- Short messages in a non-Latin script still switch the language.
- End to end: the talker is told to reply in the person's language, the language is stored on the
  case file, it survives a neutral "ok", and it follows the person when they switch.
- The default "English" on a new case file does not override the detected language.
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


def test_follows_detected_language():
    assert pick_reply_language("என் வீட்டு உரிமையாளர் டெபாசிட் தரவில்லை", "Tamil", "English") == "Tamil"


def test_switches_when_person_switches_language():
    assert pick_reply_language("Actually can we continue in English please", "English", "Tamil") == "English"


def test_neutral_message_keeps_conversation_language():
    assert pick_reply_language("ok", "English", "Tamil") == "Tamil"


def test_short_non_latin_message_switches_language():
    assert pick_reply_language("சரி", "Tamil", "English") == "Tamil"


def test_first_message_uses_detection_even_if_short():
    assert pick_reply_language("Vanakkam", "Tamil", None) == "Tamil"


def test_no_detection_falls_back_to_previous_then_english():
    assert pick_reply_language("hello there friend", None, "Bengali") == "Bengali"
    assert pick_reply_language("hello there friend", "", None) == "English"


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
    talker_calls = [c for c in fake.call_history if c["prompt_name"] == "talker"]
    assert talker_calls, "talker was not called"
    return talker_calls[-1]["system"]


@pytest.mark.asyncio
async def test_pipeline_replies_in_detected_language_and_stores_it():
    fake = _fake("Tamil")
    session = await create_session()
    sid = session["_id"]

    await handle_turn(
        session=session,
        user_message="என் வீட்டு உரிமையாளர் என் டெபாசிட்டை திருப்பித் தரவில்லை",
        llm=fake,
    )

    assert "Reply language: Tamil" in _last_talker_system(fake)
    stored = await get_session(sid)
    assert stored["case_file"]["hard_core"]["language"] == "Tamil"


@pytest.mark.asyncio
async def test_pipeline_keeps_language_on_ok_and_follows_a_switch():
    fake = _fake("Tamil")
    session = await create_session()
    sid = session["_id"]

    await handle_turn(session=session, user_message="என் வீட்டு உரிமையாளர் டெபாசிட் தரவில்லை", llm=fake)

    # "ok" is detected as English, but carries no real language signal: stay in Tamil
    _set_language(fake, "English")
    session = await get_session(sid)
    await handle_turn(session=session, user_message="ok", llm=fake)
    assert "Reply language: Tamil" in _last_talker_system(fake)

    # A real switch to English is followed
    session = await get_session(sid)
    await handle_turn(session=session, user_message="Can we continue in English please, it is easier for me", llm=fake)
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
