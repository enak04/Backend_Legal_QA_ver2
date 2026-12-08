"""
tests/test_voice.py - Tests for voice input: provider selection in src/voice.py and the
audio endpoints the Flutter app calls (POST /api/conversations/{id}/audio, /api/audio/transcribe).
No network calls: the provider functions are monkeypatched.
"""

import pytest
from fastapi.testclient import TestClient

from app import app, set_app_llm
from src import voice
from src.llm import FakeLLM
from src.schemas import AffectReading, CasePatch, GapAnalysis, Intent, UnderstandOutput


@pytest.fixture(autouse=True)
def setup_fake_llm():
    fake = FakeLLM(responses={
        "extractor": UnderstandOutput(
            intent=Intent.provides_info, language="English", patch=CasePatch(), change_summary="",
        ),
        "affect": AffectReading(
            distress=1, anger=0, confusion=0, shame=0, urgency=1, language="English", style_note="Calm.",
        ),
        "gap_analyzer": GapAnalysis(gaps=[], blocking_for_service=False),
        "talker": "Thanks. Which city is the flat in?",
    })
    set_app_llm(fake)
    yield fake
    set_app_llm(None)


@pytest.fixture
def calls(monkeypatch):
    """Records provider calls; IITM succeeds and Whisper is unavailable unless a test says otherwise."""
    log: list[tuple[str, str | None]] = []

    async def fake_iitm(audio, filename, language):
        log.append(("iitm", language))
        return "my landlord wants to evict me"

    async def fake_whisper(audio, filename, content_type, language):
        log.append(("whisper", language))
        return "whisper text"

    monkeypatch.setattr(voice, "transcribe_with_iitm", fake_iitm)
    monkeypatch.setattr(voice, "transcribe_with_whisper", fake_whisper)
    monkeypatch.setattr(voice, "whisper_available", lambda: False)
    return log


# ── Provider selection ───────────────────────────────────────────────

@pytest.mark.asyncio
async def test_iitm_used_without_openai_key(calls):
    result = await voice.transcribe(b"audio", language="hi")
    assert result == {"text": "my landlord wants to evict me", "language": "hi", "provider": "iitm"}
    assert calls == [("iitm", "hi")]


@pytest.mark.asyncio
async def test_locale_codes_are_normalised(calls):
    await voice.transcribe(b"audio", language="en-IN")
    assert calls == [("iitm", "en")]


@pytest.mark.asyncio
async def test_whisper_first_when_configured(calls, monkeypatch):
    monkeypatch.setattr(voice, "whisper_available", lambda: True)
    result = await voice.transcribe(b"audio", language="ta")
    assert result["provider"] == "whisper"
    assert calls == [("whisper", "ta")]


@pytest.mark.asyncio
async def test_falls_back_to_iitm_when_whisper_fails(calls, monkeypatch):
    async def failing_whisper(audio, filename, content_type, language):
        calls.append(("whisper", language))
        raise RuntimeError("OpenAI down")

    monkeypatch.setattr(voice, "transcribe_with_whisper", failing_whisper)
    monkeypatch.setattr(voice, "whisper_available", lambda: True)
    result = await voice.transcribe(b"audio", language="ta")
    assert result["provider"] == "iitm"
    assert calls == [("whisper", "ta"), ("iitm", "ta")]


@pytest.mark.asyncio
async def test_auto_language_prefers_whisper(calls, monkeypatch):
    monkeypatch.setattr(voice, "whisper_available", lambda: True)
    result = await voice.transcribe(b"audio", language="auto")
    assert result["provider"] == "whisper"
    assert calls == [("whisper", None)]


@pytest.mark.asyncio
async def test_errors_when_every_provider_fails(calls, monkeypatch):
    async def failing_iitm(audio, filename, language):
        raise RuntimeError("IITM down")

    monkeypatch.setattr(voice, "transcribe_with_iitm", failing_iitm)
    with pytest.raises(voice.TranscriptionError, match="IITM down"):
        await voice.transcribe(b"audio", language="hi")


@pytest.mark.asyncio
async def test_unsupported_language_without_whisper_errors(calls):
    with pytest.raises(voice.TranscriptionError, match="No speech-to-text provider"):
        await voice.transcribe(b"audio", language="fr")


# ── Endpoints ────────────────────────────────────────────────────────

def _new_conversation(client: TestClient) -> str:
    return client.post("/api/conversations", json={"mode": "actionable", "language": "en"}).json()["conversation_id"]


def test_conversation_audio_endpoint_runs_a_turn(calls):
    client = TestClient(app)
    cid = _new_conversation(client)

    res = client.post(
        f"/api/conversations/{cid}/audio",
        files={"file": ("legal_voice.m4a", b"fake-audio", "audio/mp4")},
        data={"language": "hi", "provider": "iitm"},
    )
    assert res.status_code == 200, res.text
    data = res.json()
    assert data["transcription"] == "my landlord wants to evict me"
    assert data["transcription_provider"] == "iitm"
    assert data["type"] == "follow_up"
    assert data["message"]

    # The transcript is stored as the user's message in the conversation
    messages = client.get(f"/api/conversations/{cid}").json()["messages"]
    assert any(m["role"] == "user" and m["content"] == "my landlord wants to evict me" for m in messages)


def test_conversation_audio_endpoint_unknown_conversation(calls):
    res = TestClient(app).post(
        "/api/conversations/does-not-exist/audio",
        files={"file": ("a.m4a", b"fake-audio", "audio/mp4")},
    )
    assert res.status_code == 404


def test_conversation_audio_endpoint_rejects_empty_file(calls):
    client = TestClient(app)
    cid = _new_conversation(client)
    res = client.post(f"/api/conversations/{cid}/audio", files={"file": ("a.m4a", b"", "audio/mp4")})
    assert res.status_code == 400


def test_transcription_failure_is_reported_not_silent(calls, monkeypatch):
    async def failing_iitm(audio, filename, language):
        raise RuntimeError("IITM down")

    monkeypatch.setattr(voice, "transcribe_with_iitm", failing_iitm)
    res = TestClient(app).post(
        "/api/audio/transcribe",
        files={"file": ("a.m4a", b"fake-audio", "audio/mp4")},
        data={"language": "hi"},
    )
    assert res.status_code == 502
    assert "IITM down" in res.json()["detail"]


def test_transcribe_endpoint_returns_text(calls):
    res = TestClient(app).post(
        "/api/audio/transcribe",
        files={"file": ("a.m4a", b"fake-audio", "audio/mp4")},
        data={"language": "en"},
    )
    assert res.status_code == 200
    assert res.json() == {"text": "my landlord wants to evict me", "language": "en", "provider": "iitm"}
