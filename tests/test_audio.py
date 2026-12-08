"""
tests/test_audio.py - Voice transcription service and audio endpoints.

Ported from Backend_Legal_QA tests/test_audio.py: IIT Madras Indic ASR with Whisper fallback,
POST /api/audio/transcribe and POST /api/conversations/{id}/audio.
"""

from __future__ import annotations

import io
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from app import app, set_app_llm
from src.llm import FakeLLM
from src.schemas import AffectReading, CasePatch, GapAnalysis, Intent, UnderstandOutput
from src.voice_service import VoiceService


def _whisper_mock(text: str) -> AsyncMock:
    mock_openai = AsyncMock()
    mock_transcription = MagicMock()
    mock_transcription.text = text
    mock_openai.audio.transcriptions.create.return_value = mock_transcription
    return mock_openai


# ---------------------------------------------------------------------------
# VoiceService
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
class TestVoiceService:
    """Test IIT Madras Indic ASR and Whisper integration."""

    async def test_transcribe_with_iitm_success(self):
        service = VoiceService()
        fake_audio = b"RIFF....WAVEfmt...."

        mock_resp = MagicMock()
        mock_resp.json.return_value = {"body": "నా యజమాని నన్ను తొలగించారు"}
        mock_resp.raise_for_status = MagicMock()

        with patch("httpx.AsyncClient.post", new_callable=AsyncMock) as mock_post:
            mock_post.return_value = mock_resp
            text = await service.transcribe_with_iitm(fake_audio, "test.wav", language="te")
            assert text == "నా యజమాని నన్ను తొలగించారు"
            assert mock_post.called
            assert mock_post.call_args.kwargs["data"] == {"language": "telugu"}

    async def test_transcribe_audio_uses_iitm_first_for_indic_language(self):
        mock_openai = _whisper_mock("should not be used")
        service = VoiceService(openai_client=mock_openai)

        with patch.object(service, "transcribe_with_iitm", new_callable=AsyncMock) as mock_iitm:
            mock_iitm.return_value = "నాకు 2 నెలల జీతం ఇవ్వలేదు"
            res = await service.transcribe_audio(b"RIFF....WAVE", filename="test.wav", language="te")

        assert res == {
            "text": "నాకు 2 నెలల జీతం ఇవ్వలేదు",
            "language": "te",
            "language_name": "Telugu",
            "provider": "iitm",
        }
        assert not mock_openai.audio.transcriptions.create.called

    async def test_transcribe_audio_falls_back_to_whisper(self):
        mock_openai = _whisper_mock("मेरे नियोक्ता ने मुझे निकाल दिया")
        service = VoiceService(openai_client=mock_openai)

        # Mock IITM failing
        with patch.object(service, "transcribe_with_iitm", side_effect=Exception("IITM down")):
            res = await service.transcribe_audio(
                b"RIFF....WAVE",
                filename="test.wav",
                language="hi",
                preferred_provider="iitm",
            )
            assert res["text"] == "मेरे नियोक्ता ने मुझे निकाल दिया"
            assert res["language"] == "hi"
            assert res["provider"] == "whisper"

    async def test_transcribe_audio_auto_detection_with_perso_arabic_urdu_hindi(self):
        mock_openai = _whisper_mock("مجھے اپری نوکری سے نکال دیا گیا ہے")
        service = VoiceService(openai_client=mock_openai)

        res = await service.transcribe_audio(b"RIFF....WAVE", filename="test.wav", language="auto")
        assert res["text"] == "مجھے اپری نوکری سے نکال دیا گیا ہے"
        assert res["language"] == "hi"
        assert res["provider"] == "whisper"

        # Verify language was None for Whisper auto-detection
        call_kwargs = mock_openai.audio.transcriptions.create.call_args.kwargs
        assert "language" not in call_kwargs

    async def test_transcribe_audio_auto_detection_with_devanagari_hindi(self):
        mock_openai = _whisper_mock("मुझे अपनी नौकरी से निकाल दिया गया है")
        service = VoiceService(openai_client=mock_openai)

        res = await service.transcribe_audio(b"RIFF....WAVE", filename="test.wav", language=None)
        assert res["text"] == "मुझे अपनी नौकरी से निकाल दिया गया है"
        assert res["language"] == "hi"
        assert res["provider"] == "whisper"

    @pytest.mark.parametrize("language", ["auto", None])
    async def test_auto_detection_labels_english_speech_as_english(self, language):
        """Regression: English speech in auto mode was labelled Hindi, switching the chat to Hindi."""
        mock_openai = _whisper_mock("Hi, I was fired from my job.")
        service = VoiceService(openai_client=mock_openai)

        res = await service.transcribe_audio(b"RIFF....WAVE", filename="voice.webm", language=language)
        assert res["text"] == "Hi, I was fired from my job."
        assert res["language"] == "en"
        assert res["language_name"] == "English"
        assert res["provider"] == "whisper"

    async def test_auto_detection_still_spots_romanised_hindi(self):
        mock_openai = _whisper_mock("Mujhe naukri se nikal diya")
        service = VoiceService(openai_client=mock_openai)

        res = await service.transcribe_audio(b"RIFF....WAVE", filename="voice.webm", language="auto")
        assert res["language"] == "hi"

    async def test_transcribe_audio_telugu_whisper_fallback_omits_unsupported_language(self):
        mock_openai = _whisper_mock("నా యజమాని నన్ను తొలగించారు")
        service = VoiceService(openai_client=mock_openai)

        with patch.object(service, "transcribe_with_iitm", side_effect=Exception("IITM 404")):
            res = await service.transcribe_audio(
                b"RIFF....WAVE",
                filename="test.wav",
                language="te",
                preferred_provider="iitm",
            )
            assert res["text"] == "నా యజమాని నన్ను తొలగించారు"
            assert res["language"] == "te"
            assert res["provider"] == "whisper"

            # Verify that language="te" was NOT passed to Whisper API to avoid 400 error
            call_kwargs = mock_openai.audio.transcriptions.create.call_args.kwargs
            assert "language" not in call_kwargs

    async def test_transcribe_audio_raises_when_all_providers_fail(self):
        service = VoiceService()  # No Whisper key in tests (mock LLM key)

        with patch.object(service, "transcribe_with_iitm", side_effect=Exception("IITM down")):
            with pytest.raises(RuntimeError, match="All ASR providers failed"):
                await service.transcribe_audio(b"RIFF....WAVE", filename="test.wav", language="te")

    async def test_mock_llm_key_is_not_used_for_whisper(self):
        assert VoiceService()._get_openai_client() is None


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@pytest.fixture
def fake_llm():
    fake = FakeLLM(responses={
        "extractor": UnderstandOutput(intent=Intent.provides_info, language="Telugu", patch=CasePatch()),
        "affect": AffectReading(distress=1, language="Telugu"),
        "gap_analyzer": GapAnalysis(gaps=[], blocking_for_service=False),
        "talker": "మీ యజమాని ఏ నగరంలో ఉన్నారు?",
    })
    set_app_llm(fake)
    yield fake
    set_app_llm(None)


TRANSCRIBED = {
    "text": "నా యజమాని నన్ను తొలగించారు",
    "language": "te",
    "language_name": "Telugu",
    "provider": "iitm",
}


@pytest.mark.parametrize("path", ["/api/audio/transcribe", "/audio/transcribe"])
def test_transcribe_endpoint(path):
    client = TestClient(app)
    with patch("src.compat_routes.voice_service.transcribe_audio", new_callable=AsyncMock) as mock_transcribe:
        mock_transcribe.return_value = {
            "text": "నాకు 2 నెలల జీతం ఇవ్వలేదు",
            "language": "te",
            "language_name": "Telugu",
            "provider": "iitm",
        }
        response = client.post(
            path,
            files={"file": ("speech.wav", io.BytesIO(b"fake audio data"), "audio/wav")},
            data={"language": "te", "provider": "iitm"},
        )

    assert response.status_code == 200
    data = response.json()
    assert data["text"] == "నాకు 2 నెలల జీతం ఇవ్వలేదు"
    assert data["language"] == "te"
    assert data["provider"] == "iitm"
    assert mock_transcribe.call_args.kwargs["language"] == "te"
    assert mock_transcribe.call_args.kwargs["preferred_provider"] == "iitm"


def test_transcribe_endpoint_defaults_to_iitm_provider():
    client = TestClient(app)
    with patch("src.compat_routes.voice_service.transcribe_audio", new_callable=AsyncMock) as mock_transcribe:
        mock_transcribe.return_value = TRANSCRIBED
        client.post("/api/audio/transcribe", files={"file": ("speech.webm", io.BytesIO(b"x"), "audio/webm")})
    assert mock_transcribe.call_args.kwargs["preferred_provider"] == "iitm"
    assert mock_transcribe.call_args.kwargs["language"] is None


def test_transcribe_endpoint_rejects_empty_file():
    client = TestClient(app)
    response = client.post("/api/audio/transcribe", files={"file": ("empty.wav", io.BytesIO(b""), "audio/wav")})
    assert response.status_code == 400


def test_transcribe_endpoint_returns_500_when_transcription_fails():
    client = TestClient(app)
    with patch(
        "src.compat_routes.voice_service.transcribe_audio",
        new_callable=AsyncMock,
        side_effect=RuntimeError("All ASR providers failed"),
    ):
        response = client.post("/api/audio/transcribe", files={"file": ("a.wav", io.BytesIO(b"x"), "audio/wav")})
    assert response.status_code == 500
    assert "Speech transcription failed" in response.json()["detail"]


def test_audio_conversation_turn_endpoint(fake_llm):
    client = TestClient(app)

    # 1. Create a conversation
    create_resp = client.post("/api/conversations", json={"mode": "actionable", "language": "te"})
    assert create_resp.status_code == 200
    conv_id = create_resp.json()["conversation_id"]

    # 2. Send a voice message
    with patch("src.compat_routes.voice_service.transcribe_audio", new_callable=AsyncMock) as mock_transcribe:
        mock_transcribe.return_value = TRANSCRIBED
        response = client.post(
            f"/api/conversations/{conv_id}/audio",
            files={"file": ("voice.wav", io.BytesIO(b"fake voice audio"), "audio/wav")},
            data={"language": "te"},
        )

    assert response.status_code == 200
    data = response.json()
    assert data["transcription"] == "నా యజమాని నన్ను తొలగించారు"
    assert data["transcription_provider"] == "iitm"
    assert data["language"] == "te"
    assert data["conversation_id"] == conv_id
    assert data["type"] == "follow_up"
    assert data["message"] == "మీ యజమాని ఏ నగరంలో ఉన్నారు?"

    # The transcribed text went through the normal intake pipeline
    extractor_calls = [c for c in fake_llm.call_history if c["prompt_name"] == "extractor"]
    assert "నా యజమాని నన్ను తొలగించారు" in extractor_calls[-1]["system"]

    # The transcribed message is stored in the conversation like a typed one
    conv = client.get(f"/api/conversations/{conv_id}").json()
    assert "నా యజమాని నన్ను తొలగించారు" in str(conv)


def test_audio_conversation_turn_unknown_conversation_returns_404():
    client = TestClient(app)
    response = client.post(
        "/api/conversations/does-not-exist/audio",
        files={"file": ("voice.wav", io.BytesIO(b"x"), "audio/wav")},
    )
    assert response.status_code == 404
