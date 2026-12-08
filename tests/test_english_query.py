"""
tests/test_english_query.py - Every query sent to the legal answer service is in English.

Verifies:
- is_english spots other scripts (Telugu, Devanagari, Urdu) and romanised Hindi/Telugu, and accepts
  plain or accented English with amounts and dates.
- English queries are passed through with no extra LLM call.
- Non-English queries are translated field by field, keeping fact certainty.
- A failed or empty translation never blanks the query.
- End to end: a Telugu mid-conversation question with Telugu case notes reaches the service in English.
"""

import pytest

from src.db import create_session
from src.english_query import TranslatedQuery, ensure_english_query, is_english, non_english_fields
from src.llm import FakeLLM
from src.pipeline import handle_turn
from src.schemas import (
    AffectReading,
    CasePatch,
    FaithfulnessReport,
    GapAnalysis,
    Intent,
    NewFact,
    ServiceQuery,
    ServiceQueryFact,
    UnderstandOutput,
)
from tests.test_conversational import CountingServiceClient

TELUGU_FACT = "నా యజమాని మూడు నెలలుగా జీతం ఇవ్వలేదు"


@pytest.mark.parametrize("text", [
    "My employer has not paid my salary for 3 months.",
    "Rent of ₹15,000 was due on 05/03/2026 in Hyderabad.",
    "The café owner, José, signed the agreement.",
    "",
    None,
])
def test_is_english_accepts_english(text):
    assert is_english(text) is True


@pytest.mark.parametrize("text", [
    TELUGU_FACT,
    "मेरे मालिक ने मुझे निकाल दिया",
    "مجھے نوکری سے نکال دیا گیا",
    "Mera malik mujhe paise nahi de raha",  # romanised Hindi
    "Naaku jeetham ivvaledhu",  # romanised Telugu
])
def test_is_english_rejects_other_languages(text):
    assert is_english(text) is False


def _query(**overrides) -> ServiceQuery:
    base = dict(
        kind="case",
        query_text="My employer has not paid my salary for 3 months.",
        questions_to_answer=["Can I recover my unpaid salary?"],
        facts=[ServiceQueryFact(text="Salary unpaid for 3 months", certainty="stated")],
        user_goal="Get unpaid salary",
        user_language="Telugu",
    )
    base.update(overrides)
    return ServiceQuery(**base)


@pytest.mark.asyncio
async def test_english_query_passes_through_without_llm_call():
    fake = FakeLLM()
    query = _query()
    result = await ensure_english_query(query, fake)
    assert result == query
    assert fake.call_history == []


@pytest.mark.asyncio
async def test_non_english_query_is_translated():
    fake = FakeLLM(responses={"translate_query": TranslatedQuery(
        query_text="My employer has not paid my salary for three months.",
        questions_to_answer=["Can I recover my unpaid salary?"],
        facts=["Salary unpaid for three months", "Employer is in Hyderabad"],
        user_goal="Get my salary",
    )})
    query = _query(
        query_text=TELUGU_FACT,
        questions_to_answer=["నా జీతం తిరిగి పొందగలనా?"],
        facts=[
            ServiceQueryFact(text=TELUGU_FACT, certainty="stated"),
            ServiceQueryFact(text="యజమాని హైదరాబాద్‌లో ఉన్నారు", certainty="uncertain"),
        ],
        user_goal="నా జీతం పొందాలి",
    )
    assert set(non_english_fields(query)) == {"query_text", "questions_to_answer", "facts", "user_goal"}

    result = await ensure_english_query(query, fake)

    assert non_english_fields(result) == []
    assert result.query_text == "My employer has not paid my salary for three months."
    assert result.questions_to_answer == ["Can I recover my unpaid salary?"]
    assert [f.text for f in result.facts] == ["Salary unpaid for three months", "Employer is in Hyderabad"]
    assert [f.certainty for f in result.facts] == ["stated", "uncertain"]
    assert result.user_goal == "Get my salary"
    assert result.user_language == "Telugu"  # still tells the service which language to expect back

    # The translator was given the Telugu text as data
    call = fake.call_history[-1]
    assert call["prompt_name"] == "translate_query"
    assert TELUGU_FACT in call["system"]


@pytest.mark.asyncio
async def test_empty_translation_never_blanks_the_query():
    fake = FakeLLM()  # No canned response: returns an empty TranslatedQuery
    query = _query(query_text=TELUGU_FACT)
    result = await ensure_english_query(query, fake)
    assert result.query_text == TELUGU_FACT
    assert result.facts == query.facts


@pytest.mark.asyncio
async def test_translation_failure_sends_original_query():
    class FailingLLM(FakeLLM):
        async def json(self, *args, **kwargs):
            raise RuntimeError("LLM down")

    query = _query(query_text=TELUGU_FACT)
    assert await ensure_english_query(query, FailingLLM()) == query


@pytest.mark.asyncio
async def test_quick_question_reaches_service_in_english():
    """A Telugu question in a conversation with Telugu case notes is sent to the service in English."""
    fake = FakeLLM(responses={
        "extractor": UnderstandOutput(
            intent=Intent.asks_legal_question,
            language="Telugu",
            question="నా యజమాని నా జీతం ఆపగలరా?",  # model ignored the "question in English" rule
            question_needs_case_facts=True,
            patch=CasePatch(
                set_hard_core={"jurisdiction": "Hyderabad"},
                add_facts=[NewFact(text=TELUGU_FACT, source="inferred", confidence=0.6)],
            ),
        ),
        "affect": AffectReading(distress=2, language="Telugu"),
        "gap_analyzer": GapAnalysis(gaps=[]),
        "translate_query": TranslatedQuery(
            query_text="Question: Can my employer withhold my salary?\n\nContext: Salary unpaid for three months.",
            questions_to_answer=["Can my employer withhold my salary?"],
        ),
        "presenter": "సాధారణంగా, లేదు.",
        "faithfulness": FaithfulnessReport(ok=True),
        "talker": "reply",
    })
    srv = CountingServiceClient()
    session = await create_session()

    await handle_turn(session, "నా యజమాని నా జీతం ఆపగలరా? " + TELUGU_FACT, llm=fake, service_client=srv)

    assert len(srv.queries) == 1
    sent = srv.queries[0]
    assert sent.kind == "quick_question"
    assert non_english_fields(sent) == []
    assert sent.questions_to_answer == ["Can my employer withhold my salary?"]
