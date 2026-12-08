"""
src/english_query.py - Makes sure every query sent to the legal answer service is in English.

The service only understands English, whatever language the person is chatting in. The query
builders already aim for English (the rewriter prompt writes English, and the extractor keeps case
notes in English), but that relies on the model following instructions. This module is the code
check before every service call: if any part of the query still contains non-English text
(another script such as Telugu or Devanagari, or romanised Hindi/Telugu/Tamil), it is translated
with one extra LLM call. English queries pass through with no extra call.
"""

from __future__ import annotations

import json
import logging
import re

from pydantic import BaseModel, Field

from src.language import detect_language
from src.llm import BaseLLM
from src.prompts import load_prompt, render
from src.schemas import ServiceQuery, ServiceQueryFact

logger = logging.getLogger(__name__)

# Letters outside the Latin alphabets (Indic scripts, Arabic, CJK, Cyrillic, ...)
_NON_LATIN_LETTER_RE = re.compile(r"[^\W\d_a-zA-ZÀ-ɏ]", re.UNICODE)


class TranslatedQuery(BaseModel):
    """Output schema for the translate_query LLM step."""
    query_text: str = ""
    questions_to_answer: list[str] = Field(default_factory=list)
    facts: list[str] = Field(default_factory=list)
    user_goal: str | None = None


def is_english(text: str | None) -> bool:
    """True if the text contains no non-Latin script and no romanised Indic language."""
    if not text or not text.strip():
        return True
    if _NON_LATIN_LETTER_RE.search(text):
        return False
    return detect_language(text, default="en") == "en"


def non_english_fields(query: ServiceQuery) -> list[str]:
    """Names of the query fields that contain non-English text."""
    fields = []
    if not is_english(query.query_text):
        fields.append("query_text")
    if any(not is_english(q) for q in query.questions_to_answer):
        fields.append("questions_to_answer")
    if any(not is_english(f.text) for f in query.facts):
        fields.append("facts")
    if not is_english(query.user_goal):
        fields.append("user_goal")
    return fields


async def ensure_english_query(
    query: ServiceQuery,
    llm: BaseLLM,
    session_id: str | None = None,
) -> ServiceQuery:
    """
    Returns the query with all of its text in English, translating it if needed.

    If translation fails or comes back incomplete, the affected fields are left as they were (and a
    warning is logged) rather than sending an empty or broken query.
    """
    fields = non_english_fields(query)
    if not fields:
        return query

    payload = {
        "query_text": query.query_text,
        "questions_to_answer": query.questions_to_answer,
        "facts": [f.text for f in query.facts],
        "user_goal": query.user_goal,
    }
    template, _ = load_prompt("translate_query")
    system = render(template, query_json=json.dumps(payload, ensure_ascii=False, indent=2))

    try:
        translated = await llm.json(
            prompt_name="translate_query",
            system=system,
            messages=[],
            schema=TranslatedQuery,
            tier="fast",
            session_id=session_id,
        )
    except Exception as exc:
        logger.warning("Translating the service query to English failed (%s); sending it as is.", exc)
        return query

    updated = query.model_copy(deep=True)
    if translated.query_text.strip():
        updated.query_text = translated.query_text.strip()
    if len(translated.questions_to_answer) == len(query.questions_to_answer):
        updated.questions_to_answer = [q.strip() or orig for q, orig in zip(translated.questions_to_answer, query.questions_to_answer)]
    if len(translated.facts) == len(query.facts):
        updated.facts = [
            ServiceQueryFact(text=t.strip() or f.text, certainty=f.certainty)
            for t, f in zip(translated.facts, query.facts)
        ]
    if query.user_goal and translated.user_goal and translated.user_goal.strip():
        updated.user_goal = translated.user_goal.strip()

    still = non_english_fields(updated)
    if still:
        logger.warning("Service query still has non-English text after translation in: %s", ", ".join(still))
    return updated
