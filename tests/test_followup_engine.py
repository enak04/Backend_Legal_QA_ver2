"""
tests/test_followup_engine.py - Tests for the graph/case-grounded follow-up engine.

Uses the real data pack (data/followup/*.json) for retrieval tests and a FakeLLM
plus a stubbed base-model probe for the end-to-end gap selection.
"""

import asyncio
import dataclasses

import pytest

from src import followup_engine as fe
from src import gaps as gaps_mod
from src.config import get_settings
from src.llm import FakeLLM
from src.schemas import CaseFile, Fact, HardCore


@pytest.fixture
def engine_on(monkeypatch):
    """Turns the engine on with a real (non-mock) service setting, without touching other tests."""
    s = dataclasses.replace(get_settings(), followup_engine="graph", use_mock_service=False, followup_max_probes=3)
    monkeypatch.setattr(fe, "get_settings", lambda: s)
    fe._probe_tasks.clear()
    return s


def make_case(facts: list[str], jurisdiction: str | None = "Pune, Maharashtra") -> CaseFile:
    return CaseFile(
        hard_core=HardCore(jurisdiction=jurisdiction, user_goal="Get legal help"),
        facts=[Fact(id=f"f{i}", text=t) for i, t in enumerate(facts)],
    )


# ---------------------------------------------------------------- retrieval

def test_bm25_finds_relevant_past_cases():
    pack = fe.load_pack("labour")
    hits = pack.index.search(fe.tokenize("employer has not paid my salary for three months"), k=3)
    assert hits, "expected some matches"
    texts = " ".join(pack.cases[i]["q"].lower() for i, _ in hits)
    assert "salary" in texts


@pytest.mark.parametrize("text,domain", [
    ("Police are refusing to register my FIR for the theft of my bike", "criminal"),
    ("My husband is not paying maintenance for our child after we separated", "family"),
    ("I resigned after 4 years 8 months, is gratuity payable by my employer?", "labour"),
])
def test_guess_domain_without_base_model(text, domain):
    assert fe.guess_domain(text) == domain


def test_evidence_puts_procedure_conditions_first():
    ev = fe.gather_evidence("labour", "I resigned after 4 years 8 months. Am I eligible for gratuity? The company refuses to pay",
                            ["gratuity", "PGA_4"])
    ids = [l["id"] for l in ev["laws"]]
    assert ids[0] == "PROC_GRATUITY_CLAIM"          # linked procedure node with the conditions, ranked first
    assert "PGA_4" in ids
    assert "5 years" in ev["laws"][0]["text"]
    assert len(ev["cases"]) == 4


def test_evidence_ignores_unknown_nodes():
    ev = fe.gather_evidence("labour", "salary", ["NOT_A_NODE"])
    assert "NOT_A_NODE" not in [l["id"] for l in ev["laws"]]


def test_without_chain_laws_come_from_keyword_search():
    ev = fe.gather_evidence("labour", "gratuity not paid after resignation continuous service", [])
    assert ev["laws"], "fallback law search should find something"
    assert any("ratuity" in l["text"] for l in ev["laws"])


def test_cited_evidence_maps_to_sources_and_drops_invalid_ids():
    ev = {"laws": [{"id": "X", "text": "t"}], "cases": [{"q": "q", "a": "a"}, {"q": "q", "a": "a"}]}
    assert fe.sources_from_evidence(["L1", "[C2]", "a1", "C9", "L2", "Z1"], ev) == ["law", "similar_case", "advocate"]
    assert fe.sources_from_evidence([], ev) == []


# ---------------------------------------------------------------- scoring

def cand(topic, impact="medium", changes="none", sources=("law",)):
    return fe.Candidate(topic=topic, question_hint=topic, why_it_matters="x",
                        impact=impact, changes=changes, sources=list(sources))


def test_unsupported_or_unchanging_high_is_demoted():
    ranked = fe.rank([cand("a", "high", "remedy", ()), cand("b", "high", "none")], "actionable")
    assert all(c.impact == "medium" for c in ranked)


def test_support_and_mode_ordering():
    ranked = fe.rank([
        cand("law only", "high", "applicable_law", ["law"]),
        cand("all sources", "high", "remedy", ["law", "similar_case", "advocate"]),
        cand("low", "low", "none", ["advocate"]),
    ], "actionable")
    assert [c.topic for c in ranked][:2] == ["all sources", "law only"]
    # informative mode favours facts deciding the applicable law
    inf = fe.rank([cand("deadline", "medium", "deadline", ["law"]),
                   cand("which law", "medium", "applicable_law", ["law"])], "informative")
    assert inf[0].topic == "which law"


def test_readable_mode_keeps_one_high_gap():
    ranked = fe.rank([cand(f"t{i}", "high", "remedy", ["law", "advocate"]) for i in range(3)], "readable")
    assert sum(c.impact == "high" for c in ranked) == 1


def test_candidate_validation_drops_unknown_sources():
    c = fe.Candidate(topic="t", question_hint="q", why_it_matters="w", sources=["LAW", "web", "advocate"],
                     impact="HIGH", changes="Remedy")
    assert c.sources == ["law", "advocate"] and c.impact == "high" and c.changes == "remedy"


# ---------------------------------------------------------------- probing

def test_probe_on_first_message_then_only_after_new_facts(engine_on, monkeypatch):
    calls = []

    async def fake_base(text, mode):
        calls.append((text, mode))
        return fe.Probe(ok=True, chain=["PGA_4"], domain="labour")

    monkeypatch.setattr(fe, "call_base_model", fake_base)

    async def run():
        session = {"_id": "s1", "mode": "informative", "case_file": {"facts": []}}
        fe.start_probe(session, "Is gratuity payable after 4 years 8 months?")
        p1 = await fe.get_probe(session)
        fe.start_probe(session, "yes")                           # no new facts -> no probe
        await fe.get_probe(session)
        session["case_file"] = {"facts": [{"text": "a"}, {"text": "b"}]}
        fe.start_probe(session, "I worked as a driver, contract ended")  # 2 new facts -> re-probe
        await fe.get_probe(session)
        fe.start_probe(session, "ok", allow_probe=False)          # CONFIRMING state: never probe
        return session, p1

    session, p1 = asyncio.run(run())
    assert p1.ok and p1.chain == ["PGA_4"]
    assert len(calls) == 2 and calls[0][1] == "informative"
    assert "driver" in calls[1][0] and "gratuity" in calls[1][0]   # probe text accumulates the user's words
    assert session["followup_state"]["probes"] == 2


def test_probe_skipped_with_mock_service(monkeypatch):
    s = dataclasses.replace(get_settings(), followup_engine="graph", use_mock_service=True)
    monkeypatch.setattr(fe, "get_settings", lambda: s)
    probe = asyncio.run(fe.call_base_model("anything", "actionable"))
    assert not probe.ok


# ---------------------------------------------------------------- end to end

CANNED = {
    "candidates": [
        {"topic": "Length of service", "question_hint": "Exact years and months worked",
         "why_it_matters": "Gratuity needs 5 years of continuous service.", "impact": "high",
         "changes": "remedy", "sources": ["law", "similar_case", "advocate"], "can_skip": False},
        {"topic": "Hobbies", "question_hint": "What the user likes", "why_it_matters": "-",
         "impact": "high", "changes": "none", "sources": []},
        {"topic": "Reason for leaving", "question_hint": "Resigned, terminated or retired",
         "why_it_matters": "Exceptions to the 5-year rule depend on it.", "impact": "medium",
         "changes": "applicable_law", "sources": ["law"]},
    ],
    "legal_area_guess": "Employment - gratuity",
}


def test_graph_gaps_end_to_end(engine_on, monkeypatch):
    async def fake_base(text, mode):
        return fe.Probe(ok=True, chain=["gratuity", "PGA_4"], domain="labour")

    monkeypatch.setattr(fe, "call_base_model", fake_base)
    llm = FakeLLM(responses={"followup_gaps": CANNED})

    async def run():
        session = {"_id": "s2", "mode": "actionable", "case_file": {"facts": []}}
        fe.start_probe(session, "I resigned. Am I eligible for gratuity?")
        ga = await fe.graph_gaps(session, make_case(["User resigned from a private company"]), llm=llm)
        return session, ga

    session, ga = asyncio.run(run())
    assert ga.gaps[0].topic == "Length of service" and ga.gaps[0].impact == "high"
    hobby = next(g for g in ga.gaps if g.topic == "Hobbies")
    assert hobby.impact == "medium"                               # ungrounded "high" demoted
    prompt = llm.call_history[-1]["system"]
    assert "PROC_GRATUITY_CLAIM" in prompt and "[C1]" in prompt and "[A1]" in prompt  # evidence reached the LLM
    last = session["followup_state"]["last"]
    assert last["domain"] == "labour" and last["probe_ok"] and last["picked"][0] == "Length of service"


def test_find_gaps_falls_back_when_engine_fails(engine_on, monkeypatch):
    async def boom(*a, **k):
        raise RuntimeError("base model down")

    monkeypatch.setattr(gaps_mod.followup_engine, "graph_gaps", boom)
    monkeypatch.setattr(gaps_mod.followup_engine, "enabled", lambda: True)
    legacy = {"gaps": [{"topic": "Written contract", "question_hint": "q", "why_it_matters": "w", "impact": "high"}]}
    llm = FakeLLM(responses={"gap_analyzer": legacy})
    session = {"_id": "s3", "mode": "actionable"}
    ga = asyncio.run(gaps_mod.find_gaps(session, make_case(["fired without notice"]), llm=llm))
    assert ga.gaps[0].topic == "Written contract"
    assert "base model down" in session["followup_state"]["error"]


# ---------------------------------------------------------------- intake signals (v2's own fix)

def test_case_description_is_not_a_done_signal():
    """LAB-3 regression: 'done' inside a case description must not end the questions."""
    from src.pipeline import is_done_signal
    long_case = ("i have checked their gratuity policy, where it mentions that payment of gratuity "
                 "will be done as per payment of gratuity act")
    assert not is_done_signal(long_case, 2)
    assert is_done_signal("that's all", 2)


def test_reworded_topics_are_not_asked_again():
    asked = ["Company Gratuity Policy", "Location / Jurisdiction"]
    assert fe.is_repeat("Company's gratuity policy terms", asked)
    assert not fe.is_repeat("Length of service", asked)
    ranked = fe.rank([cand("Gratuity policy of company", "high", "remedy", ["law"]),
                      cand("Length of service", "high", "remedy", ["law"])], "actionable", asked_topics=asked)
    assert [c.topic for c in ranked] == ["Length of service"]


def test_question_budget_removes_high_impact():
    ranked = fe.rank([cand("Length of service", "high", "remedy", ["law", "advocate"])], "actionable",
                     budget_spent=True)
    assert ranked[0].impact == "medium"


def test_near_duplicate_of_user_text_is_not_returned_as_similar_case():
    pack = fe.load_pack("criminal")
    own = next(c["q"] for c in pack.cases if "156.3" in c["q"] and "SSP" in c["q"])
    ev = fe.gather_evidence("criminal", own, [])
    assert all(c["q"][:200] != own[:200] for c in ev["cases"])


def test_spent_budget_suggests_no_more_questions(engine_on, monkeypatch):
    """After followup_max_questions engine topics, the engine returns no gaps (and makes no LLM call)."""
    async def fake_base(text, mode):
        return fe.Probe(ok=True, chain=["PGA_4"], domain="labour")

    monkeypatch.setattr(fe, "call_base_model", fake_base)
    llm = FakeLLM(responses={"followup_gaps": CANNED})

    async def run():
        session = {"_id": "s9", "mode": "actionable", "case_file": {"facts": []},
                   "asked_counts": {"Location / Jurisdiction": 1, "A": 1, "B": 1, "C": 1, "D": 1}}
        fe.start_probe(session, "I resigned. Am I eligible for gratuity?")
        return session, await fe.graph_gaps(session, make_case(["User resigned"]), llm=llm)

    session, ga = asyncio.run(run())
    assert ga.gaps == []
    assert session["followup_state"]["last"]["budget_spent"] is True
    assert not llm.call_history
