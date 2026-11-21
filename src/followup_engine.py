"""
src/followup_engine.py - Graph- and case-grounded follow-up question selection.

Idea (adapted from D3LM, Wu et al., ACL Findings 2024): ask for the facts that
similar past cases and the applicable law depend on, which this user has not
given yet, ranked by how much they would change the advice; stop when nothing
high-impact is left.

Per turn:
  A. PROBE   - the base model's /predict (unchanged) returns the RL reasoning chain:
               the laws it reaches for this question. Started at the beginning of
               the turn so it runs in parallel with understand/affect.
  B. EVIDENCE
       1. laws: each chain node's description from the base model's nodes.csv,
          plus the procedure nodes linked to it (conditions such as
          "5 years of continuous service", "Form I within 30 days");
       2. similar cases: keyword (BM25) search over the domain's past client
          questions, with what the advocates' answers depended on.
  C. CANDIDATES - one FAST-tier LLM call reads the case notes + evidence and lists
               missing facts, each tagged with the sources that raised it and what
               it would change (remedy / forum / deadline / applicable law / amount).
               Facts already in the notes or already asked are excluded.
  D. SCORE   - in code: impact + support across sources + a per-mode weight.
               "high" is kept only for supported facts that change something.
  E. STOP    - unchanged readiness rule (src/readiness.py): ready when no
               high-impact gap remains, or at the turn limit.

Any failure (base model down, LLM error) falls back to the original gap analyzer.
"""

from __future__ import annotations

import asyncio
import json
import math
import re
import time
from collections import Counter
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import httpx
from pydantic import BaseModel, Field, field_validator

from src.case_ops import render_case_summary
from src.config import get_settings
from src.llm import LLM, BaseLLM
from src.prompts import load_prompt, render
from src.schemas import CaseFile, Gap, GapAnalysis, Status

DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "followup"
DOMAINS = ("labour", "criminal", "family")

# ---------------------------------------------------------------------------
# Keyword search (BM25) over past client questions
# ---------------------------------------------------------------------------

_STOP = set("""
a about above after again against all am an and any are as at be because been before being below between both but by
can could did do does doing down during each few for from further had has have having he her here hers herself him
himself his how i if in into is it its itself just me more most my myself no nor not now of off on once only or other
our ours out over own same she should so some such than that the their theirs them themselves then there these they
this those through to too under until up very was we were what when where which while who whom why will with would you
your yours yourself sir madam please help want know tell need also get got one two since still even like dear hi hello
regarding kindly thanks thank sir/madam pls plz mam
""".split())
_TOKEN = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if len(t) > 2 and t not in _STOP]


class BM25:
    """Small in-memory BM25 index (k1=1.5, b=0.75)."""

    def __init__(self, docs: list[list[str]], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.tf = [Counter(d) for d in docs]
        self.len = [len(d) for d in docs]
        self.avg = sum(self.len) / max(len(docs), 1)
        df = Counter(t for d in docs for t in set(d))
        n = len(docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def search(self, query: list[str], k: int = 5) -> list[tuple[int, float]]:
        q = [t for t in set(query) if t in self.idf]
        if not q:
            return []
        scores = []
        for i, tf in enumerate(self.tf):
            s = 0.0
            norm = self.k1 * (1 - self.b + self.b * self.len[i] / self.avg)
            for t in q:
                f = tf.get(t)
                if f:
                    s += self.idf[t] * f * (self.k1 + 1) / (f + norm)
            if s > 0:
                scores.append((i, s))
        scores.sort(key=lambda x: x[1], reverse=True)
        return scores[:k]


@dataclass
class DataPack:
    domain: str
    nodes: dict[str, str]
    proc_links: dict[str, list[str]]
    cases: list[dict]
    index: BM25                      # over past client questions
    node_ids: list[str] = field(default_factory=list)
    node_index: BM25 | None = None   # over law/procedure descriptions (fallback when no chain)


@lru_cache(maxsize=None)
def load_pack(domain: str) -> DataPack | None:
    """Loads a domain's data pack once per process and builds its BM25 index."""
    path = DATA_DIR / f"{domain}.json"
    if not path.is_file():
        return None
    raw = json.loads(path.read_text(encoding="utf-8"))
    cases = raw["cases"]
    node_ids = [n for n, d in raw["nodes"].items() if d != n.replace("_", " ")]  # skip bare labels
    return DataPack(
        domain=domain,
        nodes=raw["nodes"],
        proc_links=raw.get("proc_links", {}),
        cases=cases,
        index=BM25([tokenize(c["q"]) for c in cases]),
        node_ids=node_ids,
        node_index=BM25([tokenize(raw["nodes"][n]) for n in node_ids]),
    )


def guess_domain(text: str) -> str:
    """Fallback domain detection when the base model is unavailable: best BM25 match."""
    q = tokenize(text)
    best, best_score = "labour", 0.0
    for d in DOMAINS:
        pack = load_pack(d)
        if not pack:
            continue
        hits = pack.index.search(q, k=5)
        score = sum(s for _, s in hits)
        if score > best_score:
            best, best_score = d, score
    return best


# ---------------------------------------------------------------------------
# A. Probe: the base model's reasoning chain
# ---------------------------------------------------------------------------

@dataclass
class Probe:
    ok: bool
    chain: list[str] = field(default_factory=list)
    domain: str | None = None
    seconds: float = 0.0
    error: str = ""


_DOMAIN_ALIASES = {"labour": "labour", "employment_labour": "labour", "employment": "labour",
                   "criminal": "criminal", "family": "family"}

_probe_tasks: dict[str, asyncio.Task] = {}


def _state(session: dict) -> dict:
    return session.setdefault("followup_state", {})


def _active_fact_count(session: dict) -> int:
    case = session.get("case_file") or {}
    return sum(1 for f in case.get("facts", []) if f.get("status", "active") == "active")


def enabled() -> bool:
    return get_settings().followup_engine == "graph"


async def call_base_model(text: str, mode: str) -> Probe:
    """POSTs the user's text to the base model's /predict and keeps the reasoning chain."""
    settings = get_settings()
    if settings.use_mock_service:
        return Probe(ok=False, error="mock service")
    t0 = time.time()
    try:
        async with httpx.AsyncClient(timeout=httpx.Timeout(settings.followup_probe_timeout, connect=10.0)) as c:
            r = await c.post(
                f"{settings.service_url.rstrip('/')}/predict",
                json={"question": text[:2000], "mode": mode, "domain": "auto"},
                headers={"Authorization": f"Bearer {settings.service_api_key}"},
            )
            r.raise_for_status()
            data = r.json()
        dom = str(data.get("domain_used") or data.get("domain") or "").strip().lower()
        return Probe(
            ok=True,
            chain=[str(n) for n in data.get("reasoning_chain", [])],
            domain=_DOMAIN_ALIASES.get(dom),
            seconds=round(time.time() - t0, 1),
        )
    except Exception as e:  # base model down / timeout: engine continues with keyword search only
        return Probe(ok=False, seconds=round(time.time() - t0, 1), error=repr(e)[:200])


def start_probe(session: dict, user_message: str, allow_probe: bool = True) -> None:
    """
    Called at the start of a turn. Records the user's own words and, when useful,
    starts a background probe of the base model so it overlaps understand/affect.
    Probes on the first message, then again only after 2+ new facts (max N per session).
    """
    if not enabled():
        return
    st = _state(session)
    words = user_message.strip()
    if words and not words.startswith("[Uploaded Document"):
        st["user_text"] = (st.get("user_text", "") + "\n" + words).strip()[-3000:]

    probes = st.get("probes", 0)
    last = st.get("probe") or {}
    need = (
        probes == 0
        or not last.get("ok")
        or _active_fact_count(session) - st.get("facts_at_probe", 0) >= 2
    )
    if (not allow_probe or not need or probes >= get_settings().followup_max_probes
            or not st.get("user_text")):
        return
    st["probes"] = probes + 1
    st["facts_at_probe"] = _active_fact_count(session)
    mode = session.get("mode", "actionable")
    _probe_tasks[session["_id"]] = asyncio.create_task(call_base_model(st["user_text"], mode))


async def get_probe(session: dict) -> Probe:
    """Returns this turn's probe (awaiting it if still running) or the last stored one."""
    st = _state(session)
    task = _probe_tasks.pop(session.get("_id"), None)
    if task is not None:
        probe = await task
        st["probe"] = {"ok": probe.ok, "chain": probe.chain, "domain": probe.domain,
                       "seconds": probe.seconds, "error": probe.error}
        return probe
    last = st.get("probe") or {}
    return Probe(ok=bool(last.get("ok")), chain=last.get("chain", []), domain=last.get("domain"))


# ---------------------------------------------------------------------------
# B. Evidence
# ---------------------------------------------------------------------------

def gather_evidence(domain: str, text: str, chain: list[str], max_laws: int = 10, max_cases: int = 4) -> dict:
    pack = load_pack(domain)
    if pack is None:
        return {"laws": [], "cases": []}

    law_ids: list[str] = []
    keyword_laws: list[str] = []
    if pack.node_index is not None:
        # Keyword-matched law descriptions complement the RL chain (and replace it when the
        # base model is unavailable), so a chain that drifts off-topic cannot hide the obvious law.
        keyword_laws = [pack.node_ids[i] for i, _ in pack.node_index.search(tokenize(text), k=6 if not chain else 3)]
    for node in [*chain, *keyword_laws]:
        for nid in [node, *pack.proc_links.get(node, [])]:
            if nid in pack.nodes and nid not in law_ids:
                law_ids.append(nid)
    # Most relevant first: word overlap with the user's own text (weighted by rarity), with a small
    # boost for procedure nodes, which carry the concrete conditions and steps.
    q_tokens = tokenize(text)
    user_set = set(q_tokens)
    bm25 = {}
    if pack.node_index is not None:
        bm25 = {pack.node_ids[i]: s for i, s in pack.node_index.search(q_tokens, k=len(pack.node_ids))}

    def relevance(nid: str) -> float:
        return bm25.get(nid, 0.0) + (1.5 if pack.nodes[nid].startswith("Procedure:") else 0.0)

    law_ids.sort(key=relevance, reverse=True)
    laws = [{"id": n, "text": pack.nodes[n]} for n in law_ids[:max_laws]]

    cases = []
    for i, _ in pack.index.search(q_tokens, k=max_cases + 3):
        case_set = set(tokenize(pack.cases[i]["q"]))
        # Skip near-duplicates of the user's own text: they add nothing new (and, in evaluation,
        # would leak the original unmasked question back into the prompt).
        if len(user_set) >= 6 and len(user_set & case_set) / len(user_set | case_set) >= 0.5:
            continue
        cases.append({"q": pack.cases[i]["q"][:600], "a": pack.cases[i]["a"][:400]})
        if len(cases) == max_cases:
            break
    return {"laws": laws, "cases": cases}


def render_evidence(ev: dict) -> tuple[str, str]:
    """Numbers every evidence item so the LLM can cite it: L = law, C = past client question, A = advocate answer."""
    laws = "\n".join(f"[L{i + 1}] ({l['id']}) {l['text']}" for i, l in enumerate(ev["laws"])) or "None found."
    cases = "\n\n".join(
        f"[C{i + 1}] Client asked: {c['q']}\n[A{i + 1}] Advocate answered: {c['a']}" for i, c in enumerate(ev["cases"])
    ) or "None found."
    return laws, cases


_PREFIX_SOURCE = {"L": "law", "C": "similar_case", "A": "advocate"}


def sources_from_evidence(cited: list[str], ev: dict) -> list[str]:
    """Maps cited ids (L2, C1, A3...) to source types, keeping only ids that exist."""
    limits = {"L": len(ev["laws"]), "C": len(ev["cases"]), "A": len(ev["cases"])}
    out: list[str] = []
    for ref in cited:
        m = re.fullmatch(r"\s*\[?([LCA])(\d+)\]?\s*", str(ref).upper())
        if m and 1 <= int(m.group(2)) <= limits[m.group(1)]:
            src = _PREFIX_SOURCE[m.group(1)]
            if src not in out:
                out.append(src)
    return out


# ---------------------------------------------------------------------------
# C/D. Candidates and scoring
# ---------------------------------------------------------------------------

class Candidate(BaseModel):
    topic: str
    question_hint: str
    why_it_matters: str
    example_answer: str = ""
    can_skip: bool = False
    impact: Literal["high", "medium", "low"] = "medium"
    changes: Literal["remedy", "forum", "deadline", "applicable_law", "amount", "none"] = "none"
    sources: list[Literal["law", "similar_case", "advocate"]] = Field(default_factory=list)
    evidence: list[str] = Field(default_factory=list)  # cited evidence ids, e.g. ["L1", "C2", "A2"]

    @field_validator("impact", "changes", mode="before")
    @classmethod
    def _lower(cls, v: Any) -> Any:
        return v.strip().lower() if isinstance(v, str) else v

    @field_validator("sources", mode="before")
    @classmethod
    def _sources(cls, v: Any) -> Any:
        allowed = {"law", "similar_case", "advocate"}
        if isinstance(v, list):
            return [s for s in (str(x).strip().lower() for x in v) if s in allowed]
        return []


class CandidateList(BaseModel):
    candidates: list[Candidate] = Field(default_factory=list)
    legal_area_guess: str | None = None


_IMPACT = {"high": 3.0, "medium": 2.0, "low": 1.0}
_MODE_BONUS = {
    "actionable": {"remedy": 1.0, "forum": 1.0, "deadline": 1.0, "amount": 0.5, "applicable_law": 0.25},
    "informative": {"applicable_law": 1.0, "remedy": 0.5, "deadline": 0.5, "forum": 0.25, "amount": 0.25},
    "readable": {"remedy": 0.25, "deadline": 0.25},
}
_MODE_GUIDE = {
    "actionable": "The user wants concrete next steps. Prefer facts that change the remedy, the forum to approach, a deadline, or the amount claimable.",
    "informative": "The user wants to understand their legal position. Prefer facts that decide which law or provision applies.",
    "readable": "The user wants a short plain answer. Ask only for facts without which the answer would be wrong.",
}


def score(c: Candidate, mode: str) -> float:
    support = len(set(c.sources))
    s = _IMPACT[c.impact] + (0.75 * (support - 1) if support else -0.75)
    return s + _MODE_BONUS.get(mode, _MODE_BONUS["actionable"]).get(c.changes, 0.0)


def _topic_words(text: str) -> set[str]:
    return {t.rstrip("s") for t in tokenize(text)}


def is_repeat(topic: str, asked_topics: list[str], threshold: float = 0.5) -> bool:
    """True if a topic rewords one already asked (word overlap), e.g. 'Company gratuity policy terms'."""
    words = _topic_words(topic)
    if not words:
        return False
    for asked in asked_topics:
        other = _topic_words(asked)
        if other and len(words & other) / len(words | other) >= threshold:
            return True
    return False


def rank(
    cands: list[Candidate],
    mode: str,
    limit: int = 3,
    asked_topics: list[str] | None = None,
    budget_spent: bool = False,
) -> list[Candidate]:
    asked_topics = asked_topics or []
    out = []
    for c in cands:
        if is_repeat(c.topic, asked_topics):
            continue
        # "high" must be earned: grounded in at least one source and changing something.
        # Once the question budget is spent nothing stays "high", so the intake can move on.
        if c.impact == "high" and (not c.sources or c.changes == "none" or budget_spent):
            c = c.model_copy(update={"impact": "medium"})
        out.append(c)
    out.sort(key=lambda c: score(c, mode), reverse=True)
    if mode == "readable":
        seen_high = False
        for i, c in enumerate(out):
            if c.impact == "high":
                if seen_high:
                    out[i] = c.model_copy(update={"impact": "medium"})
                seen_high = True
    return out[:limit]


def _is_location_topic(topic: str) -> bool:
    t = topic.lower()
    return any(w in t for w in ("location", "jurisdiction", "city", "state"))


async def graph_gaps(session: dict, case: CaseFile, llm: BaseLLM | None = None) -> GapAnalysis:
    """Builds the GapAnalysis for this turn from the base model's chain and similar past cases."""
    client = llm or LLM()
    st = _state(session)
    mode = session.get("mode", "actionable")
    probe = await get_probe(session)

    text = st.get("user_text") or " ".join(f.text for f in case.facts if f.status == Status.active)
    domain = probe.domain if probe.ok and probe.domain in DOMAINS else guess_domain(text)
    ev = gather_evidence(domain, text, probe.chain if probe.ok else [])
    laws, cases = render_evidence(ev)

    asked = [t for t, n in session.get("asked_counts", {}).items() if n > 0]
    engine_asked = [t for t in asked if not _is_location_topic(t)]
    budget_spent = len(engine_asked) >= get_settings().followup_max_questions
    if budget_spent:
        # Question budget used up: suggest nothing more, so the intake moves on to the summary and the
        # final answer instead of asking ever-smaller details (seen as endless "thanks" loops in testing).
        st["last"] = {"domain": domain, "probe_ok": probe.ok, "chain": probe.chain, "laws": [], "cases": [],
                      "candidates": [], "picked": [], "budget_spent": True}
        return GapAnalysis(gaps=[], legal_area_guess=case.hard_core.legal_area_guess)

    template, _ = load_prompt("followup_gaps")
    system = render(
        template,
        jurisdiction=case.hard_core.jurisdiction or "Unknown",
        mode=mode,
        mode_guide=_MODE_GUIDE.get(mode, _MODE_GUIDE["actionable"]),
        case_summary=render_case_summary(case),
        already_asked="\n".join(f"- {t}" for t in asked) or "None so far",
        laws=laws,
        cases=cases,
    )
    result = await client.json(
        prompt_name="followup_gaps",
        system=system,
        messages=[],
        schema=CandidateList,
        tier="fast",
        session_id=session.get("_id"),
    )
    for c in result.candidates:
        c.sources = sources_from_evidence(c.evidence, ev) or c.sources
    ranked = rank(result.candidates, mode, asked_topics=asked, budget_spent=budget_spent)

    st["last"] = {
        "domain": domain,
        "probe_ok": probe.ok,
        "chain": probe.chain,
        "laws": [l["id"] for l in ev["laws"]],
        "cases": [c["q"][:120] for c in ev["cases"]],
        "candidates": [
            {"topic": c.topic, "impact": c.impact, "changes": c.changes, "evidence": c.evidence,
             "sources": c.sources,
             "score": round(score(c, mode), 2)}
            for c in result.candidates
        ],
        "picked": [c.topic for c in ranked],
        "budget_spent": budget_spent,
    }
    return GapAnalysis(
        gaps=[
            Gap(topic=c.topic, question_hint=c.question_hint, why_it_matters=c.why_it_matters,
                impact=c.impact, example_answer=c.example_answer, can_skip=c.can_skip)
            for c in ranked
        ],
        legal_area_guess=result.legal_area_guess or case.hard_core.legal_area_guess,
    )
