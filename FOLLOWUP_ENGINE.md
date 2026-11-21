# Follow-up question engine (prototype)

This folder is a copy of `Backend_Legal_QA_ver2` (commit d96e0bc) with one new module, and it does not change the v2 repo. The module chooses the intake follow-up questions from the base model's reasoning chain and from similar past cases, instead of the generic gap checklist.

## How a turn works

1. **Probe.** At the start of the turn, `/predict` is called on the base model with the user's own words (`mode`, `domain: auto`). It runs in parallel with understand/affect.
   - The base model's **RL reasoning chain** (the laws it reaches) and its domain are kept.
   - The probe runs on the first message. After that it runs only once 2+ new facts have come in, and at most `FOLLOWUP_MAX_PROBES` times per session.
2. **Evidence:**
   - **Laws.** Each chain node's description comes from the base model's `nodes.csv`, plus the linked procedure nodes, which carry concrete conditions such as "5 years of continuous service" or "Form I within 30 days". If the base model is unreachable, the law descriptions are keyword-searched instead.
   - **Similar cases.** A BM25 keyword search runs over the domain's past client questions (`retrieval_database.csv`), along with the advocates' answers.
3. **Candidates.** One FAST-tier call (`prompts/followup_gaps.txt`) lists the missing facts. Each fact cites the evidence ids (`L`, `C`, `A`) that point to it and says what it would change: remedy, forum, deadline, applicable law or amount. Facts that are already in the case notes, or were already asked, are excluded.
4. **Score (in code).** Each candidate gets its impact plus its support across sources plus a mode weight. A "high" rating is kept only for grounded facts that change something. Readable mode keeps one high gap at most.
5. **Stop.** v2's readiness rule is unchanged: the intake moves on when no high-impact gap remains, or when the turn limit is reached.

If anything fails (base model down, LLM error), the engine falls back to v2's original gap analyzer.

## Files

| File | What |
|---|---|
| `src/followup_engine.py` | The engine: probe, BM25, evidence, candidates, scoring |
| `prompts/followup_gaps.txt` | Candidate prompt |
| `data/followup/{labour,criminal,family}.json` | Read-only data pack built from the base model's files |
| `tools/build_followup_data.py` | Rebuilds the data pack: `python tools/build_followup_data.py ../Base_Legal_QA` (needs pandas) |
| `tests/test_followup_engine.py` | Engine tests |

Small wiring changes:
- `src/gaps.py`: uses the engine, with fallback, then the existing post-processing.
- `src/pipeline.py`: starts the probe early and passes the mode to the service.
- `src/service_client.py` and `src/schemas.py`: send `mode` and `domain`, and keep `retrieved_cases` and the domain.
- `src/config.py`: new settings.
- `tests/conftest.py`: the original tests run with the engine off.

## Settings

| Variable | Default | Meaning |
|---|---|---|
| `FOLLOWUP_ENGINE` | `graph` | `graph` uses this engine; `off` uses the original v2 gap analyzer |
| `FOLLOWUP_PROBE_TIMEOUT` | `60` | Seconds to wait for the base model probe |
| `FOLLOWUP_MAX_PROBES` | `3` | Maximum probes per conversation |

The probe uses `SERVICE_URL`, and it is skipped when `USE_MOCK_SERVICE=true`.

## Run locally

```
python -m venv .venv && .venv\Scripts\pip install -r requirements.txt
.venv\Scripts\python -m uvicorn app:app --port 8100      # needs .env (see .env.example + settings above)
set PROVIDER=fake && .venv\Scripts\python -m pytest -q tests
```
