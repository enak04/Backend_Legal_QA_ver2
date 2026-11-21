"""
Build the read-only data pack used by src/followup_engine.py.

Reads the base model's per-domain files (Base_Legal_QA/HKG+PC+RL/<domain>/actionable):
  - nodes.csv               -> short description per law / procedure / concept node
  - edges.csv               -> links from each node to its procedural ("how to claim") nodes
  - retrieval_database.csv  -> past client questions and advocate answers

Writes data/followup/<domain>.json. Run once (needs pandas):

    python tools/build_followup_data.py [path/to/Base_Legal_QA]
"""

import json
import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
BASE = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT.parent / "Base_Legal_QA"
OUT = ROOT / "data" / "followup"
DOMAINS = {"labour": "Employment_Labour", "criminal": "criminal", "family": "family"}
Q_NODE = re.compile(r"^Q\d+$")


def clean(text, limit):
    if not isinstance(text, str):
        return ""
    text = re.sub(r"\s+", " ", text).strip()
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


def describe(row) -> str:
    node_id, ntype = str(row["node_id"]), str(row.get("type") or "")
    text, desc = row.get("text"), row.get("desc")
    if ntype == "Section":
        body = desc if isinstance(desc, str) and not desc.startswith("Auto-extracted") else text
        label = f"{row.get('act')} s.{row.get('number')}" if isinstance(row.get("act"), str) else node_id
        return f"{label}: {clean(body, 260)}"
    if ntype == "Procedural":
        return f"Procedure: {clean(text, 700)}"
    if ntype in ("Constitutional", "Regulatory", "Case Law", "CaseLaw", "Precedent"):
        return clean(text, 300) or node_id
    if isinstance(text, str) and text.strip():
        return f"{node_id}: {clean(text, 260)}"
    return node_id.replace("_", " ")


def build(domain: str, folder: str) -> dict:
    src = BASE / "HKG+PC+RL" / folder / "actionable"
    nodes = pd.read_csv(src / "nodes.csv", low_memory=False)
    nodes = nodes[~nodes["node_id"].astype(str).str.match(Q_NODE)]
    desc = {str(r["node_id"]): describe(r) for _, r in nodes.iterrows()}
    types = {str(r["node_id"]): str(r.get("type") or "") for _, r in nodes.iterrows()}

    edges = pd.read_csv(src / "edges.csv", low_memory=False)
    edges.columns = [c.strip().lower() for c in edges.columns]
    proc_links: dict[str, list[str]] = {}
    for s, t in zip(edges["source"].astype(str), edges["target"].astype(str)):
        for a, b in ((s, t), (t, s)):
            if types.get(b) == "Procedural" and a in desc and not Q_NODE.match(a):
                links = proc_links.setdefault(a, [])
                if b not in links and len(links) < 3:
                    links.append(b)

    cases = pd.read_csv(src / "retrieval_database.csv")
    case_list = [
        {"q": clean(q, 900), "a": clean(a, 600)}
        for q, a in zip(cases["question"], cases["answer"])
        if isinstance(q, str) and q.strip()
    ]
    return {"domain": domain, "nodes": desc, "proc_links": proc_links, "cases": case_list}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for domain, folder in DOMAINS.items():
        pack = build(domain, folder)
        path = OUT / f"{domain}.json"
        path.write_text(json.dumps(pack, ensure_ascii=False), encoding="utf-8")
        print(f"{domain}: {len(pack['nodes'])} nodes, {len(pack['proc_links'])} with procedure links, "
              f"{len(pack['cases'])} past cases -> {path.name} ({path.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
