"""Which searches should feed citation picking? Searches cost no LLM tokens, so after answering the agent can
spend unused searches purely on finding the paragraphs to cite.

For each question we take a run's bridge, decomposition and final answer, rebuild Notes from different sets
of BM25 searches, and score agent.pick_citations on each. The answers are held fixed, so only the evidence
pool differs.

  python scripts/citation_search_replay.py runs/v3-citations
"""

import os
import sys

from trace_utils import ROOT, bridge, decomposition

import agent
from a4.data import SearchEngine, read_jsonl
from a4.evaluate import evidence_f1


def search_sets(question: str, b: str, step1: str, step2: str) -> dict[str, list[str]]:
    b_step2 = f"{b} {step2}" if step2 else f"{b} {question}"
    return {
        "q + bridge&q              (v1/v3 two searches)": [question, f"{b} {question}"],
        "q + bridge&step2          (v4 two searches)": [question, b_step2],
        "q + bridge&step2 + bridge&q": [question, b_step2, f"{b} {question}"],
        "q + bridge&step2 + step1": [question, b_step2, step1 or question],
        "q + bridge&step2 + bridge&q + step1": [question, b_step2, f"{b} {question}", step1 or question],
    }


def main(run_dir: str):
    engine = SearchEngine.load(os.path.join(ROOT, "data"))
    gold = {g["id"]: g for g in read_jsonl(os.path.join(ROOT, "data", "dev.jsonl"))}
    preds = {p["id"]: p for p in read_jsonl(os.path.join(run_dir, "predictions.jsonl"))}
    totals, n, cache = {}, 0, {}

    def search(q):
        if q not in cache:
            cache[q] = engine.search(q, agent.SEARCH_K)
        return cache[q]

    for t in read_jsonl(os.path.join(run_dir, "traces.jsonl")):
        g, p = gold[t["id"]], preds[t["id"]]
        steps = decomposition(t)
        b = bridge(t, g["question"])
        if not b:
            continue
        n += 1
        for name, queries in search_sets(g["question"], b, steps.get("step 1", ""), steps.get("step 2", "")).items():
            notes = agent.Notes()
            notes.bridge = b
            for q in queries:
                notes.add(search(q))
            cited = agent.pick_citations(notes, p["answer"], g["question"])
            totals[name] = totals.get(name, 0.0) + evidence_f1(cited, g["supporting_doc_ids"])
    print(f"questions {n}  (answers and bridges from {os.path.basename(run_dir)})")
    for name, total in totals.items():
        print(f"  {name:<46} evidence F1 {total / n:.4f}")


if __name__ == "__main__":
    main(sys.argv[1])
