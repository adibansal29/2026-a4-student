"""Which passages should fill the answer prompt? BM25-only replay of v4's answer prompts.

  python scripts/context_replay.py runs/v3-citations

For every question, rebuild the searches v4 makes before each answer attempt ([question, bridge + step 2]
and, when the first attempt says "unknown", + [bridge + question]) from the bridge and step 2 the LLM produced
in the given run. Then fill CONTEXT_CHARS of prompt with each ordering below and count how often the gold
hop-1 / hop-2 paragraphs make it in. Hop labels come from runs/analysis/retrieval.jsonl.
"""

import os
import sys

from trace_utils import ROOT, bridge, decomposition

import agent
from a4.data import SearchEngine, read_jsonl


def fill(passages, max_chars):
    chosen, used = [], 0
    for p in passages:
        if used + len(str(p)) <= max_chars:
            chosen.append(p.doc_id)
            used += len(str(p))
    return chosen


def round_robin(notes):
    """agent.Notes.context(): newest search first, interleaved by rank."""
    order, seen = [], set()
    for rank in range(max(len(r) for r in notes.results)):
        for res in reversed(notes.results):
            if rank < len(res) and res[rank].doc_id not in seen:
                order.append(res[rank])
                seen.add(res[rank].doc_id)
    return order


def words(text):
    return set(agent.normalize(text).split())


def orderings(notes, b, step2):
    rr = round_robin(notes)
    step2_words = words(step2) - words(b)
    overlap = lambda p: len(words(p.title + " " + p.text) & step2_words) / max(1, len(step2_words))  # noqa: E731
    return {
        "round robin (current)": rr,
        "bridge-mentioning first": sorted(rr, key=lambda p: not agent.mentions(p, b)),
        "bridge first, then step-2 overlap": sorted(rr, key=lambda p: (-agent.mentions(p, b), -overlap(p))),
        "titled after bridge first": sorted(rr, key=lambda p: (not agent.same_name(p.title, b),
                                                               not agent.mentions(p, b))),
        "newest search in full first": [p for res in reversed(notes.results) for p in res],
    }


def main(run_dir: str):
    engine = SearchEngine.load(os.path.join(ROOT, "data"))
    gold = {g["id"]: g for g in read_jsonl(os.path.join(ROOT, "data", "dev.jsonl"))}
    hops = {r["id"]: r for r in read_jsonl(os.path.join(ROOT, "runs", "analysis", "retrieval.jsonl"))}
    budget = agent.CONTEXT_CHARS
    tallies = {}
    n = 0
    for t in read_jsonl(os.path.join(run_dir, "traces.jsonl")):
        q = gold[t["id"]]["question"]
        b, step2 = bridge(t, q), decomposition(t).get("step 2", "")
        if not b:
            continue
        n += 1
        h = hops[t["id"]]
        searches = [engine.search(q, agent.SEARCH_K), engine.search(f"{b} {step2}" if step2 else f"{b} {q}",
                                                                      agent.SEARCH_K)]
        for stage in ("after 2 searches", "after 3 searches"):
            if stage == "after 3 searches":
                searches.append(engine.search(f"{b} {q}", agent.SEARCH_K))
            notes = agent.Notes()
            for s in searches:
                notes.add(s)
            retrieved = set(notes.passages)
            for name, order in orderings(notes, b, step2).items():
                ids = set(fill(order, budget))
                tally = tallies.setdefault((stage, name), [0, 0, 0, 0])
                tally[0] += h["hop1"] in ids
                tally[1] += h["hop2"] in ids
                tally[2] += {h["hop1"], h["hop2"]} <= ids
                tally[3] += h["hop2"] in retrieved
    print(f"questions {n}, {budget} chars of passages per prompt (bridges from {os.path.basename(run_dir)})")
    for stage in ("after 2 searches", "after 3 searches"):
        print(f"\n{stage:<38}{'hop1 in':>9}{'hop2 in':>9}{'both in':>9}   (hop2 retrieved at all)")
        for (s, name), (h1, h2, both, ret) in tallies.items():
            if s == stage:
                print(f"  {name:<36}{h1 / n:>9.1%}{h2 / n:>9.1%}{both / n:>9.1%}   ({ret / n:.1%})")


if __name__ == "__main__":
    main(sys.argv[1])
