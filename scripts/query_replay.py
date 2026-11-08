"""BM25-only experiments with the bridges and second-step questions an LLM actually produced in a run.

  python scripts/query_replay.py runs/v1-iterative

1. Follow-up queries: how often each candidate query (built from the recorded bridge / step 2) retrieves the
   hop-2 gold paragraph, alone and combined with the first search.
2. Prompt recall: with all three searches done, how often both gold paragraphs survive into the prompt built
   by agent.Notes.context() for different passage budgets. Smaller budgets save tokens.
Hop labels come from runs/analysis/retrieval.jsonl (written by retrieval_analysis.py).
"""

import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import agent  # noqa: E402
from a4.data import SearchEngine, read_jsonl  # noqa: E402

STEP2 = re.compile(r"^\s*step 2\s*:\s*(.+?)\s*$", re.I | re.M)
BUDGETS = (2000, 3000, 4000, 5000, 6000, 8000)


def main(run_dir: str):
    engine = SearchEngine.load(os.path.join(ROOT, "data"))
    gold = {g["id"]: g for g in read_jsonl(os.path.join(ROOT, "data", "dev.jsonl"))}
    hops = {r["id"]: r for r in read_jsonl(os.path.join(ROOT, "runs", "analysis", "retrieval.jsonl"))}

    cases = []
    for t in read_jsonl(os.path.join(run_dir, "traces.jsonl")):
        g = gold[t["id"]]
        searches = [c for c in t["calls"] if c["type"] == "search"]
        llm = [c for c in t["calls"] if c["type"] == "llm"]
        if len(searches) < 2 or not llm:
            continue
        m = STEP2.search(llm[0]["output"])
        cases.append((g["question"], searches[1]["query"][: -len(g["question"])].strip(), m.group(1) if m else "",
                      hops[t["id"]]))

    def queries(q, bridge, step2):
        return {"bridge + question": f"{bridge} {q}", "step2": step2 or q, "bridge + step2": f"{bridge} {step2}",
                "step2 + question": f"{step2} {q}"}

    n = len(cases)
    pct = lambda c: f"{100 * c / n:5.1f}%"  # noqa: E731
    found = {}
    first = {}
    for q, bridge, step2, h in cases:
        first[h["id"]] = [p.doc_id for p in engine.search(q, 10)]
        for name, query in queries(q, bridge, step2).items():
            found[(h["id"], name)] = [p.doc_id for p in engine.search(query, 10)]

    names = list(queries("", "", ""))
    print(f"questions {n} (bridges and step-2 questions as produced by the LLM in {os.path.basename(run_dir)})")
    print(f"\n{'follow-up query':<22}{'hop2@5':>9}{'hop2@10':>9}{'both with q@10':>16}")
    for name in names:
        h5 = sum(h["hop2"] in found[(h["id"], name)][:5] for *_, h in cases)
        h10 = sum(h["hop2"] in found[(h["id"], name)] for *_, h in cases)
        both = sum({h["hop1"], h["hop2"]} <= set(first[h["id"]]) | set(found[(h["id"], name)]) for *_, h in cases)
        print(f"{name:<22}{pct(h5):>9}{pct(h10):>9}{pct(both):>16}")
    print("\npairs of follow-up queries (hop2 in either top 10 / both gold over all three searches)")
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            h = sum(c[3]["hop2"] in found[(c[3]["id"], a)] + found[(c[3]["id"], b)] for c in cases)
            both = sum({c[3]["hop1"], c[3]["hop2"]} <= set(first[c[3]["id"]] + found[(c[3]["id"], a)] + found[(c[3]["id"], b)])
                       for c in cases)
            print(f"  {a + ' & ' + b:<40}{pct(h):>8}{pct(both):>8}")

    print("\nprompt recall after searches [question, bridge + question, step2] (agent.Notes.context)")
    print(f"{'max chars':>10}{'hop1 in prompt':>16}{'hop2 in prompt':>16}{'both':>8}")
    for budget in BUDGETS:
        h1 = h2 = both = 0
        for q, bridge, step2, h in cases:
            notes = agent.Notes()
            notes.add(engine.search(q, 10))
            notes.add(engine.search(f"{bridge} {q}", 10))
            notes.add(engine.search(step2 or q, 10))
            ctx = notes.context(budget)
            in1, in2 = f"[{h['hop1']}]" in ctx, f"[{h['hop2']}]" in ctx
            h1, h2, both = h1 + in1, h2 + in2, both + (in1 and in2)
        print(f"{budget:>10}{pct(h1):>16}{pct(h2):>16}{pct(both):>8}")


if __name__ == "__main__":
    main(sys.argv[1])
