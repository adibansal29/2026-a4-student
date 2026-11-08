"""Re-score citations offline: rebuild each question's Notes from a run's traces (same passages, same bridge,
same final answer) and call agent.pick_citations on them. No LLM calls, so citation heuristics can be
compared on identical evidence.

  python scripts/replay_citations.py runs/v1-iterative
"""

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import agent  # noqa: E402
from a4.data import Corpus, read_jsonl  # noqa: E402
from trace_utils import bridge as trace_bridge  # noqa: E402
from a4.evaluate import evidence_f1  # noqa: E402


def main(run_dir: str):
    corpus = Corpus(os.path.join(ROOT, "data", "corpus.jsonl"))
    gold = {g["id"]: g for g in read_jsonl(os.path.join(ROOT, "data", "dev.jsonl"))}
    preds = {p["id"]: p for p in read_jsonl(os.path.join(run_dir, "predictions.jsonl"))}
    old, new, bridge_refusals = [], [], 0
    for t in read_jsonl(os.path.join(run_dir, "traces.jsonl")):
        g, p = gold[t["id"]], preds[t["id"]]
        searches = [c for c in t["calls"] if c["type"] == "search"]
        notes = agent.Notes()
        for c in searches:
            notes.add([corpus.passage(corpus.index_of[d]) for d in c["doc_ids"]])
        notes.bridge = trace_bridge(t, g["question"])
        bridge_refusals += agent.is_unknown(notes.bridge)
        old.append(evidence_f1(p["citations"], g["supporting_doc_ids"]))
        new.append(evidence_f1(agent.pick_citations(notes, p["answer"], g["question"]), g["supporting_doc_ids"]))
    n = len(old)
    print(f"questions {n}   bridge is a refusal: {bridge_refusals}")
    print(f"evidence F1  run as recorded {sum(old) / n:.4f}   replayed with current pick_citations {sum(new) / n:.4f}")


if __name__ == "__main__":
    main(sys.argv[1])
