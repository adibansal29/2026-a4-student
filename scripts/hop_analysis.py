"""Where does an iterative run go wrong? Bridge accuracy, answer quality given the bridge, gold-paragraph
recall in the retrieved set, and how many hops were used.

  python scripts/hop_analysis.py runs/v1-iterative

The predicted bridge is read from the trace (the decomposition's Entity line; see trace_utils.bridge).
"""

import os
import sys
from collections import Counter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from a4.data import read_jsonl  # noqa: E402
from a4.evaluate import answer_scores, normalize_answer  # noqa: E402
from trace_utils import bridge as trace_bridge  # noqa: E402


def same_entity(pred: str, gold: str) -> bool:
    p, g = normalize_answer(pred), normalize_answer(gold)
    return bool(p and g) and (p == g or f" {g} " in f" {p} " or f" {p} " in f" {g} ")


def main(run_dir: str):
    gold = {g["id"]: g for g in read_jsonl(os.path.join(ROOT, "data", "dev.jsonl"))}
    preds = {p["id"]: p for p in read_jsonl(os.path.join(run_dir, "predictions.jsonl"))}
    rows = []
    for t in read_jsonl(os.path.join(run_dir, "traces.jsonl")):
        g, p = gold[t["id"]], preds[t["id"]]
        searches = [c for c in t["calls"] if c["type"] == "search"]
        bridge = trace_bridge(t, g["question"])
        retrieved = {d for c in searches for d in c["doc_ids"]}
        _, f1 = answer_scores(p["answer"], [g["answer"]] + g.get("answer_aliases", []))
        rows.append({
            "bridge_ok": same_entity(bridge, g["decomposition"][0]["answer"]),
            "f1": f1,
            "answer_is_bridge": bool(normalize_answer(p["answer"]))
            and f" {normalize_answer(p['answer'])} " in f" {normalize_answer(bridge)} ",
            "gold_retrieved": len(retrieved & set(g["supporting_doc_ids"])),
            "searches": len(searches),
        })

    n = len(rows)
    pct = lambda c: f"{100 * c / n:5.1f}%"  # noqa: E731
    ok = [r for r in rows if r["bridge_ok"]]
    bad = [r for r in rows if not r["bridge_ok"]]
    mean = lambda xs: sum(xs) / len(xs) if xs else 0.0  # noqa: E731
    print(f"questions {n}")
    print(f"bridge matches gold                 {pct(len(ok))}")
    print(f"answer F1 | bridge right            {mean([r['f1'] for r in ok]):.3f}  ({len(ok)} q)")
    print(f"answer F1 | bridge wrong            {mean([r['f1'] for r in bad]):.3f}  ({len(bad)} q)")
    print(f"answer is (part of) the bridge      {pct(sum(r['answer_is_bridge'] for r in rows))}")
    print(f"gold paragraphs retrieved (0/1/2)   {dict(sorted(Counter(r['gold_retrieved'] for r in rows).items()))}")
    print(f"searches used                       {dict(sorted(Counter(r['searches'] for r in rows).items()))}")
    both = [r for r in rows if r["gold_retrieved"] == 2]
    print(f"answer F1 | both gold retrieved     {mean([r['f1'] for r in both]):.3f}  ({len(both)} q)")


if __name__ == "__main__":
    main(sys.argv[1])
