"""Why do citations miss gold paragraphs that were retrieved? Uses the hop labels written by
retrieval_analysis.py (runs/analysis/retrieval.jsonl).

  python scripts/citation_analysis.py runs/v1-iterative [--examples]
"""

import os
import sys
from collections import Counter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from a4.data import Corpus, read_jsonl  # noqa: E402
from a4.evaluate import answer_scores, normalize_answer  # noqa: E402
from trace_utils import bridge as trace_bridge  # noqa: E402


def mentions(text: str, phrase: str) -> bool:
    phrase = normalize_answer(phrase)
    return bool(phrase) and f" {phrase} " in f" {normalize_answer(text)} "


def main(run_dir: str):
    corpus = Corpus(os.path.join(ROOT, "data", "corpus.jsonl"))
    text = lambda d: corpus.titles[corpus.index_of[d]] + " " + corpus.texts[corpus.index_of[d]]  # noqa: E731
    gold = {g["id"]: g for g in read_jsonl(os.path.join(ROOT, "data", "dev.jsonl"))}
    hops = {r["id"]: r for r in read_jsonl(os.path.join(ROOT, "runs", "analysis", "retrieval.jsonl"))}
    preds = {p["id"]: p for p in read_jsonl(os.path.join(run_dir, "predictions.jsonl"))}

    outcome, repeat_f1, examples = Counter(), [], []
    title = lambda d: corpus.titles[corpus.index_of[d]]  # noqa: E731
    for t in read_jsonl(os.path.join(run_dir, "traces.jsonl")):
        g, p, h = gold[t["id"]], preds[t["id"]], hops[t["id"]]
        searches = [c for c in t["calls"] if c["type"] == "search"]
        bridge = trace_bridge(t, g["question"])
        _, f1 = answer_scores(p["answer"], [g["answer"]] + g.get("answer_aliases", []))
        if normalize_answer(p["answer"]) and f" {normalize_answer(p['answer'])} " in f" {normalize_answer(bridge)} ":
            repeat_f1.append(f1)
        retrieved = {d for c in searches for d in c["doc_ids"]}
        if not {h["hop1"], h["hop2"]} <= retrieved:
            continue
        cited = set(p["citations"][:3])
        for hop in ("hop1", "hop2"):
            if h[hop] in cited:
                outcome[f"{hop} cited"] += 1
                continue
            gold_doc = text(h[hop])
            cited_titles = [title(d) for d in p["citations"][:3]]
            examples.append(f"[{hop}] Q: {g['question']}\n        bridge={bridge!r} answer={p['answer']!r} "
                            f"gold={title(h[hop])!r} cited={cited_titles}")
            if hop == "hop1":
                outcome[f"hop1 missed: gold names bridge={mentions(gold_doc, bridge)}"] += 1
            else:
                correct = f1 >= 0.5
                outcome[f"hop2 missed: answer right={correct}, gold contains answer={mentions(gold_doc, p['answer'])}"] += 1

    print(f"answers repeating the bridge: {len(repeat_f1)}, of which F1 >= 0.5: {sum(f >= 0.5 for f in repeat_f1)}")
    print("questions with both gold paragraphs retrieved:")
    for k, v in sorted(outcome.items()):
        print(f"  {k:<60}{v}")
    if "--examples" in sys.argv:
        print("\n" + "\n".join(examples[:24]))


if __name__ == "__main__":
    main(sys.argv[1])
