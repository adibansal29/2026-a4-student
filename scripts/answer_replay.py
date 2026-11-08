"""Score post-processing rules on a run's recorded final answers (exact: no LLM calls, same answers).

  python scripts/answer_replay.py runs/v1-iterative

Each rule maps (answer, context) -> new answer. Context holds the bridge entity and the run's passages, so
fallbacks for refusals can be tested too.
"""

import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import agent  # noqa: E402
from a4.data import Corpus, read_jsonl  # noqa: E402
from trace_utils import bridge as trace_bridge  # noqa: E402
from a4.evaluate import answer_scores  # noqa: E402

REFUSAL = re.compile(agent.REFUSAL.pattern + r"|^\s*none\b", re.I)


def strip_parens(a, ctx):
    return re.sub(r"\s*\([^)]*\)", "", a).strip() or a


def drop_qualifier(a, ctx):
    head, sep, tail = a.partition(", ")
    return head if sep and tail[:1].isupper() and not head.replace(" ", "").isdigit() else a


def refusal_to_bridge(a, ctx):
    return ctx["bridge"] if REFUSAL.search(a) and ctx["bridge"] else a


def refusal_to_last_title(a, ctx):
    return ctx["last_title"] if REFUSAL.search(a) and ctx["last_title"] else a


RULES = {
    "strip_parens": [strip_parens],
    "drop_qualifier": [drop_qualifier],
    "refusal->bridge": [refusal_to_bridge],
    "refusal->last search top title": [refusal_to_last_title],
    "strip_parens + refusal->bridge": [strip_parens, refusal_to_bridge],
}


def main(run_dir: str):
    corpus = Corpus(os.path.join(ROOT, "data", "corpus.jsonl"))
    gold = {g["id"]: g for g in read_jsonl(os.path.join(ROOT, "data", "dev.jsonl"))}
    preds = {p["id"]: p for p in read_jsonl(os.path.join(run_dir, "predictions.jsonl"))}
    items = []
    for t in read_jsonl(os.path.join(run_dir, "traces.jsonl")):
        g = gold[t["id"]]
        searches = [c for c in t["calls"] if c["type"] == "search"]
        bridge = trace_bridge(t, g["question"])
        last = searches[-1]["doc_ids"] if searches else []
        ctx = {"bridge": bridge, "last_title": corpus.titles[corpus.index_of[last[0]]] if last else ""}
        items.append((preds[t["id"]]["answer"], [g["answer"]] + g.get("answer_aliases", []), ctx))

    n = len(items)
    base = sum(answer_scores(a, golds)[1] for a, golds, _ in items) / n
    print(f"refusal-style final answers: {sum(bool(REFUSAL.search(a)) for a, _, _ in items)}")
    print(f"{'rule':<34}{'answer F1':>10}{'delta':>9}{'changed':>9}")
    print(f"{'(as recorded)':<34}{base:>10.4f}")
    for name, chain in RULES.items():
        total, changed = 0.0, 0
        for a, golds, ctx in items:
            b = a
            for rule in chain:
                b = rule(b, ctx)
            changed += b != a
            total += answer_scores(b, golds)[1]
        print(f"{name:<34}{total / n:>10.4f}{total / n - base:>+9.4f}{changed:>9}")


if __name__ == "__main__":
    main(sys.argv[1])
