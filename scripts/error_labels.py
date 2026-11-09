"""Suggest report error-analysis labels (handout Section 6.3) for the questions a run gets wrong.

  python scripts/error_labels.py runs/<final-run> [--sample 10] [--seed 764] [--ids id1,id2,...]

"Wrong" means answer F1 < 1. Each wrong question gets a suggested category with the evidence behind it;
the labels are heuristics to speed up the manual check, not a substitute for it:

  (iv) correct but marked wrong  the prediction and a gold answer/alias overlap, one inside the other
                                 ("1940" vs "5 August 1940"), or F1 > 0 with a pure format difference
  (i)  bridge not found          the agent's bridge entity does not match the gold hop-1 answer
  (iii) evidence retrieved,      bridge right and the hop-2 gold paragraph was retrieved
        answered wrongly
  (ii) stopped too early         bridge right, hop-2 never retrieved, and the agent stopped on an answer
                                 attempt with searches left
  (v)  other                     bridge right, hop-2 never retrieved although every follow-up query was tried

Prints the counts over all wrong questions, then a seeded random sample with the details for each.
"""

import argparse
import os
import random
from collections import Counter

from trace_utils import ROOT, bridge, calls

import agent
from a4.data import read_jsonl
from a4.evaluate import normalize_answer

CATEGORIES = {
    "i": "(i) bridge entity not found",
    "ii": "(ii) stopped too early",
    "iii": "(iii) evidence retrieved but answered wrongly",
    "iv": "(iv) answer correct but marked wrong",
    "v": "(v) other: hop-2 paragraph never retrieved",
}


def overlap_kind(pred: str, golds: list[str]) -> str:
    """'inside' if the prediction's tokens sit inside a gold answer's tokens (or the reverse), else ''."""
    p = set(normalize_answer(pred).split())
    for g in golds:
        gt = set(normalize_answer(g).split())
        if p and gt and (p <= gt or gt <= p):
            return f"'{pred}' vs gold '{g}'"
    return ""


def same_entity(a: str, b: str) -> bool:
    return bool(a and b) and (agent.same_name(a, b) or agent.mentions_name(a, b) or agent.mentions_name(b, a))


def label(r: dict, t: dict, g: dict, hops: dict) -> tuple[str, str, dict]:
    question = g["question"]
    golds = [r["gold"]] + list(r.get("aliases") or [])
    gold_bridge = g["decomposition"][0]["answer"]
    b = bridge(t, question)
    # Searches after the last LLM call only feed citations (agents with gather_evidence); the reader never saw them.
    last_llm = max((i for i, c in enumerate(t["calls"]) if c["type"] == "llm"), default=-1)
    read = [c for c in t["calls"][:last_llm] if c["type"] == "search"]
    retrieved = {d for c in read for d in c["doc_ids"]}
    final = t["calls"][last_llm] if last_llm >= 0 else {"prompt": "", "output": ""}
    facts = {
        "bridge": b, "gold bridge": gold_bridge,
        "hop1 retrieved": hops["hop1"] in retrieved, "hop2 retrieved": hops["hop2"] in retrieved,
        "hop2 in final prompt": f"[{hops['hop2']}]" in final["prompt"],
        "searches": [c["query"] for c in calls(t, "search")],
    }
    inside = overlap_kind(r["pred"], golds)
    if inside:
        return "iv", f"partial match {inside}", facts
    if not same_entity(b, gold_bridge):
        return "i", f"bridge '{b}' but gold bridge is '{gold_bridge}'", facts
    if facts["hop2 retrieved"]:
        where = "in the final prompt" if facts["hop2 in final prompt"] else "retrieved but cut from the final prompt"
        return "iii", f"bridge right, hop-2 paragraph {where}", facts
    # The final call was an attempt allowed to say "unknown" (not the forced best guess), and it answered.
    stopped_on_answer = agent.UNKNOWN_RULE in final["prompt"] and not agent.is_unknown(agent.clean_answer(final["output"]))
    if stopped_on_answer and len(read) < 5:
        return "ii", f"answered '{r['pred']}' after {len(read)} searches without the hop-2 paragraph", facts
    return "v", "bridge right but no query retrieved the hop-2 paragraph", facts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--sample", type=int, default=10)
    ap.add_argument("--seed", type=int, default=764)
    ap.add_argument("--ids", default="", help="show these question ids instead of a random sample")
    args = ap.parse_args()

    gold = {g["id"]: g for g in read_jsonl(os.path.join(ROOT, "data", "dev.jsonl"))}
    hops = {h["id"]: h for h in read_jsonl(os.path.join(ROOT, "runs", "analysis", "retrieval.jsonl"))}
    traces = {t["id"]: t for t in read_jsonl(os.path.join(args.run, "traces.jsonl"))}
    review = [r for r in read_jsonl(os.path.join(args.run, "review.jsonl")) if r["status"] == "ok" and r["f1"] < 1]

    labelled = [(r, *label(r, traces[r["id"]], gold[r["id"]], hops[r["id"]])) for r in review]
    counts = Counter(cat for _, cat, _, _ in labelled)
    print(f"{len(labelled)} wrong answers (F1 < 1) in {os.path.basename(os.path.normpath(args.run))}; "
          f"suggested categories over all of them:")
    for cat, name in CATEGORIES.items():
        print(f"  {name:<48}{counts[cat]:>4}  ({counts[cat] / max(1, len(labelled)):.0%})")

    if args.ids:
        wanted = args.ids.split(",")
        chosen = [x for x in labelled if x[0]["id"] in wanted]
    else:
        chosen = random.Random(args.seed).sample(labelled, min(args.sample, len(labelled)))
    sample_counts = Counter(cat for _, cat, _, _ in chosen)
    print(f"\nsample of {len(chosen)} (seed {args.seed}): " +
          ", ".join(f"{CATEGORIES[c].split(' ')[0]} {sample_counts[c]}" for c in CATEGORIES))
    for r, cat, why, facts in chosen:
        print(f"\n[{CATEGORIES[cat].split(' ')[0]}] {r['id']}  F1 {r['f1']:.2f}  evF1 {r['ev_f1']:.2f}")
        print(f"  Q: {r['question']}")
        print(f"  gold: {r['gold']}" + (f"  (aliases: {', '.join(r['aliases'])})" if r.get("aliases") else ""))
        print(f"  pred: {r['pred']}")
        print(f"  why: {why}")
        print(f"  bridge: {facts['bridge']}  |  gold bridge: {facts['gold bridge']}  |  "
              f"hop1 retrieved {facts['hop1 retrieved']}, hop2 retrieved {facts['hop2 retrieved']}, "
              f"hop2 in final prompt {facts['hop2 in final prompt']}")
        for q in facts["searches"]:
            print(f"  search: {q}")


if __name__ == "__main__":
    main()
