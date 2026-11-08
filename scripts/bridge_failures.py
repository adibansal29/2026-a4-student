"""Why is the agent's bridge entity wrong? Splits wrong bridges into retrieval failures (the hop-1 gold
paragraph never reached the decomposition prompt) and reasoning failures (it did, but the LLM named
something else). Also measures how answers that earn partial credit differ from the gold answer, and how
often two candidate fixes would trigger:
  * the bridge is a refusal or already appears in the question (so it cannot be the intermediate entity);
  * a search with the LLM's own step-1 question would bring the hop-1 paragraph into the top 10.

  python scripts/bridge_failures.py runs/v1-iterative [--examples]
"""

import os
import sys
from collections import Counter

from trace_utils import ROOT, bridge, calls, decomposition

import agent
from a4.data import SearchEngine, read_jsonl
from a4.evaluate import answer_scores, normalize_answer


def same_entity(pred: str, gold: str) -> bool:
    p, g = normalize_answer(pred), normalize_answer(gold)
    return bool(p and g) and (p == g or f" {g} " in f" {p} " or f" {p} " in f" {g} ")


def main(run_dir: str):
    gold = {g["id"]: g for g in read_jsonl(os.path.join(ROOT, "data", "dev.jsonl"))}
    hops = {r["id"]: r for r in read_jsonl(os.path.join(ROOT, "runs", "analysis", "retrieval.jsonl"))}
    preds = {p["id"]: p for p in read_jsonl(os.path.join(run_dir, "predictions.jsonl"))}

    engine = SearchEngine.load(os.path.join(ROOT, "data"))
    kinds, examples, n = Counter(), [], 0
    suspicious = Counter()
    for t in read_jsonl(os.path.join(run_dir, "traces.jsonl")):
        g, h = gold[t["id"]], hops[t["id"]]
        llm = calls(t, "llm")
        if not llm:
            continue
        n += 1
        pred_bridge, gold_bridge = bridge(t, g["question"]), g["decomposition"][0]["answer"]
        right = same_entity(pred_bridge, gold_bridge)
        if agent.is_unknown(pred_bridge) or agent.mentions_name(g["question"], pred_bridge):
            suspicious[f"bridge refused or in question, bridge {'right' if right else 'wrong'}"] += 1
        step1 = decomposition(t).get("step 1", "")
        in_q10 = h["hop1"] in [p.doc_id for p in engine.search(g["question"], 10)]
        in_s1 = bool(step1) and h["hop1"] in [p.doc_id for p in engine.search(step1, 10)]
        suspicious["hop-1 in question top 10"] += in_q10
        suspicious["hop-1 in question top 10 OR step-1 top 10"] += in_q10 or in_s1
        if right:
            kinds["bridge right"] += 1
            continue
        prompt = llm[0]["prompt"]
        if f"[{h['hop1']}]" not in prompt:
            kind = "wrong: hop-1 paragraph not in prompt (retrieval)"
        elif normalize_answer(gold_bridge) in normalize_answer(prompt):
            kind = "wrong: hop-1 in prompt, gold bridge named there (reasoning or alias)"
        else:
            kind = "wrong: hop-1 in prompt, gold bridge worded differently"
        kinds[kind] += 1
        examples.append(f"  [{kind.split(':')[1].strip()[:22]}] {g['question']}\n      predicted={pred_bridge!r} "
                        f"gold={gold_bridge!r} step1={g['decomposition'][0]['question']!r}")

    print(f"questions {n}")
    for k, v in sorted(kinds.items()):
        print(f"  {k:<72}{v:>4}  ({100 * v / n:.1f}%)")

    under = over = 0
    lost_under = lost_over = 0.0
    for p in preds.values():
        g = gold[p["id"]]
        golds = [g["answer"]] + g.get("answer_aliases", [])
        _, f1 = answer_scores(p["answer"], golds)
        if not 0 < f1 < 1:
            continue
        pt, gt = set(normalize_answer(p["answer"]).split()), set(normalize_answer(g["answer"]).split())
        if pt < gt:
            under, lost_under = under + 1, lost_under + 1 - f1
        elif gt < pt:
            over, lost_over = over + 1, lost_over + 1 - f1
    print("\npartial-credit answers")
    print(f"  less specific than gold (e.g. '1940' vs '5 August 1940'): {under:3}  F1 lost {lost_under:.1f} questions")
    print(f"  more specific than gold (e.g. 'Mysen, Norway' vs 'Mysen'): {over:3}  F1 lost {lost_over:.1f} questions")
    print("\nfix candidates")
    for k, v in sorted(suspicious.items()):
        print(f"  {k:<50}{v:>4}")
    if "--examples" in sys.argv:
        print("\nwrong bridges")
        print("\n".join(examples[:30]))


if __name__ == "__main__":
    main(sys.argv[1])
