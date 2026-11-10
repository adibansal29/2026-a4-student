"""How often does the agent answer with a sentence instead of a short answer, and what does that cost?

  python scripts/long_answers.py RUN [RUN ...] [--words 6]

For each run: final answers longer than --words words, their mean F1, how many the agent's REFUSAL pattern
already catches, and the uncaught ones (refusals phrased as sentences are accepted as answers and stop the
search early).
"""

import argparse
import os

from trace_utils import ROOT, calls

import agent
from a4.data import read_jsonl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--words", type=int, default=6)
    args = ap.parse_args()
    for run in args.runs:
        review = list(read_jsonl(os.path.join(run, "review.jsonl")))
        traces = {t["id"]: t for t in read_jsonl(os.path.join(run, "traces.jsonl"))}
        long = [r for r in review if len(r["pred"].split()) > args.words]
        caught = [r for r in long if agent.is_unknown(r["pred"])]
        # attempts (allowed to say "unknown") that answered with a sentence and so stopped the loop
        stopped = [r for r in review
                   for c in calls(traces[r["id"]], "llm")[-1:]
                   if agent.UNKNOWN_RULE in c["prompt"] and len(agent.clean_answer(c["output"]).split()) > args.words]
        f1 = sum(r["f1"] for r in long) / max(1, len(long))
        print(f"{os.path.basename(os.path.normpath(run))}: {len(long)}/{len(review)} answers > {args.words} words "
              f"(mean F1 {f1:.2f}; {len(caught)} match REFUSAL; {len(stopped)} stopped the loop)")
        for r in long:
            if not agent.is_unknown(r["pred"]):
                print(f"   F1 {r['f1']:.2f}  {r['pred'][:110]!r}  gold={r['gold']!r}")


if __name__ == "__main__":
    main()
