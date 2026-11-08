"""Quick diagnostics for one run folder: latency, prompt size, refusal-style answers, citation hits.

  python scripts/run_stats.py runs/B1-baseline
"""

import json
import re
import statistics as st
import sys
from collections import Counter

REFUSAL = re.compile(
    r"unknown|not (specified|mentioned|provided|stated)|no information|none of|cannot|does not|not enough", re.I
)


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def main(run_dir, dev_path="data/dev.jsonl"):
    preds = read_jsonl(f"{run_dir}/predictions.jsonl")
    gold = {g["id"]: g for g in read_jsonl(dev_path)}
    elapsed = [p["elapsed"] for p in preds]
    prompt_tokens = [p["prompt_tokens"] for p in preds]
    print(f"questions            {len(preds)}")
    print(f"elapsed s            mean {st.mean(elapsed):.2f}  median {st.median(elapsed):.2f}  max {max(elapsed):.2f}")
    print(f"prompt tokens / q    mean {st.mean(prompt_tokens):.0f}  max {max(prompt_tokens)}")
    print(f"refusal-style answers {sum(bool(REFUSAL.search(p['answer'])) for p in preds)}")
    print(f"answers > 5 words    {sum(len(p['answer'].split()) > 5 for p in preds)}")
    hits = Counter(len(set(p["citations"][:3]) & set(gold[p["id"]]["supporting_doc_ids"])) for p in preds)
    print(f"gold docs cited      {dict(sorted(hits.items()))}")


if __name__ == "__main__":
    main(*sys.argv[1:])
