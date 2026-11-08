"""Per-question comparison of two runs: which questions got better or worse, and how.

  python scripts/compare_runs.py runs/v1-iterative runs/v2-fixes [--examples]
"""

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from a4.data import read_jsonl  # noqa: E402


def main(run_a: str, run_b: str):
    a = {r["id"]: r for r in read_jsonl(os.path.join(run_a, "review.jsonl"))}
    b = {r["id"]: r for r in read_jsonl(os.path.join(run_b, "review.jsonl"))}
    better = [i for i in a if b[i]["f1"] > a[i]["f1"]]
    worse = [i for i in a if b[i]["f1"] < a[i]["f1"]]
    changed_answer = sum(a[i]["pred"] != b[i]["pred"] for i in a)
    print(f"answers changed: {changed_answer}   F1 better: {len(better)}   F1 worse: {len(worse)}")
    for label, ids in (("worse", worse), ("better", better)):
        more_search = sum(b[i]["n_search"] > a[i]["n_search"] for i in ids)
        print(f"  {label}: {len(ids)} questions, {more_search} of them used more searches in {os.path.basename(run_b)}")
    if "--examples" in sys.argv:
        for label, ids in (("WORSE", worse), ("BETTER", better)):
            print(f"\n{label}")
            for i in ids[:15]:
                print(f"  {a[i]['question']}\n     gold={a[i]['gold']!r}  A={a[i]['pred']!r} ({a[i]['n_search']}s)"
                      f"  B={b[i]['pred']!r} ({b[i]['n_search']}s)")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
