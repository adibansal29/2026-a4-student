"""Score a run on the first N dev questions only, so cheap subset runs (run_dev.py --limit N) can be compared
with earlier full runs.

  python scripts/subset_score.py 100 runs/v1-iterative runs/v4-subset100
"""

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from a4.data import read_jsonl  # noqa: E402
from a4.evaluate import score  # noqa: E402


def main(n: str, *run_dirs: str):
    gold = read_jsonl(os.path.join(ROOT, "data", "dev.jsonl"))[: int(n)]
    print(f"first {n} dev questions")
    print(f"{'run':<28}{'S':>8}{'ans F1':>8}{'EM':>8}{'ev F1':>8}{'search':>8}{'LLM':>6}")
    for run_dir in run_dirs:
        m = score(read_jsonl(os.path.join(run_dir, "predictions.jsonl")), gold)
        print(f"{os.path.basename(run_dir):<28}{m['S']:>8.4f}{m['answer_f1']:>8.4f}{m['answer_em']:>8.4f}"
              f"{m['evidence_f1']:>8.4f}{m['mean_search_calls']:>8.2f}{m['mean_llm_calls']:>6.2f}")


if __name__ == "__main__":
    main(*sys.argv[1:])
