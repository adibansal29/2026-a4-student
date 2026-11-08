"""List a run's partial-credit and zero-credit answers next to the gold answer, to spot formatting patterns.

  python scripts/answer_errors.py runs/v1-iterative
"""

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from a4.data import read_jsonl  # noqa: E402


def main(run_dir: str, limit: int = 45):
    rows = read_jsonl(os.path.join(run_dir, "review.jsonl"))
    part = [r for r in rows if 0 < r["f1"] < 1]
    zero = [r for r in rows if r["f1"] == 0]
    print(f"perfect {sum(r['f1'] == 1 for r in rows)}  partial {len(part)}  zero {len(zero)}")
    print(f"F1 still missing on partial answers: {len(part) - sum(r['f1'] for r in part):.1f} questions' worth")
    for label, group in (("PARTIAL", part), ("ZERO", zero)):
        print(f"\n{label}  (f1 | prediction | gold | aliases)")
        for r in group[:limit]:
            print(f"  {r['f1']:.2f} | {r['pred'][:70]!r} | {r['gold']!r} | {r['aliases'][:2]}")


if __name__ == "__main__":
    main(sys.argv[1], *map(int, sys.argv[2:]))
