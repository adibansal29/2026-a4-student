"""Retrieval analysis on the dev set (BM25 only, no LLM).

Each question's two gold paragraphs are labelled hop 1 (gives the bridge entity) and hop 2 (gives the
answer). We then measure how often different queries retrieve them. Queries built from the gold
`decomposition` are oracles: upper bounds for an agent that finds the right bridge entity.

  python scripts/retrieval_analysis.py      # prints tables, writes runs/analysis/retrieval.jsonl
"""

import os
import sys
from collections import Counter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from a4.data import SearchEngine, read_jsonl, write_jsonl  # noqa: E402
from a4.evaluate import normalize_answer  # noqa: E402

K_MAX = 10


def contains(text: str, phrases: list[str]) -> bool:
    padded = f" {normalize_answer(text)} "
    return any(n and f" {n} " in padded for n in map(normalize_answer, phrases))


def doc_text(engine, doc_id: str) -> str:
    i = engine.corpus.index_of[doc_id]
    return engine.corpus.titles[i] + " " + engine.corpus.texts[i]


def label_hops(engine, row) -> tuple[str, str, str]:
    """Return (hop1_doc, hop2_doc, how): hop 2 is the paragraph containing the answer; if that is
    ambiguous, hop 1 is the paragraph whose title appears in the question."""
    gold = row["supporting_doc_ids"]
    answers = [row["answer"]] + row.get("answer_aliases", [])
    with_answer = [d for d in gold if contains(doc_text(engine, d), answers)]
    if len(with_answer) == 1:
        h2 = with_answer[0]
        return next(d for d in gold if d != h2), h2, "answer"
    titled = [d for d in gold if contains(row["question"], [engine.corpus.titles[engine.corpus.index_of[d]]])]
    if len(titled) == 1:
        h1 = titled[0]
        return h1, next(d for d in gold if d != h1), "title"
    return gold[0], gold[1], "ambiguous"


def rank_of(doc_ids: list[str], target: str):
    return doc_ids.index(target) + 1 if target in doc_ids else None


def queries(row) -> dict[str, str]:
    bridge = row["decomposition"][0]["answer"]
    sub1 = row["decomposition"][0]["question"].replace(">>", " ")
    sub2 = row["decomposition"][1]["question"].replace("#1", bridge).replace(">>", " ")
    return {
        "question": row["question"],
        "oracle_sub1": sub1,
        "oracle_sub2": sub2,
        "bridge+question": f"{bridge} {row['question']}",
        "bridge_only": bridge,
    }


def main():
    print("Loading corpus and BM25 index ...", file=sys.stderr)
    engine = SearchEngine.load(os.path.join(ROOT, "data"))
    rows = read_jsonl(os.path.join(ROOT, "data", "dev.jsonl"))

    records, how_counts = [], Counter()
    for row in rows:
        h1, h2, how = label_hops(engine, row)
        how_counts[how] += 1
        bridge = row["decomposition"][0]["answer"]
        rec = {"id": row["id"], "hop1": h1, "hop2": h2, "label": how, "bridge": bridge, "ranks": {}}
        results = {}
        for name, q in queries(row).items():
            hits = engine.search(q, K_MAX)
            results[name] = [p.doc_id for p in hits]
            rec["ranks"][name] = {"hop1": rank_of(results[name], h1), "hop2": rank_of(results[name], h2)}
        top5_q = engine.search(row["question"], 5)
        rec["bridge_in_q_top5"] = any(contains(p.title + " " + p.text, [bridge]) for p in top5_q)
        h2_title = engine.corpus.titles[engine.corpus.index_of[h2]]
        rec["bridge_is_hop2_title"] = normalize_answer(bridge) == normalize_answer(h2_title)
        rec["bridge_in_hop2_title"] = contains(h2_title, [bridge])
        for name in ("oracle_sub2", "bridge+question", "bridge_only"):
            union = set(results["question"][:5]) | set(results[name][:5])
            rec.setdefault("both_in_2_searches", {})[name] = h1 in union and h2 in union
        records.append(rec)

    n = len(records)
    pct = lambda c: f"{100 * c / n:5.1f}%"  # noqa: E731
    hit = lambda r, name, hop, k: (r["ranks"][name][hop] or 99) <= k  # noqa: E731

    print(f"\nquestions {n}   hop labelling: {dict(how_counts)}")
    print("\nRecall of each gold paragraph (fraction of questions with it in the top k)")
    print(f"{'query':<18}{'hop1@5':>9}{'hop1@10':>9}{'hop2@5':>9}{'hop2@10':>9}{'both@5':>9}{'both@10':>9}")
    for name in queries(rows[0]):
        cells = [sum(hit(r, name, hop, k) for r in records) for hop in ("hop1", "hop2") for k in (5, 10)]
        both = [sum(hit(r, name, "hop1", k) and hit(r, name, "hop2", k) for r in records) for k in (5, 10)]
        print(f"{name:<18}" + "".join(f"{pct(c):>9}" for c in cells + both))

    print("\nTwo searches: question top 5 + second query top 5 contain BOTH gold paragraphs")
    for name in ("oracle_sub2", "bridge+question", "bridge_only"):
        print(f"  {name:<18}{pct(sum(r['both_in_2_searches'][name] for r in records))}")

    print("\nBridge entity")
    print(f"  appears in the question's top-5 passages   {pct(sum(r['bridge_in_q_top5'] for r in records))}")
    print(f"  equals the hop-2 paragraph title           {pct(sum(r['bridge_is_hop2_title'] for r in records))}")
    print(f"  appears in the hop-2 paragraph title       {pct(sum(r['bridge_in_hop2_title'] for r in records))}")

    out = os.path.join(ROOT, "runs", "analysis", "retrieval.jsonl")
    write_jsonl(out, records)
    print(f"\nper-question details: {out}")


if __name__ == "__main__":
    main()
