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


MONTH = r"(?:January|February|March|April|May|June|July|August|September|October|November|December)"


def unique_or_same(a, found):
    found = set(found)
    return found.pop() if len(found) == 1 else a


def expand_year(a, ctx, near_bridge=False):
    """A bare year -> the one full date with that year in the final prompt's passages, if unique."""
    if not re.fullmatch(r"\d{4}", a):
        return a
    pattern = rf"\b(?:\d{{1,2}} {MONTH},? {a}|{MONTH} \d{{1,2}},? {a}|{MONTH},? {a})\b"
    texts = ctx["passages"]
    if near_bridge:
        texts = [t for t in texts if agent.mentions_name(t, ctx["bridge"])] or texts
    return unique_or_same(a, [m.group(0) for t in texts for m in re.finditer(pattern, t)])


def expand_year_bridge(a, ctx):
    return expand_year(a, ctx, near_bridge=True)


def expand_year_guarded(a, ctx):
    return a if re.search(r"\byears?\b", ctx["question"], re.I) else expand_year(a, ctx, near_bridge=True)


def expand_admin(a, ctx, guarded=False):
    """'Walworth' -> 'Walworth County' when the passages only ever write it with that suffix."""
    if not a or len(a.split()) > 3 or re.search(r"\b(County|Parish|District|Province|Township)$", a):
        return a
    pattern = rf"\b{re.escape(a)} (County|Parish|District|Province|Township)\b"
    found = {m.group(0) for t in ctx["passages"] for m in re.finditer(pattern, t)}
    if guarded and not any(re.search(rf"\b{f.split()[-1]}\b", ctx["question"], re.I) for f in found):
        return a
    return unique_or_same(a, found)


def expand_admin_guarded(a, ctx):
    return expand_admin(a, ctx, guarded=True)


RULES = {
    "strip_parens": [strip_parens],
    "drop_qualifier": [drop_qualifier],
    "refusal->bridge": [refusal_to_bridge],
    "refusal->last search top title": [refusal_to_last_title],
    "strip_parens + refusal->bridge": [strip_parens, refusal_to_bridge],
    "year->full date (any passage)": [expand_year],
    "year->full date (bridge passages)": [expand_year_bridge],
    "name->name County/Parish/...": [expand_admin],
    "year (bridge) + admin": [expand_year_bridge, expand_admin],
    "guarded year + guarded admin": [expand_year_guarded, expand_admin_guarded],
}

PASSAGE_LINE = re.compile(r"^\[P\d+\] .*$", re.M)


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
        llm = [c for c in t["calls"] if c["type"] == "llm"]
        ctx = {"bridge": bridge, "question": g["question"],
               "last_title": corpus.titles[corpus.index_of[last[0]]] if last else "",
               "passages": PASSAGE_LINE.findall(llm[-1]["prompt"]) if llm else []}
        items.append((preds[t["id"]]["answer"], [g["answer"]] + g.get("answer_aliases", []), ctx))

    n = len(items)
    base = sum(answer_scores(a, golds)[1] for a, golds, _ in items) / n
    print(f"refusal-style final answers: {sum(bool(REFUSAL.search(a)) for a, _, _ in items)}")
    print(f"{'rule':<36}{'answer F1':>10}{'delta':>9}{'changed':>9}{'better':>8}{'worse':>7}")
    print(f"{'(as recorded)':<36}{base:>10.4f}")
    for name, chain in RULES.items():
        total, changed, better, worse = 0.0, 0, 0, 0
        for a, golds, ctx in items:
            b = a
            for rule in chain:
                b = rule(b, ctx)
            before, after = answer_scores(a, golds)[1], answer_scores(b, golds)[1]
            changed, better, worse = changed + (b != a), better + (after > before), worse + (after < before)
            total += after
            if "-v" in sys.argv and b != a:
                print(f"     {name}: {a!r} -> {b!r}  gold={golds[0]!r}  {before:.2f}->{after:.2f}")
        print(f"{name:<36}{total / n:>10.4f}{total / n - base:>+9.4f}{changed:>9}{better:>8}{worse:>7}")


if __name__ == "__main__":
    main(sys.argv[1])
