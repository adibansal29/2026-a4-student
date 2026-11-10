"""Does a new DECOMPOSE_PROMPT find the right bridge entity more often? Replays only the decomposition call
of an earlier run: the same first-search passages, formatted with agent.DECOMPOSE_PROMPT as it is now, and
scores the bridge against the gold first hop. Much cheaper than a full run, and the completions are saved as
a trace so a later full run of the same agent gets them from the cache (scripts/run_cached.py).

  python scripts/decompose_replay.py runs/v7-sub100 runs/v10-decomp-replay [--limit N] [--examples]
"""

import json
import os
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

from trace_utils import ROOT, bridge, calls

import agent
from a4.budget import BUDGET
from a4.config import load_config
from a4.data import read_jsonl
from bridge_failures import same_entity
from run_cached import CachedLLM

MARK = "The question below needs two steps"


def first_passages(trace: dict) -> str:
    prompt = next(c["prompt"] for c in calls(trace, "llm") if c["prompt"].startswith(MARK))
    return prompt.split("Passages:\n", 1)[1].rsplit("\n\nQuestion: ", 1)[0]


def main(src: str, out: str, limit: int):
    gold = {g["id"]: g for g in read_jsonl(os.path.join(ROOT, "data", "dev.jsonl"))}
    traces = [t for t in read_jsonl(os.path.join(src, "traces.jsonl"))
              if any(c["prompt"].startswith(MARK) for c in calls(t, "llm"))][:limit]
    llm = CachedLLM(load_config(os.path.join(ROOT, "config.json")))

    def replay(t):
        g = gold[t["id"]]
        prompt = agent.DECOMPOSE_PROMPT.format(passages=first_passages(t), question=g["question"])
        if llm.count_tokens(prompt) > BUDGET.max_prompt_tokens:
            return t, g, prompt, None
        return t, g, prompt, llm.complete(prompt, agent.DECOMPOSE_TOKENS)

    with ThreadPoolExecutor(8) as pool:
        results = list(pool.map(replay, traces))

    os.makedirs(out, exist_ok=True)
    moves, examples, too_long = Counter(), [], 0
    with open(os.path.join(out, "traces.jsonl"), "w", encoding="utf-8") as f:
        for t, g, prompt, completion in results:
            if completion is None:
                too_long += 1
                continue
            text, n_prompt, n_completion = completion
            f.write(json.dumps({"id": t["id"], "calls": [
                {"type": "llm", "prompt": prompt, "max_tokens": agent.DECOMPOSE_TOKENS, "output": text,
                 "prompt_tokens": n_prompt, "completion_tokens": n_completion}]}, ensure_ascii=False) + "\n")
            steps = {k.lower(): v for k, v in agent.STEP_LINE.findall(text)}
            new = agent.clean_answer(steps.get("entity", ""))
            old = bridge(t, g["question"])
            gold_bridge = g["decomposition"][0]["answer"]
            before, after = same_entity(old, gold_bridge), same_entity(new, gold_bridge)
            moves[(before, after)] += 1
            moves["no step 2"] += not steps.get("step 2")
            moves["entity in question"] += bool(new) and agent.mentions_name(g["question"], new)
            moves["completion tokens"] += n_completion
            if before != after:
                examples.append(f"  {'FIXED' if after else 'BROKE'} {g['question']}\n"
                                f"      old={old!r} new={new!r} gold={gold_bridge!r}\n"
                                f"      {text.strip()[:300]!r}")
    with open(os.path.join(out, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump({"mock_llm": False, "replay_of": src}, f)

    n = sum(v for k, v in moves.items() if isinstance(k, tuple))
    print(f"questions {n} (skipped as too long: {too_long})")
    print(f"bridge right  before {moves[(True, True)] + moves[(True, False)]}  "
          f"after {moves[(True, True)] + moves[(False, True)]}")
    print(f"  fixed {moves[(False, True)]}  broken {moves[(True, False)]}")
    print(f"  replies without a step 2: {moves['no step 2']}   entity named in the question: "
          f"{moves['entity in question']}   mean completion tokens {moves['completion tokens'] / max(n, 1):.0f}")
    print(f"LLM cache: {llm.hits} hits, {llm.misses} calls to the server")
    if "--examples" in sys.argv:
        print("\n".join(examples))


if __name__ == "__main__":
    limit = int(sys.argv[sys.argv.index("--limit") + 1]) if "--limit" in sys.argv else None
    main(sys.argv[1], sys.argv[2], limit)
