"""run_dev.py with a local cache of LLM completions, to save the daily token quota.

The staff LLM is deterministic (temperature 0, fixed seed), so a prompt that was already answered in an
earlier real run (any runs/*/traces.jsonl not made with --mock-llm) is served from that trace instead of the
server. Token counting still goes to the server (/tokenize is not charged), so PromptTooLong behaves exactly
as in a real run. Only local development runs are affected: agent.py and the harness are unchanged.

  python scripts/run_cached.py --limit 100 --out runs/v4-subset100      # same arguments as run_dev.py
"""

import glob
import json
import os
import sys
import threading

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import run_dev  # noqa: E402
from a4.llm import HTTPLLM  # noqa: E402


def load_cache() -> dict:
    cache = {}
    for traces in glob.glob(os.path.join(ROOT, "runs", "*", "traces.jsonl")):
        metrics = os.path.join(os.path.dirname(traces), "metrics.json")
        if not os.path.exists(metrics):
            continue
        with open(metrics, encoding="utf-8") as f:
            if json.load(f).get("mock_llm"):
                continue
        with open(traces, encoding="utf-8") as f:
            for line in f:
                for c in json.loads(line)["calls"]:
                    if c["type"] == "llm" and "max_tokens" in c:
                        cache[(c["prompt"], c["max_tokens"])] = (c["output"], c["prompt_tokens"],
                                                                 c["completion_tokens"])
    return cache


class CachedLLM:
    """Same interface as HTTPLLM; completions come from the cache when the identical request was seen."""

    def __init__(self, cfg):
        self.inner = HTTPLLM(cfg)
        self.cache = load_cache()
        self.hits = self.misses = 0
        self.saved_tokens = 0
        self.lock = threading.Lock()
        print(f"LLM cache: {len(self.cache)} completions loaded", file=sys.stderr)

    def count_tokens(self, prompt: str) -> int:
        return self.inner.count_tokens(prompt)

    def complete(self, prompt: str, max_tokens: int):
        key = (prompt, max_tokens)
        with self.lock:
            hit = self.cache.get(key)
            if hit is not None:
                self.hits += 1
                self.saved_tokens += hit[1] + hit[2]
                return hit
        out = self.inner.complete(prompt, max_tokens)
        with self.lock:
            self.cache[key] = out
            self.misses += 1
        return out


def main():
    created = []
    run_dev.HTTPLLM = lambda cfg: created.append(CachedLLM(cfg)) or created[-1]
    try:
        run_dev.main()
    finally:
        for llm in created:
            print(f"\nLLM cache: {llm.hits} hits, {llm.misses} calls to the server, "
                  f"~{llm.saved_tokens:,} tokens saved", file=sys.stderr)


if __name__ == "__main__":
    main()
