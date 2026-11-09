"""Offline checks of an agent's control flow with scripted tools (no index, no LLM server).

  python scripts/test_agent_paths.py [path/to/agent.py]      # default: agent.py
"""

import importlib.util
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from a4 import BudgetExhausted, LLMError, Passage, PromptTooLong  # noqa: E402

_path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "agent.py")
_spec = importlib.util.spec_from_file_location("agent_under_test", _path)
agent = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(agent)

QUESTION = "Who is the spouse of the director of Titanic?"
DECOMPOSITION = "Step 1: Who directed Titanic?\nEntity: James Cameron\nStep 2: Who is the spouse of James Cameron?"


class ScriptedTools:
    """Returns canned LLM outputs in order; search returns two passages per query; enforces the real limits."""

    def __init__(self, llm_outputs, too_long_first=False, max_llm=6, max_search=5, server_down=False, seconds=60.0):
        self.outputs = list(llm_outputs)
        self.too_long_first = too_long_first
        self.max_llm, self.max_search = max_llm, max_search
        self.server_down, self.seconds = server_down, seconds
        self.queries, self.prompts = [], []

    def search(self, query, k=5):
        if len(self.queries) >= self.max_search:
            raise BudgetExhausted("search")
        self.queries.append(query)
        n = len(self.queries)
        return [Passage(f"P{n}a", "Titanic (1997 film)", "Titanic was directed by James Cameron."),
                Passage(f"P{n}b", "James Cameron", "James Cameron married Suzy Amis in 2000.")][:k]

    def llm(self, prompt, max_tokens=256):
        if self.too_long_first:
            self.too_long_first = False
            raise PromptTooLong("too long")
        if len(self.prompts) >= self.max_llm:
            raise BudgetExhausted("llm")
        self.prompts.append(prompt)
        if self.server_down:
            raise LLMError("server error")
        return self.outputs.pop(0) if self.outputs else "unknown"

    def budget_left(self):
        return {"search_calls": self.max_search - len(self.queries), "llm_calls": self.max_llm - len(self.prompts),
                "seconds": self.seconds}


def check(name, cond):
    print(f"{'ok  ' if cond else 'FAIL'} {name}")
    return cond


def main():
    results = []

    evidence = hasattr(agent, "gather_evidence")  # leftover searches after answering, for citations only

    tools = ScriptedTools([DECOMPOSITION, "Suzy Amis"])
    out = agent.run(QUESTION, tools)
    results.append(check("answers after search 2", out["answer"] == "Suzy Amis" and len(tools.prompts) == 2
                         and len(tools.queries) == (4 if evidence else 2)))
    results.append(check("search 2 = bridge + step 2", tools.queries[1] == "James Cameron Who is the spouse of James Cameron?"))
    if evidence:
        results.append(check("leftover searches = bridge + question, step 1",
                             tools.queries[2:] == [f"James Cameron {QUESTION}", "Who directed Titanic?"]))

    tools = ScriptedTools([DECOMPOSITION, "Suzy Amis"], max_search=3)
    out = agent.run(QUESTION, tools)
    results.append(check("search budget respected", out["answer"] == "Suzy Amis" and len(tools.queries) <= 3))

    tools = ScriptedTools([DECOMPOSITION, "unknown", "unknown", "None"])
    out = agent.run(QUESTION, tools)
    results.append(check("three searches when unknown", len(tools.prompts) == 4
                         and len(tools.queries) == (4 if evidence else 3)))
    results.append(check("search 3 = bridge + question", tools.queries[2] == f"James Cameron {QUESTION}"))
    results.append(check("refusal replaced by bridge", out["answer"] == "James Cameron"))

    tools = ScriptedTools([DECOMPOSITION, "Suzy Amis"], too_long_first=True)
    out = agent.run(QUESTION, tools)
    results.append(check("PromptTooLong retried", out["answer"] == "Suzy Amis"))

    tools = ScriptedTools([DECOMPOSITION], max_llm=1)
    out = agent.run(QUESTION, tools)
    results.append(check("LLM budget exhausted: well-formed output",
                         isinstance(out["answer"], str) and all(isinstance(c, str) for c in out["citations"])))

    results.append(check("at most 3 citations", len(out["citations"]) <= 3))

    tools = ScriptedTools([], server_down=True)
    out = agent.run(QUESTION, tools)
    results.append(check("LLM server down: answer and citations still returned",
                         out["answer"] == "Titanic (1997 film)" and len(out["citations"]) == 2))

    tools = ScriptedTools([DECOMPOSITION, "Suzy Amis"], seconds=2.0)
    out = agent.run(QUESTION, tools)
    results.append(check("almost out of time: no LLM call, well-formed output",
                         not tools.prompts and isinstance(out["answer"], str) and out["answer"]))

    if hasattr(agent.Notes(), "rechecked"):
        bad = "Step 1: Who directed Titanic?\nEntity: Titanic\nStep 2: Who is the spouse of Titanic?"
        tools = ScriptedTools([bad, DECOMPOSITION, "Suzy Amis"])
        out = agent.run(QUESTION, tools)
        results.append(check("suspicious bridge: step 1 searched", tools.queries[1] == "Who directed Titanic?"))
        results.append(check("suspicious bridge: feedback in 2nd decomposition", 'is not "Titanic"' in tools.prompts[1]))
        results.append(check("suspicious bridge: recovers", out["answer"] == "Suzy Amis"
                             and tools.queries[2] == "James Cameron Who is the spouse of James Cameron?"))
    print("ALL PASSED" if all(results) else "SOME CHECKS FAILED")
    sys.exit(0 if all(results) else 1)


if __name__ == "__main__":
    main()
