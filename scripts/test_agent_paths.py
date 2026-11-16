"""Offline checks of an agent's control flow with scripted tools (no index, no LLM server).

  python scripts/test_agent_paths.py [path/to/agent.py]      # default: agent.py
"""

import importlib.util
import os
import re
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
        self.queries, self.prompts, self.cites = [], [], []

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
        if len(self.prompts) + len(self.cites) >= self.max_llm:
            raise BudgetExhausted("llm")
        if "Which passage below states this answer" in prompt:  # citation pick: counted, answers the last id
            self.cites.append(prompt)
            return f"[{re.findall(r'^\[(P\w+)\]', prompt, re.M)[-1]}]"
        self.prompts.append(prompt)
        if self.server_down:
            raise LLMError("server error")
        return self.outputs.pop(0) if self.outputs else "unknown"

    def budget_left(self):
        return {"search_calls": self.max_search - len(self.queries),
                "llm_calls": self.max_llm - len(self.prompts) - len(self.cites), "seconds": self.seconds}


def check(name, cond):
    print(f"{'ok  ' if cond else 'FAIL'} {name}")
    return cond


def main():
    results = []

    evidence = hasattr(agent, "gather_evidence")  # leftover searches after answering, for citations only
    names = 0  # the scripted passages are titled after the question's "Titanic": no names-only search

    tools = ScriptedTools([DECOMPOSITION, "Suzy Amis"])
    out = agent.run(QUESTION, tools)
    results.append(check("answers after the bridge search", out["answer"] == "Suzy Amis" and len(tools.prompts) == 2
                         and len(tools.queries) == (4 if evidence else 2)))
    results.append(check("bridge + step 2 searched next",
                         tools.queries[1 + names] == "James Cameron Who is the spouse of James Cameron?"))
    if hasattr(agent, "choose_hop2"):  # several passages name the answer: the LLM picks hop 2 (here the last)
        picked = re.findall(r"^\[(P\w+)\]", tools.cites[0], re.M)[-1] if tools.cites else ""
        results.append(check("citation pick: one call over the step-2 question, picked passage cited",
                             len(tools.cites) == 1 and "Question: Who is the spouse of James Cameron?" in tools.cites[0]
                             and out["citations"][-1] == picked))
        if hasattr(agent, "citation_excerpt"):
            late = Passage("P", "Example", "Introduction. " + "x" * 800 + " Suzy Amis is the spouse.")
            excerpt = agent.citation_excerpt(late, "Suzy Amis")
            results.append(check("citation excerpt keeps the introduction and a late answer mention",
                                 excerpt.startswith("Introduction.") and "Suzy Amis" in excerpt
                                 and len(excerpt) <= agent.CITE_CHARS))
    if evidence:
        results.append(check("leftover searches = bridge + question, step 1",
                             tools.queries[2 + names:] == [f"James Cameron {QUESTION}", "Who directed Titanic?"]))
    if hasattr(agent, "name_query"):
        rescue = "Who is the spouse of the director of the film about the RMS Carpathia rescue?"
        tools = ScriptedTools([DECOMPOSITION, "Suzy Amis"])
        out = agent.run(rescue, tools)
        results.append(check("no passage titled after a name in the question: names searched, hop-1 prompts only",
                             tools.queries[1] == "RMS Carpathia" and "[P2a]" in tools.prompts[0]
                             and "[P2a]" not in tools.prompts[1] and out["answer"] == "Suzy Amis"))

    tools = ScriptedTools([DECOMPOSITION, "Suzy Amis"], max_search=3)
    out = agent.run(QUESTION, tools)
    results.append(check("search budget respected", out["answer"] == "Suzy Amis" and len(tools.queries) <= 3))

    if hasattr(agent, "rewrite_query"):  # after a failed step-2 search the LLM writes its own query
        tools = ScriptedTools([DECOMPOSITION, "unknown", '"James Cameron wife married"', "unknown", "None"])
        out = agent.run(QUESTION, tools)
        forced = int(hasattr(agent, "FORCE_PROMPT"))  # a refused guess gets one call without reasoning
        results.append(check("unknown: LLM query, then bridge + question", len(tools.prompts) == 5 + forced
                             and tools.queries[2 + names:4 + names] == ["James Cameron wife married",
                                                                         f"James Cameron {QUESTION}"]
                             and agent.GUESS_RULE in tools.prompts[4]))
        tools = ScriptedTools([DECOMPOSITION, "unknown", "unknown", "unknown", "None"])
        out = agent.run(QUESTION, tools)
        results.append(check("unusable LLM query: bridge + question instead",
                             tools.queries[2 + names] == f"James Cameron {QUESTION}"))
    else:
        tools = ScriptedTools([DECOMPOSITION, "unknown", "unknown", "None"])
        out = agent.run(QUESTION, tools)
        results.append(check("three searches when unknown", len(tools.prompts) == 4
                             and len(tools.queries) == (4 if evidence else 3)))
        results.append(check("search 3 = bridge + question", tools.queries[2] == f"James Cameron {QUESTION}"))
    results.append(check("refusal replaced by bridge", out["answer"] == "James Cameron"))
    if hasattr(agent, "FORCE_PROMPT"):
        tools = ScriptedTools([DECOMPOSITION, "unknown", "James Cameron wife married", "unknown", "None", "Suzy Amis"])
        out = agent.run(QUESTION, tools)
        results.append(check("refused guess: answer without reasoning kept", out["answer"] == "Suzy Amis"
                             and "with no explanation" in tools.prompts[-1]))
        tools = ScriptedTools([DECOMPOSITION, "Titanic", "Suzy Amis"])
        out = agent.run(QUESTION, tools)
        results.append(check("answer named in the question: asked again", out["answer"] == "Suzy Amis"
                             and 'not "Titanic"' in tools.prompts[-1]))

    if hasattr(agent, "grounded"):  # an answer no passage ties to the bridge is only a fallback
        tools = ScriptedTools([DECOMPOSITION, "Kate Winslet", "James Cameron wife", "Suzy Amis"])
        out = agent.run(QUESTION, tools)
        results.append(check("ungrounded answer: search goes on, grounded answer kept",
                             out["answer"] == "Suzy Amis" and tools.queries[2] == "James Cameron wife"))
        tools = ScriptedTools([DECOMPOSITION, "Kate Winslet", "James Cameron wife", "unknown", "unknown"])
        out = agent.run(QUESTION, tools)
        results.append(check("ungrounded answer kept when nothing better turns up", out["answer"] == "Kate Winslet"))

    if hasattr(agent, "recheck_bridge"):  # a bridge no passage names is re-checked with a step-1 search
        guessed = "Step 1: Who directed Titanic?\nEntity: Steven Spielberg\nStep 2: Who is the spouse of Steven Spielberg?"
        tools = ScriptedTools([guessed, "Answer: James Cameron", "Answer: Suzy Amis"])
        out = agent.run(QUESTION, tools)
        results.append(check("guessed bridge: step 1 searched, then replaced also in step 2",
                             tools.queries[1 + names:3 + names] == ["Who directed Titanic?",
                                                                     "James Cameron Who is the spouse of James Cameron?"]
                             and "Question: Who directed Titanic?" in tools.prompts[1] and out["answer"] == "Suzy Amis"))
        refused = "Step 1: Who directed Titanic?\nEntity: None\nStep 2: Who is the spouse of the director?"
        tools = ScriptedTools([refused, "Answer: James Cameron", "Answer: Suzy Amis"])
        out = agent.run(QUESTION, tools)
        results.append(check("refused bridge: re-checked, bridge + question searched",
                             tools.queries[2 + names] == f"James Cameron {QUESTION}" and out["answer"] == "Suzy Amis"))
        tools = ScriptedTools([guessed, "unknown", "unknown", "unknown", "Steven Spielberg"])
        out = agent.run(QUESTION, tools)
        results.append(check("guessed bridge kept when step 1 stays unknown", tools.queries[2 + names] ==
                             "Steven Spielberg Who is the spouse of Steven Spielberg?" and len(tools.prompts) <= 6))

    if hasattr(agent, "REGION_BRIDGE"):  # "the state where ..." cuts a "Place, Region" bridge to the region
        region = ("Step 1: Where was Titanic filmed?\nEntity: Rosarito, Baja California\n"
                  "Step 2: Who is the governor of Rosarito, Baja California?")
        tools = ScriptedTools([region, "unknown", "unknown", "unknown", "Jaime Bonilla"])
        agent.run("Who is the governor of the state where Titanic was filmed?", tools)
        results.append(check("region question: bridge cut to its last part, also in step 2",
                             "Baja California Who is the governor of Baja California?" in tools.queries))

    if hasattr(agent, "NUMBER_WORDS"):  # a number the passages only spell out is spelled out
        notes = agent.Notes()
        notes.last_context = "[P1] Van Halen: Van Halen has had thirteen No. 1 hits since 1978."
        results.append(check("number spelled out as in the passages",
                             agent.complete_answer("13", "How many hits?", notes) == "thirteen"
                             and agent.complete_answer("1", "How many hits?", notes) == "1"))
        notes.last_context = ("[P1] Capitol: The capitol was built between 1931 and 1934.\n\n"
                              "[P2] Law: Buyers must be 21 or older.")
        results.append(check("year completed to the unique range in the passages",
                             agent.complete_answer("1931", "When was the capitol built?", notes)
                             == "between 1931 and 1934"))
        results.append(check("age completed to the threshold in the passages",
                             agent.complete_answer("21", "How old must a buyer be?", notes) == "21 or older"))
        results.append(check("population ranking reduced to its ordinal",
                             agent.complete_answer("34th-most populous", "What is its population ranking?", notes)
                             == "34th"))
        notes.add([Passage("P1", "Television network",
                           "The American Broadcasting Company (ABC) is a television network.")])
        results.append(check("acronym expanded only from an explicit passage definition",
                             agent.complete_answer("ABC", "Which broadcaster?", notes)
                             == "The American Broadcasting Company"
                             and agent.complete_answer("BBC", "Which broadcaster?", notes) == "BBC"))
        notes.last_context = ("[P1] Geology: The canyon began forming about 5 to 6 million years ago.\n\n"
                              "[P2] Rights: Its human-rights record is one of the poorest worldwide.")
        results.append(check("approximation retained for a passage-stated time range",
                             agent.complete_answer("5 to 6 million years ago",
                                                   "When did the canyon start forming?", notes)
                             == "about 5 to 6 million years ago"))
        results.append(check("one-of-the retained for a passage-stated comparative superlative",
                             agent.complete_answer("poorest",
                                                   "How is its record when compared with the world?", notes)
                             == "one of the poorest"))
        notes.last_context = "[P1] Cabinet: The minister of local government is Hon July Moyo."
        results.append(check("explicit honorific retained for a passage-stated office holder",
                             agent.complete_answer("July Moyo", "Who is the minister?", notes) == "Hon July Moyo"
                             and agent.complete_answer("July Moyo", "Who is the singer?", notes) == "July Moyo"))

    if hasattr(agent, "NUMBER_HINT"):  # a date/number question answered with a name is asked once more
        tools = ScriptedTools([DECOMPOSITION, "Answer: Suzy Amis", "Answer: 2000"])
        out = agent.run("When did the director of Titanic marry?", tools)
        results.append(check("date question answered with a name: asked again", out["answer"] == "2000"
                             and agent.NUMBER_HINT in tools.prompts[-1]))
        if hasattr(agent, "FORCE_PROMPT"):
            tools = ScriptedTools([DECOMPOSITION])
            agent.run("When did the director of Titanic marry?", tools)
            results.append(check("date question still unknown: one forced call with the number hint",
                                 sum(agent.NUMBER_HINT in p for p in tools.prompts) == 1
                                 and agent.NUMBER_HINT in tools.prompts[-1]
                                 and tools.prompts[-1].rstrip().endswith("no explanation.")))
        tools = ScriptedTools([DECOMPOSITION, "Answer: Suzy Amis", "Answer: Suzy Amis"])
        out = agent.run("When did the director of Titanic marry?", tools)
        results.append(check("date question: a retry without a number is dropped", out["answer"] == "Suzy Amis"))

    tools = ScriptedTools([DECOMPOSITION, "Suzy Amis"], too_long_first=True)
    out = agent.run(QUESTION, tools)
    results.append(check("PromptTooLong retried", out["answer"] == "Suzy Amis"))

    tools = ScriptedTools([DECOMPOSITION], max_llm=1)
    out = agent.run(QUESTION, tools)
    results.append(check("LLM budget exhausted: well-formed output",
                         isinstance(out["answer"], str) and all(isinstance(c, str) for c in out["citations"])))

    results.append(check("at most 3 citations", len(out["citations"]) <= 3))

    if hasattr(agent, "is_bridge"):
        tools = ScriptedTools([DECOMPOSITION, "James Cameron", "Suzy Amis"])
        out = agent.run(QUESTION, tools)
        results.append(check("answer = bridge: asked again, new answer kept",
                             out["answer"] == "Suzy Amis" and 'not "James Cameron" itself' in tools.prompts[-1]))
        tools = ScriptedTools([DECOMPOSITION, "James Cameron", "James Cameron"])
        out = agent.run(QUESTION, tools)
        results.append(check("answer = bridge: kept when the retry repeats it",
                             out["answer"] == "James Cameron" and len(tools.prompts) == 3))

    if hasattr(agent, "complete_answer"):
        notes = agent.Notes()
        notes.bridge = "El Salvador"
        notes.last_context = ("[P1] Ita Ford: Ita Ford was killed in El Salvador.\n\n"
                              "[P2] Salvadoran Civil War: The war began on October 15, 1979, in El Salvador.\n\n"
                              "[P3] Lake County: Lake County is in Ohio. Lake County was formed in 1840.")
        results.append(check("year completed to the full date",
                             agent.complete_answer("1979", "When did the war in Ita Ford's country start?", notes)
                             == "October 15, 1979"))
        results.append(check("year kept when the question asks for a year",
                             agent.complete_answer("1979", "In what year did the war start?", notes) == "1979"))
        results.append(check("name completed with the unit the question asks for",
                             agent.complete_answer("Lake", "In what county is Painesville?", notes) == "Lake County"
                             and agent.complete_answer("Lake", "In what city is Painesville?", notes) == "Lake"))

    if hasattr(agent, "DIGIT_DASH"):
        tools = ScriptedTools([DECOMPOSITION, "Answer: 1931\u20131934"])
        out = agent.run(QUESTION, tools)
        results.append(check("number range: dash replaced by a space", out["answer"] == "1931 1934"
                             and agent.DIGIT_DASH.sub(" ", "Jean-Paul 6th-century") == "Jean-Paul 6th-century"))

    tools = ScriptedTools([], server_down=True)
    out = agent.run(QUESTION, tools)
    results.append(check("LLM server down: answer and citations still returned",
                         out["answer"] == "Titanic (1997 film)" and len(out["citations"]) == 2))

    tools = ScriptedTools([DECOMPOSITION, "Suzy Amis"], seconds=2.0)
    out = agent.run(QUESTION, tools)
    results.append(check("almost out of time: no LLM call, well-formed output",
                         not tools.prompts and isinstance(out["answer"], str) and out["answer"]))
    print("ALL PASSED" if all(results) else "SOME CHECKS FAILED")
    sys.exit(0 if all(results) else 1)


if __name__ == "__main__":
    main()
