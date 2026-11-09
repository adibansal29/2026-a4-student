"""Helpers shared by the analysis scripts for reading a run's traces."""

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import agent  # noqa: E402


def calls(trace: dict, kind: str) -> list[dict]:
    return [c for c in trace["calls"] if c["type"] == kind]


def decomposition(trace: dict) -> dict:
    """The agent's parsed decomposition ({'step 1', 'entity', 'step 2'}) from its last decomposition call
    (agents that re-check the bridge decompose twice), or {}."""
    llm = [c for c in calls(trace, "llm") if c["prompt"].startswith("The question below needs two steps")]
    if not llm:
        return {}
    return {k.lower(): v for k, v in agent.STEP_LINE.findall(llm[-1]["output"])}


def bridge(trace: dict, question: str) -> str:
    """The bridge entity the agent used: the decomposition's Entity line, else the prefix of the second
    search query (whatever followed it: the step-2 question or the original question)."""
    entity = agent.clean_answer(decomposition(trace).get("entity", ""))
    if entity:
        return entity
    searches = calls(trace, "search")
    if len(searches) < 2:
        return ""
    query = searches[1]["query"]
    for suffix in (decomposition(trace).get("step 2", ""), question):
        if suffix and query.endswith(suffix):
            return query[: -len(suffix)].strip()
    return query
