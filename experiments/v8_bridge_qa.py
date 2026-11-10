"""COL 764 Assignment 4 - Iterative Retrieval for Multi-hop QA.

The harness calls ``run(question, tools)`` once per question and expects

    {"answer": "<short answer>", "citations": ["<doc_id>", ...]}   # at most 3 doc_ids are scored

Strategy (every question is two-hop: question -> bridge entity -> answer):

    search 1   the question itself (finds the hop-1 paragraph most of the time)
    LLM        decompose: name the bridge entity and write the second hop as a standalone question
    search 2   bridge entity + standalone second hop (the best hop-2 query once search 1 has found hop 1)
    LLM        try to answer; the prompt allows "unknown", which is the signal to keep searching
    search 3   bridge entity + the original question, then answer again (best guess allowed this time)

A year or bare place name is completed from the passages when that is unambiguous ("1979" -> "October 15,
1979"). Citations are picked without the LLM: the paragraph that names the bridge entity (hop 1) and the one
that contains the answer (hop 2). Leftover searches widen the candidates once the answer is fixed.
"""

import re
import time
import unicodedata

from a4 import BudgetExhausted, LLMError, PromptTooLong, Passage

SEARCH_K = 10            # passages per search
CONTEXT_CHARS = 6000     # passage text per prompt (~1,800 tokens); halved whenever PromptTooLong is raised
MIN_CONTEXT_CHARS = 700
MIN_SECONDS = 15         # do not start another hop with less wall-clock time than this left


# ======================================================================================================
# Notes: everything the agent has gathered so far for one question
# ======================================================================================================
class Notes:
    """Ranked results of every search, the queries issued, and the reasoning state of the two hops."""

    def __init__(self):
        self.passages: dict[str, Passage] = {}
        self.results: list[list[Passage]] = []  # one ranked list per search, in search order
        self.reading: list[list[Passage]] = []  # the searches shown to the answer prompts
        self.queries: list[str] = []
        self.thoughts: list[str] = []
        self.bridge = ""  # the intermediate entity, once found
        self.step1 = ""   # the first hop as a standalone question
        self.step2 = ""   # the second hop as a standalone question, with the bridge filled in
        self.answer = ""  # an answer found by should_stop, reused by answer()
        self.last_context = ""  # the passages shown in the latest LLM prompt
        self.slowest_llm = 0.0  # seconds taken by the slowest LLM call so far

    def add(self, passages: list[Passage], read: bool = True) -> None:
        self.results.append(passages)
        if read:
            self.reading.append(passages)
        for p in passages:
            self.passages.setdefault(p.doc_id, p)

    def top_title(self) -> str:
        return self.results[0][0].title if self.results and self.results[0] else ""

    def context(self, max_chars: int, results: list[list[Passage]] | None = None) -> str:
        """Passages for a prompt from `results` (default: the reading searches), newest search first and
        interleaved by rank (so every hop is represented), de-duplicated and capped at max_chars."""
        results = self.reading if results is None else results
        chosen, seen, used = [], set(), 0
        depth = max((len(r) for r in results), default=0)
        for rank in range(depth):
            for res in reversed(results):
                if rank >= len(res) or res[rank].doc_id in seen:
                    continue
                text = str(res[rank])
                if used + len(text) <= max_chars:
                    chosen.append(text)
                    seen.add(res[rank].doc_id)
                    used += len(text)
        return "\n\n".join(chosen)


# ======================================================================================================
# Text helpers
# ======================================================================================================
def normalize(text: str) -> str:
    """Lower-case, strip accents and punctuation, drop articles: for matching names inside passages."""
    text = unicodedata.normalize("NFKD", text)
    text = "".join(ch for ch in text if not unicodedata.combining(ch)).lower()
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return " ".join(w for w in text.split() if w not in ("a", "an", "the"))


def core(name: str) -> str:
    """Normalized name without disambiguation suffixes: 'Spectre (2015 film)' -> 'spectre'."""
    return normalize(re.sub(r"\([^)]*\)", " ", name))


def mentions_name(text: str, name: str) -> bool:
    """True if `text` contains `name`, or the part of `name` before its first comma ('Ottawa, Kansas')."""
    padded = f" {normalize(text)} "
    variants = {core(name), core(re.split(r",\s", name)[0])} - {""}
    return any(f" {v} " in padded for v in variants)


def mentions(p: Passage, name: str) -> bool:
    return mentions_name(p.title + " " + p.text, name)


def same_name(a: str, b: str) -> bool:
    """True if one name contains the other once suffixes are dropped ('Atlantic City' / 'Atlantic City, NJ')."""
    a, b = core(a), core(b)
    return bool(a and b) and (f" {a} " in f" {b} " or f" {b} " in f" {a} ")


def clean_answer(text: str) -> str:
    """Keep the first line, drop an 'Answer:' / 'The answer is' prefix and trailing punctuation."""
    line = text.strip().split("\n")[0].strip()
    line = re.sub(r"^(answer\s*:|the answer is)\s*", "", line, flags=re.I)
    return line.strip(" .\"'*")


REFUSAL = re.compile(
    r"\bunknown\b|^\s*none\b|not (mentioned|provided|specified|stated|given)|no information|cannot be determined|"
    r"does not (say|mention|specify|state)",
    re.I,
)


def is_unknown(answer_text: str) -> bool:
    return not answer_text or bool(REFUSAL.search(answer_text))


def ask(tools, template: str, notes: Notes, max_tokens: int, results=None, **fields) -> str:
    """Fill `template` with the notes' passages and call the LLM; on PromptTooLong (not counted against the
    budget) retry with half as much passage text.

    Returns "" (which callers read as "unknown") if the server fails, or if a call as slow as the slowest one
    so far might not finish before the wall-clock limit: a timeout scores 0, a fallback answer may not."""
    max_chars = CONTEXT_CHARS
    while max_chars >= MIN_CONTEXT_CHARS:
        if tools.budget_left()["seconds"] < 1.5 * notes.slowest_llm + 3:
            return ""
        start = time.monotonic()
        notes.last_context = notes.context(max_chars, results)
        try:
            return tools.llm(template.format(passages=notes.last_context, **fields), max_tokens=max_tokens)
        except PromptTooLong:
            max_chars //= 2
        except LLMError:
            return ""
        finally:
            notes.slowest_llm = max(notes.slowest_llm, time.monotonic() - start)
    return ""


# ======================================================================================================
# (a) next_query
# ======================================================================================================
DECOMPOSE_PROMPT = """The question below needs two steps: first find an intermediate entity, then look up a fact about that entity.
Use the passages to find the intermediate entity, then write the second step with the entity filled in.

Example:
Question: Who is the spouse of the director of Titanic?
Step 1: Who directed Titanic?
Entity: James Cameron
Step 2: Who is the spouse of James Cameron?

Passages:
{passages}

Question: {question}
Reply in exactly the format of the example (Step 1, Entity, Step 2) and nothing else."""

STEP_LINE = re.compile(r"^\s*(step 1|entity|step 2)\s*:\s*(.+?)\s*$", re.I | re.M)


def follow_ups(question: str, notes: Notes) -> list[str]:
    """Second-hop queries not tried yet, best first: the bridge with the standalone second step, then the
    bridge with the original question (which also re-finds the hop-1 paragraph)."""
    candidates = [f"{notes.bridge} {notes.step2}" if notes.step2 else "", f"{notes.bridge} {question}"]
    return [q for q in candidates if q.strip() and q not in notes.queries]


def find_bridge(question: str, notes: Notes, tools) -> None:
    """Hop 1. One LLM call splits the question into two single-hop steps and proposes the bridge entity. The
    first step is then searched on its own and answered as a single-hop question over that search and the
    question's; unless that answer is "unknown" (or a sentence), it replaces the proposed entity, also inside
    step 2. The first-step search feeds only this call and the citations, never the answer prompts."""
    steps = {k.lower(): v for k, v in STEP_LINE.findall(ask(tools, DECOMPOSE_PROMPT, notes, 96, question=question))}
    proposed = clean_answer(steps.get("entity", ""))
    notes.step1, notes.step2 = steps.get("step 1", ""), steps.get("step 2", "")
    bridge = ""
    if notes.step1 and notes.step1 not in notes.queries:
        notes.queries.append(notes.step1)
        notes.add(tools.search(notes.step1, k=SEARCH_K), read=False)
        bridge = clean_answer(ask(tools, ANSWER_PROMPT, notes, 32, results=[notes.results[0], notes.results[-1]],
                                  question=notes.step1, rule=UNKNOWN_RULE, hint=""))
    if is_unknown(bridge) or len(bridge.split()) > 8:
        bridge = proposed
    elif proposed and proposed in notes.step2:
        notes.step2 = notes.step2.replace(proposed, bridge)
    notes.bridge = bridge or notes.top_title()
    notes.thoughts.append(f"{notes.step1 or 'Step 1'} -> {notes.bridge}")


def next_query(question: str, notes: Notes, tools) -> str:
    """After the first search, work out the bridge entity (find_bridge); then work through the second-hop
    queries in follow_ups()."""
    if not notes.bridge:
        find_bridge(question, notes, tools)
    return follow_ups(question, notes)[0]


# ======================================================================================================
# (b) should_stop
# ======================================================================================================
def should_stop(question: str, notes: Notes, tools) -> bool:
    """Stop when the budget is nearly gone, when the LLM can answer from the passages (the answer is kept for
    answer()), or when there is no new query left to try."""
    left = tools.budget_left()
    # 3 LLM calls = this answer attempt + next_query (if needed) + the final answer.
    if left["search_calls"] == 0 or left["llm_calls"] < 3 or left["seconds"] < MIN_SECONDS:
        return True
    if not notes.bridge:
        return False  # every question is two-hop: always look for the bridge entity first
    attempt = clean_answer(ask(tools, ANSWER_PROMPT, notes, 32, question=question, rule=UNKNOWN_RULE,
                               hint=hint(notes)))
    if not is_unknown(attempt):
        notes.answer = attempt
        return True
    return not follow_ups(question, notes)


# ======================================================================================================
# (c) answer
# ======================================================================================================
ANSWER_PROMPT = """Answer the question using the passages below.
Reply with the short answer only (a name, place, date or number), not a sentence.{rule}

Passages:
{passages}
{hint}
Question: {question}
Answer:"""

UNKNOWN_RULE = ' If the passages do not contain the answer, reply "unknown".'
GUESS_RULE = " If the passages are not conclusive, give your best guess."
NOT_BRIDGE = '\nThe answer is a fact about {bridge}, so it is not "{bridge}" itself.'


def hint(notes: Notes) -> str:
    return f"\nFirst step (already worked out): {notes.thoughts[-1]}" if notes.thoughts else ""


def is_bridge(answer_text: str, notes: Notes) -> bool:
    return bool(notes.bridge) and core(answer_text) == core(notes.bridge)


def unique(passages: list[Passage]) -> list[Passage]:
    seen = set()
    return [p for p in passages if not (p.doc_id in seen or seen.add(p.doc_id))]


def pick_citations(notes: Notes, answer_text: str, question: str) -> list[str]:
    """Cite one paragraph per hop: the best-scoring pair of passages from two different articles.

    Hop 1 names the bridge entity and is usually titled after something in the question. Hop 2 contains the
    answer, usually names the bridge too, and is often titled after the bridge or the answer. Ties go to the
    better-ranked passages (first search for hop 1, the bridge searches for hop 2)."""
    first = notes.results[0] if notes.results else []
    later = [p for res in notes.results[1:] for p in res]
    pool1, pool2 = unique(first + later), unique(later + first)
    in_first = {p.doc_id for p in first}
    score1 = [2 * mentions(p, notes.bridge) + 2 * mentions_name(question, p.title) + (p.doc_id in in_first)
              for p in pool1]
    score2 = [3 * mentions(p, answer_text) + mentions(p, notes.bridge)
              + 2 * (same_name(p.title, notes.bridge) or same_name(p.title, answer_text)) for p in pool2]
    pairs = [(score1[i] + score2[j], -(i + j), p1, p2)
             for i, p1 in enumerate(pool1) for j, p2 in enumerate(pool2) if core(p1.title) != core(p2.title)]
    if not pairs:
        return [p.doc_id for p in pool2[:1]]
    _, _, hop1, hop2 = max(pairs, key=lambda t: t[:2])
    return [hop1.doc_id, hop2.doc_id]


MONTH = r"(?:January|February|March|April|May|June|July|August|September|October|November|December)"
ADMIN_UNIT = re.compile(r"\b(county|parish|district|province|township)\b", re.I)


def complete_answer(answer_text: str, question: str, notes: Notes) -> str:
    """The LLM often shortens what the passage says ("1979" for "October 15, 1979", "Walworth" for "Walworth
    County"), which costs F1. Restore the passage's form when it is unambiguous: a bare year becomes the one
    full date with that year in the passages naming the bridge (unless the question asks for a year), and a
    short name gains the County/Parish/... suffix the question asks for."""
    passages = notes.last_context.split("\n\n")
    units = {u.title() for u in ADMIN_UNIT.findall(question)}
    if re.fullmatch(r"\d{4}", answer_text) and not re.search(r"\byears?\b", question, re.I):
        year = answer_text
        pattern = rf"\b(?:\d{{1,2}} {MONTH},? {year}|{MONTH} \d{{1,2}},? {year}|{MONTH},? {year})\b"
        passages = [t for t in passages if mentions_name(t, notes.bridge)] or passages
    elif units and 0 < len(answer_text.split()) <= 3 and not ADMIN_UNIT.search(answer_text):
        pattern = rf"\b{re.escape(answer_text)} (?:{'|'.join(units)})\b"
    else:
        return answer_text
    found = {m.group(0) for t in passages for m in re.finditer(pattern, t)}
    return found.pop() if len(found) == 1 else answer_text


def gather_evidence(question: str, notes: Notes, tools) -> None:
    """Spend leftover searches (they cost no LLM tokens) on queries that re-find the hop-1 paragraph, giving
    pick_citations more candidates. Runs once the answer is fixed, so these results never reach a prompt."""
    if not notes.bridge:
        return
    try:
        for query in (f"{notes.bridge} {question}", notes.step1):
            left = tools.budget_left()
            if left["search_calls"] == 0 or left["seconds"] < 5:
                return
            if query and query not in notes.queries:
                notes.queries.append(query)
                notes.add(tools.search(query, k=SEARCH_K))
    except BudgetExhausted:
        pass


def answer(question: str, notes: Notes, tools) -> dict:
    """Reuse the answer should_stop found, otherwise make a final best-guess call; cite one paragraph per hop.

    An answer that is just the bridge entity is almost always wrong (the answer is a fact about the bridge),
    so the LLM is asked once more over the same passages, and its reply is kept only if it is a real, different
    answer. A refusal always scores 0, so it is replaced by the bridge entity, which is sometimes right."""
    final = notes.answer or clean_answer(
        ask(tools, ANSWER_PROMPT, notes, 32, question=question, rule=GUESS_RULE, hint=hint(notes))
    )
    if is_bridge(final, notes) and tools.budget_left()["llm_calls"] > 0:
        retry = clean_answer(ask(tools, ANSWER_PROMPT, notes, 32, question=question, rule=GUESS_RULE,
                                 hint=hint(notes) + NOT_BRIDGE.format(bridge=notes.bridge)))
        if not is_unknown(retry) and not is_bridge(retry, notes):
            final = retry
    if is_unknown(final):
        final = notes.bridge or notes.top_title()
    else:
        final = complete_answer(final, question, notes)
    gather_evidence(question, notes, tools)
    return {"answer": final, "citations": pick_citations(notes, final, question)}


# ======================================================================================================
# Entry point (called by the harness)
# ======================================================================================================
def run(question: str, tools) -> dict:
    notes = Notes()
    query = question
    try:
        while True:
            notes.queries.append(query)
            notes.add(tools.search(query, k=SEARCH_K))
            if should_stop(question, notes, tools):
                break
            query = next_query(question, notes, tools)
    except BudgetExhausted:
        pass  # out of searches or LLM calls: answer with what we have
    try:
        return answer(question, notes, tools)
    except BudgetExhausted:
        # No LLM calls left: fall back as answer() does (rarely right, but scores > 0).
        return {"answer": notes.answer or notes.bridge or notes.top_title(),
                "citations": pick_citations(notes, notes.answer, question)}
