"""COL 764 Assignment 4 - Iterative Retrieval for Multi-hop QA.

The harness calls ``run(question, tools)`` once per question and expects

    {"answer": "<short answer>", "citations": ["<doc_id>", ...]}   # at most 3 doc_ids are scored

Strategy (every question is two-hop: question -> bridge entity -> answer):

    search 1   the question itself (finds the hop-1 paragraph most of the time)
    LLM        decompose: name the bridge entity and write the second hop as a standalone question
    search 2   bridge entity + question (finds both gold paragraphs more often than any other single query)
    LLM        try to answer; the prompt allows "unknown", which is the signal to keep searching
    search 3   the standalone second-hop question, then answer again (best guess allowed this time)

Citations are picked without the LLM: the paragraph that names the bridge entity (hop 1) and the one that
contains the answer (hop 2).
"""

import re
import unicodedata

from a4 import BudgetExhausted, PromptTooLong, Passage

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
        self.queries: list[str] = []
        self.thoughts: list[str] = []
        self.bridge = ""  # the intermediate entity, once found
        self.step2 = ""   # the second hop as a standalone question, with the bridge filled in
        self.answer = ""  # an answer found by should_stop, reused by answer()

    def add(self, passages: list[Passage]) -> None:
        self.results.append(passages)
        for p in passages:
            self.passages.setdefault(p.doc_id, p)

    def context(self, max_chars: int) -> str:
        """Passages for a prompt, newest search first and interleaved by rank (so every hop is represented),
        de-duplicated and capped at max_chars."""
        chosen, seen, used = [], set(), 0
        depth = max((len(r) for r in self.results), default=0)
        for rank in range(depth):
            for res in reversed(self.results):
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


def mentions(p: Passage, phrase: str) -> bool:
    phrase = normalize(phrase)
    return bool(phrase) and f" {phrase} " in f" {normalize(p.title + ' ' + p.text)} "


def clean_answer(text: str) -> str:
    """Keep the first line, drop an 'Answer:' / 'The answer is' prefix and trailing punctuation."""
    line = text.strip().split("\n")[0].strip()
    line = re.sub(r"^(answer\s*:|the answer is)\s*", "", line, flags=re.I)
    return line.strip(" .\"'*")


REFUSAL = re.compile(
    r"\bunknown\b|not (mentioned|provided|specified|stated|given)|no information|cannot be determined|"
    r"does not (say|mention|specify|state)",
    re.I,
)


def is_unknown(answer_text: str) -> bool:
    return not answer_text or bool(REFUSAL.search(answer_text))


def ask(tools, template: str, notes: Notes, max_tokens: int, **fields) -> str:
    """Fill `template` with the notes' passages and call the LLM; on PromptTooLong (not counted against the
    budget) retry with half as much passage text."""
    max_chars = CONTEXT_CHARS
    while max_chars >= MIN_CONTEXT_CHARS:
        try:
            return tools.llm(template.format(passages=notes.context(max_chars), **fields), max_tokens=max_tokens)
        except PromptTooLong:
            max_chars //= 2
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


def next_query(question: str, notes: Notes, tools) -> str:
    """After the first search, ask the LLM for the bridge entity and search for it together with the
    question. If that still did not give an answer, search the second hop phrased as its own question."""
    if not notes.bridge:
        steps = {k.lower(): v for k, v in STEP_LINE.findall(ask(tools, DECOMPOSE_PROMPT, notes, 96, question=question))}
        top = notes.results[0][0].title if notes.results and notes.results[0] else ""
        notes.bridge = clean_answer(steps.get("entity", "")) or top
        notes.step2 = steps.get("step 2", "")
        notes.thoughts.append(f"{steps.get('step 1', 'Step 1')} -> {notes.bridge}")
        return f"{notes.bridge} {question}"
    return notes.step2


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
    return not notes.step2 or notes.step2 in notes.queries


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


def hint(notes: Notes) -> str:
    return f"\nFirst step (already worked out): {notes.thoughts[-1]}" if notes.thoughts else ""


def find(passages: list[Passage], phrase: str, also: str = "") -> Passage | None:
    return next((p for p in passages if mentions(p, phrase) and (not also or mentions(p, also))), None)


def pick_citations(notes: Notes, answer_text: str) -> list[str]:
    """Hop 2: the best-ranked passage that contains the answer (preferably also the bridge entity), searching
    the bridge searches first. Hop 1: the best-ranked passage of the first search that names the bridge."""
    first = notes.results[0] if notes.results else []
    later = [p for res in reversed(notes.results[1:]) for p in res]
    hop2 = find(later + first, answer_text, also=notes.bridge) or find(later + first, answer_text)
    if hop2 is None and later:
        hop2 = later[0]
    rest = [p for p in first + later if hop2 is None or p.doc_id != hop2.doc_id]
    hop1 = find(rest, notes.bridge) or (rest[0] if rest else None)
    return [p.doc_id for p in (hop1, hop2) if p is not None]


def answer(question: str, notes: Notes, tools) -> dict:
    """Reuse the answer should_stop found, otherwise make a final best-guess call; cite one paragraph per hop."""
    final = notes.answer or clean_answer(
        ask(tools, ANSWER_PROMPT, notes, 32, question=question, rule=GUESS_RULE, hint=hint(notes))
    )
    return {"answer": final, "citations": pick_citations(notes, final)}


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
        # No LLM calls left: fall back to the title of the best passage (rarely right, but scores > 0).
        return {"answer": notes.answer or (notes.results[0][0].title if notes.results and notes.results[0] else ""),
                "citations": pick_citations(notes, notes.answer)}
