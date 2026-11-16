"""COL 764 Assignment 4 - Iterative Retrieval for Multi-hop QA.

The harness calls ``run(question, tools)`` once per question and expects

    {"answer": "<short answer>", "citations": ["<doc_id>", ...]}   # at most 3 doc_ids are scored

Strategy (every question is two-hop: question -> bridge entity -> answer):

    search 1   the question itself
    search 2   if no passage is titled after a name in the question: those names only (hop-1 prompts only)
    LLM        decompose: name the bridge entity and write the second hop as a standalone question
    search 3   bridge entity + standalone second hop
    LLM        try to answer; the prompt allows "unknown", which is the signal to keep searching
    LLM        write a new keyword query for the missing fact
    search 4   that query, then answer again (unknown still allowed)
    search 5   bridge entity + the original question, then a best-guess answer

Every answer call reasons briefly first and ends with an "Answer:" line. A bridge that no passage names
was guessed by the LLM and is almost always wrong: the first step is then searched on its own and answered
(one LLM call) before the second hop.

A year or bare place name is completed from the passages when unambiguous ("1979" -> "October 15, 1979").
Citations are picked without the LLM: the paragraph naming the bridge entity (hop 1) and the one containing
the answer (hop 2). Leftover searches widen the candidates once the answer is fixed.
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
        self.queries: list[str] = []
        self.thoughts: list[str] = []
        self.bridge = ""  # the intermediate entity, once found
        self.step1 = ""   # the first hop as a standalone question
        self.step2 = ""   # the second hop as a standalone question, with the bridge filled in
        self.answer = ""  # an answer found by should_stop, reused by answer()
        self.fallback = ""  # an earlier answer no shown passage ties to the bridge, kept if nothing better turns up
        self.guessed = False    # no passage of the first search names the bridge: the LLM guessed it
        self.rechecked = False  # the bridge was re-checked by answering step 1 on its own
        self.rewritten = False  # the LLM already wrote its own search query
        self.hop1_only: set[int] = set()  # searches shown only to hop-1 prompts (decomposition, re-check)
        self.last_context = ""  # the passages shown in the latest LLM prompt
        self.slowest_llm = 0.0  # seconds taken by the slowest LLM call so far

    def add(self, passages: list[Passage]) -> None:
        self.results.append(passages)
        for p in passages:
            self.passages.setdefault(p.doc_id, p)

    def top_title(self) -> str:
        return self.results[0][0].title if self.results and self.results[0] else ""

    def context(self, max_chars: int, skip: set[int] = frozenset()) -> str:
        """Passages for a prompt, newest search first and interleaved by rank (so every hop is represented),
        de-duplicated and capped at max_chars. Searches whose index is in `skip` are left out."""
        chosen, seen, used = [], set(), 0
        depth = max((len(r) for r in self.results), default=0)
        for rank in range(depth):
            for i in reversed(range(len(self.results))):
                res = self.results[i]
                if i in skip or rank >= len(res) or res[rank].doc_id in seen:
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


def ask(tools, template: str, notes: Notes, max_tokens: int, hop1: bool = False, **fields) -> str:
    """Fill `template` with the notes' passages (with the hop-1-only searches if `hop1`) and call the LLM; on
    PromptTooLong (not counted against the budget) retry with half as much passage text.

    Returns "" (which callers read as "unknown") if the server fails, or if a call as slow as the slowest one
    so far might not finish before the wall-clock limit: a timeout scores 0, a fallback answer may not."""
    max_chars = CONTEXT_CHARS
    while max_chars >= MIN_CONTEXT_CHARS:
        if tools.budget_left()["seconds"] < 1.5 * notes.slowest_llm + 3:
            return ""
        start = time.monotonic()
        notes.last_context = notes.context(max_chars, set() if hop1 else notes.hop1_only)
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
# "the state where X is located" asks for a state: an entity like "Spearfish, South Dakota" is cut to its last part.
REGION_BRIDGE = re.compile(r"\bthe (state|country|province)\b", re.I)

QUERY_PROMPT = """We search Wikipedia paragraphs with keyword (BM25) search to answer a question.
Question: {question}
Known so far: {thought}
These searches did not find the answer: {tried}
Write one new search query of at most 10 words, using words a paragraph containing the answer would likely use. Reply with the query only."""
QUERY_TOKENS = 32

NAME_WORD = re.compile(r"[A-Z][\w'&.-]*|\d+")
NOT_NAMES = {"what", "who", "when", "where", "which", "how", "why", "is", "was", "the", "of", "in", "a", "an", "did",
             "does", "do", "that", "by", "for", "to", "and", "on", "at", "with", "from", "are", "were", "as", "its"}


def name_query(question: str) -> str:
    """The question's capitalized words and numbers ('Johnny Berthelot'): the hop-1 entity's own article,
    which the full question often misses because its second-hop words dominate the ranking."""
    return " ".join(w for w in NAME_WORD.findall(question) if w.lower() not in NOT_NAMES)


def follow_ups(question: str, notes: Notes) -> list[str]:
    """Queries not tried yet, best first: if the LLM guessed the bridge, the first step on its own (to
    re-check it); then the bridge with the standalone second step; then the bridge with the original question
    (which also re-finds the hop-1 paragraph)."""
    candidates = [notes.step1 if notes.guessed and not notes.rechecked else "",
                  f"{notes.bridge} {notes.step2}" if notes.step2 else "", f"{notes.bridge} {question}"]
    return [q for q in candidates if q.strip() and q not in notes.queries]


def rewrite_query(question: str, notes: Notes, tools) -> str:
    """One short LLM call (no passages): a fresh keyword query for the missing hop, or "" on failure."""
    notes.rewritten = True
    if tools.budget_left()["seconds"] < 1.5 * notes.slowest_llm + 3:
        return ""
    tried = [q for i, q in enumerate(notes.queries) if i not in notes.hop1_only]
    prompt = QUERY_PROMPT.format(question=question, thought=notes.thoughts[-1],
                                 tried="; ".join(f'"{q}"' for q in tried))
    start = time.monotonic()
    try:
        reply = tools.llm(prompt, max_tokens=QUERY_TOKENS)
    except (PromptTooLong, LLMError):
        return ""
    finally:
        notes.slowest_llm = max(notes.slowest_llm, time.monotonic() - start)
    lines = [line.strip().strip("\"'*") for line in reply.strip().split("\n") if line.strip()]
    return lines[0] if lines else ""


def next_query(question: str, notes: Notes, tools) -> str:
    """After the first search, search the question's names if no passage is titled after something the
    question names (then search 1 has usually missed hop 1); then ask the LLM for the bridge entity and the
    second step, and work through the queries in follow_ups(). Once the bridge + step-2 search has failed, the
    LLM's own query comes first (the question's words have been searched twice already), if a search remains
    for bridge + question afterwards."""
    if not notes.bridge:
        names = name_query(question)
        titled = any(mentions_name(question, p.title) for p in notes.results[0])
        if len(notes.results) == 1 and not titled and names and names not in notes.queries:
            notes.hop1_only.add(1)
            return names
        steps = {k.lower(): v for k, v in STEP_LINE.findall(ask(tools, DECOMPOSE_PROMPT, notes, 96, hop1=True,
                                                                question=question))}
        entity = clean_answer(steps.get("entity", ""))
        step2 = steps.get("step 2", "")
        if "," in entity and REGION_BRIDGE.search(question):
            region = entity.rsplit(",", 1)[1].strip()
            step2, entity = step2.replace(entity, region), region
        notes.guessed = is_unknown(entity) or not any(mentions(p, entity) for res in notes.results for p in res)
        notes.bridge = notes.top_title() if is_unknown(entity) else entity
        notes.step1, notes.step2 = steps.get("step 1", ""), step2
        notes.thoughts.append(f"{notes.step1 or 'Step 1'} -> {notes.bridge}")
    queries = follow_ups(question, notes)
    left = tools.budget_left()
    if (not notes.rewritten and notes.step2 and f"{notes.bridge} {notes.step2}" in notes.queries
            and left["llm_calls"] >= 3 and left["search_calls"] >= 2):
        query = rewrite_query(question, notes, tools)
        if not is_unknown(query) and query not in notes.queries:
            return query
    return queries[0]


# ======================================================================================================
# (b) should_stop
# ======================================================================================================
def recheck_bridge(notes: Notes, tools) -> None:
    """Hop 1 again for a guessed bridge (almost always wrong): the step-1 question, just searched on its own,
    is answered over all passages so far. A different short answer replaces the bridge, also inside step 2."""
    notes.rechecked = True
    found = final_answer(ask(tools, ANSWER_PROMPT, notes, ANSWER_TOKENS, hop1=True, question=notes.step1,
                             rule=UNKNOWN_RULE, hint=""))
    if is_unknown(found) or len(found.split()) > 8 or same_name(found, notes.bridge):
        return
    notes.step2 = notes.step2.replace(notes.bridge, found) if notes.bridge in notes.step2 else ""
    notes.bridge = found
    notes.thoughts.append(f"{notes.step1} -> {found}")


def should_stop(question: str, notes: Notes, tools) -> bool:
    """Stop when the budget is nearly gone, when the LLM can answer from the passages (the answer is kept for
    answer()), or when there is no new query left to try. Right after the step-1 search, re-check the bridge
    instead of answering. An answer no shown passage ties to the bridge (often from the LLM's memory or an
    unrelated passage) is only kept as a fallback, and the search goes on."""
    left = tools.budget_left()
    # 3 LLM calls = this answer attempt + next_query (if needed) + the final answer.
    if left["search_calls"] == 0 or left["llm_calls"] < 3 or left["seconds"] < MIN_SECONDS:
        return True
    if not notes.bridge:
        return False  # every question is two-hop: always look for the bridge entity first
    if notes.queries[-1] == notes.step1 and not notes.rechecked:
        recheck_bridge(notes, tools)
        return not follow_ups(question, notes)
    attempt = attempt_answer(question, notes, tools, UNKNOWN_RULE)
    if not is_unknown(attempt):
        if grounded(attempt, notes):
            notes.answer = attempt
            return True
        notes.fallback = notes.fallback or attempt
    return not follow_ups(question, notes)


# ======================================================================================================
# (c) answer
# ======================================================================================================
ANSWER_PROMPT = """Answer the question using the passages below.

Passages:
{passages}
{hint}
Question: {question}

First reason in at most three short sentences: which passage answers the question, and what exactly does it say?
Then finish with one line "Answer: <short answer>", where the short answer is only a name, place, date or number, not a sentence.{rule}"""

UNKNOWN_RULE = ' If the passages do not contain the answer, finish with "Answer: unknown".'
GUESS_RULE = (" The question was written from passages like these, so a near match counts (for example a place with"
              ' the same name). Never finish with "unknown" or "none": if the passages are not conclusive, give your'
              " best guess from them.")
ANSWER_LINE = re.compile(r"answer\W*?:\W*(.+)", re.I)
ANSWER_TOKENS = 256  # room for the short reasoning before the answer line
NOT_BRIDGE = '\nThe answer is a fact about {bridge}, so it is not "{bridge}" itself.'
NOT_ECHO = '\nThe answer is not "{echo}": the question already names it.'
FORCE_PROMPT = """Answer the question using the passages below.

Passages:
{passages}
{hint}
Question: {question}

The passages may not state the answer exactly; give the most likely answer from them anyway. Reply with only the short answer (a name, place, date or number), with no explanation."""
FORCE_TOKENS = 32
NUMBER_HINT = "\nThe question asks for a date or a number, so the answer must be one (for example a year), not a name."
ASKS_NUMBER = re.compile(r"\bwhen (did|was|were|is|are|does|do|has|had)\b|\b(what|which) year\b|\bhow (many|old)\b", re.I)
NUMBER = re.compile(r"\d|\b(one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|twenty|hundred|thousand|"
                    r"million|billion|century|centuries)\b", re.I)


def hint(notes: Notes) -> str:
    return f"\nFirst step (already worked out): {notes.thoughts[-1]}" if notes.thoughts else ""


def is_bridge(answer_text: str, notes: Notes) -> bool:
    return bool(notes.bridge) and core(answer_text) == core(notes.bridge)


def grounded(answer_text: str, notes: Notes) -> bool:
    """True if a passage of the latest prompt names both the answer and the bridge entity."""
    return any(mentions_name(p, answer_text) and mentions_name(p, notes.bridge)
               for p in notes.last_context.split("\n\n"))


def echoes(answer_text: str, question: str, notes: Notes) -> bool:
    """An answer that is the bridge or something the question names is almost always wrong: the answer is a
    new fact about the bridge (no dev answer is named in its question)."""
    return is_bridge(answer_text, notes) or mentions_name(question, answer_text)


def final_answer(reply: str) -> str:
    """The short answer from the reply's last "Answer:" line; a reply that skipped the reasoning and is
    short enough to be an answer itself is taken as is."""
    lines = ANSWER_LINE.findall(reply)
    if lines:
        return clean_answer(lines[-1])
    return clean_answer(reply) if len(reply.split()) <= 8 else ""


def attempt_answer(question: str, notes: Notes, tools, rule: str, extra_hint: str = "") -> str:
    return final_answer(ask(tools, ANSWER_PROMPT, notes, ANSWER_TOKENS, question=question, rule=rule,
                            hint=hint(notes) + extra_hint))


CITE_PROMPT = """Question: {question}
Answer: {answer}

Which passage below states this answer to the question? Reply with the passage id only, for example [P000000].

{passages}"""
CITE_TOKENS = 16
CITE_CANDIDATES = 10
CITE_CHARS = 700  # per candidate passage: ten fit well inside the prompt limit


def unique(passages: list[Passage]) -> list[Passage]:
    seen = set()
    return [p for p in passages if not (p.doc_id in seen or seen.add(p.doc_id))]


def hop2_ranking(notes: Notes, answer_text: str) -> list[tuple[int, Passage]]:
    """(score, passage) for every hop-2 citation candidate, bridge searches first. Hop 2 contains the answer,
    usually names the bridge too, and is often titled after the bridge or the answer."""
    first = notes.results[0] if notes.results else []
    later = [p for res in notes.results[1:] for p in res]
    return [(3 * mentions(p, answer_text) + mentions(p, notes.bridge)
             + 2 * (same_name(p.title, notes.bridge) or same_name(p.title, answer_text)), p)
            for p in unique(later + first)]


def citation_excerpt(p: Passage, answer_text: str) -> str:
    """Keep a candidate's introduction, but if its answer mention is after the 700-character cut, also show
    a window around that mention. The citation judge cannot pick a passage based on text it never sees."""
    if len(p.text) <= CITE_CHARS:
        return p.text
    variants = [answer_text, re.split(r",\s*", answer_text)[0]]
    positions = [p.text.lower().find(v.lower()) for v in variants if v]
    positions = [pos for pos in positions if pos >= 0]
    if not positions or min(positions) < CITE_CHARS:
        return p.text[:CITE_CHARS]
    pos, intro = min(positions), p.text[:180]
    start = max(0, pos - 180)
    return intro + " ... " + p.text[start:start + CITE_CHARS - len(intro) - 5]


def choose_hop2(question: str, answer_text: str, notes: Notes, tools) -> str:
    """When several passages name the answer, one short LLM call picks the one that states it as the answer to
    the standalone second step (easier to check than the full question); its doc id, or "" if none."""
    ranked = [(s, -j, p) for j, (s, p) in enumerate(hop2_ranking(notes, answer_text)) if mentions(p, answer_text)]
    candidates = [p for *_, p in sorted(ranked, key=lambda t: t[:2], reverse=True)][:CITE_CANDIDATES]
    left = tools.budget_left()
    if len(candidates) < 2 or left["llm_calls"] == 0 or left["seconds"] < 1.5 * notes.slowest_llm + 3:
        return ""
    passages = "\n\n".join(f"[{p.doc_id}] {p.title}: {citation_excerpt(p, answer_text)}" for p in candidates)
    start = time.monotonic()
    try:
        reply = tools.llm(CITE_PROMPT.format(question=notes.step2 or question, answer=answer_text,
                                             passages=passages), max_tokens=CITE_TOKENS)
    except (PromptTooLong, LLMError, BudgetExhausted):
        return ""
    finally:
        notes.slowest_llm = max(notes.slowest_llm, time.monotonic() - start)
    named = [(reply.find(p.doc_id), p.doc_id) for p in candidates if p.doc_id in reply]
    return min(named)[1] if named else ""


def pick_citations(notes: Notes, answer_text: str, question: str, hop2: str = "") -> list[str]:
    """Cite one paragraph per hop: the best-scoring pair of passages from two different articles (hop 2 is
    the passage choose_hop2 picked, if any).

    Hop 1 names the bridge entity and is usually titled after something in the question. Ties go to the
    better-ranked passages (first search for hop 1, the bridge searches for hop 2)."""
    first = notes.results[0] if notes.results else []
    later = [p for res in notes.results[1:] for p in res]
    pool1 = unique(first + later)
    in_first = {p.doc_id for p in first}
    score1 = [2 * mentions(p, notes.bridge) + 2 * mentions_name(question, p.title) + (p.doc_id in in_first)
              for p in pool1]
    ranking = hop2_ranking(notes, answer_text)
    if hop2:
        ranking = [(s, p) for s, p in ranking if p.doc_id == hop2]
    score2, pool2 = [s for s, _ in ranking], [p for _, p in ranking]
    pairs = [(score1[i] + score2[j], -(i + j), p1, p2)
             for i, p1 in enumerate(pool1) for j, p2 in enumerate(pool2) if core(p1.title) != core(p2.title)]
    if not pairs:
        return [p.doc_id for p in pool2[:1]]
    _, _, hop1, hop2 = max(pairs, key=lambda t: t[:2])
    return [hop1.doc_id, hop2.doc_id]


MONTH = r"(?:January|February|March|April|May|June|July|August|September|October|November|December)"
ADMIN_UNIT = re.compile(r"\b(county|parish|district|province|township)\b", re.I)
NUMBER_WORDS = ("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen "
                "seventeen eighteen nineteen twenty").split()
# The scorer deletes ASCII punctuation ("2-5" -> "25") and keeps other dashes, while gold ranges are spaced
# ("18 - 20", "August 2 -- 5"), so a dash between two numbers becomes a space.
DIGIT_DASH = re.compile(r"(?<=\d)\s*[-\u2010-\u2015\u2212]+\s*(?=\d)")
ORDINAL = re.compile(r"\b\d+(?:st|nd|rd|th)\b", re.I)
ACRONYM = re.compile(r"[A-Z][A-Z.&]{1,7}")


def complete_answer(answer_text: str, question: str, notes: Notes) -> str:
    """The LLM often shortens what the passage says ("1979" for "October 15, 1979", "Walworth" for "Walworth
    County"), which costs F1. Restore the passage's form when it is unambiguous: a bare year becomes the one
    full date with that year in the passages naming the bridge (unless the question asks for a year), and a
    short name gains the County/Parish/... suffix the question asks for, and a small number the passages only
    spell out ("13" for "thirteen") is spelled out too. Likewise, retain a unique year range or age threshold
    stated in the passages, reduce a population-ranking answer to its ordinal, and expand an acronym only
    when a retrieved passage explicitly defines "Full Name (ACRONYM)"."""
    passages = notes.last_context.split("\n\n")
    units = {u.title() for u in ADMIN_UNIT.findall(question)}
    if ACRONYM.fullmatch(answer_text):
        word = r"[A-Z][A-Za-z&.-]*"
        pattern = rf"\b({word}(?:\s+(?:of|the|and|for|{word})){{1,8}})\s*\(\s*{re.escape(answer_text)}\s*\)"
        all_passages = [p.title + " " + p.text for p in notes.passages.values()]
        found = {m.group(1).strip() for t in all_passages for m in re.finditer(pattern, t)}
        if len(found) == 1:
            return found.pop()
    if (re.search(r"\bwho\b", question, re.I)
            and re.search(r"\b(minister|governor|mayor|secretary|president)\b", question, re.I)):
        pattern = rf"\b(?:Hon\.?|Honourable)\s+{re.escape(answer_text)}\b"
        found = {m.group(0) for t in passages for m in re.finditer(pattern, t, re.I)}
        if len(found) == 1:
            return found.pop()
    time_range = r"\d+(?:\.\d+)?\s+(?:to|[-\u2010-\u2015])\s+\d+(?:\.\d+)?\s+(?:(?:million|billion|thousand)\s+)?years ago"
    if re.search(r"\bwhen\b", question, re.I) and re.fullmatch(time_range, answer_text, re.I):
        pattern = rf"\b(?:about|approximately)\s+{re.escape(answer_text)}\b"
        found = {m.group(0) for t in passages for m in re.finditer(pattern, t, re.I)}
        if len(found) == 1:
            return found.pop()
    if re.search(r"\bcompar(?:e|ed|ing)\b", question, re.I) and re.fullmatch(r"[A-Za-z]+est", answer_text):
        pattern = rf"\bone of the\s+{re.escape(answer_text)}\b"
        found = {m.group(0) for t in passages for m in re.finditer(pattern, t, re.I)}
        if len(found) == 1:
            return found.pop()
    if re.search(r"\b(rank|ranking)\b", question, re.I):
        ordinal = ORDINAL.search(answer_text)
        if ordinal:
            return ordinal.group(0)
    if re.search(r"\bhow old\b", question, re.I) and re.fullmatch(r"\d{1,3}", answer_text):
        pattern = rf"\b{answer_text}\s+(?:or|and)\s+(?:older|over)\b"
        found = {m.group(0) for t in passages for m in re.finditer(pattern, t, re.I)}
        if len(found) == 1:
            return found.pop()
    if re.fullmatch(r"\d{1,2}", answer_text) and int(answer_text) < len(NUMBER_WORDS):
        word, digits = NUMBER_WORDS[int(answer_text)], rf"(?<![\d.,]){answer_text}(?![\d]|[.,]\d)"
        spelled = any(re.search(rf"\b{word}\b", t, re.I) for t in passages)
        return word if spelled and not any(re.search(digits, t) for t in passages) else answer_text
    if re.fullmatch(r"\d{4}", answer_text) and not re.search(r"\byears?\b", question, re.I):
        year = answer_text
        ranges = [
            rf"\bbetween\s+{year}\s+and\s+\d{{4}}\b",
            rf"\bfrom\s+{year}\s+to\s+\d{{4}}\b",
            rf"\b{year}\s+(?:to|[-\u2010-\u2015])\s+\d{{2,4}}\b",
        ]
        found = {m.group(0) for t in passages for pattern in ranges for m in re.finditer(pattern, t, re.I)}
        if len(found) == 1:
            return found.pop()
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
    """Reuse the answer should_stop found, otherwise make a final best-guess call (an earlier fallback answer
    wins over a guess no passage ties to the bridge); cite one paragraph per hop.

    An answer that is just the bridge entity, or something the question already names, is almost always wrong
    (the answer is a new fact about the bridge), so the LLM is asked once more over the same passages, and its
    reply is kept only if it is a real, different answer. The same goes for a question asking for a date or
    number answered with a name. Reasoning first makes the LLM strict, so a refusal gets one last call that
    asks for the most likely answer (a date or number, if the question wants one) without reasoning. A refusal
    scores 0, so one that remains is replaced by the bridge entity, which is sometimes right."""
    final = notes.answer or attempt_answer(question, notes, tools, GUESS_RULE)
    if notes.fallback and not notes.answer and (is_unknown(final) or not grounded(final, notes)):
        final = notes.fallback
    if echoes(final, question, notes) and tools.budget_left()["llm_calls"] > 0:
        extra = NOT_BRIDGE.format(bridge=notes.bridge) if is_bridge(final, notes) else NOT_ECHO.format(echo=final)
        retry = attempt_answer(question, notes, tools, GUESS_RULE, extra)
        if not is_unknown(retry) and not echoes(retry, question, notes):
            final = retry
    number_hint = NUMBER_HINT if ASKS_NUMBER.search(question) else ""
    if number_hint and not is_unknown(final) and not NUMBER.search(final) and tools.budget_left()["llm_calls"] > 0:
        retry = attempt_answer(question, notes, tools, GUESS_RULE, NUMBER_HINT)
        if NUMBER.search(retry):
            final = retry
    if is_unknown(final) and tools.budget_left()["llm_calls"] > 0:
        forced = final_answer(ask(tools, FORCE_PROMPT, notes, FORCE_TOKENS, question=question,
                                  hint=hint(notes) + number_hint))
        if not is_unknown(forced) and not echoes(forced, question, notes):
            final = forced
    if is_unknown(final):
        final = notes.bridge or notes.top_title()
    else:
        final = DIGIT_DASH.sub(" ", complete_answer(final, question, notes))
    gather_evidence(question, notes, tools)
    hop2 = choose_hop2(question, final, notes, tools)
    return {"answer": final, "citations": pick_citations(notes, final, question, hop2)}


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
        return {"answer": notes.answer or notes.fallback or notes.bridge or notes.top_title(),
                "citations": pick_citations(notes, notes.answer, question)}
