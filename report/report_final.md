# COL764 Assignment 4: Iterative Retrieval for Multi-hop QA

**Entry number: 2023EE31219**

## 1. Single-shot vs. iterative

The following results are on all 300 public development questions.

| System | Exact match | Answer F1 | Evidence F1 | Score S | Mean searches | Mean LLM calls |
|---|---:|---:|---:|---:|---:|---:|
| B1 single-shot baseline | 0.1400 | 0.2110 | 0.3717 | 0.2431 | 1.00 | 1.00 |
| Final iterative agent | 0.4767 | 0.5703 | 0.6700 | 0.5902 | 4.51 | 3.99 |

## 2. Design

The main difficulty is that the original question normally retrieves the first supporting paragraph but does
not name the entity needed to retrieve the second one. My agent therefore begins with the required raw-question
BM25 search and asks the LLM to decompose the question into a first-hop question, a bridge entity, and a
standalone second-hop question. If the first results do not contain an article title mentioned in the question,
the agent first performs a small names-only search to improve first-hop recall. It then searches using the bridge
and the standalone second-hop question. If this does not provide an answer, the LLM writes one short keyword
query for the missing fact, followed by a final broader bridge-plus-original-question search when budget permits.
Retrieved passages are deduplicated and interleaved across searches so that both early and recent evidence are
represented in the prompt.

After each main second-hop search, `should_stop` asks for an answer while explicitly allowing `unknown`.
A supported answer stops the loop and is reused; an answer that is not tied to the bridge is retained only as a
fallback while retrieval continues. The loop also stops conservatively when searches, LLM calls, or wall-clock
time are nearly exhausted. For the final answer, the model first identifies the relevant passage and then emits
one short name, place, date, or number. Refusals receive a final best-guess attempt, while simple deterministic
rules repair a few unambiguous forms such as written-out small numbers, date ranges, age thresholds,
passage-stated qualifiers, and explicitly defined acronyms.

The evidence output contains one paragraph for each hop. Candidate pairs are scored using bridge and answer
mentions, article titles, and retrieval order. When several passages contain the answer, a small final LLM call
selects the paragraph that actually states the answer to the standalone second-hop question.

One unsuccessful experiment was increasing the answer context from 6,000 to 9,000 characters. Although this
placed the gold second-hop paragraph in 12 additional prompts, the extra distractors reduced score from 0.5610
to 0.5474 in that experiment. Passage reordering and broader answer-verification calls were similarly noisy, so
the final system keeps a compact, rank-interleaved context.

## 3. Error analysis

I inspected a stratified sample of ten imperfect development answers: four from questions 0--99 and three from
each remaining hundred.

| Category | Count |
|---|---:|
| (i) Bridge entity not found | 4 |
| (ii) Stopped too early | 0 |
| (iii) Evidence retrieved but answered wrongly | 2 |
| (iv) Essentially correct but format/alias mismatch | 3 |
| (v) Other: second-hop evidence never retrieved | 1 |

A bridge failure occurred for the question about the country in which *Himmelblå* aired. The agent selected
Sweden rather than Norway, so it followed the wrong chain and returned 1523 instead of 1814. This illustrates
that retrieving a relevant paragraph is insufficient when the decomposition resolves an ambiguous relation
incorrectly. In another example, the agent correctly found Justin Bieber as the bridge and had the supporting
paragraph for the release of *Flatline* in its final prompt, but selected 23 December 2013 rather than
2 January 2014. Here retrieval succeeded and the remaining error was passage interpretation. The three
format-related cases were semantically close but over-specific or differently inflected, such as
"Warner Bros. Records" versus "Warner Bros."

## 4. AI-use disclosure and provenance

I used Cursor's AI coding assistant while implementing and debugging `agent.py`, writing local analysis scripts,
suggesting experiments, and drafting and formatting this report. I ran the experiments, checked their outputs,
and made the final design decisions using the public development set. The `a4/` package, dataset interface,
`run_dev.py`, submission utilities, and B1 baseline were supplied by the course; my submitted work is the agent
logic and this report.
