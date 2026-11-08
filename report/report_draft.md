# COL764 Assignment 4: Iterative Retrieval for Multi-hop QA

**TODO: your name (2023EE31219)**

> DRAFT. Numbers marked TODO are filled in from the final dev run. Final PDF must be at most 2 pages.

## 1. Single-shot vs. iterative (dev set, 300 questions)

| System | Exact match | Answer F1 | Evidence F1 | S | Mean search calls | Mean LLM calls |
|---|---|---|---|---|---|---|
| B1 (single-shot baseline) | 0.1400 | 0.2110 | 0.3717 | 0.2431 | 1.00 | 1.00 |
| Our agent | TODO | TODO | TODO | TODO | TODO | TODO |

<!-- Reference points while drafting: first iterative version (v1) scored EM 0.3100, F1 0.4110, evF1 0.5617,
S 0.4411, 2.35 searches, 2.66 LLM calls; identical on the live leaderboard. -->

## 2. Design

**Why one search is not enough.** A BM25 analysis of the dev set (no LLM) showed that the question alone
retrieves the hop-1 gold paragraph in 77% of questions (top 5) but the hop-2 paragraph in only 23%: the
hop-2 paragraph is about the bridge entity, which the question never names. With the gold bridge entity
added to the query, hop-2 recall rises to 58–68%, so the agent's job is mainly to find the bridge.

**`next_query`.** After searching the question (k = 10), one LLM call decomposes it in a fixed format
(`Step 1 / Entity / Step 2`, one in-prompt example): the bridge entity read from the passages, and the second
hop rewritten as a standalone question with the entity filled in. The next query is the bridge plus that
standalone question; if needed, a third query is the bridge plus the original question. Replaying the LLM's
real bridges through BM25 showed the standalone form retrieves both gold paragraphs (together with the first
search) in 59% of questions vs. 53% for bridge + question. TODO: confirm after the LLM run.

**`should_stop`.** After each second-hop search the LLM tries to answer from the passages, with explicit
permission to reply "unknown". A real answer stops the loop (and is reused, so stopping costs no extra call);
"unknown" or a refusal triggers the next query. The loop also stops when no new query is left, or when fewer
than 3 LLM calls, no searches, or under 15 s remain. On average the agent uses TODO searches and TODO LLM calls.

**`answer`.** If no attempt succeeded, a final call asks for a best guess. A remaining refusal is replaced by
the bridge entity (refusals always score 0). Citations are chosen without the LLM: we score every pair of
retrieved paragraphs from different articles. The hop-1 paragraph should name the bridge and be titled after
something in the question; the hop-2 paragraph should contain the answer and name or be titled after the
bridge or the answer. Replayed on the same evidence, this raised evidence F1 from 0.562 to 0.593.

**What did not help.** Treating an answer that merely repeats the bridge entity as "unknown" and searching
again *lowered* answer F1 (0.411 → 0.397). In those cases the bridge itself was usually wrong (e.g. the wrong
"Ottawa"), so more searching with the same bridge found nothing better. In the same run, telling the model
*never* to answer "unknown" made it answer "unknown" more often than a neutral "give your best guess".

## 3. Error analysis

TODO: pick 10 wrong dev questions from the final run's `review.jsonl` and label each:
(i) bridge entity not found, (ii) stopped too early, (iii) evidence retrieved but answered wrongly,
(iv) answer correct but marked wrong (format/alias), (v) other.

| Category | Count (of 10) |
|---|---|
| (i) bridge not found | TODO |
| (ii) stopped too early | TODO |
| (iii) evidence retrieved, wrong answer | TODO |
| (iv) correct but marked wrong | TODO |
| (v) other | TODO |

Candidate examples seen while developing (re-check against the final run):
- *Bridge not found*: "Which region is the city served by CIWW located?" The model chose Ottawa, Ontario;
  the gold bridge is Ottawa, Kansas (gold answer Franklin County).
- *Correct but marked wrong*: answers with less precision than the gold, e.g. "1940" vs "5 August 1940",
  "Vernon" vs "Vernon County" (partial credit only).

## 4. AI-use disclosure and code provenance

TODO (write in your own words, following the course policy): state which AI tools were used and for what
(e.g. an AI coding assistant in Cursor for implementing and debugging `agent.py`, writing the analysis
scripts in `scripts/`, and drafting this report), and that all design decisions and numbers were checked
against your own runs. The `a4/` package, `run_dev.py` and the baseline are the course starter code.
