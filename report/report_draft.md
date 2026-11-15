# COL764 Assignment 4: Iterative Retrieval for Multi-hop QA

**TODO: your name (2023EE31219)**

> DRAFT. Numbers marked TODO are filled in from the final dev run. Final PDF must be at most 2 pages.

## 1. Single-shot vs. iterative (dev set, 300 questions)

| System | Exact match | Answer F1 | Evidence F1 | S | Mean search calls | Mean LLM calls |
|---|---|---|---|---|---|---|
| B1 (single-shot baseline) | 0.1400 | 0.2110 | 0.3717 | 0.2431 | 1.00 | 1.00 |
| Our agent | 0.3100 | 0.4337 | 0.5817 | 0.4633 | 2.32 | 2.63 |

<!-- Agent row = v4 (leaderboard, Nov 9); replace with the final version's numbers. First iterative version (v1):
EM 0.3100, F1 0.4110, evF1 0.5617, S 0.4411, 2.35 searches, 2.66 LLM calls; identical on the live leaderboard. -->

<!-- Log for the final write-up (Nov 10).
Leaderboard (300): v6 0.4776; v7 0.4856 (echo retry); v9 0.5002 (EM 0.3933, F1 0.4744, evF1 0.6033, 3.96 / 2.82 calls).
v9 = every answer call reasons first ("which passage answers, what does it say", <= 3 sentences) and ends with
"Answer: ...". Changes 40/100 answers (10 better, 12 worse locally; +0.015 S on 300). Its failure mode: with
reasoning, the model notices MuSiQue's composition slips (Erin Stewart's New Britain, CT vs the island of New
Britain) and refuses even the best-guess call: 18/40 guess calls refused (v7: 13/39).
v10 = guess rule says a near match counts and never to finish with "unknown": first 100 questions S 0.4809 -> 0.5219
(answer F1 0.456 -> 0.506), 6 answers better, 0 worse; only the guess calls changed. Contrast with v2, where
"never answer unknown" without reasoning made refusals more frequent.
Did not help (first 100 questions, same cached evidence):
 * reasoning line in the decomposition: 15-question pilot, 1 bridge fixed, 3 broken (step 1 drifts or over-thinks).
 * gated bridge re-check (first attempt "unknown" -> search step 1, answer it alone, replace the bridge): S 0.5219 ->
   0.5118. Step-1 answers are over-specific ("Madison, Wisconsin" for "Wisconsin") or drift ("Onionhead").
 * passage-free own-knowledge call when the final guess still refuses: 1 of 16 gets partial credit (4B model).
 * citing passages the reasoning names: no gain (only 85 of 138 named ids are gold).
Local S, first 100 / held-out q100-199 (v9 implied 0.5099 on q100-299 from the leaderboard):
v12 = re-check a guessed bridge (no passage of search 1 names it): 0.5344 / -.
v13 = + date/number questions answered with a name are asked again (NUMBER_HINT): 0.5424 / 0.5364.
v14 = + after a failed step-2 search the LLM writes its own keyword query (search 3; bridge + question moves to
    search 4); dashes between numbers become spaces (gold ranges are spaced, "18 - 20"): 0.5593 / 0.5449.
    Offline: the LLM query puts the hop-2 paragraph in the prompt for 40 of 83 unknown-path questions vs 36.
Did not help (Nov 10):
 * reversed passage order, support tie-break, LLM judge between two answers, 3-order vote: +0.7..1.4 F1 per 100,
   noise level, extra calls.
 * step-2 question as an extra hint line in the answer prompt (paired replay of 97 first attempts): -1.8 F1.
 * BM25 query variants (bridge alone, bridge without ", State" qualifier, step 2 alone): within +-2 of 200.
 * second LLM query instead of bridge + question as search 4 (v15): 0.4789 / 0.5470. The bridge + question
   results are what lets the forced guess succeed; the extra query also took the bridge-retry call.
 * citation picker weights, fuzzy answer match, a third citation: within +-2.5 evidence-F1 points of 200
   (a third citation -15). Ceiling if every retrieved gold paragraph were cited: 168 vs 123 of 200.
 * spare 5th search for citations (bridge + answer, answer alone, answer + question): evidence F1 -1.5..-4.5 of 200.
 * decomposition told the entity is of the kind step 1 asks for and never named in the question, plus a second
   (country) example: right bridges 66 -> 62 of 100 (4 fixed, 8 broken: 'Canada' for Nova Scotia, 'Connecticut'
   for New Britain, 'Spain' for Seville; the example pulls answers up to country level).
 * forced guess refuses in 26 of 200 (fallback F1 0.06), but only 5 have two LLM calls left for another query.
Leaderboard (300): v14 0.5387 (EM 0.4267, F1 0.5176, evF1 0.6233, 4.33 / 3.26 calls), rank 2 on Nov 11.
v16 = search the question's capitalized names before the decomposition (finds hop 1 for 24 of the 55 questions
    whose first search misses it), shown only to hop-1 prompts: right bridges 66 -> 72 of the first 100, but S
    0.5593 -> 0.5524: the extra passages reword the decomposition of questions that did not need them.
v17 = the names search only when no search-1 passage is titled after something the question names (61 of 300;
    38 of them are real search-1 misses): 0.5917 / 0.5509 (evidence F1 0.615 -> 0.645 and 0.620 -> 0.650).
Leaderboard (300): v17 0.5492 (EM 0.43, F1 0.5252, evF1 0.645, 4.43 / 3.22 calls), rank 2 on Nov 11. Local v17 on
    all 300: 0.5522 (q200-299 0.5140). Held-out estimate (q100-299) v14 0.5284, v17 0.5280.
v17 loss map (300): bridge right + hop 2 shown 174 q (F1 0.715), bridge right + hop 2 not shown 54 (0.307),
    bridge wrong + hop 2 not shown 40 (0.129), bridge wrong + hop 2 shown 32 (0.388).
    No dev answer is named in its question, yet 10 final answers were (F1 0.05), and 49 equalled the bridge (0.14).
v18 = an answer named in the question is re-asked like a bridge answer; a refused best guess gets one more call
    without reasoning ("the most likely answer"): S 0.5522 -> 0.5610 on all 300 (5 better, 1 worse, 34 new calls).
    Most forced calls still refuse: the hop-2 paragraph was never retrieved.
 * a bridge answer in should_stop -> keep searching instead of stopping: 0.5610 -> 0.5586 (loses partial
   answers such as 'CNBC' -> 'NBC'; the wrong ones stay wrong).
Leaderboard (300): v18 0.5563 (EM 0.4367, F1 0.5333, evF1 0.6483, 4.43 / 3.34 calls), rank 4 on Nov 12.
 * relation words added to the bridge + step-2 search (BM25 replay): hop 2 found +5 / -3 of 300.
 * v20 = after an unknown first attempt, search step 1 and re-answer it (bridge re-check): 0.5610 -> 0.5348.
   6 bridges fixed (no F1 gained), 5 broken; most of the loss (-8.3 F1) is in questions whose bridge did not
   change: the extra call and search displace the later steps the final guess relies on (as in v15).
 * v21 = 9,000 instead of 6,000 characters of passages for the final answer calls (hop 2 in the last prompt
   200 -> 212 of 300): 0.5610 -> 0.5474. Extra passages distract the 4B model ('Samuel Maoz' -> 'Jacques
   Audiard'). Prompts use ~1,570 tokens (median) of the 3,000 allowed.
 * passages naming the bridge first, or ranked by step-2 word overlap (BM25 replay, same budget): hop 2 in the
   prompt within +-3 of 200; the rank-interleaved context is already as good.
v22 = an answer from should_stop is accepted only if a shown passage names both it and the bridge; otherwise it is
    kept as a fallback and the search goes on (a later answer replaces it only if grounded): S 0.5610 -> 0.5671
    (8 answers changed: 3 better, 1 worse; first answers: grounded F1 0.735, not grounded ~0.43).
Leaderboard (300): v22 0.5694 (EM 0.45, F1 0.5497, evF1 0.6483, 4.52 / 3.68 calls), rank 1 on Nov 12.
Overfitting check, local S on q0-99 / q100-199 / q200-299 (q200-299 untouched until v17):
    v17 0.5917 / 0.5509 / 0.5140; v18 0.6007 / 0.5554 / 0.5270; v22 0.5985 / 0.5757 / 0.5270.
v23 = "the state / country / province" in the question cuts a "Place, Region" bridge to the region, also in
    step 2 ("Spearfish, South Dakota" -> "South Dakota"; 9 of 10 such dev bridges have the region as the gold):
    0.5995 / 0.5877 / 0.5270 (5 answers changed, none worse).
v25 = a 1-2 digit answer the shown passages only spell out ("13" for "thirteen") is spelled out: 1 answer, +1 F1.
v26 = a date/number question still refused goes straight to the forced call, told a date or number is wanted
    (the number retry with reasoning refused again in 9 of 12): 0.6035 / 0.5877 / 0.5350; all 300: 0.5754.
Did not help (Nov 12):
 * a bridge the question names treated as guessed (step-1 re-check), v24: 2 right answers broken, none fixed.
 * an answer equal to the bridge's head ('Albuquerque' for 'Albuquerque, New Mexico') re-asked: 3 cases, 2 partial.
 * citing passages the answer's reasoning names (score bonus): +2.5 evidence-F1 points of 300 at best.
 * wrong-bridge signal "no passage naming the bridge is titled after / names the question's words": 12 right,
   13 wrong; hop-1 cut by the decomposition's context limit: 2 of 300.
Leaderboard (300): v26 0.5724 (EM 0.45, F1 0.5530, evF1 0.65, 4.51 / 3.61 calls), rank 3 on Nov 14 (top two
    0.5896 and 0.5798 with 5.2-5.5 LLM calls per question).
v29 = when several retrieved passages name the final answer, one short LLM call (step-2 question + answer, at most
    ten 700-character candidates) picks the hop-2 citation: answers unchanged, evidence F1 +0.015 / +0.005 / +0.03
    (hop 2 cited 151 -> 161 of 300 offline; 15 better, 3 worse); all 300: 0.5754 -> 0.5787.
Did not help (Nov 14):
 * second opinion (v27): the step-2 question answered on its own agrees with the first answer 135 of 171 times;
   on the 14 disagreements either side is right as often (override +0.4 F1, majority with a short third
   call -0.5: the third call sides with the first answer).
 * query2doc (LLM-written pseudo-passage as hop-2 query): finds hop 2 less often than bridge + step 2
   (150 vs 171 of 227), and replacing the LLM keyword query with it nets +1 of 136.
 * BM25 here has no stemming: adding inflections to the follow-up queries finds hop 2 -7; dropping question
   words finds it +7 / -0 (BM25 replay) but end to end (v28) S 0.5754 -> 0.5631 (reading accuracy with hop 2
   shown 0.733 -> 0.712: the reshuffled passages distract more).
 * LLM-picked hop-1 citation (step-1 question): 6 better, 18 worse; the title heuristic is already good.
Leaderboard (300): v29 0.5757 (EM 0.45, F1 0.5530, evF1 0.6667 - best evidence F1 on the board, 4.51 / 4.00 calls).
v29 loss map (300): bridge right + hop 2 shown 174 q (F1 0.737, 45.8 lost), bridge right + hop 2 not shown 54
    (0.353, 34.9), bridge wrong 72 (52.4). Zero-F1 answers 112; partial credit loses only 21 F1 in total.
Did not help (Nov 14, evening):
 * decomposition that first copies the question's phrase for the entity ("the birthplace of Lou Yun"): bridges
   5 fixed, 8 broken of 100 (the 4B model copies the example's phrase).
 * rewrite-query instruction as keywords + synonyms: hop 2 newly found 10 vs 13 of 136; as the start of the
   sentence stating the answer: 15 vs 13 (noise).
 * citing a same-article sibling of the hop-2 pick third (the corpus has near-duplicate paragraphs): -0.3.
 * dropping answer words the question contains: -7.7 F1. Hyphens: gold uses both "6th-century" and "warm - summer".
 * an always-on step-1 search: finds the missing hop-1 paragraph for 8 of the 30 wrong bridges that lacked it.
 * order vote: the 151 answers that stopped the search re-asked with the passages reversed: 125 agree, 12 refuse,
   14 differ (either side right as often: override -0.23 F1; override when B is grounded -0.23, when more
   passages name B -2.07). Agreement does flag reliability (A right 78% when agreeing, ~40% otherwise), but
   the other 149 questions have no LLM calls to spare for a vote.
 * v30 = that agreement as a stop gate (an answer that changes or turns "unknown" with the passages reversed
   is only a fallback, and the search goes on): 0.5997 / 0.5887 / 0.5433, all 300 0.5787 -> 0.5772; 5 answers
   changed (2 better, 3 worse). The continued search mostly ends at the same answer.
 * v31 = a bridge the question names -> decomposition asked once more ("the entity is not X"); a bare decade
   answer ("1970s") only a fallback: 0.5999 / 0.5887 / 0.5410 (v29 0.6065 / 0.5887 / 0.5410). The re-asked
   decompositions fixed none of the echoed bridges' answers and broke one ('Frances Bavier' -> 'Bea Smith');
   the decade answers stayed after the extra searches.
Full handout/harness audit (Nov 15): no extra tool, scoring or budget affordance was overlooked. A pre-answer
   LLM passage selector picked the exact hop-2 gold paragraph 131 of 192 times when it was shown, but answering
   from only that paragraph changed 93 answers (29 better, 64 worse; -32.8 F1): equivalent/distractor paragraphs
   and single-passage refusals dominate. A focused re-read of passages named in the model's reasoning was also
   negative (-31 to -35 F1). Qwen /no_think on the 41 forced calls: 1 better, 1 worse, net -0.43 F1.
v32 = deterministic answer completion from retrieved evidence: population-ranking answers keep only the ordinal;
   a bare year gains its unique range; a "how old" answer gains its unique "or older" threshold. Exactly 4 dev
   answers change, all better: +2.6 answer-F1 points; 0.6193 / 0.5967 / 0.5410, all 300 0.5857.
v33 = additionally expand an all-caps acronym only from an explicit "Full Name (ACRONYM)" definition in a
   retrieved passage: ABC -> American Broadcasting Company (+1 F1); CSIC/FBI expansions score identically via
   aliases. No regressions: 0.6273 / 0.5967 / 0.5410; all 300 0.5883.
Further audit probes: a short verifier for 120 rationales with contrast/multiple numbers was 1 better, 5 worse
   (-1.61 F1); a forced retry for 26 persistent bridge/question echoes was 3 better, 8 worse (-5.09).
v34 = citation excerpts retain the article introduction but center the remaining characters around a late answer
   mention, rather than hiding it after the 700-character cut. Answers unchanged; one extra hop-2 citation, no
   regressions: 0.6273 / 0.5977 / 0.5410; all 300 0.5887. -->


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
search) in 59% of questions vs. 53% for bridge + question. Switching to this order (together with the
refusal fallback below) raised answer F1 from 0.411 to 0.434.

**`should_stop`.** After each second-hop search the LLM tries to answer from the passages, with explicit
permission to reply "unknown". A real answer stops the loop (and is reused, so stopping costs no extra call);
"unknown" or a refusal triggers the next query. The loop also stops when no new query is left, or when fewer
than 3 LLM calls, no searches, or under 15 s remain. On average the agent uses 2.32 searches and 2.63 LLM calls.
Every LLM call goes through one helper that halves the passages on `PromptTooLong`, skips the call when one as
slow as the slowest so far could overrun the 60 s limit, and reads a server error as "unknown": a slow or
failing server then costs answer quality instead of the whole question (tested with a simulated 16 s/call server).

**`answer`.** If no attempt succeeded, a final call asks for a best guess. A remaining refusal is replaced by
the bridge entity (refusals always score 0). Citations are chosen without the LLM: we score every pair of
retrieved paragraphs from different articles. The hop-1 paragraph should name the bridge and be titled after
something in the question; the hop-2 paragraph should contain the answer and name or be titled after the
bridge or the answer. Replayed on the same evidence, this raised evidence F1 from 0.562 to 0.593.

**What did not help.** Treating an answer that merely repeats the bridge entity as "unknown" and searching
again *lowered* answer F1 (0.411 → 0.397). In those cases the bridge itself was usually wrong (e.g. the wrong
"Ottawa"), so more searching with the same bridge found nothing better. In the same run, telling the model
*never* to answer "unknown" made it answer "unknown" more often than a neutral "give your best guess".
Re-ordering the passages in the answer prompt (bridge-mentioning first, or by overlap with the second step)
did not help either: the share of prompts holding both gold paragraphs stayed at 50–54% (52.7% for our
rank-interleaved order). A missing hop-2 paragraph was usually never retrieved (31% of questions after two
searches) rather than cut from the prompt (6%).

## 3. Error analysis

TODO: run `python scripts/error_labels.py runs/<final-run>` (seeded random sample of 10 wrong answers, with a
suggested category and the evidence for each), check every label by hand, and fill in the table.
Categories: (i) bridge entity not found, (ii) stopped too early, (iii) evidence retrieved but answered wrongly,
(iv) answer correct but marked wrong (format/alias), (v) other.

<!-- Suggested labels over all 206 wrong answers of the citation version (v3), for context: (i) 35%,
(iii) 28%, (iv) 17%, (ii) 11%, (v) hop-2 paragraph never retrieved despite the right bridge 9%. -->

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
