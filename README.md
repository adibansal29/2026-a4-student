# Iterative Retrieval for Multi-hop Question Answering

COL764 Assignment 4 starts from a single-search QA baseline. This project
implements an agent that **searches, identifies an intermediate entity, and
searches again** before returning an answer with supporting passage IDs.

For a question such as "Who is the spouse of the director of Titanic?", the
agent needs to find the director first, then search for a fact about that
person. The bridge entity is inferred from retrieved evidence at runtime;
the agent does not contain a table of stored answers.

The problem statement and tool restrictions are in the
[assignment handout](docs/COL764_A4_handout.pdf).

## What was implemented

- **Question decomposition:** infer a first-hop question, a bridge entity and
  a standalone second-hop question from the retrieved passages.
- **Adaptive retrieval:** search for missing names, recheck unsupported bridge
  guesses, rewrite failed searches and fall back to broader queries.
- **Evidence management:** deduplicate passages and interleave results across
  searches so both hops are represented in a bounded context.
- **Stopping and recovery:** allow an explicit `unknown` answer, keep useful
  fallbacks, reduce context after oversized prompts and respect remaining time.
- **Answer refinement:** detect answers that merely echo the question/bridge;
  complete short dates, names or units only when the passages support it.
- **Citations:** rank evidence for both hops and, when several passages name
  the answer and budget permits, use a short LLM call to select hop-2 support.

## Agent workflow

```text
Question -> initial BM25 search -> decomposition / bridge check
         -> bridge + second-hop search -> answerability check
         -> query rewrite or broader search if evidence is insufficient
         -> short answer + supporting document IDs
```

The control loop is implemented in [`agent.py`](agent.py):

- `Notes` stores passages, search history, the bridge and intermediate answers.
- `next_query()` decides what information is missing and builds the next search.
- `should_stop()` checks whether there is enough evidence or budget to continue.
- `answer()` produces the final answer and citations; `run()` coordinates the loop.

The limits are five searches, six LLM calls and 60 seconds per question, with
at most three scored citations. The code handles budget exhaustion and LLM
errors by returning the best available answer/evidence rather than retrying
without limit. These are course tool constraints, not claims that every answer
will be correct or grounded under every failure case.

## Setup and run

Use Python 3.12 or newer for the current agent and offline checks.

```sh
python -m venv .venv
# Windows (PowerShell): .\.venv\Scripts\Activate.ps1
# Linux/macOS: source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/test_agent_paths.py
```

The scripted control-flow checks need no LLM server or index. To run retrieval,
unpack the staff data bundle into `data/`, containing `corpus.jsonl`,
`dev.jsonl` and the prebuilt `bm25/` index. Then:

```sh
python run_dev.py --mock-llm --limit 5
```

This checks the end-to-end plumbing. Mock answers and their scores are not
quality measurements. For real evaluation, copy `config.example.json` to
`config.json`, set the staff endpoint/model/key, and run:

```sh
python run_dev.py --limit 50
```

The local config is ignored. `A4_LLM_BASE_URL`, `A4_LLM_MODEL`, `A4_LLM_API_KEY`
and `A4_TOKEN_COUNT` can override it. No credential is included in the example.

## Inspecting behavior and experiments

Each evaluation writes metrics, a worst-first answer review and tool traces
under `runs/`. The scripts in [`scripts/`](scripts/) analyze retrieval failures,
bridge selection, answer errors and citation choices. Replay tools help compare
prompt/query changes using saved traces. [`experiments/`](experiments/) contains
earlier agent variants; [`agent.py`](agent.py) is the primary implementation.

Offline tests cover successful bridge searches, guessed bridges, unknown
answers, citation choice, prompt limits, exhausted budgets and server failures.
Real answer quality still depends on retrieval coverage and the staff LLM.

The provided [`a4/`](a4/) package owns retrieval, tools, sandboxing and evaluation.
The [original starter guide](docs/STARTER_README.md) explains that infrastructure
in more detail. Reports, datasets, generated traces, local configuration and
submission archives stay outside the Git upload; the implementation and
evaluation code remain available.
