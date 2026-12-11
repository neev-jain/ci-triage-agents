# CI Triage Agents

A multi-agent system that triages failed CI runs. Given a build log, it classifies the failure,
identifies the root cause, and cites the exact log lines that prove it. A verifier agent rejects
any claim whose evidence doesn't hold up.

> Status: step 3 of 6 (baselines and evaluation). Results and a demo will appear here as the build progresses.

## Architecture

```
Failed CI run
   │
Log reducer            plain Python: strip noise, collapse repeats, fit a line budget
   │
Triage supervisor      local small model: classify, pick specialists
   ├── Test analyst    ┐
   ├── Build analyst   ├─ cloud model, run in parallel, each sees only its log slices
   └── Infra analyst   ┘
   │
Evidence verifier      code checks cited lines exist, LLM checks they support the claim
   │                   (rejects go back to specialists, max 2 retries; then human review)
Triage reporter        structured JSON report with confidence
```

## Why multi-agent?

To be filled in with measured results: single LLM call vs single agent vs multi-agent, compared on
evidence precision and recall, category accuracy, tokens and latency.

## Results

Evidence found in unseen repositories (`scripts/run_eval.py`, metrics in
[docs/decisions/003](docs/decisions/003-how-evidence-is-scored.md)):

| Setup | LLM calls / run | Hit rate | Evidence F1 | Made-up citations | Tokens / run | Latency / run |
|---|---|---|---|---|---|---|
| Keyword heuristic (no LLM) | 0 | | | | 0 | |
| Single LLM call | 1 | | | | | |
| Single agent + tools | | | | | | |
| Multi-agent (this) | | | | | | |

## Stack

LangGraph · openai SDK (Groq, Gemini) · Ollama (local models on a 4 GB GPU) · Groq free tier · Langfuse · Chroma ·
pytest · GitHub Actions. Total running cost: $0.

## Quick start

See [SETUP.md](SETUP.md) for full machine setup.

```bash
uv sync
cp .env.example .env   # add your keys
uv run --env-file .env python scripts/check_env.py
uv run pytest
```

## Log reducer

Raw CI logs are long (LogChunks median: ~1,600 lines) and mostly noise. The reducer is plain
Python, no LLM:

1. **Clean:** strip colour codes, timestamps and CI markers; keep only the final state of
   progress bars; drop blank lines.
2. **Compress:** fold exact repeats into one line with a count; fold runs of lines that differ
   only in numbers (counters, progress) into first line, marker, last line.
3. **Select:** fit a line budget, keeping the end of the log, windows around strong error lines,
   the first few lines, then windows around weak hints such as warnings.

Every kept line carries its **original line numbers**, so agents cite lines that exist in the raw
log and evidence is scored directly against human labels.

Measured on LogChunks (`scripts/measure_reducer.py`, budget 200 lines):

| View | Median size vs raw | Median tokens | Evidence lines kept | Cases with all evidence |
|---|---|---|---|---|
| Reduce only | | | | |
| Reduce + select | | | | |
| Last 200 lines (baseline) | | | | |

## Evaluation

```bash
# keyword baseline and one LLM call, on 20 dev cases spread across repositories
uv run --env-file .env python scripts/run_eval.py --pipelines heuristic single_call --limit 20
```

Each run saves every prediction and a summary under `results/runs/`. LLM replies are cached in
`.cache/llm/`, so rerunning the same sample costs no tokens. Fallback models are off during
evaluation so a run never mixes two models ([decision 002](docs/decisions/002-no-fallback-during-evaluation.md)).

## Data

Evaluated on public data only: [LogChunks](https://zenodo.org/records/3632351) (797 labeled CI logs,
CC-BY 4.0). Labels mark the chunk of text explaining each failure; `scripts/prepare_data.py`
locates each chunk's line range in its log and splits the data **by repository** (25% dev, 75%
eval), so evaluation always runs on projects the system has never seen.

```bash
uv run python scripts/prepare_data.py --zip /path/to/LogChunks.zip
uv run python scripts/measure_reducer.py
```
