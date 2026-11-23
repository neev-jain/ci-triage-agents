# CI Triage Agents

A multi-agent system that triages failed CI runs. Given a build log, it classifies the failure,
identifies the root cause, and cites the exact log lines that prove it. A verifier agent rejects
any claim whose evidence doesn't hold up.

> Status: step 1 of 6 (project setup). Results and a demo will appear here as the build progresses.

## Architecture

```
Failed CI run
   │
Log reducer            plain Python: strip noise, collapse repeats, mine templates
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

| Setup | Category accuracy | Evidence F1 | Tokens / run | Latency / run |
|---|---|---|---|---|
| Single LLM call | | | | |
| Single agent + tools | | | | |
| Multi-agent (this) | | | | |

## Stack

LangGraph · LiteLLM · Ollama (local models on a 4 GB GPU) · Groq free tier · Langfuse · Chroma ·
pytest · GitHub Actions. Total running cost: $0.

## Quick start

See [SETUP.md](SETUP.md) for full machine setup.

```bash
uv sync
cp .env.example .env   # add your keys
uv run --env-file .env python scripts/check_env.py
uv run pytest
```

## Data

Evaluated on public data only: [LogChunks](https://zenodo.org/records/3632351) (797 labeled CI logs,
CC-BY 4.0).
