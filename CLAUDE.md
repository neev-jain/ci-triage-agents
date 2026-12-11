# CLAUDE.md

## Who I am and why this project exists

I'm a fresher applying for AI engineer roles (I work in test and tools development at NVIDIA).
This is my portfolio project, and I must be able to explain every part of it in interviews.

## How to work with me

- I want the project finished to an industry standard first; explanations come afterwards.
  Don't quiz me or stop for approval on routine steps. Work in clean, focused commits.
- Explain decisions in writing: add a short note to `docs/decisions/` (problem, options, choice,
  why) for every design choice, and keep README claims backed by measured numbers.
- Claude may commit and push to `main` directly (clean, focused commits with clear messages).
- Never put API keys in code, commits or output. Never use `git push --force`.

## Project: multi-agent CI failure triage

Given a failed CI log, classify the failure, explain the root cause and cite the exact log lines.
Pipeline: log reducer (Python) -> supervisor (local qwen3:1.7b, keyword fallback) -> test /
build / infra specialists in parallel (Groq gpt-oss-120b + search_log/read_lines tools) ->
verifier (code checks, then LLM judge on cited lines only; up to 3 rounds) -> reporter (Python;
unverified -> human review). Built with LangGraph in `src/ci_triage/agents/multi_agent.py`.
Model per agent: `config/models.yaml`. Any pipeline by name: `src/ci_triage/factory.py`.

## Machine

Windows laptop, project inside Ubuntu (WSL2) at `~/projects/ci-triage-agents`.
GTX 1650 (4 GB VRAM), 16 GB RAM, WSL capped at 10 GB. Local model: `qwen3:1.7b` via Ollama
(fits 100% on GPU; `qwen3.5:2b` and `phi4-mini` spilled onto the CPU). Thinking must be off
(`think: false`), otherwise qwen3 deliberates for minutes.

## Commands

```bash
uv run ruff check . && uv run ruff format --check . && uv run mypy && uv run pytest   # all CI checks
uv run --env-file .env python scripts/check_env.py      # environment check
uv run python scripts/prepare_data.py                   # rebuild data/processed/cases.jsonl
uv run python scripts/measure_reducer.py                # reducer evaluation
uv run python scripts/label_categories.py --split eval --limit 30
uv run --env-file .env python scripts/run_eval.py --split eval --limit 30 \
    --pipelines heuristic single_call single_agent multi_agent_noverify multi_agent
uv run --env-file .env ci-triage diagnose job.log       # CLI
uv run --group demo --env-file .env streamlit run demo/app.py
```

## Status

All six steps are built: setup, data + reducer, baselines + evaluation, multi-agent graph,
verifier loop + human review, CLI + demo + Docker. 107 tests, 98% coverage.

Remaining: run the evaluation on real data (label ~30 eval cases, then run all pipelines on the
same cases) and fill the README results table with the measured numbers.

Reducer (measured, 788 cases, 200-line budget): evidence kept 75.2% vs 70.9% for "last 200
lines", cases with some evidence 81.7% vs 73.4%, median tokens 2,638 vs 4,154.

## Things learned the hard way (keep in mind)

- Design decisions are recorded in `docs/decisions/`; read them before changing related code.
- Read logs as bytes (`read_log_file`), not `Path.read_text`: text mode turns `\r` into line
  breaks and shifts line numbers.
- LogChunks labels contain colour-code leftovers like `[m[37m` (XML can't store `\x1b`);
  matching strips them from both sides.
- LogChunks has no failure-TYPE labels: its "category" describes how the chunk looks. Type
  accuracy uses our own labels in `data/labels/categories.jsonl`.
- Groq's API is behind Cloudflare: Python's default `Python-urllib` user agent gets HTTP 403.
- Groq free tier: ~8,000 tokens/minute and ~200,000 tokens/day for large models. Every LLM reply
  is cached on disk, so interrupted evaluations resume for free; use `--model` to switch every
  pipeline to another model if the daily budget runs out.
- The openai SDK now uses its own httpx fork (`httpx2`); our providers accept any httpx-style
  client, which is how tests inject fake HTTP transports.
- A similar public project exists (`D-Harshith/build-failure-triage-agent`, single agent): its
  agent tied the tail baseline on unseen repos. That's the bar to beat.
