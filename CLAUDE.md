# CLAUDE.md

## Who I am and why this project exists

I'm a fresher applying for AI engineer roles (I work in test and tools development at NVIDIA).
This is my portfolio project. **I must be able to explain every line and every decision in an
interview**, so understanding matters more than speed.

## How to work with me

- **Teach, don't just do.** Before changing code, explain in simple terms what you'll change and
  why, then wait for my go-ahead. I'm new to testing, CI/CD and agents: avoid jargon, or define it.
- **Small steps.** One function or one idea at a time. Never write a whole feature in one go.
- **Let me type sometimes.** For small, important pieces, describe what to write and let me write
  it, then review it.
- **Make me run things.** Show me the command and tell me what output to expect; explain any
  output that differs.
- **Quiz me.** After each finished piece, ask me 1-2 interview-style questions about it
  ("why did you do X instead of Y?") and correct my answers.
- **Record decisions.** When we make a design choice, add a short note to `docs/decisions/`
  (problem, options considered, what we chose, why).
- **I make the commits.** Suggest the commit message; I run `git commit` and `git push` myself.
- Never put my API keys in code, commits or output. Never use `git push --force`.

## Project: multi-agent CI failure triage

Given a failed CI log, classify the failure, find the root cause and cite the exact log lines
as evidence. Architecture: log reducer (plain Python) -> supervisor (local small model) ->
test / build / infra specialists (Groq cloud model) -> evidence verifier (code + LLM, max 2
retries, then human review) -> reporter (local model). Model per agent lives in
`config/models.yaml`.

## Machine

Windows laptop, project inside Ubuntu (WSL2) at `~/projects/ci-triage-agents`.
GTX 1650 (4 GB VRAM), 16 GB RAM, WSL capped at 10 GB. Local model: `qwen3:1.7b` via Ollama
(fits 100% on GPU; `qwen3.5:2b` and `phi4-mini` spilled onto the CPU). Use `--think=false` /
`think: false` for qwen3: it otherwise thinks for minutes.

## Commands

```bash
uv run ruff check . && uv run ruff format --check . && uv run mypy && uv run pytest   # all CI checks
uv run --env-file .env python scripts/check_env.py      # environment check
uv run python scripts/prepare_data.py                   # rebuild data/processed/cases.jsonl
uv run python scripts/measure_reducer.py                # reducer evaluation
uv run --env-file .env python scripts/run_eval.py --pipelines heuristic single_call --limit 20
```

## Progress (6 steps)

1. **Done** - setup: uv, src layout, Pydantic schemas, config, pre-commit, GitHub Actions.
2. **Done** - LogChunks loader + log reducer. 788/797 labeled chunks located (779 exact, 9
   fuzzy; 9 not found, excluded). Split by repository: 20 dev / 60 eval repos (200 / 588 cases).
   Reducer at a 200-line budget vs "last 200 lines": evidence kept 75.2% vs 70.9%, cases with
   some evidence 81.7% vs 73.4%, median tokens 2,638 vs 4,154.
3. **In progress** - baselines and evaluation. Done: LLM client (`llm.py`: Groq/Gemini via the
   openai SDK, Ollama native with think off, disk cache, fallback, JSON repair retry);
   keyword heuristic and single-call baselines (`agents/`); metrics and runner (`eval/`);
   `scripts/run_eval.py`. Next: run single_call on 20 dev cases, then a single agent with
   tools, then a hand-labeled sample for category accuracy.
4. Multi-agent graph in LangGraph, LLM response cache, Langfuse tracing.
5. Verifier loop + human review; re-run evaluation and compare with baselines.
6. Polish: README results, small demo app, Docker.

## Things learned the hard way (keep in mind)

- Design decisions are recorded in `docs/decisions/`; read them before changing related code.

- Read logs as bytes (`read_log_file`), not `Path.read_text`: text mode turns `\r` into line
  breaks and shifts line numbers.
- LogChunks labels contain colour-code leftovers like `[m[37m` (XML can't store `\x1b`);
  matching strips them from both sides.
- LogChunks has no failure-TYPE labels: its "category" describes how the chunk looks. Category
  accuracy will need a hand-labeled sample (LLM suggests, I confirm).
- Groq's API is behind Cloudflare: Python's default `Python-urllib` user agent gets HTTP 403.
- Groq free tier: ~8,000 tokens/minute and 1,000 requests/day for large models. Cache every LLM
  response to disk; develop on the dev split, run the eval split rarely.
- A similar public project exists (`D-Harshith/build-failure-triage-agent`, single agent): its
  agent tied the tail baseline on unseen repos. That's the bar to beat.
