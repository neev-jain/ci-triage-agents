# CI Triage Agents

![ci](https://github.com/neev-jain/ci-triage-agents/actions/workflows/ci.yml/badge.svg)

A multi-agent system that diagnoses failed CI runs. Given a build log, it classifies the failure
(test, build, dependency, infrastructure...), explains the root cause, and cites the exact log
lines that prove it. Before an answer is trusted, a verifier checks that the cited lines exist,
were actually read, and support the claim. Answers that can't be verified are flagged for a
human instead of being presented as fact.

Runs for $0: a small local model on a 4 GB laptop GPU, plus free-tier cloud models.

```bash
uv run --env-file .env ci-triage diagnose job.log
```

## Why this problem

Every software team runs CI, and CI fails constantly. Logs are long (median 912 lines in the
dataset used here) and the cause is usually a few lines (median 7). The same red X can mean a
real bug, a missing package, a full disk or a flaky test, and each needs a different person to
act. Sorting failures and pointing at the evidence is triage, and it is repetitive, slow and
easy to get wrong by hand.

## Architecture

```mermaid
graph TD;
    log([Failed CI log]) --> reducer[Log reducer<br/><i>plain Python</i>];
    reducer --> supervisor[Supervisor<br/><i>local qwen3:1.7b</i>];
    supervisor -.-> test[Test specialist];
    supervisor -.-> build[Build specialist];
    supervisor -.-> infra[Infra specialist];
    test --> verifier;
    build --> verifier;
    infra --> verifier[Verifier<br/><i>code checks, then LLM judge</i>];
    verifier -. rejected, with feedback .-> build;
    verifier --> reporter[Reporter<br/><i>plain code</i>];
    reporter --> report([Report + evidence<br/>or human review]);
```

| Part | Runs on | What it does |
|---|---|---|
| Log reducer | Python | Strips colour codes, timestamps, progress bars and repeats; fits the log into a line budget, keeping the end and the areas around errors. Every kept line keeps its **original line number**; each "omitted" marker says how many error-looking lines it hides. |
| Supervisor | Local model (Ollama) | Reads only the error-looking lines and picks one specialist (two if ambiguous). Keyword fallback if the model fails. |
| Specialists | Cloud model + tools | Test, build and infra experts run **in parallel**. Each can `search_log` and `read_lines` across the full log, and proposes a hypothesis with cited lines. |
| Verifier | Python + cloud model | Code checks first (lines exist, were actually read, citation is focused, no unread hidden errors come before the evidence), then an LLM judge that sees **only the cited lines** decides whether they support the claim. Rejections go back with the reason, up to 3 rounds. |
| Reporter | Python | Builds the final report. Unverified or low-confidence results are marked for human review. |

The graph is built with LangGraph (`src/ci_triage/agents/multi_agent.py`). Each run records a
trace of what every agent decided and what it cost.

## Results

### Baselines vs multi-agent

Evaluated on repositories the system never saw during development (split by repository).
Metrics are defined in [decision 003](docs/decisions/003-how-evidence-is-scored.md).

Run 1 (2026-12-11), before the fixes below:

| Pipeline | LLM calls / run | Hit rate | Evidence F1 | Made-up citations | Type accuracy | Tokens / run |
|---|---|---|---|---|---|---|
| Keyword heuristic (no LLM) | 0 | 20% | 0.12 | 0% | 40% | 0 |
| Single LLM call | 1.0 | 60% | 0.40 | 0% | 30% | 4,139 |
| Single agent + tools | 1.6 | 60% | 0.41 | 0% | 30% | 7,195 |
| Multi-agent, verifier off | 2.3 | 60% | 0.45 | 0% | 30% | 6,675 |
| **Multi-agent (full)** | 3.3 | 60% | 0.45 | 0% | 30% | 7,359 |

Run 2, with the fixes: *pending*. The first attempt hit Groq's free daily token limit
(196,991 of 200,000 used that day); the same command resumes from the cache.

Measured on 10 eval-split cases from 10 different repositories
(`scripts/run_eval.py --split eval --limit 10`, all five pipelines on the same cases; per-case
output in `results/runs/eval-10/`). Cloud model: `gpt-oss-120b` on Groq; supervisor:
`qwen3:1.7b` on Ollama. Multi-agent call and token counts include the local supervisor call.
Median latency per case: single call 14.7 s, single agent 40.9 s, multi-agent 36.9 s (verifier
off) and 41.6 s (full). Type accuracy uses our own labels (`data/labels/categories.jsonl`);
the single agent's numbers come from a rerun with labels, where one uncached call moved its F1
from 0.43 to 0.41.

What run 1 showed, from reading every prediction:
- **Small sample.** One case moves the hit rate by 10 points. A 30-case run needs about 3 days
  of Groq's free token budget (about 20k tokens per case across all pipelines).
- **Hidden root causes.** Every LLM pipeline hit exactly the 6 cases whose labeled lines were in
  the reducer's 200-line view and missed the other 4. In those 4 the agents cited a later
  symptom (a test summary, an exit message), mostly without a single tool call and at 0.9+
  confidence.
- **The verifier only checked consistency.** It accepted all 10 first answers: a symptom always
  supports a claim about that symptom. So the full system scored the same as "verifier off"
  while costing ~10% more tokens.
- **The supervisor copied its example.** It sent all 10 cases to the build specialist, even
  when its own reason mentioned failing tests or network timeouts. Routing accuracy: 3 of 5
  (labeled cases with a known type; read from the saved traces).
- **Specialists vs single agent: no measurable difference yet.** F1 0.45 vs 0.41 is about one
  case's worth on 10 cases, and the specialists were not really compared: every case went to
  the build specialist.
- **Type accuracy is low for every LLM pipeline (30%)** partly because 5 of the 10 cases are
  labeled `unknown` (the log does not show the cause), and the LLMs never answered `unknown`;
  the keyword heuristic did, hence its 40%.

Fixes made after run 1 (each with tests):
1. The reducer's "... N lines omitted ..." marker now says how many error-looking lines it
   hides, and tool-using agents are told to read such sections before blaming a late symptom.
2. A new verifier code check rejects an answer when error-looking lines sit in omitted sections
   before its first cited line and were never read, naming the earliest 3 groups
   ([decision 009](docs/decisions/009-verifier-rejects-skipped-hidden-errors.md)).
3. The supervisor prompt no longer contains a copyable `["build"]` answer, and the evaluation
   now reports routing accuracy ([decision 010](docs/decisions/010-supervisor-prompt-and-routing-metric.md)).
   A free local check of the new prompt alone (Ollama, no specialists): 5 of 5 labeled cases
   routed to the right group, and 20 dev cases spread over all three specialists.

The single agent has the same tools and model as the specialists, and the "verifier off" row is
the same system without verification. So the table answers two separate questions: does
splitting into specialists help, and does verification help?

### Log reducer

Measured on all 788 located LogChunks cases (`scripts/measure_reducer.py`, budget 200 lines):

| View | Size vs raw log | Median tokens | p90 tokens | Evidence lines kept | Cases with any evidence |
|---|---|---|---|---|---|
| Cleaning only | 65% | 11,856 | 92,876 | 99.3% | 100% |
| **Cleaning + selection** | **10%** | **2,640** | **4,989** | **75.2%** | **81.7%** |
| Last 200 raw lines (baseline) | 17% | 4,154 | 9,150 | 70.9% | 73.4% |

Selection keeps more of the evidence than the naive "last 200 lines" approach, using 36% fewer
tokens, and 9 in 10 logs fit under 5,000 tokens.

## Quick start

Machine setup (WSL2, GPU, Ollama, uv) is in [SETUP.md](SETUP.md).

```bash
uv sync
cp .env.example .env          # add GROQ_API_KEY (free at console.groq.com)
ollama pull qwen3:1.7b        # supervisor model (optional: keyword fallback without it)
uv run --env-file .env python scripts/check_env.py
uv run pytest
```

## Usage

**Command line**

```bash
uv run --env-file .env ci-triage diagnose job.log                  # full multi-agent system
uv run --env-file .env ci-triage diagnose job.log --pipeline single_agent
gh run view <run-id> --log-failed | uv run --env-file .env ci-triage diagnose -
uv run ci-triage diagnose job.log --pipeline heuristic --json      # no keys needed
```

Prints the category, root cause, suggested fix, the cited lines with context, and the agent trace.

**Web demo**

```bash
uv sync --group demo
uv run --group demo --env-file .env streamlit run demo/app.py
```

Try the built-in examples, upload a log, or paste one. Shows the verdict, highlighted evidence,
what each agent did, and what the agents were shown.

**Docker**

```bash
docker compose up --build      # demo at http://localhost:8501, keys read from .env
```

## Evaluation

```bash
# one-time: get LogChunks from https://zenodo.org/records/3632351, then
uv run python scripts/prepare_data.py --zip /path/to/LogChunks.zip

# label failure types for the cases you'll evaluate (Enter accepts the suggestion)
uv run python scripts/label_categories.py --split eval --limit 30

# compare pipelines on the same cases
uv run --env-file .env python scripts/run_eval.py --split eval --limit 30 \
    --pipelines heuristic single_call single_agent multi_agent_noverify multi_agent
```

Each run saves every prediction (with its trace) and a summary under `results/runs/`.
Every LLM reply is cached in `.cache/llm/`: rerunning the same cases costs no tokens, and a run
interrupted by a rate limit picks up where it stopped. Fallback models are off during evaluation,
so one run never mixes two models ([decision 002](docs/decisions/002-no-fallback-during-evaluation.md)).
`--model` swaps the cloud model for every pipeline at once, keeping comparisons fair.

## Project layout

```
src/ci_triage/
  reducer/core.py        log cleaning, compression and selection (no LLM)
  datasets.py            LogChunks loading, chunk location, split by repository
  llm.py                 one client for Groq, Gemini, Ollama: cache, retries, fallback, tools
  agents/
    prompts.py           shared prompt pieces (same wording for every pipeline)
    tools.py             search_log / read_lines and the tool-using agent loop
    heuristic.py         baseline: keyword rules
    single_call.py       baseline: one LLM call
    single_agent.py      baseline: one agent with tools
    multi_agent.py       the LangGraph system: supervisor, specialists, verifier, reporter
  eval/                  metrics, runner, failure-type labels
  factory.py             builds any pipeline by name
  cli.py                 ci-triage command
demo/app.py              Streamlit demo (+ example logs)
scripts/                 prepare data, measure reducer, label, run evaluation, check setup
docs/decisions/          why things are built the way they are
```

## Engineering

- **Tests:** 122 tests, 98% line coverage. LLMs are replaced with scripted fakes, including
  parallel specialists, verifier retries, model outages and invalid JSON; the provider classes
  are tested at the HTTP level against the exact request shapes Groq and Ollama expect.
- **CI:** every push runs lint (ruff), strict type checking (mypy), the tests, a Docker build
  and a health check of the running demo.
- **Cost control:** disk cache for every LLM reply, tool and retry budgets, a median of about
  2,600 tokens of log per call thanks to the reducer, and a local model for the most frequent call.
- **Failure handling:** a failing local model falls back to keyword routing; failing cloud models
  produce an error result, never a fake "unknown" diagnosis; invalid JSON gets one repair attempt.
- **Security:** keys only in `.env` (never committed, never baked into the image); the container
  runs as a non-root user; tool inputs from the model are length-capped and errors are returned
  as text, never raised.

## Design decisions

1. [A small LLM client of our own](docs/decisions/001-own-llm-client.md)
2. [Fallback models are off during evaluation](docs/decisions/002-no-fallback-during-evaluation.md)
3. [How evidence is scored](docs/decisions/003-how-evidence-is-scored.md)
4. [The verifier checks citations with code before asking an LLM](docs/decisions/004-verifier-checks-code-first.md)
5. [A small local supervisor, with a keyword fallback](docs/decisions/005-supervisor-local-with-fallback.md)
6. [The reporter is plain code](docs/decisions/006-reporter-is-plain-code.md)
7. [Local trace events instead of Langfuse](docs/decisions/007-local-traces-instead-of-langfuse.md)
8. [Retry once when the API rejects a made-up tool call](docs/decisions/008-retry-rejected-tool-calls.md)
9. [The verifier rejects answers that skip hidden errors before their evidence](docs/decisions/009-verifier-rejects-skipped-hidden-errors.md)
10. [Supervisor prompt without a copyable answer, and a routing-accuracy metric](docs/decisions/010-supervisor-prompt-and-routing-metric.md)

## Limitations

- LogChunks logs come from Travis CI on open-source projects; GitHub Actions or internal CI logs
  may need small reducer tweaks (timestamps and markers differ).
- Failure-type accuracy is measured on a hand-labeled sample, not the whole dataset.
- "Flaky" can't truly be detected from one log: it needs the same test's history across runs.
- Free-tier rate limits make large evaluations slow; the cache makes them resumable.

## Data

[LogChunks](https://zenodo.org/records/3632351) (Brandt et al., MSR 2020, CC-BY 4.0): 797 failed
Travis CI logs from 80 repositories in 29 languages, each with a human-marked chunk explaining the
failure. `scripts/prepare_data.py` locates each chunk's line range (788 of 797 located) and splits
the data **by repository**: 20 repositories for development, 60 held out for evaluation. The
dataset itself is not redistributed here.
