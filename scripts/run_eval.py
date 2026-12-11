"""Run one or more pipelines on a sample of labeled cases and compare them.

Usage:
    uv run --env-file .env python scripts/run_eval.py --pipelines heuristic single_call --limit 20

Results go to results/runs/<split>-<limit>/<pipeline>/ (predictions.jsonl, summary.json).
LLM replies are cached in .cache/llm, so rerunning the same sample costs no tokens.

Fallback models are OFF by default: if Groq fails and Gemini answers instead, the scores
would mix two models and the comparison would be unfair. Use --allow-fallback for demos.
"""

from __future__ import annotations

import argparse
import sys

from ci_triage.agents.base import Pipeline
from ci_triage.agents.heuristic import heuristic_pipeline
from ci_triage.agents.multi_agent import make_multi_agent_pipeline
from ci_triage.agents.single_agent import make_single_agent_pipeline
from ci_triage.agents.single_call import make_single_call_pipeline
from ci_triage.config import PROJECT_ROOT, AgentModel, Settings, load_model_routing
from ci_triage.datasets import read_jsonl
from ci_triage.eval.labels import load_labels
from ci_triage.eval.runner import run_pipeline, sample_cases
from ci_triage.llm import LLMClient

CASES_PATH = PROJECT_ROOT / "data" / "processed" / "cases.jsonl"
LABELS_PATH = PROJECT_ROOT / "data" / "labels" / "categories.jsonl"
# multi_agent_noverify is an ablation: the same system with the verifier switched off, to
# measure what verification itself contributes.
PIPELINES = ("heuristic", "single_call", "single_agent", "multi_agent", "multi_agent_noverify")
MULTI_AGENT_ROLES = ("supervisor", "test_analyst", "build_analyst", "infra_analyst", "verifier")


def build_pipeline(name: str, args: argparse.Namespace) -> Pipeline:
    if name == "heuristic":
        return heuristic_pipeline
    routing = load_model_routing()
    client = LLMClient.from_settings(Settings.from_env(), use_cache=not args.no_cache)

    def agent(role: str) -> AgentModel:
        config = routing.for_agent(role)
        if args.model and not config.is_local:  # one cloud model for every pipeline: fair
            config = config.model_copy(update={"model": args.model, "extra": {}})
        return config

    if name == "single_call":
        return make_single_call_pipeline(
            client, agent("baseline_single_call"), use_fallback=args.allow_fallback
        )
    if name == "single_agent":
        return make_single_agent_pipeline(
            client,
            agent("baseline_single_agent"),
            max_tool_rounds=args.tool_rounds,
            use_fallback=args.allow_fallback,
        )
    if name in ("multi_agent", "multi_agent_noverify"):
        settings = Settings.from_env()
        return make_multi_agent_pipeline(
            client,
            {role: agent(role) for role in MULTI_AGENT_ROLES},
            verify=name == "multi_agent",
            max_attempts=1 + settings.max_verifier_retries,
            max_tool_rounds=args.tool_rounds,
            use_fallback=args.allow_fallback,
        )
    raise ValueError(f"unknown pipeline {name!r}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--pipelines", nargs="+", choices=PIPELINES, default=["heuristic"])
    parser.add_argument("--split", choices=("dev", "eval"), default="dev")
    parser.add_argument("--limit", type=int, default=20, help="number of cases (default 20)")
    parser.add_argument("--max-lines", type=int, default=200, help="reducer line budget")
    parser.add_argument(
        "--model", help="use this cloud model for every LLM pipeline, e.g. groq/openai/gpt-oss-20b"
    )
    parser.add_argument("--tool-rounds", type=int, default=2, help="max tool rounds per agent")
    parser.add_argument("--allow-fallback", action="store_true")
    parser.add_argument("--no-cache", action="store_true")
    args = parser.parse_args()

    if not CASES_PATH.exists():
        print(f"{CASES_PATH} not found. Run scripts/prepare_data.py first.")
        return 1
    label_dirs = list((PROJECT_ROOT / "data" / "raw").rglob("build-failure-reason"))
    if not label_dirs:
        print("LogChunks not found under data/raw. Run scripts/prepare_data.py first.")
        return 1

    split_cases = [c for c in read_jsonl(CASES_PATH) if c.split == args.split]
    cases = sample_cases(split_cases, args.limit)
    run_dir = PROJECT_ROOT / "results" / "runs" / f"{args.split}-{len(cases)}"
    repos = len({c.repo for c in cases})
    labels = load_labels(LABELS_PATH)
    labeled = sum(c.case_id in labels for c in cases)
    print(
        f"{len(cases)} {args.split} cases from {repos} repositories, {labeled} with type labels\n"
    )

    summaries = []
    for name in args.pipelines:
        print(f"Running {name} ...")
        summaries.append(
            run_pipeline(
                name,
                build_pipeline(name, args),
                cases,
                dataset_root=label_dirs[0].parent,
                out_dir=run_dir / name,
                max_lines=args.max_lines,
                labels=labels,
            )
        )
        print()

    columns = [
        ("valid", "valid_output_rate", "{:.0%}"),
        ("visible", "evidence_visible_rate", "{:.0%}"),
        ("hit", "hit_rate", "{:.0%}"),
        ("prec", "mean_precision", "{:.0%}"),
        ("recall", "mean_recall", "{:.0%}"),
        ("f1", "mean_f1", "{:.0%}"),
        ("unshown", "unshown_citation_rate", "{:.0%}"),
        ("type", "category_accuracy", "{:.0%}"),
        ("group", "group_accuracy", "{:.0%}"),
        ("tok in", "median_tokens_in", "{:.0f}"),
        ("tok out", "median_tokens_out", "{:.0f}"),
        ("sec", "median_latency_s", "{:.1f}"),
    ]
    header = f"{'pipeline':<21}" + "".join(f"{title:>9}" for title, _, _ in columns)
    print(header)
    print("-" * len(header))
    for s in summaries:
        cells = "".join(
            f"{'-' if s[key] is None else fmt.format(s[key]):>9}" for _, key, fmt in columns
        )
        print(f"{s['pipeline']!s:<21}{cells}")
    print(
        "\nvisible = labeled lines were in what the pipeline saw (the ceiling for every row)"
        "\nunshown = share of cited lines the pipeline was never shown (made-up citations)"
        "\ntype/group = failure-type accuracy on labeled cases (group = right specialist area)"
    )
    for s in summaries:
        print(
            f"{s['pipeline']}: {s['llm_calls']} LLM calls ({s['cached_calls']} cached), "
            f"{s['total_tokens']} tokens, categories {s['categories']}"
        )
    print(f"\nSaved to {run_dir.relative_to(PROJECT_ROOT)}/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
