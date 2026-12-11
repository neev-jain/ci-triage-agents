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

from ci_triage.config import PROJECT_ROOT
from ci_triage.datasets import read_jsonl
from ci_triage.eval.labels import load_labels
from ci_triage.eval.runner import run_pipeline, sample_cases
from ci_triage.factory import PIPELINES, make_pipeline

CASES_PATH = PROJECT_ROOT / "data" / "processed" / "cases.jsonl"
LABELS_PATH = PROJECT_ROOT / "data" / "labels" / "categories.jsonl"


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
                make_pipeline(
                    name,
                    model_override=args.model,
                    use_cache=not args.no_cache,
                    allow_fallback=args.allow_fallback,
                    tool_rounds=args.tool_rounds,
                ),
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
        ("route", "routing_accuracy", "{:.0%}"),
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
        "\nroute = supervisor's first specialist matches the label's group (multi-agent only;"
        " cases labeled unknown are left out)"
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
