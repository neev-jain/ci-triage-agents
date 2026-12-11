"""Run a pipeline over labeled cases, score each one, and save predictions and a summary."""

from __future__ import annotations

import json
import random
import time
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path

from ci_triage.agents.base import CaseInput, Pipeline
from ci_triage.datasets import LabeledCase, read_log_file
from ci_triage.eval.labels import GROUPS
from ci_triage.eval.metrics import (
    CaseScore,
    content_lines,
    gold_lines,
    score_case,
    span_lines,
    summarise,
)
from ci_triage.reducer import reduce_log, select_relevant
from ci_triage.schemas import FailureCategory


def sample_cases(cases: Sequence[LabeledCase], limit: int, *, seed: int = 7) -> list[LabeledCase]:
    """Pick up to `limit` cases, spread evenly across repositories.

    Taking the first N would mostly test whichever repos sort first. Round-robin across
    shuffled repos keeps one big project from dominating a small, cheap sample.
    """
    by_repo: dict[str, list[LabeledCase]] = defaultdict(list)
    for case in sorted(cases, key=lambda c: c.case_id):
        by_repo[case.repo].append(case)
    rng = random.Random(seed)
    queues = [rng.sample(group, len(group)) for _, group in sorted(by_repo.items())]
    rng.shuffle(queues)
    picked: list[LabeledCase] = []
    while len(picked) < limit and any(queues):
        for queue in queues:
            if queue and len(picked) < limit:
                picked.append(queue.pop())
    return picked


def run_pipeline(
    name: str,
    pipeline: Pipeline,
    cases: Sequence[LabeledCase],
    *,
    dataset_root: Path,
    out_dir: Path,
    max_lines: int = 200,
    labels: Mapping[str, FailureCategory] | None = None,
) -> dict[str, object]:
    """`labels`: human failure-type labels by case id, for category accuracy (optional)."""
    labels = labels or {}
    out_dir.mkdir(parents=True, exist_ok=True)
    scores: list[CaseScore] = []
    tokens_in: list[int] = []
    tokens_out: list[int] = []
    latencies: list[float] = []
    categories: list[str] = []
    llm_calls = cached_calls = 0
    exact: list[bool] = []
    group: list[bool] = []
    routing: list[bool] = []  # multi-agent only: supervisor's first pick vs labeled group

    with (out_dir / "predictions.jsonl").open("w", encoding="utf-8") as predictions:
        for i, case in enumerate(cases, start=1):
            raw = read_log_file(dataset_root / "logs" / case.log_file)
            view = select_relevant(reduce_log(raw), max_lines=max_lines)
            started = time.perf_counter()
            output = pipeline(CaseInput(case.case_id, case.language, raw, view))
            wall = time.perf_counter() - started

            report = output.report
            # Lines read through tools count as shown, even if the reducer had hidden them.
            score = score_case(
                gold_lines(raw, case.evidence),
                span_lines(report.evidence) if report else None,
                shown=view.covered_original_lines() | output.seen_lines,
                hidden=view.hidden_original_lines() - output.seen_lines,
                content=content_lines(raw),
                log_line_count=len(raw.split("\n")),
            )
            scores.append(score)
            tokens_in.append(sum(c.input_tokens for c in output.calls))
            tokens_out.append(sum(c.output_tokens for c in output.calls))
            # Cached calls remember how long the original call took, so this is real cost.
            latencies.append(sum(c.latency_s for c in output.calls) if output.calls else wall)
            llm_calls += len(output.calls)
            cached_calls += sum(c.cached for c in output.calls)
            categories.append(report.category.value if report else "error")
            label = labels.get(case.case_id)
            if label is not None:  # a missing report counts as wrong
                exact.append(report is not None and report.category is label)
                group.append(report is not None and GROUPS[report.category] == GROUPS[label])
                # "unknown" labels have no right specialist, so they are not scored
                if output.route is not None and GROUPS[label] != "unknown":
                    routing.append(output.route == GROUPS[label])

            record = {
                "case_id": case.case_id,
                "repo": case.repo,
                "gold": case.evidence.model_dump(),
                "label": label.value if label else None,
                "report": report.model_dump(mode="json") if report else None,
                "error": output.error,
                "models": sorted({c.model for c in output.calls}),
                "tokens_in": tokens_in[-1],
                "tokens_out": tokens_out[-1],
                "tool_lines_read": len(output.seen_lines),
                "route": output.route,
                "trace": [event.__dict__ for event in output.trace],
                "score": score.__dict__,
            }
            predictions.write(json.dumps(record) + "\n")
            predictions.flush()  # keep partial results if the run is interrupted
            status = "error" if report is None else ("hit" if score.hit else "miss")
            print(f"  [{i}/{len(cases)}] {status:<5} {case.case_id}")

    summary = {
        "pipeline": name,
        "max_lines": max_lines,
        **summarise(
            scores,
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            latencies=latencies,
            llm_calls=llm_calls,
            cached_calls=cached_calls,
            categories=categories,
        ),
        "labeled_cases": len(exact),
        "category_accuracy": round(sum(exact) / len(exact), 4) if exact else None,
        "group_accuracy": round(sum(group) / len(group), 4) if group else None,
        "routed_cases": len(routing),
        "routing_accuracy": round(sum(routing) / len(routing), 4) if routing else None,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary
