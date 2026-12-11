"""Command-line interface: diagnose any CI log.

    uv run --env-file .env ci-triage diagnose path/to/job.log
    gh run view 123 --log-failed | uv run --env-file .env ci-triage diagnose -
    uv run ci-triage diagnose job.log --pipeline heuristic --json

Exit code 0 when a report was produced, 1 when the pipeline failed.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from ci_triage.agents.base import PipelineOutput
from ci_triage.datasets import read_log_file
from ci_triage.factory import PIPELINES, make_pipeline, prepare_case
from ci_triage.reducer import clean_line

CONTEXT = 2


def render_text(output: PipelineOutput, raw_log: str) -> str:
    """Human-readable report: verdict, cause, the cited lines themselves, and the trace."""
    out: list[str] = []
    report = output.report
    if report is None:
        out.append(f"FAILED: {output.error}")
    else:
        flag = "  [needs human review]" if report.needs_human_review else ""
        out.append(
            f"Category:   {report.category.value} (confidence {report.confidence:.2f}){flag}"
        )
        out.append(f"Root cause: {report.root_cause}")
        if report.suggested_fix:
            out.append(f"Fix:        {report.suggested_fix}")
        if report.evidence:
            raw = raw_log.split("\n")
            if raw and raw[-1] == "":
                raw.pop()  # a final newline is not a line
            cited = {n for s in report.evidence for n in range(s.start_line, s.end_line + 1)}
            out.append("\nEvidence (cited lines marked >):")
            for span in report.evidence:
                lo = max(1, span.start_line - CONTEXT)
                hi = min(len(raw), span.end_line + CONTEXT)
                for n in range(lo, hi + 1):
                    marker = ">" if n in cited else " "
                    out.append(f"  {marker} {n:>6} | {clean_line(raw[n - 1], 200)}")
                out.append("")
    if output.trace:
        out.append("Trace:")
        for event in output.trace:
            cost = (
                f"  [{event.model}, {event.tokens_in}+{event.tokens_out} tokens, "
                f"{event.latency_s:.1f}s]"
                if event.model
                else ""
            )
            out.append(f"  {event.step:<18} {event.detail}{cost}")
    total_in = sum(c.input_tokens for c in output.calls)
    total_out = sum(c.output_tokens for c in output.calls)
    cached = sum(c.cached for c in output.calls)
    out.append(f"\n{len(output.calls)} LLM calls ({cached} cached), {total_in}+{total_out} tokens")
    return "\n".join(out)


def render_json(output: PipelineOutput) -> str:
    return json.dumps(
        {
            "report": output.report.model_dump(mode="json") if output.report else None,
            "error": output.error,
            "trace": [event.__dict__ for event in output.trace],
            "llm_calls": len(output.calls),
            "tokens_in": sum(c.input_tokens for c in output.calls),
            "tokens_out": sum(c.output_tokens for c in output.calls),
        },
        indent=2,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="ci-triage", description="Diagnose failed CI runs.")
    commands = parser.add_subparsers(dest="command", required=True)
    diagnose = commands.add_parser("diagnose", help="diagnose one CI log")
    diagnose.add_argument("log", help="path to a log file, or - to read from stdin")
    diagnose.add_argument("--pipeline", choices=PIPELINES, default="multi_agent")
    diagnose.add_argument("--language", default="unknown", help="repository language, if known")
    diagnose.add_argument("--max-lines", type=int, default=200, help="reducer line budget")
    diagnose.add_argument("--model", help="use this cloud model for every agent")
    diagnose.add_argument("--no-fallback", action="store_true", help="never use fallback models")
    diagnose.add_argument("--json", action="store_true", help="print JSON instead of text")
    args = parser.parse_args(argv)

    if args.log == "-":
        raw = sys.stdin.read()
        name = "stdin"
    else:
        path = Path(args.log)
        if not path.is_file():
            print(f"No such file: {path}", file=sys.stderr)
            return 1
        raw, name = read_log_file(path), path.name

    case = prepare_case(raw, language=args.language, case_id=name, max_lines=args.max_lines)
    # Outside evaluation, getting an answer matters more than a clean measurement,
    # so fallback models are on unless switched off.
    pipeline = make_pipeline(
        args.pipeline, model_override=args.model, allow_fallback=not args.no_fallback
    )
    output = pipeline(case)
    print(render_json(output) if args.json else render_text(output, raw))
    return 0 if output.report is not None else 1


if __name__ == "__main__":
    sys.exit(main())
