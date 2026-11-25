"""Measure how much the reducer shrinks logs and how much labeled evidence survives.

Usage:
    uv run python scripts/measure_reducer.py [--max-lines 200]

Compares three views of each log against the human-labeled evidence lines:
  - reduce:  clean + compress only (should keep nearly all evidence)
  - select:  reduce, then fit into --max-lines (what an agent will actually see)
  - tail:    naive baseline, the last --max-lines raw lines (same budget, no intelligence)

Writes results/reducer_stats.json.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from dataclasses import dataclass, field

from ci_triage.config import PROJECT_ROOT
from ci_triage.datasets import read_jsonl, read_log_file
from ci_triage.reducer import clean_line, reduce_log, select_relevant

CASES_PATH = PROJECT_ROOT / "data" / "processed" / "cases.jsonl"
RESULTS_PATH = PROJECT_ROOT / "results" / "reducer_stats.json"


@dataclass
class Tally:
    chars: list[float] = field(default_factory=list)  # fraction of original characters
    tokens: list[int] = field(default_factory=list)  # approx tokens (chars / 4)
    recall: list[float] = field(default_factory=list)  # fraction of evidence lines kept
    full: int = 0  # cases with every evidence line kept
    some: int = 0  # cases with at least one evidence line kept

    def add(self, original_chars: int, chars: int, evidence: set[int], covered: set[int]) -> None:
        kept = len(evidence & covered)
        self.chars.append(chars / max(original_chars, 1))
        self.tokens.append(chars // 4)
        self.recall.append(kept / len(evidence))
        self.full += kept == len(evidence)
        self.some += kept > 0

    def summary(self, n: int) -> dict[str, float]:
        return {
            "median_size_vs_original": round(statistics.median(self.chars), 4),
            "median_tokens": statistics.median(self.tokens),
            "p90_tokens": sorted(self.tokens)[int(0.9 * (len(self.tokens) - 1))],
            "mean_evidence_recall": round(statistics.mean(self.recall), 4),
            "all_evidence_kept": round(self.full / n, 4),
            "any_evidence_kept": round(self.some / n, 4),
        }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--max-lines", type=int, default=200)
    args = parser.parse_args()

    if not CASES_PATH.exists():
        print(f"{CASES_PATH} not found. Run scripts/prepare_data.py first.")
        return 1
    label_dirs = list((PROJECT_ROOT / "data" / "raw").rglob("build-failure-reason"))
    if not label_dirs:
        print("LogChunks not found under data/raw. Run scripts/prepare_data.py first.")
        return 1
    root = label_dirs[0].parent
    cases = read_jsonl(CASES_PATH)
    tallies = {"reduce": Tally(), "select": Tally(), "tail": Tally()}

    for case in cases:
        raw = read_log_file(root / "logs" / case.log_file)
        raw_lines = raw.split("\n")
        # Blank lines in the label carry no information and the reducer drops them on purpose,
        # so only non-blank labeled lines count as evidence.
        evidence = {
            n
            for n in range(case.evidence.start_line, case.evidence.end_line + 1)
            if n <= len(raw_lines) and clean_line(raw_lines[n - 1]).strip()
        }
        if not evidence:
            continue
        reduced = reduce_log(raw)
        selected = select_relevant(reduced, max_lines=args.max_lines)
        tail_start = max(1, len(raw_lines) - args.max_lines + 1)
        tail_text = "\n".join(raw_lines[tail_start - 1 :])

        tallies["reduce"].add(
            len(raw), reduced.char_count, evidence, reduced.covered_original_lines()
        )
        tallies["select"].add(
            len(raw), selected.char_count, evidence, selected.covered_original_lines()
        )
        tallies["tail"].add(
            len(raw), len(tail_text), evidence, set(range(tail_start, len(raw_lines) + 1))
        )

    n = len(tallies["reduce"].recall)
    results = {name: tally.summary(n) for name, tally in tallies.items()}
    results["cases"] = {"count": n, "max_lines": args.max_lines}

    print(f"{n} cases, line budget {args.max_lines}\n")
    header = (
        f"{'view':<8}{'size':>8}{'tokens':>9}{'p90 tok':>9}"
        f"{'recall':>9}{'all kept':>10}{'any kept':>10}"
    )
    print(header)
    print("-" * len(header))
    for name in ("reduce", "select", "tail"):
        r = results[name]
        print(
            f"{name:<8}{r['median_size_vs_original']:>8.1%}{r['median_tokens']:>9.0f}"
            f"{r['p90_tokens']:>9.0f}{r['mean_evidence_recall']:>9.1%}"
            f"{r['all_evidence_kept']:>10.1%}{r['any_evidence_kept']:>10.1%}"
        )
    print("\nsize = median size vs raw log; recall = mean share of evidence lines kept")

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {RESULTS_PATH.relative_to(PROJECT_ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
