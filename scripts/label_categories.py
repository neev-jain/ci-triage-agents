"""Label the failure type of sampled cases, so category accuracy can be measured.

Usage:
    uv run python scripts/label_categories.py --split eval --limit 40

For each case it shows the lines a person marked as the cause (from LogChunks) and a keyword
suggestion. Press Enter to accept, or type a letter. Labels are saved after every answer to
data/labels/categories.jsonl, so you can stop with q and continue later.

Use the same --split and --limit as scripts/run_eval.py so the labeled cases are the ones
being evaluated.
"""

from __future__ import annotations

import argparse
import sys

from ci_triage.agents.heuristic import guess_category
from ci_triage.config import PROJECT_ROOT
from ci_triage.datasets import read_jsonl, read_log_file
from ci_triage.eval.labels import KEYS, load_labels, parse_choice, save_label
from ci_triage.eval.runner import sample_cases
from ci_triage.reducer import clean_line

CASES_PATH = PROJECT_ROOT / "data" / "processed" / "cases.jsonl"
LABELS_PATH = PROJECT_ROOT / "data" / "labels" / "categories.jsonl"
MENU = "  ".join(f"[{key}]{category.value[1:]}" for key, category in KEYS.items())


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--split", choices=("dev", "eval"), default="eval")
    parser.add_argument("--limit", type=int, default=40)
    args = parser.parse_args()

    if not CASES_PATH.exists():
        print(f"{CASES_PATH} not found. Run scripts/prepare_data.py first.")
        return 1
    root = next((PROJECT_ROOT / "data" / "raw").rglob("build-failure-reason")).parent
    cases = sample_cases([c for c in read_jsonl(CASES_PATH) if c.split == args.split], args.limit)
    labels = load_labels(LABELS_PATH)
    todo = [c for c in cases if c.case_id not in labels]
    print(f"{len(cases) - len(todo)} of {len(cases)} already labeled; {len(todo)} to go.\n")

    for i, case in enumerate(todo, start=1):
        raw = read_log_file(root / "logs" / case.log_file).split("\n")
        lines = range(case.evidence.start_line, min(case.evidence.end_line, len(raw)) + 1)
        chunk = [f"{n}: {clean_line(raw[n - 1], 200)}" for n in lines]
        text = "\n".join(chunk[:25]) + ("\n..." if len(chunk) > 25 else "")
        suggestion = guess_category(text)
        print("=" * 78)
        print(f"[{i}/{len(todo)}] {case.case_id}   ({case.language})")
        print("-" * 78)
        print(text)
        print("-" * 78)
        while True:
            answer = input(f"{MENU}  s=skip q=quit\nSuggestion: {suggestion.value}  > ")
            choice = parse_choice(answer, suggestion)
            if choice is not None:
                break
            print("Didn't understand that; type one of the letters above.")
        if choice == "quit":
            break
        if choice == "skip":
            continue
        save_label(LABELS_PATH, case.case_id, choice)

    done = len(load_labels(LABELS_PATH).keys() & {c.case_id for c in cases})
    saved_to = LABELS_PATH.relative_to(PROJECT_ROOT)
    print(f"\n{done} of {len(cases)} sampled cases labeled. Saved to {saved_to}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
