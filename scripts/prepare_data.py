"""Unpack LogChunks, locate every labeled chunk in its log, and split by repository.

Usage:
    uv run python scripts/prepare_data.py --zip /mnt/c/Users/<you>/Downloads/LogChunks.zip

Writes data/processed/cases.jsonl: one line per case with its evidence span and split.
Run once; it's safe to run again.
"""

from __future__ import annotations

import argparse
import statistics
import sys
import zipfile
from collections import Counter
from pathlib import Path

from ci_triage.config import PROJECT_ROOT
from ci_triage.datasets import (
    LabeledCase,
    load_logchunks,
    locate_chunk,
    locate_chunk_fuzzy,
    split_by_repo,
    write_jsonl,
)

RAW_DIR = PROJECT_ROOT / "data" / "raw"
OUT_PATH = PROJECT_ROOT / "data" / "processed" / "cases.jsonl"


def safe_extract(zip_path: Path, target: Path) -> None:
    """Extract, refusing any member that would land outside `target` ("zip slip")."""
    target = target.resolve()
    with zipfile.ZipFile(zip_path) as archive:
        for member in archive.namelist():
            destination = (target / member).resolve()
            if not destination.is_relative_to(target):
                raise ValueError(f"unsafe path in archive: {member}")
        archive.extractall(target)


def find_dataset_root(base: Path) -> Path:
    for label_dir in base.rglob("build-failure-reason"):
        if label_dir.is_dir() and (label_dir.parent / "logs").is_dir():
            return label_dir.parent
    raise FileNotFoundError(f"no folder with build-failure-reason/ and logs/ under {base}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--zip", type=Path, help="path to LogChunks.zip (skip if already unpacked)")
    parser.add_argument("--dev-fraction", type=float, default=0.25)
    args = parser.parse_args()

    if args.zip:
        print(f"Extracting {args.zip} into {RAW_DIR} ...")
        safe_extract(args.zip, RAW_DIR)
    root = find_dataset_root(RAW_DIR)
    print(f"Dataset root: {root}")

    cases = load_logchunks(root)
    splits = split_by_repo((c.repo for c in cases), dev_fraction=args.dev_fraction)

    labeled: list[LabeledCase] = []
    unmatched: list[str] = []
    for case in cases:
        log = case.read_log(root)
        span, match = locate_chunk(log, case.chunk), "exact"
        if span is None:
            span, match = locate_chunk_fuzzy(log, case.chunk), "fuzzy"
        if span is None:
            unmatched.append(case.case_id)
            continue
        labeled.append(
            LabeledCase(
                case_id=case.case_id,
                language=case.language,
                repo=case.repo,
                log_file=case.log_file,
                split=splits[case.repo],
                evidence=span,
                log_line_count=len(log.split("\n")),
                match=match,
            )
        )

    write_jsonl(labeled, OUT_PATH)

    per_split = Counter(c.split for c in labeled)
    repos_per_split = Counter(v for v in splits.values())
    print()
    print(f"Labeled cases:      {len(cases)}")
    print(f"Chunk located:      {len(labeled)} ({len(labeled) / max(len(cases), 1):.1%})")
    fuzzy = sum(c.match == "fuzzy" for c in labeled)
    print(f"  exact / fuzzy:    {len(labeled) - fuzzy} / {fuzzy}")
    print(f"Chunk not found:    {len(unmatched)}")
    dev_repos, eval_repos = repos_per_split["dev"], repos_per_split["eval"]
    print(f"Repositories:       {len(splits)} (dev {dev_repos}, eval {eval_repos})")
    print(f"Cases per split:    dev {per_split['dev']}, eval {per_split['eval']}")
    if labeled:
        print(f"Log lines, median:  {statistics.median(c.log_line_count for c in labeled):.0f}")
        print(f"Chunk lines, median:{statistics.median(c.evidence.length for c in labeled):.0f}")
    for case_id in unmatched[:10]:
        print(f"  not found: {case_id}")
    print(f"\nWrote {OUT_PATH.relative_to(PROJECT_ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
