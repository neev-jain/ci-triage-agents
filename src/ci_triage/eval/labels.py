"""Failure-type labels, added by a person, for measuring category accuracy.

LogChunks marks WHERE each failure's cause is, but not WHAT KIND of failure it is. So we label
a sample ourselves with scripts/label_categories.py and keep the labels in
data/labels/categories.jsonl (committed: they are our own work, one line per case).

Two accuracy levels are reported:
- exact: the predicted category equals the label
- group: right specialist area (test / build+dependency+config / infra+flaky). This is what
  matters for routing: a "dependency" failure sent to the build specialist is routed right.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

from ci_triage.schemas import FailureCategory

KEYS: dict[str, FailureCategory] = {
    "t": FailureCategory.TEST_FAILURE,
    "b": FailureCategory.BUILD,
    "d": FailureCategory.DEPENDENCY,
    "i": FailureCategory.INFRASTRUCTURE,
    "f": FailureCategory.FLAKY,
    "c": FailureCategory.CONFIG,
    "u": FailureCategory.UNKNOWN,
}
GROUPS: dict[FailureCategory, str] = {
    FailureCategory.TEST_FAILURE: "test",
    FailureCategory.BUILD: "build",
    FailureCategory.DEPENDENCY: "build",
    FailureCategory.CONFIG: "build",
    FailureCategory.INFRASTRUCTURE: "infra",
    FailureCategory.FLAKY: "infra",
    FailureCategory.UNKNOWN: "unknown",
}


def load_labels(path: Path) -> dict[str, FailureCategory]:
    if not path.exists():
        return {}
    labels: dict[str, FailureCategory] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            record = json.loads(line)
            labels[record["case_id"]] = FailureCategory(record["category"])  # last one wins
    return labels


def save_label(path: Path, case_id: str, category: FailureCategory) -> None:
    """Append one label immediately, so an interrupted labeling session loses nothing."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps({"case_id": case_id, "category": category.value}) + "\n")


def parse_choice(
    text: str, suggestion: FailureCategory
) -> FailureCategory | Literal["skip", "quit"] | None:
    """Enter accepts the suggestion; a letter picks a category; s skips; q quits.

    Returns None for input we don't understand, so the caller can ask again.
    """
    choice = text.strip().lower()
    if choice == "":
        return suggestion
    if choice in ("s", "skip"):
        return "skip"
    if choice in ("q", "quit"):
        return "quit"
    if len(choice) == 1:
        return KEYS.get(choice)
    if choice in {category.value for category in FailureCategory}:
        return FailureCategory(choice)  # full names like "test" or "infra" work too
    return None
