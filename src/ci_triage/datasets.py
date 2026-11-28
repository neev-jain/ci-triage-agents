"""Loading the LogChunks dataset (Brandt et al., MSR 2020, CC-BY 4.0).

Layout after unzipping:

    LogChunks/
      logs/<Language>/<owner@repo>/failed/<job id>.log
      build-failure-reason/<Language>/<owner@repo>.xml   one record per log

Each XML record holds the log's path (relative to logs/), search keywords, a structural
category (how the chunk looks in the log, NOT the type of failure) and the chunk: the text a
human marked as explaining why the build failed.

The labels are text, not line numbers, so `locate_chunk` finds where each chunk sits in its
log. That gives us an evidence span to score agents against.
"""

from __future__ import annotations

import json
import random
import re
import xml.etree.ElementTree as ET
from bisect import bisect_right
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass
from itertools import accumulate
from pathlib import Path

from ci_triage.reducer import clean_line
from ci_triage.schemas import EvidenceSpan

NON_ALNUM = re.compile(r"[^0-9a-z]")
# Colour codes that lost their invisible \x1b start character, e.g. "[m", "[37m", "[30;1m",
# "[0K". XML cannot store \x1b, so LogChunks labels keep only these visible leftovers.
ANSI_REMNANT = re.compile(r"\[[0-9;]*[mK]")


@dataclass(frozen=True)
class LogChunksCase:
    case_id: str  # log path without ".log", e.g. "Python/nvbn@thefuck/failed/537373579"
    language: str
    repo: str
    log_file: str  # relative to LogChunks/logs
    chunk: str
    keywords: tuple[str, ...]
    structure_category: int | None

    def read_log(self, root: Path) -> str:
        return read_log_file(root / "logs" / self.log_file)


def read_log_file(path: Path) -> str:
    """Read a log exactly as written.

    Not `Path.read_text`: in text mode Python turns every lone carriage return into a line
    break, which would split progress-bar redraws into separate lines and shift every line
    number after them. Lines are split on "\n" only; `clean_line` handles the "\r".
    """
    return path.read_bytes().decode("utf-8", errors="replace")


def _child_text(record: ET.Element, *prefixes: str) -> str | None:
    """Text of the first child whose tag starts with one of `prefixes` (case-insensitive).

    Matching by prefix keeps the loader working if tag names differ in case or plurality.
    """
    for child in record:
        tag = child.tag.lower()
        if any(tag.startswith(p) for p in prefixes):
            return child.text or ""
    return None


def parse_label_file(xml_path: Path) -> list[LogChunksCase]:
    cases: list[LogChunksCase] = []
    for record in ET.parse(xml_path).getroot():
        log_file = _child_text(record, "log")
        chunk = _child_text(record, "chunk")
        if not log_file or chunk is None:
            continue
        log_file = log_file.strip()
        language, repo = log_file.split("/")[:2]
        keywords = tuple(
            k.strip() for k in (_child_text(record, "keyword") or "").split(",") if k.strip()
        )
        category = (_child_text(record, "categor") or "").strip()
        cases.append(
            LogChunksCase(
                case_id=log_file.removesuffix(".log"),
                language=language,
                repo=repo,
                log_file=log_file,
                chunk=chunk,
                keywords=keywords,
                structure_category=int(float(category)) if category else None,
            )
        )
    return cases


def load_logchunks(root: Path) -> list[LogChunksCase]:
    """All labeled cases, sorted by id. `root` is the folder holding logs/ and the labels."""
    label_dir = root / "build-failure-reason"
    if not label_dir.is_dir():
        raise FileNotFoundError(f"{label_dir} not found. Run scripts/prepare_data.py first.")
    cases = [case for xml in sorted(label_dir.rglob("*.xml")) for case in parse_label_file(xml)]
    return sorted(cases, key=lambda c: c.case_id)


def _normalize(line: str) -> str:
    """Reduce a line to lowercase letters and digits for matching.

    Applied identically to log lines and label lines. Removing colour-code leftovers on both
    sides is safe: if real text like "[main]" loses its "[m", it loses it on both sides.
    """
    return NON_ALNUM.sub("", ANSI_REMNANT.sub("", clean_line(line, max_chars=10**9)).lower())


def locate_chunk(log_text: str, chunk: str) -> EvidenceSpan | None:
    """Find the original line range of `chunk` inside `log_text`, or None if not found.

    The chunk and the log differ in whitespace, escape codes and line wrapping, so both are
    normalized to lowercase letters and digits and matched as one continuous string.
    Character offsets are then mapped back to original (1-indexed) line numbers.
    """
    target = "".join(_normalize(line) for line in chunk.split("\n"))
    if not target:
        return None
    normalized = [_normalize(line) for line in log_text.split("\n")]
    ends = list(accumulate(len(s) for s in normalized))  # ends[i] = chars up to end of line i
    position = "".join(normalized).find(target)
    if position < 0:
        return None
    start = bisect_right(ends, position)
    end = bisect_right(ends, position + len(target) - 1)
    return EvidenceSpan(start_line=start + 1, end_line=end + 1)


def locate_chunk_fuzzy(
    log_text: str, chunk: str, *, min_line_chars: int = 8, min_found: float = 0.6
) -> EvidenceSpan | None:
    """Fallback when the exact match fails: anchor on the chunk's first and last lines.

    Handles labels that differ slightly from the log (a line edited, dropped or reordered).
    Accepts a span only if it starts at the first chunk line, ends at the last one, is at most
    three times the chunk's length, and contains at least `min_found` of the chunk's lines.
    """
    wanted = [
        n for n in (_normalize(line) for line in chunk.split("\n")) if len(n) >= min_line_chars
    ]
    if len(wanted) < 2:
        return None
    normalized = [_normalize(line) for line in log_text.split("\n")]
    max_span = 3 * len(chunk.split("\n")) + 10

    def contains(log_index: int, piece: str) -> bool:
        return bool(normalized[log_index]) and piece in normalized[log_index]

    for start in (i for i in range(len(normalized)) if contains(i, wanted[0])):
        window_end = min(len(normalized), start + max_span)
        for end in range(start + 1, window_end):
            if not contains(end, wanted[-1]):
                continue
            window = normalized[start : end + 1]
            found = sum(any(piece in line for line in window if line) for piece in wanted)
            if found / len(wanted) >= min_found:
                return EvidenceSpan(start_line=start + 1, end_line=end + 1)
            break
    return None


@dataclass(frozen=True)
class LabeledCase:
    """A case ready for evaluation: where the evidence is, and which split it belongs to."""

    case_id: str
    language: str
    repo: str
    log_file: str
    split: str  # "dev" or "eval"
    evidence: EvidenceSpan
    log_line_count: int
    match: str = "exact"  # how the chunk was located: "exact" or "fuzzy"

    def to_json(self) -> str:
        data = asdict(self)
        data["evidence"] = self.evidence.model_dump()
        return json.dumps(data)

    @classmethod
    def from_json(cls, line: str) -> LabeledCase:
        data = json.loads(line)
        data["evidence"] = EvidenceSpan(**data["evidence"])
        return cls(**data)


def split_by_repo(
    repos: Iterable[str], *, dev_fraction: float = 0.25, seed: int = 42
) -> dict[str, str]:
    """Assign whole repositories to "dev" or "eval".

    Logs from the same repository are often near-identical. Splitting by log would let the
    same failure appear in both sets and inflate scores; splitting by repo tests whether the
    system works on projects it has never seen.
    """
    unique = sorted(set(repos))
    random.Random(seed).shuffle(unique)
    n_dev = round(len(unique) * dev_fraction)
    return {repo: ("dev" if i < n_dev else "eval") for i, repo in enumerate(unique)}


def write_jsonl(cases: Sequence[LabeledCase], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(c.to_json() + "\n" for c in cases), encoding="utf-8")


def read_jsonl(path: Path) -> list[LabeledCase]:
    return [LabeledCase.from_json(line) for line in path.read_text("utf-8").splitlines() if line]
