"""Scoring one prediction against the human label, and summarising many.

Evidence is scored on original line numbers:
- hit:        the cited lines overlap the labeled lines at all
- precision:  share of cited lines that are labeled lines (penalises citing half the log)
- recall:     share of labeled lines that were cited
- f1:         balance of precision and recall

And two honesty checks:
- visible:    were the labeled lines even in what the pipeline was shown? If not, no
              pipeline could have found them; this is the reducer's ceiling.
- unshown:    cited lines the pipeline was NOT shown (past the end of the log, or inside an
              "... lines omitted ..." gap). Citing a line you never saw is a made-up citation.

Blank lines are ignored on both sides: the reducer drops them, and citing or missing a blank
line says nothing about understanding the failure.
"""

from __future__ import annotations

import statistics
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from ci_triage.reducer import clean_line
from ci_triage.schemas import EvidenceSpan


def span_lines(spans: Iterable[EvidenceSpan]) -> set[int]:
    return {n for s in spans for n in range(s.start_line, s.end_line + 1)}


def content_lines(raw_log: str) -> set[int]:
    """Original line numbers that are not blank after cleaning."""
    return {n for n, line in enumerate(raw_log.split("\n"), start=1) if clean_line(line).strip()}


def gold_lines(raw_log: str, gold: EvidenceSpan) -> set[int]:
    """Labeled lines that carry content (blank lines in a label prove nothing)."""
    return span_lines([gold]) & content_lines(raw_log)


@dataclass(frozen=True)
class CaseScore:
    valid: bool  # the pipeline produced a report
    hit: bool
    precision: float
    recall: float
    f1: float
    visible: bool
    cited_lines: int
    unshown_lines: int


def score_case(
    gold: set[int],
    cited: set[int] | None,
    *,
    shown: set[int],
    hidden: set[int],
    content: set[int],
    log_line_count: int,
) -> CaseScore:
    """Score one prediction.

    shown:   lines the pipeline saw          hidden:  lines behind "... omitted ..." markers
    content: non-blank lines of the log      cited:   None when the pipeline gave no report
    """
    visible = bool(gold & shown)
    if cited is None:
        return CaseScore(False, False, 0.0, 0.0, 0.0, visible, 0, 0)
    unshown = {n for n in cited if n > log_line_count or n in hidden}
    cited_content = cited & content
    overlap = len(cited_content & gold)
    precision = overlap / len(cited_content) if cited_content else 0.0
    recall = overlap / len(gold) if gold else 0.0
    f1 = 2 * precision * recall / (precision + recall) if overlap else 0.0
    return CaseScore(
        True, overlap > 0, precision, recall, f1, visible, len(cited_content), len(unshown)
    )


def summarise(
    scores: Sequence[CaseScore],
    *,
    tokens_in: Sequence[int],
    tokens_out: Sequence[int],
    latencies: Sequence[float],
    llm_calls: int,
    cached_calls: int,
    categories: Iterable[str],
) -> dict[str, object]:
    n = len(scores)

    def mean(values: Iterable[float]) -> float:
        values = list(values)
        return round(statistics.mean(values), 4) if values else 0.0

    def median(values: Sequence[float]) -> float:
        return round(statistics.median(values), 3) if values else 0.0

    cited_total = sum(s.cited_lines + s.unshown_lines for s in scores)
    return {
        "cases": n,
        "valid_output_rate": mean(s.valid for s in scores),
        "evidence_visible_rate": mean(s.visible for s in scores),
        "hit_rate": mean(s.hit for s in scores),
        "mean_precision": mean(s.precision for s in scores),
        "mean_recall": mean(s.recall for s in scores),
        "mean_f1": mean(s.f1 for s in scores),
        "unshown_citation_rate": round(sum(s.unshown_lines for s in scores) / cited_total, 4)
        if cited_total
        else 0.0,
        "median_cited_lines": median([s.cited_lines for s in scores if s.valid]),
        "median_tokens_in": median(tokens_in),
        "median_tokens_out": median(tokens_out),
        "total_tokens": sum(tokens_in) + sum(tokens_out),
        "median_latency_s": median(latencies),
        "llm_calls": llm_calls,
        "cached_calls": cached_calls,
        "categories": dict(Counter(categories).most_common()),
    }
