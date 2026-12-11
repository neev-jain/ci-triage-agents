"""The shape every pipeline shares, so the evaluation can run any of them the same way.

A pipeline takes one failed CI run and returns a TriageReport (or an error), plus a record of
every LLM call it made, the extra log lines it read through tools, and a step-by-step trace.
Baselines, the single agent and the multi-agent graph all fit this.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

from ci_triage.llm import LLMResult
from ci_triage.reducer import ReducedLog
from ci_triage.schemas import TriageReport


@dataclass(frozen=True)
class CaseInput:
    case_id: str
    language: str
    raw_log: str
    view: ReducedLog  # the reduced log the pipeline is shown


@dataclass(frozen=True)
class TraceEvent:
    """One step of a pipeline run: which part acted, what it decided, and what it cost."""

    step: str  # e.g. "supervisor", "specialist:build", "verifier"
    detail: str
    model: str | None = None
    tokens_in: int = 0
    tokens_out: int = 0
    latency_s: float = 0.0

    @classmethod
    def from_calls(cls, step: str, detail: str, calls: Sequence[LLMResult]) -> TraceEvent:
        return cls(
            step,
            detail,
            model=", ".join(sorted({c.model for c in calls})) or None,
            tokens_in=sum(c.input_tokens for c in calls),
            tokens_out=sum(c.output_tokens for c in calls),
            latency_s=round(sum(c.latency_s for c in calls), 3),
        )


@dataclass
class PipelineOutput:
    report: TriageReport | None
    calls: list[LLMResult] = field(default_factory=list)
    error: str | None = None
    seen_lines: set[int] = field(default_factory=set)  # original lines read through tools
    trace: list[TraceEvent] = field(default_factory=list)
    route: str | None = None  # specialist the supervisor picked first (multi-agent only)


Pipeline = Callable[[CaseInput], PipelineOutput]
