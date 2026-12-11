"""The shape every pipeline shares, so the evaluation can run any of them the same way.

A pipeline takes one failed CI run and returns a TriageReport (or an error), plus a record of
every LLM call it made. Baselines, the single agent and the multi-agent graph all fit this.
"""

from __future__ import annotations

from collections.abc import Callable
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


@dataclass
class PipelineOutput:
    report: TriageReport | None
    calls: list[LLMResult] = field(default_factory=list)
    error: str | None = None


Pipeline = Callable[[CaseInput], PipelineOutput]
