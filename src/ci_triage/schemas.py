"""Data contracts shared by every agent.

Defining these first means each agent has a typed input and output, and the
evaluation code can score any pipeline (baseline or multi-agent) the same way.

Evidence is cited as line ranges only, never as copied text: the verifier reads
the lines from the log itself, so an agent cannot "quote" a line that doesn't
exist, and output stays short (Groq's free tier is limited in tokens per minute).
"""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, Field, model_validator

# Below this confidence a report must be routed to a human instead of trusted.
HUMAN_REVIEW_THRESHOLD = 0.6


class FailureCategory(StrEnum):
    TEST_FAILURE = "test"  # assertion failures, test errors
    BUILD = "build"  # compilation, syntax, type errors
    DEPENDENCY = "dependency"  # missing or conflicting packages
    INFRASTRUCTURE = "infra"  # runner, network, disk, timeouts
    FLAKY = "flaky"  # nondeterministic failure
    CONFIG = "config"  # CI or tool misconfiguration
    UNKNOWN = "unknown"


class EvidenceSpan(BaseModel):
    """An inclusive, 1-indexed range of ORIGINAL log line numbers.

    The reducer keeps original numbering, so agents cite lines that exist in the raw log and
    can be scored directly against human labels.
    """

    start_line: int = Field(ge=1)
    end_line: int = Field(ge=1)

    @model_validator(mode="after")
    def _check_range(self) -> EvidenceSpan:
        if self.end_line < self.start_line:
            raise ValueError(f"end_line ({self.end_line}) < start_line ({self.start_line})")
        return self

    @property
    def length(self) -> int:
        return self.end_line - self.start_line + 1


class Hypothesis(BaseModel):
    """What a specialist agent proposes. The verifier accepts or rejects it."""

    agent: str
    attempt: int = Field(default=1, ge=1)  # 1 = first try, 2+ = after verifier feedback
    category: FailureCategory
    root_cause: str = Field(min_length=1, max_length=1000)
    evidence: list[EvidenceSpan]
    confidence: float = Field(ge=0.0, le=1.0)
    suggested_fix: str | None = Field(default=None, max_length=1000)

    @model_validator(mode="after")
    def _require_evidence(self) -> Hypothesis:
        if self.category is not FailureCategory.UNKNOWN and not self.evidence:
            raise ValueError("a hypothesis must cite at least one evidence span")
        return self


class Diagnosis(BaseModel):
    """What a model returns when asked to diagnose a whole log (baselines, final answers)."""

    category: FailureCategory
    root_cause: str = Field(min_length=1, max_length=1000)
    evidence: list[EvidenceSpan] = Field(max_length=10)
    confidence: float = Field(ge=0.0, le=1.0)
    suggested_fix: str | None = Field(default=None, max_length=1000)

    @model_validator(mode="after")
    def _require_evidence(self) -> Diagnosis:
        if self.category is not FailureCategory.UNKNOWN and not self.evidence:
            raise ValueError("a diagnosis must cite at least one evidence span")
        return self

    def to_report(self, run_id: str, *, verifier_attempts: int = 0) -> TriageReport:
        uncertain = (
            self.category is FailureCategory.UNKNOWN or self.confidence < HUMAN_REVIEW_THRESHOLD
        )
        return TriageReport(
            run_id=run_id,
            category=self.category,
            root_cause=self.root_cause,
            evidence=self.evidence,
            confidence=self.confidence,
            suggested_fix=self.suggested_fix,
            needs_human_review=uncertain,
            verifier_attempts=verifier_attempts,
        )


class TriageReport(BaseModel):
    """Final output of the pipeline for one failed CI run."""

    run_id: str
    category: FailureCategory
    root_cause: str
    evidence: list[EvidenceSpan]
    confidence: float = Field(ge=0.0, le=1.0)
    suggested_fix: str | None = None
    needs_human_review: bool
    verifier_attempts: int = Field(ge=0)

    @model_validator(mode="after")
    def _uncertain_reports_need_review(self) -> TriageReport:
        uncertain = (
            self.category is FailureCategory.UNKNOWN or self.confidence < HUMAN_REVIEW_THRESHOLD
        )
        if uncertain and not self.needs_human_review:
            raise ValueError(
                "reports with unknown category or confidence below "
                f"{HUMAN_REVIEW_THRESHOLD} must set needs_human_review=True"
            )
        return self
