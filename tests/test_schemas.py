import pytest
from pydantic import ValidationError

from ci_triage.schemas import EvidenceSpan, FailureCategory, Hypothesis, TriageReport


def test_evidence_span_rejects_reversed_range() -> None:
    with pytest.raises(ValidationError):
        EvidenceSpan(start_line=10, end_line=5)


def test_evidence_span_length_is_inclusive() -> None:
    assert EvidenceSpan(start_line=3, end_line=5).length == 3


def test_hypothesis_requires_evidence() -> None:
    with pytest.raises(ValidationError):
        Hypothesis(
            agent="test_analyst",
            category=FailureCategory.TEST_FAILURE,
            root_cause="AssertionError in test_parse_config",
            evidence=[],
            confidence=0.8,
        )


def test_hypothesis_parses_llm_style_json() -> None:
    raw = (
        '{"agent": "build_analyst", "category": "dependency",'
        ' "root_cause": "numpy 2.x is incompatible with the pinned pandas version",'
        ' "evidence": [{"start_line": 120, "end_line": 124}], "confidence": 0.72}'
    )
    h = Hypothesis.model_validate_json(raw)
    assert h.category is FailureCategory.DEPENDENCY
    assert h.evidence[0].length == 5


def test_confidence_out_of_range_is_rejected() -> None:
    with pytest.raises(ValidationError):
        Hypothesis(
            agent="infra_analyst",
            category=FailureCategory.INFRASTRUCTURE,
            root_cause="Runner ran out of disk space during docker build",
            evidence=[EvidenceSpan(start_line=1, end_line=1)],
            confidence=1.4,
        )


def _report(**overrides: object) -> TriageReport:
    fields: dict[str, object] = {
        "run_id": "r1",
        "category": FailureCategory.BUILD,
        "root_cause": "Missing semicolon in src/main.c",
        "evidence": [EvidenceSpan(start_line=40, end_line=41)],
        "confidence": 0.9,
        "needs_human_review": False,
        "verifier_attempts": 1,
    }
    fields.update(overrides)
    return TriageReport.model_validate(fields)


def test_confident_report_is_accepted() -> None:
    assert _report().needs_human_review is False


def test_unknown_category_must_be_flagged_for_review() -> None:
    with pytest.raises(ValidationError):
        _report(category=FailureCategory.UNKNOWN, evidence=[], confidence=0.2)


def test_low_confidence_must_be_flagged_for_review() -> None:
    with pytest.raises(ValidationError):
        _report(confidence=0.4)
    assert _report(confidence=0.4, needs_human_review=True).needs_human_review
