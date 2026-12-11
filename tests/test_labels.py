import json
from pathlib import Path

from ci_triage.agents.base import CaseInput, PipelineOutput
from ci_triage.datasets import LabeledCase
from ci_triage.eval.labels import load_labels, parse_choice, save_label
from ci_triage.eval.runner import run_pipeline
from ci_triage.schemas import Diagnosis, EvidenceSpan, FailureCategory

SUGGESTION = FailureCategory.BUILD


def test_parse_choice() -> None:
    assert parse_choice("", SUGGESTION) is FailureCategory.BUILD  # Enter accepts
    assert parse_choice("t", SUGGESTION) is FailureCategory.TEST_FAILURE
    assert parse_choice(" D ", SUGGESTION) is FailureCategory.DEPENDENCY
    assert parse_choice("infra", SUGGESTION) is FailureCategory.INFRASTRUCTURE
    assert parse_choice("s", SUGGESTION) == "skip"
    assert parse_choice("q", SUGGESTION) == "quit"
    assert parse_choice("x", SUGGESTION) is None
    assert parse_choice("banana", SUGGESTION) is None


def test_labels_are_appended_and_the_latest_wins(tmp_path: Path) -> None:
    path = tmp_path / "labels" / "categories.jsonl"
    save_label(path, "a", FailureCategory.TEST_FAILURE)
    save_label(path, "b", FailureCategory.INFRASTRUCTURE)
    save_label(path, "a", FailureCategory.BUILD)  # corrected later
    assert load_labels(path) == {"a": FailureCategory.BUILD, "b": FailureCategory.INFRASTRUCTURE}
    assert load_labels(tmp_path / "missing.jsonl") == {}


def _case(root: Path, n: int) -> LabeledCase:
    path = root / "logs" / "Python" / "acme@app" / "failed" / f"{n}.log"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("setup\nModuleNotFoundError: No module named 'yaml'\ndone\n")
    return LabeledCase(
        case_id=f"c{n}",
        language="Python",
        repo="acme@app",
        log_file=f"Python/acme@app/failed/{n}.log",
        split="eval",
        evidence=EvidenceSpan(start_line=2, end_line=2),
        log_line_count=3,
    )


def test_category_accuracy_exact_and_by_specialist_group(tmp_path: Path) -> None:
    cases = [_case(tmp_path, 1), _case(tmp_path, 2), _case(tmp_path, 3)]

    def says_build(case: CaseInput) -> PipelineOutput:
        d = Diagnosis(
            category=FailureCategory.BUILD,
            root_cause="missing module",
            evidence=[EvidenceSpan(start_line=2, end_line=2)],
            confidence=0.9,
        )
        return PipelineOutput(d.to_report(case.case_id))

    labels = {
        "c1": FailureCategory.BUILD,  # exact match
        "c2": FailureCategory.DEPENDENCY,  # wrong type, right specialist (build group)
        # c3 unlabeled: not counted
    }
    summary = run_pipeline(
        "p", says_build, cases, dataset_root=tmp_path, out_dir=tmp_path / "o", labels=labels
    )
    assert summary["labeled_cases"] == 2
    assert summary["category_accuracy"] == 0.5
    assert summary["group_accuracy"] == 1.0
    first = json.loads((tmp_path / "o" / "predictions.jsonl").read_text().splitlines()[0])
    assert first["label"] == "build"


def test_without_labels_accuracy_is_none(tmp_path: Path) -> None:
    summary = run_pipeline(
        "p",
        lambda case: PipelineOutput(None, error="x"),
        [_case(tmp_path, 1)],
        dataset_root=tmp_path,
        out_dir=tmp_path / "o",
    )
    assert summary["category_accuracy"] is None and summary["labeled_cases"] == 0
