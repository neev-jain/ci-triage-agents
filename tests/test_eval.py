import json
from collections.abc import Callable
from pathlib import Path

from ci_triage.agents.base import CaseInput, PipelineOutput
from ci_triage.agents.heuristic import heuristic_pipeline
from ci_triage.datasets import LabeledCase
from ci_triage.eval.metrics import gold_lines, score_case
from ci_triage.eval.runner import run_pipeline, sample_cases
from ci_triage.schemas import EvidenceSpan, FailureCategory

ALL = set(range(1, 100))


def test_perfect_citation_scores_full_marks() -> None:
    s = score_case(
        {10, 11, 12}, {10, 11, 12}, shown=ALL, hidden=set(), content=ALL, log_line_count=99
    )
    assert (s.hit, s.precision, s.recall, s.f1, s.unshown_lines) == (True, 1.0, 1.0, 1.0, 0)


def test_citing_too_much_lowers_precision_not_recall() -> None:
    s = score_case(
        {10, 11}, set(range(1, 21)), shown=ALL, hidden=set(), content=ALL, log_line_count=99
    )
    assert s.recall == 1.0 and s.precision == 0.1


def test_blank_cited_lines_do_not_hurt_precision() -> None:
    content = ALL - {11}  # line 11 is blank
    s = score_case(
        {10, 12}, {10, 11, 12}, shown=content, hidden=set(), content=content, log_line_count=99
    )
    assert (s.precision, s.unshown_lines) == (1.0, 0)


def test_missing_report_is_invalid_and_scores_zero() -> None:
    s = score_case({10}, None, shown={10}, hidden=set(), content=ALL, log_line_count=20)
    assert (s.valid, s.hit, s.f1, s.visible) == (False, False, 0.0, True)


def test_counts_citations_of_hidden_or_nonexistent_lines() -> None:
    # 52-line log, lines 46-52 hidden behind an "omitted" marker; cites 45-55:
    # 46-52 were never shown (7 lines) and 53-55 do not exist (3 lines)
    s = score_case(
        {45},
        set(range(45, 56)),
        shown=set(range(1, 46)),
        hidden=set(range(46, 53)),
        content=set(range(1, 53)),
        log_line_count=52,
    )
    assert s.unshown_lines == 10


def test_gold_lines_ignore_blank_lines() -> None:
    raw = "a\nerror one\n\n\x1b[0m\nerror two\nz"
    assert gold_lines(raw, EvidenceSpan(start_line=2, end_line=5)) == {2, 5}


def _case(repo: str, n: int) -> LabeledCase:
    return LabeledCase(
        case_id=f"Python/{repo}/failed/{n}",
        language="Python",
        repo=repo,
        log_file=f"Python/{repo}/failed/{n}.log",
        split="dev",
        evidence=EvidenceSpan(start_line=1, end_line=1),
        log_line_count=10,
    )


def test_sample_spreads_across_repos_and_is_repeatable() -> None:
    cases = [_case("big@repo", i) for i in range(50)] + [_case(f"r@{k}", 0) for k in range(4)]
    picked = sample_cases(cases, 5)
    assert len({c.repo for c in picked}) == 5
    assert picked == sample_cases(list(reversed(cases)), 5)


def _dataset(root: Path) -> list[LabeledCase]:
    lines = [f"step {chr(97 + i % 26)}{i}" for i in range(300)]
    lines[150] = "E   AssertionError: expected 3, got 4"
    lines[151] = "FAILED tests/test_parse.py::test_count"
    lines.append('The command "pytest" exited with 1.')
    path = root / "logs" / "Python" / "acme@app" / "failed" / "1.log"
    path.parent.mkdir(parents=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    case = _case("acme@app", 1)
    return [
        LabeledCase(**{**case.__dict__, "evidence": EvidenceSpan(start_line=151, end_line=152)})
    ]


def test_heuristic_finds_the_assertion_not_the_boilerplate(tmp_path: Path) -> None:
    [case] = _dataset(tmp_path)
    summary = run_pipeline(
        "heuristic",
        heuristic_pipeline,
        [case],
        dataset_root=tmp_path,
        out_dir=tmp_path / "out",
        max_lines=60,
    )
    assert summary["hit_rate"] == 1.0
    assert summary["categories"] == {"test": 1}
    record = json.loads((tmp_path / "out" / "predictions.jsonl").read_text())
    assert record["report"]["evidence"][0]["start_line"] == 152  # the FAILED line, 1-indexed


def test_runner_records_pipeline_errors(tmp_path: Path) -> None:
    def broken(_: CaseInput) -> PipelineOutput:
        return PipelineOutput(report=None, error="model unavailable")

    summary = run_pipeline(
        "broken", broken, _dataset(tmp_path), dataset_root=tmp_path, out_dir=tmp_path / "out"
    )
    assert (summary["valid_output_rate"], summary["categories"]) == (0.0, {"error": 1})
    record = json.loads((tmp_path / "out" / "predictions.jsonl").read_text())
    assert record["error"] == "model unavailable"


def _routed(route: str | None) -> Callable[[CaseInput], PipelineOutput]:
    """A fake pipeline that only reports which specialist its supervisor picked."""

    def pipeline(_: CaseInput) -> PipelineOutput:
        return PipelineOutput(report=None, error="not needed here", route=route)

    return pipeline


def test_routing_accuracy_compares_first_specialist_with_the_label_group(tmp_path: Path) -> None:
    [case] = _dataset(tmp_path)
    for route, label, expected in [
        ("test", FailureCategory.TEST_FAILURE, 1.0),
        ("build", FailureCategory.TEST_FAILURE, 0.0),
        ("build", FailureCategory.DEPENDENCY, 1.0),  # dependency belongs to the build group
    ]:
        summary = run_pipeline(
            "multi",
            _routed(route),
            [case],
            dataset_root=tmp_path,
            out_dir=tmp_path / "out",
            labels={case.case_id: label},
        )
        assert (summary["routed_cases"], summary["routing_accuracy"]) == (1, expected)
    record = json.loads((tmp_path / "out" / "predictions.jsonl").read_text())
    assert record["route"] == "build"


def test_routing_skips_unknown_labels_and_pipelines_without_a_supervisor(tmp_path: Path) -> None:
    [case] = _dataset(tmp_path)
    for pipeline, label in [
        (_routed("build"), FailureCategory.UNKNOWN),
        (_routed(None), FailureCategory.BUILD),
    ]:
        summary = run_pipeline(
            "x",
            pipeline,
            [case],
            dataset_root=tmp_path,
            out_dir=tmp_path / "out",
            labels={case.case_id: label},
        )
        assert (summary["routed_cases"], summary["routing_accuracy"]) == (0, None)
