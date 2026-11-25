from pathlib import Path

from ci_triage.datasets import (
    LabeledCase,
    load_logchunks,
    locate_chunk,
    read_jsonl,
    split_by_repo,
    write_jsonl,
)
from ci_triage.schemas import EvidenceSpan

LOG = """\
travis_fold:start:install\r\x1b[0K$ pip install -r requirements.txt
Collecting numpy
\x1b[31;1mERROR: Could not find a version that satisfies the requirement numpyy\x1b[0m
ERROR: No matching distribution found for numpyy

The command "pip install -r requirements.txt" failed and exited with 1 during .
"""

LABELS = """\
<?xml version="1.0" encoding="UTF-8"?>
<logs>
  <log>
    <Log>Python/acme@widgets/failed/1001.log</Log>
    <Keywords>Could not find, No matching distribution</Keywords>
    <Category>2</Category>
    <Chunk>ERROR: Could not find a version that satisfies the requirement numpyy
ERROR: No matching distribution found for numpyy</Chunk>
  </log>
</logs>
"""


def _make_dataset(root: Path) -> Path:
    log_path = root / "logs" / "Python" / "acme@widgets" / "failed" / "1001.log"
    log_path.parent.mkdir(parents=True)
    log_path.write_text(LOG, encoding="utf-8")
    label_path = root / "build-failure-reason" / "Python" / "acme@widgets.xml"
    label_path.parent.mkdir(parents=True)
    label_path.write_text(LABELS, encoding="utf-8")
    return root


def test_load_logchunks_parses_records(tmp_path: Path) -> None:
    [case] = load_logchunks(_make_dataset(tmp_path))
    assert case.case_id == "Python/acme@widgets/failed/1001"
    assert (case.language, case.repo) == ("Python", "acme@widgets")
    assert case.keywords == ("Could not find", "No matching distribution")
    assert case.structure_category == 2
    assert "numpyy" in case.read_log(tmp_path)


def test_locate_chunk_ignores_colours_and_whitespace(tmp_path: Path) -> None:
    [case] = load_logchunks(_make_dataset(tmp_path))
    assert locate_chunk(case.read_log(tmp_path), case.chunk) == EvidenceSpan(
        start_line=3, end_line=4
    )


def test_locate_chunk_matches_text_wrapped_differently() -> None:
    log = "a\nbuild failed: undefined\nreference to foo\nz"
    assert locate_chunk(log, "build failed: undefined reference to foo") == EvidenceSpan(
        start_line=2, end_line=3
    )


def test_locate_chunk_returns_none_when_absent() -> None:
    assert locate_chunk("a\nb\nc", "segmentation fault") is None
    assert locate_chunk("a\nb", "   ") is None


def test_split_by_repo_is_deterministic_and_whole_repo() -> None:
    repos = [f"org@repo{i}" for i in range(80)]
    first = split_by_repo(repos, dev_fraction=0.25, seed=42)
    assert first == split_by_repo(reversed(repos), dev_fraction=0.25, seed=42)
    assert sum(v == "dev" for v in first.values()) == 20
    assert set(first) == set(repos)


def test_labeled_cases_round_trip_through_jsonl(tmp_path: Path) -> None:
    case = LabeledCase(
        case_id="Python/acme@widgets/failed/1001",
        language="Python",
        repo="acme@widgets",
        log_file="Python/acme@widgets/failed/1001.log",
        split="dev",
        evidence=EvidenceSpan(start_line=3, end_line=4),
        log_line_count=6,
    )
    path = tmp_path / "cases.jsonl"
    write_jsonl([case], path)
    assert read_jsonl(path) == [case]
