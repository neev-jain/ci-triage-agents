import io
import json
from pathlib import Path

import pytest

from ci_triage.cli import main

LOG = 'setup ok\nModuleNotFoundError: No module named yaml\nThe command "pytest" exited with 1.\n'


def test_diagnose_file_as_text(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    log = tmp_path / "job.log"
    log.write_text(LOG)
    assert main(["diagnose", str(log), "--pipeline", "heuristic"]) == 0
    out = capsys.readouterr().out
    assert "Category:   dependency" in out
    assert ">      2 | ModuleNotFoundError" in out
    assert "      4 |" not in out  # no phantom line after the final newline
    assert "heuristic" in out  # trace


def test_diagnose_stdin_as_json(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr("sys.stdin", io.StringIO(LOG))
    assert main(["diagnose", "-", "--pipeline", "heuristic", "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["report"]["category"] == "dependency"
    assert data["report"]["run_id"] == "stdin"
    assert data["llm_calls"] == 0


def test_missing_file_is_an_error(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["diagnose", "/no/such/file.log", "--pipeline", "heuristic"]) == 1
    assert "No such file" in capsys.readouterr().err
