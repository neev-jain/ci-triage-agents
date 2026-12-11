from typing import Any

from ci_triage.agents.base import CaseInput
from ci_triage.agents.heuristic import guess_category, heuristic_pipeline
from ci_triage.agents.single_call import build_messages, make_single_call_pipeline
from ci_triage.config import AgentModel
from ci_triage.llm import Completion, LLMClient, Messages
from ci_triage.reducer import reduce_log
from ci_triage.schemas import FailureCategory

LOG = "\n".join(
    [
        "$ pip install -r requirements.txt",
        "Collecting numpyy",
        "ERROR: Could not find a version that satisfies the requirement numpyy",
        "ERROR: No matching distribution found for numpyy",
        'The command "pip install -r requirements.txt" failed and exited with 1 during .',
    ]
)
CASE = CaseInput("Python/acme@app/failed/1", "Python", LOG, reduce_log(LOG))


class ScriptedProvider:
    def __init__(self, *replies: str) -> None:
        self.replies = list(replies)
        self.messages: list[Messages] = []

    def complete(self, model: str, messages: Messages, **_: Any) -> Completion:
        self.messages.append(messages)
        return Completion(self.replies.pop(0), 500, 80)


def test_guess_category_rules() -> None:
    assert guess_category("ModuleNotFoundError: No module named 'x'") is FailureCategory.DEPENDENCY
    assert guess_category("E   AssertionError: 1 != 2") is FailureCategory.TEST_FAILURE
    assert guess_category("main.c:3: error: expected ';'") is FailureCategory.BUILD
    assert guess_category("No space left on device") is FailureCategory.INFRASTRUCTURE
    assert guess_category("all good") is FailureCategory.UNKNOWN
    # a Python exception name is not a compiler error
    assert guess_category("ValueError: bad value 3") is FailureCategory.UNKNOWN


def test_heuristic_skips_boilerplate_and_flags_for_review() -> None:
    report = heuristic_pipeline(CASE).report
    assert report is not None
    assert report.category is FailureCategory.DEPENDENCY
    assert report.evidence[0].start_line == 4  # last real error, not the "exited with 1" line
    assert report.needs_human_review  # keyword guesses are never trusted blindly


def test_heuristic_without_errors_says_unknown() -> None:
    quiet = "\n".join(f"step {chr(97 + i)}" for i in range(5))
    report = heuristic_pipeline(CaseInput("x", "Python", quiet, reduce_log(quiet))).report
    assert report is not None and report.category is FailureCategory.UNKNOWN


def test_prompt_shows_original_line_numbers() -> None:
    user = build_messages(CASE)[1]["content"]
    assert "3: ERROR: Could not find a version" in user
    assert "Repository language: Python" in user


def test_single_call_returns_report_and_token_counts() -> None:
    reply = (
        '{"category": "dependency", "root_cause": "numpyy is a typo for numpy",'
        ' "evidence": [{"start_line": 3, "end_line": 4}], "confidence": 0.85,'
        ' "suggested_fix": "Fix the package name in requirements.txt"}'
    )
    client = LLMClient({"groq": ScriptedProvider(reply)})
    pipeline = make_single_call_pipeline(client, AgentModel(model="groq/m"))
    output = pipeline(CASE)
    assert output.report is not None and not output.report.needs_human_review
    assert output.report.evidence[0].end_line == 4
    assert [c.input_tokens for c in output.calls] == [500]


def test_single_call_reports_error_when_model_never_returns_valid_json() -> None:
    client = LLMClient({"groq": ScriptedProvider("I think it's numpy", "Still prose")})
    output = make_single_call_pipeline(client, AgentModel(model="groq/m"))(CASE)
    assert output.report is None and output.error is not None
    assert len(output.calls) == 2  # tokens of the failed attempts are still counted


def test_single_call_without_provider_is_an_error_not_a_crash() -> None:
    output = make_single_call_pipeline(LLMClient({}), AgentModel(model="groq/m"))(CASE)
    assert output.report is None and output.error is not None and "no provider" in output.error
