import json
from collections.abc import Callable
from typing import Any

import httpx

from ci_triage.agents.base import CaseInput
from ci_triage.agents.multi_agent import (
    SUPERVISOR_PROMPT,
    RouteDecision,
    build_graph,
    check_evidence,
    hint_lines,
    make_multi_agent_pipeline,
    unread_error_groups,
)
from ci_triage.config import AgentModel
from ci_triage.llm import Completion, LLMClient, Messages, ToolCall
from ci_triage.reducer import reduce_log, select_relevant
from ci_triage.schemas import EvidenceSpan, FailureCategory, Hypothesis

NOISE = [f"compiling unit_{chr(97 + i % 26)}{chr(97 + i // 26 % 26)}" for i in range(300)]
LOG_LINES = [*NOISE]
LOG_LINES[249] = "src/render.cpp:88: error: 'vkQueueSubmit2' was not declared in this scope"
LOG_LINES[250] = "make[2]: *** [render.o] Error 1"
LOG_LINES += ['The command "make" exited with 2.']
LOG = "\n".join(LOG_LINES)
VIEW = select_relevant(reduce_log(LOG), max_lines=60)
CASE = CaseInput("C++/acme@engine/failed/1", "C++", LOG, VIEW)

GOOD = {
    "category": "build",
    "root_cause": "vkQueueSubmit2 is not declared: the Vulkan headers are too old",
    "evidence": [{"start_line": 250, "end_line": 251}],
    "confidence": 0.85,
    "suggested_fix": "Update the Vulkan SDK in the CI image",
}
MODELS = {
    role: AgentModel(model="ollama_chat/small" if role == "supervisor" else "groq/big")
    for role in ("supervisor", "test_analyst", "build_analyst", "infra_analyst", "verifier")
}

Reply = Callable[[Messages], str | Completion]


class RoleProvider:
    """Answers by looking at which agent is asking (specialists run in parallel)."""

    def __init__(self, **replies: Reply | str) -> None:
        self.replies = replies
        self.asked: list[str] = []

    def role(self, messages: Messages) -> str:
        system = str(messages[0]["content"])
        if system.startswith("You route"):
            return "supervisor"
        if system.startswith("You check one claim"):
            return "judge"
        return system.split("You are the ")[1].split(" specialist")[0]

    def complete(self, model: str, messages: Messages, **_: Any) -> Completion:
        role = self.role(messages)
        self.asked.append(role)
        reply = self.replies[role]
        if isinstance(reply, str) and reply == "ERROR":
            raise httpx.ConnectError("model down")
        answer = reply(messages) if callable(reply) else reply
        return answer if isinstance(answer, Completion) else Completion(answer, 400, 40)


def route(*names: str) -> str:
    return json.dumps({"specialists": list(names), "reason": "test"})


def verdict(supported: bool) -> str:
    return json.dumps({"supported": supported, "reason": "checked"})


def run(provider: RoleProvider, **options: Any) -> Any:
    client = LLMClient({"groq": provider, "ollama": provider})
    return make_multi_agent_pipeline(client, MODELS, **options)(CASE)


def test_happy_path_routes_verifies_and_reports() -> None:
    provider = RoleProvider(supervisor=route("build"), build=json.dumps(GOOD), judge=verdict(True))
    output = run(provider)
    report = output.report
    assert report is not None and report.category is FailureCategory.BUILD
    assert report.evidence == [EvidenceSpan(start_line=250, end_line=251)]
    assert (report.verifier_attempts, report.needs_human_review) == (1, False)
    assert report.suggested_fix == GOOD["suggested_fix"]
    assert [e.step for e in output.trace] == [
        "supervisor",
        "specialist:build",
        "verifier",
        "reporter",
    ]
    assert provider.asked == ["supervisor", "build", "judge"]
    assert output.route == "build"


def test_citation_of_missing_lines_is_rejected_by_code_then_fixed() -> None:
    def build(messages: Messages) -> str:
        if "do not exist" in messages[-1]["content"]:  # the verifier's feedback arrived
            return json.dumps(GOOD)
        return json.dumps({**GOOD, "evidence": [{"start_line": 9000, "end_line": 9001}]})

    provider = RoleProvider(supervisor=route("build"), build=build, judge=verdict(True))
    output = run(provider)
    assert output.report.verifier_attempts == 2
    assert output.report.evidence[0].start_line == 250
    assert provider.asked.count("judge") == 1  # the bad citation never reached the LLM judge


def test_unsupported_claims_end_in_human_review_after_max_attempts() -> None:
    provider = RoleProvider(supervisor=route("build"), build=json.dumps(GOOD), judge=verdict(False))
    output = run(provider, max_attempts=3)
    report = output.report
    assert report.needs_human_review and report.root_cause.startswith("Unverified:")
    assert report.verifier_attempts == 3 and report.confidence <= 0.5
    assert provider.asked.count("build") == 3


def test_supervisor_failure_falls_back_to_keyword_routing() -> None:
    provider = RoleProvider(supervisor="ERROR", build=json.dumps(GOOD), judge=verdict(True))
    output = run(provider)
    assert "keyword fallback to build" in output.trace[0].detail
    assert output.report.category is FailureCategory.BUILD


def test_parallel_specialists_and_only_the_supported_one_wins() -> None:
    wrong = {**GOOD, "category": "test", "root_cause": "a test failed", "confidence": 0.9}

    def judge(messages: Messages) -> str:
        return verdict("Claimed category: build" in messages[1]["content"])

    provider = RoleProvider(
        supervisor=route("test", "build"),
        test=json.dumps(wrong),
        build=json.dumps(GOOD),
        judge=judge,
    )
    output = run(provider)
    assert output.report.category is FailureCategory.BUILD  # less confident, but verified
    assert {e.step for e in output.trace} >= {"specialist:test", "specialist:build"}


def test_all_specialists_failing_is_an_error_not_a_diagnosis() -> None:
    provider = RoleProvider(supervisor=route("build"), build="ERROR", judge=verdict(True))
    output = run(provider)
    assert output.report is None and output.error is not None and "build" in output.error


def test_without_verification_the_most_confident_answer_is_trusted() -> None:
    provider = RoleProvider(supervisor=route("build"), build=json.dumps(GOOD), judge="ERROR")
    output = run(provider, verify=False)
    assert output.report.category is FailureCategory.BUILD
    assert output.report.needs_human_review  # unverified answers always go to a human
    assert "judge" not in provider.asked


def test_check_evidence_flags_unseen_hidden_lines_unless_read_with_tools() -> None:
    h = Hypothesis(
        agent="build",
        category=FailureCategory.BUILD,
        root_cause="x",
        evidence=[EvidenceSpan(start_line=100, end_line=101)],
        confidence=0.8,
    )
    common: dict[str, Any] = {
        "log_line_count": 301,
        "hidden": set(range(90, 120)),
        "content": set(range(1, 302)),
    }
    assert "never saw" in check_evidence(h, seen=set(), **common)[0]
    assert check_evidence(h, seen={100, 101}, **common) == []


def test_route_decision_dedupes_and_keeps_at_most_two() -> None:
    decision = RouteDecision.model_validate(
        {"specialists": ["build", "build", "test", "infra"], "reason": ""}
    )
    assert decision.specialists == ["build", "test"]


def test_supervisor_sees_error_lines_not_the_noise() -> None:
    hints = hint_lines(CASE)
    assert "250: src/render.cpp:88: error" in hints
    assert hints.count("compiling unit_") < 10


def test_graph_shape_can_be_drawn_for_the_readme() -> None:
    graph = build_graph(LLMClient({}), MODELS)
    mermaid = graph.get_graph().draw_mermaid()
    for node in ("supervisor", "specialist", "verifier", "reporter"):
        assert node in mermaid


def hypothesis(start: int, end: int) -> Hypothesis:
    return Hypothesis(
        agent="test",
        category=FailureCategory.TEST_FAILURE,
        root_cause="x",
        evidence=[EvidenceSpan(start_line=start, end_line=end)],
        confidence=0.9,
    )


def test_unread_error_groups_names_the_earliest_groups_before_the_evidence() -> None:
    hidden_errors = [10, 12, 30, 50, 70, 290]  # 10 and 12 are close: one group
    groups = unread_error_groups(hypothesis(200, 201), hidden_errors=hidden_errors, seen=set())
    assert groups == [(10, 12), (30, 30), (50, 50)]  # at most 3; 290 comes after the evidence


def test_unread_error_groups_are_satisfied_by_reading_them() -> None:
    h = hypothesis(200, 201)
    hidden_errors = [10, 30, 50, 70]
    assert unread_error_groups(h, hidden_errors=hidden_errors, seen={30}) == [(10, 10), (50, 50)]
    # Reading the named groups is enough: later groups (70) are not named on the retry
    assert unread_error_groups(h, hidden_errors=hidden_errors, seen={10, 30, 50}) == []


def test_unread_error_groups_are_capped_to_one_read_call() -> None:
    groups = unread_error_groups(hypothesis(500, 500), hidden_errors=range(100, 200, 3), seen=set())
    assert groups == [(100, 139)]


def test_unread_error_groups_ignore_errors_after_the_evidence() -> None:
    assert unread_error_groups(hypothesis(5, 6), hidden_errors=[50, 60], seen=set()) == []


# Root cause early in the log, symptoms at the end; a tight budget hides the cause.
EARLY = [*NOISE]
EARLY[49] = "fatal: unable to access 'https://github.com/acme/vendor.git': Could not resolve host"
EARLY[297] = "FAILED tests/test_vendor.py::test_import - ModuleNotFoundError"
EARLY += ['The command "make test" exited with 1.']
EARLY_LOG = "\n".join(EARLY)
EARLY_CASE = CaseInput(
    "C++/acme@engine/failed/2",
    "C++",
    EARLY_LOG,
    select_relevant(reduce_log(EARLY_LOG), max_lines=45),
)
SYMPTOM = {
    **GOOD,
    "category": "test",
    "root_cause": "a test failed",
    "evidence": [{"start_line": 298, "end_line": 298}],
}
CAUSE = {
    **GOOD,
    "category": "infra",
    "root_cause": "git could not resolve github.com",
    "evidence": [{"start_line": 50, "end_line": 50}],
}


def test_verifier_rejects_a_symptom_when_hidden_errors_come_first() -> None:
    assert 50 in EARLY_CASE.view.hidden_error_lines()  # the reducer hid the real cause

    def specialist(messages: Messages) -> str | Completion:
        last = str(messages[-1]["content"])
        if "you never read them: lines 50" in last:  # verifier feedback names the range
            return Completion(
                "", 400, 40, (ToolCall("c1", "read_lines", '{"start": 45, "end": 55}'),)
            )
        if messages[-1]["role"] == "tool":
            return json.dumps(CAUSE)
        return json.dumps(SYMPTOM)

    provider = RoleProvider(supervisor=route("test"), test=specialist, judge=verdict(True))
    client = LLMClient({"groq": provider, "ollama": provider})
    output = make_multi_agent_pipeline(client, MODELS)(EARLY_CASE)
    report = output.report
    assert report is not None and report.evidence[0].start_line == 50
    assert report.verifier_attempts == 2
    assert provider.asked.count("judge") == 1  # the symptom never reached the LLM judge
    assert "rejected (code)" in output.trace[2].detail


def test_supervisor_prompt_does_not_favour_one_specialist() -> None:
    # A single ["build"] example made the 1.7B model route everything to build
    for name in ("test", "build", "infra"):
        assert SUPERVISOR_PROMPT.count(f'"specialists": ["{name}"]') == 1
    assert SUPERVISOR_PROMPT.index('"reason"') < SUPERVISOR_PROMPT.index('"specialists"')
    assert list(RouteDecision.model_fields) == ["reason", "specialists"]
