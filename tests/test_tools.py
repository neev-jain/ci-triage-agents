from typing import Any

from ci_triage.agents.base import CaseInput
from ci_triage.agents.single_agent import make_single_agent_pipeline
from ci_triage.agents.tools import LogTools, run_tool_agent
from ci_triage.config import AgentModel
from ci_triage.llm import Completion, LLMClient, LLMError, Messages, ToolCall
from ci_triage.reducer import reduce_log, select_relevant
from ci_triage.schemas import Diagnosis

LOG = "\n".join(
    [f"compiling unit_{chr(97 + i % 26)}{chr(97 + i // 26 % 26)}" for i in range(400)]
    + ["error: undefined reference to `vkCreateDevice'", "collect2: ld returned 1 exit status"]
)
ANSWER = (
    '{"category": "build", "root_cause": "linker cannot find vkCreateDevice",'
    ' "evidence": [{"start_line": 401, "end_line": 402}], "confidence": 0.8}'
)


class Scripted:
    def __init__(self, *replies: Completion | Exception) -> None:
        self.replies = list(replies)
        self.requests: list[dict[str, Any]] = []

    def complete(self, model: str, messages: Messages, **kwargs: Any) -> Completion:
        self.requests.append({"messages": list(messages), **kwargs})
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


def tool(name: str, args: str, call_id: str = "c1") -> Completion:
    return Completion("", 300, 20, (ToolCall(call_id, name, args),))


def test_search_returns_latest_matches_with_line_numbers() -> None:
    tools = LogTools(LOG)
    out = tools.search_log("undefined reference")
    assert "401: error: undefined reference" in out
    assert tools.seen == {401}


def test_search_with_broken_regex_falls_back_to_plain_text() -> None:
    tools = LogTools("a\nvalue [unclosed\nb")
    assert "2: value [unclosed" in tools.search_log("[unclosed")


def test_read_lines_is_capped_and_clamped() -> None:
    tools = LogTools(LOG)
    out = tools.read_lines(390, 9999)
    assert out.startswith("Lines 390-402 of 402")
    assert tools.seen == set(range(390, 403))
    tools.read_lines(1, 500)
    assert max(tools.seen - set(range(390, 403))) == 40  # at most 40 lines per call


def test_tool_errors_are_returned_to_the_model_not_raised() -> None:
    tools = LogTools(LOG)
    assert "Unknown tool" in tools.run("delete_log", "{}")
    assert "Tool call failed" in tools.run("read_lines", '{"start": "x"}')
    assert "Tool call failed" in tools.run("search_log", "not json")


def test_agent_uses_tool_then_answers() -> None:
    provider = Scripted(tool("search_log", '{"pattern": "error"}'), Completion(ANSWER, 900, 60))
    tools = LogTools(LOG)
    parsed, calls, error = run_tool_agent(
        LLMClient({"groq": provider}), AgentModel(model="groq/m"), [], tools, Diagnosis
    )
    assert parsed is not None and error is None and len(calls) == 2
    second = provider.requests[1]["messages"]
    assert second[-2]["tool_calls"][0]["function"]["name"] == "search_log"
    assert second[-1]["role"] == "tool" and "401:" in second[-1]["content"]
    assert 401 in tools.seen


def test_agent_is_forced_to_answer_when_tool_budget_runs_out() -> None:
    provider = Scripted(
        tool("read_lines", '{"start": 1, "end": 5}', "a"),
        tool("read_lines", '{"start": 6, "end": 9}', "b"),
        Completion(ANSWER, 900, 60),
    )
    parsed, calls, _ = run_tool_agent(
        LLMClient({"groq": provider}),
        AgentModel(model="groq/m"),
        [],
        LogTools(LOG),
        Diagnosis,
        max_tool_rounds=2,
    )
    assert parsed is not None and len(calls) == 3
    final = provider.requests[2]
    assert final["tools"] is None and final["json_mode"] is True
    assert "Tool budget used up" in final["messages"][-1]["content"]


# What Groq returns when gpt-oss "calls" a tool that does not exist instead of answering
REJECTED = LLMError(
    "Error code: 400 - Tool call validation failed: attempted to call tool 'json' "
    "which was not in request.tools"
)


def test_agent_answers_without_tools_after_a_rejected_tool_call() -> None:
    provider = Scripted(REJECTED, Completion(ANSWER, 900, 60))
    parsed, calls, error = run_tool_agent(
        LLMClient({"groq": provider}), AgentModel(model="groq/m"), [], LogTools(LOG), Diagnosis
    )
    assert parsed is not None and error is None and len(calls) == 1
    retry = provider.requests[1]
    assert retry["tools"] is None and retry["json_mode"] is True
    assert "Reply now with the JSON" in retry["messages"][-1]["content"]


def test_rejected_tool_call_is_retried_only_once() -> None:
    provider = Scripted(REJECTED, REJECTED)
    parsed, _, error = run_tool_agent(
        LLMClient({"groq": provider}), AgentModel(model="groq/m"), [], LogTools(LOG), Diagnosis
    )
    assert parsed is None and error is not None and "Tool call validation failed" in error


def test_other_model_errors_are_not_retried() -> None:
    provider = Scripted(LLMError("Error code: 401 - invalid api key"), Completion(ANSWER, 1, 1))
    parsed, _, error = run_tool_agent(
        LLMClient({"groq": provider}), AgentModel(model="groq/m"), [], LogTools(LOG), Diagnosis
    )
    assert parsed is None and error is not None and len(provider.requests) == 1


def test_agent_gets_one_repair_then_gives_up() -> None:
    provider = Scripted(Completion("not json", 10, 2), Completion("still not", 10, 2))
    parsed, calls, error = run_tool_agent(
        LLMClient({"groq": provider}), AgentModel(model="groq/m"), [], LogTools(LOG), Diagnosis
    )
    assert parsed is None and len(calls) == 2 and error is not None


def test_single_agent_pipeline_reports_lines_it_read() -> None:
    provider = Scripted(tool("read_lines", '{"start": 398, "end": 402}'), Completion(ANSWER, 1, 1))
    pipeline = make_single_agent_pipeline(LLMClient({"groq": provider}), AgentModel(model="groq/m"))
    view = select_relevant(reduce_log(LOG), max_lines=30)
    output = pipeline(CaseInput("x", "C++", LOG, view))
    assert output.report is not None and output.report.evidence[0].start_line == 401
    assert output.seen_lines == set(range(398, 403))
    assert "1 tool calls" in output.trace[0].detail
