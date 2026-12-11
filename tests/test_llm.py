from pathlib import Path
from typing import Any

import httpx
import pytest

from ci_triage.config import AgentModel
from ci_triage.llm import Completion, LLMClient, LLMError, Messages, ToolCall, extract_json
from ci_triage.schemas import Diagnosis, FailureCategory


class FakeProvider:
    """Replays scripted replies; an Exception in the script is raised instead."""

    def __init__(self, *replies: str | Completion | Exception) -> None:
        self.replies = list(replies)
        self.calls: list[dict[str, Any]] = []

    def complete(
        self,
        model: str,
        messages: Messages,
        *,
        temperature: float,
        max_tokens: int,
        json_mode: bool,
        extra: dict[str, Any],
        tools: list[dict[str, Any]] | None = None,
    ) -> Completion:
        self.calls.append({"model": model, "messages": messages, "extra": extra, "tools": tools})
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        if isinstance(reply, Completion):
            return reply
        return Completion(reply, 100, 10)


AGENT = AgentModel(
    model="groq/big-model",
    fallback="gemini/backup-model",
    extra={"reasoning_effort": "low"},
)
MESSAGES = [{"role": "user", "content": "diagnose this"}]
GOOD = (
    '{"category": "dependency", "root_cause": "numpyy does not exist",'
    ' "evidence": [{"start_line": 3, "end_line": 4}], "confidence": 0.9}'
)


def test_routes_by_prefix_and_passes_extra_to_primary_only() -> None:
    groq, gemini = FakeProvider("hi"), FakeProvider()
    result = LLMClient({"groq": groq, "gemini": gemini}).complete(AGENT, MESSAGES)
    assert (result.text, result.model, result.input_tokens) == ("hi", "groq/big-model", 100)
    assert groq.calls[0]["model"] == "big-model"
    assert groq.calls[0]["extra"] == {"reasoning_effort": "low"}
    assert gemini.calls == []


def test_falls_back_when_primary_fails() -> None:
    groq = FakeProvider(httpx.ConnectError("down"))
    gemini = FakeProvider("from backup")
    result = LLMClient({"groq": groq, "gemini": gemini}).complete(AGENT, MESSAGES)
    assert (result.text, result.model) == ("from backup", "gemini/backup-model")
    assert gemini.calls[0]["extra"] == {}


def test_fallback_can_be_disabled_for_fair_evaluation() -> None:
    client = LLMClient(
        {"groq": FakeProvider(httpx.ConnectError("down")), "gemini": FakeProvider("x")}
    )
    with pytest.raises(LLMError, match="all models failed"):
        client.complete(AGENT, MESSAGES, use_fallback=False)


def test_missing_provider_is_a_clear_error() -> None:
    with pytest.raises(LLMError, match="no provider"):
        LLMClient({}).complete(AgentModel(model="groq/x"), MESSAGES)


def test_cache_returns_identical_request_without_calling_again(tmp_path: Path) -> None:
    groq = FakeProvider("first")
    client = LLMClient({"groq": groq}, cache_dir=tmp_path)
    first = client.complete(AGENT, MESSAGES)
    second = client.complete(AGENT, MESSAGES)
    assert (first.cached, second.cached, second.text) == (False, True, "first")
    assert len(groq.calls) == 1


def test_cache_key_changes_with_the_prompt(tmp_path: Path) -> None:
    groq = FakeProvider("a", "b")
    client = LLMClient({"groq": groq}, cache_dir=tmp_path)
    client.complete(AGENT, MESSAGES)
    assert client.complete(AGENT, [{"role": "user", "content": "other"}]).text == "b"


def test_complete_json_parses_valid_reply() -> None:
    client = LLMClient({"groq": FakeProvider(GOOD)})
    parsed, calls, error = client.complete_json(AGENT, MESSAGES, Diagnosis)
    assert parsed is not None and parsed.category is FailureCategory.DEPENDENCY
    assert (len(calls), error) == (1, None)


def test_complete_json_repairs_once_with_the_error_shown() -> None:
    bad = '{"category": "dependency", "root_cause": "x", "evidence": [], "confidence": 2}'
    groq = FakeProvider(bad, GOOD)
    parsed, calls, error = LLMClient({"groq": groq}).complete_json(AGENT, MESSAGES, Diagnosis)
    assert parsed is not None and len(calls) == 2 and error is None
    repair_request = groq.calls[1]["messages"]
    assert repair_request[-2] == {"role": "assistant", "content": bad}
    assert "not valid" in repair_request[-1]["content"]


def test_complete_json_gives_up_after_repair_attempts() -> None:
    client = LLMClient({"groq": FakeProvider("nope", "still nope")})
    parsed, calls, error = client.complete_json(AGENT, MESSAGES, Diagnosis)
    assert parsed is None and len(calls) == 2
    assert error is not None and "no JSON object" in error


def test_extract_json_handles_fences_and_prose() -> None:
    assert extract_json('Sure!\n```json\n{"a": 1}\n```\nDone.') == '{"a": 1}'
    assert extract_json('Answer: {"a": {"b": 2}} hope that helps') == '{"a": {"b": 2}}'
    with pytest.raises(ValueError):
        extract_json("no json here")


def test_tool_calls_are_returned_and_survive_the_cache(tmp_path: Path) -> None:
    call = ToolCall("call_1", "search_log", '{"pattern": "error"}')
    groq = FakeProvider(Completion("", 50, 5, (call,)))
    client = LLMClient({"groq": groq}, cache_dir=tmp_path)
    tools = [{"type": "function", "function": {"name": "search_log", "parameters": {}}}]
    first = client.complete(AGENT, MESSAGES, tools=tools, json_mode=False)
    again = client.complete(AGENT, MESSAGES, tools=tools, json_mode=False)
    assert first.tool_calls == again.tool_calls == (call,)
    assert again.cached and groq.calls[0]["tools"] == tools
    assert first.assistant_message()["tool_calls"][0]["function"]["name"] == "search_log"
