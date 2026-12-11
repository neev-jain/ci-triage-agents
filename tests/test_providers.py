"""The real provider classes, talking HTTP to a fake transport: checks the exact requests."""

import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from ci_triage.config import Settings
from ci_triage.factory import PIPELINES, make_pipeline, prepare_case
from ci_triage.llm import LLMClient, LLMError, OllamaProvider, OpenAICompatibleProvider

USER = [{"role": "user", "content": "hi"}]


def recorder(response: dict[str, Any]) -> tuple[httpx.MockTransport, list[httpx.Request]]:
    seen: list[httpx.Request] = []

    def handle(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json=response)

    return httpx.MockTransport(handle), seen


def chat_completion(message: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": "x",
        "object": "chat.completion",
        "created": 0,
        "model": "m",
        "choices": [{"index": 0, "finish_reason": "stop", "message": message}],
        "usage": {"prompt_tokens": 42, "completion_tokens": 7, "total_tokens": 49},
    }


def test_openai_compatible_request_shape() -> None:
    transport, seen = recorder(chat_completion({"role": "assistant", "content": '{"ok": 1}'}))
    provider = OpenAICompatibleProvider(
        "https://api.example/v1", "gsk_test", http_client=httpx.Client(transport=transport)
    )
    result = provider.complete(
        "openai/gpt-oss-120b",
        USER,
        temperature=0.0,
        max_tokens=99,
        json_mode=True,
        extra={"reasoning_effort": "low"},
    )
    assert (result.text, result.input_tokens, result.output_tokens) == ('{"ok": 1}', 42, 7)
    request = seen[0]
    assert request.url.path == "/v1/chat/completions"
    assert request.headers["authorization"] == "Bearer gsk_test"
    body = json.loads(request.content)
    assert body["reasoning_effort"] == "low"  # provider-specific option passed through
    assert body["response_format"] == {"type": "json_object"}
    assert body["max_tokens"] == 99 and "tools" not in body


def test_openai_compatible_tool_calls_round_trip() -> None:
    message = {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {
                "id": "call_1",
                "type": "function",
                "function": {"name": "search_log", "arguments": '{"pattern": "error"}'},
            }
        ],
    }
    transport, seen = recorder(chat_completion(message))
    provider = OpenAICompatibleProvider(
        "https://api.example/v1", "k", http_client=httpx.Client(transport=transport)
    )
    tools = [{"type": "function", "function": {"name": "search_log", "parameters": {}}}]
    result = provider.complete(
        "m", USER, temperature=0, max_tokens=10, json_mode=True, extra={}, tools=tools
    )
    assert result.tool_calls[0].name == "search_log"
    body = json.loads(seen[0].content)
    assert body["tools"] == tools
    assert "response_format" not in body  # JSON mode and tools don't mix


def test_ollama_request_turns_thinking_off() -> None:
    transport, seen = recorder(
        {"message": {"content": '{"a": 1}'}, "prompt_eval_count": 30, "eval_count": 5}
    )
    provider = OllamaProvider("http://localhost:11434", transport=transport)
    result = provider.complete(
        "qwen3:1.7b", USER, temperature=0.0, max_tokens=50, json_mode=True, extra={}
    )
    assert (result.text, result.input_tokens) == ('{"a": 1}', 30)
    body = json.loads(seen[0].content)
    assert body["think"] is False and body["format"] == "json" and body["stream"] is False
    assert body["options"] == {"temperature": 0.0, "num_predict": 50}


def test_ollama_refuses_tools() -> None:
    provider = OllamaProvider("http://localhost:11434", transport=recorder({})[0])
    with pytest.raises(LLMError):
        provider.complete(
            "m", USER, temperature=0, max_tokens=5, json_mode=False, extra={}, tools=[{}]
        )


def test_client_registers_only_providers_with_keys(tmp_path: Path) -> None:
    client = LLMClient.from_settings(Settings.from_env({"GROQ_API_KEY": "gsk_x"}))
    assert set(client._providers) == {"ollama", "groq"}


@pytest.mark.parametrize("name", PIPELINES)
def test_factory_builds_every_pipeline_without_network(name: str) -> None:
    assert callable(make_pipeline(name, settings=Settings.from_env({})))


def test_factory_rejects_unknown_pipeline() -> None:
    with pytest.raises(ValueError, match="unknown pipeline"):
        make_pipeline("magic", settings=Settings.from_env({}))


def test_prepare_case_reduces_the_log() -> None:
    case = prepare_case("a\n\nb\nb\nb\n", language="Go", case_id="x")
    assert (case.language, case.case_id, len(case.view.lines)) == ("Go", "x", 2)
