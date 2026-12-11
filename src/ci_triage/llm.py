"""One small client for every model the project uses.

Model ids look like "provider/model":
    groq/openai/gpt-oss-120b      Groq, OpenAI-compatible API
    gemini/gemini-2.5-flash       Google Gemini, OpenAI-compatible API
    ollama_chat/qwen3:1.7b        local Ollama, native API (so thinking can be turned off)

What the client adds on top of a raw API call:
- a disk cache: the same request never costs tokens twice, so evaluation reruns are free
- retries on rate limits (the openai SDK waits and retries on HTTP 429 by itself)
- an optional fallback model when the primary one fails
- `complete_json`: parse the reply into a Pydantic model, and if that fails, show the model
  its own error once and ask again
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Protocol, TypeVar, cast

import httpx
import openai
from openai.types.chat import ChatCompletionMessageParam
from openai.types.shared_params import ResponseFormatJSONObject
from pydantic import BaseModel, ValidationError

from ci_triage.config import AgentModel, Settings

Messages = list[dict[str, str]]
T = TypeVar("T", bound=BaseModel)

OPENAI_COMPATIBLE_URLS = {
    "groq": "https://api.groq.com/openai/v1",
    "gemini": "https://generativelanguage.googleapis.com/v1beta/openai/",
}


class LLMError(RuntimeError):
    """Every configured model failed for this request."""


@dataclass(frozen=True)
class LLMResult:
    text: str
    model: str  # the model id that actually answered (primary or fallback)
    input_tokens: int
    output_tokens: int
    latency_s: float
    cached: bool = False


class Provider(Protocol):
    def complete(
        self,
        model: str,
        messages: Messages,
        *,
        temperature: float,
        max_tokens: int,
        json_mode: bool,
        extra: dict[str, Any],
    ) -> tuple[str, int, int]:
        """Return (text, input_tokens, output_tokens)."""
        ...


class OpenAICompatibleProvider:
    """Groq and Gemini both accept OpenAI-style requests, so one class serves both."""

    def __init__(self, base_url: str, api_key: str, *, max_retries: int = 5) -> None:
        self._client = openai.OpenAI(
            base_url=base_url, api_key=api_key, max_retries=max_retries, timeout=120
        )

    def complete(
        self,
        model: str,
        messages: Messages,
        *,
        temperature: float,
        max_tokens: int,
        json_mode: bool,
        extra: dict[str, Any],
    ) -> tuple[str, int, int]:
        response_format: ResponseFormatJSONObject | openai.Omit = (
            {"type": "json_object"} if json_mode else openai.omit
        )
        response = self._client.chat.completions.create(
            model=model,
            messages=cast(list[ChatCompletionMessageParam], messages),
            temperature=temperature,
            max_tokens=max_tokens,
            response_format=response_format,
            extra_body=extra or None,  # provider-specific fields, sent as-is
        )
        usage = response.usage
        return (
            response.choices[0].message.content or "",
            usage.prompt_tokens if usage else 0,
            usage.completion_tokens if usage else 0,
        )


class OllamaProvider:
    """Local models through Ollama's native API, which lets us turn qwen3's thinking off."""

    def __init__(self, base_url: str) -> None:
        self._client = httpx.Client(base_url=base_url, timeout=300)

    def complete(
        self,
        model: str,
        messages: Messages,
        *,
        temperature: float,
        max_tokens: int,
        json_mode: bool,
        extra: dict[str, Any],
    ) -> tuple[str, int, int]:
        body: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "stream": False,
            "think": False,
            "options": {"temperature": temperature, "num_predict": max_tokens},
        }
        if json_mode:
            body["format"] = "json"
        response = self._client.post("/api/chat", json=body)
        response.raise_for_status()
        data = response.json()
        return (
            data.get("message", {}).get("content", ""),
            int(data.get("prompt_eval_count", 0)),
            int(data.get("eval_count", 0)),
        )


# Errors that mean "this model failed, try the fallback" rather than "our code is wrong".
FALLBACK_ERRORS = (LLMError, openai.APIError, httpx.HTTPError, TimeoutError)


class LLMClient:
    def __init__(self, providers: dict[str, Provider], cache_dir: Path | None = None) -> None:
        self._providers = providers
        self._cache_dir = cache_dir

    @classmethod
    def from_settings(cls, settings: Settings, *, use_cache: bool = True) -> LLMClient:
        """Register only the providers we have credentials for."""
        providers: dict[str, Provider] = {"ollama": OllamaProvider(settings.ollama_base_url)}
        if settings.groq_api_key:
            providers["groq"] = OpenAICompatibleProvider(
                OPENAI_COMPATIBLE_URLS["groq"], settings.groq_api_key.get_secret_value()
            )
        if settings.gemini_api_key:
            providers["gemini"] = OpenAICompatibleProvider(
                OPENAI_COMPATIBLE_URLS["gemini"], settings.gemini_api_key.get_secret_value()
            )
        return cls(providers, settings.cache_dir if use_cache else None)

    def _route(self, model_id: str) -> tuple[Provider, str]:
        prefix, _, name = model_id.partition("/")
        provider_name = "ollama" if prefix in ("ollama", "ollama_chat") else prefix
        if provider_name not in self._providers:
            raise LLMError(f"no provider for {model_id!r} (missing API key or unknown prefix)")
        return self._providers[provider_name], name

    def complete(
        self,
        agent: AgentModel,
        messages: Messages,
        *,
        json_mode: bool = True,
        use_fallback: bool = True,
    ) -> LLMResult:
        attempts = [(agent.model, agent.extra)]
        if use_fallback and agent.fallback:
            attempts.append((agent.fallback, {}))
        failures: list[str] = []
        for model_id, extra in attempts:
            request = {
                "model": model_id,
                "messages": messages,
                "temperature": agent.temperature,
                "max_tokens": agent.max_tokens,
                "json_mode": json_mode,
                "extra": extra,
            }
            cached = self._cache_get(request)
            if cached is not None:
                return cached
            try:
                provider, name = self._route(model_id)
                start = time.perf_counter()
                text, tokens_in, tokens_out = provider.complete(
                    name,
                    messages,
                    temperature=agent.temperature,
                    max_tokens=agent.max_tokens,
                    json_mode=json_mode,
                    extra=extra,
                )
            except FALLBACK_ERRORS as error:
                failures.append(f"{model_id}: {type(error).__name__}: {error}")
                continue
            result = LLMResult(
                text, model_id, tokens_in, tokens_out, round(time.perf_counter() - start, 3)
            )
            self._cache_put(request, result)
            return result
        raise LLMError("all models failed: " + " | ".join(failures))

    def complete_json(
        self,
        agent: AgentModel,
        messages: Messages,
        schema: type[T],
        *,
        use_fallback: bool = True,
        repair_attempts: int = 1,
    ) -> tuple[T | None, list[LLMResult], str | None]:
        """Ask for JSON matching `schema`. Returns (parsed or None, every call made, error).

        Never raises for model failures, so callers always get the calls that were made
        (and their token counts), even when the answer is unusable.
        """
        calls: list[LLMResult] = []
        conversation = list(messages)
        error: str | None = None
        for _ in range(repair_attempts + 1):
            try:
                result = self.complete(agent, conversation, use_fallback=use_fallback)
            except LLMError as exc:
                return None, calls, str(exc)
            calls.append(result)
            try:
                return schema.model_validate_json(extract_json(result.text)), calls, None
            except (ValidationError, ValueError) as exc:
                error = f"invalid output: {exc}"[:1500]
                conversation += [
                    {"role": "assistant", "content": result.text},
                    {
                        "role": "user",
                        "content": f"Your reply was not valid. {error}\n"
                        "Reply again with only the corrected JSON object.",
                    },
                ]
        return None, calls, error

    def _cache_path(self, request: dict[str, Any]) -> Path | None:
        if self._cache_dir is None:
            return None
        digest = hashlib.sha256(json.dumps(request, sort_keys=True).encode()).hexdigest()
        return self._cache_dir / digest[:2] / f"{digest}.json"

    def _cache_get(self, request: dict[str, Any]) -> LLMResult | None:
        path = self._cache_path(request)
        if path is None or not path.exists():
            return None
        data = json.loads(path.read_text(encoding="utf-8"))
        return LLMResult(**{**data, "cached": True})

    def _cache_put(self, request: dict[str, Any], result: LLMResult) -> None:
        path = self._cache_path(request)
        if path is None:
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(result)), encoding="utf-8")


FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL)


def extract_json(text: str) -> str:
    """Pull the JSON object out of a reply that may wrap it in prose or ``` fences."""
    fenced = FENCE.search(text)
    if fenced:
        text = fenced.group(1)
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end < start:
        raise ValueError("no JSON object found in the reply")
    return text[start : end + 1]
