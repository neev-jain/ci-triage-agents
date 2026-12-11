"""Tools an agent can call to look at the full log, and the loop that runs a tool-using agent.

The reduced log is a summary; sometimes the cause sits in an omitted section. Tools let the
agent fetch exactly the lines it needs instead of reading the whole log, and every line it
reads is recorded, so the evaluation knows what the agent actually saw.
"""

from __future__ import annotations

import json
import re
from typing import Any

from pydantic import BaseModel

from ci_triage.config import AgentModel
from ci_triage.llm import LLMClient, LLMError, LLMResult, Messages, parse_json_reply, repair_message
from ci_triage.reducer import clean_line

MAX_SEARCH_RESULTS = 20
MAX_READ_LINES = 40
MAX_PATTERN_CHARS = 200
MAX_LINE_CHARS = 300

TOOL_SPECS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "search_log",
            "description": "Find lines in the full original log matching a regular expression "
            f"(case-insensitive). Returns at most {MAX_SEARCH_RESULTS} matches with their "
            "original line numbers, latest first.",
            "parameters": {
                "type": "object",
                "properties": {"pattern": {"type": "string", "description": "regex to find"}},
                "required": ["pattern"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_lines",
            "description": "Read original log lines start..end (inclusive, 1-indexed), at most "
            f"{MAX_READ_LINES} lines per call.",
            "parameters": {
                "type": "object",
                "properties": {
                    "start": {"type": "integer", "minimum": 1},
                    "end": {"type": "integer", "minimum": 1},
                },
                "required": ["start", "end"],
            },
        },
    },
]


class LogTools:
    """Tool implementations over one raw log. Records every line number shown to the agent."""

    def __init__(self, raw_log: str) -> None:
        self.lines = [clean_line(line, MAX_LINE_CHARS) for line in raw_log.split("\n")]
        self.seen: set[int] = set()

    def search_log(self, pattern: str) -> str:
        pattern = pattern[:MAX_PATTERN_CHARS]
        try:
            regex = re.compile(pattern, re.IGNORECASE)
        except re.error:
            regex = re.compile(re.escape(pattern), re.IGNORECASE)  # treat it as plain text
        matches = [n for n, line in enumerate(self.lines, start=1) if line and regex.search(line)]
        shown = matches[-MAX_SEARCH_RESULTS:][::-1]  # failures are usually near the end
        self.seen.update(shown)
        if not shown:
            return f"No lines match {pattern!r}."
        header = f"{len(matches)} matching lines" + (
            f", showing the last {len(shown)}" if len(matches) > len(shown) else ""
        )
        return header + ":\n" + "\n".join(f"{n}: {self.lines[n - 1]}" for n in shown)

    def read_lines(self, start: int, end: int) -> str:
        total = len(self.lines)
        start = max(1, min(int(start), total))
        end = max(start, min(int(end), start + MAX_READ_LINES - 1, total))
        self.seen.update(range(start, end + 1))
        body = "\n".join(f"{n}: {self.lines[n - 1]}" for n in range(start, end + 1))
        return f"Lines {start}-{end} of {total}:\n{body}"

    def run(self, name: str, arguments: str) -> str:
        """Execute one tool call. Errors are returned to the model as text, never raised."""
        try:
            args = json.loads(arguments or "{}")
            if name == "search_log":
                return self.search_log(str(args["pattern"]))
            if name == "read_lines":
                return self.read_lines(int(args["start"]), int(args["end"]))
            return f"Unknown tool {name!r}. Available: search_log, read_lines."
        except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
            return f"Tool call failed ({type(exc).__name__}: {exc}). Check the arguments."


def is_rejected_tool_call(error: str) -> bool:
    """True if the API refused a tool call the model made up (Groq returns HTTP 400)."""
    return "Tool call validation failed" in error or "tool_use_failed" in error


def run_tool_agent[T: BaseModel](
    client: LLMClient,
    agent: AgentModel,
    messages: Messages,
    tools: LogTools,
    schema: type[T],
    *,
    max_tool_rounds: int = 3,
    use_fallback: bool = False,
) -> tuple[T | None, list[LLMResult], str | None]:
    """Let the model call tools for up to `max_tool_rounds` rounds, then demand the answer.

    Returns (parsed answer or None, every LLM call made, error). Never raises for model
    failures. One repair attempt is allowed if the final answer is not valid JSON.
    """
    conversation = list(messages)
    calls: list[LLMResult] = []
    repaired = False
    rounds = 0
    while True:
        tools_allowed = rounds < max_tool_rounds
        if not tools_allowed and rounds == max_tool_rounds:
            conversation.append(
                {"role": "user", "content": "Tool budget used up. Reply now with the JSON."}
            )
            rounds += 1  # only add that message once
        try:
            result = client.complete(
                agent,
                conversation,
                json_mode=not tools_allowed,
                use_fallback=use_fallback,
                tools=TOOL_SPECS if tools_allowed else None,
            )
        except LLMError as exc:
            if tools_allowed and is_rejected_tool_call(str(exc)):
                # The model "called" a tool that doesn't exist (gpt-oss sometimes wraps its
                # final answer in a made-up `json` tool) and the API refused it. Ask once
                # more, without tools, for the plain JSON answer.
                rounds = max_tool_rounds
                continue
            return None, calls, str(exc)
        calls.append(result)
        conversation.append(result.assistant_message())

        if result.tool_calls and tools_allowed:
            for call in result.tool_calls:
                conversation.append(
                    {
                        "role": "tool",
                        "tool_call_id": call.id,
                        "content": tools.run(call.name, call.arguments),
                    }
                )
            rounds += 1
            continue

        parsed, error = parse_json_reply(result.text, schema)
        if parsed is not None:
            return parsed, calls, None
        if repaired:
            return None, calls, error
        repaired = True
        conversation.append(repair_message(error))
        rounds = max(rounds, max_tool_rounds + 1)  # no more tools after a repair request
