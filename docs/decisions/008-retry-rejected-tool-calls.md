# 008: Retry once when the API rejects a made-up tool call

**Problem.** On the first real eval run, `gpt-oss-120b` on Groq sometimes "called" a tool named
`json` (not one of ours) instead of writing its final answer. Groq refuses such a request with
HTTP 400 `Tool call validation failed`, so the specialist failed and the whole case was lost
(1 of 5 cases in the first run, `rabbitmq-server`).

**Options.**
1. Treat it like any other model error: the case fails. Simple, but it loses cases for a
   formatting slip, not a reasoning failure.
2. Parse the rejected generation out of Groq's error body and use it as the answer. Saves a
   call, but depends on a Groq-specific error format.
3. Ask again once, without tools, for the plain JSON answer: the same path the agent already
   takes when its tool budget runs out.

**Choice.** Option 3, in `run_tool_agent` (`src/ci_triage/agents/tools.py`). Only this specific
error is retried, and only once; with tools off the model cannot repeat the mistake.

**Why.** It reuses an existing, tested code path, works for any provider that rejects unknown
tools, and costs one extra call only when the slip happens.
