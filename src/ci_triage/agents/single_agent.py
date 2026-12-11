"""Baseline 2: one agent that can search and read the full log through tools.

This is the strongest single-agent design: it sees the reduced log and can fetch anything the
reducer left out. If the multi-agent system cannot beat this, its extra structure is not
paying for itself.
"""

from __future__ import annotations

from ci_triage.agents.base import CaseInput, Pipeline, PipelineOutput, TraceEvent
from ci_triage.agents.prompts import (
    CATEGORIES,
    EVIDENCE_RULES,
    LOG_FORMAT,
    OUTPUT_CONTRACT,
    TOOLS_HELP,
    user_message,
)
from ci_triage.agents.tools import LogTools, run_tool_agent
from ci_triage.config import AgentModel
from ci_triage.llm import LLMClient, Messages
from ci_triage.schemas import Diagnosis

SYSTEM_PROMPT = f"""\
You are a CI failure triage agent. You investigate the log of a failed CI job and explain why \
it failed.

{LOG_FORMAT}

{TOOLS_HELP}

{OUTPUT_CONTRACT}

{CATEGORIES}

{EVIDENCE_RULES}
"""


def build_messages(case: CaseInput) -> Messages:
    user = user_message(case.language, case.view.original_line_count, case.view.render())
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]


def make_single_agent_pipeline(
    client: LLMClient,
    agent: AgentModel,
    *,
    max_tool_rounds: int = 3,
    use_fallback: bool = False,
) -> Pipeline:
    def pipeline(case: CaseInput) -> PipelineOutput:
        tools = LogTools(case.raw_log)
        diagnosis, calls, error = run_tool_agent(
            client,
            agent,
            build_messages(case),
            tools,
            Diagnosis,
            max_tool_rounds=max_tool_rounds,
            use_fallback=use_fallback,
        )
        tool_uses = sum(len(c.tool_calls) for c in calls)
        detail = (
            f"{diagnosis.category.value}, confidence {diagnosis.confidence:.2f}, "
            f"{tool_uses} tool calls"
            if diagnosis
            else f"failed: {error}"
        )
        trace = [TraceEvent.from_calls("single_agent", detail, calls)]
        report = diagnosis.to_report(case.case_id) if diagnosis else None
        return PipelineOutput(report, calls, error, seen_lines=tools.seen, trace=trace)

    return pipeline
