"""Baseline 1: one LLM call reads the whole reduced log and returns a Diagnosis.

This is what most people build first. The multi-agent system has to beat it on evidence
quality to justify its extra calls, so it gets the same reduced log, the same model and the
same prompt pieces: a fair fight, not a straw man.
"""

from __future__ import annotations

from ci_triage.agents.base import CaseInput, Pipeline, PipelineOutput, TraceEvent
from ci_triage.agents.prompts import (
    CATEGORIES,
    EVIDENCE_RULES,
    LOG_FORMAT,
    OUTPUT_CONTRACT,
    user_message,
)
from ci_triage.config import AgentModel
from ci_triage.llm import LLMClient, Messages
from ci_triage.schemas import Diagnosis

SYSTEM_PROMPT = f"""\
You are a CI failure triage assistant. You read the log of a failed CI job and explain why it \
failed.

{LOG_FORMAT}

{OUTPUT_CONTRACT}

{CATEGORIES}

{EVIDENCE_RULES}
"""


def build_messages(case: CaseInput) -> Messages:
    user = user_message(case.language, case.view.original_line_count, case.view.render())
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]


def make_single_call_pipeline(
    client: LLMClient, agent: AgentModel, *, use_fallback: bool = False
) -> Pipeline:
    def pipeline(case: CaseInput) -> PipelineOutput:
        diagnosis, calls, error = client.complete_json(
            agent, build_messages(case), Diagnosis, use_fallback=use_fallback
        )
        detail = (
            f"{diagnosis.category.value}, confidence {diagnosis.confidence:.2f}"
            if diagnosis
            else f"failed: {error}"
        )
        trace = [TraceEvent.from_calls("single_call", detail, calls)]
        if diagnosis is None:
            return PipelineOutput(report=None, calls=calls, error=error, trace=trace)
        return PipelineOutput(diagnosis.to_report(case.case_id), calls, trace=trace)

    return pipeline
