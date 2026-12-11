"""Baseline 1: one LLM call reads the whole reduced log and returns a Diagnosis.

This is what most people build first. The multi-agent system has to beat it on evidence
quality to justify its extra calls, so it gets the same reduced log, the same model and a
careful prompt: a fair fight, not a straw man.
"""

from __future__ import annotations

from ci_triage.agents.base import CaseInput, Pipeline, PipelineOutput
from ci_triage.config import AgentModel
from ci_triage.llm import LLMClient, Messages
from ci_triage.schemas import Diagnosis

SYSTEM_PROMPT = """\
You are a CI failure triage assistant. You read the log of a failed CI job and explain why it \
failed.

The log has been shortened. Every line starts with its ORIGINAL line number followed by a \
colon, for example "412: error: missing semicolon". A range like "40-90:" means one line that \
stands for several original lines. Lines saying "... N lines omitted ..." or \
"... N similar lines ..." mark removed text: never cite them.

Reply with one JSON object and nothing else:
{
  "category": "test" | "build" | "dependency" | "infra" | "flaky" | "config" | "unknown",
  "root_cause": "one or two sentences: what failed and why",
  "evidence": [{"start_line": <int>, "end_line": <int>}],
  "confidence": <number from 0 to 1>,
  "suggested_fix": "one sentence, or null"
}

Categories:
- test: a test ran and failed (assertion, failing test case, test error)
- build: compilation, syntax, type or linker error in the project's own code
- dependency: a package or module is missing, cannot be downloaded, or versions conflict
- infra: the CI machine or network failed (timeout, disk full, connection error, killed)
- flaky: the failure looks random or timing-related, not caused by the code
- config: the CI or tool configuration is wrong (bad command, missing setting or file)
- unknown: the log does not show why it failed

Evidence rules:
- Cite the lines that explain WHY it failed: the actual error message and its immediate \
context. Lines saying only that a command exited with a non-zero code are not the cause.
- Use 1 to 3 ranges and at most 15 lines in total.
- Use only line numbers that appear at the start of a line in the log.
"""


def build_messages(case: CaseInput) -> Messages:
    user = (
        f"Repository language: {case.language}\n"
        f"Failed CI log ({case.view.original_line_count} original lines, shortened):\n\n"
        f"{case.view.render()}"
    )
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]


def make_single_call_pipeline(
    client: LLMClient, agent: AgentModel, *, use_fallback: bool = False
) -> Pipeline:
    def pipeline(case: CaseInput) -> PipelineOutput:
        diagnosis, calls, error = client.complete_json(
            agent, build_messages(case), Diagnosis, use_fallback=use_fallback
        )
        if diagnosis is None:
            return PipelineOutput(report=None, calls=calls, error=error)
        return PipelineOutput(diagnosis.to_report(case.case_id), calls)

    return pipeline
