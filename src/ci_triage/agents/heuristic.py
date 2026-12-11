"""Baseline 0: no LLM at all.

Cite the last strong error line in the reduced log plus the few lines after it, and guess the
category from keywords. It costs nothing and takes milliseconds, so it sets the floor: any
LLM pipeline has to beat this to justify its tokens.
"""

from __future__ import annotations

import re

from ci_triage.agents.base import CaseInput, PipelineOutput, TraceEvent
from ci_triage.reducer.core import STRONG_HINTS, LogLine
from ci_triage.schemas import Diagnosis, EvidenceSpan, FailureCategory

# Lines every failed Travis job ends with. They say THAT it failed, never WHY.
BOILERPLATE = re.compile(
    r'^The command ".*" (?:failed|exited)|^Done\. Your build exited|^Your build has been stopped',
    re.IGNORECASE,
)
# First matching rule wins, so the most specific patterns come first.
CATEGORY_RULES: list[tuple[FailureCategory, re.Pattern[str]]] = [
    (
        FailureCategory.INFRASTRUCTURE,
        re.compile(
            r"no space left|timed? ?out|connection (?:refused|reset)|could not resolve host"
            r"|killed|out of memory|rate limit|503 service",
            re.IGNORECASE,
        ),
    ),
    (
        FailureCategory.DEPENDENCY,
        re.compile(
            r"no matching distribution|could not find a version|modulenotfounderror"
            r"|cannot find module|could not resolve dependencies|unable to locate package"
            r"|npm err! (?:code e404|peer dep)|version conflict|resolutionimpossible",
            re.IGNORECASE,
        ),
    ),
    (
        FailureCategory.TEST_FAILURE,
        re.compile(
            r"assert|tests? failed|failures?:\s*[1-9]|\[fail\]|expected .* (?:but|got)"
            r"|failing tests|test.*\bfailed\b|\bfailed\b.*test",
            re.IGNORECASE,
        ),
    ),
    (
        FailureCategory.BUILD,
        re.compile(
            # "(?<![a-z])error:" matches a compiler's "error:" but not Python's "ValueError:"
            r"compil|syntax ?error|undefined reference|cannot find symbol|(?<![a-z])error: "
            r"|error\[e\d+\]"
            r"|linker|build failed",
            re.IGNORECASE,
        ),
    ),
]
FOLLOWING_LINES = 4
CONTEXT_BEFORE = 3  # lines before the error that help guess the category (not cited)


def guess_category(text: str) -> FailureCategory:
    for category, pattern in CATEGORY_RULES:
        if pattern.search(text):
            return category
    return FailureCategory.UNKNOWN


def heuristic_pipeline(case: CaseInput) -> PipelineOutput:
    lines = case.view.lines
    hits = [
        i
        for i, line in enumerate(lines)
        if not line.synthetic
        and STRONG_HINTS.search(line.text)
        and not BOILERPLATE.search(line.text)
    ]
    if not hits:
        diagnosis = Diagnosis(
            category=FailureCategory.UNKNOWN,
            root_cause="No error line found by keyword search.",
            evidence=[],
            confidence=0.0,
        )
        trace = [TraceEvent("heuristic", "no error line found")]
        return PipelineOutput(diagnosis.to_report(case.case_id), trace=trace)

    start = hits[-1]
    window: list[LogLine] = [lines[start]]
    for line in lines[start + 1 : start + 1 + FOLLOWING_LINES]:
        if line.synthetic or BOILERPLATE.search(line.text):
            break
        window.append(line)
    before = [line for line in lines[max(0, start - CONTEXT_BEFORE) : start] if not line.synthetic]
    context = "\n".join(line.text for line in [*before, *window])
    diagnosis = Diagnosis(
        category=guess_category(context),
        root_cause=f"Last error line: {lines[start].text[:300]}",
        evidence=[EvidenceSpan(start_line=window[0].orig_start, end_line=window[-1].orig_end)],
        confidence=0.3,
    )
    detail = f"{diagnosis.category.value} from keywords, cites line {window[0].orig_start}"
    return PipelineOutput(
        diagnosis.to_report(case.case_id), trace=[TraceEvent("heuristic", detail)]
    )
