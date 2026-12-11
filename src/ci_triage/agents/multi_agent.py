"""The multi-agent system, as a LangGraph state machine.

    supervisor ──► specialists (in parallel) ──► verifier ──► reporter
                         ▲                          │
                         └── rejected, with feedback ┘   (at most `max_attempts` rounds)

- supervisor (small local model): reads only the error-looking lines and picks which
  specialist(s) should investigate. Falls back to keyword rules if the model fails.
- specialists (cloud model + log tools): test, build, infra. Each has a focused prompt and can
  search/read the full log. They run in parallel and each proposes a Hypothesis.
- verifier: first plain-code checks (do the cited lines exist? were they ever shown to the
  agent? is the citation focused? did the agent skip hidden error lines that come before its
  evidence?), then an LLM judge that reads ONLY the cited lines and
  decides whether they support the claimed cause. Rejected hypotheses go back to their
  specialist with the reason, up to `max_attempts` rounds in total.
- reporter (plain code): turns the accepted hypothesis into a TriageReport. If nothing was
  verified, it reports the best guess and flags the case for human review.
"""

from __future__ import annotations

import operator
from collections.abc import Hashable, Mapping, Sequence
from dataclasses import dataclass
from typing import Annotated, Any, Literal, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.types import Send
from pydantic import BaseModel, Field, field_validator

from ci_triage.agents.base import CaseInput, Pipeline, PipelineOutput, TraceEvent
from ci_triage.agents.heuristic import guess_category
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
from ci_triage.llm import LLMClient, LLMResult, Messages
from ci_triage.reducer import clean_line
from ci_triage.reducer.core import STRONG_HINTS, WEAK_HINTS
from ci_triage.schemas import (
    HUMAN_REVIEW_THRESHOLD,
    Diagnosis,
    EvidenceSpan,
    FailureCategory,
    Hypothesis,
    TriageReport,
)

SpecialistName = Literal["test", "build", "infra"]

SPECIALISTS: dict[str, tuple[str, str]] = {
    # name: (config role, what it focuses on)
    "test": (
        "test_analyst",
        "test failures: failing tests, assertion errors, test errors and crashes during tests",
    ),
    "build": (
        "build_analyst",
        "build and dependency failures: compilation, syntax, type and linker errors, missing "
        "or conflicting packages, and wrong build or tool configuration",
    ),
    "infra": (
        "infra_analyst",
        "infrastructure and flaky failures: timeouts, network errors, full disks, killed "
        "processes, CI service problems, and failures that look random",
    ),
}
CATEGORY_TO_SPECIALIST: dict[FailureCategory, str] = {
    FailureCategory.TEST_FAILURE: "test",
    FailureCategory.BUILD: "build",
    FailureCategory.DEPENDENCY: "build",
    FailureCategory.CONFIG: "build",
    FailureCategory.INFRASTRUCTURE: "infra",
    FailureCategory.FLAKY: "infra",
}
MAX_HINT_LINES = 40
MAX_CITED_LINES = 30  # the prompt asks for 15; more than double that is not a focused answer
JUDGE_CONTEXT = 3
# Hidden-error check (decision 008): name at most this many groups of unread error lines, each
# at most one read_lines call long, so a specialist can always satisfy it in one retry.
MAX_UNREAD_GROUPS = 3
UNREAD_GROUP_LINES = 40
UNREAD_GROUP_GAP = 5  # error lines this close together form one group


# ---------------------------------------------------------------- model outputs


class RouteDecision(BaseModel):
    # Reason first, matching the prompt: the model writes its reasoning before it commits to a
    # specialist, instead of picking one and justifying it afterwards.
    reason: str = Field(default="", max_length=500)
    specialists: list[SpecialistName] = Field(min_length=1)

    @field_validator("specialists", mode="before")
    @classmethod
    def _dedupe_and_cap(cls, value: Any) -> Any:
        """Keep at most two specialists, in order: more would cost tokens for little gain."""
        if isinstance(value, list):
            seen: list[Any] = []
            for item in value:
                if item not in seen:
                    seen.append(item)
            return seen[:2]
        return value


class Verdict(BaseModel):
    supported: bool
    reason: str = Field(default="", max_length=800)


@dataclass(frozen=True)
class Review:
    """The verifier's decision on one hypothesis."""

    agent: str
    attempt: int
    accepted: bool
    stage: Literal["code", "judge", "error", "skipped"]
    feedback: str


# ---------------------------------------------------------------- graph state


class TriageState(TypedDict, total=False):
    case: CaseInput
    route: str  # the supervisor's first choice, for the routing-accuracy metric
    attempt: int
    pending: list[str]  # specialists to run in the next round
    feedback: dict[str, str]  # verifier feedback for each specialist being retried
    accepted: Hypothesis | None
    report: TriageReport
    # Fields below are written by parallel branches, so LangGraph concatenates the updates
    # (operator.add) instead of letting one branch overwrite another.
    hypotheses: Annotated[list[Hypothesis], operator.add]
    reviews: Annotated[list[Review], operator.add]
    calls: Annotated[list[LLMResult], operator.add]
    seen: Annotated[list[int], operator.add]
    trace: Annotated[list[TraceEvent], operator.add]
    errors: Annotated[list[str], operator.add]


class SpecialistTask(TypedDict):
    case: CaseInput
    name: str
    attempt: int
    feedback: str | None
    previous: Hypothesis | None


# ---------------------------------------------------------------- prompts


# The format line uses a neutral placeholder and there is one example per specialist: with a
# single example showing ["build"], the 1.7B model sent all 10 eval cases to build.
SUPERVISOR_PROMPT = """\
You route failed CI jobs to the right specialist. Specialists:
- test: a test ran and failed: assertion errors, failing test cases, crashes during tests
- build: compile, syntax, linker and type errors; missing or conflicting packages; bad config
- infra: timeouts, network or DNS errors, full disk, killed processes, random or flaky failures

Pick the ONE specialist most likely to find the cause. Add a second only if the lines are \
genuinely ambiguous. A last line like "exited with 1" says nothing: judge by the errors.

Examples:
"AssertionError: expected 3, got 2" and "1 failed, 40 passed"
-> {"reason": "an assertion failed inside a test", "specialists": ["test"]}
"src/main.c:12: error: 'foo' undeclared" and "make: *** [main.o] Error 1"
-> {"reason": "the compiler rejected the code", "specialists": ["build"]}
"curl: (28) Connection timed out" and "No output has been received in the last 10m"
-> {"reason": "the network timed out on the CI machine", "specialists": ["infra"]}

Reply with JSON only, reason first:
{"reason": "<one short sentence>", "specialists": ["<test, build or infra>"]}
"""

JUDGE_PROMPT = """\
You check one claim about why a CI job failed, using only the log lines cited as evidence.

Answer "supported": true only if the cited lines themselves show the failure described: the \
error the claim talks about must be visible in them. Lines that merely mention something \
related, or only say that a command exited with a non-zero code, do not support the claim.

Reply with JSON only: {"supported": true or false, "reason": "one sentence"}
"""


def specialist_prompt(name: str) -> str:
    _, focus = SPECIALISTS[name]
    return f"""\
You are the {name} specialist in a CI failure triage team. You focus on {focus}.
A supervisor sent this failure to you. If the real cause is outside your area, still report \
it, with the category it really belongs to and lower confidence.

{LOG_FORMAT}

{TOOLS_HELP}

{OUTPUT_CONTRACT}

{CATEGORIES}

{EVIDENCE_RULES}
"""


def hint_lines(case: CaseInput) -> str:
    """The error-looking lines plus the last few lines: all the supervisor needs to route."""
    lines = [line for line in case.view.lines if not line.synthetic]
    picked = [
        line for line in lines if STRONG_HINTS.search(line.text) or WEAK_HINTS.search(line.text)
    ]
    for line in lines[-8:]:
        if line not in picked:
            picked.append(line)
    picked = sorted(picked, key=lambda line: line.orig_start)[-MAX_HINT_LINES:]
    return "\n".join(line.render() for line in picked)


def cited_excerpt(raw_log: str, evidence: Sequence[EvidenceSpan]) -> str:
    """Cited lines (marked >>) with a little context, read from the raw log by the verifier."""
    raw = raw_log.split("\n")
    cited = {n for s in evidence for n in range(s.start_line, s.end_line + 1)}
    show = sorted(
        {
            n
            for c in cited
            for n in range(c - JUDGE_CONTEXT, c + JUDGE_CONTEXT + 1)
            if 1 <= n <= len(raw)
        }
    )[:80]
    return "\n".join(
        f"{'>>' if n in cited else '  '} {n}: {clean_line(raw[n - 1], 300)}" for n in show
    )


def unread_error_groups(
    h: Hypothesis, *, hidden_errors: Sequence[int], seen: set[int]
) -> list[tuple[int, int]]:
    """Groups of error-looking lines, hidden before the first cited line, never read.

    A late symptom ("3 tests failed", "exited with 1") always supports a claim about that
    symptom, so the LLM judge accepts it. The real cause is often an earlier error the reducer
    left out. Only the EARLIEST groups are named, and they are fixed before filtering out the
    ones already read: otherwise each retry would name new groups and could never pass.
    """
    cited = [n for s in h.evidence for n in range(s.start_line, s.end_line + 1)]
    if not cited:
        return []
    first_cited = min(cited)
    groups: list[list[int]] = []
    for n in sorted(n for n in hidden_errors if n < first_cited):
        if groups and n - groups[-1][-1] <= UNREAD_GROUP_GAP:
            groups[-1].append(n)
        else:
            groups.append([n])
    named = [(g[0], min(g[-1], g[0] + UNREAD_GROUP_LINES - 1)) for g in groups]
    return [
        (start, end)
        for start, end in named[:MAX_UNREAD_GROUPS]
        if not seen.intersection(range(start, end + 1))
    ]


def check_evidence(
    h: Hypothesis,
    *,
    log_line_count: int,
    hidden: set[int],
    seen: set[int],
    content: set[int],
    hidden_errors: Sequence[int] = (),
) -> list[str]:
    """Plain-code checks on a hypothesis's citations. Returns problems (empty = passed)."""
    cited = {n for s in h.evidence for n in range(s.start_line, s.end_line + 1)}
    if not cited:
        return ["You cited no evidence lines."]
    problems: list[str] = []
    missing = sorted(n for n in cited if n > log_line_count)
    if missing:
        problems.append(
            f"Lines {missing[0]}-{missing[-1]} do not exist: the log has {log_line_count} lines."
        )
    unseen = sorted(n for n in cited if n in hidden and n not in seen)
    if unseen:
        problems.append(
            f"You cited lines {unseen[0]}-{unseen[-1]}, which you never saw (they are inside "
            "an omitted section). Read them with read_lines first, or cite lines you saw."
        )
    real = cited & content
    if not real and not missing:
        problems.append("All the lines you cited are blank.")
    if len(real) > MAX_CITED_LINES:
        problems.append(
            f"You cited {len(real)} lines. Cite at most 15 lines that show the actual cause."
        )
    unread = unread_error_groups(h, hidden_errors=hidden_errors, seen=seen)
    if unread:
        where = ", ".join(f"{a}" if a == b else f"{a}-{b}" for a, b in unread)
        problems.append(
            f"Error-looking lines that come before your evidence were omitted from the log you "
            f"saw, and you never read them: lines {where}. Read them with read_lines. If one "
            "of them is the real cause, cite it; if not, keep your answer."
        )
    return problems


def content_line_numbers(raw_log: str) -> set[int]:
    return {n for n, line in enumerate(raw_log.split("\n"), start=1) if clean_line(line).strip()}


# ---------------------------------------------------------------- graph


def build_graph(
    client: LLMClient,
    models: Mapping[str, AgentModel],
    *,
    verify: bool = True,
    max_attempts: int = 3,
    max_tool_rounds: int = 2,
    use_fallback: bool = False,
) -> Any:
    """Build and compile the LangGraph. `models` maps config roles to AgentModel."""

    def supervisor(state: TriageState) -> dict[str, Any]:
        case = state["case"]
        hints = hint_lines(case)
        messages: Messages = [
            {"role": "system", "content": SUPERVISOR_PROMPT},
            {"role": "user", "content": f"Error-looking lines from the log:\n{hints}"},
        ]
        decision, calls, error = client.complete_json(
            models["supervisor"], messages, RouteDecision, use_fallback=use_fallback
        )
        names: list[str]
        if decision is not None:
            names = list(decision.specialists)
            detail = f"routed to {', '.join(names)}: {decision.reason}"
        else:
            # The local model is down or gave bad output: route by keywords instead of failing.
            guessed = guess_category(hints)
            fallback = CATEGORY_TO_SPECIALIST.get(guessed)
            names = [fallback] if fallback else list(SPECIALISTS)
            detail = f"model failed ({(error or '')[:120]}); keyword fallback to {', '.join(names)}"
        return {
            "route": names[0],
            "attempt": 1,
            "pending": names,
            "feedback": {},
            "calls": calls,
            "trace": [TraceEvent.from_calls("supervisor", detail, calls)],
        }

    def dispatch(state: TriageState) -> list[Send]:
        previous = {h.agent: h for h in state.get("hypotheses", [])}
        return [
            Send(
                "specialist",
                SpecialistTask(
                    case=state["case"],
                    name=name,
                    attempt=state["attempt"],
                    feedback=state.get("feedback", {}).get(name),
                    previous=previous.get(name),
                ),
            )
            for name in state["pending"]
        ]

    def specialist(task: SpecialistTask) -> dict[str, Any]:
        case, name = task["case"], task["name"]
        messages: Messages = [
            {"role": "system", "content": specialist_prompt(name)},
            {
                "role": "user",
                "content": user_message(
                    case.language, case.view.original_line_count, case.view.render()
                ),
            },
        ]
        if task["feedback"] and task["previous"] is not None:
            previous = task["previous"].model_dump_json(
                include={"category", "root_cause", "evidence", "confidence"}
            )
            messages += [
                {"role": "assistant", "content": previous},
                {
                    "role": "user",
                    "content": f"A reviewer rejected that answer: {task['feedback']}\n"
                    "Investigate again and reply with a corrected JSON object.",
                },
            ]
        tools = LogTools(case.raw_log)
        diagnosis, calls, error = run_tool_agent(
            client,
            models[SPECIALISTS[name][0]],
            messages,
            tools,
            Diagnosis,
            max_tool_rounds=max_tool_rounds,
            use_fallback=use_fallback,
        )
        step = f"specialist:{name}"
        if diagnosis is None:
            return {
                "calls": calls,
                "seen": sorted(tools.seen),
                "errors": [f"{name}: {error}"],
                "trace": [TraceEvent.from_calls(step, f"failed: {error}", calls)],
            }
        hypothesis = Hypothesis(agent=name, attempt=task["attempt"], **diagnosis.model_dump())
        detail = (
            f"attempt {task['attempt']}: {hypothesis.category.value}, confidence "
            f"{hypothesis.confidence:.2f}, cites {len(hypothesis.evidence)} range(s)"
        )
        return {
            "hypotheses": [hypothesis],
            "calls": calls,
            "seen": sorted(tools.seen),
            "trace": [TraceEvent.from_calls(step, detail, calls)],
        }

    def verifier(state: TriageState) -> dict[str, Any]:
        case, attempt = state["case"], state["attempt"]
        current = [h for h in state.get("hypotheses", []) if h.attempt == attempt]
        if not verify:  # ablation: trust the most confident specialist without checking
            usable = [h for h in current if h.evidence]
            best = max(usable, key=lambda h: h.confidence, default=None)
            detail = f"verification off; picked {best.agent if best else 'nothing'}"
            return {"accepted": best, "pending": [], "trace": [TraceEvent("verifier", detail)]}

        log_line_count = len(case.raw_log.split("\n"))
        hidden = case.view.hidden_original_lines()
        hidden_errors = case.view.hidden_error_lines()
        seen = set(state.get("seen", []))
        content = content_line_numbers(case.raw_log)
        reviews: list[Review] = []
        calls: list[LLMResult] = []
        for h in current:
            if h.category is FailureCategory.UNKNOWN:
                reviews.append(Review(h.agent, attempt, False, "skipped", "no cause identified"))
                continue
            problems = check_evidence(
                h,
                log_line_count=log_line_count,
                hidden=hidden,
                seen=seen,
                content=content,
                hidden_errors=hidden_errors,
            )
            if problems:
                reviews.append(Review(h.agent, attempt, False, "code", " ".join(problems)))
                continue
            judge_messages: Messages = [
                {"role": "system", "content": JUDGE_PROMPT},
                {
                    "role": "user",
                    "content": f"Claimed category: {h.category.value}\n"
                    f"Claimed cause: {h.root_cause}\n\n"
                    f"Cited lines (marked >>) with context:\n"
                    f"{cited_excerpt(case.raw_log, h.evidence)}",
                },
            ]
            verdict, judge_calls, error = client.complete_json(
                models["verifier"], judge_messages, Verdict, use_fallback=use_fallback
            )
            calls += judge_calls
            if verdict is None:
                reviews.append(Review(h.agent, attempt, False, "error", f"judge failed: {error}"))
            else:
                reviews.append(Review(h.agent, attempt, verdict.supported, "judge", verdict.reason))

        accepted_agents = {r.agent for r in reviews if r.accepted}
        supported = [h for h in current if h.agent in accepted_agents]
        best = max(supported, key=lambda h: h.confidence, default=None)
        # Retry only hypotheses rejected for a fixable reason (bad citations, unsupported
        # claim), and only while rounds remain. Judge errors are not the specialist's fault.
        retry = {
            r.agent: r.feedback for r in reviews if not r.accepted and r.stage in ("code", "judge")
        }
        will_retry = best is None and bool(retry) and attempt < max_attempts
        summary = (
            "; ".join(
                f"{r.agent}: {'accepted' if r.accepted else 'rejected'} ({r.stage})"
                for r in reviews
            )
            or "no hypotheses to check"
        )
        detail = f"attempt {attempt}: {summary}" + (" -> retrying" if will_retry else "")
        return {
            "reviews": reviews,
            "accepted": best,
            "pending": list(retry) if will_retry else [],
            "feedback": retry if will_retry else {},
            "attempt": attempt + 1 if will_retry else attempt,
            "calls": calls,
            "trace": [TraceEvent.from_calls("verifier", detail, calls)],
        }

    def after_verifier(state: TriageState) -> Sequence[Hashable]:
        return dispatch(state) if state.get("pending") else ["reporter"]

    def reporter(state: TriageState) -> dict[str, Any]:
        report = build_report(state, verified=verify)
        detail = f"{report.category.value}, confidence {report.confidence:.2f}" + (
            ", needs human review" if report.needs_human_review else ""
        )
        return {"report": report, "trace": [TraceEvent("reporter", detail)]}

    graph = StateGraph(TriageState)
    graph.add_node("supervisor", supervisor)
    # The specialist node receives a SpecialistTask (sent by dispatch), not the full state.
    graph.add_node("specialist", specialist)  # type: ignore[arg-type]
    graph.add_node("verifier", verifier)
    graph.add_node("reporter", reporter)
    graph.add_edge(START, "supervisor")
    graph.add_conditional_edges("supervisor", dispatch, ["specialist"])
    graph.add_edge("specialist", "verifier")
    graph.add_conditional_edges("verifier", after_verifier, ["specialist", "reporter"])
    graph.add_edge("reporter", END)
    return graph.compile()


def build_report(state: TriageState, *, verified: bool = True) -> TriageReport:
    """Plain code: turn the graph's final state into a TriageReport."""
    case = state["case"]
    attempts = state.get("attempt", 1) if verified else 0
    accepted = state.get("accepted")
    if accepted is not None:
        uncertain = (
            accepted.confidence < HUMAN_REVIEW_THRESHOLD
            or accepted.category is FailureCategory.UNKNOWN
            or not verified
        )
        return TriageReport(
            run_id=case.case_id,
            category=accepted.category,
            root_cause=accepted.root_cause,
            evidence=accepted.evidence,
            confidence=accepted.confidence,
            suggested_fix=accepted.suggested_fix,
            needs_human_review=uncertain,
            verifier_attempts=attempts,
        )
    candidates = [
        h
        for h in state.get("hypotheses", [])
        if h.evidence and h.category is not FailureCategory.UNKNOWN
    ]
    if candidates:
        # Nothing passed verification: report the best guess, clearly marked, for a human.
        best = max(candidates, key=lambda h: (h.attempt, h.confidence))
        return TriageReport(
            run_id=case.case_id,
            category=best.category,
            root_cause=f"Unverified: {best.root_cause}",
            evidence=best.evidence,
            confidence=min(best.confidence, 0.5),
            suggested_fix=best.suggested_fix,
            needs_human_review=True,
            verifier_attempts=attempts,
        )
    return TriageReport(
        run_id=case.case_id,
        category=FailureCategory.UNKNOWN,
        root_cause="No specialist could identify the cause.",
        evidence=[],
        confidence=0.0,
        needs_human_review=True,
        verifier_attempts=attempts,
    )


def make_multi_agent_pipeline(
    client: LLMClient,
    models: Mapping[str, AgentModel],
    *,
    verify: bool = True,
    max_attempts: int = 3,
    max_tool_rounds: int = 2,
    use_fallback: bool = False,
) -> Pipeline:
    graph = build_graph(
        client,
        models,
        verify=verify,
        max_attempts=max_attempts,
        max_tool_rounds=max_tool_rounds,
        use_fallback=use_fallback,
    )

    def pipeline(case: CaseInput) -> PipelineOutput:
        final: TriageState = graph.invoke({"case": case}, {"recursion_limit": 30})
        hypotheses = final.get("hypotheses", [])
        errors = final.get("errors", [])
        output = PipelineOutput(
            report=final.get("report"),
            calls=final.get("calls", []),
            seen_lines=set(final.get("seen", [])),
            trace=final.get("trace", []),
            route=final.get("route"),
        )
        if not hypotheses and errors:
            # Every specialist failed (e.g. rate limit): an error, not an "unknown" diagnosis.
            output.report = None
            output.error = " | ".join(errors)
        return output

    return pipeline
