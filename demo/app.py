"""Web demo: paste or upload a CI log and watch the agents diagnose it.

uv run --group demo --env-file .env streamlit run demo/app.py
"""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from ci_triage.agents.base import PipelineOutput
from ci_triage.factory import PIPELINES, make_pipeline, prepare_case
from ci_triage.reducer import clean_line

EXAMPLES = Path(__file__).parent / "examples"
CONTEXT = 3
DESCRIPTIONS = {
    "multi_agent": "Supervisor + specialists + verifier (the full system)",
    "multi_agent_noverify": "Same, with the verifier switched off",
    "single_agent": "One agent with log search tools",
    "single_call": "One LLM call",
    "heuristic": "Keyword rules, no LLM (free, instant)",
}

st.set_page_config(page_title="CI failure triage", layout="wide")
st.title("CI failure triage")
st.caption(
    "Finds why a CI job failed and cites the exact log lines. "
    "Every cited line is checked before the answer is trusted."
)

with st.sidebar:
    pipeline_name = st.selectbox(
        "Pipeline", PIPELINES, format_func=lambda name: f"{name}: {DESCRIPTIONS[name]}"
    )
    language = st.text_input("Repository language (optional)", value="unknown")
    max_lines = st.slider("Reducer line budget", 50, 400, 200, step=50)
    st.markdown(
        "LLM pipelines need `GROQ_API_KEY` (and Ollama for the supervisor). "
        "Replies are cached, so rerunning the same log is free."
    )

examples = {path.stem: path for path in sorted(EXAMPLES.glob("*.log"))}
source = st.radio("Log source", ["Example", "Upload", "Paste"], horizontal=True)
raw_log = ""
if source == "Example":
    choice = st.selectbox("Example log", list(examples))
    raw_log = examples[choice].read_bytes().decode("utf-8", errors="replace")
elif source == "Upload":
    uploaded = st.file_uploader("CI log file", type=["log", "txt"])
    if uploaded is not None:
        raw_log = uploaded.getvalue().decode("utf-8", errors="replace")
else:
    raw_log = st.text_area("Paste a CI log", height=200)

with st.expander(f"Raw log ({len(raw_log.splitlines())} lines)"):
    st.code(raw_log or "(empty)", language="log")


def show_result(output: PipelineOutput, raw: str) -> None:
    report = output.report
    if report is None:
        st.error(f"The pipeline failed: {output.error}")
    else:
        left, middle, right = st.columns(3)
        left.metric("Category", report.category.value)
        middle.metric("Confidence", f"{report.confidence:.0%}")
        right.metric("Verifier rounds", report.verifier_attempts)
        if report.needs_human_review:
            st.warning("Needs human review: the answer could not be verified with confidence.")
        st.subheader("Root cause")
        st.write(report.root_cause)
        if report.suggested_fix:
            st.subheader("Suggested fix")
            st.write(report.suggested_fix)
        if report.evidence:
            st.subheader("Evidence")
            lines = raw.split("\n")
            if lines and lines[-1] == "":
                lines.pop()  # a final newline is not a line
            cited = {n for s in report.evidence for n in range(s.start_line, s.end_line + 1)}
            for span in report.evidence:
                lo = max(1, span.start_line - CONTEXT)
                hi = min(len(lines), span.end_line + CONTEXT)
                st.code(
                    "\n".join(
                        f"{'>' if n in cited else ' '} {n:>6} | {clean_line(lines[n - 1], 300)}"
                        for n in range(lo, hi + 1)
                    ),
                    language="log",
                )
    if output.trace:
        st.subheader("What each agent did")
        st.dataframe(
            [
                {
                    "step": e.step,
                    "decision": e.detail,
                    "model": e.model or "(code)",
                    "tokens": e.tokens_in + e.tokens_out,
                    "seconds": e.latency_s,
                }
                for e in output.trace
            ],
            width="stretch",
            hide_index=True,
        )
    cached = sum(c.cached for c in output.calls)
    tokens = sum(c.input_tokens + c.output_tokens for c in output.calls)
    st.caption(f"{len(output.calls)} LLM calls ({cached} from cache), {tokens} tokens")


if st.button("Diagnose", type="primary", disabled=not raw_log.strip()):
    case = prepare_case(raw_log, language=language, case_id="demo", max_lines=max_lines)
    with st.spinner("Agents at work..."):
        pipeline = make_pipeline(pipeline_name, allow_fallback=True)
        output = pipeline(case)
    show_result(output, raw_log)
    with st.expander(f"What the agents were shown ({len(case.view.lines)} reduced lines)"):
        st.code(case.view.render(), language="log")
