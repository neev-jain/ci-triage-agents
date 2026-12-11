# 006: The reporter is plain code, not an agent

**Original plan.** A small local model would format the final report.

**Change.** The reporter is a function (`build_report` in `agents/multi_agent.py`).

**Why.** By the time we report, the verifier has already accepted a structured `Hypothesis`.
Turning it into a `TriageReport` is copying fields and applying rules (low confidence or
unverified means human review). Code does that instantly, for free, and the same way every time.
An LLM here would add latency, cost and a new way to fail, for nothing. Same reasoning as the
log reducer: use a model only where judgment is needed.
