# 007: Local trace events instead of Langfuse

**Original plan.** Send traces to Langfuse Cloud.

**Choice.** Every pipeline step records a `TraceEvent` (step, decision, model, tokens, latency).
Traces are saved with each prediction in `results/runs/`, printed by the CLI and shown in the
demo.

**Why.** It covers what we need (what each agent decided and what it cost) with no extra
service, account or network dependency, and the data stays on the machine. Each event is a plain
record, so exporting to Langfuse or OpenTelemetry later is a small adapter, not a redesign.

**Trade-off.** No hosted dashboard for browsing many runs; the evaluation summaries and the demo
cover this project's needs.
