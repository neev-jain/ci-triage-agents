# 005: A small local supervisor, with a keyword fallback

**Problem.** Every failure needs routing to a specialist. That call happens on every run, so it
should be fast and free, but a wrong or missing route must not break the run.

**Choice.** The supervisor runs `qwen3:1.7b` locally through Ollama and sees only the error-looking
lines (at most 40), not the whole log. It picks one specialist, or two if genuinely ambiguous
(capped at two to bound cost). If the model is down or returns invalid JSON, keyword rules pick
the specialist instead; if even those find nothing, all three specialists run.

**Why.** Routing is classification on a short input: the job a small model can do. qwen3:1.7b is
the largest model that runs 100% on the 4 GB GPU (bigger models spilled onto the CPU and slowed
down several times). The fallback means the local model is an optimisation, never a single point
of failure. Specialists are also told to report the real category even when routed wrongly, so a
bad route costs tokens, not correctness.
