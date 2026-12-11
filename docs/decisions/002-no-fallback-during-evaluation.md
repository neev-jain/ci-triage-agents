# 002: Fallback models are off during evaluation

**Problem.** Each cloud agent has a fallback model (Gemini) in case Groq fails or rate-limits.

**Choice.** `scripts/run_eval.py` disables fallback unless `--allow-fallback` is passed. Every
prediction records which model actually answered.

**Why.** If some cases are answered by gpt-oss-120b and others by Gemini, the scores mix two
models and no longer measure the pipeline. A comparison is only fair when the only thing that
changes is the thing being compared. In a live demo or production, fallback is on: there,
getting an answer matters more than a clean measurement.
