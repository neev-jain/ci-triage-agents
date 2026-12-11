# 001: A small LLM client of our own, on the official openai SDK

**Problem.** Agents need to call Groq, Gemini and local Ollama models, switch between them by
config, survive rate limits, and never pay twice for the same request during evaluation.

**Options.**
1. LiteLLM: one library for 100+ providers.
2. A small client of our own (`src/ci_triage/llm.py`, about 250 lines) on the official
   `openai` SDK, which Groq and Gemini both accept, plus Ollama's native API.

**Choice.** Option 2.

**Why.**
- We need three providers, not a hundred. A short file we can read end to end is easier to
  debug and to explain than a large dependency.
- Fewer dependencies means less supply-chain risk: every package we install can run code on
  our machine.
- Ollama's native API lets us send `think: false`, which qwen3 needs (with thinking on it
  deliberated for minutes on a one-word question).
- We control the cache key and the fallback rules exactly (see 002).

**Trade-off.** Adding a new provider means writing a small class ourselves.
