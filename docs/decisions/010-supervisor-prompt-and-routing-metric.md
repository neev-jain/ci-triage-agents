# 010: Supervisor prompt without a copyable answer, and a routing-accuracy metric

**Problem.** The local supervisor (`qwen3:1.7b`) routed all 10 eval cases to `build`, even when
its own reason mentioned failing tests or network timeouts. The prompt's only JSON example was
`{"specialists": ["build"], ...}`, and a 1.7B model copies examples. Nothing in the evaluation
measured routing, so this was only found by reading the traces.

**Options.**
1. Drop the supervisor and always run all three specialists. Triples specialist tokens, which
   the free Groq budget cannot afford.
2. Use the keyword router only. Free and predictable, but brittle on wording it has not seen.
3. Fix the prompt: a neutral placeholder (`["<test, build or infra>"]`), the `reason` field
   before `specialists` (the model reasons before it commits), and exactly one short example
   per specialist so none is favoured. Then measure routing.

**Choice.** Option 3, with the keyword router kept as the fallback when the model fails.
Routing accuracy = the supervisor's first specialist equals the group of the human label
(`GROUPS` in `eval/labels.py`). Cases labeled `unknown` have no right answer and are skipped.

**Check before the full run** (local model, so free): on 20 dev cases the new prompt routed
9 test / 7 build / 3 infra, plus 1 invalid reply that fell back to keywords (old prompt: all
build). On the 5 labeled, non-unknown eval cases it picked the right group 5 of 5. The old
prompt's traces give 3 of 5 (all `build`, and 3 of the 5 are build failures).

**Why.** It fixes the cause (a copyable example) instead of working around it, keeps one cheap
local call per case, and the new metric makes routing visible in every eval run.
