# 009: The verifier rejects answers that skip hidden errors before their evidence

**Problem.** In the 10-case eval run, the verifier accepted all 10 first answers. Every LLM
pipeline hit exactly the 6 cases whose labeled lines were in the reducer's view and missed the
other 4. In those 4 the agents cited a late symptom (a test summary, an exit message), often
without a single tool call and at 0.9+ confidence. The LLM judge only checks that the cited
lines support the claim, and a symptom always supports a claim about that symptom. So it
checks consistency, not whether the cause was found.

**Options.**
1. Ask the judge to also decide "is this the root cause?". It still sees only the cited lines,
   so it cannot know what was left out.
2. Show the judge the whole reduced log. Costs a full log's tokens per check, and the reducer
   hid the cause from that view too.
3. A code check: if error-looking lines sit in omitted sections BEFORE the first cited line and
   the agent never read them, reject with feedback naming those line ranges.

**Choice.** Option 3 (`unread_error_groups` in `agents/multi_agent.py`), alongside the reducer
now recording which error-looking lines each "omitted" marker hides.

Details that make it workable:
- Hidden error lines close together (within 5 lines) form one group; each named group is at
  most 40 lines, one `read_lines` call.
- Only the **earliest 3** groups are named, chosen before filtering out what was already read.
  So reading them always satisfies the check. (Filtering first would name 3 new groups after
  each retry, and the specialist could never pass.)
- Reading is enough: the agent may keep its answer if the hidden lines are not the cause.

**Measured on the dev split before choosing** (200 cases, never used for the eval numbers):
- Groups per hidden-cause case vary from 0 to 361, so naming every one is impossible.
  Earliest-first was the best order: the 3 named groups contain the labeled cause in 10 of the
  36 dev cases where the reducer hid it (latest-first: 2, largest-first: 4; naming 5 groups or
  a stricter "error/exception/fatal" pattern changed this by at most 1 case).
- The check would also fire on about 17% of cases whose cause WAS visible (28 of 164). That
  costs a retry with tool calls, not a wrong answer.

**Why.** It targets the failure we actually observed, costs no LLM tokens itself, and gives the
specialist concrete, satisfiable instructions. Its limit is honest and known: it only helps
when the cause is among the earliest hidden error groups.
