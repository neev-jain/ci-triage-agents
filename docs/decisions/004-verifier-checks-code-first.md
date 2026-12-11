# 004: The verifier checks citations with code before asking an LLM

**Problem.** Models sometimes cite line numbers they never saw, or claim a cause the cited lines
don't show. A confident wrong answer is worse than "I don't know", because people stop trusting
the tool.

**Choice.** Two stages, cheapest first:
1. **Code checks** (free, instant, can't be fooled): every cited line exists; none sits inside an
   "... omitted ..." gap the agent never read; the citation is focused (at most 30 non-blank
   lines); not all blank.
2. **LLM judge**, only if the code checks pass. It sees the claim and ONLY the cited lines with
   3 lines of context, and answers "supported" or not. Seeing so little is the point: if the
   cited lines don't show the failure on their own, the claim isn't proven.

A rejected hypothesis goes back to its specialist with the reason ("lines 900-950 were never
shown to you..."), at most 3 rounds in total. If nothing is verified, the reporter returns the
best guess marked "Unverified" and flags the case for human review.

**Why.** Code catches the mechanical lies for free, so judge tokens are only spent on claims
that could be true. Feedback turns rejection into a second chance instead of a dead end.

**Measured by** the `multi_agent_noverify` ablation: the same system with the verifier off.
