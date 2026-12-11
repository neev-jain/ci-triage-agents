# 003: How evidence is scored

Every pipeline cites evidence as ORIGINAL log line numbers, compared against the LogChunks
human label (located by `scripts/prepare_data.py`).

| Metric | Meaning | Why we need it |
|---|---|---|
| hit | cited lines overlap the label at all | did it find the right area? |
| precision | share of cited lines that are labeled | stops "cite half the log" from looking good |
| recall | share of labeled lines that were cited | did it find all of the cause? |
| visible | labeled lines were in what the pipeline saw | the reducer's ceiling for every pipeline |
| unshown | cited lines past the end of the log or inside an "omitted" gap | made-up citations |

Blank lines are ignored on both sides: the reducer drops them, and citing or missing a blank
line says nothing about understanding the failure. (A first version counted them as
"unshown", which wrongly made a keyword baseline look like it invented 6% of its citations.)

Category accuracy is not scored yet: LogChunks' "category" describes how the chunk looks in the
log, not the type of failure. Failure types need a hand-labeled sample.
