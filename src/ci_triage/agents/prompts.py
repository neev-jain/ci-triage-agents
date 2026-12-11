"""Prompt pieces shared by every agent, so they all read the log and answer the same way.

Keeping one definition of the log format, the categories and the evidence rules means a fair
comparison: pipelines differ in structure, not in how well their prompt happened to be worded.
"""

LOG_FORMAT = """\
The log has been shortened. Every line starts with its ORIGINAL line number followed by a \
colon, for example "412: error: missing semicolon". A range like "40-90:" means one line that \
stands for several original lines. Lines saying "... N lines omitted ..." or \
"... N similar lines ..." mark removed text: never cite them. An omitted marker may add \
"(K error-looking lines inside)": the removed text contains error messages you have not seen, \
and the first error in a log is often the real cause while later ones are symptoms."""

CATEGORIES = """\
Categories:
- test: a test ran and failed (assertion, failing test case, test error)
- build: compilation, syntax, type or linker error in the project's own code
- dependency: a package or module is missing, cannot be downloaded, or versions conflict
- infra: the CI machine or network failed (timeout, disk full, connection error, killed)
- flaky: the failure looks random or timing-related, not caused by the code
- config: the CI or tool configuration is wrong (bad command, missing setting or file)
- unknown: the log does not show why it failed"""

EVIDENCE_RULES = """\
Evidence rules:
- Cite the lines that explain WHY it failed: the actual error message and its immediate \
context. Lines saying only that a command exited with a non-zero code are not the cause.
- Use 1 to 3 ranges and at most 15 lines in total.
- Only cite line numbers you have actually seen, in the log or in tool results."""

OUTPUT_CONTRACT = """\
Reply with one JSON object and nothing else:
{
  "category": "test" | "build" | "dependency" | "infra" | "flaky" | "config" | "unknown",
  "root_cause": "one or two sentences: what failed and why",
  "evidence": [{"start_line": <int>, "end_line": <int>}],
  "confidence": <number from 0 to 1>,
  "suggested_fix": "one sentence, or null"
}"""

TOOLS_HELP = """\
You can call tools to look beyond the shortened log:
- search_log(pattern): find lines in the FULL original log matching a regular expression
- read_lines(start, end): read original lines start..end (at most 40 per call)
Use them when the shortened log hides something you need. Before you conclude, if an omitted \
section that comes BEFORE the lines you plan to cite contains error-looking lines, read it \
(search_log for "error|fail" or read_lines on that range): a test summary or "exited with 1" \
at the end is usually a symptom of an earlier error. When you are done, reply with the JSON \
object."""


def user_message(language: str, original_line_count: int, rendered_log: str) -> str:
    return (
        f"Repository language: {language}\n"
        f"Failed CI log ({original_line_count} original lines, shortened):\n\n{rendered_log}"
    )
