"""Deterministic log reduction. No LLM is involved here.

Raw CI logs are long and noisy: escape codes for colours, timestamps, progress bars that
redraw themselves, the same line repeated hundreds of times. Sending that to a model wastes
tokens (Groq's free tier allows 8,000 tokens a minute) and buries the lines that matter.

Two stages:

1. `reduce_log` cleans and compresses the whole log without losing information that matters:
   strips escape codes, timestamps and CI markers, drops blank lines, and collapses repeated
   or near-identical runs of lines.
2. `select_relevant` fits the result into a line budget, keeping the end of the log and the
   areas around lines that look like errors.

Every kept line remembers which ORIGINAL line numbers it came from. Agents see and cite
original line numbers, so evidence can be checked against the raw log and scored directly
against human labels.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, field

ANSI_ESCAPE = re.compile(r"\x1b(?:\[[0-?]*[ -/]*[@-~]|\][^\x07\x1b]*(?:\x07|\x1b\\)|[@-Z\\-_])")
# CI marker tokens that carry no meaning for diagnosis, e.g. travis_fold:start:install
CI_MARKERS = re.compile(r"travis_(?:fold|time):(?:start|end):\S*|##\[(?:group|endgroup)\]")
TIMESTAMP_PREFIXES = [
    # 2024-01-31T12:34:56.1234567Z  /  2024-01-31 12:34:56,123 +0000
    re.compile(r"^\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:[.,]\d+)?(?:Z|\s?[+-]\d{2}:?\d{2})?\s+"),
    # [2024-01-31 12:34:56] or [2024-01-31T12:34:56Z]
    re.compile(r"^\[\d{4}-\d{2}-\d{2}[T ][^\]]{5,40}\]\s*"),
    # 12:34:56 / [12:34:56.789]
    re.compile(r"^\[?\d{2}:\d{2}:\d{2}(?:[.,]\d+)?\]?\s+"),
]
# Used to decide whether two lines are "the same apart from numbers" (progress, counters).
VOLATILE = re.compile(r"0x[0-9a-fA-F]+|[0-9a-fA-F]{12,}|\d+(?:\.\d+)?")
# Lines that almost always mean something broke.
STRONG_HINTS = re.compile(
    r"\berror\b|errors?:|exception|traceback|fatal|panic|segmentation fault|assert"
    r"|\bfail(?:ed|ure|s|ing)?\b|undefined reference|cannot find|could not|unable to"
    r"|no such file|not found|denied|refused|timed? ?out|killed|aborted|expected .* (?:but|got)",
    re.IGNORECASE,
)
# Lines that sometimes matter but are often harmless noise (warnings, deprecations).
WEAK_HINTS = re.compile(
    r"warn|deprecat|missing|conflict|cannot|can't|undefined|unresolved|exit(?:ed)? "
    r"(?:with )?(?:code|status)",
    re.IGNORECASE,
)


@dataclass(frozen=True, slots=True)
class LogLine:
    """One line of a reduced log, standing for one or more ORIGINAL lines (1-indexed)."""

    text: str
    orig_start: int
    orig_end: int
    repeat: int = 1  # exact duplicates folded into this line
    synthetic: bool = False  # a marker we inserted, e.g. "... 40 similar lines ..."
    # For an "omitted" marker: original line numbers of the error-looking (STRONG_HINTS)
    # lines it hides. The marker text gives the count; the verifier uses the line numbers.
    hidden_errors: tuple[int, ...] = ()

    def render(self) -> str:
        where = (
            f"{self.orig_start}"
            if self.orig_start == self.orig_end
            else f"{self.orig_start}-{self.orig_end}"
        )
        suffix = f"  [repeated {self.repeat}x]" if self.repeat > 1 else ""
        return f"{where}: {self.text}{suffix}"


@dataclass(frozen=True)
class ReducedLog:
    lines: tuple[LogLine, ...]
    original_line_count: int
    original_char_count: int
    stats: dict[str, int] = field(default_factory=dict)

    def render(self) -> str:
        """The text an agent sees: each line prefixed with its original line number(s)."""
        return "\n".join(line.render() for line in self.lines)

    @property
    def char_count(self) -> int:
        return len(self.render())

    def hidden_original_lines(self) -> set[int]:
        """Original line numbers behind a synthetic marker ("... N lines omitted ...")."""
        hidden: set[int] = set()
        for line in self.lines:
            if line.synthetic:
                hidden.update(range(line.orig_start, line.orig_end + 1))
        return hidden

    def hidden_error_lines(self) -> list[int]:
        """Original line numbers of error-looking lines hidden by "omitted" markers."""
        return sorted(n for line in self.lines for n in line.hidden_errors)

    def covered_original_lines(self) -> set[int]:
        """Original line numbers still visible (through a real, non-synthetic line)."""
        covered: set[int] = set()
        for line in self.lines:
            if not line.synthetic:
                covered.update(range(line.orig_start, line.orig_end + 1))
        return covered


def clean_line(raw: str, max_chars: int = 400) -> str:
    """Strip everything from a single line that a human wouldn't read as content."""
    # A carriage return redraws the line (progress bars). Keep only the final state.
    if "\r" in raw:
        segments = [s for s in raw.split("\r") if s.strip()]
        raw = segments[-1] if segments else ""
    text = ANSI_ESCAPE.sub("", raw)
    text = CI_MARKERS.sub("", text)
    for pattern in TIMESTAMP_PREFIXES:
        text = pattern.sub("", text, count=1)
    text = text.replace("\x00", "").rstrip()
    if len(text) > max_chars:
        text = f"{text[:max_chars]}...[+{len(text) - max_chars} chars]"
    return text


def _shape(text: str) -> str:
    return VOLATILE.sub("#", text)


def reduce_log(raw_log: str, *, min_similar_run: int = 4, max_line_chars: int = 400) -> ReducedLog:
    """Clean and compress a whole log, keeping a mapping back to original line numbers.

    - exact consecutive duplicates fold into one line with a repeat count
    - runs of `min_similar_run`+ lines that differ only in numbers (progress, counters) keep
      their first and last line, with a marker for the middle
    """
    original_lines = raw_log.split("\n")
    if original_lines and original_lines[-1] == "":
        original_lines.pop()  # trailing newline is not a line

    cleaned: list[LogLine] = []
    blank = 0
    for number, raw in enumerate(original_lines, start=1):
        text = clean_line(raw, max_line_chars)
        if not text.strip():
            blank += 1
            continue
        prev = cleaned[-1] if cleaned else None
        # Blank lines are dropped, so duplicates separated only by blanks still fold together.
        if prev is not None and prev.text == text:
            cleaned[-1] = LogLine(text, prev.orig_start, number, prev.repeat + 1)
        else:
            cleaned.append(LogLine(text, number, number))

    deduped = len(original_lines) - blank - len(cleaned)
    collapsed, similar = _collapse_similar(cleaned, min_similar_run)
    return ReducedLog(
        lines=tuple(collapsed),
        original_line_count=len(original_lines),
        original_char_count=len(raw_log),
        stats={"blank_dropped": blank, "duplicates_folded": deduped, "similar_folded": similar},
    )


def _collapse_similar(lines: list[LogLine], min_run: int) -> tuple[list[LogLine], int]:
    out: list[LogLine] = []
    folded = 0
    i = 0
    while i < len(lines):
        j = i + 1
        shape = _shape(lines[i].text)
        while j < len(lines) and _shape(lines[j].text) == shape:
            j += 1
        run = lines[i:j]
        if len(run) >= min_run:
            middle = run[1:-1]
            hidden = sum(line.orig_end - line.orig_start + 1 for line in middle)
            out.append(run[0])
            out.append(
                LogLine(
                    f"... {hidden} similar lines ...",
                    middle[0].orig_start,
                    middle[-1].orig_end,
                    synthetic=True,
                )
            )
            out.append(run[-1])
            folded += hidden
        else:
            out.extend(run)
        i = j
    return out, folded


def select_relevant(
    log: ReducedLog,
    *,
    max_lines: int = 200,
    head: int = 5,
    tail: int = 40,
    before: int = 3,
    after: int = 8,
) -> ReducedLog:
    """Fit a reduced log into `max_lines` lines.

    Priority, highest first:
      1. the last `tail` lines (CI logs usually fail at the end)
      2. windows around strong error lines (error, exception, failed...), latest first
      3. the first `head` lines (job and language info)
      4. windows around weak hints (warnings, deprecations), latest first
    A window that doesn't fit is skipped, so later, smaller windows can still fit.
    Gaps are marked with a synthetic "... N lines omitted ..." line, which also says how many
    error-looking lines it hides: a window that didn't fit may hold the real cause.
    """
    n = len(log.lines)
    if n <= max_lines:
        return log

    def around(hits: list[int]) -> list[range]:
        return [range(max(0, i - before), min(n, i + after + 1)) for i in reversed(hits)]

    real = [(i, line) for i, line in enumerate(log.lines) if not line.synthetic]
    strong = [i for i, line in real if STRONG_HINTS.search(line.text)]
    strong_set = set(strong)
    weak = [i for i, line in real if i not in strong_set and WEAK_HINTS.search(line.text)]
    windows: list[range] = [
        range(max(0, n - tail), n),
        *around(strong),
        range(min(head, n)),
        *around(weak),
    ]

    keep: set[int] = set()
    for window in windows:
        new = [i for i in window if i not in keep]
        if len(keep) + len(new) > max_lines:
            continue
        keep.update(new)

    selected: list[LogLine] = []
    previous: int | None = None
    for i in sorted(keep):
        if previous is not None and i > previous + 1:
            selected.append(_omitted(log.lines[previous + 1 : i]))
        elif previous is None and i > 0:
            selected.append(_omitted(log.lines[:i]))
        selected.append(log.lines[i])
        previous = i
    if previous is not None and previous < n - 1:
        selected.append(_omitted(log.lines[previous + 1 :]))

    return ReducedLog(
        lines=tuple(selected),
        original_line_count=log.original_line_count,
        original_char_count=log.original_char_count,
        stats={
            **log.stats,
            "selected_lines": len(keep),
            "strong_hint_lines": len(strong),
            "weak_hint_lines": len(weak),
        },
    )


def _omitted(hidden: Sequence[LogLine]) -> LogLine:
    """A marker standing for `hidden` lines, counting the error-looking ones among them."""
    first, last = hidden[0], hidden[-1]
    count = last.orig_end - first.orig_start + 1
    errors = tuple(
        line.orig_start for line in hidden if not line.synthetic and STRONG_HINTS.search(line.text)
    )
    inside = f" ({len(errors)} error-looking lines inside)" if errors else ""
    return LogLine(
        f"... {count} lines omitted{inside} ...",
        first.orig_start,
        last.orig_end,
        synthetic=True,
        hidden_errors=errors,
    )
