from ci_triage.reducer import clean_line, reduce_log, select_relevant


def test_strips_ansi_codes() -> None:
    assert clean_line("\x1b[31;1mERROR\x1b[0m: build failed") == "ERROR: build failed"


def test_strips_timestamps() -> None:
    assert clean_line("2024-01-31T12:34:56.1234567Z npm ERR! code 1") == "npm ERR! code 1"
    assert clean_line("[12:34:56] Running tests") == "Running tests"


def test_strips_travis_markers_but_keeps_command() -> None:
    raw = "travis_fold:start:install\r\x1b[0Ktravis_time:start:0a1b2c\r\x1b[0K$ npm install"
    assert clean_line(raw) == "$ npm install"


def test_carriage_return_keeps_final_progress_state() -> None:
    assert clean_line("Downloading 10%\rDownloading 55%\rDownloading 100%") == "Downloading 100%"


def test_truncates_very_long_lines() -> None:
    out = clean_line("x" * 1000, max_chars=100)
    assert out.startswith("x" * 100)
    assert out.endswith("...[+900 chars]")


def test_drops_blank_lines_and_keeps_original_numbers() -> None:
    log = reduce_log("first\n\n\x1b[0K\nsecond\n")
    assert [(line.text, line.orig_start) for line in log.lines] == [("first", 1), ("second", 4)]
    assert log.original_line_count == 4
    assert log.stats["blank_dropped"] == 2


def test_folds_exact_duplicates_with_count() -> None:
    log = reduce_log("start\n" + "retrying...\n" * 50 + "done\n")
    assert len(log.lines) == 3
    folded = log.lines[1]
    assert (folded.text, folded.repeat, folded.orig_start, folded.orig_end) == (
        "retrying...",
        50,
        2,
        51,
    )
    assert "[repeated 50x]" in folded.render()


def test_collapses_runs_that_differ_only_in_numbers() -> None:
    raw = "\n".join(f"Downloaded {i} of 300 files" for i in range(1, 301))
    log = reduce_log(raw)
    assert [line.text for line in log.lines] == [
        "Downloaded 1 of 300 files",
        "... 298 similar lines ...",
        "Downloaded 300 of 300 files",
    ]
    assert log.lines[1].synthetic
    assert (log.lines[1].orig_start, log.lines[1].orig_end) == (2, 299)


def test_short_similar_runs_are_kept_in_full() -> None:
    log = reduce_log("test_1 FAILED\ntest_2 FAILED\ntest_3 FAILED")
    assert len(log.lines) == 3


def test_render_shows_original_line_numbers() -> None:
    rendered = reduce_log("a\n\nb\nb\nb").render().splitlines()
    assert rendered == ["1: a", "3-5: b  [repeated 3x]"]


def test_select_keeps_small_logs_unchanged() -> None:
    log = reduce_log("\n".join(f"step {chr(97 + i % 26)}{i}" for i in range(50)))
    assert select_relevant(log, max_lines=200) is log


def _noisy_log(error_at: int, total: int = 2000) -> str:
    lines = [f"compiling module_{chr(97 + i % 26)}{chr(97 + i // 26 % 26)}" for i in range(total)]
    lines[error_at] = "ImportError: cannot import name 'foo' from 'bar'"
    return "\n".join(lines)


def test_select_respects_budget_and_keeps_tail() -> None:
    log = select_relevant(reduce_log(_noisy_log(error_at=10)), max_lines=100, tail=40)
    real = [line for line in log.lines if not line.synthetic]
    assert len(real) <= 100
    assert real[-1].orig_start == 2000


def test_select_keeps_error_far_from_the_end() -> None:
    log = select_relevant(reduce_log(_noisy_log(error_at=700)), max_lines=100)
    assert 701 in log.covered_original_lines()  # error line is original line 701
    assert any("lines omitted" in line.text for line in log.lines)


def test_omitted_markers_account_for_every_line() -> None:
    log = select_relevant(reduce_log(_noisy_log(error_at=700)), max_lines=100)
    shown_or_omitted: set[int] = set()
    for line in log.lines:
        shown_or_omitted.update(range(line.orig_start, line.orig_end + 1))
    assert shown_or_omitted == set(range(1, 2001))


def test_strong_errors_beat_harmless_warnings_for_budget() -> None:
    lines = [f"compiling module_{chr(97 + i % 26)}{chr(97 + i // 26 % 26)}" for i in range(3000)]
    for i in range(1000, 2900, 20):  # ~95 harmless warnings spread across the log
        lines[i] = f"warning: deprecated api used in file_{chr(97 + i % 26)}"
    lines[300] = "Traceback (most recent call last):"
    log = select_relevant(reduce_log("\n".join(lines)), max_lines=120)
    assert 301 in log.covered_original_lines()


def _unique_lines(count: int) -> list[str]:
    # Letters, not numbers: lines that differ only in numbers would be folded as "similar"
    return [f"compiling unit {chr(97 + i % 26)}{chr(97 + i // 26 % 26)}" for i in range(count)]


def test_omitted_marker_counts_the_error_lines_it_hides() -> None:
    lines = _unique_lines(600)
    lines[99] = "error: cannot open shared object file"  # original line 100
    lines[299] = "FAILED to connect to registry"  # original line 300
    # Budget only fits the tail and the head, so both error windows are left out
    log = select_relevant(reduce_log("\n".join(lines)), max_lines=50, tail=40)
    assert 100 not in log.covered_original_lines()
    assert log.hidden_error_lines() == [100, 300]
    marker = next(line for line in log.lines if line.synthetic and line.hidden_errors)
    assert "(2 error-looking lines inside)" in marker.text


def test_omitted_marker_without_errors_keeps_the_plain_text() -> None:
    log = select_relevant(reduce_log("\n".join(_unique_lines(600))), max_lines=50)
    markers = [line for line in log.lines if line.synthetic]
    assert markers and all(line.text.endswith("lines omitted ...") for line in markers)
    assert log.hidden_error_lines() == []
