"""Shared terminal progress presentation through its public reporter interface."""

import io
from time import monotonic, sleep

from rl.cli import cli_progress


def test_elapsed_time_updates_and_freezes_for_completed_stages(monkeypatch) -> None:
    """Show elapsed seconds only for started tasks and retain completed durations.

    Args:
        monkeypatch: Fixture replacing the progress clock with controlled times.
    """

    # Show elapsed seconds only for started tasks and retain completed durations.
    now = [10.0]
    monkeypatch.setattr(cli_progress, "perf_counter", lambda: now[0])
    output = io.StringIO()
    reporter = cli_progress.ProgressReporter(
        [
            cli_progress.ProgressTask("load", "Load runtime"),
            cli_progress.ProgressTask("compile", "Compile HSM step"),
        ],
        file=output,
        interactive=True,
        show_elapsed=True,
        animation_interval_seconds=60,
    )
    with reporter:
        reporter.update("load", "running")
        assert "0.0 s" in output.getvalue()
        assert "Compile HSM step" not in output.getvalue()
        now[0] = 11.25
        reporter.update("load", "running")
        assert "1.2 s" in output.getvalue()
        reporter.update("load", "done")
        now[0] = 20.0
        reporter.update("compile", "running")
        assert "1.2 s" in output.getvalue().splitlines()[-2]
        now[0] = 22.0
        reporter.update("compile", "done")
    assert "2.0 s" in output.getvalue().splitlines()[-1]


def test_animation_updates_elapsed_time_and_stops_after_finish(monkeypatch) -> None:
    """Animate without callbacks and ignore late updates after shutdown.

    Args:
        monkeypatch: Fixture replacing the progress clock with controlled times.
    """

    # Animate without callbacks and ignore late updates after shutdown.
    now = [0.0]
    monkeypatch.setattr(cli_progress, "perf_counter", lambda: now[0])
    output = io.StringIO()
    reporter = cli_progress.ProgressReporter(
        [cli_progress.ProgressTask("load", "Load runtime")],
        file=output,
        interactive=True,
        show_elapsed=True,
        animation_interval_seconds=0.001,
    )
    with reporter:
        reporter.update("load", "running")
        now[0] = 2.0
        deadline = monotonic() + 2
        while "  .. Load runtime" not in output.getvalue():
            assert monotonic() < deadline, "progress did not animate"
            sleep(0.01)
        assert "2.0 s" in output.getvalue()
    finished = output.getvalue()
    reporter.update("load", "done")
    sleep(0.02)
    assert output.getvalue() == finished


def test_redirected_output_prints_only_final_timed_rows(monkeypatch) -> None:
    """Produce clean log lines without intermediate frames or ANSI controls.

    Args:
        monkeypatch: Fixture replacing the progress clock with controlled times.
    """

    # Produce clean log lines without intermediate frames or ANSI controls.
    now = [5.0]
    monkeypatch.setattr(cli_progress, "perf_counter", lambda: now[0])
    output = io.StringIO()
    with cli_progress.ProgressReporter(
        [cli_progress.ProgressTask("load", "Load runtime")],
        file=output,
        show_elapsed=True,
    ) as reporter:
        reporter.update("load", "running")
        assert output.getvalue() == ""
        now[0] = 7.5
        reporter.update("load", "done")
    assert output.getvalue() == "  OK Load runtime             2.5 s\n"
