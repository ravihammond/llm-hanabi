"""Check concise metric reporting through the shared profiler measurement API."""

from contextlib import contextmanager
from types import SimpleNamespace

import pytest


def _snapshot(cache="cold"):
    """Provide independent measured facts for the terminal report examples.

    Args:
        cache: Actual cache evidence for this example compilation.

    Returns:
        One measured five-player report with no catalogue compilation.
    """
    # Values near the limits catch unit mistakes and inclusive comparisons.
    return {
        "num_players": 5,
        "num_games": 1,
        "enabled": True,
        "compilations": {
            "selected": {
                "seconds": 16.544,
                "cache": cache,
                "cache_scope": "selected",
                "hits": 0,
                "eligible": 1,
            }
        },
        "buffers": {
            "selected": {
                "arguments": 27416,
                "outputs": 5241,
                "temporary": 650952,
                "aliases": 0,
                "generated_code": 1727616,
            }
        },
        "ready_seconds": 25.16,
        "readiness_scope": "first boundary",
        "turn_count": 54,
        "mean_turn_seconds": 0.020638,
        "state_bytes_per_game": 5046,
        "cache_mode": cache,
    }


def test_metrics_show_only_requested_values():
    """Keep output to five measurements, without thresholds or extra diagnostics."""
    from rl.hsm_profiler.performance import render_performance

    # The selected-only workload has no catalogue allocation to display.
    assert render_performance(_snapshot()).splitlines() == [
        "Cold compilation time: 16544.000 ms",
        "Mean turn time: 20.638 ms",
        "Cold readiness time: 25160.000 ms",
        "Persistent state memory: 5,046 bytes",
        "Temporary buffers memory: selected 650,952 bytes",
    ]


@pytest.mark.parametrize("cache", ("cached", "mixed", "unknown"))
def test_cache_evidence_never_becomes_a_cold_measurement(cache):
    """Leave cold timings unmeasured when cache observations cannot establish them.

    Args:
        cache: Observed cache state of this compilation.
    """
    from rl.hsm_profiler.performance import render_performance

    # A cached run cannot supply a fresh cold measurement.
    text = render_performance(_snapshot(cache))
    assert "Cold compilation time: N/A (not a cold run)" in text
    assert "Cold readiness time: N/A (not a cold run)" in text


def test_combined_compilation_uses_wall_time_and_both_temporary_buffers():
    """Count initialization plus the overlapping build exactly once."""
    from rl.hsm_profiler.performance import render_performance

    # Initialization is required as well. The selected and catalogue durations
    # belong to the combined interval and must never be counted a second time.
    snapshot = _snapshot()
    snapshot["compilations"]["initialize"] = {
        "seconds": 2.0, "cache": "cold", "cache_scope": "initialize",
    }
    snapshot["compilations"]["combined"] = {
        "seconds": 18.0, "cache": "cold", "cache_scope": "combined",
    }
    snapshot["compilations"]["selected"]["cache_scope"] = "combined"
    snapshot["compilations"]["catalogue"] = {
        "seconds": 12.0, "cache": "cold", "cache_scope": "combined",
    }
    snapshot["buffers"]["catalogue"] = {"temporary": 504248}
    text = render_performance(snapshot)
    assert "Cold compilation time: 20000.000 ms" in text
    assert "Temporary buffers memory: selected 650,952 bytes; catalogue 504,248 bytes" in text


def test_existing_report_metrics_are_not_duplicated():
    """Allow appendices to retain mean and state measurements in their old places."""
    from rl.hsm_profiler.performance import render_performance

    # Rollouts already print arithmetic mean and HSM state bytes.
    text = render_performance(_snapshot(), include_mean=False, include_state=False)
    assert len(text.splitlines()) == 3
    assert "Mean turn time" not in text
    assert "Persistent state memory" not in text


def test_unmeasured_metrics_do_not_invent_values():
    """Show absent measurements without assigning zero or a pass/fail verdict."""
    from rl.hsm_profiler.performance import render_performance

    # Worker startup has no selected turns yet; unavailable reports have no values.
    text = render_performance(None)
    assert len(text.splitlines()) == 5
    assert all("N/A" in line for line in text.splitlines())


def test_turn_distribution_keeps_slow_calls_and_whole_batch_latency():
    """Retain every synchronized call so an average cannot hide a slow turn."""
    from rl.hsm_profiler.performance import PerformanceMetrics, render_performance

    # These are five whole-batch calls, not five individual game durations.
    metrics = PerformanceMetrics(5, num_games=1000, started_at=0.0)
    samples = [0.01, 0.08, 0.02, 0.03, 0.04]
    for seconds in samples:
        metrics.record_turn(seconds)
    snapshot = metrics.snapshot(8694)

    assert snapshot["turn_seconds"] == samples
    assert snapshot["mean_turn_seconds"] == pytest.approx(0.036)
    assert snapshot["median_turn_seconds"] == 0.03
    assert snapshot["p95_turn_seconds"] == 0.08
    assert snapshot["max_turn_seconds"] == 0.08
    assert "Median / p95 / slowest turn: 30.000 ms / 80.000 ms / 80.000 ms" in (
        render_performance(snapshot)
    )

    # A later attempt clears its samples without altering the published report.
    metrics.reset_turns()
    reset = metrics.snapshot(8694)
    assert reset["turn_seconds"] == []
    assert reset["median_turn_seconds"] is None
    assert reset["p95_turn_seconds"] is None
    assert reset["max_turn_seconds"] is None
    assert snapshot["turn_seconds"] == samples


def test_partial_backend_memory_keeps_missing_fields_unknown():
    """Display partial allocation evidence without inventing the missing sizes."""
    from rl.hsm_profiler.performance import PerformanceMetrics, render_performance

    # Backends may expose only part of the compiler's optional allocation report.
    executable = SimpleNamespace(
        memory_analysis=lambda: SimpleNamespace(argument_size_in_bytes=27)
    )
    metrics = PerformanceMetrics(5, started_at=0.0)
    assert metrics.compile("selected", lambda: executable) is executable
    snapshot = metrics.snapshot(8694)
    assert snapshot["buffers"]["selected"] == {
        "arguments": 27, "outputs": None, "temporary": None,
        "aliases": None, "generated_code": None,
    }
    assert "Temporary buffers memory: selected N/A" in render_performance(snapshot)


def test_initialization_execution_is_separate_from_compile_and_turns(monkeypatch):
    """Record the first completed initializer without turning it into a turn.

    Args:
        monkeypatch: Provide deterministic readings from the external clock.
    """
    from rl.hsm_profiler import performance

    # An initializer can be reused on reset, but startup describes its first call.
    readings = iter((10.0, 10.25, 20.0, 20.125))
    monkeypatch.setattr(performance.time, "perf_counter", lambda: next(readings))
    metrics = performance.PerformanceMetrics(5, started_at=0.0)
    assert metrics.run_initialization(lambda value: value + 1, 3) == 4
    first = metrics.snapshot(8694)
    assert first["initialization_execution_seconds"] == 0.25
    assert first["turn_seconds"] == []
    assert first["compilation_seconds"] is None
    assert metrics.run_initialization(lambda value: value + 1, 9) == 10
    assert metrics.snapshot(8694)["initialization_execution_seconds"] == 0.25


def test_runtime_loading_is_measured_before_the_runtime_is_created(monkeypatch):
    """Separate computation imports from the subsequent setup and execution.

    Args:
        monkeypatch: Restore global measurements and control the external clock.
    """
    from rl.hsm_profiler import performance

    # The command opens this interval before JAX and the workload are imported.
    monkeypatch.setattr(performance, "_IMPORT_STARTED_AT", None)
    monkeypatch.setattr(performance, "_IMPORT_SECONDS", None)
    readings = iter((1.0, 3.0))
    monkeypatch.setattr(performance.time, "perf_counter", lambda: next(readings))
    performance.mark_import_start()
    performance.finish_imports()
    metrics = performance.PerformanceMetrics(5, started_at=0.0)
    assert metrics.snapshot(8694)["imports_seconds"] == 2.0
    # Later compatible game resets must not pretend to import the stack again.
    performance.finish_imports()
    assert metrics.snapshot(8694)["imports_seconds"] == 2.0


def test_measurement_records_real_executable_memory_and_keeps_startup_on_reset(
    monkeypatch,
):
    """Retain startup measurements while replacing per-attempt turn statistics.

    Args:
        monkeypatch: Supply deterministic clock and external compiler evidence.
    """
    from rl.hsm_profiler import cache_diagnostics, performance

    # Stand in only for compiler work and its external cache-event source.
    @contextmanager
    def cache_scope():
        """Supply one actual-cache-hit observation to the measurement boundary.

        Yields:
            Controlled cache-hit counts for the measurement scope.
        """

        # Yield controlled cache-hit evidence so the test measures reporting behavior
        # without compiling.
        yield SimpleNamespace(hits=1, eligible=1, enabled=True)

    memory = SimpleNamespace(
        argument_size_in_bytes=11,
        output_size_in_bytes=12,
        temp_size_in_bytes=13,
        alias_size_in_bytes=14,
        generated_code_size_in_bytes=15,
    )
    executable = SimpleNamespace(memory_analysis=lambda: memory)
    clock = iter((1.0, 5.0, 7.0))
    monkeypatch.setattr(cache_diagnostics, "measure_cache", cache_scope)
    monkeypatch.setattr(performance.time, "perf_counter", lambda: next(clock))
    metrics = performance.PerformanceMetrics(5, started_at=0.0)
    assert metrics.compile("selected", lambda: executable) is executable
    metrics.ready()
    first = metrics.snapshot(5046)
    metrics.reset_turns()
    assert metrics.snapshot(5046) == first
    assert first["compilations"]["selected"]["seconds"] == 4.0
    assert first["compilations"]["selected"]["cache"] == "cached"
    assert first["buffers"]["selected"] == {
        "arguments": 11,
        "outputs": 12,
        "temporary": 13,
        "aliases": 14,
        "generated_code": 15,
    }
    assert first["ready_seconds"] == 7.0
