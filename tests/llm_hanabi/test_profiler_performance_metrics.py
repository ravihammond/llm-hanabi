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
    """Avoid adding overlapping compilation times or unrelated allocations."""
    from rl.hsm_profiler.performance import render_performance

    # The enclosing measurement already includes both overlapping stages.
    snapshot = _snapshot()
    snapshot["compilations"]["combined"] = {"seconds": 18.0, "cache": "cold"}
    snapshot["buffers"]["catalogue"] = {"temporary": 504248}
    text = render_performance(snapshot)
    assert "Cold compilation time: 18000.000 ms" in text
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
