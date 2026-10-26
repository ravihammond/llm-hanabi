from __future__ import annotations

import pytest

from hanabi_live import timing


def test_render_reports_startup_and_teardown_from_semantic_boundaries(
    monkeypatch,
) -> None:
    """Verify render reports startup and teardown from semantic boundaries using the scenario doubles.

    Args:
        monkeypatch: Fixture that restores patched dependencies after the scenario.
    """
    # Exercise the render reports startup and teardown from semantic boundaries scenario and
    # check its observable outcome.
    clock_values = iter(
        [
            1_000_000_000,
            1_004_000_000,
            1_015_000_000,
            1_020_000_000,
            1_020_000_000,
            1_030_000_000,
            1_030_000_000,
        ]
    )
    monkeypatch.setattr(timing.time, "perf_counter_ns", lambda: next(clock_values))

    timing.enable(initial_state="prepared-cold")
    try:
        with timing.span("config.load"):
            pass
        timing.mark("operational_ready")
        with timing.span("shutdown.stack"):
            pass
        timing.mark("process.exit")

        report = timing.render()
    finally:
        timing.disable()

    assert report == (
        "HANABI LIVE LIFECYCLE TIMING\n"
        "Result: OK\n"
        "Initial state: prepared-cold\n"
        "\n"
        "STARTUP                              Start     Duration\n"
        "config.load                          0.004s      0.011s\n"
        "\n"
        "OPERATIONALLY READY                              0.020s\n"
        "\n"
        "TEARDOWN                             Start     Duration\n"
        "shutdown.stack                       0.020s      0.010s\n"
        "\n"
        "process.exit                         0.030s      0.000s\n"
        "\n"
        "Startup                              0.020s\n"
        "Teardown                             0.010s\n"
        "Total                                0.030s\n"
        "\n"
        "Slowest startup phase: config.load (0.011s, 55.0%)\n"
        "Slowest teardown phase: shutdown.stack (0.010s, 100.0%)"
    )


def test_render_reports_the_failed_phase_and_completed_teardown(monkeypatch) -> None:
    """Verify render reports the failed phase and completed teardown using the scenario doubles.

    Args:
        monkeypatch: Fixture that restores patched dependencies after the scenario.
    """
    # Exercise the render reports the failed phase and completed teardown scenario and check
    # its observable outcome.
    clock_values = iter(
        [
            1_000_000_000,
            1_002_000_000,
            1_010_000_000,
            1_010_000_000,
            1_014_000_000,
            1_014_000_000,
        ]
    )
    monkeypatch.setattr(timing.time, "perf_counter_ns", lambda: next(clock_values))

    timing.enable(initial_state="prepared-cold")
    try:
        with pytest.raises(RuntimeError, match="Health check failed") as error:
            with timing.span("stack.wait_control_api"):
                raise RuntimeError("Health check failed\nretry exhausted")
        timing.fail("profile.lifecycle", error.value)
        with timing.span("shutdown.stack"):
            pass
        timing.mark("process.exit")

        report = timing.render()
    finally:
        timing.disable()

    assert report == (
        "HANABI LIVE LIFECYCLE TIMING\n"
        "Result: FAILED\n"
        "Failure phase: stack.wait_control_api\n"
        "Error: Health check failed retry exhausted\n"
        "Initial state: prepared-cold\n"
        "\n"
        "STARTUP                              Start     Duration\n"
        "stack.wait_control_api               0.002s      0.008s\n"
        "\n"
        "OPERATIONALLY READY                              NOT REACHED\n"
        "\n"
        "TEARDOWN                             Start     Duration\n"
        "shutdown.stack                       0.010s      0.004s\n"
        "\n"
        "process.exit                         0.014s      0.000s\n"
        "\n"
        "Startup                              0.010s\n"
        "Teardown                             0.004s\n"
        "Total                                0.014s\n"
        "\n"
        "Slowest startup phase: stack.wait_control_api (0.008s, 80.0%)\n"
        "Slowest teardown phase: shutdown.stack (0.004s, 100.0%)"
    )


def test_render_reports_slowest_compose_detail_separately_from_aggregate(
    monkeypatch,
) -> None:
    """Verify render reports slowest compose detail separately from aggregate using the scenario doubles.

    Args:
        monkeypatch: Fixture that restores patched dependencies after the scenario.
    """
    # Exercise the render reports slowest compose detail separately from aggregate scenario
    # and check its observable outcome.
    clock_values = iter(
        [
            1_000_000_000,
            1_012_000_000,
            1_012_000_000,
        ]
    )
    monkeypatch.setattr(timing.time, "perf_counter_ns", lambda: next(clock_values))

    timing.enable()
    try:
        timing.record_span(
            "stack.compose_up",
            start_ns=1_001_000_000,
            end_ns=1_010_000_000,
        )
        timing.record_span(
            "stack.compose.network_create",
            start_ns=1_002_000_000,
            end_ns=1_004_000_000,
            parent_name="stack.compose_up",
        )
        timing.record_span(
            "stack.compose.db_wait_healthy",
            start_ns=1_005_000_000,
            end_ns=1_009_000_000,
            parent_name="stack.compose_up",
        )
        timing.record_span(
            "stack.compose.unparented",
            start_ns=1_001_000_000,
            end_ns=1_007_000_000,
        )
        timing.mark("operational_ready")
        timing.mark("process.exit")
        report = timing.render()
    finally:
        timing.disable()

    assert "Slowest startup phase: stack.compose_up (0.009s, 75.0%)" in report
    assert (
        "Slowest startup detail: stack.compose.db_wait_healthy (0.004s, 33.3%)"
        in report
    )


def test_render_chooses_slowest_explicit_startup_child_across_parents(
    monkeypatch,
) -> None:
    """Verify render chooses slowest explicit startup child across parents using the scenario doubles.

    Args:
        monkeypatch: Fixture that restores patched dependencies after the scenario.
    """
    # Exercise the render chooses slowest explicit startup child across parents scenario and
    # check its observable outcome.
    clock_values = iter(
        [
            1_000_000_000,
            1_020_000_000,
            1_020_000_000,
        ]
    )
    monkeypatch.setattr(timing.time, "perf_counter_ns", lambda: next(clock_values))

    timing.enable()
    try:
        timing.record_span(
            "stack.compose_up",
            start_ns=1_001_000_000,
            end_ns=1_008_000_000,
        )
        timing.record_span(
            "stack.compose.db_wait_healthy",
            start_ns=1_002_000_000,
            end_ns=1_006_000_000,
            parent_name="stack.compose_up",
        )
        timing.record_span(
            "willflame.compose_up",
            start_ns=1_008_000_000,
            end_ns=1_019_000_000,
        )
        timing.record_span(
            "willflame.roster_player_2.start",
            start_ns=1_009_000_000,
            end_ns=1_017_000_000,
            parent_name="willflame.compose_up",
        )
        timing.record_span(
            "willflame.unparented.start",
            start_ns=1_001_000_000,
            end_ns=1_010_000_000,
        )
        timing.mark("operational_ready")
        timing.mark("process.exit")
        report = timing.render()
    finally:
        timing.disable()

    assert "Slowest startup phase: willflame.compose_up (0.011s, 55.0%)" in report
    assert (
        "Slowest startup detail: willflame.roster_player_2.start (0.008s, 40.0%)"
        in report
    )


def test_render_reports_slowest_teardown_phase_and_explicit_detail(
    monkeypatch,
) -> None:
    """Verify render reports slowest teardown phase and explicit detail using the scenario doubles.

    Args:
        monkeypatch: Fixture that restores patched dependencies after the scenario.
    """
    # Exercise the render reports slowest teardown phase and explicit detail scenario and
    # check its observable outcome.
    clock_values = _render_reports_slowest_teardown_phase_and_explicit_detail_clock_values()
    monkeypatch.setattr(timing.time, "perf_counter_ns", lambda: next(clock_values))

    timing.enable()
    try:
        timing.record_span(
            "config.load",
            start_ns=1_001_000_000,
            end_ns=1_006_000_000,
        )
        timing.mark("operational_ready")
        timing.record_span(
            "shutdown.willflame",
            start_ns=1_011_000_000,
            end_ns=1_030_000_000,
        )
        timing.record_span(
            "shutdown.stack",
            start_ns=1_012_000_000,
            end_ns=1_040_000_000,
        )
        timing.record_span(
            "shutdown.tunnel",
            start_ns=1_013_000_000,
            end_ns=1_020_000_000,
        )
        timing.record_span(
            "stack.compose_down",
            start_ns=1_011_000_000,
            end_ns=1_040_000_000,
        )
        timing.record_span('willflame.roster_player_1.stop', start_ns=1014000000, end_ns=1024000000, parent_name='willflame.compose_stop')
        timing.record_span('stack.compose.server_stop', start_ns=1015000000, end_ns=1035000000, parent_name='stack.compose_down')
        timing.record_span(
            "stack.compose.network_remove",
            start_ns=1_034_000_000,
            end_ns=1_039_000_000,
            parent_name="stack.compose_down",
        )
        timing.mark("process.exit")
        report = timing.render()
    finally:
        timing.disable()

    assert "Slowest teardown phase: shutdown.stack (0.028s, 93.3%)" in report
    assert (
        "Slowest teardown detail: stack.compose.server_stop (0.020s, 66.7%)" in report
    )


def test_timing_operations_are_no_ops_when_disabled(monkeypatch) -> None:
    """Verify timing operations are no ops when disabled using the scenario doubles.

    Args:
        monkeypatch: Fixture that restores patched dependencies after the scenario.
    """
    # Exercise the timing operations are no ops when disabled scenario and check its
    # observable outcome.
    timing.disable()
    monkeypatch.setattr(
        timing.time,
        "perf_counter_ns",
        lambda: pytest.fail("disabled timing must not read the clock"),
    )

    with timing.span("config.load"):
        pass
    timing.mark("operational_ready")

    assert timing.render() == ""


def test_recovered_span_failure_does_not_fail_the_lifecycle(monkeypatch) -> None:
    """Verify recovered span failure does not fail the lifecycle using the scenario doubles.

    Args:
        monkeypatch: Fixture that restores patched dependencies after the scenario.
    """
    # Exercise the recovered span failure does not fail the lifecycle scenario and check its
    # observable outcome.
    clock_values = iter(
        [
            1_000_000_000,
            1_001_000_000,
            1_002_000_000,
            1_003_000_000,
            1_004_000_000,
            1_005_000_000,
            1_006_000_000,
        ]
    )
    monkeypatch.setattr(timing.time, "perf_counter_ns", lambda: next(clock_values))

    timing.enable()
    try:
        with pytest.raises(RuntimeError, match="temporary DNS failure"):
            with timing.span("tunnel.verify"):
                raise RuntimeError("temporary DNS failure")
        with timing.span("tunnel.verify"):
            pass
        timing.mark("operational_ready")
        timing.mark("process.exit")
        report = timing.render()
    finally:
        timing.disable()

    assert "Result: OK" in report
    assert sum(line.startswith("tunnel.verify") for line in report.splitlines()) == 2


def test_report_classifies_retry_cleanup_by_when_it_happened(monkeypatch) -> None:
    """Verify report classifies retry cleanup by when it happened using the scenario doubles.

    Args:
        monkeypatch: Fixture that restores patched dependencies after the scenario.
    """
    # Exercise the report classifies retry cleanup by when it happened scenario and check
    # its observable outcome.
    clock_values = iter(
        [
            1_000_000_000,
            1_001_000_000,
            1_002_000_000,
            1_002_000_000,
            1_003_000_000,
            1_003_000_000,
            1_004_000_000,
            1_005_000_000,
            1_005_000_000,
            1_006_000_000,
            1_006_000_000,
        ]
    )
    monkeypatch.setattr(timing.time, "perf_counter_ns", lambda: next(clock_values))

    timing.enable()
    try:
        with pytest.raises(RuntimeError):
            with timing.span("tunnel.verify"):
                raise RuntimeError("retry this URL")
        with timing.span("shutdown.tunnel"):
            pass
        with timing.span("tunnel.verify"):
            pass
        timing.mark("operational_ready")
        with timing.span("shutdown.tunnel"):
            pass
        timing.mark("process.exit")
        report = timing.render()
    finally:
        timing.disable()

    startup_section = report.split("STARTUP", 1)[1].split("OPERATIONALLY READY", 1)[0]
    teardown_section = report.split("TEARDOWN", 1)[1].split("process.exit", 1)[0]
    assert startup_section.count("shutdown.tunnel") == 1
    assert teardown_section.count("shutdown.tunnel") == 1


def _render_reports_slowest_teardown_phase_and_explicit_detail_clock_values():
    """Build the clock values scenario value.

    Returns:
        The original scenario value.
    """
    # Keep this scenario phase separate while retaining its original expressions.
    return iter([1000000000, 1010000000, 1040000000])
