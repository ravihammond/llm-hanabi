"""Keep operational performance diagnostics outside canonical semantic reports."""

import dataclasses
import json
import math
import os
from pathlib import Path
import re
import subprocess

import pytest

from rl.hsm_profiler import presentation
from rl.hsm_profiler import report as report_lib
from rl.hsm_profiler import configuration


@pytest.mark.jax
@pytest.mark.parametrize("seed", range(10))
def test_complete_rollout_records_all_turns_and_measured_storage(
    tmp_path: Path, seed: int,
) -> None:
    """Record complete games and report their actual persistent and temporary bytes.

    Run these cases sequentially without concurrent heavy workloads.

    Args:
        tmp_path: Temporary destination for the CLI's timing report.
        seed: Game seed measured independently in a fresh CLI process.
    """
    # The installed command owns compiler setup and the complete saved history.
    output = tmp_path / "timing.json"
    completed = subprocess.run(
        [
            "hsm-profiler", "--num-players", "5", "--num-games", "1",
            "--seed", str(seed), "--json-output", str(output),
        ],
        capture_output=True,
        text=True,
        check=False,
        # Keep caching enabled; an empty cache requires a real cold compilation.
        env={
            **os.environ,
            "JAX_ENABLE_COMPILATION_CACHE": "true",
            "JAX_COMPILATION_CACHE_DIR": str(tmp_path / "compilation-cache"),
        },
    )
    (tmp_path / "rollout.txt").write_text(completed.stdout)
    assert completed.returncode == 0, completed.stdout + completed.stderr
    result = json.loads(output.read_text())["result"]

    # Require all real calls, so the timing record covers the complete game.
    turns = result["timed_turns"]
    assert result["hsm_enabled"] is True
    assert result["game_seeds"] == [seed]
    assert len(turns) == result["hsm_call_count"] > 0
    assert "terminal: yes" in completed.stdout
    assert result["games"][0]["action_count"] == len(turns)
    if seed == 9:
        assert len(turns) == 54
    # Every sample is one complete synchronized HSM call, including the first.
    # The paired benchmark owns speed gates; this report keeps every raw sample.
    durations = [turn["duration_seconds"] for turn in turns]
    assert all(0 < duration < math.inf for duration in durations), durations
    print(f"Selected mean: {sum(durations) / len(durations):.6f} s; "
          f"maximum: {max(durations):.6f} s")
    assert result["capacity_overflow_count"] == 0
    state_bytes = result["hsm_state_bytes_per_game"]
    assert 0 < state_bytes < math.inf
    assert completed.stdout.count(f"HSM state bytes per game: {state_bytes}") == 1
    assert 0 < result["compilation_seconds"] < math.inf
    cold = re.search(r"Cold compilation time: ([\d,.]+) ms", completed.stdout)
    assert cold is not None, completed.stdout
    assert 0 < float(cold.group(1).replace(",", "")) < math.inf, completed.stdout

    # Require the executable's measured allocation rather than assuming a bound.
    temporary = re.search(
        r"Temporary buffers memory:.*selected ([\d,]+) bytes",
        completed.stdout,
    )
    assert temporary is not None
    assert 0 < int(temporary.group(1).replace(",", "")) < math.inf


@pytest.mark.jax
@pytest.mark.parametrize("seed", range(10))
def test_cold_boundary_records_builds_and_measured_storage(tmp_path: Path, seed: int) -> None:
    """Measure both HSM executables from an empty enabled compilation cache.

    Args:
        tmp_path: Isolated writable directory for this seed's compilation cache.
        seed: Five-player game seed prepared in a separate profiler process.
    """
    # One legal card play requires both executables and their combined preparation.
    completed = subprocess.run(
        [
            "hsm-profiler", "--inspect-boundary", "--num-players", "5",
            "--seed", str(seed), "--turn", "1", "--preset-actions", "4",
        ],
        capture_output=True, text=True, check=False,
        env={
            **os.environ,
            "JAX_ENABLE_COMPILATION_CACHE": "true",
            "JAX_COMPILATION_CACHE_DIR": str(tmp_path / "compilation-cache"),
        },
    )
    (tmp_path / "cold-boundary.txt").write_text(completed.stdout)
    assert completed.returncode == 0, completed.stdout + completed.stderr

    # The total includes initialization and counts the combined interval once.
    # The dedicated cold benchmark owns the compile deadline across all stages.
    cold = re.search(r"Cold compilation time: ([\d,.]+) ms", completed.stdout)
    assert cold is not None, completed.stdout
    assert 0 < float(cold.group(1).replace(",", "")) < math.inf, completed.stdout
    buffers = re.search(
        r"Temporary buffers memory:.*selected ([\d,]+) bytes; catalogue ([\d,]+) bytes",
        completed.stdout,
    )
    assert buffers is not None, completed.stdout
    assert all(0 < int(size.replace(",", "")) < math.inf for size in buffers.groups())


def _boundary_report() -> report_lib.BoundaryReport:
    """Build a minimal completed report for transport and serialization checks.

    Returns:
        A boundary report with no rendered card or action rows.
    """
    # Operational diagnostics accompany existing game facts without replacing them.
    return report_lib.BoundaryReport(
        run_seed=0,
        game_index=0,
        game_seed=0,
        replay_boundary=0,
        num_players=5,
        hand_size=4,
        action_count=49,
        turn=0,
        played_actions=(),
        observer_seat=0,
        acting_seat=0,
        acting_roster_player=0,
        player_names_by_seat=(),
        physical_turn_order=(),
        roster_player_by_seat=(),
        players=(),
        authority_hands=(),
        game_state_rows=(),
        beliefs=(),
        actions=(),
        hsm_state_bytes=5046,
        existing_capacity_overflow=False,
        legal_action_count=0,
        hsm_call_count=1,
        timings={},
        snapshot={"boundary": 0},
    )


def test_boundary_performance_is_transport_only(monkeypatch) -> None:
    """Publish metrics beside canonical data without changing its schema.

    Args:
        monkeypatch: Pytest fixture replacing terminal rendering alone.
    """
    # Presentation receives the report as usual; only its outer envelope grows.
    monkeypatch.setattr(presentation.report_text, "render_boundary", str)
    plain = _boundary_report()
    performance = {"selected": {"seconds": 1.25}, "timed_turns": 0}
    measured = dataclasses.replace(plain, performance=performance)
    assert report_lib.structured_boundary(measured) == report_lib.structured_boundary(
        plain
    )
    result = presentation.boundary_result(measured)
    assert result["performance"] == performance
    assert "performance" not in result["document"]["result"]
    assert "performance" not in presentation.boundary_result(plain)


def test_rollout_performance_does_not_change_canonical_json() -> None:
    """Keep the saved rollout format stable when display diagnostics are present."""
    # Existing constructors stay valid and optional diagnostics never enter JSON.
    plain = report_lib.RolloutReport(
        num_players=5,
        num_games=1,
        hsm_enabled=True,
        game_seeds=(9,),
        timed_turns=(),
        games=(),
        follow_count=0,
        violation_count=0,
        capacity_overflow_count=0,
        hsm_call_count=0,
        hsm_state_bytes_per_game=5046,
        initialization_seconds=0.1,
        compilation_seconds=1.0,
    )
    measured = dataclasses.replace(plain, performance={"timed_turns": 0})
    assert report_lib.structured_rollout(measured) == report_lib.structured_rollout(
        plain
    )
    assert "performance" not in report_lib.structured_rollout(measured)["result"]
    # Runtime diagnostics travel beside the unchanged saved document, as for boundaries.
    result = presentation.rollout_result(measured)
    assert result["document"] == report_lib.structured_rollout(plain)
    assert result["performance"] == {"timed_turns": 0}
    assert "Selected-step compilation time: 1000.000 ms" in result["text"]


@pytest.mark.jax
def test_boundary_runtime_retains_setup_metrics_and_resets_turns() -> None:
    """Measure real HSM work while retaining setup facts across inspections."""
    # Subprocess measurements must not also initialize JAX in their parent.
    import jax
    from rl.hsm_profiler.runtime import BoundaryRuntime

    # A warmed runtime reports its original compilation even after timings drain.
    config = configuration.parse_args(
        ["--inspect-boundary", "--num-players", "2", "--seed", "0"]
    )
    runtime = BoundaryRuntime(config)
    runtime.warmup()
    opening = runtime.inspect()
    initial = opening.performance
    assert initial["turn_count"] == 0
    assert initial["mean_turn_seconds"] is None
    assert initial["ready_seconds"] > 0
    assert initial["state_bytes_per_game"] == opening.hsm_state_bytes
    # The report counts the actual persistent arrays, independently of capacities.
    assert opening.hsm_state_bytes == sum(leaf.nbytes for leaf in jax.tree.leaves(runtime.state))
    assert 0 < opening.hsm_state_bytes < math.inf
    assert set(initial["compilations"]) == {"initialize", "selected", "catalogue", "combined"}
    assert set(initial["buffers"]) == {"initialize", "selected", "catalogue"}
    assert all(initial["buffers"][stage]["temporary"] > 0 for stage in ("selected", "catalogue"))

    # One accepted real action records precisely one synchronized selected call.
    runtime.advance(5)
    advanced = runtime.inspect().performance
    assert advanced["turn_count"] == 1
    assert advanced["mean_turn_seconds"] > 0
    assert initial["turn_count"] == 0
    for field in ("compilations", "buffers", "ready_seconds"):
        assert advanced[field] == initial[field]

    # Reset clears the current game's mean without inventing new setup timings.
    runtime.reset(1)
    restarted = runtime.inspect().performance
    assert restarted["turn_count"] == 0
    assert restarted["mean_turn_seconds"] is None
    for field in ("compilations", "buffers", "ready_seconds"):
        assert restarted[field] == initial[field]
    assert "performance" not in report_lib.structured_boundary(opening)["result"]


@pytest.mark.jax
def test_unmeasured_runtime_never_constructs_performance_metrics(monkeypatch) -> None:
    """Keep canonical capture independent of operational measurement facilities.

    Args:
        monkeypatch: Pytest fixture denying construction of the metrics collector.
    """
    # Only runtime tests need a local backend; CLI timing tests own a child backend.
    from rl.hsm_profiler import runtime as runtime_lib
    from rl.hsm_profiler.runtime import BoundaryRuntime

    # A capture is allowed to initialize and compile, but never starts measurement.
    def unexpected_metrics(*args, **kwargs):
        """Reject entry into operational diagnostics during canonical capture.

        Args:
            *args: Additional positional arguments accepted by the substituted interface.
            **kwargs: Additional keyword arguments accepted by the substituted interface.
        """
        # Any constructor call would also enable clocks and executable inspection.
        raise AssertionError("capture must not collect performance diagnostics")

    monkeypatch.setattr(
        runtime_lib.performance, "PerformanceMetrics", unexpected_metrics
    )
    config = configuration.parse_args(
        ["--inspect-boundary", "--num-players", "2", "--seed", "0"]
    )
    runtime = BoundaryRuntime(config, measure=False)
    opening = runtime.snapshot()
    assert opening["boundary"] == 0
    report = runtime.inspect()
    assert report.performance is None
    assert report.snapshot == opening
    assert all(seconds == 0 for seconds in report.timings.values())
