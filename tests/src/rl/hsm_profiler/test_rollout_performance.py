"""Exercise displayed requested measurements through the real selected-rollout API."""

import math
import re

import pytest

from rl.hsm_profiler.configuration import parse_args
from rl.hsm_profiler.compiler_configuration import configure_compiler
from rl.hsm_profiler.computation import computation


@pytest.mark.jax
def test_rollout_displays_guard_metrics_without_changing_saved_measurements():
    """Report actual selected-only work beside a complete five-player seed-six run."""
    # Initialize the same compiler and dispatch settings as the standalone CLI.
    configure_compiler()
    # A rollout must not compile a catalogue just to fill its otherwise absent rows.
    with computation():
        from rl.hsm_profiler.rollout_timing import time_rollout

        result = time_rollout(
            parse_args(["--num-players", "5", "--num-games", "1", "--seed", "6"])
        )
    text = result["text"]
    measured = result["document"]["result"]
    assert "PERFORMANCE GUARDS" not in text
    assert "PASS" not in text and "FAIL" not in text
    assert text.count("TECHNICAL APPENDIX") == 1
    assert text.count("Arithmetic mean:") == 1
    assert "Mean turn time:" not in text
    state_bytes = measured["hsm_state_bytes_per_game"]
    assert 0 < state_bytes < math.inf
    assert text.count(f"HSM state bytes per game: {state_bytes}") == 1
    assert "Persistent state memory:" not in text
    assert "Cold compilation time:" in text
    assert "Cold readiness time:" in text
    temporary = re.search(r"Temporary buffers memory:.*selected ([\d,]+) bytes", text)
    assert temporary is not None
    assert 0 < int(temporary.group(1).replace(",", "")) < math.inf
    assert "Arguments:" not in text and "generated code:" not in text
    assert "performance" not in measured
    assert measured["hsm_call_count"] == 52
    assert measured["games"][0]["score"] == 23
    # Keep every raw sample here. The dedicated cold and paired benchmarks own
    # the accepted speed gates; this public report preserves game answers.
    turns = measured["timed_turns"]
    assert len(turns) == 52
    durations = [turn["duration_seconds"] for turn in turns]
    assert all(0 < duration < math.inf for duration in durations)
    print(f"Selected mean: {sum(durations) / len(durations):.6f} s; "
          f"maximum: {max(durations):.6f} s")
