"""Exercise displayed requested measurements through the real selected-rollout API."""

import pytest

from obl.obl_train.hsm_profiler.configuration import parse_args
from obl.obl_train.conventions.h_group.profiler.rollout_timing import time_rollout


@pytest.mark.jax
def test_rollout_displays_guard_metrics_without_changing_saved_measurements():
    """Report actual selected-only work beside a complete five-player seed-nine run."""
    # A rollout must not compile a catalogue just to fill its otherwise absent rows.
    result = time_rollout(
        parse_args(["--num-players", "5", "--num-games", "1", "--seed", "9"])
    )
    text = result["text"]
    assert "PERFORMANCE GUARDS" not in text
    assert "PASS" not in text and "FAIL" not in text
    assert text.count("TECHNICAL APPENDIX") == 1
    assert text.count("Arithmetic mean:") == 1
    assert "Mean turn time:" not in text
    assert text.count("HSM state bytes per game: 5046") == 1
    assert "Persistent state memory:" not in text
    assert "Cold compilation time:" in text
    assert "Cold readiness time:" in text
    assert "Temporary buffers memory: selected 650,952 bytes" in text
    assert "Arguments:" not in text and "generated code:" not in text
    assert "performance" not in result["result"]
    assert result["result"]["hsm_call_count"] == 54
    assert result["result"]["games"][0]["score"] == 20
