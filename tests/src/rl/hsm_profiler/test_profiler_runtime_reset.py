"""Check seed resets and selected outcomes through the reusable profiler runtime."""

from types import SimpleNamespace

import jax
import numpy as np
import pytest

from rl.hsm_profiler import boundary_inspection
from rl.hsm_profiler import configuration
from rl.hsm_profiler.runtime import BoundaryRuntime


def _assert_authority_scalar_dtypes(authority):
    """Check the public authority signature required by reusable executables.

    Args:
        authority: Current unbatched JAXMARL authority exposed by the runtime.
    """
    # Reset and advancement must expose the same explicit scalar types before
    # either state reaches compilation or an already compiled operation.
    counters = ("num_cards_dealt", "num_cards_discarded", "last_round_count",
                "turn", "score")
    flags = ("terminal", "out_of_lives", "bombed")
    expected = dict.fromkeys(counters, np.dtype("int32"))
    expected.update(dict.fromkeys(flags, np.dtype("bool")))
    for name, dtype in expected.items():
        value = getattr(authority, name)
        assert value.shape == (), name
        assert value.dtype == dtype, name
        assert not value.weak_type, name


@pytest.mark.jax
def test_reset_reuses_compilation_and_restores_seeded_boundaries(monkeypatch) -> None:
    """Reuse one runtime across seeds without leaking state or measuring work.

    Args:
        monkeypatch: Pytest fixture replacing only the profiler's clock module.
    """
    # Capture has no timing dependency, even while it prepares reusable operations.
    def unexpected_measurement() -> float:
        """Reject an explicit profiling measurement in the capture lifecycle."""
        # Library-internal clocks remain untouched; only profiler calls fail.
        raise AssertionError("capture must not measure time")

    monkeypatch.setattr(
        boundary_inspection, "time",
        SimpleNamespace(perf_counter=unexpected_measurement),
    )
    config = configuration.parse_args(
        ["--inspect-boundary", "--num-players", "2", "--seed", "0"]
    )
    runtime = BoundaryRuntime(config, measure=False)
    _assert_authority_scalar_dtypes(runtime.authority)
    runtime.warmup()
    opening = runtime.snapshot()
    initial_rng = np.asarray(jax.random.key_data(runtime.rng))

    # A legal convention violation still advances and returns its original verdict.
    selected = runtime.advance(5)
    _assert_authority_scalar_dtypes(runtime.authority)
    assert selected == {"follows": False, "violations": True}
    assert selected == {
        field: opening["actions"][5][field] for field in ("follows", "violations")
    }
    assert runtime.snapshot()["boundary"] == 1

    # Resetting another seed changes the deal and retains all warmed operations.
    runtime.reset(1)
    _assert_authority_scalar_dtypes(runtime.authority)
    assert runtime.config.seed == 1
    assert runtime.played_actions == ()
    assert runtime.snapshot()["hands"] != opening["hands"]
    progress = []

    def record_progress(stage: str, status: str) -> None:
        """Record any newly compiled operation after a seed reset.

        Args:
            stage: Name of the operation being prepared.
            status: Whether preparation is running or complete.
        """
        # No progress is expected because the original executable shapes still fit.
        progress.append((stage, status))

    runtime.warmup(progress=record_progress)
    assert progress == []
    runtime.reset(0)
    _assert_authority_scalar_dtypes(runtime.authority)
    assert runtime.snapshot() == opening
    np.testing.assert_array_equal(jax.random.key_data(runtime.rng), initial_rng)
