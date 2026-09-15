"""Treat incomplete HSM computation as an operational capture failure."""

import json

import jax.numpy as jnp
import pytest

from obl.obl_train.conventions.h_group.profiler.runtime import BoundaryRuntime
from tests.obl.obl_train.conventions.h_group.profiler_test_support import (
    boundary_config,
)


@pytest.mark.jax
def test_capacity_failure_cannot_become_an_approved_semantic_result() -> None:
    """Reject incomplete inspection and selected results, then reset cleanly."""
    # Capture a healthy boundary using the real shared runtime before injecting failure.
    runtime = BoundaryRuntime(boundary_config(num_players=2), measure=False)
    runtime.warmup()
    healthy = runtime.snapshot()
    assert "capacity_overflow" not in json.dumps(healthy)

    # The retained operational flag makes both capture pathways fail explicitly.
    runtime.state = runtime.state.replace(capacity_overflow=jnp.asarray([True]))
    with pytest.raises(RuntimeError, match="capacity overflow"):
        runtime.snapshot()
    with pytest.raises(RuntimeError, match="capacity overflow"):
        runtime.advance(5)

    # A new replay starts fresh while keeping the same compiled operations usable.
    runtime.reset(0)
    assert runtime.snapshot() == healthy
