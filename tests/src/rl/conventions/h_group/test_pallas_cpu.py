# Copyright (c) 2026 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Check the CPU interpreter on the same kernels that training dispatches."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rl.conventions.h_group import matching, workers

pytestmark = [pytest.mark.jax, pytest.mark.skipif(
    jax.default_backend() != "cpu", reason="Requires the CPU Pallas interpreter")]


def test_parallel_schedule_on_cpu(monkeypatch):
    """Keep bounded verification as the default and preserve every frozen row."""
    # A fresh trace can run the training layout with all games in one grid.
    monkeypatch.delenv("HSM_PALLAS_INTERPRET", raising=False)
    assert not workers.parallel_tiles()
    monkeypatch.setenv("HSM_PALLAS_INTERPRET", "1")
    assert workers.parallel_tiles()
    active = jnp.arange(1024) % 3 != 0
    hands = jnp.arange(1024 * 20, dtype=jnp.int32).reshape(1024, 5, 4)
    saved = jnp.bitwise_not(hands)
    restore = jax.jit(workers._restore_games)
    inputs = active, (hands,), (saved,)
    assert "pallas_call[" in str(jax.make_jaxpr(restore)(*inputs))
    result = restore(*inputs)
    np.testing.assert_array_equal(result[0], jnp.where(active[:, None, None], hands, saved))


@pytest.mark.parametrize("width", [4, 8])
def test_cpu_interpreter_preserves_matching(monkeypatch, width):
    """Compare physical support and unit evidence for ordinary and joint hands."""
    # Include collisions, empty capacity, hidden slots and competing witnesses.
    rng = np.random.default_rng(width)
    shape = (48, width)
    choices = 1 << rng.integers(0, 8, (*shape, 3), dtype=np.uint32)
    choices[:16, :, 1:] = 0
    copies = rng.integers(0, 4, (48, 25), dtype=np.int32)
    proof = rng.integers(0, 1 << 26, (*shape, 2), dtype=np.uint32)
    ids = np.broadcast_to(np.arange(width, dtype=np.int32), shape)
    inputs = np.bitwise_or.reduce(choices, 2), rng.random(shape) < 0.92, copies, ids, proof

    def compute(domains, active, stock, cards, evidence):
        """Solve both jobs from the same randomized physical frame."""
        # The unit pass also checks the identity of every chosen witness.
        return (matching.support(domains, active, stock),
                matching.required(domains, active, cards, evidence))

    monkeypatch.delenv("HSM_PALLAS_INTERPRET", raising=False)
    expected = jax.jit(jax.vmap(compute))(*inputs)
    monkeypatch.setenv("HSM_PALLAS_INTERPRET", "1")
    # Trace a distinct callable so a cached CPU graph cannot prove equivalence.
    run = jax.jit(jax.vmap(lambda *args: compute(*args)))
    assert "pallas_call[" in str(jax.make_jaxpr(run)(*inputs))
    jax.tree.map(np.testing.assert_array_equal, expected, run(*inputs))
