"""Compare register and array representations of the same matching pass."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rl.conventions.h_group import matching


def _compare(allowed, valid, capacity):
    """Return both assignments, including spare identities and failure flags.

    Args:
        allowed: Physical identity domains after zero-copy exclusions.
        valid: Which hand slots currently hold cards.
        capacity: Remaining copies of each physical identity.

    Returns:
        Reference and word-based assignments in identical layouts.
    """
    # The earlier implementation keeps the remaining counts individually.
    # Compare their available bits before either projection consumes them.
    bits = jnp.uint32(1) << jnp.arange(25, dtype=jnp.uint32)
    values, remaining, feasible = matching._assignment(allowed, valid, capacity, bits)
    reference = values, matching._available_bits(remaining, bits), feasible
    return reference, matching._word_assignment(allowed, valid, capacity, bits)


@pytest.mark.jax
@pytest.mark.parametrize("slots", [4, 5, 8, 10])
def test_assignment_preserves_displacement_ties_spares_and_failures(slots):
    """Check both hand sizes with one and two concealed hands.

    Args:
        slots: Number of original slots in this physical or semantic frame.
    """
    # Overlapping domains make cards compete for a small pool of copies.
    # Include gaps and a deliberate conflict that needs a long displacement.
    rng = np.random.default_rng(173 + slots)
    words = rng.integers(0, 256, size=(256, slots), dtype=np.uint32)
    capacity = rng.integers(0, 4, size=(256, 25), dtype=np.int32)
    valid = rng.random(words.shape) > 0.2
    valid[:4] = True
    capacity[:4] = 1
    words[0, :-1] = 3 << np.arange(slots - 1)
    words[0, -1] = 1
    words[1] = 3
    words[2] = (1 << 25) - 1
    capacity[3, -1] = -1

    # Apply the usual physical filter once so the two runs receive identical
    # inputs, including the cases with no possible assignment.
    bits = np.uint32(1) << np.arange(25, dtype=np.uint32)
    available = np.bitwise_or.reduce(np.where(capacity > 0, bits, 0), axis=1)
    allowed = np.where(valid, words & available[:, None], 0)
    reference, actual = jax.jit(jax.vmap(_compare))(allowed, valid, capacity)
    for expected, observed in zip(reference, actual):
        np.testing.assert_array_equal(observed, expected)
