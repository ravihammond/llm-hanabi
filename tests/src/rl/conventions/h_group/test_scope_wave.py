"""Check the parallel supplier reduction against chronological proof selection."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rl.conventions.h_group import clue_sources, scope_wave


@pytest.mark.jax
@pytest.mark.parametrize("count", [0, 1, 3, 4, 5, 6])
def test_parallel_proofs_preserve_first_identity_and_earliest_cheapest_witness(count):
    """Preserve the complete original certificate, including readers and ties.

    Args:
        count: Number of contributing packets after the unrelated leading row.
    """
    # Different identities cannot displace the first one. Among matching
    # identities, the last two have equal cost but different readers.
    masks = jnp.array([[32, 32, 32], [1, 0, 0], [2, 4, 0], [1, 4, 0],
                       [1, 8, 0], [1, 4, 0], [1, 4, 0]], jnp.uint32)
    dependencies = jnp.array([[0, 0], [7, 7], [0, 7], [1, 3],
                              [3, 1], [0, 1], [1, 0]], jnp.uint32)
    proof = jnp.broadcast_to(dependencies[:, None], masks.shape + (2,))
    readers = jnp.arange(proof.size, dtype=jnp.uint32).reshape(proof.shape)
    packets = clue_sources.SourceProofs(masks, proof, readers, readers[..., 0] % 4 == 0)

    # Reuse the ordinary rule as the independent chronological reference.
    expected = clue_sources.empty(masks.shape[1])
    for index in range(1, count + 1):
        candidate = jax.tree.map(lambda field: field[index], packets)
        expected = clue_sources.choose(expected, candidate)

    actual = scope_wave._choose(packets, jnp.int32(1), jnp.int32(count))
    for observed, reference in zip(actual, expected):
        np.testing.assert_array_equal(observed, reference)
