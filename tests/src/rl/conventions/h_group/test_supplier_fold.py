# Copyright (c) 2026 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Protect original supplier order, permission and evidence when stages overlap."""

import jax.numpy as jnp
import numpy as np

from rl.conventions.h_group import supplier_fold


def _channel(slots, identities, costs, reader):
    """Give each stage a recognizable reader and a chosen evidence size.

    Args:
        slots: Original card selected at each of the four stages.
        identities: One claim for each stage.
        costs: Number of dependencies in each stage's second word.
        reader: First word of every reader in the channel.

    Returns:
        Stage positions and matching proof packets.
    """
    # Place dependencies above card 31 so looking at only one word is wrong.
    dependencies = [[0, (1 << size) - 1] for size in costs]
    readers = [[reader, 1 << index] for index in range(len(slots))]
    packets = supplier_fold.SourceProofs(
        jnp.asarray(identities, jnp.uint32),
        jnp.asarray(dependencies, jnp.uint32),
        jnp.asarray(readers, jnp.uint32),
        jnp.asarray([True, False, True, True]),
    )
    return jnp.asarray(slots), packets


def test_select_last_in_channel_before_comparing_whole_proofs():
    """A later supplier overrides an earlier one even at a higher price."""
    # Card zero keeps a tied direct claim. Card two has a cheaper Prompt.
    direct = _channel([0, 0, 2, -1], [1, 2, 4, 8], [0, 2, 2, 1], 1)
    prompt = _channel([0, -1, -1, 2], [8, 1, 1, 16], [2, 0, 0, 1], 2)
    result = supplier_fold.winner(direct, prompt, 3)

    np.testing.assert_array_equal(result.masks, [2, 0, 16])
    np.testing.assert_array_equal(result.dependencies, [[0, 3], [0, 0], [0, 1]])
    np.testing.assert_array_equal(result.readers, [[1, 2], [0, 0], [2, 8]])
    np.testing.assert_array_equal(result.established, [False, False, True])

    # An active duty never consults the Prompt prefix.
    active = supplier_fold.winner(direct, None, 3)
    np.testing.assert_array_equal(active.masks, [2, 0, 4])


def test_compatible_unqualified_reading_vetoes_without_donating_evidence():
    """Withhold evidence independently from whether a reading remains possible."""
    # Two permitted alternatives agree. The third cannot publish its proof.
    proofs = supplier_fold.SourceProofs(
        jnp.asarray([[1], [1], [1]], jnp.uint32),
        jnp.asarray([[[1, 0]], [[0, 2]], [[8, 8]]], jnp.uint32),
        jnp.asarray([[[0, 4]], [[1, 0]], [[8, 8]]], jnp.uint32),
        jnp.ones((3, 1), bool),
    )
    permitted = jnp.array([True, True, False])
    allowed = supplier_fold.agreed(proofs, permitted, permitted)
    vetoed = supplier_fold.agreed(proofs, jnp.ones(3, bool), permitted)

    np.testing.assert_array_equal(allowed.masks, [1])
    np.testing.assert_array_equal(allowed.established, [True])
    np.testing.assert_array_equal(vetoed.masks, [0])
    np.testing.assert_array_equal(vetoed.established, [False])
    np.testing.assert_array_equal(vetoed.dependencies, [[1, 2]])
    np.testing.assert_array_equal(vetoed.readers, [[1, 4]])
