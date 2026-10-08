# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Preserve complete identity questions while compacting conditional search."""

import jax
import jax.numpy as jnp
import pytest

from rl.conventions.h_group import clue_partition_search


@pytest.mark.jax
def test_duplicate_identity_questions_combine_slots_in_original_order():
    """Ask each identity once while preserving every eligible observer slot."""
    # Repeated prerequisite and side-touch questions can concern different slots.
    # Their union keeps both questions while first appearance determines order.
    identities = jnp.asarray([[[2, 8, 2, 1, 8]]], dtype=jnp.uint32)
    eligible = jnp.asarray([[[
        [True, False], [False, True], [False, True],
        [True, False], [True, False],
    ]]])
    bits, slots = jax.jit(clue_partition_search.deduplicate_identity_predicates)(
        identities, eligible
    )

    assert bits.shape == (1, 1, 25)
    assert bits[0, 0, :3].tolist() == [2, 8, 1]
    assert slots[0, 0, :3].tolist() == [[True, True], [True, True], [True, False]]
    assert not bool(jnp.any(bits[..., 3:]))
    assert not bool(jnp.any(slots[..., 3:, :]))
