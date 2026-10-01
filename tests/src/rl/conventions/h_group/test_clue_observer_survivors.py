# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Replace unsupported clue siblings without mixing observers or games."""

from types import SimpleNamespace

import jax
import jax.numpy as jnp
import pytest

from rl.conventions.h_group import clue_promises
from rl.conventions.h_group import clue_update
from rl.conventions.h_group import hsm_types
from tests.src.rl.conventions.h_group.test_good_touch_strength import _state


def _prepared_clue():
    """Arrange supported siblings beside unrelated literal-only observers.

    Returns:
        Two games, flattened clue facts, and validated children for insertion.
    """
    # Both games start with two Alice alternatives and one Bob alternative.
    state = jax.tree.map(lambda value: jnp.repeat(value, 2, axis=0), _state())
    state = state.replace(
        variant_outer=state.variant_outer.at[:, 2].set(0),
        variant_guard_masks=state.variant_guard_masks.at[:, 2].set(
            state.variant_guard_masks[:, 0]
        ),
    )
    rows = state.variant_outer.size
    groups = clue_promises.MAX_SEMANTIC_GROUPS
    hand_size = state.hand_card_ids.shape[-1]
    hands = jnp.full((rows, hand_size), hsm_types.FULL_IDENTITY_MASK, jnp.uint32)
    guards = jnp.broadcast_to(hands[:, None], (rows, groups, hand_size))
    guards = guards.at[0, :2, 0].set(jnp.asarray([1, 2], jnp.uint32))

    # Only the first game's Alice has supported explanations. Bogus support
    # in an inactive row of the second game must not affect its live observers.
    valid = jnp.zeros((rows, groups), jnp.bool_).at[0, :2].set(True)
    valid = valid.at[rows - 1, 0].set(True)
    pre = SimpleNamespace(
        active=jnp.ones(rows, jnp.bool_), action_kind=jnp.full(rows, 2),
    )
    projection = SimpleNamespace(
        guards=guards, valid=valid,
        identity_filters=jnp.zeros((rows, groups), jnp.uint32),
        literal_guards=hands, literal_feasible=jnp.ones(rows, jnp.bool_),
        observer_applies=jnp.zeros(rows, jnp.bool_), recipient_masks=hands,
        recipient_feasible=jnp.ones(rows, jnp.bool_),
        touch_identity_masks=jnp.zeros_like(guards),
    )
    return state, pre, projection


@pytest.mark.jax
@pytest.mark.parametrize("accepted,follows", [(True, True), (True, False), (False, True)])
def test_clue_replaces_only_supported_observer_alternatives(accepted, follows):
    """Retain all explanations without borrowing another observer's success.

    Args:
        accepted: Whether the authority accepted the selected action.
        follows: Whether the giver established conventional meaning.
    """
    # Use the same preparation seam used by admission and committed insertion.
    state, pre, projection = _prepared_clue()
    updated, memberships, *_ = clue_update.prepare_following_clue_variants(
        state, pre, projection,
        jnp.full(pre.active.shape, accepted),
        jnp.full(pre.active.shape, follows), 2,
    )
    assert not bool(jnp.any(updated.capacity_overflow))

    # A violating or unaccepted clue cannot remove semantic alternatives.
    if not (accepted and follows):
        assert not bool(jnp.any(memberships))
        assert all(jnp.array_equal(a, b) for a, b in zip(
            jax.tree.leaves(updated), jax.tree.leaves(state)
        ))
        return

    # Alice keeps both supported children, replacing her unsupported sibling.
    alice = updated.variant_outer[0] == 0
    assert sorted(updated.variant_guard_masks[0, alice, 0].tolist()) == [1, 2]
    assert int(jnp.count_nonzero(memberships[0])) == 2

    # Bob's fallback and the entire second game retain their original guards.
    assert int(updated.variant_outer[0, 1]) == 1
    assert jnp.array_equal(updated.variant_guard_masks[0, 1], state.variant_guard_masks[0, 1])
    assert not bool(jnp.any(memberships[1]))
    assert all(jnp.array_equal(a[1], b[1]) for a, b in zip(
        jax.tree.leaves(updated), jax.tree.leaves(state)
    ))
