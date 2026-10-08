# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Preserve touch guarantees through storage, preparation, caching, and reset."""

import jax
import jax.numpy as jnp
import jaxmarl
import numpy as np
import pytest

from rl.conventions import h_group
from rl.conventions.h_group import game_topology
from rl.conventions.h_group import grouped_query_cache
from rl.conventions.h_group import hsm_types
from rl.conventions.h_group import observer_state
from rl.conventions.h_group import promise_ledger
from tests.src.rl.conventions.h_group.test_good_touch_strength import _state


def _assert_equal_trees(actual, expected):
    """Compare every array in two identically structured results.

    Args:
        actual: Observed state or promise result.
        expected: Independently prepared reference result.
    """
    # Structural equality prevents an omitted field from escaping the comparison.
    assert jax.tree.structure(actual) == jax.tree.structure(expected)
    for observed, wanted in zip(jax.tree.leaves(actual), jax.tree.leaves(expected)):
        np.testing.assert_array_equal(observed, wanted)


def _mixed_state():
    """Give both observers one weak fact and one strong fact.

    Returns:
        Initialized production state with two distinct positive card meanings.
    """
    # Equal observer memberships isolate the difference in useful-copy strength.
    state = _state()
    for slot, mask, strong in ((0, 3, False), (1, 12, True)):
        state = observer_state.insert_good_touch_facts(
            state, valid=jnp.asarray([True]),
            card_id=state.hand_card_ids[:, 0, slot],
            identity_mask=jnp.asarray([mask], jnp.uint32),
            variant_bits=jnp.asarray([3], jnp.uint32),
            requires_useful_copy=strong,
        )
    return state


@pytest.mark.jax
@pytest.mark.parametrize("full, enabled", ((False, False), (True, False), (True, True)))
def test_rejected_insertions_preserve_record_payload(full, enabled):
    """Keep every payload intact when insertion is disabled or cannot fit.

    Args:
        full: Whether every row already contains a strong fact.
        enabled: Whether the incoming weak fact is an active request.
    """
    # A full bank contains matching identities, but its different strength must
    # prevent the weak request from merging into an existing strong record.
    state = _state()
    card = state.hand_card_ids[:, 0, 0]
    if full:
        state = state.replace(
            good_touch_card_id=jnp.full_like(state.good_touch_card_id, card[0]),
            good_touch_identity_mask=jnp.full_like(state.good_touch_identity_mask, 3),
            good_touch_variant_bits=jnp.ones_like(state.good_touch_variant_bits),
        )
    actual = observer_state.insert_good_touch_facts(
        state, valid=jnp.asarray([enabled]), card_id=card,
        identity_mask=jnp.asarray([3], jnp.uint32),
        variant_bits=jnp.asarray([2], jnp.uint32), requires_useful_copy=False,
    )
    expected = state.replace(capacity_overflow=jnp.asarray([full and enabled]))
    _assert_equal_trees(actual, expected)


@pytest.mark.jax
@pytest.mark.parametrize("omitted_slot", (None, -1, 0, 1))
def test_prepared_mixed_facts_preserve_projection_and_omission(omitted_slot):
    """Reuse prepared strengths while omitting only the requested card's evidence.

    Args:
        omitted_slot: No omission, an absent sentinel, or one of the two facts.
    """
    # Preparation and fresh compilation start from the same mixed-strength bank.
    state = _mixed_state()
    prepared = promise_ledger.prepare_promises(state, 2)
    cached = promise_ledger.build_ledger(state, 2, initial_promises=prepared)
    fresh = promise_ledger.build_ledger(state, 2)
    _assert_equal_trees(cached, fresh)
    target = None if omitted_slot is None else (
        jnp.asarray([-1], jnp.int8) if omitted_slot < 0
        else state.hand_card_ids[:, 0, omitted_slot]
    )
    actual = promise_ledger.derive_promises(cached, target)
    expected = promise_ledger.derive_promises(fresh, target)
    _assert_equal_trees(actual, expected)

    # Equality alone could hide a shared mistake; check the retained information
    # and useful-copy commitments directly for both observers and both cards.
    good_touch = int(hsm_types.CardNoteKind.GOOD_TOUCH)
    for slot, mask, strong in ((0, 3, False), (1, 12, True)):
        omitted = omitted_slot == slot
        local = int(hsm_types.FULL_IDENTITY_MASK) if omitted else mask
        assert actual.local_masks[0, :, 0, slot].tolist() == [local, local]
        assert actual.promised[0, :, 0, slot].tolist() == [strong and not omitted] * 2
        notes = actual.reason_masks[0, :, 0, slot, good_touch].tolist()
        assert notes == [0 if omitted else mask] * 2


@pytest.mark.jax
def test_strength_changes_invalidate_grouped_query_cache():
    """Reject previously matching observer rows when only a guarantee changes."""
    # Row matching reads the cache key, so empty result arrays suffice here.
    # Mark the unchanged key captured without requesting any expensive projection.
    state = _mixed_state()
    empty = grouped_query_cache.empty_cache(state)
    cache = grouped_query_cache.capture(state, empty.support, empty.comparisons)
    original = grouped_query_cache.matching_rows(state, cache, variant_limit=2)
    assert original.tolist() == [[0, 1]]

    # Literal identities and memberships are unchanged; only strength invalidates.
    changed = state.replace(good_touch_evidence_kind=(
        state.good_touch_evidence_kind.at[0, 0].set(
            int(hsm_types.EvidenceKind.STRONG_POSITIVE)
        )
    ))
    actual = grouped_query_cache.matching_rows(changed, cache, variant_limit=2)
    assert actual.tolist() == [[-1, -1]]
    rebuilt = grouped_query_cache.capture(changed, empty.support, empty.comparisons)
    assert grouped_query_cache.matching_rows(
        changed, rebuilt, variant_limit=2
    ).tolist() == [[0, 1]]


@pytest.mark.jax
def test_selected_reset_restores_strong_defaults():
    """Replace stale weak guarantees through the public selected reset path."""
    # Use different authority deals so reset must rebuild every state field.
    environment = jaxmarl.make("hanabi", num_agents=2, shuffle_player_order=False)
    _, before = environment.reset(jax.random.PRNGKey(0))
    _, after = environment.reset(jax.random.PRNGKey(101))
    before, after = jax.tree.map(lambda value: value[None], (before, after))
    machine = h_group.HSM(game_topology.Topology.standard(2))
    initial = machine.initialize(before)
    stale = initial.replace(
        capacity_overflow=jnp.asarray([True]),
        good_touch_evidence_kind=jnp.zeros_like(
            initial.good_touch_evidence_kind
        ),
    )
    result = machine.step_selected(
        stale, before, after, jnp.asarray([0], jnp.int32),
        jnp.asarray([True]), jnp.asarray([True]),
    )
    _assert_equal_trees(result.next_state, machine.initialize(after))
    assert bool(jnp.all(
        result.next_state.good_touch_evidence_kind == int(hsm_types.EvidenceKind.STRONG_POSITIVE)
    ))
