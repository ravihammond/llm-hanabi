"""Preserve SELF simplification when conditioning only the recipient scope."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rl.conventions.h_group import authority, conditioning, knowledge
from rl.conventions.h_group.game_topology import Topology
from tests.src.rl.conventions.h_group import record_support, scenario_support


def _contradictory_self_case(empty, accepted):
    """Declare a visible Y2 beside an observer's incompatible Y3 touch.

    Args:
        empty: Remove the observer's own cards in this component frame.
        accepted: Retain the contradictory original touch, or reject its
            payload.

    Returns:
        Native tracker premises and their separately supplied authority.
    """
    # This intentionally inconsistent component tests a failure gate. It does
    # not claim that a legal public history admitted the supplied Y3 evidence.
    dealt = scenario_support.arranged_authority(
        2, {0: (0, 10, 15, 20, 11), 1: (6, 1, 12, 16, 21)})
    before = jax.tree.map(lambda value: value[None], dealt)
    state = record_support.prepared_state(2)
    bank = state.clues
    bank = bank.replace(
        count=bank.count.at[0].set(1), target=bank.target.at[0, 0].set(1),
        giver=bank.giver.at[0, 0].set(0),
        touched_card_ids=bank.touched_card_ids.at[0, 0, 0].set(5),
        accepted=bank.accepted.at[0, 0, 0].set(accepted),
        touch_masks=bank.touch_masks.at[0, 0, 0, 0].set(128),
        touch_strength=bank.touch_strength.at[0, 0, 0, 0].set(1),
        touch_dependencies=bank.touch_dependencies.at[0, 0, 0, 0, 0].set(32))
    state = state.replace(clues=bank)
    if empty:
        state = state.replace(
            hand_card_ids=state.hand_card_ids.at[0, 0].set(-1))
        before = before.replace(
            player_hands=before.player_hands.at[0, 0].set(0))
    return state, before


@jax.jit
def _condition_recipient(state, before):
    """Apply a genuine rank-two clue to the declared recipient premises.

    Args:
        state: Original tracker with accepted or rejected component evidence.
        before: Corresponding physical authority before the candidate clue.

    Returns:
        Original feasibility and simplification flags, then the conditioned result.
    """
    # The candidate reuses one prepared actor context and must carry its SELF
    # prerequisite even when an empty own hand has no word to hold a failure.
    topology = Topology.standard(2)
    original = knowledge.prepare_context(
        state, before, topology, observer_ids=jnp.asarray([[0]], jnp.int32))
    clue = authority.decode_clue(
        state, before, jnp.asarray([16]), jnp.asarray([True]), topology)
    changed = conditioning.condition_prepared(
        state, before, clue, topology, original)
    return original.feasible, original.simplified, changed


@pytest.mark.jax
@pytest.mark.parametrize(
    "empty", (False, True), ids=("occupied-self", "empty-self"))
@pytest.mark.parametrize(
    "accepted", (True, False), ids=("contradictory", "rejected"))
def test_actor_conditioning_retains_self_failure_and_rejected_evidence_control(
    empty, accepted,
):
    """Require Grounded recovery only for accepted contradictory evidence.

    Args:
        empty: Whether the supplied observer has no remaining cards.
        accepted: Whether that observer retains its incompatible touch.
    """
    # The physical deal stays valid. A conflicting convention must withdraw
    # from SELF and its dependent owner even if SELF has no remaining cards.
    state, before = _contradictory_self_case(empty, accepted)
    feasible, simplified, result = _condition_recipient(state, before)
    np.testing.assert_array_equal(feasible, [[[True, True]]])
    np.testing.assert_array_equal(result.feasible, feasible)
    np.testing.assert_array_equal(simplified, [[[accepted, accepted]]])
    np.testing.assert_array_equal(result.simplified, simplified)
    if accepted:
        np.testing.assert_array_equal(result.support_masks, result.grounded_masks)
    assert result.support_masks.shape == (1, 1, 2, 5)
    assert result.supplier_readers is None
    assert result.original_supplier_readers is None
    np.testing.assert_array_equal(
        result.original_required_masks, state.ready.required_masks)
