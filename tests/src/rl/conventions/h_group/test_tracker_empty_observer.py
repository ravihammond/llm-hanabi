"""Simplify contradictory retained evidence when its observer has no cards."""

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rl.conventions.h_group import card_rules, knowledge
from rl.conventions.h_group.game_topology import Topology
from tests.src.rl.conventions.h_group import record_support, scenario_support


_PREPARE_CONTEXT = jax.jit(partial(knowledge.prepare_context, topology=Topology.standard(2)))


def _original_empty_observer_boundary(touch_word=128, accepted=True, first_identity=6):
    """Supply the archived empty hand beside one declared observer touch.

    Args:
        touch_word: Original contradictory Y3, or matching Y2 for the live contrast.
        accepted: Whether Alice retains this original nonempty touch payload.
        first_identity: Visible Bob5 identity for the current component control.

    Returns:
        Declared tracker input and its deliberately emptied physical authority.
    """
    # Start with the source's valid deal, then reproduce its explicitly invalid
    # upstream edit: Alice has no originals, while Bob still physically has Y2.
    dealt = scenario_support.arranged_authority(
        2, {0: (0, 10, 15, 20, 11), 1: (first_identity, 1, 12, 16, 21)})
    authority = jax.tree.map(lambda value: value[None], dealt)
    authority = authority.replace(
        player_hands=authority.player_hands.at[0, 0].set(0))
    state = record_support.prepared_state(2)
    bank = state.clues

    # By default Alice's retained positive fact names Bob5 as Y3. No focus,
    # supplier route or projected ReadyFacts are invented to make it agree.
    # Even weak evidence cannot explain a different actually visible identity.
    bank = bank.replace(
        count=bank.count.at[0].set(1), giver=bank.giver.at[0, 0].set(0),
        target=bank.target.at[0, 0].set(1),
        touched_card_ids=bank.touched_card_ids.at[0, 0, 0].set(5),
        accepted=bank.accepted.at[0, 0, 0].set(accepted),
        touch_masks=bank.touch_masks.at[0, 0, 0, 0].set(touch_word),
        touch_strength=bank.touch_strength.at[0, 0, 0, 0].set(1),
        touch_dependencies=bank.touch_dependencies.at[0, 0, 0, 0, 0].set(1 << 5))
    return state.replace(hand_card_ids=state.hand_card_ids.at[0, 0].set(-1),
                         clues=bank), authority


@pytest.mark.jax
def test_empty_observers_visible_contradiction_simplifies_dependent_owners():
    """Keep the empty observer and dependent owner usable without false claims."""
    # Source prompt_observer_inference53 deliberately clears Alice's hand while
    # retaining her Y3 touch on Bob's visible Y2. This is invalid upstream
    # component evidence, rather than a feasible deal or an admission history.
    state, authority = _original_empty_observer_boundary()
    original = [np.asarray(leaf).copy() for leaf in jax.tree.leaves(state)]
    assert state.hand_card_ids[0, 0].tolist() == [-1] * 5
    assert not bool(authority.player_hands[0, 0].any())
    assert state.hand_card_ids[0, 1].tolist() == [5, 6, 7, 8, 9]
    assert int(jnp.argmax(authority.player_hands[0, 1, 0])) == 6
    assert int(state.clues.touched_card_ids[0, 0, 0]) == 5
    assert int(state.clues.touch_masks[0, 0, 0, 0]) == 128
    assert int(state.clues.touch_strength[0, 0, 0, 0]) == 1
    assert bool(state.clues.accepted[0, 0, 0])

    # The physical empty matching has no occupied Alice card on which to store
    # an empty domain. The visible contradiction must still simplify its scope.
    topology = Topology.standard(2)
    context = knowledge.prepare_context(
        state, authority, topology, observer_ids=jnp.zeros((1, 1), jnp.int32))
    assert bool(context.physical.feasible.all())
    assert int(context.base.raw[0, 0, 5]) == 128
    assert int(context.inputs.ground[0, 0, 0, 5]) == 64
    assert not bool(context.inputs.hidden[0, 0, 0].any())
    assert context.feasible.tolist() == [[[True, True]]]
    assert context.simplified.tolist() == [[[True, True]]]

    # Bob's concealed owner frame cannot borrow an explanation from Alice's
    # simplified SELF frame and turn the contradictory Y3 into useful evidence.
    result = knowledge.project_ready(context, state.clues, topology)
    assert result.unresolved.tolist() == [False]
    np.testing.assert_array_equal(result.ready.support_masks,
                                  result.ready.grounded_masks)
    assert result.ready.good_touch_masks[0, 0, 1].tolist() == [0] * 5
    assert result.ready.role_masks[0, 0, 1].tolist() == [[0] * 6] * 5
    assert result.ready.ready_masks[0, 0, 1].tolist() == [[0] * 3] * 5
    assert int(result.ready.required_masks[0, 0, 1]) == 0
    for before, after in zip(original, jax.tree.leaves(state), strict=True):
        np.testing.assert_array_equal(before, after)


@pytest.mark.jax
@pytest.mark.parametrize(
    ("touch_word", "accepted", "expected_good"),
    ((64, True, 64), (128, False, 0)),
    ids=("matching-accepted", "contradictory-rejected"),
)
def test_empty_observer_keeps_matching_or_rejected_evidence_feasible(
        touch_word, accepted, expected_good):
    """Keep empty-hand success when no accepted visible contradiction exists.

    Args:
        touch_word: Matching Y2 or the original contradictory Y3 payload.
        accepted: Whether this observer accepted that original payload.
        expected_good: Useful Y2 from the matching record, or no positive fact.
    """
    # An empty hand alone is valid. The matching accepted record must still
    # identify Bob's useful Y2; rejected Y3 must leave his hidden domain broad.
    state, authority = _original_empty_observer_boundary(touch_word, accepted)
    assert state.hand_card_ids[0, 0].tolist() == [-1] * 5
    assert int(state.clues.touch_masks[0, 0, 0, 0]) == touch_word
    assert bool(state.clues.accepted[0, 0, 0]) is accepted
    topology = Topology.standard(2)
    context = knowledge.prepare_context(
        state, authority, topology, observer_ids=jnp.zeros((1, 1), jnp.int32))
    assert bool(context.physical.feasible.all())
    assert context.base.retained.tolist() == [[accepted]]
    assert context.feasible.tolist() == [[[True, True]]]
    assert int(context.support[0, 0, 0, 5]) == 64
    expected_support = 64 if accepted else (1 << 25) - 1
    assert int(context.support[0, 0, 1, 5]) == expected_support

    # Knowledge preparation and publication must preserve the successful
    # semantic fact while keeping named roles separate from a touch-only record.
    result = knowledge.project_ready(context, state.clues, topology)
    assert result.unresolved.tolist() == [False]
    assert int(result.ready.support_masks[0, 0, 1, 0]) == expected_support
    assert int(result.ready.good_touch_masks[0, 0, 1, 0]) == expected_good
    assert result.ready.role_masks[0, 0, 1].tolist() == [[0] * 6] * 5
    assert result.ready.ready_masks[0, 0, 1].tolist() == [[0] * 3] * 5
    np.testing.assert_array_equal(result.ready.grounded_masks,
                                  context.physical.grounded_masks)


@pytest.mark.jax
@pytest.mark.parametrize(
    "status, follows, unresolved",
    (("contradictory", True, False), ("incomplete", False, True),
     ("certified", True, False)),
)
def test_empty_self_simplifies_contradictions_without_hiding_operational_status(
        status, follows, unresolved):
    """Keep all three original empty-SELF prerequisite controls explicit.

    Args:
        status: Contradictory conventions, operational failure or certified case.
        follows: Independently expected permission to play Bob's known Red1.
        unresolved: Expected current explicit calculation status.
    """
    # Source program_queries72 supplies these three premise statuses. This
    # component retains the empty SELF hand and gives Bob independent native
    # R1 evidence, so a blanket rejection cannot satisfy the certified control.
    word = 2 if status == "contradictory" else 1
    state, authority = _original_empty_observer_boundary(word, first_identity=0)
    bank = state.clues
    bank = bank.replace(
        accepted=bank.accepted.at[0, 1, 0].set(True),
        touch_masks=bank.touch_masks.at[0, 1, 0, 0].set(1),
        touch_strength=bank.touch_strength.at[0, 1, 0, 0].set(1),
        touch_dependencies=bank.touch_dependencies.at[0, 1, 0, 0, 0].set(1 << 5))
    state = state.replace(clues=bank)
    context = _PREPARE_CONTEXT(state, authority)
    projected = knowledge.project_ready(context, bank, Topology.standard(2))
    assert state.hand_card_ids[0, 0].tolist() == [-1] * 5
    assert not bool(authority.player_hands[0, 0].any())
    assert bool(context.physical.feasible.all())
    assert bool(context.feasible[0, 0, 0])
    assert projected.ready.simplified[0, 0].tolist() == [status == "contradictory"] * 2
    assert projected.unresolved.tolist() == [False]

    # Empty support is not a storage location for incompleteness. Keep its
    # explicit flag through the real permission consumer even with known R1.
    incomplete = projected.unresolved | jnp.asarray((status == "incomplete",))
    current = state.replace(ready=projected.ready, unresolved=incomplete)
    authority = authority.replace(cur_player_idx=jnp.asarray(
        ((0, 1),), authority.cur_player_idx.dtype))
    answer = card_rules.classify_plays(
        current, authority, jnp.asarray(((5,),), jnp.int32),
        jnp.asarray(((True,),)), Topology.standard(2))
    assert int(current.ready.support_masks[0, 1, 1, 0]) == 1
    assert answer.follows.tolist() == [[follows]]
    assert answer.violations.tolist() == [[False]]
    assert answer.unresolved.tolist() == [[unresolved]]
    assert answer.capacity_overflow.tolist() == [[False]]
