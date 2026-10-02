# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Keep each clue group's positive facts and guarantees together at insertion."""

from types import SimpleNamespace

import jax.numpy as jnp
import pytest

from rl.conventions.h_group import clue_routes
from rl.conventions.h_group import clue_update
from rl.conventions.h_group import connection_semantics
from rl.conventions.h_group import hsm_types
from rl.conventions.h_group import promise_ledger
from rl.conventions.h_group import save_semantics
from tests.src.rl.conventions.h_group.test_good_touch_strength import _state


def _direct_play_meaning(hand_size):
    """Build complete production-shaped meanings for one immediate focus Play.

    Args:
        hand_size: Number of retained candidate coordinates per prerequisite.

    Returns:
        Focus meanings with one direct identity and no connections or Saves.
    """
    # Inactive alternatives still need every production field and candidate axis.
    lanes = (1, hsm_types.MAX_CONNECTION_LANES)
    stages = lanes + (hsm_types.MAX_PREREQUISITES,)
    plan = connection_semantics.ConnectionPlan(
        identity=jnp.zeros(lanes, jnp.int32),
        identity_mask=jnp.zeros(lanes, jnp.uint32),
        valid=jnp.zeros(lanes, jnp.bool_),
        giver_valid=jnp.zeros(lanes, jnp.bool_),
        prerequisite_count=jnp.zeros(lanes, jnp.int8),
        prerequisite_masks=jnp.zeros(stages, jnp.uint32),
        candidate_card_ids=jnp.full(stages + (hand_size,), -1, jnp.int8),
        candidate_counts=jnp.zeros(stages, jnp.int8),
        prerequisite_kinds=jnp.zeros(stages, jnp.uint8),
        prerequisite_owners=jnp.full(stages, -1, jnp.int8),
    )
    empty = jnp.zeros((1, hsm_types.NUM_IDENTITIES), jnp.bool_)
    saves = save_semantics.SaveProjection(
        valid=empty, supported=empty, protective=empty,
        five_class=empty, two_class=empty, critical_class=empty,
        five_save=empty, two_save=empty, critical_save=empty,
    )

    # R3 is a real direct Route, independently strong even with a weak touch.
    return clue_routes.FocusMeanings(empty.at[0, 2].set(True), plan, saves)


def _prepare_two_groups(state):
    """Prepare equal positive identities with different side-card guarantees.

    Args:
        state: Initialized two-player production state.

    Returns:
        Compact production insertion facts for two observer explanations.
    """
    # The first recipient card is the focus; its neighbour gets the same positive
    # identities in both groups, with a useful-copy guarantee only in group one.
    cards = state.hand_card_ids[:, 1]
    pre = SimpleNamespace(
        active=jnp.asarray([True]), action_kind=jnp.asarray([2]),
        target_player=jnp.asarray([1]), focus_card_id=cards[:, 0],
        view=SimpleNamespace(hand_card_ids=state.hand_card_ids),
    )
    touches = jnp.zeros((1, 2, cards.shape[1]), jnp.uint32)
    touches = touches.at[:, :, 0].set(4).at[:, :, 1].set(3)
    strengths = jnp.zeros_like(touches, dtype=jnp.bool_).at[0, 1, 1].set(True)
    projection = SimpleNamespace(
        recipient_masks=touches[:, 0], touch_identity_masks=touches,
        touch_requires_useful_copy=strengths,
        identity_filters=jnp.full((1, 2), 4, jnp.uint32),
    )
    return clue_update.prepare_insertion(
        pre, _direct_play_meaning(cards.shape[1]), projection
    )


@pytest.mark.jax
def test_group_insertion_preserves_positive_masks_and_observer_strengths():
    """Carry group strengths through real insertion without weakening Routes."""
    # Both groups pass through preparation and the actual Route insertion path.
    state = _state()
    insertion = _prepare_two_groups(state)
    for group, membership in ((0, 1), (1, 2)):
        state = clue_update.apply_following_clue(
            state, insertion, jnp.asarray([True]),
            jnp.asarray([membership], jnp.uint32), jnp.asarray([group]),
            jnp.asarray([0], jnp.int16),
        )

    # Equal focus facts merge; equal side identities with unequal guarantees do not.
    focus, side = map(int, state.hand_card_ids[0, 1, :2])
    occupied = state.good_touch_variant_bits[0] != 0
    assert state.good_touch_card_id[0, occupied].tolist() == [focus, side, side]
    assert state.good_touch_identity_mask[0, occupied].tolist() == [4, 3, 3]
    assert state.good_touch_variant_bits[0, occupied].tolist() == [3, 1, 2]
    assert state.good_touch_evidence_kind[0, occupied].tolist() == [
        int(hsm_types.EvidenceKind.WEAK_POSITIVE),
        int(hsm_types.EvidenceKind.WEAK_POSITIVE),
        int(hsm_types.EvidenceKind.STRONG_POSITIVE),
    ]
    assert not bool(state.capacity_overflow[0])

    # Projection preserves positive facts in both observers while the direct
    # focus Route independently supplies its original strong Play commitment.
    projected = promise_ledger.derive_promises(promise_ledger.build_ledger(state, 2))
    expected_masks = [[4, 3], [4, 3]]
    assert projected.local_masks[0, :, 1, :2].tolist() == expected_masks
    assert projected.promised[0, :, 1, :2].tolist() == [[True, False], [True, True]]
    good_touch = int(hsm_types.CardNoteKind.GOOD_TOUCH)
    assert projected.reason_masks[0, :, 1, :2, good_touch].tolist() == expected_masks
    play = int(hsm_types.CardNoteKind.PLAY)
    assert projected.reason_masks[0, :, 1, :2, play].tolist() == [[4, 0], [4, 0]]
    assert projected.play_ready_masks[0, :, 1, :2].tolist() == [[4, 0], [4, 0]]
