# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Check literal Trash knowledge and retirement of obsolete useful meanings.

Create a board where red one is already played. Verify both the discard decision
for an exactly known red one and the Trash note for an otherwise unclued card
that could still be red one.
"""

import jax
import jax.numpy as jnp
import pytest

from rl.conventions import h_group
from rl.conventions.h_group import authority as authority_lib
from rl.conventions.h_group import game_topology
from rl.conventions.h_group import hsm_types
from rl.conventions.h_group import semantic_model
from tests.src.rl.conventions.h_group.finesse_connection_test_support import (
    complete_deck,
)
from tests.src.rl.conventions.h_group import (
    semantic_test_fixtures as semantic_cases,
)

_profile_actions = jax.jit(
    semantic_model.evaluate_actions_profiled, static_argnames=("topology",)
)


def _promised_ones_boundary():
    """Arrange two useful promises and an unpromised duplicate about to play.

    Returns:
        HSM, authority, and stored promises for Bob's R1 and Cathy's Y1.
    """
    # Alice can physically play R1 before Bob uses his independent R1 promise.
    hands = {
        0: (0, 6, 11, 16, 21),
        1: (0, 7, 12, 17, 22),
        2: (5, 8, 13, 18, 23),
    }
    authority = semantic_cases.authority_boundary(
        3, hands, fireworks=(0, 0, 0, 0, 0)
    )
    authority = complete_deck(authority, hands)
    owners = jnp.asarray([1, 2])
    identities = jnp.asarray([0, 5])
    authority = authority.replace(
        card_knowledge=authority.card_knowledge.at[0, owners, 0].set(
            jax.nn.one_hot(identities, 25)
        ),
        ranks_revealed=authority.ranks_revealed.at[0, owners, 0, 0].set(1),
    )
    machine = h_group.HSM(game_topology.Topology.standard(3))
    state = machine.initialize(authority)

    # Keep both promises independent and shared by every observer.
    card_ids = state.hand_card_ids[0, owners, 0]
    masks = jnp.asarray([1, 32], dtype=jnp.uint32)
    state = state.replace(
        route_variant_bits=state.route_variant_bits.at[0, :2].set(7),
        route_group_id=state.route_group_id.at[0, :2].set(jnp.arange(2, dtype=jnp.int8)),
        route_focus_card_id=state.route_focus_card_id.at[0, :2].set(card_ids),
        route_identity_mask=state.route_identity_mask.at[0, :2].set(masks),
        route_final_kind=state.route_final_kind.at[0, :2].set(
            int(hsm_types.RouteKind.PLAY)
        ),
        good_touch_card_id=state.good_touch_card_id.at[0, :2].set(card_ids),
        good_touch_identity_mask=state.good_touch_identity_mask.at[0, :2].set(masks),
        good_touch_variant_bits=state.good_touch_variant_bits.at[0, :2].set(7),
    )
    return machine, authority, state


@pytest.mark.jax
def test_played_identity_retires_roles_and_preserves_identity():
    """Retire a publicly useless promise without losing literal Trash knowledge."""
    # Play the unpromised duplicate through a real transition, keeping both
    # promised cards in their original owners' hands.
    machine, authority, state = _promised_ones_boundary()
    red_card = state.hand_card_ids[0, 1, 0]
    yellow_card = state.hand_card_ids[0, 2, 0]
    after, update = semantic_cases.selected_turn(
        state, authority, 5, num_players=3
    )
    assert int(jnp.sum(after.fireworks[0, 0])) == 1
    assert update.capacity_overflow.tolist() == [False]
    result = _profile_actions(
        update.next_state, after, jnp.asarray([[0]]),
        jnp.asarray([[True]]), machine.topology,
    )
    assert result.result.follows.tolist() == [[True]]
    assert result.result.capacity_overflow.tolist() == [[False]]

    # Bob retains the true identity and its Trash consequence; only the
    # obsolete positive roles expire.
    red = result.evidence.card_note_masks[0, 1, 0]
    yellow = result.evidence.card_note_masks[0, 2, 0]
    assert int(red[int(hsm_types.CardNoteKind.GROUNDED)]) == 1
    assert int(red[int(hsm_types.CardNoteKind.TRASH)]) == 1
    for kind in (hsm_types.CardNoteKind.PLAY, hsm_types.CardNoteKind.GOOD_TOUCH):
        assert int(red[int(kind)]) == 0
        assert int(yellow[int(kind)]) == 32
    next_state = update.next_state
    retired_route = next_state.route_focus_card_id == red_card
    assert next_state.route_identity_mask[retired_route].tolist() == [1]
    assert bool(jnp.all(
        (next_state.route_final_kind[retired_route]
         & hsm_types.ROUTE_IDENTITY_ONLY_FLAG) != 0
    ))
    retired = next_state.good_touch_card_id == red_card
    assert next_state.good_touch_identity_mask[retired].tolist() == [1]
    assert next_state.good_touch_evidence_kind[retired].tolist() == [
        int(hsm_types.EvidenceKind.IDENTITY_ONLY)
    ]

    # Cathy's independent useful promise remains stored for every observer.
    route = next_state.route_focus_card_id == yellow_card
    promise = next_state.good_touch_card_id == yellow_card
    assert next_state.route_identity_mask[route].tolist() == [32]
    assert next_state.route_variant_bits[route].tolist() == [7]
    assert next_state.good_touch_identity_mask[promise].tolist() == [32]
    assert next_state.good_touch_variant_bits[promise].tolist() == [7]


@pytest.mark.jax
def test_learned_identity_remains_discardable_after_another_copy_is_played():
    """Keep a learned R1 after public progress makes its useful role expire."""
    # Bob's literal rank knowledge still permits R2; only the accepted Good
    # Touch evidence identifies R1 before Alice plays another physical copy.
    machine, authority, state = _promised_ones_boundary()
    knowledge = jnp.zeros((25,), jnp.float32).at[:2].set(1)
    authority = authority.replace(
        card_knowledge=authority.card_knowledge.at[0, 1, 0].set(knowledge),
        ranks_revealed=authority.ranks_revealed.at[0, 1, 0].set(0),
    )
    state = state.replace(
        route_variant_bits=state.route_variant_bits.at[0, 0].set(0),
        variant_guard_masks=state.variant_guard_masks.at[0, 1, 0].set(3),
    )
    after, update = semantic_cases.selected_turn(state, authority, 5, num_players=3)
    result = _profile_actions(
        update.next_state, after, jnp.asarray([[0]]),
        jnp.asarray([[True]]), machine.topology,
    )

    # Retained identity knowledge authorizes Bob's discard although Grounded
    # still contains a live card. Expired usefulness supplies no positive role.
    assert result.result.capacity_overflow.tolist() == [[False]]
    assert bool(result.evidence.known_trash_by_card[0, 1, 0])
    assert result.result.follows.tolist() == [[True]]
    notes = result.evidence.card_note_masks[0, 1, 0]
    assert int(notes[int(hsm_types.CardNoteKind.GROUNDED)]) == 3
    assert int(notes[int(hsm_types.CardNoteKind.TRASH)]) == 1
    assert int(notes[int(hsm_types.CardNoteKind.GOOD_TOUCH)]) == 0
    assert int(notes[int(hsm_types.CardNoteKind.PLAY)]) == 0
    assert not bool(jnp.any(result.evidence.ready_masks[0, 1, 0]))


@pytest.mark.jax
def test_owner_known_dead_card_is_trash_and_may_be_discarded() -> None:
    """Check that an exactly known played identity may be discarded.

    Give the actor exact red-one knowledge while red one is already on the
    fireworks. Evaluate its first-card discard and require a following result
    with no violation.
    """

    # Make the played identity exactly known and inspect its Trash classification and
    # discard permission.
    authority = semantic_cases.boundary(
        (24, 23, 22, 21, 19), fireworks=(1, 0, 0, 0, 0)
    )
    known_red_one = jnp.zeros((25,), dtype=jnp.float32).at[0].set(1)
    authority = authority.replace(
        card_knowledge=authority.card_knowledge.at[0, 0, 0].set(known_red_one)
    )
    machine = h_group.HSM(game_topology.Topology.standard(2))

    result = machine.evaluate_actions(
        machine.initialize(authority),
        authority,
        jnp.asarray([[0]], dtype=jnp.int32),
        jnp.asarray([[True]]),
    )

    assert result.follows.tolist() == [[True]]
    assert result.violations.tolist() == [[False]]


@pytest.mark.jax
def test_unclued_card_projects_current_known_useless_identities() -> None:
    """Check that literal Grounded and Trash notes retain a played identity.

    Project a reset observer view on a board with red one already played. Read
    the actor's first-card notes and require red one in both the Grounded
    possibilities and the Trash mask.
    """

    # Project the unclued card and inspect its literal Grounded and already-played Trash
    # identities.
    authority = semantic_cases.boundary(
        (24, 23, 22, 21, 19), fireworks=(1, 0, 0, 0, 0)
    )
    topology = game_topology.Topology.standard(2)
    machine = h_group.HSM(topology)
    views, _ = authority_lib.project_safe_actions(
        machine.initialize(authority),
        authority,
        jnp.asarray([[0]], dtype=jnp.int32),
        topology,
        variant_limit=2,
    )
    notes = views.card_notes.masks[0, 0, 0, 0]

    assert int(notes[int(hsm_types.CardNoteKind.GROUNDED)]) & 1
    assert int(notes[int(hsm_types.CardNoteKind.TRASH)]) & 1
