# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Keep learned candidate relationships after their response role expires."""

import jax
import jax.numpy as jnp
import pytest

from rl.conventions import h_group
from rl.conventions.h_group import candidate_storage
from rl.conventions.h_group import game_topology
from rl.conventions.h_group import hsm_types
from rl.conventions.h_group import trash_semantics
from tests.src.rl.conventions.h_group import finesse_connection_test_support
from tests.src.rl.conventions.h_group import semantic_test_fixtures


def _conditional_supplier_boundary(*, competing_focus=False, established=True):
    """Arrange two hidden Prompt candidates and a visible independent R2.

    Args:
        competing_focus: Whether an independent focus alternative also survives.
        established: Whether the original supplier relation was established.

    Returns:
        Machine, authority, and state before Bob plays the independent copy.
    """
    # Alice's original candidates are G2 and R2, but she knows only their rank.
    # Bob's separate R2 can finish the stack prerequisite without identifying
    # which of Alice's cards supplied the original clue's R2 explanation.
    hands = {0: (11, 1, 12, 17, 22), 1: (1, 2, 6, 16, 21)}
    if competing_focus:
        hands = {0: (11, 1, 2, 17, 22), 1: (1, 7, 6, 16, 21)}
    authority = semantic_test_fixtures.authority_boundary(
        2, hands, fireworks=(1, 0, 1, 0, 0)
    )
    authority = finesse_connection_test_support.complete_deck(authority, hands)
    knowledge = jax.nn.one_hot(jnp.asarray(tuple(hands.values())), 25)
    pair = (jnp.arange(25) == 1) | (jnp.arange(25) == 11)
    knowledge = knowledge.at[0, :2].set(pair.astype(jnp.float32))
    if competing_focus:
        knowledge = knowledge.at[0, 2].set(
            ((jnp.arange(25) == 2) | (jnp.arange(25) == 7)).astype(jnp.float32)
        )
    authority = authority.replace(
        card_knowledge=knowledge[None],
        cur_player_idx=jnp.asarray([[False, True]]),
    )
    machine = h_group.HSM(game_topology.Topology.standard(2))
    state = machine.initialize(authority)

    # One complete route says that an original candidate supplies R2 for R3.
    # Both observers retain the same disjunction, using Stable Card IDs.
    state = candidate_storage.update(state,
        route_variant_bits=state.route_variant_bits.at[0, 0].set(3),
        route_group_id=state.route_group_id.at[0, 0].set(0),
        route_focus_card_id=state.route_focus_card_id.at[0, 0].set(2 if competing_focus else 6),
        route_identity_mask=state.route_identity_mask.at[0, 0].set(1 << 2),
        route_final_kind=state.route_final_kind.at[0, 0].set(hsm_types.RouteKind.PLAY),
        route_prerequisite_count=state.route_prerequisite_count.at[0, 0].set(1),
        route_prerequisite_identity_masks=(
            state.route_prerequisite_identity_masks.at[0, 0, 0].set(1 << 1)
        ),
        route_prerequisite_kinds=(
            state.route_prerequisite_kinds.at[0, 0, 0].set(
                hsm_types.RouteKind.PROMPT if established
                else hsm_types.RouteKind.CONDITIONAL_FINESSE
            )
        ),
        route_prerequisite_owners=state.route_prerequisite_owners.at[0, 0, 0].set(0),
        route_candidate_counts=state.route_candidate_counts.at[0, 0, 0].set(2),
        route_candidate_card_ids=state.route_candidate_card_ids.at[0, 0, 0, :2].set(
            jnp.asarray([0, 1], dtype=jnp.int8)
        ),
    )
    if competing_focus:
        state = _add_focus_alternative(state)
    return machine, authority, state


def _add_focus_alternative(state):
    """Keep an independent Y3 alternative in the original focus's clue group.

    Args:
        state: State whose first Route is the conditional R3 interpretation.

    Returns:
        State retaining the alternative that requires no R2 supplier.
    """
    # Selecting Y3 must leave Alice's candidate identities unrestricted.
    return state.replace(
        route_variant_bits=state.route_variant_bits.at[0, 1].set(3),
        route_group_id=state.route_group_id.at[0, 1].set(0),
        route_focus_card_id=state.route_focus_card_id.at[0, 1].set(2),
        route_identity_mask=state.route_identity_mask.at[0, 1].set(1 << 7),
        route_final_kind=state.route_final_kind.at[0, 1].set(hsm_types.RouteKind.PLAY),
    )


@pytest.mark.jax
@pytest.mark.parametrize("explanation", ["established", "hypothesis", "competing"])
def test_expired_prompt_retains_its_original_conditional_identity(explanation):
    """Keep established supplier knowledge conditional on its complete meaning.

    Args:
        explanation: Established Prompt, unestablished hypothesis, or competing focus.
    """
    # Bob plays a different copy. Alice's retained candidates must remain a
    # conditional identity relationship after their response role has ended.
    machine, authority, state = _conditional_supplier_boundary(
        competing_focus=explanation == "competing",
        established=explanation != "hypothesis",
    )
    after, update = semantic_test_fixtures.selected_turn(
        state, authority, 5, num_players=2
    )
    assert update.capacity_overflow.tolist() == [False]
    assert int(jnp.sum(after.fireworks[0, 0])) == 2

    # A later literal clue identifies the first original candidate as G2.
    # Only the retained disjunction can now identify the other card as R2:
    # two physical G2 copies remain compatible with the literal clue alone.
    after = after.replace(
        card_knowledge=after.card_knowledge.at[0, 0, 0].set(
            jax.nn.one_hot(11, 25)
        )
    )
    views, _ = semantic_test_fixtures.project_views(
        update.next_state, after, jnp.asarray([[1]]), machine.topology,
        all_outer=True, variant_limit=2,
    )
    assert not bool(jnp.any(views.capacity_overflow))
    assert bool(views.variant_active[0, 0])
    notes = views.card_notes.masks[0, 0, 0]
    assert int(notes[1, int(hsm_types.CardNoteKind.GROUNDED)]) == (1 << 1) | (1 << 11)
    expected = (1 << 1) if explanation == "established" else (1 << 1) | (1 << 11)
    assert int(views.semantic_identity_masks[0, 0, 0, 1]) == expected
    assert bool(trash_semantics.known_trash_for_subject(views)[0, 0, 1]) == (
        explanation == "established"
    )
    assert notes[:2, int(hsm_types.CardNoteKind.PROMPT)].tolist() == [0, 0]
    assert views.card_notes.ready_masks[0, 0, 0, :2, 1].tolist() == [0, 0]


@pytest.mark.jax
def test_revealed_original_supplier_conditions_its_original_identity_relation():
    """Condition the original relation without assigning its role to a draw."""
    # This time Alice plays the original R2 candidate herself. Its public
    # identity conditions the original alternatives; the surviving G2 is not R2.
    machine, authority, state = _conditional_supplier_boundary()
    authority = authority.replace(cur_player_idx=jnp.asarray([[True, False]]))
    after, update = semantic_test_fixtures.selected_turn(
        state, authority, 6, num_players=2
    )
    assert update.capacity_overflow.tolist() == [False]
    assert 1 not in update.next_state.hand_card_ids[0, 0].tolist()
    drawn = int(update.next_state.hand_card_ids[0, 0, -1])
    assert drawn not in update.next_state.route_candidate_card_ids[0, 0].reshape(-1).tolist()
    after = after.replace(
        card_knowledge=after.card_knowledge.at[0, 0, 0].set(jax.nn.one_hot(11, 25))
    )

    # The live R3 conclusion survives with no residual Prompt for Alice's
    # surviving card or the replacement draw's new Stable Card ID.
    views, _ = semantic_test_fixtures.project_views(
        update.next_state, after, jnp.asarray([[0]]), machine.topology,
        all_outer=True, variant_limit=2,
    )
    assert not bool(jnp.any(views.capacity_overflow))
    assert bool(views.variant_active[0, 0])
    notes = views.card_notes.masks[0, 0]
    assert int(notes[1, 1, int(hsm_types.CardNoteKind.PLAY)]) == 1 << 2
    assert notes[0, :, int(hsm_types.CardNoteKind.PROMPT)].tolist() == [0] * 5
    assert int(views.semantic_identity_masks[0, 0, 0, 0]) == 1 << 11
