# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Preserve complete clue explanations when an optional prompt is answered."""

import jax.numpy as jnp
import pytest

from rl.conventions.h_group import hsm_types
from tests.src.rl.conventions.h_group import finesse_connection_test_support
from tests.src.rl.conventions.h_group import semantic_test_fixtures
from tests.src.rl.conventions.h_group import test_finesse_resolution


def _prompt_boundary(response_kind, *, older_green=False):
    """Give both clues their original shared, previously touched R2 supplier.

    Args:
        response_kind: Independent response role supplied by the older clue.
        older_green: Whether the older clue's actual focus is green.

    Returns:
        Machine, authority, and state with a prompted newer red explanation.
    """
    # Reuse the correlated two-clue example, with the supplier already touched.
    machine, authority, state = (
        test_finesse_resolution._independent_connection_boundary(
            response_kind, older_green=older_green
        )
    )
    authority = semantic_test_fixtures.after_clue(
        authority, next_player=0, target=0, rank=1
    )
    state = state.replace(
        route_prerequisite_kinds=state.route_prerequisite_kinds.at[0, 0, 0].set(
            int(hsm_types.RouteKind.PROMPT)
        )
    )
    return machine, authority, state


def _cathy_notes(machine, state, authority):
    """Read Cathy's complete owner interpretation from the production projection.

    Args:
        machine: Convention machine with the original five-player topology.
        state: Current convention state after the real public transition.
        authority: Matching public game boundary.

    Returns:
        Cathy's projected card-note masks.
    """
    # Keep both the observer's and the modeled owner's hidden hands private.
    views, _ = semantic_test_fixtures.project_views(
        state, authority, jnp.asarray([[0]]), machine.topology, all_outer=True,
        variant_limit=state.variant_outer.shape[1],
    )
    assert not bool(jnp.any(views.capacity_overflow))
    return semantic_test_fixtures.observer_card_notes(views, 2)[0]


@pytest.mark.jax
def test_later_clue_preserves_a_prompts_cross_group_correlation():
    """Use the observed prompt after a later clue removes its other explanation."""
    # Either clue can request R2, but their W3/G4 pairing cannot explain its play.
    machine, authority, state = _prompt_boundary(
        hsm_types.RouteKind.PROMPT, older_green=True
    )
    after, response = semantic_test_fixtures.selected_turn(
        state, authority, 7, num_players=5
    )
    notes = _cathy_notes(machine, response.next_state, after)
    assert int(notes[2, 2, hsm_types.CardNoteKind.PLAY]) == 4 | (1 << 17)
    assert int(notes[2, 0, hsm_types.CardNoteKind.PLAY]) == 8 | (1 << 13)

    # The next real clue identifies G4, leaving the earlier R3 prompt as evidence.
    revealed, clue = semantic_test_fixtures.selected_turn(
        response.next_state, after, 10, num_players=5
    )
    notes = _cathy_notes(machine, clue.next_state, revealed)
    assert int(notes[2, 0, hsm_types.CardNoteKind.PLAY]) == 1 << 13
    assert int(notes[2, 2, hsm_types.CardNoteKind.PLAY]) == 4


@pytest.mark.jax
@pytest.mark.parametrize("explanation", ["literal", "good-touch", "older-play"])
def test_independent_play_knowledge_preserves_prompt_alternatives(explanation):
    """Keep both focus identities when another fact independently permits R2.

    Args:
        explanation: Independent literal, useful-touch, or established Play fact.
    """
    # The older Play is present only when it is the explanation being tested.
    machine, authority, state = _prompt_boundary(hsm_types.RouteKind.PLAY)
    if explanation != "older-play":
        state = state.replace(
            route_variant_bits=state.route_variant_bits.at[0, 2:4].set(0)
        )
    if explanation == "literal":
        authority = authority.replace(
            card_knowledge=authority.card_knowledge.at[0, 0, 3].set(
                (jnp.arange(25) == 1).astype(jnp.float32)
            )
        )
    elif explanation == "good-touch":
        state = state.replace(
            good_touch_card_id=state.good_touch_card_id.at[0, 1].set(3),
            good_touch_identity_mask=state.good_touch_identity_mask.at[0, 1].set(2),
            good_touch_variant_bits=state.good_touch_variant_bits.at[0, 1].set(31),
        )
    notes = _cathy_notes(machine, state, authority)
    assert int(notes[2, 2, hsm_types.CardNoteKind.PLAY]) == 4 | (1 << 17)

    # A real successful R2 play cannot choose between these complete explanations.
    after, response = semantic_test_fixtures.selected_turn(
        state, authority, 7, num_players=5
    )
    assert response.follows.tolist() == [True]
    notes = _cathy_notes(machine, response.next_state, after)
    assert int(notes[2, 2, hsm_types.CardNoteKind.PLAY]) == 4 | (1 << 17)


@pytest.mark.jax
@pytest.mark.parametrize("successful", [False, True], ids=["failed", "unrelated"])
def test_another_card_play_cannot_demonstrate_the_prompt(successful):
    """Retain the prompt alternatives when a different stable card is played.

    Args:
        successful: Whether the unrelated play is a known R2 instead of a bad R5.
    """
    # The original prompted R2 remains ID 3 even if another card shares its face.
    machine, authority, state = _prompt_boundary(
        hsm_types.RouteKind.PROMPT, older_green=True
    )
    if successful:
        authority = authority.replace(
            player_hands=authority.player_hands.at[0, 0, 0].set(
                semantic_test_fixtures.card(1)
            ),
            card_knowledge=authority.card_knowledge.at[0, 0, 0].set(
                (jnp.arange(25) == 1).astype(jnp.float32)
            ),
        )
        identities = jnp.argmax(authority.player_hands[0].reshape(5, 4, 25), -1)
        authority = finesse_connection_test_support.complete_deck(
            authority, dict(enumerate(identities.tolist()))
        )

    # The real engine removes ID 0 and draws a new card; neither answered ID 3.
    after, response = semantic_test_fixtures.selected_turn(
        state, authority, 4, num_players=5
    )
    assert int(after.fireworks[0, 0].sum()) == (2 if successful else 1)
    notes = _cathy_notes(machine, response.next_state, after)
    assert int(notes[2, 2, hsm_types.CardNoteKind.PLAY]) == 4 | (1 << 17)
    assert int(response.next_state.hand_card_ids[0, 0, 2]) == 3
    assert int(response.next_state.hand_card_ids[0, 0, 3]) not in (0, 3)


@pytest.mark.jax
def test_prompt_correlation_overflow_preserves_original_alternatives():
    """Report overflow without keeping only the prompt explanations that fit."""
    # Fill every observer slot so a complete response partition cannot be stored.
    machine, authority, state = _prompt_boundary(
        hsm_types.RouteKind.PROMPT, older_green=True
    )
    outer = jnp.full_like(state.variant_outer, 2).at[0, :5].set(
        jnp.arange(5, dtype=jnp.int8)
    )
    state = state.replace(
        variant_outer=outer,
        variant_guard_masks=jnp.broadcast_to(
            state.variant_guard_masks[:, 2:3], state.variant_guard_masks.shape
        ),
        route_variant_bits=state.route_variant_bits.at[0, :4].set(jnp.uint32(0xFFFFFFFF)),
        good_touch_variant_bits=state.good_touch_variant_bits.at[0, 0].set(
            jnp.uint32(0xFFFFFFFF)
        ),
    )

    # The public play occurs, but an incomplete private deduction is discarded.
    after, response = semantic_test_fixtures.selected_turn(
        state, authority, 7, num_players=5
    )
    assert response.capacity_overflow.tolist() == [True]
    assert response.next_state.capacity_overflow.tolist() == [True]
    views, _ = semantic_test_fixtures.project_views(
        response.next_state, after, jnp.asarray([[0]]), machine.topology,
        all_outer=True, variant_limit=32,
    )
    notes, _ = semantic_test_fixtures.observer_card_notes(views, 2)
    assert int(notes[2, 2, hsm_types.CardNoteKind.PLAY]) == 4 | (1 << 17)
