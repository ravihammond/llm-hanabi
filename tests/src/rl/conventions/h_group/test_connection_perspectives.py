# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Keep tentative connections relative to their recipient and supplier."""

import jax.numpy as jnp
import pytest

from rl.conventions.h_group import candidate_storage
from rl.conventions.h_group import game_topology
from rl.conventions.h_group import hsm_types
from rl.conventions.h_group import semantic_model
from tests.src.rl.conventions.h_group import finesse_connection_test_support
from tests.src.rl.conventions.h_group import semantic_test_fixtures


def _connection_boundary(color_shift, seat_shift):
    """Arrange the same unresolved clue with different colors and seats.

    Args:
        color_shift: Cyclic color offset applied while constructing the hands.
        seat_shift: Cyclic seat offset preserving the original response order.

    Returns:
        Machine, authority, convention state, supplier seat, and recipient seat.
    """
    # Start with a playable two connecting one possible three; the other three
    # is already playable. Rotations preserve card counts and response order.
    original = (
        (4, 6, 21, 1), (7, 13, 23, 18), (3, 2, 17, 16),
        (8, 14, 24, 19), (9, 12, 22, 5),
    )
    hands = {
        (seat + seat_shift) % 5: tuple(
            ((identity // 5 + color_shift) % 5) * 5 + identity % 5
            for identity in cards
        )
        for seat, cards in enumerate(original)
    }
    heights = (1, 0, 2, 2, 0)
    fireworks = tuple(heights[(color - color_shift) % 5] for color in range(5))
    supplier, recipient = seat_shift, (seat_shift + 2) % 5
    authority = semantic_test_fixtures.authority_boundary(
        5, hands, fireworks=fireworks
    )
    authority = finesse_connection_test_support.complete_deck(authority, hands)
    authority = semantic_test_fixtures.after_clue(
        authority, next_player=(supplier - 1) % 5, target=recipient, rank=2
    )

    # Store only the two current explanations, without extra hand assumptions.
    machine = semantic_model.HSM(game_topology.Topology.standard(5))
    state = _connection_meanings(
        machine.initialize(authority), color_shift, supplier, recipient
    )
    return machine, authority, state, supplier, recipient


def _connection_meanings(state, color_shift, supplier, recipient):
    """Attach one finesse explanation and one ready Play to the same focus.

    Args:
        state: Fresh convention state with stable IDs for the arranged hands.
        color_shift: Cyclic offset selecting the two connection colors.
        supplier: Seat holding the possible finesse connector.
        recipient: Seat holding the ambiguously clued three.

    Returns:
        State retaining both explanations under one shared clue group.
    """
    # Both alternatives explain the same card to every existing observer.
    focus = state.hand_card_ids[0, recipient, 2]
    meanings = {
        "route_variant_bits": [31, 31],
        "route_group_id": [0, 0],
        "route_focus_card_id": [focus, focus],
        "route_identity_mask": [
            1 << (color_shift * 5 + 2),
            1 << (((color_shift + 3) % 5) * 5 + 2),
        ],
        "route_final_kind": [int(hsm_types.RouteKind.PLAY)] * 2,
        "route_prerequisite_count": [1, 0],
    }
    fields = {}
    for name, values in meanings.items():
        stored = getattr(state, name)
        fields[name] = stored.at[0, :2].set(jnp.asarray(values, stored.dtype))
    state = candidate_storage.update(state, **fields)

    # Only the delayed interpretation depends on the original finesse card.
    return candidate_storage.update(state,
        route_candidate_card_ids=state.route_candidate_card_ids.at[0, 0, 0, 0].set(
            state.hand_card_ids[0, supplier, 3]
        ),
        route_candidate_counts=state.route_candidate_counts.at[0, 0, 0].set(1),
        route_prerequisite_identity_masks=(
            state.route_prerequisite_identity_masks.at[0, 0, 0].set(
                1 << (color_shift * 5 + 1)
            )
        ),
        route_prerequisite_kinds=state.route_prerequisite_kinds.at[0, 0, 0].set(
            int(hsm_types.RouteKind.FINESSE)
        ),
        route_prerequisite_owners=state.route_prerequisite_owners.at[0, 0, 0].set(
            supplier
        ),
    )


@pytest.mark.jax
@pytest.mark.parametrize(
    ("color_shift", "seat_shift"), [(0, 0), (1, 3), (2, 2)],
    ids=["red_white_seat_zero", "yellow_blue_seat_three", "green_red_seat_two"],
)
def test_future_finesse_alternative_respects_each_players_information(
    color_shift, seat_shift
):
    """Retain recipient uncertainty without inventing a supplier obligation.

    Args:
        color_shift: Cyclic color offset for the arranged connection.
        seat_shift: Cyclic seat offset for its original response window.
    """
    # The supplier's turn is still ahead, so no response has resolved the clue.
    machine, authority, state, supplier, recipient = _connection_boundary(
        color_shift, seat_shift
    )
    views, _ = semantic_test_fixtures.project_views(
        state, authority, jnp.asarray([[0]], dtype=jnp.int32), machine.topology,
        all_outer=True, variant_limit=state.variant_outer.shape[1],
    )

    # The supplier sees the ready three; another observer sees that same fact.
    supplier_card = int(state.hand_card_ids[0, supplier, 3])
    for observer in (supplier, (supplier + 3) % 5):
        active = (views.outer_observer == observer) & views.variant_active
        assert bool(jnp.any(active))
        notes, ready = semantic_test_fixtures.observer_card_notes(views, observer)
        assert int(notes[supplier, 3, hsm_types.CardNoteKind.FINESSE]) == 0
        assert int(ready[supplier, 3, 2]) == 0
        # The same tentative supplier must stay available for ordinary clues.
        assert not bool(jnp.any(active & views.gotten[..., supplier_card]))

    # The recipient hides their own three and retains both valid interpretations.
    notes, _ = semantic_test_fixtures.observer_card_notes(views, recipient)
    expected = (1 << (color_shift * 5 + 2)) | (
        1 << (((color_shift + 3) % 5) * 5 + 2)
    )
    assert int(notes[recipient, 2, hsm_types.CardNoteKind.PLAY]) == expected
    assert not bool(jnp.any(views.capacity_overflow))
