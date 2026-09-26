# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Present a real conditional response becoming an established waiting finesse."""

import jax.numpy as jnp
import pytest

from hanabi_live import profiler_notes
from rl.conventions.h_group import hsm_types
from rl.hsm_profiler import report_text
from tests.src.rl.conventions.h_group import semantic_test_fixtures
from tests.src.rl.conventions.h_group.test_waiting_conditional_finesse import (
    _waiting_boundary,
)
from tests.src.rl.hsm_profiler.finesse_report_test_support import (
    _profile_current_boundary,
)


def _assert_cathys_own_condition(topology, authority, state, cathy_card, bob_card):
    """Check Cathy's own unresolved response before Bob removes his original card.

    Args:
        topology: Static five-player layout shared by both real transitions.
        authority: Current engine boundary after Alice's green clue.
        state: Matching convention state retaining the original response window.
        cathy_card: Stable ID of Cathy's original G3 candidate.
        bob_card: Stable ID of Bob's earlier possible G3 supplier.
    """
    # Inspect Cathy without replacing Bob as the actual player taking this turn.
    views, _ = semantic_test_fixtures.project_views(
        state, authority, jnp.asarray([[0]], dtype=jnp.int32), topology,
        all_outer=True, variant_limit=state.variant_outer.shape[1],
    )
    notes, ready = semantic_test_fixtures.observer_card_notes(views, 2)
    assert int(notes[2, 3, hsm_types.CardNoteKind.FINESSE]) == 0
    assert int(ready[2, 3, 2]) == 0

    # Her own conditional record names the same original blocker as the report.
    active = views.variant_active[0] & (views.outer_observer[0] == 2)
    conditions = views.conditional_finesses
    assert bool(jnp.any(
        (conditions.card_ids[0, active, 2] == cathy_card)
        & (conditions.identity_masks[0, active, 2] == 1 << 12)
        & (conditions.blocker_card_ids[0, active, 2] == bob_card)
    ))
    assert not bool(jnp.any(views.capacity_overflow))


def _cathys_hand_text(report):
    """Read only Cathy's rendered beliefs from the complete terminal report.

    Args:
        report: Completed canonical report at a real game boundary.

    Returns:
        Cathy's terminal hand section without another player's finesse labels.
    """
    # Keep the assertion on Cathy's presentation even when the acting seat changes.
    output = report_text.render_boundary(report)
    return output.split("Hand: Cathy", 1)[1].split("\nHand:", 1)[0]


def _assert_conditional_report(report, cathy_card, bob_card):
    """Keep the canonical response condition paired while suppressing live notes.

    Args:
        report: Bob's report before he discards his original G3 candidate.
        cathy_card: Stable ID of Cathy's original G3 candidate.
        bob_card: Stable ID of the blocker Cathy still depends on.
    """
    # Presentation consumes the same stable references retained by the classifier.
    candidate = report.snapshot["hands"][2]["cards"][3]
    assert report.observer_seat == 1
    assert candidate["card_id"] == cathy_card
    assert candidate["meanings"]["finesse"] == []
    assert candidate["conditions"] == [{
        "meaning": "finesse", "identities": ["G3"],
        "condition": {
            "kind": "non_response", "card_id": bob_card,
            "seat": 1, "hand_slot": 0,
        },
    }]
    assert "\n  Conditional Finesse: G3 if Bob does not play card 0\n" in (
        _cathys_hand_text(report)
    )
    assert profiler_notes.format_card_note(candidate) == ""


@pytest.mark.jax
def test_removed_original_blocker_promotes_the_same_waiting_card():
    """Promote Cathy's real G3 in both viewers while G2 remains unplayed."""
    # Public G2 knowledge and a real green clue create the two-supplier window.
    machine, authority, state = _waiting_boundary(bob_chop=True)
    bob_card = int(state.hand_card_ids[0, 1, 0])
    cathy_card = int(state.hand_card_ids[0, 2, 3])
    authority, clue = semantic_test_fixtures.selected_turn(
        state, authority, 25, num_players=5
    )
    assert clue.follows.tolist() == [True]
    assert clue.capacity_overflow.tolist() == [False]
    state = clue.next_state
    _assert_cathys_own_condition(
        machine.topology, authority, state, cathy_card, bob_card
    )
    before = _profile_current_boundary(machine.topology, authority, state, actions=(25,))
    _assert_conditional_report(before, cathy_card, bob_card)

    # Removing Bob's original candidate genuinely resolves Cathy's own condition.
    authority, discarded = semantic_test_fixtures.selected_turn(
        state, authority, 0, num_players=5
    )
    assert discarded.follows.tolist() == [True]
    assert discarded.capacity_overflow.tolist() == [False]
    assert not bool(jnp.any(discarded.next_state.hand_card_ids == bob_card))
    after = _profile_current_boundary(
        machine.topology, authority, discarded.next_state, actions=(25, 0),
    )
    established = after.snapshot["hands"][2]["cards"][3]
    assert after.observer_seat == 2
    assert (before.snapshot["boundary"], after.snapshot["boundary"]) == (1, 2)
    assert after.played_actions == (25, 0)
    assert established["card_id"] == cathy_card
    assert established["conditions"] == []
    assert established["meanings"]["finesse"] == ["G3"]
    assert established["ready"]["finesse"] == []
    assert after.snapshot["board"]["fireworks"]["G"] == 1
    assert after.snapshot["required_finesse_cards"] == []
    assert "\n  Finesse: G3\n" in _cathys_hand_text(after)
    assert "Conditional Finesse: G3" not in _cathys_hand_text(after)
    assert profiler_notes.format_card_note(established) == "[f][g3]"
