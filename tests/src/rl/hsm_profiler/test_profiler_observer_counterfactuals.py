# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Keep genuine observer reasoning independent of concealed physical changes."""

import numpy as np
import pytest

from tests.src.rl.hsm_profiler.profiler_generation_test_support import (
    catalogue_for,
    inspect_boundary,
    original_stage,
    seeded_scenario_with_exchange,
)


def observer_inputs(game, observer: int):
    """Capture only public and visible physical inputs for a stated observer.

    Args:
        game: Genuine Scenario carrying its current authority and original card map.
        observer: Actual physical seat whose own cards are concealed.

    Returns:
        Plain public values and visible hand values, excluding private deck identities.
    """
    # Concealed physical cards are removed before comparing the observer's inputs.
    authority = game.authority
    hands = np.array(authority.player_hands[0], copy=True)
    hands[observer] = 0
    fields = (
        "card_knowledge", "colors_revealed", "ranks_revealed", "fireworks",
        "info_tokens", "life_tokens", "discard_pile", "num_cards_discarded",
        "num_cards_dealt", "last_round_count", "cur_player_idx", "seat_order",
        "terminal", "out_of_lives", "bombed", "remaining_deck_size", "turn", "score",
    )
    return {
        **{name: np.asarray(getattr(authority, name)[0]).tolist() for name in fields},
        "visible_hands": hands.tolist(),
        "deck_remaining": int(authority.deck.sum()),
        "hand_card_ids": game.state.hand_card_ids.tolist(),
    }


@pytest.mark.jax
def test_owner_finesse_and_catalogue_ignore_donalds_concealed_physical_card() -> None:
    """Keep approved W1 owner evidence equal under original hidden Y3/R5 deals."""
    # Each copy-preserving initial exchange retains the first draw and real seating.
    games = [seeded_scenario_with_exchange(1, 3, 3, identity) for identity in (7, 4)]
    assert observer_inputs(games[0], 3) == observer_inputs(games[1], 3)
    assert all(game.authority.seat_order.tolist() == [[0, 1, 4, 3, 2]] for game in games)
    snapshots = []
    catalogue = catalogue_for(5)
    for game in games:
        for action in (28, 4, 21):
            update = game.advance(action)
            assert update.follows.tolist() == [True]
            assert update.violations.tolist() == [False]
            assert update.capacity_overflow.tolist() == [False]
            assert update.unresolved.tolist() == [False]
        snapshots.append(inspect_boundary(game.state, game.authority, catalogue, 3))

    # Donald sees the same public history and other hands despite his different card.
    first, second = snapshots
    assert first["hands"][3]["cards"][3]["physical_identity"] == "Y3"
    assert second["hands"][3]["cards"][3]["physical_identity"] == "R5"
    assert observer_inputs(games[0], 3) == observer_inputs(games[1], 3)
    for snapshot in snapshots:
        assert snapshot["observer_seat"] == 3
        supplier = snapshot["hands"][4]["cards"][3]
        assert supplier["card_id"] == 19
        assert supplier["meanings"]["finesse"] == ["W1"]
        assert supplier["ready"]["finesse"] == ["W1"]
        assert supplier["conditions"] == []
        assert "observed_finesse" not in supplier
        assert snapshot["required_finesse_cards"] == []
    assert first["hands"][4] == second["hands"][4]
    assert first["actions"] == second["actions"]


@pytest.mark.jax
def test_genuine_red_response_identifies_cathys_original_red_three() -> None:
    """Let a genuinely following original R2 response establish Cathy’s real R3."""
    # Exchange only Cathy's initial focus with an undealt R3, preserving every
    # standard copy, Bob's first draw and the real initial physical roster.
    game = seeded_scenario_with_exchange(1, 2, 2, 2)
    focus = int(game.state.hand_card_ids[0, 2, 2])
    supplier = int(game.state.hand_card_ids[0, 0, 3])
    catalogue = catalogue_for(5)
    for action in (28, 4, 21, 45, 7):
        update = game.advance(action)
        assert update.follows.tolist() == [True]
        assert update.violations.tolist() == [False]
        assert update.capacity_overflow.tolist() == [False]
        assert update.unresolved.tolist() == [False]

    # Alice sees a real R3 connection; her frozen pre-action permission must
    # authorize the original blind R2, rather than borrowing its later reveal.
    before = inspect_boundary(game.state, game.authority, catalogue, 5)
    assert before["observer_seat"] == 0
    assert before["hands"][2]["cards"][2]["physical_identity"] == "R3"
    assert before["actions"][7]["follows"] is True
    assert before["actions"][7]["violations"] is False
    answered = game.advance(7)
    assert answered.follows.tolist() == [True]
    assert answered.violations.tolist() == [False]
    assert answered.capacity_overflow.tolist() == [False]
    assert answered.unresolved.tolist() == [False]
    assert original_stage(game.state, 2, focus, 2, 1)["fulfilled_by"] == supplier
    intervening = game.advance(5)
    assert intervening.capacity_overflow.tolist() == [False]
    assert intervening.unresolved.tolist() == [False]

    # Cathy's own hidden focus now has the one trusted meaning and a safe real play.
    completed = inspect_boundary(game.state, game.authority, catalogue, 7)
    assert completed["observer_seat"] == 2
    card = completed["hands"][2]["cards"][2]
    assert card["card_id"] == focus
    assert card["physical_identity"] == "R3"
    assert card["meanings"]["good_touch"] == ["R3"]
    assert card["meanings"]["play"] == ["R3"]
    assert card["ready"]["play"] == ["R3"]
    assert completed["actions"][6]["follows"] is True
    assert completed["actions"][6]["violations"] is False
    played = game.advance(6)
    assert played.follows.tolist() == [True]
    assert played.violations.tolist() == [False]
    assert played.capacity_overflow.tolist() == [False]
    assert played.unresolved.tolist() == [False]
    assert int(game.authority.fireworks[0, 0].sum()) == 3


@pytest.mark.jax
def test_other_red_copy_and_failed_original_play_do_not_confirm_red_three() -> None:
    """Keep both meanings when another R2 succeeds and the original R2 fails."""
    # Emily's older non-Finesse card receives the other physical R2 before reset.
    # The genuine initial exchange preserves copies, seating and Bob's first draw.
    game = seeded_scenario_with_exchange(1, 4, 2, 1)
    other = int(game.state.hand_card_ids[0, 4, 2])
    original = int(game.state.hand_card_ids[0, 0, 3])
    focus = int(game.state.hand_card_ids[0, 2, 2])
    assert other != original
    for action in (28, 4, 21, 45):
        update = game.advance(action)
        assert update.capacity_overflow.tolist() == [False]
        assert update.unresolved.tolist() == [False]

    # Physical success on another card and a failed original cannot supply the
    # trusted original-response evidence that selected a Red3 meaning above.
    catalogue = catalogue_for(5)
    for action, departed, lives, boundary in ((6, other, 3, 5), (7, original, 2, 6)):
        update = game.advance(action)
        assert update.capacity_overflow.tolist() == [False]
        assert update.unresolved.tolist() == [False]
        assert not np.any(np.asarray(game.state.hand_card_ids) == departed)
        assert int(game.state.revealed_identities[0, departed]) == 1
        assert int(game.state.hand_card_ids[0, 2, 2]) == focus
        assert int(game.state.ready.role_masks[0, 2, 2, 2, 0]) == (1 << 2) | (1 << 17)
        snapshot = inspect_boundary(game.state, game.authority, catalogue, boundary)
        assert snapshot["board"]["fireworks"]["R"] == 2
        assert snapshot["board"]["life_tokens"] == lives
