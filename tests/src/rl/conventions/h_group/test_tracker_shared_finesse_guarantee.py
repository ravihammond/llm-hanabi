"""Preserve useful-copy guarantees shared by an unresolved Finesse clue."""

import pytest

from tests.src.rl.hsm_profiler.profiler_generation_test_support import runtime_for


@pytest.mark.jax
def test_seed_fourteen_shares_green_one_without_duplicating_its_claimants():
    """Keep Donald's two readings while unrelated cards account for their G1."""
    # Alice clues Donald's green focus. Bob clues Ones and Cathy plays Y1,
    # leaving the original G1 suppliers unplayed when Donald takes his turn.
    runtime = runtime_for(5)
    runtime.reset(14)
    for action in (20, 28, 5):
        runtime.advance(action)
    assert runtime.state.unresolved.tolist() == [False]
    assert runtime.state.capacity_overflow.tolist() == [False]

    # Inspect the same canonical facts used by live notes and the verifier.
    snapshot = runtime.snapshot()
    assert snapshot["boundary"] == 3
    assert snapshot["observer_seat"] == 3
    hands = {hand["seat"]: hand["cards"] for hand in snapshot["hands"]}
    cards = {card["card_id"]: card for hand in hands.values() for card in hand}
    focus = cards[12]
    assert focus["physical_identity"] == "G1"
    assert focus["meanings"]["good_touch"] == ["G1", "G2"]
    assert focus["meanings"]["play"] == ["G1", "G2"]
    assert focus["note_identities"] == ["G1", "G2"]

    # Both focus readings account for one G1. Other possible copies become
    # duplicated, including Donald's green side and Cathy's newly drawn card.
    duplicated = {
        card_id for card_id, card in cards.items()
        if "G1" in card["meanings"]["duplicated"]
    }
    assert duplicated == {0, 1, 2, 3, 4, 5, 6, 14, 16, 17, 18, 19, 20}

    # The clue cannot use its own original suppliers or focus as duplicate
    # targets. Cathy's still-possible One therefore keeps G1 in its meanings.
    for card_id in (7, 11, 12):
        assert "G1" not in cards[card_id]["meanings"]["duplicated"], card_id
    assert hands[2][2]["card_id"] == 11
    assert hands[2][3]["card_id"] == 20
    assert cards[11]["physical_identity"] == "W1"
    assert "G1" in cards[11]["meanings"]["good_touch"]
    assert "G1" in cards[11]["meanings"]["play"]


@pytest.mark.jax
def test_visible_white_two_keeps_its_spare_copy_on_donalds_next_turn():
    """Credit Alice's existing W2 once when Donald considers an outside card."""
    # The white clue in this continuation can already use Alice's original 22.
    # One other W2 remains possible in Donald's hand.
    runtime = runtime_for(5)
    runtime.reset(14)
    for action in (20, 28, 5, 4, 9, 6, 11, 6):
        runtime.advance(action)
    snapshot = runtime.snapshot()
    assert snapshot["observer_seat"] == 3
    cards = {card["card_id"]: card for hand in snapshot["hands"] for card in hand["cards"]}
    assert cards[22]["physical_identity"] == "W2"
    assert cards[13]["physical_identity"] == "R4"
    assert "W2" in cards[13]["meanings"]["duplicated"]
