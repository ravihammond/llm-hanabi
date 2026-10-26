"""Keep recipient beliefs separate from an observer's visible side cards."""

import pytest

from tests.src.rl.hsm_profiler.profiler_generation_test_support import (
    assert_runtime_complete,
    runtime_for,
)


PREFIX = (
    43, 29, 12, 5, 4, 47, 0, 2, 29, 4, 0, 0, 2, 17, 21, 13, 7, 7, 40,
    5, 8, 13, 26, 11, 2, 47, 4, 6, 4, 5, 2, 19, 2, 35, 7, 3, 2, 4,
    19, 47, 3, 1, 4, 7, 20, 6, 6, 7, 34, 5, 7,
)

ALICE_BLUE_BOUNDARIES = (15, 20, 25, 30, 35, 40, 45)
BOB_BLUE_BELIEFS = {
    21: ["G3", "W3", "B3"],
    26: ["G3", "B3"],
    31: ["G3", "B3"],
    36: ["G3", "B3"],
    41: ["G3", "B3"],
    46: ["B3"],
    51: ["B3"],
}


def _replay(boundary):
    """Replay public actions to the requested seed-three boundary.

    Args:
        boundary: Number of completed public actions.

    Returns:
        The canonical snapshot from the real HSM runtime.
    """
    # Only the public seed and real actions create the modeled knowledge.
    runtime = runtime_for(5)
    runtime.reset(3)
    for action in PREFIX[:boundary]:
        runtime.advance(action)
    return runtime.snapshot()


def _card(snapshot, seat, slot):
    """Find a card in the canonical snapshot by its owner and current slot.

    Args:
        snapshot: Complete runtime boundary snapshot.
        seat: Physical owner seat.
        slot: Current position in that owner's hand.

    Returns:
        The canonical JSON-compatible card record.
    """
    # Select coordinates without reconstructing any convention fact.
    hand = next(hand for hand in snapshot["hands"] if hand["seat"] == seat)
    return next(card for card in hand["cards"] if card["hand_slot"] == slot)


def _assert_original_belief(snapshot, seat, original, identities):
    """Check one original card's useful interpretation through slot changes.

    Args:
        snapshot: Canonical snapshot at the actual current decision boundary.
        seat: Physical owner of the retained original.
        original: Stable card ID established by the public replay.
        identities: Independently expected useful identities in display order.
    """
    # A discard compacts Bob's hand, so the same interpretation follows the
    # original card rather than whichever replacement later occupies its slot.
    hand = next(hand for hand in snapshot["hands"] if hand["seat"] == seat)
    card = next(card for card in hand["cards"] if card["card_id"] == original)
    location = (snapshot["boundary"], seat, original)
    assert card["meanings"]["good_touch"] == identities, location
    assert card["note_identities"] == identities, location


def _assert_cathys_distinct_duplicate_slots(snapshot):
    """Separate Cathy's established duplicate from an impossible third copy.

    Args:
        snapshot: Canonical boundary 19 or 20 with Cathy's original slots intact.
    """
    # Two held R3s justify duplication on the established original. They leave
    # no physical R3 for Cathy's unrelated Y4 slot to classify as duplicated.
    established = _card(snapshot, 2, 2)
    assert established["card_id"] == 23
    assert established["meanings"]["good_touch"] == []
    assert established["meanings"]["duplicated"] == ["R3"]
    assert established["meanings"]["play"] == ["R3"]
    assert established["known_trash"]
    assert _card(snapshot, 2, 3)["meanings"]["duplicated"] == []


@pytest.mark.jax
def test_critical_save_keeps_the_receivers_side_good_touch():
    """Retain Alice's useful blue possibilities beside a Play-or-Save focus."""
    snapshot = _replay(15)
    side = _card(snapshot, 0, 1)

    # A possible Trash exception does not erase the owner's useful inference.
    assert side["meanings"]["good_touch"] == ["B2", "B4", "B5"]
    assert side["note_identities"] == ["B2", "B4", "B5"]


@pytest.mark.jax
def test_visible_marked_duplicate_preserves_receiver_side_interpretations():
    """Recognize Bob's other R3 without assigning a third physical R3 to Cathy."""
    # The accepted Save gives Bob two equivalent side interpretations even
    # though Emily sees that one of those cards is actually the duplicate R3.
    snapshot = _replay(19)
    for slot in (1, 3):
        side = _card(snapshot, 1, slot)
        assert side["meanings"]["good_touch"] == ["G3", "W3", "B3"]
        assert side["note_identities"] == ["G3", "W3", "B3"]
        assert side["meanings"]["duplicated"] == ["R3"]

    # Cathy's established R3 can coexist with Bob's copy. Her unrelated slot
    # cannot posit another R3 after those two originals consume both copies.
    established = _card(snapshot, 2, 2)
    assert established["meanings"]["good_touch"] == []
    assert established["meanings"]["duplicated"] == ["R3"]
    assert established["meanings"]["play"] == ["R3"]
    assert established["known_trash"]
    assert _card(snapshot, 2, 3)["meanings"]["duplicated"] == []


@pytest.mark.jax
def test_observed_white_five_does_not_invent_blue_prompts():
    """Keep White5 when Blue5 needs a new promise beyond an unresolved link."""
    # Alice's partial Blue2 Play does not establish that prerequisite. The
    # direct White5 clue cannot invent a later useful Blue4 to complete Blue5.
    snapshot = _replay(40)
    focus = _card(snapshot, 3, 3)
    assert focus["card_id"] == 34
    assert focus["meanings"]["play"] == ["W5"]
    assert focus["meanings"]["good_touch"] == ["W5"]
    assert focus["note_identities"] == ["W5"]
    for slot in range(4):
        meanings = _card(snapshot, 0, slot)["meanings"]
        assert meanings["prompt"] == []
        assert meanings["finesse"] == []


@pytest.mark.jax
def test_independent_white_connector_keeps_emilys_play_and_save_clues():
    """Preserve established White3 evidence while considering Emily's White4."""
    # A saved side's receiver belief must not erase Bob's independent White3
    # connector or the playable and critical readings of Emily's four clue.
    snapshot = _replay(20)
    actions = {row["action_id"]: row for row in snapshot["actions"]}
    white = actions[26]
    four = actions[46]
    assert white["follows"] and not white["violations"]
    assert white["meaning_identities"]["delayed_play"] == ["W4"]
    assert four["follows"] and not four["violations"]
    assert four["meaning_identities"]["critical_save"] == ["G4", "B4"]


@pytest.mark.jax
def test_existing_white_two_is_not_replaced_by_a_new_blind_response():
    """Keep Emily's original clued W2 instead of finessing her untouched G1."""
    # Donald's three clue connects through the original clued White2. Reusing
    # that named possibility must not redirect the response to a fresh card.
    snapshot = _replay(19)
    old = _card(snapshot, 4, 1)
    assert old["meanings"]["good_touch"] == ["W2"]
    assert old["meanings"]["play"] == ["W2"]
    assert old["meanings"]["two_save"] == ["W2"]
    assert _card(snapshot, 4, 3)["meanings"]["finesse"] == []
    assert snapshot["required_finesse_cards"] == []


@pytest.mark.jax
def test_receiver_beliefs_survive_every_requested_seed_three_boundary():
    """Retain owner notes, duplicate evidence and the eventual Good Touch play."""
    # Advance one genuine history for every checkpoint. The selected operation
    # settles its complete observer cache before the actual actor is inspected.
    runtime = runtime_for(5)
    runtime.reset(3)
    checkpoints = set(ALICE_BLUE_BOUNDARIES) | set(BOB_BLUE_BELIEFS) | {19, 50}
    for boundary, action in enumerate(PREFIX, start=1):
        runtime.advance(action)
        assert_runtime_complete(runtime)
        if boundary not in checkpoints:
            continue
        snapshot = runtime.snapshot()
        assert snapshot["boundary"] == boundary
        assert snapshot["observer_seat"] == boundary % 5

        # Public clues narrow these original beliefs without converting a
        # temporary duplicate or possible side exception into lost knowledge.
        if boundary in ALICE_BLUE_BOUNDARIES:
            _assert_original_belief(snapshot, 0, 2, ["B2", "B4", "B5"])
        if boundary == 50:
            _assert_original_belief(snapshot, 0, 2, ["B5"])
        if boundary in BOB_BLUE_BELIEFS:
            _assert_original_belief(snapshot, 1, 7, BOB_BLUE_BELIEFS[boundary])
        if boundary == 19:
            for original in (7, 28):
                _assert_original_belief(snapshot, 1, original, ["G3", "W3", "B3"])
        if boundary == 20:
            _assert_original_belief(snapshot, 1, 28, ["Y3", "G3", "W3", "B3"])
        if boundary in (19, 20):
            _assert_cathys_distinct_duplicate_slots(snapshot)
        if boundary == 40:
            focus = _card(snapshot, 3, 3)
            assert focus["card_id"] == 34
            assert focus["meanings"]["play"] == ["W5"]
            _assert_original_belief(snapshot, 3, 34, ["W5"])

        # Bob's supported B3 is now an ordinary Good Touch play. The canonical
        # action explains that permission without inventing a Finesse response.
        if boundary == 51:
            play = next(row for row in snapshot["actions"] if row["action_id"] == 4)
            assert play["legal"] and play["follows"] and not play["violations"]
            assert play["good_touch_playable"] is True
            assert play["rules"]["finesse_response"]["follows"] is False
