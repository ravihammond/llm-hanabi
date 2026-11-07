"""Keep named Saves and literal Chop separate from known-Trash discard order."""

import pytest

from tests.src.rl.conventions.h_group import scenario_support
from tests.src.rl.hsm_profiler.profiler_generation_test_support import (
    catalogue_for,
    inspect_boundary,
)


def _advance_complete(scenario, action):
    """Carry one genuine move without assuming an incidental setup verdict.

    Args:
        scenario: Actual game authority and returned tracker state.
        action: Legal action of the naturally acting player.

    Returns:
        The complete selected-action result before later learning.
    """
    # Public clues, plays and discards supply all knowledge used by this fixture.
    selected = scenario.advance(action)
    assert selected.capacity_overflow.tolist() == [False]
    assert selected.unresolved.tolist() == [False]
    return selected


def _future_chop_beside_known_trash(focus_identity):
    """Leave Bob's future Red Chop beside his publicly identified dead Y1.

    Args:
        focus_identity: Actual R5, R2 or R3 identity on Bob's original Chop.

    Returns:
        Alice's real turn after Yellow One and the other Red Three leave hands.
    """
    # Yellow then One identifies Bob's original Y1. Alice's real Y1 play makes
    # it Trash, while Bob's untouched Red focus keeps its original Chop slot.
    scenario = scenario_support.Scenario(
        3, {0: (5, 3, 13, 18, 23), 1: (focus_identity, 5, 13, 18, 23),
            2: (7, 12, 17, 22, 2)}, draws=(8, 9, 24))
    for action in (11, 25, 25, 5, 4, 4):
        _advance_complete(scenario, action)

    # Cathy actually discards the other R3. Bob's separate discard draws Y5,
    # giving the Five clue two new touches with Chop still at original ID5.
    assert scenario.authority.fireworks.sum(axis=-1).tolist() == [[0, 1, 0, 0, 0]]
    assert int(scenario.state.revealed_identities[0, 14]) == 2
    assert scenario.state.hand_card_ids[0, 1].tolist() == [5, 6, 7, 8, 16]
    assert int(scenario.state.literal_masks[0, 6]) == 1 << 5
    assert bool(scenario.state.literal_positive[0, 6])
    assert not bool(scenario.state.literal_positive[0, 5])
    assert not bool(scenario.state.literal_positive[0, 16])
    return scenario


@pytest.mark.jax
@pytest.mark.parametrize(
    ("focus_identity", "action", "save_kind", "identity"),
    ((4, 24, "five_save", "R5"), (1, 21, "two_save", "R2"),
     (2, 10, "critical_save", "R3")), ids=("five", "two", "critical"))
def test_named_save_survives_known_trash_without_changing_discard_order(
        focus_identity, action, save_kind, identity):
    """Save the original future Chop while keeping known Trash first to discard.

    Args:
        focus_identity: Future Red identity dealt to Bob's original Chop.
        action: Actual rank-five, rank-two or Red clue from Alice to Bob.
        save_kind: Canonical named Save category expected for the focus.
        identity: Human-readable identity expected in the retained Save.
    """
    # The canonical catalogue must recognize the Save despite Bob knowing Y1
    # is Trash. Its focus stays on Chop, including the Five clue's two touches.
    scenario = _future_chop_beside_known_trash(focus_identity)
    catalogue = catalogue_for(3)
    before = inspect_boundary(scenario.state, scenario.authority, catalogue, 6)
    assert before["hands"][1]["cards"][1]["known_trash"] is True
    assert before["hands"][1]["cards"][0]["known_trash"] is False
    clue = before["actions"][action]
    assert clue["legal"] is True
    assert clue["focus"] == [{"card_id": 5, "seat": 1, "hand_slot": 0}]
    assert clue[f"{save_kind}_meaning"] is True
    assert identity in clue["meaning_identities"][save_kind]
    assert clue["prompt_route"] is False
    assert clue["finesse_route"] is False
    assert clue["follows"] is True
    assert clue["violations"] is False

    # The selected update and Bob's next SELF snapshot retain the same Save.
    selected = _advance_complete(scenario, action)
    for field in ("follows", "violations"):
        assert getattr(selected, field).tolist() == [clue[field]]
    after = inspect_boundary(scenario.state, scenario.authority, catalogue, 7)
    focus = after["hands"][1]["cards"][0]
    assert focus["card_id"] == 5
    assert identity in focus["meanings"][save_kind]
    if save_kind == "five_save":
        assert after["hands"][1]["cards"][4]["literal_clued"] is True

    # Giving the clue does not change ordinary discard ordering. Bob can discard
    # the old Y1, but his next non-Trash Chop still waits behind that card.
    trash_discard, chop_discard = after["actions"][1:3]
    assert trash_discard["known_trash"] is True
    assert trash_discard["follows"] is True
    assert trash_discard["violations"] is False
    assert chop_discard["chop"] is True
    assert chop_discard["trash_before_chop"] is False
    assert chop_discard["follows"] is False
    assert chop_discard["violations"] is True
    requested = scenario.evaluate((1, 2))
    assert requested.follows.tolist() == [[True, False]]
    assert requested.violations.tolist() == [[False, True]]
    discarded = _advance_complete(scenario, 1)
    assert discarded.follows.tolist() == [True]
    assert discarded.violations.tolist() == [False]
