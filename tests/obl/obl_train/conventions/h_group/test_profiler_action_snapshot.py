"""Check human action explanations drawn from canonical semantic snapshots."""

from copy import deepcopy

import pytest

from obl.obl_train.conventions.h_group import game_topology
from obl.obl_train.conventions.h_group.profiler import action_report

_RULE_NAMES = (
    "focused_clue",
    "play_response",
    "prompt_response",
    "finesse_response",
    "good_touch",
    "save_principle",
    "early_game",
    "discard",
)


def _clue_snapshot() -> dict:
    """Build a literal clue example with two possible focus cards.

    Returns:
        Snapshot containing one following clue and its reviewed meanings.
    """
    # Give each alternative its actual current card reference and physical label.
    cards = [
        {"card_id": 14, "hand_slot": 0, "physical_identity": "R1"},
        {"card_id": 7, "hand_slot": 1, "physical_identity": "R2"},
    ]
    rules = {
        name: {"follows": name == "good_touch", "violations": False}
        for name in _RULE_NAMES
    }
    action = {
        "action_id": 10,
        "legal": True,
        "follows": True,
        "violations": False,
        "rules": rules,
        "focus": [
            {"card_id": 14, "seat": 1, "hand_slot": 0},
            {"card_id": 7, "seat": 1, "hand_slot": 1},
        ],
        "known_trash": False,
        "chop": False,
        "trash_before_chop": False,
        "direct_route": False,
        "prompt_route": True,
        "finesse_route": False,
        "good_touch": True,
        "save_principle": False,
        "play_meaning": True,
        "five_save_meaning": False,
        "two_save_meaning": False,
        "critical_save_meaning": False,
        "minimum_value": True,
        "good_touch_playable": False,
        "known_playable": False,
        "focus_bad_touch": False,
        "focus_bad_touch_cards": [],
        "side_bad_touch_cards": [],
        "necessary_save_exception": False,
    }
    return {
        "boundary": 3,
        "observer_seat": 0,
        "hands": [{"seat": 1, "cards": cards}],
        "actions": [action],
        "early_game_active": True,
        "actions_available": True,
    }


@pytest.mark.parametrize("has_focus", (True, False))
def test_snapshot_clue_explains_paired_focus_without_inventing_a_card(
    has_focus: bool,
) -> None:
    """Keep clue alternatives paired and render an absent focus honestly.

    Args:
        has_focus: Whether this clue has the two recorded focus alternatives.
    """
    # Present literal canonical data, including a deliberately absent focus case.
    snapshot = _clue_snapshot()
    if not has_focus:
        snapshot["actions"][0]["focus"] = []
    original = deepcopy(snapshot)

    rows = action_report.action_rows(
        snapshot,
        topology=game_topology.Topology.standard(3),
        names_by_seat=("Alice", "Bob", "Cathy"),
    )

    # The rendered explanation must preserve each reference instead of taking maxima.
    assert len(rows) == 1
    assert rows[0]["description"] == "Clue Red to Bob"
    assert rows[0]["follows"] is True
    facts = rows[0]["explanations"][0]["facts"]
    expected = (
        ({"label": "Card 0 (R1)"}, {"label": "Card 1 (R2)"})
        if has_focus
        else ({"label": "None"},)
    )
    assert facts == expected
    assert rows[0]["relationships"] == (
        {"label": "Direct", "established": False},
        {"label": "Prompt", "established": True},
        {"label": "Finesse", "established": False},
    )
    assert snapshot == original


@pytest.mark.parametrize("bad_focus", (False, True))
def test_clue_explains_bad_touch_and_the_necessary_save_exception(
    bad_focus: bool,
) -> None:
    """Show the affected cards without losing ambiguous focus associations.

    Args:
        bad_focus: Whether one of the two focus alternatives is Bad Touch.
    """
    # The clue touches an unwanted side card while its focus remains acceptable.
    snapshot = _clue_snapshot()
    snapshot["actions"][0].update({
        "focus_bad_touch": bad_focus,
        "focus_bad_touch_cards": snapshot["actions"][0]["focus"][:1] if bad_focus else [],
        "side_bad_touch_cards": [{"card_id": 7, "seat": 1, "hand_slot": 1}],
        "necessary_save_exception": True,
    })

    rows = action_report.action_rows(
        snapshot,
        topology=game_topology.Topology.standard(3),
        names_by_seat=("Alice", "Bob", "Cathy"),
    )

    # Readers see both the underlying problem and the explicit exception.
    details = {group["heading"]: group["facts"] for group in rows[0]["explanations"]}
    expected_focus = ({"label": "Focus", "established": bad_focus},)
    if bad_focus:
        expected_focus += ({"label": "Focus Card 0 (ID 14)"},)
    assert details["Bad Touch"] == expected_focus + (
        {"label": "Side Card 1 (ID 7)"},
        {"label": "Necessary Save exception", "established": True},
    )


def test_known_playable_reason_survives_another_required_finesse() -> None:
    """Keep a playable card's factual reason visible when priority blocks it."""
    # This card is ready, but the final rule results require a different finesse.
    snapshot = _clue_snapshot()
    snapshot["hands"].append({"seat": 0, "cards": [{
        "card_id": 9, "hand_slot": 0, "physical_identity": "R1",
        "ready": {"play": ["R1", "Y1"], "prompt": [], "finesse": []},
    }]})
    action = snapshot["actions"][0]
    action.update({
        "action_id": 5, "focus": [], "known_playable": True,
        "follows": False, "violations": True,
    })
    action["rules"]["finesse_response"]["violations"] = True

    rows = action_report.action_rows(
        snapshot, topology=game_topology.Topology.standard(3),
        names_by_seat=("Alice", "Bob", "Cathy"),
    )

    # Human explanation distinguishes the existing ability from final permission.
    details = {group["heading"]: group["facts"] for group in rows[0]["explanations"]}
    assert details["Meaning"][0] == {"label": "Direct", "established": True}
    assert details["Checks"] == ({"label": "Known playable", "established": True},)
    assert details["Blocked"] == ({"label": "Finesse", "established": True},)
    assert rows[0]["follows"] is False
    assert rows[0]["violations"] is True
