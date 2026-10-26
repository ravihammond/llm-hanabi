"""Describe changed action evidence with concise, unambiguous labels."""

from copy import deepcopy
import io

import pytest

from rl.hgroup_verifier.report import print_compact
from rl.hgroup_verifier.command import Diagnostic
from rl.hgroup_verifier.comparison import MISSING, compare_value
from tests.src.rl.hgroup_verifier.test_card_belief_output import card_belief_result

CLUE_OUTPUT = """Clue 2 to Alice
  Violation: no → yes
  Focus: none → Card 3 (R2)
  Meaning: Play no → yes; identities <absent> → {R2}
  Play via: Direct no → yes
  Checks:
    Focused Clue: follows no → yes
    Good Touch: violates no → yes
  Bad Touch:
    Focus: no → yes — Card 3 (R2)
    Side: Card 2 (R2) no → yes

"""

REVERSED_CLUE_OUTPUT = """Clue 2 to Alice
  Violation: yes → no
  Focus: Card 3 (R2) → none
  Meaning: Play yes → no; identities {R2} → <absent>
  Play via: Direct yes → no
  Checks:
    Focused Clue: follows yes → no
    Good Touch: violates yes → no
  Bad Touch:
    Focus: yes → no — Card 3 (R2)
    Side: Card 2 (R2) yes → no

"""


def alice_clue_snapshot():
    """Supply Bob's rank-two clue before it has any conventional meaning.

    Returns:
        A boundary with Alice's two red twos and independent action evidence.
    """
    return {
        "observer_seat": 1,
        "hands": [
            {
                "seat": 0,
                "cards": [
                    {"card_id": 12, "hand_slot": 2, "physical_identity": "R2"},
                    {"card_id": 13, "hand_slot": 3, "physical_identity": "R2"},
                ],
            }
        ],
        "actions": [
            {
                "action_id": 44,
                "violations": False,
                "focus": [],
                "play_meaning": False,
                "direct_route": False,
                "focus_bad_touch": False,
                "focus_bad_touch_cards": [],
                "side_bad_touch_cards": [],
                "rules": {
                    "focused_clue": {"follows": False},
                    "good_touch": {"violations": False},
                },
            }
        ],
    }


@pytest.mark.parametrize("reverse", (False, True))
def test_report_groups_clue_changes_in_profiler_language(reverse):
    """Explain the agreed Alice clue compactly without losing its ten changes.

    Args:
        reverse: Whether the same evidence is removed rather than added.
    """
    approved = alice_clue_snapshot()
    current = deepcopy(approved)
    focus = {"seat": 0, "card_id": 13, "hand_slot": 3}
    current["actions"][0].update(
        violations=True,
        focus=[focus],
        play_meaning=True,
        direct_route=True,
        meaning_identities={"immediate_play": ["R2"]},
        focus_bad_touch=True,
        focus_bad_touch_cards=[focus],
        side_bad_touch_cards=[{"seat": 0, "card_id": 12, "hand_slot": 2}],
        rules={"focused_clue": {"follows": True}, "good_touch": {"violations": True}},
    )
    if reverse:
        approved, current = current, approved
    result = card_belief_result(approved, current)
    original = deepcopy(result, {id(MISSING): MISSING})
    output = io.StringIO()

    print_compact(result, output)

    expected = REVERSED_CLUE_OUTPUT if reverse else CLUE_OUTPUT
    assert expected in output.getvalue()
    assert len(result.differences) == 10
    assert result == original


ACTION_FACT_EXAMPLES = (
    (
        5,
        ("good_touch_playable", "known_playable"),
        "Play card 1\n"
        "  Meaning: Good Touch no → yes\n"
        "  Checks:\n    Known playable no → yes\n",
    ),
    (
        44,
        ("direct_route", "prompt_route", "finesse_route"),
        "Clue 2 to Alice\n"
        "  Play via: Direct no → yes, Prompt no → yes, Finesse no → yes\n",
    ),
    (
        0,
        ("known_trash", "chop", "trash_before_chop"),
        "Discard card 0\n"
        "  Target: Known trash no → yes, Chop no → yes\n"
        "  Checks:\n    Trash discard order no → yes\n",
    ),
    (
        44,
        (
            "good_touch",
            "focus_good_touch",
            "save_principle",
            "minimum_value",
            "necessary_save_exception",
        ),
        "Clue 2 to Alice\n  Checks:\n"
        "    Good Touch no → yes\n    Good Touch Focus no → yes\n"
        "    Save Principle no → yes\n    Minimum Value no → yes\n"
        "    Necessary Save Exception no → yes\n",
    ),
)


@pytest.mark.parametrize(("action_id", "facts", "expected"), ACTION_FACT_EXAMPLES)
def test_report_groups_supporting_facts_for_every_action_kind(
    action_id, facts, expected
):
    """Use profiler groups for play, discard, and clue facts.

    Args:
        action_id: Canonical action whose evidence changes.
        facts: Independently recorded Boolean facts becoming true.
        expected: Literal user-visible action block.
    """
    approved = {
        "observer_seat": 1,
        "actions": [
            {"action_id": action_id, **dict.fromkeys(facts, False)},
        ],
    }
    current = deepcopy(approved)
    current["actions"][0].update(dict.fromkeys(facts, True))
    output = io.StringIO()

    print_compact(card_belief_result(approved, current), output)

    assert expected in output.getvalue()


def test_report_preserves_replaced_card_ids_when_focus_labels_overlap():
    """Do not hide a replacement behind the same physical card label."""
    approved = alice_clue_snapshot()
    approved["actions"][0]["focus"] = [
        {"seat": 0, "card_id": 13, "hand_slot": 3},
        {"seat": 0, "card_id": 12, "hand_slot": 2},
    ]
    current = deepcopy(approved)
    current["hands"][0]["cards"][1]["card_id"] = 99
    current["actions"][0]["focus"] = [{"seat": 0, "card_id": 99, "hand_slot": 3}]
    output = io.StringIO()

    print_compact(card_belief_result(approved, current), output)

    text = output.getvalue().split("Clue 2 to Alice\n", 1)[1]
    assert "Focus · item 0 · Card id: 13 → 99" in text
    assert (
        'Focus · item 1: {"seat": 0, "card_id": 12, "hand_slot": 2} → <absent>' in text
    )
    assert "Focus: Card 3 (R2), Card 2 (R2) → Card 3 (R2)" not in text


@pytest.mark.parametrize(
    ("before", "after", "expected"),
    (
        (True, True, "    Focus: Card 3 (R2) yes → no\n"),
        (True, False, "    Focus: yes → no — Card 3 (R2)\n"),
        (False, True, "    Focus: no → yes\n    Focus: Card 3 (R2) yes → no\n"),
    ),
)
def test_report_keeps_bad_focus_flags_independent_of_card_changes(
    before, after, expected
):
    """Combine bad-touch evidence only when the flag and card transitions agree.

    Args:
        before: Approved aggregate bad-focus flag.
        after: Current aggregate bad-focus flag.
        expected: Exact focus explanation after the referenced card is removed.
    """
    approved = alice_clue_snapshot()
    approved["actions"][0].update(
        focus_bad_touch=before,
        focus_bad_touch_cards=[{"seat": 0, "card_id": 13, "hand_slot": 3}],
    )
    current = deepcopy(approved)
    current["actions"][0].update(focus_bad_touch=after, focus_bad_touch_cards=[])
    output = io.StringIO()

    print_compact(card_belief_result(approved, current), output)

    assert "Clue 2 to Alice\n  Bad Touch:\n" + expected + "\n" in output.getvalue()


@pytest.mark.parametrize(
    ("before", "after", "expected"),
    (
        (MISSING, [], "Focus: <absent> → none"),
        ([], MISSING, "Focus: none → <absent>"),
        (None, [], "Focus: null → []"),
        (False, [], "Focus: false → []"),
    ),
)
def test_report_distinguishes_absent_empty_and_invalid_focus(before, after, expected):
    """Use none only for an explicitly empty list, preserving other literal types.

    Args:
        before: Approved focus value, including possible absence.
        after: Current focus value, including possible absence.
        expected: Independently specified visible distinction.
    """
    approved, current = alice_clue_snapshot(), alice_clue_snapshot()
    for snapshot, value in ((approved, before), (current, after)):
        if value is MISSING:
            del snapshot["actions"][0]["focus"]
        else:
            snapshot["actions"][0]["focus"] = value
    output = io.StringIO()

    print_compact(card_belief_result(approved, current), output)

    assert "Clue 2 to Alice\n  " + expected + "\n\n" in output.getvalue()


def test_report_names_alice_and_bob_play_meanings_without_catalogue_noise():
    """Show the requested clue headings and compact changed play identities."""
    # Emily's Alice clue and Alice's Bob clue share an ID but have different meanings.
    examples = (
        (
            4,
            ["Y5", "G5"],
            ["G5"],
            "Clue 5 to Alice\n  Meaning: Play identities {Y5,G5} → {G5}\n",
        ),
        (
            0,
            ["G5", "W5"],
            ["W5"],
            "Clue 5 to Bob\n  Meaning: Play identities {G5,W5} → {W5}\n",
        ),
    )
    for observer, approved_identities, current_identities, expected in examples:
        approved = {
            "observer_seat": observer,
            "actions": [
                {
                    "action_id": 32,
                    "follows": True,
                    "meaning_identities": {"immediate_play": approved_identities},
                }
            ],
        }
        current = deepcopy(approved)
        current["actions"][0]["meaning_identities"][
            "immediate_play"
        ] = current_identities
        result = card_belief_result(approved, current)
        original = deepcopy(result)

        output = io.StringIO()
        print_compact(result, output)

        # Ordinary headings need only the action; changed values supply the evidence.
        text = output.getvalue()
        assert expected in text
        assert not any(word in text for word in ("Path:", "CHANGED", "FOLLOWS", "(32)"))
        assert result == original


def test_report_names_the_removed_side_bad_touch_from_recorded_card_coordinates():
    """Explain Cathy's removed bad touch using her recorded card identity."""
    # Snapshot positions deliberately differ from the card's owner and hand slot.
    approved = {
        "observer_seat": 0,
        "hands": [
            {
                "seat": 2,
                "cards": [{"card_id": 35, "hand_slot": 1, "physical_identity": "Y1"}],
            }
        ],
        "actions": [
            {
                "action_id": 14,
                "violations": True,
                "side_bad_touch_cards": [{"card_id": 35, "seat": 2, "hand_slot": 1}],
            }
        ],
    }
    current = deepcopy(approved)
    current["actions"][0]["side_bad_touch_cards"] = []
    result = card_belief_result(approved, current)

    output = io.StringIO()
    print_compact(result, output)

    # The human label explains the actual removed membership without JSON decoding.
    assert (
        "Clue Yellow to Cathy\n  Bad Touch:\n    Side: Card 1 (Y1) yes → no\n"
    ) in output.getvalue()
    assert len(result.differences) == 1


def test_report_formats_all_action_meanings_and_other_changed_fields_readably():
    """Apply concise formatting to every meaning and ordinary action field."""
    # Include familiar meanings alongside fields the formatter has never seen.
    approved = {
        "observer_seat": 0,
        "actions": [
            {
                "action_id": 32,
                "meaning_identities": {
                    name: ["Y5", "G5"]
                    for name in (
                        "immediate_play",
                        "delayed_play",
                        "five_save",
                        "two_save",
                        "critical_save",
                    )
                },
                "follows": False,
                "rules": {"good_touch": {"violations": True}},
                "new_fact": 0,
                "reason_names": ["first", "second"],
            }
        ],
    }
    current = deepcopy(approved)
    action = current["actions"][0]
    action["meaning_identities"] = {
        name: ["G5"] for name in action["meaning_identities"]
    }
    action.update(follows=True, new_fact=None, reason_names=["second"])
    action["rules"]["good_touch"]["violations"] = False

    output = io.StringIO()
    print_compact(card_belief_result(approved, current), output)

    # Each independent literal specifies presentation without consulting renderer maps.
    text = output.getvalue()
    for expected in (
        "  Meaning:\n",
        "    Play identities {Y5,G5} → {G5}\n",
        "    Delayed Play identities {Y5,G5} → {G5}\n",
        "    5 Save identities {Y5,G5} → {G5}\n",
        "    2 Save identities {Y5,G5} → {G5}\n",
        "    Critical Save identities {Y5,G5} → {G5}\n",
        "Follows: no → yes",
        "Good Touch: violates yes → no",
        "New fact: 0 → null",
        'Reason names: ["first", "second"] → ["second"]',
    ):
        assert expected in text
    assert not any(word in text for word in ("Path:", "CHANGED", "meaning_identities"))


def test_report_keeps_selected_action_verdicts_separate_from_catalogue_changes():
    """Name the selected canonical action even when catalogue positions disagree."""
    # The selected Alice clue occupied index zero before a different current clue did.
    approved = {"observer_seat": 4, "actions": [{"action_id": 32, "follows": True}]}
    current = {"observer_seat": 4, "actions": [{"action_id": 14, "follows": False}]}
    result = card_belief_result(approved, current)
    result.differences.extend(
        Diagnostic(
            mismatch, boundary=0, observer=4, context=current, selected_action=32
        )
        for mismatch in compare_value(
            {"follows": True}, {"follows": False}, "boundaries[0].actions[0]"
        )
    )

    output = io.StringIO()
    print_compact(result, output)

    # The played clue and candidate catalogue each retain their own changed verdict.
    text = output.getvalue()
    assert "Clue Yellow to Bob\n" in text
    assert "Selected action: Clue 5 to Alice\n  Follows: yes → no\n" in text
    assert text.count("Follows: yes → no") == 2
    assert "Action id: 32 → 14" in text


def test_report_never_mistakes_a_shifted_reference_for_a_removed_card():
    """Keep real membership changes distinct from moved reference-list positions."""
    # Removing Cathy shifts Donald to index zero; adding Emily creates a new member.
    cathy = {"card_id": 35, "seat": 2, "hand_slot": 1}
    donald = {"card_id": 36, "seat": 3, "hand_slot": 2}
    emily = {"card_id": 37, "seat": 4, "hand_slot": 3}
    approved = {
        "observer_seat": 0,
        "hands": [
            {
                "seat": seat,
                "cards": [
                    {
                        "card_id": card_id,
                        "hand_slot": slot,
                        "physical_identity": physical,
                    }
                ],
            }
            for seat, card_id, slot, physical in (
                (2, 35, 1, "Y1"),
                (3, 36, 2, "G1"),
                (4, 37, 3, "B1"),
            )
        ],
        "actions": [{"action_id": 14, "side_bad_touch_cards": [cathy, donald]}],
    }
    current = deepcopy(approved)
    current["actions"][0]["side_bad_touch_cards"] = [donald]
    result = card_belief_result(approved, current)
    output = io.StringIO()
    print_compact(result, output)

    # The old tail disappeared as an array position, but Donald remains a member.
    text = output.getvalue()
    assert "Side: Donald’s card 2 (G1) yes → no" not in text
    assert "35 → 36" in text and "<absent>" in text
    current["actions"][0]["side_bad_touch_cards"] = [cathy, donald, emily]
    output = io.StringIO()
    print_compact(card_belief_result(approved, current), output)
    assert "Side: Emily’s card 3 (B1) no → yes" in output.getvalue()


def test_report_names_a_selected_action_with_no_approved_catalogue_record():
    """Retain the selected action and its verdict when its expectation is absent."""
    # An empty approval catalogue leaves only the parent path for selected evidence.
    approved = {"observer_seat": 4, "actions": []}
    current = {"observer_seat": 4, "actions": []}
    result = card_belief_result(approved, current)
    result.differences = [
        Diagnostic(
            mismatch, boundary=0, observer=4, context=current, selected_action=32
        )
        for mismatch in compare_value(
            MISSING, {"follows": True, "violations": False}, "boundaries[0].actions"
        )
    ]

    output = io.StringIO()
    print_compact(result, output)

    # Missing catalogue position does not change the identity of the selected clue.
    text = output.getvalue()
    assert "Selected action: Clue 5 to Alice" in text
    assert '<absent> → {"follows": true, "violations": false}' in text


def test_report_labels_a_removed_sparse_meaning_record():
    """Keep familiar meaning labels when the whole optional record disappears."""
    # Sparse captures omit the parent record instead of retaining empty child fields.
    approved = {
        "observer_seat": 4,
        "actions": [
            {
                "action_id": 32,
                "meaning_identities": {
                    "immediate_play": ["Y5", "G5"],
                    "five_save": ["G5"],
                },
            }
        ],
    }
    current = deepcopy(approved)
    del current["actions"][0]["meaning_identities"]

    output = io.StringIO()
    print_compact(card_belief_result(approved, current), output)

    # The same vocabulary remains readable at both leaf and whole-record granularity.
    assert (
        "  Meaning:\n"
        "    Play identities {Y5,G5} → <absent>\n"
        "    5 Save identities {G5} → <absent>\n"
    ) in output.getvalue()
