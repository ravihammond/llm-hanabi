"""Describe changed action evidence with concise, unambiguous labels."""

from copy import deepcopy
import io

from rl.hgroup_verifier.report import print_compact
from rl.hgroup_verifier.command import Diagnostic
from rl.hgroup_verifier.comparison import MISSING, compare_value
from tests.src.rl.hgroup_verifier.test_card_belief_output import card_belief_result


def test_report_names_alice_and_bob_play_meanings_without_catalogue_noise():
    """Show the requested clue headings and compact changed play identities."""
    # Emily's Alice clue and Alice's Bob clue share an ID but have different meanings.
    examples = (
        (4, ["Y5", "G5"], ["G5"], "Clue 5 to Alice\nPlay: {Y5,G5} → {G5}\n"),
        (0, ["G5", "W5"], ["W5"], "Clue 5 to Bob\nPlay: {G5,W5} → {W5}\n"),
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
        "Clue Yellow to Cathy\n" "Side bad touch on Cathy’s card 1 (Y1): yes → no\n"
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
        "Play: {Y5,G5} → {G5}",
        "Delayed Play: {Y5,G5} → {G5}",
        "5 Save: {Y5,G5} → {G5}",
        "2 Save: {Y5,G5} → {G5}",
        "Critical Save: {Y5,G5} → {G5}",
        "Follows: false → true",
        "Rules · Good touch · Violations: true → false",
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
    assert "Selected action: Clue 5 to Alice\nFollows: true → false\n" in text
    assert text.count("Follows: true → false") == 2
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
    assert "Side bad touch on Donald’s card 2 (G1): yes → no" not in text
    assert "35 → 36" in text and "<absent>" in text
    current["actions"][0]["side_bad_touch_cards"] = [cathy, donald, emily]
    output = io.StringIO()
    print_compact(card_belief_result(approved, current), output)
    assert "Side bad touch on Emily’s card 3 (B1): no → yes" in output.getvalue()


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
        "Meaning identities: {Play: {Y5,G5}, 5 Save: {G5}} → <absent>"
    ) in output.getvalue()
