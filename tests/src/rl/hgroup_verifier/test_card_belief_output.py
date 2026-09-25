"""Describe changed card beliefs through the public verifier report."""

from copy import deepcopy
import io

import pytest

from rl.hgroup_verifier.command import Diagnostic, GameResult
from rl.hgroup_verifier.comparison import compare_value
from rl.hgroup_verifier.report import print_compact


def alice_snapshot(card_fields):
    """Place supplied literal beliefs on Alice's recorded green five.

    Args:
        card_fields: Belief or auxiliary fields varied by the scenario.

    Returns:
        One boundary with an independently identified card in Alice's hand.
    """
    # Keep repeated owner and physical-card context fixed while each test states its facts.
    card = {"card_id": 35, "hand_slot": 0, "physical_identity": "G5", **card_fields}
    return {"observer_seat": 0, "hands": [{"seat": 0, "cards": [card]}]}


def card_belief_result(approved, current, boundary=0):
    """Compare literal snapshots without replaying an approved game.

    Args:
        approved: Recorded boundary containing the reviewed beliefs.
        current: Current boundary containing newly calculated beliefs.
        boundary: Completed-action count for both snapshots.

    Returns:
        Report input holding the real comparator's complete evidence.
    """
    # Supply ordinary production records; only the expensive replay is unnecessary.
    return GameResult(
        name="beliefs.json",
        game={
            "num_players": 5,
            "game_seed": 0,
            "actions": [28] * boundary,
            "boundaries": [{}] * boundary + [approved],
        },
        current_boundaries={boundary: current},
        differences=[
            Diagnostic(
                mismatch,
                boundary=boundary,
                observer=current.get("observer_seat", 0),
                context=current,
            )
            for mismatch in compare_value(approved, current, f"boundaries[{boundary}]")
        ],
    )


def test_report_names_card_and_changed_beliefs_without_indentation():
    """Show the agreed three belief rows below the affected card's identity."""
    # Give the reporter literal reviewed and current beliefs for Alice's green five.
    approved = {
        "observer_seat": 0,
        "hands": [
            {
                "seat": 0,
                "cards": [
                    {
                        "card_id": 35,
                        "hand_slot": 0,
                        "physical_identity": "G5",
                        "meanings": {"good_touch": ["Y5", "G5"], "play": ["Y5", "G5"]},
                        "ready": {"play": ["Y5", "G5"]},
                    }
                ],
            }
        ],
    }
    current = deepcopy(approved)
    card = current["hands"][0]["cards"][0]
    card["meanings"] = {"good_touch": ["G5"], "play": ["G5"]}
    card["ready"] = {"play": ["G5"]}

    output = io.StringIO()
    print_compact(card_belief_result(approved, current), output)

    # These words and spaces are the user-approved presentation, not JSON paths.
    assert (
        "Card Beliefs\n\nAlice card 0 (G5)\n"
        "Good Touch: {Y5,G5} → {G5}\n"
        "Play meaning: {Y5,G5} → {G5}\n"
        "Ready to play: {Y5,G5} → {G5}\n"
    ) in output.getvalue()
    assert all(not line.startswith(" ") for line in output.getvalue().splitlines())


def test_report_preserves_identity_order_and_distinguishes_literal_values():
    """Keep duplicate identities and every literal type visible in changed beliefs."""
    # Cover literal distinctions in one card so no renderer can silently coerce them.
    approved = alice_snapshot(
        {
            "grounded": ["G5", "Y5", "G5"],
            "meanings": {
                "good_touch": [],
                "play": None,
                "prompt": False,
                "five_save": [],
                "two_save": [None],
            },
            "details": ["alpha"],
        }
    )
    current = deepcopy(approved)
    card = current["hands"][0]["cards"][0]
    card["grounded"] = ["G5", "Y5"]
    card["meanings"] = {
        "good_touch": None,
        "play": False,
        "prompt": 0,
        "finesse": [],
        "two_save": ["G5"],
    }
    card["details"] = ["beta"]
    result = card_belief_result(approved, current)

    output = io.StringIO()
    print_compact(result, output)

    # Braces belong only to identity fields, while absent and typed values stay distinct.
    text = output.getvalue()
    assert (
        "Grounded: {G5,Y5,G5} → {G5,Y5}\n"
        "Good Touch: {} → null\n"
        "Play meaning: null → false\n"
        "Prompt: false → 0\n"
        "Finesse: <absent> → {}\n"
        "5 Save: {} → <absent>\n"
        "2 Save: [null] → {G5}\n"
    ) in text
    assert '["alpha"] → ["beta"]' in text
    assert "{alpha}" not in text
    assert len(result.differences) == 8
    assert all(not line.startswith(" ") for line in output.getvalue().splitlines())


def test_report_places_card_beliefs_before_action_differences():
    """Present existing hand beliefs before the candidate actions they explain."""
    # The real comparator encounters actions first, as current captures do.
    approved = {
        "observer_seat": 0,
        "actions": [
            {"action_id": 32, "meaning_identities": {"immediate_play": ["Y5"]}}
        ],
        "hands": [
            {
                "seat": 1,
                "cards": [
                    {
                        "card_id": 35,
                        "hand_slot": 0,
                        "physical_identity": "G5",
                        "meanings": {"play": ["Y5", "G5"]},
                    }
                ],
            }
        ],
    }
    current = deepcopy(approved)
    current["actions"][0]["meaning_identities"]["immediate_play"] = ["G5"]
    current["hands"][0]["cards"][0]["meanings"]["play"] = ["G5"]
    result = card_belief_result(approved, current)
    assert result.differences[0].mismatch.coordinates[2] == "actions"

    output = io.StringIO()
    print_compact(result, output)

    # A reader sees the affected card before considering any changed clue meaning.
    text = output.getvalue()
    assert text.index("Card Beliefs") < text.index("Bob card 0 (G5)")
    assert text.index("Bob card 0 (G5)") < text.index("\nActions\n")
    assert text.index("\nActions\n") < text.index("Clue 5 to Bob")


def test_report_collects_noncontiguous_differences_at_their_first_boundary():
    """Print each boundary once even when its diagnostics arrive separately."""
    # Start with two belief changes that can arrive on either side of another turn.
    approved = {
        "observer_seat": 0,
        "hands": [
            {
                "seat": 0,
                "cards": [
                    {
                        "card_id": 35,
                        "hand_slot": 0,
                        "physical_identity": "G5",
                        "grounded": ["Y5", "G5"],
                        "meanings": {"play": ["Y5", "G5"]},
                    }
                ],
            }
        ],
    }
    current = deepcopy(approved)
    current["hands"][0]["cards"][0]["grounded"] = ["G5"]
    current["hands"][0]["cards"][0]["meanings"]["play"] = ["G5"]
    result = card_belief_result(approved, current, boundary=1)
    opening = card_belief_result(approved, current)
    result.game["boundaries"][0] = approved
    result.current_boundaries[0] = current
    result.differences.insert(1, opening.differences[0])

    output = io.StringIO()
    print_compact(result, output)

    # Preserve first-seen turn order, but finish all its evidence before the next turn.
    text = output.getvalue()
    assert text.count("Turn 2 (boundary 1)") == 1
    assert text.count("Turn 1 (boundary 0)") == 1
    assert text.count("uv run hanabi-live") == 2
    assert text.index("Turn 2 (boundary 1)") < text.index("Play meaning:")
    assert text.index("Play meaning:") < text.index("Turn 1 (boundary 0)")


def test_report_orders_recorded_owners_and_slots_from_the_acting_player():
    """Follow table order without mistaking snapshot array positions for seats."""
    # Store seats and slots out of order so the display must use recorded identities.
    approved = {
        "observer_seat": 4,
        "hands": [
            {
                "seat": 0,
                "cards": [
                    {
                        "card_id": 70,
                        "hand_slot": 3,
                        "physical_identity": "Y5",
                        "grounded": ["Y5", "G5"],
                    }
                ],
            },
            {
                "seat": 4,
                "cards": [
                    {
                        "card_id": 31,
                        "hand_slot": 2,
                        "physical_identity": "G5",
                        "grounded": ["Y5", "G5"],
                    },
                    {
                        "card_id": 35,
                        "hand_slot": 0,
                        "physical_identity": "G5",
                        "grounded": ["Y5", "G5"],
                    },
                ],
            },
        ],
    }
    current = deepcopy(approved)
    for hand in current["hands"]:
        for card in hand["cards"]:
            card["grounded"] = [card["physical_identity"]]

    output = io.StringIO()
    print_compact(card_belief_result(approved, current), output)

    # Emily acts first, then Alice; Emily's cards keep their recorded slot order.
    text = output.getvalue()
    assert text.index("Emily card 0 (G5)") < text.index("Emily card 2 (G5)")
    assert text.index("Emily card 2 (G5)") < text.index("Alice card 3 (Y5)")
    assert "Alice card 0" not in text
    assert "Bob card" not in text


def test_report_orders_card_meanings_using_profiler_vocabulary():
    """Retain the profiler's meaning order with the requested play label overrides."""
    # Deliberately reverse the meaning keys so their storage order cannot dictate UI order.
    meanings = {
        "trash": ["Y5", "G5"],
        "critical_save": ["Y5", "G5"],
        "two_save": ["Y5", "G5"],
        "five_save": ["Y5", "G5"],
        "finesse": ["Y5", "G5"],
        "prompt": ["Y5", "G5"],
        "play": ["Y5", "G5"],
        "good_touch": ["Y5", "G5"],
    }
    approved = alice_snapshot(
        {
            "grounded": ["Y5", "G5"],
            "meanings": meanings,
            "ready": {
                "finesse": ["Y5", "G5"],
                "prompt": ["Y5", "G5"],
                "play": ["Y5", "G5"],
            },
        }
    )
    current = deepcopy(approved)
    card = current["hands"][0]["cards"][0]
    card["grounded"] = ["G5"]
    card["meanings"] = {name: ["G5"] for name in meanings}
    card["ready"] = {name: ["G5"] for name in ("finesse", "prompt", "play")}

    output = io.StringIO()
    print_compact(card_belief_result(approved, current), output)

    # Spell out the expected vocabulary independently from the production label table.
    assert (
        "Alice card 0 (G5)\n"
        "Grounded: {Y5,G5} → {G5}\n"
        "Good Touch: {Y5,G5} → {G5}\n"
        "Play meaning: {Y5,G5} → {G5}\n"
        "Prompt: {Y5,G5} → {G5}\n"
        "Finesse: {Y5,G5} → {G5}\n"
        "5 Save: {Y5,G5} → {G5}\n"
        "2 Save: {Y5,G5} → {G5}\n"
        "Critical Save: {Y5,G5} → {G5}\n"
        "Trash: {Y5,G5} → {G5}\n"
        "Ready to play: {Y5,G5} → {G5}\n"
        "Ready Prompt: {Y5,G5} → {G5}\n"
        "Ready Finesse: {Y5,G5} → {G5}\n"
    ) in output.getvalue()


@pytest.mark.parametrize(
    ("scenario", "evidence", "forbidden"),
    [
        ("removed", ("Alice card 0 (G5)", "<absent>", '"card_id": 35'), None),
        ("seat", ("Hands · item 0 · Seat", "<absent>", '["Y5", "G5"]'), "Alice card"),
        ("hand_slot", ("Hand slot", "<absent>", '["Y5", "G5"]'), "Alice card"),
        ("card_id", ("Card id", "<absent>", '["Y5", "G5"]'), "Alice card"),
        ("physical_identity", ("Physical identity", "<absent>", '"G5"'), "Alice card"),
        ("replacement", ("Card id", "35 → 36", '"G5" → "Y5"'), "Alice card"),
        ("malformed", ('"card_id": 35', "→ null"), "Alice card"),
        (
            "removed_field",
            ("Alice card 0 (Y5)", "{Y5,G5} → <absent>"),
            "Alice card 0 (G5)",
        ),
    ],
)
def test_report_uses_available_card_evidence_without_inventing_identity(
    scenario, evidence, forbidden
):
    """Identify a removed card honestly and keep unavailable records explicit.

    Args:
        scenario: Removed, incomplete, replaced, or malformed recorded card.
        evidence: Literal facts that must remain visible in the report.
        forbidden: Invented or misleading card heading that must not appear.
    """
    # Use an independently recorded card so fallback behavior has exact source facts.
    approved = alice_snapshot({"grounded": ["Y5", "G5"]})
    current = deepcopy(approved)
    hand = current["hands"][0]
    card = hand["cards"][0]
    card["grounded"] = ["G5"]
    if scenario == "removed":
        hand["cards"] = []
    elif scenario == "malformed":
        hand["cards"][0] = None
    elif scenario == "replacement":
        card.update(card_id=36, physical_identity="Y5")
    elif scenario == "removed_field":
        del card["grounded"]
        card["physical_identity"] = "Y5"
    elif scenario == "seat":
        del hand["seat"]
    else:
        del card[scenario]

    output = io.StringIO()
    print_compact(card_belief_result(approved, current), output)

    # An unavailable identity must never erase the underlying compared values.
    text = output.getvalue()
    assert all(item in text for item in evidence)
    if forbidden:
        assert forbidden not in text
