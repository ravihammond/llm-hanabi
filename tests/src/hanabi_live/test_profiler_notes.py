"""Explicit ordinary notes from the profiler's canonical identity sets."""

from copy import deepcopy

import pytest


@pytest.mark.parametrize(("meaning", "identities", "discardable", "expected"), (
    ("good_touch", ["W5"], False, "p5"),
    ("duplicated", ["R2"], True, "[trash][r2]"),
    ("trash", ["W1"], True, "[trash][p1]"),
))
def test_receiver_notes_use_the_canonical_disposition(
    meaning, identities, discardable, expected,
):
    """Format receiver beliefs from the ordinary upstream card fields.

    Args:
        meaning: Upstream classification of the receiver's interpretation.
        identities: Its explicit current identity alternatives.
        discardable: Upstream verdict that all possibilities are expendable.
        expected: Ordinary live-note syntax for that canonical interpretation.
    """
    from hanabi_live.profiler_notes import format_card_note

    # The adapter presents the owner facts without reinterpreting visible cards.
    card = {
        "meanings": {meaning: identities}, "note_identities": identities,
        "known_trash": discardable,
    }
    assert format_card_note(card) == expected


def test_same_rank_candidates_repeat_the_rank_for_each_colour() -> None:
    """Separate every possible card identity with a comma."""
    from hanabi_live.profiler_notes import format_card_note

    card = {
        "meanings": {"good_touch": ["R3", "Y3", "G3"]},
        "note_identities": ["R3", "Y3", "G3"],
        "known_trash": False,
    }

    # Each supplied alternative remains explicit in the existing parser syntax.
    assert format_card_note(card) == "r3,y3,g3"


@pytest.mark.parametrize(
    ("meanings", "identities", "expected"),
    [
        ({}, [], ""),
        ({}, ["R1", "Y1", "G1", "W1", "B1"], "r1,y1,g1,p1,b1"),
        ({}, ["R1", "Y1", "W1", "B1"], "r1,y1,p1,b1"),
        ({}, ["R1", "Y2"], "r1,y2"),
        ({}, ["R4", "R1", "R2"], "r1,r2,r4"),
        ({"trash": ["G1"]}, [], ""),
        ({"finesse": ["R1", "Y1"]}, ["R1", "Y1"], "[f][r1,y1]"),
        (
            {"good_touch": ["R1", "Y1"], "play": ["R1"]},
            ["R1", "Y1"],
            "r1,y1",
        ),
        ({"future_positive_meaning": ["W1"]}, [], ""),
        (
            {"good_touch": ["R1"], "play": ["Y2"], "finesse": []},
            ["R1"],
            "r1",
        ),
    ],
)
def test_reported_candidates_become_explicit_card_notes(
    meanings, identities, expected,
) -> None:
    """Preserve the report's exact alternatives without extra interpretation.

    Args:
        meanings: Established profiler meanings attached to one card.
        identities: Explicit compact-note alternatives selected upstream.
        expected: Their explicit ordinary-note representation.
    """
    from hanabi_live.profiler_notes import format_card_note

    # Diagnostics cannot expand or replace the already selected compact identities.
    card = {
        "grounded": ["R1", "Y2"], "meanings": meanings,
        "note_identities": identities, "known_trash": False,
    }
    assert format_card_note(card) == expected


def test_known_trash_overrides_candidates_and_finesse() -> None:
    """Only the report's definite known-trash predicate produces a trash note."""
    from hanabi_live.profiler_notes import format_card_note

    # A definite discardable card does not retain an obsolete finesse marker.
    assert (
        format_card_note(
            {
                "known_trash": True,
                "note_identities": [],
                "meanings": {"finesse": ["R1", "Y1"]},
                "conditions": [
                    {
                        "meaning": "finesse",
                        "identities": ["G2"],
                        "condition": {
                            "kind": "non_response",
                            "card_id": 17,
                            "seat": 2,
                            "hand_slot": 3,
                        },
                    },
                ],
            }
        )
        == "trash"
    )


@pytest.mark.parametrize(
    ("meanings", "identities", "expected"),
    [
        ({}, [], ""),
        ({"play": ["Y1"]}, ["Y1"], "y1"),
        ({"finesse": ["R2"]}, ["R2"], "[f][r2]"),
    ],
)
def test_conditional_finesse_preserves_only_established_live_meanings(
    meanings: dict[str, list[str]],
    identities: list[str],
    expected: str,
) -> None:
    """Suppress conditional identities without hiding independent established ones.

    Args:
        meanings: Independent established meanings on the conditional card.
        identities: Independently supplied upstream compact-note candidates.
        expected: Ordinary note containing only those established identities.
    """
    from hanabi_live.profiler_notes import format_card_note

    # G2 depends on another player's response and cannot become a live candidate.
    conditions = [
        {
            "meaning": "finesse",
            "identities": ["G2"],
            "condition": {
                "kind": "non_response",
                "card_id": 17,
                "seat": 2,
                "hand_slot": 3,
            },
        },
    ]

    # A separate established identity still survives the ordinary-note export.
    card = {
        "meanings": meanings,
        "note_identities": identities,
        "conditions": conditions,
        "known_trash": False,
    }
    assert format_card_note(card) == expected


def test_multiple_finesse_conditions_leave_only_established_candidates() -> None:
    """Keep conditional candidates separate from an independent Play identity."""
    from hanabi_live.profiler_notes import format_card_note

    # Independent Play evidence must not acquire either finesse condition.
    card = {
        "meanings": {"play": ["Y2"]},
        "note_identities": ["Y2"],
        "known_trash": False,
        "conditions": [
            {
                "meaning": "finesse",
                "identities": ["R1"],
                "condition": {
                    "kind": "non_response",
                    "card_id": 17,
                    "seat": 2,
                    "hand_slot": 3,
                },
            },
            {
                "meaning": "finesse",
                "identities": ["W1"],
                "condition": {
                    "kind": "non_response",
                    "card_id": 18,
                    "seat": 3,
                    "hand_slot": 2,
                },
            },
        ],
    }

    # Neither conditional identity becomes established through live formatting.
    assert format_card_note(card) == "y2"


def test_established_waiting_finesse_keeps_its_live_marker() -> None:
    """Keep established G2 visible while its G1 prerequisite is still missing."""
    from hanabi_live.profiler_notes import format_card_note

    # Readiness describes when to play, independently of the established meaning.
    card = {
        "meanings": {"finesse": ["G2"]},
        "note_identities": ["G2"],
        "ready": {"finesse": []},
        "known_trash": False,
        "conditions": [],
    }
    assert format_card_note(card) == "[f][g2]"


@pytest.mark.parametrize(
    ("observed", "meanings", "identities", "known_trash", "expected"),
    [
        (None, {}, [], False, ""),
        (["W1"], {}, ["W1"], False, "[f][p1]"),
        (["W1"], {"play": ["Y2"]}, ["W1", "Y2"], False, "[f][p1,y2]"),
        (None, {"play": ["Y2"]}, ["Y2"], False, "y2"),
        (["W1"], {"finesse": ["R2"]}, ["W1", "R2"], False, "[f][p1,r2]"),
        (["W1"], {"play": ["Y2"]}, ["Y2"], True, "[trash][y2]"),
    ],
)
def test_observed_finesse_keeps_owner_knowledge_separate(
    observed, meanings, identities, known_trash, expected,
) -> None:
    """Format certified observations without promoting conditional owner beliefs.

    Args:
        observed: Certified identities on the canonical card, or absent evidence.
        meanings: Independent established meanings belonging to the owner.
        identities: Compact identities already selected by the HSM observer.
        known_trash: Whether the canonical card has a definite trash verdict.
        expected: Ordinary note after combining only established evidence.
    """
    from hanabi_live.profiler_notes import format_card_note

    # Visible W1 alone cannot supply a note without a recorded observation.
    card = {
        "card_id": 19, "physical_identity": "W1", "hand_slot": 3,
        "meanings": meanings, "known_trash": known_trash,
        "note_identities": identities,
        "ready": {"finesse": []},
        "conditions": [{
            "meaning": "finesse", "identities": ["W1", "G2"],
            "condition": {
                "kind": "non_response", "card_id": 18, "seat": 3, "hand_slot": 3,
            },
        }],
    }
    if observed is not None:
        card["observed_finesse"] = observed
    original = deepcopy(card)

    assert format_card_note(card) == expected
    assert card == original
