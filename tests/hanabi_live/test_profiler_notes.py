"""Compact ordinary notes from the profiler's canonical identity sets."""

import pytest


@pytest.mark.parametrize(
    ("meanings", "expected"),
    [
        ({}, ""),
        ({"good_touch": ["R1", "Y1", "G1", "W1", "B1"]}, "rygpb1"),
        ({"good_touch": ["R1", "Y1", "W1", "B1"]}, "rypb1"),
        ({"good_touch": ["R1", "Y2"]}, "r1,y2"),
        ({"trash": ["G1"]}, ""),
        ({"finesse": ["R1", "Y1"]}, "[f] [ry1]"),
        (
            {"good_touch": ["R1", "Y1"], "play": ["R1"]},
            "ry1",
        ),
        ({"future_positive_meaning": ["W1"]}, "p1"),
        (
            {"good_touch": ["R1"], "play": ["Y2"], "finesse": []},
            "r1,y2",
        ),
    ],
)
def test_reported_candidates_become_compact_card_notes(meanings, expected) -> None:
    """Preserve the report's exact alternatives without extra interpretation.

    Args:
        meanings: Established profiler meanings attached to one card.
        expected: Their compact ordinary-note representation.
    """
    from hanabi_live.profiler_notes import format_card_note

    # Grounded possibilities stay separate from the union of established meanings.
    card = {"grounded": ["R1", "Y2"], "meanings": meanings, "known_trash": False}
    assert format_card_note(card) == expected


def test_known_trash_overrides_candidates_and_finesse() -> None:
    """Only the report's definite known-trash predicate produces a trash note."""
    from hanabi_live.profiler_notes import format_card_note

    # A definite discardable card does not retain an obsolete finesse marker.
    assert (
        format_card_note(
            {
                "known_trash": True,
                "meanings": {"finesse": ["R1", "Y1"]},
            }
        )
        == "trash"
    )


@pytest.mark.parametrize("established", [[], ["Y2"]])
def test_conditional_finesse_does_not_become_an_ordinary_note(
    established: list[str],
) -> None:
    """Keep waiting explanations out of ordinary card candidates.

    Args:
        established: An independent established Play identity, if present.
    """
    from hanabi_live.profiler_notes import format_card_note

    # R1 remains conditional on another card's response and is not a promise.
    conditions = [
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
    ]

    # A separate established identity still survives the ordinary-note export.
    card = {
        "meanings": {"play": established},
        "conditions": conditions,
        "known_trash": False,
    }
    assert format_card_note(card) == ("y2" if established else "")
