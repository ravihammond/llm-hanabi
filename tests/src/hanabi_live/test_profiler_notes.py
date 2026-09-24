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
        ({"finesse": ["R1", "Y1"]}, "[f][ry1]"),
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
def test_conditional_finesse_exports_only_the_marker_and_candidates(
    established: list[str],
) -> None:
    """Keep response-condition prose out of ordinary Hanabi.live card notes.

    Args:
        established: An independent established Play identity, if present.
    """
    from hanabi_live.profiler_notes import format_card_note

    # R1 remains conditional even though the viewer marks the finesse position.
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
    expected = "[f][r1,y2]" if established else "[f][r1]"
    assert format_card_note(card) == expected


def test_multiple_finesse_conditions_export_only_their_candidates() -> None:
    """Keep every candidate while omitting explanatory prose from the live note."""
    from hanabi_live.profiler_notes import format_card_note

    # Independent Play evidence must not acquire either finesse condition.
    card = {
        "meanings": {"play": ["Y2"]},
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

    # One bracketed union feeds the viewer without exporting condition details.
    assert format_card_note(card) == "[f][rp1,y2]"
