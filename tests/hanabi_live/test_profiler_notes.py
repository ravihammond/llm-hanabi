"""Compact ordinary notes from the profiler's reported identity candidates."""

import pytest


@pytest.mark.parametrize(
    ("notes", "expected"),
    [
        ([{"label": "Grounded", "identity_mask": 33554431}], ""),
        ([{"label": "Good Touch", "identity_mask": 1082401}], "rygpb1"),
        ([{"label": "Good Touch", "identity_mask": 1081377}], "rypb1"),
        ([{"label": "Good Touch", "identity_mask": 65}], "r1,y2"),
        ([{"label": "Trash", "identity_mask": 1024}], ""),
        ([{"label": "Finesse", "identity_mask": 33}], "[f] [ry1]"),
        (
            [
                {"label": "Good Touch", "identity_mask": 33},
                {"label": "Play", "identity_mask": 1},
            ],
            "ry1",
        ),
        ([{"label": "Future positive meaning", "identity_mask": 32768}], "p1"),
        (
            [
                {"label": "Good Touch", "identity_mask": 1},
                {"label": "Play", "identity_mask": 64},
                {"label": "Finesse", "identity_mask": 0},
            ],
            "r1,y2",
        ),
    ],
)
def test_reported_candidates_become_compact_card_notes(
    notes, expected
) -> None:
    """Preserve the report's exact alternatives without extra interpretation.

    Args:
        notes: Established profiler meanings attached to one card.
        expected: Their compact ordinary-note representation.
    """
    from hanabi_live.profiler_notes import format_card_note

    # Established meanings share one union before the compact note is printed.
    assert format_card_note({"notes": notes, "known_trash": False}) == expected


def test_known_trash_overrides_candidates_and_finesse() -> None:
    """Only the report's definite known-trash predicate produces a trash note."""
    from hanabi_live.profiler_notes import format_card_note

    # A definite discardable card does not retain an obsolete finesse marker.
    assert (
        format_card_note(
            {
                "known_trash": True,
                "notes": [{"label": "Finesse", "identity_mask": 33}],
            }
        )
        == "trash"
    )


@pytest.mark.parametrize("established_mask", [0, 64])
def test_conditional_finesse_does_not_become_an_ordinary_note(
    established_mask: int,
) -> None:
    """Keep waiting explanations out of ordinary card candidates.

    Args:
        established_mask: An independent established Play identity, if present.
    """
    from hanabi_live.profiler_notes import format_card_note

    # R1 remains conditional on another card's response and is not a promise.
    notes = [
        {
            "label": "Conditional Finesse",
            "identity_mask": 1,
            "possibilities": "R1",
            "condition": {
                "kind": "non_response",
                "card_id": 17,
                "seat": 2,
                "hand_slot": 3,
            },
        },
        {"label": "Play", "identity_mask": established_mask},
    ]

    # A separate established identity still survives the ordinary-note export.
    expected = "y2" if established_mask else ""
    assert format_card_note({"notes": notes, "known_trash": False}) == expected
