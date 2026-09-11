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
def test_reported_candidates_become_compact_card_notes(notes, expected) -> None:
    """Preserve the report's exact alternatives without extra interpretation."""
    from hanabi_live.profiler_notes import format_card_note

    assert format_card_note({"notes": notes, "known_trash": False}) == expected


def test_known_trash_overrides_candidates_and_finesse() -> None:
    """Only the report's definite known-trash predicate produces a trash note."""
    from hanabi_live.profiler_notes import format_card_note

    assert (
        format_card_note(
            {
                "known_trash": True,
                "notes": [{"label": "Finesse", "identity_mask": 33}],
            }
        )
        == "trash"
    )
