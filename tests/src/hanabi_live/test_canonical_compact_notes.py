"""Keep compact live notes faithful to upstream canonical identity choices."""

from hanabi_live.profiler_notes import format_card_note
from rl.hsm_profiler.snapshot_display import card_notes


def test_discardable_duplicate_keeps_its_supported_identity() -> None:
    """Show Cathy's retained R3 without importing diagnostic R2 alternatives."""
    # The HSM has already selected the supported duplicate for this compact note.
    card = {
        "physical_identity": "R3",
        "grounded": ["R2", "R3", "R4", "R5"],
        "meanings": {
            "good_touch": [], "play": ["R3"], "duplicated": ["R3"],
            "trash": ["R2"], "finesse": [],
        },
        "note_identities": ["R3"],
        "known_trash": True,
    }

    # Discardability supplies a marker, while the identity remains visible.
    assert format_card_note(card) == "[trash][r3]"


def test_diagnostic_categories_remain_complete_beside_the_compact_note() -> None:
    """Keep terminal diagnostics broad while the live note uses selected support."""
    # The canonical snapshot supplies both purposes without asking either to infer.
    card = {
        "grounded": ["R2", "R3", "R4", "R5"],
        "meanings": {
            "good_touch": [], "play": ["R3"], "duplicated": ["R3"],
            "trash": ["R2"], "finesse": [],
        },
        "note_identities": ["R3"],
        "known_trash": True,
    }

    # Terminal labels retain every diagnostic identity, including unsupported R2.
    notes = {note["label"]: note["possibilities"] for note in card_notes(card)}
    assert notes == {
        "Grounded": "R2,R3,R4,R5", "Play": "R3", "Duplicated": "R3",
        "Trash": "R2",
    }
    assert format_card_note(card) == "[trash][r3]"
