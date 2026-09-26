"""Format canonical profiler card meanings as ordinary Hanabi.live notes."""

from typing import Any

from rl.hsm_profiler import snapshot_display


def format_card_note(card: dict[str, Any]) -> str:
    """Format reported candidates without interpreting convention meanings.

    Args:
        card: One card from the canonical semantic snapshot.

    Returns:
        Explicit displayed candidates with the existing finesse marker.
    """
    # A definite trash verdict already supplies the complete ordinary note.
    if card["known_trash"]:
        return "trash"

    # Ordinary live notes can express established identities, not dependencies.
    notes = [
        note
        for note in snapshot_display.card_notes(card)
        if note["label"] not in {"Grounded", "Trash"}
        and "condition" not in note
    ]
    identities = {
        identity
        for note in notes
        for identity in note["possibilities"].split(",")
    }

    # One candidate group preserves alternatives in the existing live parser.
    candidates = format_identities(identities)
    if not candidates:
        return ""
    finesse = any(note["label"] == "Finesse" for note in notes)
    return f"[f][{candidates}]" if finesse else candidates


def format_identities(identities: set[str]) -> str:
    """Encode exact identity alternatives using existing note syntax.

    Args:
        identities: Explicit color-and-rank codes from established meanings.

    Returns:
        Comma-separated color-and-rank pairs, with HSM white displayed as purple.
    """
    return ",".join(
        f"{display}{rank}"
        for rank in range(1, 6)
        for color, display in zip("RYGWB", "rygpb")
        if f"{color}{rank}" in identities
    )
