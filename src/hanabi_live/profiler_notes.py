"""Format canonical profiler card meanings as ordinary Hanabi.live notes."""

from typing import Any

from rl.hsm_profiler import snapshot_display


def format_card_note(card: dict[str, Any]) -> str:
    """Format reported candidates without interpreting convention meanings.

    Args:
        card: One card from the canonical semantic snapshot.

    Returns:
        Compact displayed candidates with the existing finesse marker.
    """
    # A definite trash verdict already supplies the complete ordinary note.
    if card["known_trash"]:
        return "trash"

    # Both viewers use the same paired presentation evidence from the report.
    notes = [
        note
        for note in snapshot_display.card_notes(card)
        if note["label"] not in {"Grounded", "Trash"}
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
        Comma-separated rank groups, with HSM white displayed as purple.
    """
    # Read one rank at a time so matching colors stay together in the note.
    groups = []
    for rank in range(1, 6):
        colors = "".join(
            display
            for color, display in zip("RYGWB", "rygpb")
            if f"{color}{rank}" in identities
        )
        if colors:
            groups.append(f"{colors}{rank}")
    return ",".join(groups)
