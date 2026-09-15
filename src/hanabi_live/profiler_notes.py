"""Format canonical profiler card meanings as ordinary Hanabi.live notes."""

from typing import Any


def format_card_note(card: dict[str, Any]) -> str:
    """Format reported candidates without interpreting convention meanings.

    Args:
        card: One card from the canonical semantic snapshot.

    Returns:
        Exact compact candidates, optionally carrying the finesse marker.
    """
    # A definite trash verdict already supplies the complete ordinary note.
    if card["known_trash"]:
        return "trash"

    # Established meanings supply candidates; separate conditions stay explanatory.
    meanings = card["meanings"]
    identities = {
        identity
        for meaning, candidates in meanings.items()
        if meaning != "trash"
        for identity in candidates
    }

    # Export the remaining established meanings through the existing syntax.
    candidates = format_identities(identities)
    if not candidates:
        return ""
    return f"[f] [{candidates}]" if meanings.get("finesse") else candidates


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
