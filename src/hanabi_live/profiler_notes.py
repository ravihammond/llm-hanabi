"""Format canonical profiler card meanings as ordinary Hanabi.live notes."""

from typing import Any


def format_card_note(card: dict[str, Any]) -> str:
    """Format reported candidates without interpreting convention meanings.

    Args:
        card: One card from the canonical semantic snapshot.

    Returns:
        Explicit upstream candidates with discardability or finesse markers.
    """
    # A selected prediction describes the owner's expected interpretation. The
    # observer's sight of the actual card cannot supply its discard marker.
    prediction = card.get("predicted_note")
    if prediction is not None:
        candidates = format_identities(set(prediction["identities"]))
        return (candidates if prediction["kind"] == "useful"
                else f"[trash][{candidates}]")

    # The HSM already chose these candidates; diagnostic meanings cannot add any.
    candidates = format_identities(set(card["note_identities"]))
    if not candidates:
        return "trash" if card["known_trash"] else ""

    # Existing canonical markers decorate the same selected identity group.
    if card["known_trash"]:
        return f"[trash][{candidates}]"
    finesse = bool(
        card["meanings"].get("finesse") or card.get("observed_finesse")
    )
    return f"[f][{candidates}]" if finesse else candidates


def format_identities(identities: set[str]) -> str:
    """Encode exact identity alternatives using existing note syntax.

    Args:
        identities: Explicit color-and-rank codes from established meanings.

    Returns:
        Comma-separated color-and-rank pairs, with HSM white displayed as purple.
    """
    # Preserve exact alternatives while ordering each rank in familiar live colours.
    return ",".join(
        f"{display}{rank}"
        for rank in range(1, 6)
        for color, display in zip("RYGWB", "rygpb")
        if f"{color}{rank}" in identities
    )
