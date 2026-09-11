"""Format completed profiler beliefs as ordinary Hanabi.live card notes."""

from typing import Any


def format_card_note(belief: dict[str, Any]) -> str:
    """Format reported candidates without interpreting convention meanings.

    Args:
        belief: One card's structured profiler belief.

    Returns:
        Exact compact candidates, optionally carrying the finesse marker.
    """
    if belief["known_trash"]:
        return "trash"
    identity_mask = 0
    finesse = False
    for note in belief["notes"]:
        if note["label"] in {"Grounded", "Trash"}:
            continue
        mask = int(note["identity_mask"])
        identity_mask |= mask
        finesse |= note["label"] == "Finesse" and mask != 0
    candidates = format_identity_mask(identity_mask)
    if not candidates:
        return ""
    return f"[f] [{candidates}]" if finesse else candidates


def format_identity_mask(identity_mask: int) -> str:
    """Encode exact identity alternatives using existing note syntax.

    Args:
        identity_mask: Profiler identities in color-major, rank-minor order.

    Returns:
        Comma-separated rank groups, with HSM white displayed as purple.
    """
    groups = []
    for rank_index in range(5):
        colors = "".join(
            color
            for color_index, color in enumerate("rygpb")
            if identity_mask & (1 << (color_index * 5 + rank_index))
        )
        if colors:
            groups.append(f"{colors}{rank_index + 1}")
    return ",".join(groups)
