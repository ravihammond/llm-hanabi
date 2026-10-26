"""Shared roster selections for live process setup."""


def _has_remote_human(payload: dict) -> bool:
    """Return whether the roster requires a remote participant route."""
    return any(
        player.get("type") == "human" and player.get("location") == "remote"
        for player in payload["roster_players"]
    )


def _has_bot_player(payload: dict) -> bool:
    """Return whether any configured roster player is a bot."""
    return any(player.get("type") == "bot" for player in payload["roster_players"])


def _willflame_players(payload: dict) -> list[dict]:
    """Select the roster players managed by external Willflame services."""
    return [
        player
        for player in payload["roster_players"]
        if player.get("runtime", {}).get("kind") == "willflame"
    ]
