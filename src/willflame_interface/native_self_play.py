"""Offline process boundary for Willflame native self-play."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
from typing import Any

SERVER = Path(__file__).with_name("server.js")


def run_native_self_play(
    *,
    deck: list[dict[str, int]],
    players: list[str],
    convention: str,
    level: int,
    variant: str,
    timeout_seconds: float = 120.0,
) -> dict[str, Any]:
    """Run one model-free Willflame game using the supplied physical layout.

    Args:
        deck: Fixed Deck Order in Willflame identity form.
        players: Roster Player names ordered by physical seat.
        convention: Native convention name.
        level: Native convention level.
        variant: Native variant name.
        timeout_seconds: Maximum child-process runtime.

    Returns:
        The native game actions, physical score, and echoed configuration.
    """

    request = {
        "deck": deck,
        "players": players,
        "convention": convention,
        "level": level,
        "variant": variant,
    }
    completed = subprocess.run(
        ["node", "--experimental-strip-types", str(SERVER), "--native-self-play"],
        input=json.dumps(request),
        check=True,
        capture_output=True,
        text=True,
        timeout=timeout_seconds,
    )
    result = json.loads(completed.stdout)
    if not isinstance(result, dict):
        raise RuntimeError("Willflame native self-play returned a non-object result.")
    return result
