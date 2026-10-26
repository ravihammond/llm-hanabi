from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from hanabi_live.layout import (
    seeded_initial_layout_from_mapping,
    validate_seeded_initial_layout,
)


class ReplayOpenError(ValueError):
    """Raised when a Saved Replay cannot be opened locally."""


def load_saved_replay(path: Path) -> dict[str, Any]:
    """Load and validate a Saved Replay from host storage."""

    if not path.exists():
        raise ReplayOpenError(f"Saved Replay file not found: {path}")
    if not path.is_file():
        raise ReplayOpenError(f"Saved Replay path is not a file: {path}")
    try:
        replay = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ReplayOpenError(f"Saved Replay is malformed JSON: {path}") from exc
    if not isinstance(replay, dict):
        raise ReplayOpenError("Saved Replay root must be a mapping.")
    validate_saved_replay(replay)
    return replay


def validate_saved_replay(replay: dict[str, Any]) -> None:
    """Validate the stored layout and minimum completed-game replay fields."""

    _require_int_field(replay, "seed")
    _require_int_field(replay, "game_index")
    _require_int_field(replay, "game_seed")
    _require_int_field(replay, "game_seed_contract_version")
    try:
        layout = seeded_initial_layout_from_mapping(replay.get("seeded_initial_layout"))
    except ValueError as exc:
        message = str(exc).replace("Payload", "Saved Replay", 1)
        raise ReplayOpenError(message) from exc
    players_by_seat = replay.get("players_by_seat")
    if not isinstance(players_by_seat, list) or len(players_by_seat) < 2:
        raise ReplayOpenError("Saved Replay must include players_by_seat.")
    try:
        validate_seeded_initial_layout(layout, num_players=len(players_by_seat))
    except ValueError as exc:
        raise ReplayOpenError(
            f"Saved Replay has invalid Seeded Initial Layout: {exc}"
        ) from exc

    actions = replay.get("actions")
    if not isinstance(actions, list):
        raise ReplayOpenError("Saved Replay must include an actions list.")
    if "final_score" not in replay:
        raise ReplayOpenError("Saved Replay must include final_score.")


def _require_int_field(replay: dict[str, Any], field: str) -> None:
    if field not in replay:
        raise ReplayOpenError(f"Saved Replay must include {field}.")
    try:
        int(replay[field])
    except (TypeError, ValueError) as exc:
        raise ReplayOpenError(f"Saved Replay {field} must be an integer.") from exc
