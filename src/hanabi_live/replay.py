from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from hanabi_live.layout import SeededInitialLayout, validate_seeded_initial_layout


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

    layout = _layout_from_replay(replay.get("seeded_initial_layout"))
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


def _layout_from_replay(raw_layout: Any) -> SeededInitialLayout:
    if not isinstance(raw_layout, dict):
        raise ReplayOpenError("Saved Replay must include seeded_initial_layout.")
    raw_deck = raw_layout.get("deck_order")
    if not isinstance(raw_deck, list):
        raise ReplayOpenError("seeded_initial_layout.deck_order must be a list.")
    try:
        deck_order = [_card_identity(card) for card in raw_deck]
        seat_order = [
            int(roster_index) for roster_index in raw_layout.get("seat_order", [])
        ]
        raw_assignment = raw_layout.get("roster_player_to_seat_id")
        if not isinstance(raw_assignment, dict):
            raise ReplayOpenError(
                "seeded_initial_layout.roster_player_to_seat_id must be a mapping."
            )
        assignment = {
            int(roster_index): str(seat_id)
            for roster_index, seat_id in raw_assignment.items()
        }
    except (TypeError, ValueError) as exc:
        raise ReplayOpenError(
            "Saved Replay has malformed Seeded Initial Layout."
        ) from exc
    return SeededInitialLayout(
        deck_order=deck_order,
        seat_order=seat_order,
        roster_player_to_seat_id=assignment,
    )


def _card_identity(card: Any) -> tuple[int, int]:
    try:
        if isinstance(card, dict):
            color = card["color"]
            rank = card["rank"]
        else:
            color = card[0]
            rank = card[1]
    except (KeyError, TypeError, IndexError) as exc:
        raise ReplayOpenError("Deck Order card must include color and rank.") from exc
    return int(color), int(rank)
