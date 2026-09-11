"""Shared configuration and belief access for profiler behavior tests."""

from typing import Any

from obl.obl_train.conventions.h_group.profiler.configuration import ProfilerConfig


def _boundary_config(*, num_players: int = 5) -> ProfilerConfig:
    """Return the seed-zero reset boundary used by profiler regressions."""

    return ProfilerConfig(
        inspect_boundary=True,
        num_games=1,
        num_players=num_players,
        disable_hsm=False,
        seed=0,
        game_index=0,
        turn=0,
        preset_actions=(),
        json_output=None,
    )


_CARD_NOTE_ORDER = (
    "Grounded",
    "Good Touch",
    "Play",
    "Prompt",
    "Finesse",
    "5 Save",
    "2 Save",
    "Critical Save",
    "Trash",
)


def _note(belief: dict[str, Any], label: str) -> dict[str, Any]:
    """Return one named authoritative note from a belief row."""

    return next(note for note in belief["notes"] if note["label"] == label)
