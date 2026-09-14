# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Provide shared profiler settings and report lookups for tests.

Use boundary_config for a seed-zero reset report, note to read a named card
note, and inspect_prefix to replay a fixed five-player action sequence. Keep the
expected card-note order beside these helpers.
"""

from typing import Any

from obl.obl_train.conventions.h_group.profiler import boundary_inspection
from obl.obl_train.conventions.h_group.profiler import configuration
from obl.obl_train.conventions.h_group.profiler import report as report_lib


def boundary_config(*, num_players: int = 5) -> configuration.ProfilerConfig:
    """Create a seed-zero reset-boundary profiler configuration.

    Enable HSM boundary inspection for one game with no preset actions and no
    output file. Use the requested player count and leave the selected game,
    turn, and seed at zero.

    Args:
        num_players: Number of players in the inspected game; defaults to five.

    Returns:
        A ProfilerConfig ready to inspect the reset boundary.
    """
    # Start every reset inspection from the same reproducible public boundary.
    return configuration.ProfilerConfig(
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


CARD_NOTE_ORDER = (
    "Grounded",
    "Good Touch",
    "Play",
    "Prompt",
    "Finesse",
    "Conditional Finesse",
    "5 Save",
    "2 Save",
    "Critical Save",
    "Trash",
)


def note(belief: dict[str, Any], label: str) -> dict[str, Any]:
    """Find a named note in one reported card belief.

    Read the belief's notes in order and return the first one whose label
    matches. Leave the report data unchanged and allow the lookup to fail if the
    expected note is absent.

    Args:
        belief: Reported card belief containing a notes sequence.
        label: Exact label of the note to find.

    Returns:
        The first matching note dictionary.

    Raises:
        StopIteration: No note has the requested label.
    """
    # Require the requested visible meaning instead of accepting an absent note.
    return next(note for note in belief["notes"] if note["label"] == label)


def inspect_prefix(actions: tuple[int, ...]) -> report_lib.BoundaryReport:
    """Inspect the seed-zero five-player boundary after a fixed prefix.

    Turn the supplied action IDs into command-line arguments and set the report
    turn to the prefix length. Parse those settings and call the boundary
    inspector to replay the prefix.

    Args:
        actions: Canonical action IDs to replay in order.

    Returns:
        The BoundaryReport immediately after the supplied actions.
    """
    # Exercise the same prefix parser and real advancement used by the CLI.
    return boundary_inspection.inspect_boundary(
        configuration.parse_args(
            [
                "--inspect-boundary",
                "--preset-actions",
                ",".join(str(action) for action in actions),
                "--num-players",
                "5",
                "--seed",
                "0",
                "--turn",
                str(len(actions)),
            ]
        )
    )
