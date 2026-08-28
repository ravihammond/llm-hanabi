"""Render the reader-focused Selected Rollout Timing success report."""

from __future__ import annotations

from typing import Any

from .timing_report import (
    SelectedRolloutTimingReport,
    SelectedRolloutTimingSuccess,
)


def _seconds(nanoseconds: int | float) -> str:
    """Render nanoseconds for display without becoming aggregate authority."""

    return f"{nanoseconds / 1_000_000_000:.9f} s"


def _terminal_cause(game: dict[str, Any]) -> str:
    """Render every independent successful terminal cause compactly."""

    causes = (
        ("life exhausted", bool(game["life_exhausted"])),
        ("fireworks complete", bool(game["fireworks_complete"])),
        ("deck exhausted", bool(game["deck_exhausted"])),
    )
    return " + ".join(label for label, established in causes if established)


def _game_line(game: dict[str, Any]) -> str:
    """Render one useful completion line without the structured appendix."""

    return (
        f"Game Seed {game['game_seed']} — {game['action_count']} actions | "
        f"raw score {game['raw_jaxmarl_score']} | "
        f"fireworks {game['physical_fireworks_score']} | "
        f"lives {game['life_tokens']} | clues {game['information_tokens']} | "
        f"deck {game['remaining_deck_count']} | "
        f"terminal: {_terminal_cause(game)}"
    )


def render_selected_rollout_timing_text(
    report: SelectedRolloutTimingReport,
) -> str:
    """Present exact Timed Turns, their summary, and game completion in order."""

    outcome = report.outcome
    if not isinstance(outcome, SelectedRolloutTimingSuccess):
        raise ValueError("Selected Rollout Timing success text requires success.")
    turn_rows = tuple(
        f"Turn {row['turn']}: {_seconds(row['duration_ns'])}"
        for row in outcome.timed_turns
    )
    summary = outcome.summary
    summary_rows = (
        f"Timed Turns: {summary['timed_turn_count']}",
        f"Total: {_seconds(summary['total_duration_ns'])}",
        f"Arithmetic mean: {_seconds(summary['arithmetic_mean_duration_ns'])}",
    )
    return "\n".join(
        (
            "TIMED TURNS",
            *turn_rows,
            "",
            "TIMING SUMMARY",
            *summary_rows,
            "",
            "GAME COMPLETION",
            *(_game_line(game) for game in outcome.games),
            "",
            (
                "Values are instrumented, host-observed concurrent selected-action "
                "HSM makespans."
            ),
            "",
        )
    )
