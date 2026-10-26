# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Format completed profiler reports as readable text.

Use render_boundary for a game inspection and render_rollout for saved-game
timing. The helpers read facts already present in the report and build
strings; they do not run another HSM calculation.
"""

from __future__ import annotations

from typing import Any

from rl.evaluation import hanabi_render
from rl.hsm_profiler import report as report_lib
from rl.hsm_profiler import snapshot_display


def _milliseconds(value: float) -> str:
    """Format a duration in milliseconds with three decimal places.

    Convert seconds to milliseconds, then append a space and ms. The report
    uses this same format for compilation, execution, and other durations.

    Args:
        value: Duration in seconds to display.

    Returns:
        The fixed-precision duration followed by a space and ms.
    """
    # Use the same precision for every measured stage.
    return f"{value * 1000:.3f} ms"


def _fact_text(fact: dict[str, object]) -> str:
    """Format a fact label with its recorded status.

    Keep missing proof visible. Completed facts receive a check for true,
    a cross for false, or a dash for an unspecified status.

    Args:
        fact: A mapping with label and optionally established. The latter is
            a Boolean or None for an unspecified status. Optional detail comes
            from the canonical identity sets and accompanies positive facts.
            Missing proof and incomplete identity details have separate flags.

    Returns:
        The label alone when no status is present, otherwise the label with
        its recorded status and any incomplete-evidence marker.
    """
    # Preserve the difference between a label and an established fact.
    if fact.get("unresolved") and not fact.get("established"):
        return f"{fact['label']} ? UNKNOWN"
    if "established" not in fact:
        return str(fact["label"])
    established = fact["established"]
    if established is None:
        return f"{fact['label']} —"
    # Only a positive meaning carries identities; crosses stay compact.
    detail = fact.get("detail") if established else None
    suffix = f" ({detail})" if detail else ""
    if fact.get("unresolved") or fact.get("incomplete_detail"):
        suffix += " (incomplete)"
    return f"{fact['label']} {'✓' if established else '✗'}{suffix}"


def _identity_label(report: report_lib.BoundaryReport, seat: int) -> str:
    """Format the player name, seat, and roster number.

    Find the player row whose seat matches the requested seat. Put its name,
    physical seat number, and roster player number into the label used for
    observer and actor lines.

    Args:
        report: Completed boundary report with a players entry for the seat.
        seat: Physical Seat ID to display.

    Returns:
        A label containing the player name, Seat ID, and roster player
        index.
    """
    # Keep physical seats and shuffled roster numbers visible together.
    player = next(row for row in report.players if row["seat"] == seat)
    return f"{player['name']} — seat {seat} — Player {player['roster_player']}"


def _action_group(report: report_lib.BoundaryReport, action_id: int) -> int:
    """Choose the display group for an action.

    Give discards and plays their own groups. For a clue, decode its
    relative recipient and give that recipient one group shared by color and
    rank clues, so the report can add blank lines between groups.

    Args:
        report: Boundary report defining hand size and player count.
        action_id: Action ID for a discard, play, or clue.

    Returns:
        Zero for discards, one for plays, or two plus the relative recipient
        index for clues. Color and rank clues to one recipient share a
        group.
    """
    # Group clues by recipient so their color and rank options stay together.
    color_start = 2 * report.hand_size
    if action_id < report.hand_size:
        return 0
    if action_id < color_start:
        return 1
    rank_start = color_start + 5 * (report.num_players - 1)
    base = color_start if action_id < rank_start else rank_start
    return 2 + (action_id - base) // 5


def _note_lines(
    note: dict[str, Any], names_by_seat: tuple[str, ...], observer_seat: int,
) -> list[str]:
    """Format a card meaning together with its optional response condition.

    Args:
        note: A projected identity note with optional structured condition.
        names_by_seat: Display names indexed by physical seat.
        observer_seat: Observer whose separate evidence may annotate this card.

    Returns:
        The meaning and identities, with an inline condition when present.
    """
    # Name the evidence's observer without changing the modeled owner's meaning.
    label = note["label"]
    if note.get("observation"):
        label = f"Finesse ({names_by_seat[observer_seat]}’s observation)"
    possibilities = note["possibilities"]
    if note.get("unresolved"):
        possibilities = f"{possibilities} (incomplete)" if possibilities else "? UNKNOWN"
    line = f"{label}: {possibilities}"
    condition = note.get("condition")
    if condition is not None:
        line += f" if {snapshot_display.finesse_condition_text(condition, names_by_seat)}"
    return [line]


def _belief_lines(report: report_lib.BoundaryReport) -> list[str]:
    """Format each hand and its HSM card notes.

    Start with the observer name, then visit seats in play order from the
    current actor. For each present card, print its slot and actual identity
    followed by the note labels and possible identities already in the
    report.

    Args:
        report: Completed boundary report with presentation fields and
            timings.

    Returns:
        Lines naming the observer perspective and each modeled hand,
        including card slots, physical identities, and current notes.
    """
    # Start with the observer's knowledge, then explain hands in turn order.
    lines = [f"Perspective: {report.player_names_by_seat[report.observer_seat]}"]
    for seat in hanabi_render.iter_seats(report.num_players, report.acting_seat):
        player_name = report.player_names_by_seat[seat]
        marker = " <- current player" if seat == report.acting_seat else ""
        lines.extend(("", f"Hand: {player_name}{marker}", ""))
        for belief in report.beliefs:
            if belief["seat"] != seat:
                continue
            lines.append(f"Card {belief['hand_slot']} ({belief['physical']}):")
            lines.extend(
                f"  {line}"
                for note in belief["notes"]
                for line in _note_lines(note, report.player_names_by_seat, report.observer_seat)
            )
            lines.extend(_card_state_lines(belief))
    return lines


def _card_state_lines(card: dict) -> list[str]:
    """Display positive clue marks and readiness without hiding missing proof.

    Args:
        card: Transient card row carrying canonical status and ready values.

    Returns:
        A clue marker when clued, followed by nonempty ready-meaning lines.
    """
    # Mark cards that received a positive clue; unclued cards need no extra row.
    lines = ["  Clued ✓"] if card["literal_clued"] else []

    # Waiting meanings above remain intact while exact ready identities are shown.
    incomplete = set(card.get("unresolved_evidence", ()))
    for meaning, identities in card["ready"].items():
        missing = f"ready.{meaning}" in incomplete
        if identities or missing:
            text = ",".join(identities)
            if missing:
                text = f"{text} (incomplete)" if text else "? UNKNOWN"
            lines.append(f"  Ready {meaning.title()}: {text}")
    if "known_trash" in incomplete:
        lines.append("  Known trash: ? UNKNOWN")
    return lines


def _action_lines(report: report_lib.BoundaryReport) -> list[str]:
    """Format the legal actions and their explanations.

    Visit actions in their stored display order and separate action groups
    with blank lines. Add overflow, Unknown, Follow, or Violation status where
    present, then print each action's explanation headings and facts.

    Args:
        report: Completed boundary report with presentation fields and
            timings.

    Returns:
        Lines containing action labels, classification or overflow markers,
        and grouped facts. Existing report order is preserved, with blank
        lines between discard, play, and recipient groups.
    """
    # Print the final classification before its independently recorded reasons.
    actions = [f"Actor: {report.player_names_by_seat[report.acting_seat]}"]
    actions.extend(snapshot_display.finesse_lines(report.snapshot))
    actions.append("")
    previous_group = None
    for action in report.actions:
        group = _action_group(report, action["action_id"])
        if previous_group is not None and group != previous_group:
            actions.append("")
        previous_group = group
        suffix = ""
        if action["capacity_overflow"]:
            suffix = "  ⚠ CAPACITY OVERFLOW"
        elif action.get("unresolved", False):
            # Missing proof remains visible instead of looking exactly neutral.
            suffix = "  ? UNKNOWN"
        elif action["follows"]:
            suffix = "  ✓ FOLLOWS"
        elif action["violations"]:
            suffix = "  ✗ VIOLATES"
        actions.append(f"{action['description']} ({action['action_id']}){suffix}")
        actions.extend(
            "  "
            + explanation["heading"]
            + ": "
            + ", ".join(_fact_text(fact) for fact in explanation["facts"])
            for explanation in action.get("explanations", ())
        )
    return actions


def _context_lines(report: report_lib.BoundaryReport) -> tuple[str, ...]:
    """Format the seed, action history, and player context.

    Print the run and game numbers, actions already played, and inspected
    boundary. Add the observer, actor, and turn order so the reader can
    identify and reproduce the game being shown.

    Args:
        report: Completed boundary report with presentation fields and
            timings.

    Returns:
        Lines containing the run, game, action prefix, observer, and
        physical turn order, including the report heading and section
        separators.
    """
    # Keep the exact played prefix beside the seed needed to reproduce it.
    played = (
        "none"
        if not report.played_actions
        else ", ".join(map(str, report.played_actions))
    )
    return (
        "HANABI CONVENTION PROFILER",
        "",
        "RUN CONTEXT",
        "───────────",
        "Status: completed successfully",
        f"Reproducible run number: {report.run_seed}",
        f"Game number within the run: {report.game_index}",
        f"Reproducible game number: {report.game_seed}",
        f"Played actions: {played}",
        f"Inspected state: boundary {report.replay_boundary}",
        f"Players: {report.num_players}",
        f"Observer: {_identity_label(report, report.observer_seat)}",
        f"Acting now: {_identity_label(report, report.acting_seat)}",
        f"Turn order: {' → '.join(report.physical_turn_order)}",
        "",
    )


def _appendix_lines(report: report_lib.BoundaryReport) -> tuple[str, ...]:
    """Format the recorded state size, call count, and timings.

    Read the report's storage, legality, overflow, and timing values into
    the technical appendix. Format each duration consistently, using zero
    rendering time when that optional timing is absent.

    Args:
        report: Completed boundary report with presentation fields and
            timings.

    Returns:
        Appendix lines containing state bytes, legality and overflow counts,
        and measured stage durations in milliseconds.
    """
    # Display recorded measurements without adding work to the HSM call.
    timing = report.timings
    return (
        "TECHNICAL APPENDIX",
        "──────────────────",
        f"HSM state bytes per game: {report.hsm_state_bytes}",
        f"Legal action count: {report.legal_action_count}",
        f"Existing capacity overflow: {report.existing_capacity_overflow}",
        f"HSM catalogue calls: {report.hsm_call_count}",
        f"Initialization time: {_milliseconds(timing['initialization'])}",
        "Selected-step compilation time: "
        f"{_milliseconds(timing['selected_step_compilation'])}",
        f"Warm prefix replay time: {_milliseconds(timing['prefix_replay'])}",
        "Catalogue compilation time: "
        f"{_milliseconds(timing['catalogue_compilation'])}",
        f"Catalogue HSM call time: {_milliseconds(timing['catalogue_hsm_call'])}",
        f"Host projection time: {_milliseconds(timing['host_projection'])}",
        f"Rendering time: {_milliseconds(timing.get('rendering', 0.0))}",
        "",
    )


def _performance_lines(report, *, include_mean: bool = True) -> tuple[str, ...]:
    """Append operational measurements when the producing workload collected them.

    Args:
        report: Boundary or rollout report with optional display-only metrics.
        include_mean: Whether the existing report lacks a mean turn time.

    Returns:
        Additional appendix rows, or no rows for an unmeasured report.
    """
    from rl.hsm_profiler.performance import render_performance

    # Canonical capture and synthetic report objects do not fabricate measurements.
    if report.performance is None:
        return ()
    return (
        render_performance(
            report.performance, include_mean=include_mean, include_state=False
        ),
    )


def render_boundary(report: report_lib.BoundaryReport) -> str:
    """Format the complete game inspection report.

    Join the run context, game state, card notes, action explanations, and
    technical appendix with their headings and blank lines. Read all content
    from the completed report and return one string.

    Args:
        report: Completed boundary report with presentation fields and
            timings.

    Returns:
        Plain text with run context, game state, beliefs, legal actions, and
        timing appendix sections, terminated by a newline.
    """
    # Assemble all sections from the completed report in reading order.
    return "\n".join(
        (
            *_context_lines(report),
            "GAME STATE",
            "──────────",
            *report.game_state_rows,
            "",
            "BELIEF",
            "──────",
            *_belief_lines(report),
            "",
            "ACTIONS",
            "───────",
            *_action_lines(report),
            "",
            *_appendix_lines(report),
            *_performance_lines(report),
        )
    )


def render_rollout(report: report_lib.RolloutReport) -> str:
    """Format the saved games' timings and final scores.

    List each measured turn, then total and average the HSM durations. Add
    Follow, Violation, and overflow counts, each game's terminal score, and
    the separate state-size, initialization, and compilation figures.

    Args:
        report: Completed rollout report with per-turn timings and per-game
            results.

    Returns:
        Plain text containing timed turns, total and mean duration,
        convention counts, game completion rows, and the technical appendix,
        ending with a newline.
    """
    # Keep individual turn durations visible alongside their aggregate figures.
    durations = [row["duration_seconds"] for row in report.timed_turns]
    total = sum(durations)
    mean = total / len(durations) if durations else 0.0
    turn_rows = tuple(
        f"Turn {row['turn']}: {_milliseconds(row['duration_seconds'])}"
        for row in report.timed_turns
    )
    game_rows = tuple(
        f"Game Seed {game['game_seed']} — {game['action_count']} actions | "
        f"score {game['score']} | terminal: yes"
        for game in report.games
    )
    return "\n".join(
        (
            "TIMED TURNS",
            *turn_rows,
            "",
            "TIMING SUMMARY",
            f"Timed Turns: {len(durations)}",
            f"Total: {_milliseconds(total)}",
            f"Arithmetic mean: {_milliseconds(mean)}",
            f"Follow: {report.follow_count}",
            f"Violation: {report.violation_count}",
            f"Capacity overflow: {report.capacity_overflow_count}",
            "",
            "GAME COMPLETION",
            *game_rows,
            "",
            "TECHNICAL APPENDIX",
            f"Player topology: {report.num_players}",
            f"HSM enabled: {report.hsm_enabled}",
            f"HSM calls: {report.hsm_call_count}",
            f"HSM state bytes per game: {report.hsm_state_bytes_per_game}",
            f"Game setup time: {_milliseconds(report.initialization_seconds)}",
            f"Selected-step compilation time: {_milliseconds(report.compilation_seconds)}",
            *_performance_lines(report, include_mean=False),
        )
    )
