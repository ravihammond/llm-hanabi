"""Human-readable forward-HSM profiler presentation."""

from __future__ import annotations

from obl.obl_train.hanabi_render import iter_seats

from .report import BoundaryReport, RolloutReport


def _seconds(value: float) -> str:
    """Render a measured duration consistently."""

    return f"{value:.6f} s"


def _fact_text(fact: dict[str, object]) -> str:
    """Render one action-detail fact without assigning a final class."""

    if "established" not in fact:
        return str(fact["label"])
    established = fact["established"]
    if established is None:
        return f"{fact['label']} —"
    return f"{fact['label']} {'✓' if established else '✗'}"


def _identity_label(report: BoundaryReport, seat: int) -> str:
    """Render one physical seat together with its roster-player coordinate."""

    player = next(row for row in report.players if row["seat"] == seat)
    return f"{player['name']} — seat {seat} — Player {player['roster_player']}"


def _action_group(report: BoundaryReport, action_id: int) -> int:
    """Return discard, play, or relative clue-recipient display group."""

    color_start = 2 * report.hand_size
    if action_id < report.hand_size:
        return 0
    if action_id < color_start:
        return 1
    rank_start = color_start + 5 * (report.num_players - 1)
    base = color_start if action_id < rank_start else rank_start
    return 2 + (action_id - base) // 5


def _belief_lines(report: BoundaryReport) -> list[str]:
    """Render flat modeled-hand rows in the same order as GAME STATE."""

    lines = [f"Perspective: {report.player_names_by_seat[report.observer_seat]}"]
    for seat in iter_seats(report.num_players, report.acting_seat):
        player_name = report.player_names_by_seat[seat]
        marker = " <- current player" if seat == report.acting_seat else ""
        lines.extend(("", f"Hand: {player_name}{marker}", ""))
        for belief in report.beliefs:
            if belief["seat"] != seat:
                continue
            lines.append(f"Card {belief['hand_slot']} ({belief['physical']}):")
            lines.extend(
                f"  {note['label']}: {note['possibilities']}"
                for note in belief["notes"]
            )
    return lines


def _action_lines(report: BoundaryReport) -> list[str]:
    """Format the legal action catalogue with its retained explanations."""
    actions = [f"Actor: {report.player_names_by_seat[report.acting_seat]}", ""]
    previous_group = None
    for action in report.actions:
        group = _action_group(report, action["action_id"])
        if previous_group is not None and group != previous_group:
            actions.append("")
        previous_group = group
        suffix = ""
        if action["capacity_overflow"]:
            suffix = "  ⚠ CAPACITY OVERFLOW"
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


def _context_lines(report: BoundaryReport) -> tuple[str, ...]:
    """Format complete reproduction and player-coordinate context."""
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


def _appendix_lines(report: BoundaryReport) -> tuple[str, ...]:
    """Format measured work and capacity facts for one boundary."""
    timing = report.timings
    return (
        "TECHNICAL APPENDIX",
        "──────────────────",
        f"HSM state bytes per game: {report.hsm_state_bytes}",
        f"Legal action count: {report.legal_action_count}",
        f"Existing capacity overflow: {report.existing_capacity_overflow}",
        f"HSM catalogue calls: {report.hsm_call_count}",
        f"Initialization time: {_seconds(timing['initialization'])}",
        "Selected-step compilation time: "
        f"{_seconds(timing['selected_step_compilation'])}",
        f"Warm prefix replay time: {_seconds(timing['prefix_replay'])}",
        f"Catalogue compilation time: {_seconds(timing['catalogue_compilation'])}",
        f"Catalogue HSM call time: {_seconds(timing['catalogue_hsm_call'])}",
        f"Host projection time: {_seconds(timing['host_projection'])}",
        f"Rendering time: {_seconds(timing.get('rendering', 0.0))}",
        "",
    )


def render_boundary(report: BoundaryReport) -> str:
    """Render current facts, concrete meanings, and measured work consistently."""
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
        )
    )


def render_rollout(report: RolloutReport) -> str:
    """Render synchronized selected-action makespans and completion facts."""

    durations = [row["duration_seconds"] for row in report.timed_turns]
    total = sum(durations)
    mean = total / len(durations) if durations else 0.0
    turn_rows = tuple(
        f"Turn {row['turn']}: {_seconds(row['duration_seconds'])}"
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
            f"Total: {_seconds(total)}",
            f"Arithmetic mean: {_seconds(mean)}",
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
            f"Initialization time: {_seconds(report.initialization_seconds)}",
            f"Compilation time: {_seconds(report.compilation_seconds)}",
            "",
        )
    )
