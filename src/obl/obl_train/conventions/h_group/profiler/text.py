"""Human-readable forward-HSM profiler presentation."""

from __future__ import annotations

from .report import BoundaryReport, RolloutReport


def _seconds(value: float) -> str:
    """Render a measured duration consistently."""

    return f"{value:.6f} s"


def render_boundary(report: BoundaryReport) -> str:
    """Render the useful profiler sections without search material."""

    actions = []
    for action in report.actions:
        suffix = ""
        if action["capacity_overflow"]:
            suffix = "  ⚠ CAPACITY OVERFLOW"
        elif action["follows"]:
            suffix = "  ✓ FOLLOWS"
        elif action["violations"]:
            suffix = "  ✗ VIOLATES"
        actions.append(f"{action['description']} ({action['action_id']}){suffix}")
    beliefs = [
        f"Perspective: {report.player_names_by_seat[report.acting_seat]}"
    ]
    for belief in report.beliefs:
        beliefs.extend(
            (
                f"Card {belief['slot']} ({belief['physical']}):",
                f"  Belief: {belief['possibilities']}",
            )
        )
    timing = report.timings
    rows = (
        "HANABI CONVENTION PROFILER",
        "",
        "RUN CONTEXT",
        "───────────",
        f"Game Seed: {report.game_seed}",
        f"Player topology: {report.num_players} players / hand {report.hand_size}",
        f"Inspected turn: {report.turn}",
        "",
        "GAME STATE",
        "──────────",
        *report.game_state_rows,
        "",
        "HSM CARD BELIEFS",
        "────────────────",
        *beliefs,
        "",
        "ACTIONS",
        "───────",
        *actions,
        "",
        "TECHNICAL APPENDIX",
        "──────────────────",
        f"HSM state bytes per game: {report.hsm_state_bytes}",
        f"Legal action count: {report.legal_action_count}",
        f"Existing capacity overflow: {report.existing_capacity_overflow}",
        f"HSM catalogue calls: {report.hsm_call_count}",
        f"Initialization time: {_seconds(timing['initialization'])}",
        f"Compilation time: {_seconds(timing['compilation'])}",
        f"Replay time: {_seconds(timing['replay'])}",
        f"Timed HSM call: {_seconds(timing['hsm_call'])}",
        f"Host projection time: {_seconds(timing['host_projection'])}",
        f"Rendering time: {_seconds(timing.get('rendering', 0.0))}",
        "",
    )
    return "\n".join(rows)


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
