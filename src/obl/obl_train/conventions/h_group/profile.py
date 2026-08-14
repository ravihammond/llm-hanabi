"""Compose the installed one-game read-only-boundary profiler command."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
from time import monotonic

from .profile_supervisor import (
    DEFAULT_HEARTBEAT_INTERVAL_SECONDS,
    DEFAULT_SAMPLE_INTERVAL_SECONDS,
    DEFAULT_TERMINATION_GRACE_SECONDS,
    DEFAULT_TIMEOUT_SECONDS,
)
from .profiler.run import ProfileConfig
from .profiler.terminal import (
    _format_supervision_summary,
    _render_completed_terminal_report,
    _replace_report_duration,
    _terminal_presentation_enabled,
    _with_supervision_observations,
)

def _non_negative(value: str) -> int:
    parsed = int(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("value must be non-negative")
    return parsed


def _positive_float(value: str) -> float:
    parsed = float(value)
    if not math.isfinite(parsed) or parsed <= 0:
        raise argparse.ArgumentTypeError("value must be positive and finite")
    return parsed


def _preset_actions(value: str) -> tuple[int, ...]:
    """Parse one comma-separated Canonical Action ID sequence."""

    if not value:
        return ()
    try:
        return tuple(int(action_id) for action_id in value.split(","))
    except ValueError as error:
        raise argparse.ArgumentTypeError(
            "preset actions must be comma-separated integer IDs"
        ) from error


def parse_profile_args(
    argv: tuple[str, ...] | list[str] | None = None,
) -> ProfileConfig:
    """Parse the installed standard-Hanabi profiler command."""

    arguments = tuple(sys.argv[1:] if argv is None else argv)
    # Preserve coordinate spellings that remain part of the command contract.
    argv = tuple(
        {
            "--run-seed": "--seed",
            "--replay-boundary": "--turn",
            "--preset-action-ids": "--preset-actions",
        }.get(argument, argument)
        for argument in arguments
    )

    parser = argparse.ArgumentParser(
        prog="hsm-profiler",
        description=(
            "Explain one Hanabi turn: what the observer believes, how every "
            "action is classified, and how much work the calculation required."
        ),
    )
    parser.add_argument(
        "--seed",
        dest="run_seed",
        type=_non_negative,
        default=0,
        metavar="NUMBER",
        help="number used to reproduce a series of games (default: 0)",
    )
    parser.add_argument(
        "--game-index",
        type=_non_negative,
        default=0,
        metavar="NUMBER",
        help="game within that reproducible series (default: 0)",
    )
    parser.add_argument(
        "--turn",
        type=_non_negative,
        default=0,
        metavar="NUMBER",
        help="number of earlier actions to replay before the explained turn",
    )
    parser.add_argument(
        "--preset-actions",
        dest="preset_action_ids",
        type=_preset_actions,
        required=True,
        metavar="ACTIONS",
        help=(
            "comma-separated action IDs for earlier turns; pass an empty value "
            "for the first turn"
        ),
    )
    parser.add_argument(
        "--num-players",
        type=int,
        choices=(2, 3, 4, 5),
        default=2,
        metavar="COUNT",
        help="number of players; this command supports 2 through 5",
    )
    parser.add_argument(
        "--show-search-choices",
        dest="hsm_detail",
        action="store_const",
        const="decisions",
        default=None,
        help="Show how uncertain choices were explored.",
    )
    parser.add_argument(
        "--json-output",
        default=None,
        metavar="PATH",
        help="write the versioned report envelope as JSON",
    )
    parser.add_argument(
        "--timeout-seconds",
        type=_positive_float,
        default=DEFAULT_TIMEOUT_SECONDS,
        metavar="SECONDS",
        help=(
            "maximum time allowed for the whole command "
            f"(default: {DEFAULT_TIMEOUT_SECONDS:g} seconds)"
        ),
    )
    parser.add_argument(
        "--heartbeat-interval-seconds",
        type=_positive_float,
        default=DEFAULT_HEARTBEAT_INTERVAL_SECONDS,
        metavar="SECONDS",
        help="time between redirected progress updates (default: 5 seconds)",
    )
    parser.add_argument(
        "--sample-interval-seconds",
        type=_positive_float,
        default=DEFAULT_SAMPLE_INTERVAL_SECONDS,
        metavar="SECONDS",
        help="time between memory-use checks (default: 0.25 seconds)",
    )
    parser.add_argument(
        "--termination-grace-seconds",
        type=_positive_float,
        default=DEFAULT_TERMINATION_GRACE_SECONDS,
        metavar="SECONDS",
        help="time allowed for a clean stop (default: 2 seconds)",
    )
    args = parser.parse_args(argv)
    try:
        return ProfileConfig(
            run_seed=args.run_seed,
            game_index=args.game_index,
            replay_boundary=args.turn,
            preset_action_ids=args.preset_action_ids,
            num_players=args.num_players,
            hsm_detail=args.hsm_detail,
            json_output=args.json_output,
            timeout_seconds=args.timeout_seconds,
            heartbeat_interval_seconds=args.heartbeat_interval_seconds,
            sample_interval_seconds=args.sample_interval_seconds,
            termination_grace_seconds=args.termination_grace_seconds,
        )
    except ValueError as error:
        parser.error(str(error))


def _profile_worker_command(config: ProfileConfig) -> tuple[str, ...]:
    """Build the isolated worker command for one parsed profiler run."""

    from .profile_worker import encode_profile_config

    return (
        sys.executable,
        "-m",
        "obl.obl_train.conventions.h_group.profile_worker",
        encode_profile_config(config),
    )

def main(argv: tuple[str, ...] | list[str] | None = None) -> int:
    """Run the installed profiler command and return a process exit status."""

    from .profile_supervisor import supervise_profile_worker

    command_started = monotonic()
    config = parse_profile_args(argv)
    result = supervise_profile_worker(
        config,
        timeout_seconds=config.timeout_seconds,
        heartbeat_interval_seconds=config.heartbeat_interval_seconds,
        sample_interval_seconds=config.sample_interval_seconds,
        termination_grace_seconds=config.termination_grace_seconds,
        command_started=command_started,
    )
    structured_result = _with_supervision_observations(config, result)
    outcome = structured_result.get("outcome", {})
    presentations = dict(outcome.get("presentations", {}))
    report = str(presentations.get("text", result.report)).rstrip("\n")
    parent_rendering_started = monotonic()
    if result.success:
        completed_report = report + _format_supervision_summary(
            config,
            structured_result,
        )
        if _terminal_presentation_enabled(sys.stdout):
            rendered_report = _render_completed_terminal_report(
                completed_report,
                sys.stdout,
            )
        else:
            rendered_report = completed_report
    else:
        resource_summary = (
            ""
            if "\nRESOURCE SAFETY\n" in report
            else _format_supervision_summary(config, structured_result)
        )
        completed_report = report + resource_summary
        if _terminal_presentation_enabled(sys.stderr):
            rendered_report = _render_completed_terminal_report(
                completed_report,
                sys.stderr,
            )
        else:
            rendered_report = completed_report

    timings = dict(outcome.get("timings", {}))
    worker_rendering = timings.get("rendering")
    timings["rendering"] = max(0.0, float(worker_rendering or 0.0)) + (
        monotonic() - parent_rendering_started
    )
    timings["whole_command"] = monotonic() - command_started
    outcome["timings"] = timings
    completed_report = _replace_report_duration(
        completed_report,
        "Rendering",
        timings["rendering"],
    )
    completed_report = _replace_report_duration(
        completed_report,
        "Whole command time",
        timings["whole_command"],
    )
    rendered_report = _replace_report_duration(
        rendered_report,
        "Rendering",
        timings["rendering"],
    )
    rendered_report = _replace_report_duration(
        rendered_report,
        "Whole command time",
        timings["whole_command"],
    )
    presentations["text"] = completed_report
    outcome["presentations"] = presentations
    structured_result["outcome"] = outcome
    if config.json_output is not None and structured_result:
        Path(config.json_output).expanduser().write_text(
            json.dumps(structured_result, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    if result.success:
        print(result.worker_stdout, end="", file=sys.stdout)
        print(rendered_report, end="", file=sys.stdout)
    else:
        print(rendered_report, end="", file=sys.stderr)
    return 0 if result.success else 1
