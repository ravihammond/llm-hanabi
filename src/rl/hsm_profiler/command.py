"""Dispatch the installed profiler command before importing JAX."""

import os
import sys

from .configuration import ProfilerConfig, parse_args
from .compiler_configuration import configure_compiler
from .client import SOCKET_ENVIRONMENT, request_report
from .output import publish, validate_capture_destination, write_capture
from .performance import mark_command_start


def run_capture(config: ProfilerConfig) -> int:
    """Replay an explicit prefix and save its complete semantic document once.

    Args:
        config: Validated capture request with an optional export path.

    Returns:
        Zero after the capture has been written successfully.

    Raises:
        ValueError: An export path is protected or replay is invalid.
        OSError: The output already exists or cannot be created.
    """
    # Reject unsuitable paths before loading or running the semantic engine.
    if config.json_output is not None:
        validate_capture_destination(config.json_output)
    from .cache_diagnostics import compilation_diagnostics

    # Calculation finishes before saving to approved storage or an export path.
    with compilation_diagnostics():
        from rl.hsm_profiler.capture import capture_game

        return write_capture(capture_game(config), config.json_output)


def main(argv: list[str] | tuple[str, ...] | None = None) -> int:
    """Run the selected profiler workload through its ordinary CLI.

    Args:
        argv: Command arguments, or None to read the current process arguments.

    Returns:
        The selected workload's process exit status.
    """
    # Readiness includes parsing and lazy runtime imports in the calculating process.
    mark_command_start()
    # Capture is a standalone request even when a live inspection worker exists.
    config = parse_args(argv)
    configure_compiler()
    if config.capture_game:
        return run_capture(config)
    if config.serve:
        from .worker import serve

        return serve(config)
    address = os.environ.get(SOCKET_ENVIRONMENT)
    if config.inspect_boundary and address:
        print(
            f"Waiting for profiler boundary {config.turn}...",
            file=sys.stderr,
            flush=True,
        )
        status = publish(request_report(config, address), config.json_output)
    else:
        from .cache_diagnostics import compilation_diagnostics

        # Observe real cache events only in the process performing calculation.
        with compilation_diagnostics():
            status = run(config)

    # Print outside the finished panels so the same game can be copied directly.
    if config.inspect_boundary and status == 0:
        actions = ",".join(str(action) for action in config.preset_actions)
        print(
            f"\nuv run hsm-profiler --capture-game --seed {config.seed + config.game_index} "
            f"--num-players {config.num_players} --preset-actions '{actions}'"
        )
    return status


def run(config: ProfilerConfig) -> int:
    """Run the requested profiler task and publish its report.

    Use the same capture dispatcher for direct callers and the installed CLI.
    For inspection, build and format a boundary report; otherwise time the
    saved games and publish their report.

    Args:
        config: Workload selection, player count, action prefix or corpus
            batch width, and optional JSON output path.

    Returns:
        The output publisher's integer process exit status.

    Raises:
        ValueError: The topology, action prefix, or corpus cannot be used
            for the requested workload.
        OSError: A corpus resource or configured output file cannot be
            accessed.
    """
    # Direct callers share the CLI's capture path and its output protections.
    if config.capture_game:
        return run_capture(config)
    # Load calculation modules only when this process runs the workload.
    from . import boundary_inspection, presentation, rollout_timing

    if config.inspect_boundary:
        return publish(
            presentation.boundary_result(boundary_inspection.inspect_boundary(config)),
            config.json_output,
        )
    result = rollout_timing.time_rollout(config)
    return publish(
        {"text": result["text"], "document": result}, config.json_output
    )
