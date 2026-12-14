"""Dispatch the installed profiler command before importing JAX."""

import os
import sys

from .configuration import ProfilerConfig, parse_args
from .compiler_configuration import configure_compiler
from .client import SOCKET_ENVIRONMENT, request_report
from .output import (
    CaptureTarget,
    approved_game_paths,
    publish,
    read_capture_config,
    resolve_capture_target,
    resolve_regeneration_path,
    write_capture,
)
from .performance import finish_imports, mark_command_start, mark_import_start


def confirm_replacement(message: str) -> bool:
    """Ask whether the user wants to replace an existing capture.

    Args:
        message: Description identifying the capture being replaced.

    Returns:
        True only when the user explicitly accepts replacement.
    """
    # A positive answer is required before any expensive calculation starts.
    while True:
        try:
            answer = input(f"{message} [y/N] ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            print()
            return False
        if answer in ("y", "yes"):
            return True
        if answer in ("n", "no", ""):
            return False
        print("Please answer y/yes or n/no.")


def run_capture(config: ProfilerConfig) -> int:
    """Run confirmed single-game or batch capture through shared output.

    Args:
        config: Validated capture request with an optional export path.

    Returns:
        Zero after saving or cancelling, or one after a reported failure.
    """
    # Select the exact output before asking to replace any existing approval.
    try:
        if config.capture_all or config.regenerate:
            return _run_regeneration(config)
        target = resolve_capture_target(config)
        previous = target.shorter_path or (
            target.path if target.replace_existing else None
        )
        if previous is not None and not confirm_replacement(f"Replace {previous}?"):
            print("Capture cancelled; files unchanged.")
            return 0
        from .computation import computation

        # Calculation finishes before saving to approved storage or an export path.
        with computation():
            from rl.hsm_profiler.capture import capture_game

            return write_capture(capture_game(config), target)
    except Exception as error:
        print(f"Capture failed: {error}", file=sys.stderr)
        return 1


def _run_regeneration(config: ProfilerConfig) -> int:
    """Regenerate selected approved games after one replacement confirmation.

    Args:
        config: Validated settings selecting one or all approved games.

    Returns:
        One if any game fails, or zero after completion or cancellation.
    """
    # Freeze the file list so each existing name is processed exactly once.
    paths = (
        approved_game_paths()
        if config.capture_all
        else [resolve_regeneration_path(config)]
    )
    if not paths:
        print("0 approved games; nothing to regenerate.")
        return 0
    for path in paths:
        print(path)
    if not confirm_replacement(f"Regenerate and replace {len(paths)} approved games?"):
        print("Capture cancelled; files unchanged.")
        return 0

    # Share compilation across games without consulting old semantic evidence.
    from .computation import computation

    with computation():
        from .capture import capture_game

        runtimes = {}
        failed = 0
        for path in paths:
            try:
                game_config = read_capture_config(path, config)
                document = capture_game(game_config, runtimes=runtimes)
                write_capture(document, CaptureTarget(path, replace_existing=True))
            except Exception as error:
                # A failed game keeps its old file while later games still run.
                failed += 1
                print(f"FAIL {path.name}: {error}", file=sys.stderr)
    print(f"{len(paths) - failed} saved; {failed} failed")
    return int(failed > 0)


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
        from .computation import computation

        # Configure and observe only the process performing the calculation.
        mark_import_start()
        with computation():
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

    finish_imports()
    if config.inspect_boundary:
        return publish(
            presentation.boundary_result(boundary_inspection.inspect_boundary(config)),
            config.json_output,
        )
    return publish(rollout_timing.time_rollout(config), config.json_output)
