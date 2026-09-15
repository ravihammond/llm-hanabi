"""Dispatch the installed profiler command before importing JAX."""

import os
import sys

from .configuration import ProfilerConfig, parse_args
from .client import SOCKET_ENVIRONMENT, request_report
from .output import publish, validate_capture_destination, write_capture


def run_capture(config: ProfilerConfig) -> int:
    """Replay an explicit prefix and save its complete semantic document once.

    Args:
        config: Validated capture request with an explicit output path.

    Returns:
        Zero after the capture has been written successfully.

    Raises:
        ValueError: The output is missing, protected, or replay is invalid.
        OSError: The output already exists or cannot be created.
    """
    # Reject unsuitable paths before loading or running the semantic engine.
    if not config.json_output:
        raise ValueError("--capture-game requires --json-output")
    destination = validate_capture_destination(config.json_output)
    from obl.obl_train.conventions.h_group.profiler.capture import capture_game

    # Calculation finishes before the explicit output file is created.
    return write_capture(capture_game(config), destination)


def main(argv: list[str] | tuple[str, ...] | None = None) -> int:
    """Run the selected profiler workload through its ordinary CLI.

    Args:
        argv: Command arguments, or None to read the current process arguments.

    Returns:
        The selected workload's process exit status.
    """
    # Capture is a standalone request even when a live inspection worker exists.
    config = parse_args(argv)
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
        return publish(request_report(config, address), config.json_output)
    from obl.obl_train.conventions.h_group.profiler.command import run

    return run(config)
