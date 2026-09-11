"""Dispatch the installed profiler command before importing JAX."""

import os
import sys

from .configuration import parse_args
from .client import SOCKET_ENVIRONMENT, request_report
from .output import publish


def main(argv: list[str] | tuple[str, ...] | None = None) -> int:
    """Run the requested profiler operation through its ordinary CLI."""
    config = parse_args(argv)
    if config.serve:
        from .worker import serve

        return serve(config)
    address = os.environ.get(SOCKET_ENVIRONMENT)
    if config.inspect_boundary and address:
        print(
            f"Waiting for profiler boundary {config.turn}...", file=sys.stderr, flush=True
        )
        return publish(request_report(config, address), config.json_output)
    from obl.obl_train.conventions.h_group.profiler.command import run

    return run(config)
