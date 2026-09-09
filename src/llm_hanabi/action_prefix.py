"""Shared command-line parsing for Canonical Action ID prefixes."""

import argparse


def parse_action_prefix(value: str) -> tuple[int, ...]:
    """Parse comma-separated Canonical Action IDs for a prescribed history."""
    if not value:
        return ()
    try:
        return tuple(int(item) for item in value.split(","))
    except ValueError as error:
        raise argparse.ArgumentTypeError(
            "preset actions must be comma-separated integers"
        ) from error
