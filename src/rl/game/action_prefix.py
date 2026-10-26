"""Shared command-line parsing for Canonical Action ID prefixes."""

import argparse


def parse_action_prefix(value: str) -> tuple[int, ...]:
    """Parse comma-separated Canonical Action IDs for a prescribed history.

    Args:
        value: Comma-separated canonical action IDs, or an empty history.

    Returns:
        Tuple of Canonical Action IDs, empty when no prefix was supplied.
    """

    # An empty history is valid; otherwise every comma-separated item is an integer.
    if not value:
        return ()
    try:
        return tuple(int(item) for item in value.split(","))
    except ValueError as error:
        raise argparse.ArgumentTypeError(
            "preset actions must be comma-separated integers"
        ) from error
