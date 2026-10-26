# Copyright (c) 2026 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Replay one genuine Yellow Prompt history through the canonical runtime."""

from tests.src.rl.hsm_profiler.profiler_generation_test_support import (
    advance_following,
    runtime_for,
)


YELLOW_PROMPT_PREFIX = (
    9, 4, 13, 14, 7, 26, 7, 37, 26, 5, 4, 26, 6, 9, 1, 5,
)


def yellow_prompt_boundary(boundary: int = 16):
    """Reach an original Yellow decision boundary using only actual moves.

    Args:
        boundary: Number of original prefix actions to complete, from zero to16.

    Returns:
        Actual five-player runtime carrying its returned authority and tracker.

    Raises:
        ValueError: The requested boundary lies outside the original public prefix.
    """
    # The cache keeps compiled geometry, while each independent caller starts
    # from a fresh public seed-two reset before any trusted clue is learned.
    if not 0 <= boundary <= len(YELLOW_PROMPT_PREFIX):
        raise ValueError("Yellow boundary must lie within the original prefix")
    runtime = runtime_for(5)
    runtime.reset(2)
    advance_following(runtime, YELLOW_PROMPT_PREFIX[:boundary])
    return runtime
