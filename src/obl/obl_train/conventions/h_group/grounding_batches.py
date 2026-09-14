# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Skip previously impossible matching rows while retaining full result shapes."""

from __future__ import annotations

import jax
import jax.numpy as jnp


def _repair_compact(repair, problems, feasible, matching, failed, width):
    """Repair the retained rows and restore their original batch positions.

    Args:
        repair: Existing full-frame repair callable.
        problems: Matching constraints with a leading frame axis.
        feasible: Previous frame feasibility flags [F].
        matching: Previous card assignments [F, N].
        failed: Full-shaped result containing the established failure sentinels.
        width: Static row capacity containing every previously feasible frame.

    Returns:
        Full-shaped repair results, with skipped impossible rows unchanged.
    """
    # Gather every possible frame before any padded rows, keeping their order.
    indices = jnp.argsort(~feasible, stable=True)[:width]
    packed = jax.tree.map(
        lambda value: value[indices], (problems, feasible, matching)
    )
    result = repair(*packed)

    # Only these original positions can gain support; all other rows stay failed.
    return jax.tree.map(
        lambda empty, value: empty.at[indices].set(value), failed, result
    )


def repair_frames(repair, problems, feasible, matching, failed):
    """Use a smaller matching batch when all possible rows fit inside it.

    Args:
        repair: Existing full-frame repair callable with its static options set.
        problems: Matching constraints with card domains shaped [F, N].
        feasible: Previous frame feasibility flags [F], which cannot recover.
        matching: Previous card assignments [F, N].
        failed: Full-shaped result containing the established failure sentinels.

    Returns:
        Exact full-shaped results from compact repair or the original full path.
        Empty-card and very small batches keep the original path unchanged.
    """
    # Empty-card results have their own contract; small batches need no packing.
    frames, cards = problems.domains.shape
    if cards == 0 or frames < 4:
        return repair(problems, feasible, matching)

    # Reserve a power-of-two batch up to half size, leaving room for new rows.
    width = 1 << ((frames // 2).bit_length() - 1)
    return jax.lax.cond(
        jnp.count_nonzero(feasible) <= width,
        lambda: _repair_compact(
            repair, problems, feasible, matching, failed, width
        ),
        lambda: repair(problems, feasible, matching),
    )
