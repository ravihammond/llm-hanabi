# Copyright (c) 2026 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Run the same duplicate-copy rule for each target in a separate warp."""

import jax
from jax.experimental import pallas as pl
from jax.experimental.pallas import gpu as plgpu
import jax.numpy as jnp

from . import duplicates
from .matching_kernel import union


def _kernel(fields, frame, targets, output):
    """Read a single target and every identity from the original owner scope.

    Args:
        fields: Physical capacity and all independent supplier evidence.
        frame: Concealed slots and their occupancy, in owner-first order.
        targets: Four positions whose duplicate words are requested.
        output: One independently qualified identity mask per target.
    """
    # A warp covers all twenty physical cards and twenty-five identities.
    # The shared rule keeps padded positions out of every decision.
    job = pl.program_id(0)
    hand = tuple(value[jnp.arange(8)] for value in frame)
    lanes = jnp.arange(32)
    output[job] = duplicates._coverage(fields, targets[job], hand, lanes, lanes, union)


def project(fields, frame, targets):
    """Evaluate four requested owner positions with the same supplier inputs.

    Args:
        fields: Original physical and convention evidence in this scope.
        frame: Concealed positions and occupancy shared with cohort matching.
        targets: Four requested positions in physical hand order.

    Returns:
        All four independent duplicate answers in requested order.
    """
    # The caller maps the original game, observer and owner axes together.
    call = pl.pallas_call(
        _kernel, out_shape=jax.ShapeDtypeStruct((4,), jnp.uint32), grid=(4,),
        compiler_params=plgpu.TritonCompilerParams(num_warps=1, num_stages=1),
        name="hsm_copy_projection")
    return call(fields, frame, targets)
