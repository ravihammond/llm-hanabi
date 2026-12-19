# Copyright (c) 2026 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Choose the Pallas lowering before tracing the kernel on a single backend."""

import jax
from jax.experimental import pallas as pl
from jax.experimental.pallas import gpu as plgpu


def barrier():
    """Order scratch writes before later reads within one Pallas program."""
    # Interpreted programs execute their array updates sequentially on CPU.
    # Compiled GPU threads still rendezvous before sharing their results.
    if jax.default_backend() != "cpu":
        plgpu.debug_barrier()


def call(*args, **kwargs):
    """Interpret the same kernel on CPU and compile it on the training GPU.

    Args:
        *args: Pallas kernel and optional output description.
        **kwargs: Grid, outputs and compiler settings for this kernel.

    Returns:
        A callable Pallas program for the process's default backend.
    """
    # Choosing before lowering keeps GPU-only primitives out of the CPU graph.
    return pl.pallas_call(*args, interpret=jax.default_backend() == "cpu", **kwargs)
