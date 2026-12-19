# Copyright (c) 2026 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Select only the giver when considering a hypothetical clue."""

import jax.numpy as jnp


def inactive(program, output, row, empty):
    """Pass only immutable grants to unchanged reverse-direction donors."""
    # For a giver-only question the recipient's own opinion is never consulted.
    # The final match selects the original giver evidence, and still reads
    # the new literal premises when deriving its permission exceptions.
    from . import round_kernel, semantic_kernel

    round_kernel._permissions(program.reader, row, output.grants, program.prior)
    output.simplified[jnp.arange(4), row] = jnp.zeros(4, output.simplified.dtype)
    answer = output.matched
    zero = jnp.zeros(32, jnp.uint32)
    lanes = jnp.arange(32)
    semantic_kernel._write(answer, row, lanes, lanes < 20, empty.words, zero, zero)
    answer.feasible[row] = jnp.uint32(1)
    answer.simplified[row] = jnp.uint32(0)


def primary(bank, active):
    """Condition a new SELF only if that hand can lend its answer."""
    witness = getattr(bank, "witness", None)
    return (active if witness is None else active & (witness < 0)), witness
