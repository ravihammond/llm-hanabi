"""Preserve original route operands in the temporary packed program."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rl.conventions.h_group import records


@pytest.mark.jax
def test_program_preserves_complete_bytes_and_original_identity_words():
    """Round-trip every byte value without mixing progress and role flags."""
    from rl.conventions.h_group import record_program

    # Deliberately include non-semantic byte values: packing is lossless and
    # must not silently discard upper bits that ordinary games do not use.
    routes = records.empty_play_routes((256,))
    byte = jnp.arange(256, dtype=jnp.uint8)
    lane = jnp.broadcast_to(byte[:, None], routes.identities.shape)
    stage = jnp.broadcast_to(byte[:, None, None], routes.stage_roles.shape)
    routes = routes.replace(
        identities=lane.astype(jnp.int8), alive=(lane & 1) != 0,
        retired=(lane & 2) != 0, stage_roles=stage,
        conditional=(stage & 1) != 0, done=(stage & 2) != 0,
        stage_retired=(stage & 4) != 0, cursor=stage,
        candidate_enabled=jnp.uint8(255) - stage,
        stage_identity_masks=jnp.uint32(0xFFFFFFFF) ^ stage.astype(jnp.uint32))
    program = jax.jit(record_program.prepare)(routes)

    # Consumers must see the supplied operands exactly, including signed -1
    # identities and all 32 stage-mask bits. The source record stays unchanged.
    fields = ("identities", "alive", "retired", "stage_identity_masks",
              "stage_roles", "conditional", "done", "stage_retired",
              "candidate_enabled", "cursor", "identity_masks")
    for field in fields:
        np.testing.assert_array_equal(
            getattr(program, field), getattr(routes, field))
    assert sum(value.nbytes for value in program) == 256 * 170
