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
        retired=(lane & 2) != 0, evidence_allowed=(lane & 4) != 0,
        stage_roles=stage,
        conditional=(stage & 1) != 0, done=(stage & 2) != 0,
        stage_retired=(stage & 4) != 0, cursor=stage,
        candidate_enabled=jnp.uint8(255) - stage,
        stage_identity_masks=jnp.uint32(0xFFFFFFFF) ^ stage.astype(jnp.uint32))
    program = jax.jit(record_program.prepare)(routes)

    # Consumers must see the supplied operands exactly, including signed -1
    # identities and all 32 stage-mask bits. The source record stays unchanged.
    fields = (
        "identities", "alive", "retired", "evidence_allowed",
        "stage_identity_masks", "stage_roles", "conditional", "done",
        "stage_retired", "candidate_enabled", "cursor", "identity_masks",
    )
    for field in fields:
        np.testing.assert_array_equal(
            getattr(program, field), getattr(routes, field))
    assert sum(value.nbytes for value in program) == 256 * 170


@pytest.mark.jax
def test_original_route_defaults_preserve_existing_evidence_permissions():
    """Keep ordinary callers qualified while leaving unused routes empty."""
    # An empty bank grants nothing. Existing producers that omit the new option
    # retain evidence for their admitted identities, excluding unused padding.
    empty = records.empty_play_routes(())
    assert empty.evidence_allowed.tolist() == [False] * 5
    routes = records.make_play_routes(
        jnp.asarray((0, 1, 2, 3, -1), jnp.int8),
        jnp.asarray((True, False, True, True, True)),
        empty.stage_identity_masks, empty.stage_roles,
        empty.candidate_ids, empty.conditional)
    assert routes.evidence_allowed.tolist() == [True, False, True, True, False]

    # Explicitly withholding evidence preserves the interpretation and original
    # geometry; it changes neither the candidate order nor equivalence labels.
    withheld = records.make_play_routes(
        routes.identities, routes.alive, routes.stage_identity_masks,
        routes.stage_roles, routes.candidate_ids, routes.conditional,
        evidence_allowed=jnp.asarray((False, True, True, False, True)))
    assert withheld.evidence_allowed.tolist() == [
        False, False, True, False, False]
    np.testing.assert_array_equal(withheld.alive, routes.alive)
    np.testing.assert_array_equal(withheld.record_ids, routes.record_ids)
    np.testing.assert_array_equal(withheld.candidate_ids, routes.candidate_ids)
