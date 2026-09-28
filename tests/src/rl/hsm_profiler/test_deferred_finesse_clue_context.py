# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Use an established deferred finesse in the ordinary clue classification."""

import functools
import json

import jax
import jax.numpy as jnp
import pytest

from hanabi_live import profiler_notes
from rl.conventions.h_group import play_semantics, semantic_model
from rl.hsm_profiler import boundary_inspection, report as report_lib
from tests.src.rl.hsm_profiler.test_tentative_finesse_resolution import (
    compiled_runtime,
    runtime,
)


@functools.partial(jax.jit, static_argnames=("topology",))
def _green_supplier_evidence(state, authority, topology):
    """Read the shared supplier evidence used to classify Alice's green clues.

    Args:
        state: Convention state after Emily supplies her original G1.
        authority: Matching batched authority with Alice acting.
        topology: Static five-player hand and action geometry.

    Returns:
        Active interpretations, gotten status, and established supplier masks.
    """
    # These real clues touch Emily's already-established G2 in different ways.
    actions = jnp.asarray([[25, 44]], dtype=jnp.int32)
    work = semantic_model._classify_action_matrix(
        state, authority, actions, jnp.ones_like(actions, dtype=jnp.bool_), topology,
    )
    pre = work.variants.pre
    original = state.hand_card_ids[0, 4, 2]

    # Read the same eligibility that connection planning consumes before the clue.
    established = play_semantics.established_card_masks(pre.view)
    return {
        "active": pre.active.reshape(2, -1),
        "gotten": pre.view.gotten[:, original].reshape(2, -1),
        "supplier": established[:, 4, 2].reshape(2, -1),
        "overflow": work.result.capacity_overflow,
    }


@pytest.mark.jax
def test_alices_clues_reuse_the_established_green_supplier(runtime):
    """Use the retained finesse for clue protection, value, and actual verdicts.

    Args:
        runtime: Fresh seed-one game using shared production executables.
    """
    # Play the exact prerequisite sequence before evaluating Alice's real options.
    for action in (28, 4, 21, 45, 7, 6, 5, 33, 40, 6):
        runtime.advance(action)
    report = runtime.inspect()
    snapshot = report.snapshot
    supplier = snapshot["hands"][4]["cards"][2]
    evidence = _green_supplier_evidence(
        runtime.state, boundary_inspection.batch(runtime.authority), runtime.topology,
    )
    active = evidence["active"]
    assert bool(jnp.all(jnp.any(active, axis=1)))
    assert bool(jnp.all(evidence["gotten"][active]))
    assert bool(jnp.all((evidence["supplier"][active] & (1 << 11)) != 0))
    assert not bool(jnp.any(evidence["overflow"]))

    # Neither repeated clue gets a new card, though both remain valid play clues.
    actions = {row["action_id"]: row for row in snapshot["actions"]}
    for action_id in (25, 44):
        clue = actions[action_id]
        assert len(clue["focus"]) == 1
        assert clue["focus"][0]["card_id"] == supplier["card_id"]
        assert clue["focus"][0]["hand_slot"] == 2
        assert clue["minimum_value"] is False
        assert clue["good_touch"] is True
        assert clue["play_meaning"] is True
        assert clue["follows"] is True
        assert clue["violations"] is False

    # Capture and presentation share the canonical data, even after JSON transport.
    assert runtime.snapshot() == snapshot
    decoded = json.loads(json.dumps(report_lib.structured_boundary(report)))["result"]
    assert decoded["snapshot"] == snapshot
    transported_supplier = decoded["snapshot"]["hands"][4]["cards"][2]
    assert profiler_notes.format_card_note(transported_supplier) == "[f][g2]"
    assert supplier["meanings"]["finesse"] == ["G2"]
    assert runtime.advance(25) == {"follows": True, "violations": False}
