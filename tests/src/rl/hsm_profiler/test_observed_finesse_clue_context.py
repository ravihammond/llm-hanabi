# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Preserve Donald's existing clue consequences beside observer observations."""

import functools

import jax
import jax.numpy as jnp
import pytest

from rl.conventions.h_group import hsm_types
from rl.conventions.h_group import semantic_model
from rl.hsm_profiler import boundary_inspection
from tests.src.rl.hsm_profiler.test_tentative_finesse_resolution import (
    compiled_runtime,
    runtime,
)


@functools.partial(jax.jit, static_argnames=("topology",))
def _clue_context_evidence(state, authority, topology):
    """Retain compact facts from the production classification of three clues.

    Args:
        state: Unchanged seed-one convention boundary after Cathy's white clue.
        authority: Matching batched engine facts with Donald acting.
        topology: Static five-player action and hand layout.

    Returns:
        Original and prospective response facts, focus, value, and supplier proof.
    """
    # White and rank one test Emily's protection; rank three reuses the white chain.
    actions = jnp.asarray([[11, 28, 45]], dtype=jnp.int32)
    work = semantic_model._classify_action_matrix(
        state, authority, actions, jnp.ones_like(actions, dtype=jnp.bool_), topology,
    )
    pre, analysis = work.variants.pre, work.variants.analysis
    emily_card, alice_card = state.hand_card_ids[0, 4, 3], state.hand_card_ids[0, 0, 2]
    finesse = int(hsm_types.CardNoteKind.FINESSE)

    # Prove both original suppliers belong to the same supported W3 explanation.
    plan = analysis.connection_plan
    white = plan.valid & plan.giver_valid & ((plan.identity_mask & (1 << 17)) != 0)
    established = plan.prerequisite_kinds == int(hsm_types.RouteKind.PLAY)
    emily = jnp.any(plan.candidate_card_ids == emily_card, axis=-1)
    alice = jnp.any(plan.candidate_card_ids == alice_card, axis=-1)
    supplies_one = jnp.any(
        established & emily & (plan.prerequisite_masks == 1 << 15), axis=-1
    )
    supplies_two = jnp.any(
        established & alice & (plan.prerequisite_masks == 1 << 16), axis=-1
    )
    white_chain = jnp.any(white & supplies_one & supplies_two, axis=-1)
    return {
        "original_active": work.views.variant_active[0],
        "original_gotten": work.views.gotten[0, :, emily_card],
        "original_finesse": work.views.card_notes.masks[0, :, 4, 3, finesse],
        "active": pre.active.reshape(3, -1),
        "gotten": pre.view.gotten[:, emily_card].reshape(3, -1),
        "finesse": pre.view.card_notes.masks[:, 4, 3, finesse].reshape(3, -1),
        "focus": pre.focus_card_id.reshape(3, -1),
        "good_touch": analysis.good_touch_follow.reshape(3, -1),
        "white_chain": white_chain.reshape(3, -1),
        "minimum_value": work.minimum_value[0],
        "follows": work.result.follows[0],
        "violations": work.result.violations[0],
        "overflow": work.result.capacity_overflow,
    }


def _assert_shared_clue_consequences(evidence, snapshot):
    """Check protection, focus, Good Touch, value, and established supplier reuse.

    Args:
        evidence: Compact original and clue-only facts from one classification.
        snapshot: Canonical boundary retaining Emily's unresolved owner condition.
    """
    # The owner belief stays conditional while each candidate clue passes Donald.
    original = evidence["original_active"]
    assert bool(jnp.any(original))
    assert not bool(jnp.any(evidence["original_gotten"][original]))
    assert not bool(jnp.any(evidence["original_finesse"][original]))
    active = evidence["active"]
    assert bool(jnp.all(jnp.any(active, axis=1)))
    assert bool(jnp.all(evidence["gotten"][active]))
    assert bool(jnp.all(evidence["finesse"][active] == 1 << 15))
    assert bool(jnp.all(evidence["good_touch"][active]))

    # Rank one focuses the new G1; the protected W1 alone adds no new clue value.
    expected_focus = [
        snapshot["hands"][4]["cards"][3]["card_id"],
        snapshot["hands"][4]["cards"][2]["card_id"],
        snapshot["hands"][2]["cards"][2]["card_id"],
    ]
    for index, card_id in enumerate(expected_focus):
        assert bool(jnp.all(evidence["focus"][index, active[index]] == card_id))
    assert evidence["minimum_value"].tolist() == [False, True, True]
    assert evidence["follows"].tolist() == [True, True, True]
    assert evidence["violations"].tolist() == [False, False, False]
    assert bool(jnp.all(evidence["white_chain"][2, active[2]]))
    assert not bool(jnp.any(evidence["overflow"]))


@pytest.mark.jax
def test_donalds_clue_protects_and_reuses_emilys_original_white_one(runtime):
    """Keep clue planning and the real W1 continuation on the shared semantic path.

    Args:
        runtime: Reset seed-one game retaining the shared compiled executables.
    """
    # Cathy's real white clue leaves Emily waiting for Donald's original opportunity.
    for action in (28, 4, 21):
        runtime.advance(action)
    before = runtime.inspect()
    state = runtime.state
    emily = before.snapshot["hands"][4]["cards"][3]
    assert emily["meanings"]["finesse"] == []
    assert emily["conditions"][0]["identities"] == ["W1"]
    evidence = _clue_context_evidence(
        state, boundary_inspection.batch(runtime.authority), runtime.topology,
    )
    _assert_shared_clue_consequences(evidence, before.snapshot)
    assert runtime.state is state

    # Commit exactly the previewed rank-three clue; Emily now owns the W1 response.
    assert runtime.advance(45) == {
        "follows": bool(evidence["follows"][2]),
        "violations": bool(evidence["violations"][2]),
    }
    established = runtime.inspect().snapshot
    response = established["hands"][4]["cards"][3]
    assert response["card_id"] == emily["card_id"]
    assert response["meanings"]["finesse"] == ["W1"]
    assert response["ready"]["finesse"] == ["W1"]
    assert response["conditions"] == []
    assert emily["card_id"] in {
        card["card_id"] for card in established["required_finesse_cards"]
    }

    # Her actual W1 supplies the first step and makes Alice's original W2 ready.
    assert runtime.advance(7) == {"follows": True, "violations": False}
    after = runtime.inspect().snapshot
    assert after["board"]["fireworks"]["W"] == 1
    assert not bool(jnp.any(runtime.state.hand_card_ids == emily["card_id"]))
    alice = after["hands"][0]["cards"][2]
    assert alice["card_id"] == before.snapshot["hands"][0]["cards"][2]["card_id"]
    assert alice["meanings"]["play"] == alice["ready"]["play"] == ["W2"]
    assert "W3" in after["hands"][2]["cards"][2]["meanings"]["play"]
