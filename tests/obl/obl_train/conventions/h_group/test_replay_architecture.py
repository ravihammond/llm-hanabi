"""Executable architecture invariants and durable replay behavior."""

from __future__ import annotations

import jax
import jax.numpy as jnp

from obl.obl_train.conventions.h_group.replay import CanonicalReplay
from obl.obl_train.conventions.h_group.replay.limits import MAX_HAND_SIZE
from obl.obl_train.conventions.h_group.rules.relationships.identity import (
    connection_obligation_identity,
    play_connection_identity,
)
from scripts import generate_h_group_issue_233_architecture_report as architecture
from tests.obl.obl_train.conventions.h_group.test_canonical_replay import (
    _boundary_zero_game,
)


def test_generated_architecture_invariants_hold() -> None:
    """Enforce ownership, DAG, residue, export, and physical-size gates."""

    report = architecture.render()

    assert "Module responsibility and interface map" in report
    assert "Zero-residue and deletion inventory" in report
    assert "Final public exports and no-facade proof" in report


def test_relationship_identity_is_stable_from_creation_through_obligation() -> None:
    """Relationship and child identities depend only on creation coordinates."""

    focus_identities = jnp.asarray((1, 6, 11, 16, 21), dtype=jnp.int32)
    relationships = play_connection_identity(
        jnp.asarray(3, dtype=jnp.int16),
        jnp.asarray(17, dtype=jnp.int8),
        focus_identities,
    )
    replayed = play_connection_identity(
        jnp.asarray(3, dtype=jnp.int16),
        jnp.asarray(17, dtype=jnp.int8),
        focus_identities,
    )
    obligations = connection_obligation_identity(
        relationships,
        jnp.asarray(2, dtype=jnp.int32),
    )

    assert jnp.array_equal(relationships, replayed)
    assert int(jnp.unique(relationships).size) == focus_identities.size
    assert jnp.array_equal(obligations // MAX_HAND_SIZE, relationships)


def test_selected_and_profile_requests_prepare_identical_candidate_evidence() -> None:
    """Both durable request shapes produce one identical observer boundary."""

    replay = CanonicalReplay()
    lane = replay.initialize(
        generation_id=jnp.asarray(228, dtype=jnp.uint32),
        boundary_zero_game=_boundary_zero_game(),
    )
    boundary = jnp.asarray(0, dtype=jnp.int16)
    perspective = jnp.asarray(0, dtype=jnp.int8)
    candidate = jnp.asarray(5, dtype=jnp.int8)
    legal = jnp.zeros((49,), dtype=jnp.bool_).at[candidate].set(True)
    selected_request = replay.selected_evaluation_request(
        lane.archive,
        boundary=boundary,
        perspective_player=perspective,
        selected_action_id=candidate,
        mcvp_enabled=False,
    )
    profile_request = replay.profile_evaluation_request(
        lane.archive,
        boundary=boundary,
        perspective_player=perspective,
        legal_action_mask=legal,
    )

    selected = replay.prepare(lane.archive, selected_request)
    profiled = replay.prepare(lane.archive, profile_request)

    assert jax.tree_util.tree_all(jax.tree.map(jnp.array_equal, selected, profiled))
    assert int(lane.archive.transition_count) == 0
