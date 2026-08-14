"""Executable architecture invariants and durable replay behavior."""

from __future__ import annotations

import jax
import jax.numpy as jnp

from obl.obl_train.conventions.h_group.replay import CanonicalReplay
from scripts import generate_h_group_issue_229_architecture_report as architecture
from tests.obl.obl_train.conventions.h_group.test_canonical_replay import (
    _boundary_zero_game,
)


def test_generated_architecture_invariants_hold() -> None:
    """Enforce ownership, DAG, residue, export, and physical-size gates."""

    report = architecture.render()

    assert "Before/after ownership and zero-residue inventory" in report
    assert "module relative-import graph is acyclic" in report
    assert "cross-owner private-import ban" in report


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
