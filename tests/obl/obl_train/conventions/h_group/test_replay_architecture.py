"""Executable architecture invariants and durable replay behavior."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import pytest

from obl.obl_train.conventions.h_group.replay import CanonicalReplay
from obl.obl_train.conventions.h_group.projections.selected import (
    evaluate_selected_action,
)
from obl.obl_train.conventions.h_group.replay.limits import MAX_ACTIONS, MAX_HAND_SIZE
from obl.obl_train.conventions.h_group.rules.relationships.identity import (
    connection_obligation_identity,
    play_connection_identity,
)
from obl.obl_train.conventions.h_group.solver.hierarchy import reduce_hierarchy
from tests.obl.obl_train.conventions.h_group.test_canonical_replay import (
    _boundary_zero_game,
)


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
    selected_request = replay.selected_evaluation_request(
        lane.archive,
        boundary=boundary,
        perspective_player=perspective,
        mcvp_enabled=False,
    )
    profile_request = replay.profile_evaluation_request(
        lane.archive,
        boundary=boundary,
        perspective_player=perspective,
    )

    selected = replay.prepare(lane.archive, selected_request)
    profiled = replay.prepare(lane.archive, profile_request)

    assert jax.tree_util.tree_all(jax.tree.map(jnp.array_equal, selected, profiled))
    assert int(lane.archive.transition_count) == 0


def _closed_jaxpr_shapes(closed: jax.core.ClosedJaxpr) -> set[tuple[int, ...]]:
    """Return every array shape retained by a closed JAXPR and its children."""

    shapes: set[tuple[int, ...]] = set()

    def include_jaxpr(jaxpr: jax.core.Jaxpr) -> None:
        for variable in (*jaxpr.constvars, *jaxpr.invars, *jaxpr.outvars):
            shape = getattr(variable.aval, "shape", None)
            if shape is not None:
                shapes.add(tuple(shape))
        for equation in jaxpr.eqns:
            for variable in (*equation.invars, *equation.outvars):
                shape = getattr(variable.aval, "shape", None)
                if shape is not None:
                    shapes.add(tuple(shape))
            for value in equation.params.values():
                if isinstance(value, jax.core.ClosedJaxpr):
                    include_jaxpr(value.jaxpr)
                elif isinstance(value, jax.core.Jaxpr):
                    include_jaxpr(value)
                elif isinstance(value, (tuple, list)):
                    for child in value:
                        if isinstance(child, jax.core.ClosedJaxpr):
                            include_jaxpr(child.jaxpr)
                        elif isinstance(child, jax.core.Jaxpr):
                            include_jaxpr(child)

    include_jaxpr(closed.jaxpr)
    return shapes


@pytest.mark.jax
def test_selected_closed_jaxpr_has_no_action_catalogue_axis() -> None:
    """Selected training retains no catalogue-width state at any JAXPR depth."""

    replay = CanonicalReplay()
    lane = replay.initialize(
        generation_id=jnp.asarray(236, dtype=jnp.uint32),
        boundary_zero_game=_boundary_zero_game(),
    )
    selected = jnp.asarray(5, dtype=jnp.int8)

    closed = jax.make_jaxpr(
        lambda current_lane, action_id: evaluate_selected_action(
            current_lane,
            selected_action_id=action_id,
            num_players=2,
        )
    )(lane, selected)

    assert all(MAX_ACTIONS not in shape for shape in _closed_jaxpr_shapes(closed))


def test_hierarchy_preserves_follow_violation_neither_and_precedence() -> None:
    """The sole hierarchy owner makes the final outcomes mutually exclusive."""

    hierarchy = reduce_hierarchy(
        jnp.asarray(
            (
                (True, False, False, True),
                (False, False, False, False),
            ),
            dtype=jnp.bool_,
        ),
        jnp.asarray(
            (
                (False, True, False, True),
                (False, False, False, False),
            ),
            dtype=jnp.bool_,
        ),
    )

    assert jnp.array_equal(
        hierarchy.follow,
        jnp.asarray((True, False, False, False), dtype=jnp.bool_),
    )
    assert jnp.array_equal(
        hierarchy.violation,
        jnp.asarray((False, True, False, True), dtype=jnp.bool_),
    )
    assert not bool(jnp.any(hierarchy.follow & hierarchy.violation))
