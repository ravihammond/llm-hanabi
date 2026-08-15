"""Executable architecture invariants and durable replay behavior."""

from __future__ import annotations

import ast
from collections import Counter

import jax
import jax.numpy as jnp

from obl.obl_train.conventions.h_group.replay import CanonicalReplay
from obl.obl_train.conventions.h_group.replay.limits import MAX_HAND_SIZE
from obl.obl_train.conventions.h_group.rules.relationships.identity import (
    connection_obligation_identity,
    play_connection_identity,
)
from obl.obl_train.conventions.h_group.solver.hierarchy import reduce_hierarchy
from scripts import generate_h_group_issue_235_architecture_report as architecture
from tests.obl.obl_train.conventions.h_group.test_canonical_replay import (
    _boundary_zero_game,
)


def test_generated_architecture_invariants_hold() -> None:
    """Enforce ownership, DAG, residue, export, and physical-size gates."""

    report = architecture.render()
    responsibility_map = report.split(
        "## Module responsibility and interface map\n", maxsplit=1
    )[1].split("## Permitted dependency direction\n", maxsplit=1)[0]
    mapped_modules = {
        line.split("`")[1]
        for line in responsibility_map.splitlines()
        if line.startswith("| `")
    }
    function_report = report.split(
        "### Affected function and method line counts\n", maxsplit=1
    )[1].split("### Explicit decomposition and cohesion review\n", maxsplit=1)[0]
    reported_functions: Counter[tuple[str, str, int]] = Counter()
    for line in function_report.splitlines():
        if not line.startswith("| `"):
            continue
        relative, qualified_name, line_count = (
            column.strip() for column in line.strip("|").split("|")
        )
        reported_functions[
            (
                relative.strip("`"),
                qualified_name.strip("`").rsplit(".", maxsplit=1)[-1],
                int(line_count),
            )
        ] += 1

    expected_functions: Counter[tuple[str, str, int]] = Counter()
    for relative in architecture.AFFECTED_CURRENT_PATHS:
        path = architecture.PACKAGE / relative
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            first_line = min(
                (decorator.lineno for decorator in node.decorator_list),
                default=node.lineno,
            )
            expected_functions[
                (relative, node.name, (node.end_lineno or node.lineno) - first_line + 1)
            ] += 1

    assert "Module responsibility and interface map" in report
    assert mapped_modules == architecture.AFFECTED_CURRENT_PATHS
    assert reported_functions == expected_functions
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
