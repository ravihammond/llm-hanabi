"""Differential tests for the integrated exact dense selected classifier."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import jax
import jax.numpy as jnp

from obl.obl_train.conventions.h_group.rules.clues.licenses import (
    clue_action_license_capacity,
)
from obl.obl_train.conventions.h_group.solver.capacities import (
    selected_runtime_shape,
)
from obl.obl_train.conventions.h_group.solver.plan_compilation import (
    knowledge_frame_id,
)
from obl.obl_train.conventions.h_group.solver.solve import classify_action_plan
from obl.obl_train.conventions.h_group.solver.vocabulary import KnowledgeFrameKind

_ROOT = Path(__file__).parent


def _load_sibling(name: str):
    """Load one isolated prototype module without package installation."""

    path = _ROOT / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"test_{name}", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_turn_zero_clue_matches_protected_complete_classifier() -> None:
    """Compare the complete hierarchy fold for one captured selected clue."""

    fixture = _load_sibling("trusted_fixture")
    candidate = _load_sibling("selected_classifier")
    selected_action_id = jnp.asarray(8, dtype=jnp.int8)
    plan, _, request, disabled_sources, capacity_fit = (
        fixture.finalized_selected_plan(int(selected_action_id))
    )
    frame_id = knowledge_frame_id(
        request.target_boundary,
        request.perspective_player,
        jnp.asarray(5, dtype=jnp.int32),
        KnowledgeFrameKind.ONTIC,
    )
    shape = selected_runtime_shape(5)
    expected_follow, expected_violation = classify_action_plan(
        plan,
        frame_id=frame_id,
        root_boundary=request.target_boundary,
        selected_action_id=selected_action_id,
        disabled_sources=disabled_sources,
        license_row_capacity=clue_action_license_capacity(
            shape.topology.num_players, shape.topology.hand_size
        ),
        physical_predicate_width=shape.topology.hand_size,
        knowledge_cache_capacity=shape.caches.knowledge,
    )
    actual = candidate.classify_dense_action_jit(
        plan,
        frame_id=frame_id,
        selected_action_id=selected_action_id,
        capacity_fit=capacity_fit,
    )
    jax.block_until_ready((expected_follow, expected_violation, actual))
    assert bool(actual.valid_input & actual.satisfiable)
    assert bool(actual.final_follow) == bool(expected_follow)
    assert bool(actual.final_violation) == bool(expected_violation)


def test_three_turn_play_matches_protected_truncated_classifier() -> None:
    """Compare current observable rows after a mixed accepted history."""

    fixture = _load_sibling("trusted_fixture")
    candidate = _load_sibling("selected_classifier")
    selected_action_id = jnp.asarray(4, dtype=jnp.int8)
    plan, _, request, disabled_sources, aggregate_fit = (
        fixture.finalized_selected_plan(
            int(selected_action_id), boundary_count=3
        )
    )
    # The current protected caller ignores current compiler/compaction fit and
    # classifies the stored prefix. This fixture intentionally exposes that
    # observable capacity qualification rather than treating it as success.
    assert not bool(aggregate_fit)
    frame_id = knowledge_frame_id(
        request.target_boundary,
        request.perspective_player,
        jnp.asarray(5, dtype=jnp.int32),
        KnowledgeFrameKind.ONTIC,
    )
    shape = selected_runtime_shape(5)
    expected_follow, expected_violation = classify_action_plan(
        plan,
        frame_id=frame_id,
        root_boundary=request.target_boundary,
        selected_action_id=selected_action_id,
        disabled_sources=disabled_sources,
        license_row_capacity=clue_action_license_capacity(
            shape.topology.num_players, shape.topology.hand_size
        ),
        physical_predicate_width=shape.topology.hand_size,
        knowledge_cache_capacity=shape.caches.knowledge,
    )
    actual = candidate.classify_dense_action_jit(
        plan,
        frame_id=frame_id,
        selected_action_id=selected_action_id,
        capacity_fit=jnp.asarray(True),
    )
    jax.block_until_ready((expected_follow, expected_violation, actual))
    assert bool(actual.valid_input & actual.satisfiable)
    assert bool(actual.final_follow) == bool(expected_follow)
    assert bool(actual.final_violation) == bool(expected_violation)
