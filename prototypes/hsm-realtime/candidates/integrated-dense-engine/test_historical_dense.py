"""Differential tests for dense two-stage Mistaken Action resolution."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import jax
import jax.numpy as jnp

from obl.obl_train.conventions.h_group.history.fixed_point import (
    resolve_mistaken_actions,
)
from obl.obl_train.conventions.h_group.solver.plan_compilation import (
    knowledge_frame_id,
)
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


def test_three_turn_dense_mistaken_state_matches_protected_fixed_point() -> None:
    """Compare final Source and Mistaken masks on a trusted history prefix."""

    fixture = _load_sibling("trusted_fixture")
    classifier = _load_sibling("selected_classifier")
    candidate = _load_sibling("historical_dense")
    boundary, request, shape, _, history = fixture.prepared_history(3)
    frame_id = knowledge_frame_id(
        request.target_boundary,
        request.perspective_player,
        boundary.replay.num_players,
        KnowledgeFrameKind.ONTIC,
    )
    context = classifier.build_dense_physical_context(history.plan, frame_id)
    expected, expected_work, expected_fit = resolve_mistaken_actions(
        request, history, shape
    )
    actual = candidate.resolve_mistaken_actions_dense_jit(
        request, history, shape, context
    )
    jax.block_until_ready((expected, expected_work, expected_fit, actual))
    assert bool(actual.valid_input & actual.within_capacity & expected_fit)
    assert int(actual.pass_count) == int(
        expected_work.mistaken_action_fixed_point_passes
    )
    assert jax.tree_util.tree_all(
        jax.tree.map(jax.numpy.array_equal, actual.resolution, expected)
    )


def test_mixed_history_retains_exact_activation_normalized_fit() -> None:
    """Separate the protected poisoned aggregate from active-writer fit."""

    fixture = _load_sibling("trusted_fixture")
    candidate = _load_sibling("accepted_history")
    boundary, request, _, compilation, protected = fixture.prepared_history(3)
    actual = candidate.interpret_accepted_actions_with_fit(
        boundary, compilation, request
    )
    jax.block_until_ready(actual)
    assert not bool(protected.within_capacity)
    assert not bool(actual.history.within_capacity)
    assert bool(actual.accepted_complete_fit)
    assert jax.tree_util.tree_all(
        jax.tree.map(
            lambda left, right: jnp.array_equal(left, right),
            actual.history,
            protected,
        )
    )


def test_structural_certificate_rejects_guard_and_license_orphans() -> None:
    """Exercise the independently identified all-false proof counterexamples."""

    fixture = _load_sibling("trusted_fixture")
    candidate = _load_sibling("historical_dense")
    _, _, _, _, history = fixture.prepared_history(3)
    plan = history.plan

    def accepted(candidate_plan):
        candidate_history = history.replace(plan=candidate_plan)
        return bool(
            candidate.accepted_plan_source_guard_certificate(candidate_history)
        )

    assert accepted(plan)
    decision_id = int(plan.guards.decision_id[0])
    wrong_domain = plan.replace(
        decisions=plan.decisions.replace(
            domain_size=plan.decisions.domain_size.at[decision_id].set(1)
        )
    )
    assert not accepted(wrong_domain)
    false_guard = plan.replace(
        guards=plan.guards.replace(
            allowed_value_mask=plan.guards.allowed_value_mask.at[0].set(1)
        )
    )
    assert not accepted(false_guard)
    bad_prefix = plan.replace(guards=plan.guards.replace(count=jnp.int32(0)))
    assert not accepted(bad_prefix)
    missing_guard = plan.replace(
        play_connections=plan.play_connections.replace(
            guard_id=plan.play_connections.guard_id.at[0].set(-1)
        )
    )
    assert not accepted(missing_guard)
    required = plan.action_licenses.replace(
        required_source_count=plan.action_licenses.required_source_count.at[0].set(1),
        required_source_ids=plan.action_licenses.required_source_ids.at[0, 0].set(0),
    )
    assert not accepted(plan.replace(action_licenses=required))
    roots = history.historical_roots.replace(
        valid=history.historical_roots.valid.at[0].set(False).at[1].set(True)
    )
    malformed = history.replace(historical_roots=roots)
    assert not bool(
        candidate.accepted_plan_source_guard_certificate(malformed)
    )
