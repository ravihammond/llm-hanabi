"""Differentials for the bounded historical Violation classifier."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from obl.obl_train.conventions.h_group.rules.clues.licenses import (
    clue_action_license_capacity,
)
from obl.obl_train.conventions.h_group.solver.plan_compilation import (
    knowledge_frame_id,
)
from obl.obl_train.conventions.h_group.solver.solve import _prepare_action_plan
from obl.obl_train.conventions.h_group.solver.vocabulary import KnowledgeFrameKind

_ROOT = Path(__file__).parent


def _load_sibling(name: str):
    """Load one isolated sibling module without package installation."""

    path = _ROOT / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"test_{name}", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_bounded_violation_fold_matches_complete_dense_fold() -> None:
    """Compare every positive-Violation root in a trusted mixed prefix."""

    fixture = _load_sibling("trusted_fixture")
    selected = _load_sibling("selected_classifier")
    candidate = _load_sibling("historical_classifier")
    boundary, request, shape, _, history = fixture.prepared_history(3)
    frame_id = knowledge_frame_id(
        request.target_boundary,
        request.perspective_player,
        boundary.replay.num_players,
        KnowledgeFrameKind.ONTIC,
    )
    context = selected.build_dense_physical_context(history.plan, frame_id)
    rows = history.plan.action_licenses
    violation = np.asarray(
        rows.valid & rows.positive & (rows.kind == 1)
    )
    root_boundaries = sorted(set(np.asarray(rows.root_boundary)[violation].tolist()))
    assert root_boundaries
    for root_boundary in root_boundaries:
        root = int(root_boundary)
        root_value = jnp.asarray(root, dtype=jnp.int16)
        action = history.historical_roots.action_id[root]
        compact, fit = _prepare_action_plan(
            history.plan,
            root_boundary=root_value,
            selected_action_id=action,
            disabled_sources=jnp.zeros_like(history.plan.sources.valid),
            license_row_capacity=clue_action_license_capacity(
                shape.topology.num_players, shape.topology.hand_size
            ),
            physical_predicate_width=shape.topology.hand_size,
        )
        historical_frame = knowledge_frame_id(
            root_value,
            history.historical_roots.observer,
            boundary.replay.num_players,
            KnowledgeFrameKind.ONTIC,
        )
        expected_context = selected.build_dense_physical_context(
            history.plan, historical_frame
        )
        expected = selected.classify_dense_action_with_context(
            compact,
            context=expected_context,
            frame_id=historical_frame,
            selected_action_id=action,
            capacity_fit=fit,
        )
        actual = candidate.classify_historical_violation_with_context_jit(
            compact,
            context=context,
            frame_id=historical_frame,
            selected_action_id=action,
            capacity_fit=fit,
        )
        jax.block_until_ready((expected, actual))
        assert bool(actual.valid_input & expected.valid_input)
        np.testing.assert_array_equal(
            np.asarray(context.base_words), np.asarray(expected_context.base_words)
        )
        assert bool(actual.satisfiable) == bool(expected.satisfiable)
        assert bool(actual.universal_final_violation) == bool(
            expected.universal_final_violation
        )
        np.testing.assert_array_equal(
            np.asarray(actual.universal_rule_violation),
            np.asarray(expected.universal_rule_violation),
        )
