"""Differential tests for activation-normalized current-action compilation."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import jax
import jax.numpy as jnp

from obl.obl_train.conventions.h_group.history.fixed_point import (
    resolve_mistaken_actions,
)
from obl.obl_train.conventions.h_group.history.interpretation import (
    compile_current_action_plan,
    prepare_current_action,
)

_ROOT = Path(__file__).parent


def _load_sibling(name: str):
    """Load one isolated sibling module without package installation."""

    path = _ROOT / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"test_{name}", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_mixed_history_current_play_matches_protected_plan() -> None:
    """Preserve stored rows while separating current active-writer fit."""

    fixture = _load_sibling("trusted_fixture")
    candidate = _load_sibling("current_action")
    boundary, request, shape, compilation, history = fixture.prepared_history(3)
    fixed, _, fixed_fit = resolve_mistaken_actions(request, history, shape)
    prepared = prepare_current_action(
        boundary, compilation, request, history, fixed.disabled_sources
    )
    action = jnp.asarray(4, dtype=jnp.int8)
    expected = compile_current_action_plan(
        boundary, compilation, request, prepared, action
    )
    actual = candidate.compile_current_action_with_fit(
        boundary, compilation, request, prepared, action
    )
    jax.block_until_ready((expected, actual))
    assert bool(fixed_fit)
    assert not bool(expected.within_capacity)
    assert bool(actual.current_complete_fit)
    assert jax.tree_util.tree_all(
        jax.tree.map(jnp.array_equal, actual.finalized, expected)
    )
