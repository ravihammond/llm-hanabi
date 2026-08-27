"""Bounded exact Violation-only classifier for one historical root."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import NamedTuple

import jax
import jax.numpy as jnp

from obl.obl_train.conventions.h_group.solver.vocabulary import (
    LicenseKind,
    NUM_CLASSIFIERS,
)

_ROOT = Path(__file__).parent


def _load_sibling(name: str):
    """Load one isolated sibling module without package installation."""

    path = _ROOT / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"historical_{name}", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


dense_mask = _load_sibling("../dense-physical-mask/dense_mask")
selected_classifier = _load_sibling("selected_classifier")

HISTORICAL_VIOLATION_RECTANGLE_CAPACITY = 180
_GROUP_COUNT = 2 * NUM_CLASSIFIERS


class HistoricalViolationFold(NamedTuple):
    """Exact universal Violation evidence for one historical root."""

    valid_input: jax.Array
    satisfiable: jax.Array
    universal_rule_violation: jax.Array
    universal_final_violation: jax.Array
    rectangle_count: jax.Array


def _compile_at_capacity(valid, groups, masks, capacity):
    """Compile one statically bucketed exact rectangle union."""

    packed = jnp.nonzero(valid, size=capacity, fill_value=0)[0]
    packed_valid = jnp.arange(capacity, dtype=jnp.int32) < jnp.sum(
        valid, dtype=jnp.int32
    )
    return dense_mask.compile_rectangle_groups_matmul(
        packed_valid,
        groups[packed],
        masks[packed],
        group_count=_GROUP_COUNT,
    )


def _compile_bounded(valid, groups, masks):
    """Dispatch among fixed exact rank buckets without host control."""

    count = jnp.sum(valid, dtype=jnp.int32)
    thresholds = jnp.asarray((16, 42, 90), dtype=jnp.int32)
    bucket = jnp.sum(count > thresholds, dtype=jnp.int32)
    branches = (
        lambda _: _compile_at_capacity(valid, groups, masks, 16),
        lambda _: _compile_at_capacity(valid, groups, masks, 42),
        lambda _: _compile_at_capacity(valid, groups, masks, 90),
        lambda _: _compile_at_capacity(
            valid, groups, masks, HISTORICAL_VIOLATION_RECTANGLE_CAPACITY
        ),
    )
    grouped, grouped_valid = jax.lax.switch(bucket, branches, None)
    return grouped, grouped_valid, count <= HISTORICAL_VIOLATION_RECTANGLE_CAPACITY, count


def classify_historical_violation_with_context(
    plan,
    *,
    context,
    frame_id,
    selected_action_id,
    capacity_fit,
) -> HistoricalViolationFold:
    """Compile only historical Violation rows into an exact bounded fold."""

    enabled, semantic_valid = selected_classifier._license_semantic_gate(
        plan, frame_id, selected_action_id
    )
    ir = selected_classifier.normalizer.normalize_action_license_rectangles(
        plan.action_licenses,
        plan.physical_predicate_sets,
        plan.action_licenses.valid,
        context.frontier_valid,
        context.frontier_cards,
        context.identity_domains,
        context.card_valid,
        context.satisfiable,
    )
    license_ids = ir.rectangle_license_id.astype(jnp.int32)
    rows = plan.action_licenses
    kind = rows.kind[license_ids].astype(jnp.int32)
    negative = (~rows.positive[license_ids]).astype(jnp.int32)
    classifier = rows.classifier_id[license_ids].astype(jnp.int32)
    group = negative * NUM_CLASSIFIERS + classifier
    relevant = (
        ir.rectangle_valid
        & enabled[license_ids]
        & (kind == int(LicenseKind.VIOLATION))
    )
    grouped, grouped_valid, rank_fit, count = _compile_bounded(
        relevant, group, ir.axis_masks
    )
    query_valid, satisfiable, rule, final = dense_mask.historical_violation_query(
        context.base_words, grouped, classifier_count=NUM_CLASSIFIERS
    )
    _, branch_valid = selected_classifier._branch_domains_are_canonical(plan)
    valid = (
        context.valid_input
        & semantic_valid
        & ir.valid_input
        & rank_fit
        & grouped_valid
        & query_valid
        & branch_valid
        & capacity_fit
        & selected_classifier._context_is_canonical(context)
    )
    return HistoricalViolationFold(
        valid,
        valid & satisfiable,
        valid & satisfiable & rule,
        valid & satisfiable & final,
        count,
    )


classify_historical_violation_with_context_jit = jax.jit(
    classify_historical_violation_with_context
)
