"""Exact dense selected/historical fold for the reviewed four-card fragment."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import NamedTuple

import jax
import jax.numpy as jnp

from obl.obl_train.conventions.h_group.replay.limits import (
    NUM_IDENTITIES,
    STANDARD_IDENTITY_COPY_COUNTS,
)
from obl.obl_train.conventions.h_group.solver.plan_compilation import (
    knowledge_frame_id,
)
from obl.obl_train.conventions.h_group.solver.state import restore_solver_state
from obl.obl_train.conventions.h_group.solver.vocabulary import (
    DecisionKind,
    KnowledgeFrameKind,
    LicenseKind,
    NUM_CLASSIFIERS,
)

_ROOT = Path(__file__).parent


def _load_sibling(name: str):
    """Load an isolated sibling module without mutating package state."""

    path = _ROOT / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"integrated_{name}", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


dense_mask = _load_sibling("../dense-physical-mask/dense_mask")
frame_solver = _load_sibling("frame_solver")
normalizer = _load_sibling("normalizer")

_COPY_COUNTS = jnp.asarray(STANDARD_IDENTITY_COPY_COUNTS, dtype=jnp.int8)
_IDENTITY_BITS = jnp.left_shift(
    jnp.uint32(1), jnp.arange(NUM_IDENTITIES, dtype=jnp.uint32)
)
_GROUP_COUNT = 2 * 2 * NUM_CLASSIFIERS


class DensePhysicalContext(NamedTuple):
    """One exact shared physical relation and its stable-card projection."""

    valid_input: jax.Array
    base_words: jax.Array
    identity_domains: jax.Array
    card_valid: jax.Array
    frontier_valid: jax.Array
    frontier_cards: jax.Array
    satisfiable: jax.Array
    frame_id: jax.Array


class DenseSelectedFold(NamedTuple):
    """Protected-compatible selected and historical hierarchy reductions."""

    valid_input: jax.Array
    satisfiable: jax.Array
    universal_rule_violation: jax.Array
    final_follow: jax.Array
    final_violation: jax.Array
    universal_final_violation: jax.Array


def _branch_domains_are_canonical(plan):
    """Check that every current clue branch has the exact Boolean domain."""

    branch = plan.decisions.valid & (
        plan.decisions.kind == int(DecisionKind.BRANCH)
    )
    return branch, jnp.all(
        ~branch | (plan.decisions.domain_mask == jnp.uint32(3))
    )


def _all_false_state(plan):
    """Fix every current clue-branch Decision false and validate its domain."""

    branch, branch_domains_valid = _branch_domains_are_canonical(plan)
    domains = jnp.where(branch, jnp.uint32(1), plan.decisions.domain_mask)
    return restore_solver_state(plan, domains), branch_domains_valid


def _frontier_and_residual(solution):
    """Extract four ambiguous cards and residual exact-copy capacities."""

    domains = jnp.where(
        solution.card_valid, solution.identity_domains, jnp.uint32(0)
    )
    widths = jax.lax.population_count(domains).astype(jnp.int32)
    ambiguous = solution.card_valid & (widths > 1)
    frontier_count = jnp.sum(ambiguous, dtype=jnp.int32)
    frontier_cards = jnp.nonzero(ambiguous, size=4, fill_value=-1)[0]
    frontier_valid = jnp.arange(4, dtype=jnp.int32) < frontier_count
    safe_frontier = jnp.maximum(frontier_cards, 0)
    frontier_domains = jnp.where(
        frontier_valid, domains[safe_frontier], jnp.uint32(0)
    )
    fixed = solution.card_valid & (widths == 1)
    fixed_identity = jnp.argmax(
        (domains[:, None] & _IDENTITY_BITS[None, :]) != 0, axis=1
    )
    fixed_count = (
        jnp.zeros((NUM_IDENTITIES,), dtype=jnp.int8)
        .at[fixed_identity]
        .add(fixed.astype(jnp.int8))
    )
    return (
        domains,
        frontier_count,
        frontier_valid,
        frontier_cards,
        frontier_domains,
        _COPY_COUNTS - fixed_count,
    )


def build_dense_physical_context(plan, frame_id) -> DensePhysicalContext:
    """Build the exact 25^4 all-false physical base once for one call."""

    state, branch_domains_valid = _all_false_state(plan)
    frame = frame_solver.solve_knowledge_frame_fast(plan, frame_id, state)
    (
        domains,
        frontier_count,
        frontier_valid,
        frontier_cards,
        frontier_domains,
        residual,
    ) = _frontier_and_residual(frame.solution)
    context_valid = (
        branch_domains_valid
        & frame.valid_input
        & frame.frontier_within_bound
        & (frontier_count <= 4)
        & jnp.all(residual >= 0)
    )
    base = dense_mask.build_physical_base(
        frontier_valid,
        frontier_domains,
        residual,
        context_valid & frame.solution.satisfiable,
    )
    return DensePhysicalContext(
        context_valid,
        base,
        domains,
        frame.solution.card_valid,
        frontier_valid,
        frontier_cards,
        frame.solution.satisfiable,
        frame_id,
    )


def _context_is_canonical(context):
    """Validate the internal shared-base satisfiability and packed tail."""

    tail = jnp.uint32(dense_mask.LAST_WORD_MASK)
    base_nonempty = jnp.any(context.base_words != 0)
    return (
        ((context.base_words[-1] & ~tail) == 0)
        & (context.satisfiable == base_nonempty)
    )


def _license_semantic_gate(plan, frame_id, selected_action_id):
    """Evaluate the only nonphysical gate retained by current writers."""

    licenses = plan.action_licenses
    source_capacity = plan.sources.valid.size
    source_ids = licenses.source_id.astype(jnp.int32)
    source_in_range = (source_ids >= 0) & (source_ids < source_capacity)
    safe_source = jnp.clip(source_ids, 0, source_capacity - 1)
    frame_in_range = (frame_id >= 0) & (frame_id < plan.knowledge_frames.valid.size)
    safe_frame = jnp.clip(frame_id, 0, plan.knowledge_frames.valid.size - 1)
    frame_boundary = plan.knowledge_frames.boundary[safe_frame]
    source_active = (source_ids < 0) | (
        source_in_range
        & plan.sources.valid[safe_source]
        & (plan.sources.available_from_boundary[safe_source] <= frame_boundary)
    )
    row_valid = (
        (licenses.action_id == selected_action_id)
        & (licenses.root_boundary == frame_boundary)
        & (licenses.classifier_id >= 0)
        & (licenses.classifier_id < NUM_CLASSIFIERS)
        & (licenses.kind >= int(LicenseKind.FOLLOW))
        & (licenses.kind <= int(LicenseKind.VIOLATION))
        & ((source_ids < 0) | source_in_range)
    )
    fragment_valid = (
        frame_in_range
        & plan.knowledge_frames.valid[safe_frame]
        & jnp.all(~licenses.valid | row_valid)
    )
    return licenses.valid & source_active, fragment_valid


def _pack_rectangles(valid, groups, masks):
    """Compact sparse per-license clauses into one canonical prefix."""

    count = jnp.sum(valid, dtype=jnp.int32)
    packed = jnp.nonzero(valid, size=valid.size, fill_value=0)[0]
    packed_valid = jnp.arange(valid.size, dtype=jnp.int32) < count
    return packed_valid, groups[packed], masks[packed]


def _compile_rule_masks(plan, context, frame_id, selected_action_id):
    """Compile asserted/retracted Follow and Violation masks exactly."""

    license_enabled, semantic_valid = _license_semantic_gate(
        plan, frame_id, selected_action_id
    )
    ir = normalizer.normalize_action_license_rectangles(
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
    row_kind = plan.action_licenses.kind[license_ids].astype(jnp.int32)
    row_negative = (~plan.action_licenses.positive[license_ids]).astype(jnp.int32)
    row_classifier = plan.action_licenses.classifier_id[license_ids].astype(jnp.int32)
    groups = (row_kind * 2 + row_negative) * NUM_CLASSIFIERS + row_classifier
    rectangle_valid = ir.rectangle_valid & license_enabled[license_ids]
    packed = _pack_rectangles(rectangle_valid, groups, ir.axis_masks)
    grouped, grouped_valid = dense_mask.compile_rectangle_groups_matmul(
        *packed, group_count=_GROUP_COUNT
    )
    grouped &= context.base_words[None, :]
    grouped = grouped.reshape(2, 2, NUM_CLASSIFIERS, dense_mask.WORD_COUNT)
    rule = grouped[:, 0] & ~grouped[:, 1]
    violation = rule[int(LicenseKind.VIOLATION)]
    follow = rule[int(LicenseKind.FOLLOW)] & ~violation
    _, branch_valid = _branch_domains_are_canonical(plan)
    return (
        follow,
        violation,
        ir.valid_input
        & semantic_valid
        & grouped_valid
        & branch_valid
        & _context_is_canonical(context)
        & (context.frame_id == frame_id),
    )


def classify_dense_action(
    plan,
    *,
    frame_id,
    selected_action_id,
    capacity_fit,
) -> DenseSelectedFold:
    """Build one base and return exact folds on the supported fragment."""

    context = build_dense_physical_context(plan, frame_id)
    return classify_dense_action_with_context(
        plan,
        context=context,
        frame_id=frame_id,
        selected_action_id=selected_action_id,
        capacity_fit=capacity_fit,
    )


def classify_dense_action_with_context(
    plan,
    *,
    context: DensePhysicalContext,
    frame_id,
    selected_action_id,
    capacity_fit,
) -> DenseSelectedFold:
    """Fold one root against a source-reviewed shared physical context."""

    rule_follow, rule_violation, classifier_valid = _compile_rule_masks(
        plan, context, frame_id, selected_action_id
    )
    base = context.base_words
    satisfiable = jnp.any(base != 0)
    hierarchy_violation = jnp.bitwise_or.reduce(rule_violation, axis=0)
    hierarchy_follow = (
        jnp.bitwise_or.reduce(rule_follow, axis=0) & ~hierarchy_violation
    )
    outside_rule_violation = base[None, :] & ~rule_violation
    outside_follow = base & ~hierarchy_follow
    outside_violation = base & ~hierarchy_violation
    valid_input = context.valid_input & classifier_valid & capacity_fit
    return DenseSelectedFold(
        valid_input,
        valid_input & satisfiable,
        valid_input
        & satisfiable
        & ~jnp.any(outside_rule_violation != 0, axis=1),
        valid_input & satisfiable & ~jnp.any(outside_follow != 0),
        valid_input & jnp.any((base & hierarchy_violation) != 0),
        valid_input & satisfiable & ~jnp.any(outside_violation != 0),
    )


classify_dense_action_jit = jax.jit(classify_dense_action)
