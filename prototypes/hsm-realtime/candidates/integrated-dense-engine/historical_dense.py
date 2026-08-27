"""Two-stage exact dense Mistaken Action resolution for the reviewed fragment."""

from __future__ import annotations

import importlib.util
from functools import partial
from pathlib import Path
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import lax

from obl.obl_train.conventions.h_group.history.fixed_point import (
    MistakenActionResolution,
    _disable_proven_sources,
    _mistaken_actions_from_proofs,
    _proven_historical_roots,
    empty_mistaken_actions,
)
from obl.obl_train.conventions.h_group.rules.clues.licenses import (
    clue_action_license_capacity,
)
from obl.obl_train.conventions.h_group.solver.plan_compilation import (
    knowledge_frame_id,
)
from obl.obl_train.conventions.h_group.solver.solve import _prepare_action_plan
from obl.obl_train.conventions.h_group.solver.vocabulary import (
    DecisionKind,
    KnowledgeFrameKind,
    LicenseKind,
    NUM_CLASSIFIERS,
)
from obl.obl_train.conventions.h_group.rules.meaning import Classifier

_ROOT = Path(__file__).parent


def _load_sibling(name: str):
    """Load one isolated sibling module without package installation."""

    path = _ROOT / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"integrated_{name}", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


selected_classifier = _load_sibling("selected_classifier")
historical_classifier = _load_sibling("historical_classifier")


class DenseHistoricalPass(NamedTuple):
    """Fixed-capacity root results from one disabled-Source cut."""

    satisfiable: jax.Array
    universal_final_violation: jax.Array
    universal_rule_violation: jax.Array
    within_capacity: jax.Array
    valid_input: jax.Array


class DenseMistakenResult(NamedTuple):
    """Two-stage Mistaken state plus specialization evidence."""

    resolution: MistakenActionResolution
    within_capacity: jax.Array
    valid_input: jax.Array
    pass_count: jax.Array


def _valid_prefix(valid, count):
    """Check one counted fixed-capacity table prefix."""

    axis = jnp.arange(valid.size, dtype=jnp.int32)
    return (
        (count >= 0)
        & (count <= valid.size)
        & jnp.all(valid == (axis < count))
    )


def _canonical_true_guards(plan, row_valid, guard_id, source_id=None):
    """Require every selected row to use one valid true-only clue Guard."""

    guard_capacity = plan.guards.valid.size
    guard_in_range = (guard_id >= 0) & (guard_id < guard_capacity)
    safe_guard = jnp.clip(guard_id, 0, guard_capacity - 1)
    decision_id = plan.guards.decision_id[safe_guard]
    decision_capacity = plan.decisions.valid.size
    decision_in_range = (decision_id >= 0) & (decision_id < decision_capacity)
    safe_decision = jnp.clip(decision_id, 0, decision_capacity - 1)
    canonical = (
        guard_in_range
        & plan.guards.valid[safe_guard]
        & (plan.guards.allowed_value_mask[safe_guard] == jnp.uint32(2))
        & decision_in_range
        & plan.decisions.valid[safe_decision]
        & (plan.decisions.kind[safe_decision] == int(DecisionKind.BRANCH))
        & (plan.decisions.domain_size[safe_decision] == 2)
        & (plan.decisions.domain_mask[safe_decision] == jnp.uint32(3))
    )
    if source_id is not None:
        source_capacity = plan.sources.valid.size
        source_in_range = (source_id >= 0) & (source_id < source_capacity)
        safe_source = jnp.clip(source_id, 0, source_capacity - 1)
        canonical &= source_in_range
        canonical &= plan.sources.valid[safe_source]
        canonical &= ~plan.sources.literal[safe_source]
        canonical &= plan.guards.source_id[safe_guard] == source_id
        canonical &= plan.decisions.source_id[safe_decision] == source_id
    return jnp.all(~row_valid | canonical)


def _plan_prefix_certificate(plan):
    """Validate counted prefixes for every selected-proof relation."""

    tables = (
        plan.decisions,
        plan.guards,
        plan.knowledge_frames,
        plan.identity_restrictions,
        plan.cardinalities,
        plan.focused_interpretations,
        plan.play_connections,
        plan.play_prerequisites,
        plan.witnesses,
        plan.obligations,
        plan.progress,
        plan.action_licenses,
        plan.sources,
        plan.provenance,
        plan.output_contributions,
        plan.physical_predicate_sets,
        plan.predicate_formulas,
    )
    valid = jnp.asarray(True)
    for table in tables:
        valid &= _valid_prefix(table.valid, table.count)
    return valid


def _source_mapping_certificate(history):
    """Validate one unique nonliteral Source per mapped clue transition."""

    sources = history.plan.sources
    source_ids = history.source_by_transition.astype(jnp.int32)
    source_axis = jnp.arange(sources.valid.size, dtype=jnp.int32)
    mapped_count = jnp.sum(
        source_ids[:, None] == source_axis[None, :], axis=0, dtype=jnp.int32
    )
    transition_in_range = (
        (sources.source_transition_index >= 0)
        & (sources.source_transition_index < source_ids.size)
    )
    safe_transition = jnp.clip(
        sources.source_transition_index, 0, source_ids.size - 1
    )
    source_in_range = (source_ids >= 0) & (source_ids < sources.valid.size)
    safe_source = jnp.clip(source_ids, 0, sources.valid.size - 1)
    forward = jnp.all(
        (source_ids == -1) | (source_in_range & sources.valid[safe_source])
    )
    reverse = (
        (mapped_count == 1)
        & transition_in_range
        & (source_ids[safe_transition] == source_axis)
        & (
            sources.available_from_boundary
            == sources.source_transition_index + 1
        )
        & ~sources.literal
    )
    return (
        _valid_prefix(sources.valid, sources.count)
        & forward
        & jnp.all(~sources.valid | reverse)
    )


def _constraint_guard_certificate(plan, table):
    """Validate every guarded row and every Source-owned constraint."""

    guarded = table.valid & (table.guard_id >= 0)
    sourced = table.valid & (table.source_id >= 0)
    return (
        jnp.all(~table.valid | (table.guard_id >= -1))
        & jnp.all(~table.valid | (table.source_id >= -1))
        & _canonical_true_guards(plan, guarded, table.guard_id)
        & _canonical_true_guards(
            plan, sourced, table.guard_id, table.source_id
        )
    )


def _parent_connection_certificate(plan, table):
    """Validate a relationship child against its parent Connection."""

    connections = plan.play_connections
    parent_id = table.connection_id.astype(jnp.int32)
    parent_in_range = (parent_id >= 0) & (parent_id < connections.valid.size)
    safe_parent = jnp.clip(parent_id, 0, connections.valid.size - 1)
    canonical = (
        parent_in_range
        & connections.valid[safe_parent]
        & (table.relationship_id == connections.relationship_id[safe_parent])
        & (table.guard_id == connections.guard_id[safe_parent])
    )
    if hasattr(table, "source_id"):
        canonical &= table.source_id == connections.source_id[safe_parent]
    return jnp.all(~table.valid | canonical)


def _connection_child_slices_are_canonical(plan):
    """Validate bounded prerequisite and witness ownership slices."""

    connections = plan.play_connections
    prerequisites = plan.play_prerequisites
    connection_axis = jnp.arange(connections.valid.size, dtype=jnp.int32)
    prerequisite_axis = jnp.arange(prerequisites.valid.size, dtype=jnp.int32)
    start = connections.prerequisite_start.astype(jnp.int32)
    count = connections.prerequisite_count.astype(jnp.int32)
    expected = (
        connections.valid[:, None]
        & (prerequisite_axis[None, :] >= start[:, None])
        & (prerequisite_axis[None, :] < (start + count)[:, None])
    )
    owned = prerequisites.valid[None, :] & (
        prerequisites.connection_id[None, :] == connection_axis[:, None]
    )
    ranges = (count >= 0) & (start >= 0) & (
        start + count <= prerequisites.valid.size
    )
    return jnp.all(~connections.valid | ranges) & jnp.array_equal(expected, owned)


def _obligation_witness_slices_are_canonical(plan):
    """Validate each bounded Obligation witness slice and stable key."""

    obligations = plan.obligations
    witnesses = plan.witnesses
    witness_axis = jnp.arange(witnesses.valid.size, dtype=jnp.int32)
    start = obligations.witness_start.astype(jnp.int32)
    count = obligations.witness_count.astype(jnp.int32)
    expected = (
        obligations.valid[:, None]
        & (witness_axis[None, :] >= start[:, None])
        & (witness_axis[None, :] < (start + count)[:, None])
    )
    owned = witnesses.valid[None, :] & (
        witnesses.obligation_id[None, :] == obligations.obligation_id[:, None]
    ) & (
        witnesses.connection_id[None, :] == obligations.connection_id[:, None]
    )
    ranges = (count >= 0) & (start >= 0) & (
        start + count <= witnesses.valid.size
    )
    return jnp.all(~obligations.valid | ranges) & jnp.array_equal(expected, owned)


def _relationship_guard_certificate(plan):
    """Validate guarded relationship rows, parents, and child slices."""

    relationship_tables = (
        plan.play_connections,
        plan.play_prerequisites,
        plan.witnesses,
        plan.obligations,
    )
    valid = jnp.asarray(True)
    for table in relationship_tables:
        valid &= _canonical_true_guards(plan, table.valid, table.guard_id)
        sourced = table.valid & (table.source_id >= 0)
        valid &= _canonical_true_guards(
            plan, sourced, table.guard_id, table.source_id
        )
        valid &= jnp.all(~table.valid | (table.source_id >= -1))
    for child in (plan.play_prerequisites, plan.witnesses, plan.obligations):
        valid &= _parent_connection_certificate(plan, child)
    valid &= _parent_connection_certificate(plan, plan.progress)
    valid &= _canonical_true_guards(
        plan, plan.progress.valid, plan.progress.guard_id
    )
    return (
        valid
        & _connection_child_slices_are_canonical(plan)
        & _obligation_witness_slices_are_canonical(plan)
    )


def _frame_reference_certificate(plan):
    """Validate constraint frame references and Source-free frame ownership."""

    frames = plan.knowledge_frames
    valid = jnp.all(~frames.valid | (frames.source_id == -1))
    for table in (plan.identity_restrictions, plan.cardinalities):
        frame_id = table.frame_id.astype(jnp.int32)
        in_range = (frame_id >= 0) & (frame_id < frames.valid.size)
        safe_frame = jnp.clip(frame_id, 0, frames.valid.size - 1)
        valid &= jnp.all(
            ~table.valid | (in_range & frames.valid[safe_frame])
        )
    return valid


def _feasibility_guard_certificate(plan):
    """Certify Source-independent all-false feasibility on the stored plan."""

    restrictions = _constraint_guard_certificate(
        plan, plan.identity_restrictions
    )
    cardinalities = _constraint_guard_certificate(plan, plan.cardinalities)
    no_positive_source_minimum = jnp.all(
        ~(plan.cardinalities.valid & (plan.cardinalities.source_id >= 0))
        | (plan.cardinalities.minimum_count == 0)
    )
    return (
        restrictions
        & cardinalities
        & no_positive_source_minimum
        & _relationship_guard_certificate(plan)
        & _frame_reference_certificate(plan)
        & (plan.predicate_formulas.count == 0)
    )


def _source_license_certificate(plan):
    """Restrict Source-sensitive licenses to positive Play violations."""

    licenses = plan.action_licenses
    sourced = licenses.valid & (licenses.source_id >= 0)
    source_in_range = (licenses.source_id >= 0) & (
        licenses.source_id < plan.sources.valid.size
    )
    safe_source = jnp.clip(licenses.source_id, 0, plan.sources.valid.size - 1)
    canonical = (
        source_in_range
        & plan.sources.valid[safe_source]
        & ~plan.sources.literal[safe_source]
        & licenses.positive
        & (licenses.kind == int(LicenseKind.VIOLATION))
        & (licenses.classifier_id == int(Classifier.PLAY_RESPONSE))
        & (licenses.decision_id == -1)
        & (licenses.guard_id == -1)
        & (licenses.required_source_count == 0)
        & (licenses.formula_id == -1)
    )
    branch_independent = (
        (licenses.source_id >= -1)
        & (licenses.decision_id == -1)
        & (licenses.guard_id == -1)
        & (licenses.required_source_count == 0)
        & jnp.all(licenses.required_source_ids == -1, axis=1)
        & (licenses.formula_id == -1)
        & licenses.formula_expected
    )
    return jnp.all(~licenses.valid | branch_independent) & jnp.all(
        ~sourced | canonical
    )


def accepted_plan_source_guard_certificate(history):
    """Certify the operational premises used by the two-stage theorem."""

    roots = history.historical_roots
    root_axis = jnp.arange(roots.valid.size, dtype=jnp.int16)
    root_count = jnp.sum(roots.valid, dtype=jnp.int32)
    root_prefix = _valid_prefix(roots.valid, root_count)
    root_geometry = jnp.all(
        ~roots.valid
        | (
            (roots.pre_action_boundary == root_axis)
            & (roots.historical_actor >= 0)
            & (roots.action_id >= 0)
        )
    )
    return (
        root_prefix
        & root_geometry
        & plan_all_false_certificate(history.plan)
        & _source_mapping_certificate(history)
    )


def plan_all_false_certificate(plan):
    """Certify the stored-plan premises shared by all-false evaluation."""

    return (
        _plan_prefix_certificate(plan)
        & _feasibility_guard_certificate(plan)
        & _source_license_certificate(plan)
    )


def _historical_frame(plan, boundary, observer):
    """Find one canonical historical ONTIC frame and its validity."""

    frames = plan.knowledge_frames
    matches = (
        frames.valid
        & (frames.kind == int(KnowledgeFrameKind.ONTIC))
        & (frames.boundary == boundary)
        & (frames.observer_player == observer)
    )
    return jnp.argmax(matches).astype(jnp.int32), jnp.any(matches)


def _root_can_be_universally_violating(plan, boundary, action_id):
    """Return a necessary positive-row condition for a violating root."""

    licenses = plan.action_licenses
    return jnp.any(
        licenses.valid
        & licenses.positive
        & (licenses.kind == int(LicenseKind.VIOLATION))
        & (licenses.root_boundary == boundary)
        & (licenses.action_id == action_id)
    )


def _root_has_source_sensitive_license(plan, boundary, action_id):
    """Return whether a Source cut can change this root's license fold."""

    licenses = plan.action_licenses
    return jnp.any(
        licenses.valid
        & (licenses.root_boundary == boundary)
        & (licenses.action_id == action_id)
        & (licenses.source_id >= 0)
    )


def evaluate_historical_roots_dense(
    request,
    history,
    disabled_sources,
    shape,
    context,
    initial=None,
    source_sensitive_only=False,
) -> DenseHistoricalPass:
    """Evaluate every accepted root against one shared exact physical base."""

    roots = history.historical_roots
    root_count = roots.valid.size
    if initial is None:
        initial = DenseHistoricalPass(
            jnp.zeros((root_count,), dtype=jnp.bool_),
            jnp.zeros((root_count,), dtype=jnp.bool_),
            jnp.zeros((root_count, NUM_CLASSIFIERS), dtype=jnp.bool_),
            jnp.asarray(True),
            jnp.asarray(True),
        )
    license_capacity = clue_action_license_capacity(
        shape.topology.num_players, shape.topology.hand_size
    )

    def evaluate_root(root_id, current):
        boundary = roots.pre_action_boundary[root_id]
        frame_id, frame_exists = _historical_frame(
            history.plan, boundary, roots.observer
        )
        root_evaluable = (
            roots.valid[root_id]
            & (boundary < request.target_boundary)
            & (roots.action_id[root_id] >= 0)
            & frame_exists
        )
        if source_sensitive_only:
            root_evaluable &= _root_has_source_sensitive_license(
                history.plan, boundary, roots.action_id[root_id]
            )

        def evaluate(value):
            compact, root_fit = _prepare_action_plan(
                history.plan,
                root_boundary=boundary,
                selected_action_id=roots.action_id[root_id],
                disabled_sources=disabled_sources,
                license_row_capacity=license_capacity,
                physical_predicate_width=shape.topology.hand_size,
            )
            can_violate = _root_can_be_universally_violating(
                history.plan, boundary, roots.action_id[root_id]
            )

            def solve(current_value):
                fold = historical_classifier.classify_historical_violation_with_context(
                    compact,
                    context=context,
                    frame_id=frame_id,
                    selected_action_id=roots.action_id[root_id],
                    capacity_fit=root_fit,
                )
                return DenseHistoricalPass(
                    current_value.satisfiable.at[root_id].set(fold.satisfiable),
                    current_value.universal_final_violation.at[root_id].set(
                        fold.satisfiable & fold.universal_final_violation
                    ),
                    current_value.universal_rule_violation.at[root_id].set(
                        fold.satisfiable & fold.universal_rule_violation
                    ),
                    current_value.within_capacity & root_fit,
                    current_value.valid_input & fold.valid_input,
                )

            def skip(current_value):
                return current_value._replace(
                    within_capacity=current_value.within_capacity & root_fit
                )

            return lax.cond(can_violate, solve, skip, value)

        return lax.cond(root_evaluable, evaluate, lambda value: value, current)

    return lax.fori_loop(
        0,
        root_count,
        evaluate_root,
        initial,
    )


def _finalize_pass(request, history, result, disabled_sources, accepted_fit):
    """Gate proven roots and apply the fixed monotone Source transfer."""

    fit = accepted_fit & result.within_capacity & result.valid_input
    proven = _proven_historical_roots(
        request,
        history,
        result.satisfiable,
        result.universal_final_violation,
        fit,
    )
    disabled = _disable_proven_sources(history, proven, disabled_sources)
    return proven, disabled, fit


def resolve_mistaken_actions_dense(
    request, history, shape, context
) -> DenseMistakenResult:
    """Resolve the current capacity-fit fixed point in zero to two stages."""

    empty_sources = jnp.zeros_like(history.plan.sources.valid)
    accepted_fit = accepted_plan_source_guard_certificate(history)
    violation_possible = jnp.any(
        history.plan.action_licenses.valid
        & history.plan.action_licenses.positive
        & (history.plan.action_licenses.kind == int(LicenseKind.VIOLATION))
        & (history.plan.action_licenses.root_boundary >= 0)
        & (
            history.plan.action_licenses.root_boundary
            < request.target_boundary
        )
    )

    def no_pass(_):
        return DenseMistakenResult(
            MistakenActionResolution(empty_mistaken_actions(), empty_sources),
            jnp.asarray(True),
            accepted_fit & context.valid_input,
            jnp.asarray(0, dtype=jnp.int32),
        )

    def run_passes(_):
        stage0 = evaluate_historical_roots_dense(
            request, history, empty_sources, shape, context
        )
        _, disabled1, fit0 = _finalize_pass(
            request, history, stage0, empty_sources, accepted_fit
        )

        def second(_):
            stage1 = evaluate_historical_roots_dense(
                request,
                history,
                disabled1,
                shape,
                context,
                initial=stage0,
                source_sensitive_only=True,
            )
            return stage1, jnp.asarray(2, dtype=jnp.int32)

        final, pass_count = lax.cond(
            fit0 & jnp.any(disabled1),
            second,
            lambda _: (stage0, jnp.asarray(1, dtype=jnp.int32)),
            None,
        )
        proven, disabled_final, final_fit = _finalize_pass(
            request, history, final, disabled1, accepted_fit
        )
        stable_fit = fit0 & final_fit & (
            final.within_capacity == stage0.within_capacity
        ) & jnp.array_equal(disabled_final, disabled1)
        mistaken = _mistaken_actions_from_proofs(
            history,
            proven & stable_fit,
            final.universal_rule_violation,
        )
        return DenseMistakenResult(
            MistakenActionResolution(mistaken, disabled1),
            stage0.within_capacity & final.within_capacity,
            context.valid_input & stage0.valid_input & final.valid_input & stable_fit,
            pass_count,
        )

    return lax.cond(violation_possible, run_passes, no_pass, None)


resolve_mistaken_actions_dense_jit = partial(
    jax.jit, static_argnames=("shape",)
)(resolve_mistaken_actions_dense)
