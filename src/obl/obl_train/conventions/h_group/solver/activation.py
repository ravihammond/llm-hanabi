"""Evaluate exact-solver gates and reduce active semantic contributions.

This module combines Source, Guard, predicate, and Play Connection truth for one
solver state. Its reducers operate on fixed-shape JAX tables and preserve the
plan's destination ordering while producing hierarchy-ready contributions.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jax import lax

from ..replay.limits import (
    MAX_CARDS,
    NUM_IDENTITIES,
)
from .plan import ActionLocalPlan
from .vocabulary import LicenseKind, NUM_CLASSIFIERS, OutputSubjectKind

_FULL_IDENTITY_MASK = (1 << NUM_IDENTITIES) - 1
from .predicates import (
    license_required_sources_are_active,
    physical_predicate_conjunction_holds,
    physical_predicate_set_conjunction_truth,
    predicate_formula_gate_holds,
    provenance_activation,
    source_is_active,
    physical_predicate_set_truth,
    predicate_formula_truth,
)
from .propagation import play_connection_package_holds
from .state import GuardStatus, SolverState


def _reduce_output_contributions(
    plan: ActionLocalPlan,
    frame_id: jnp.ndarray,
    state: SolverState,
    semantic_domains: jnp.ndarray,
    formula_truth: jnp.ndarray,
    predicate_set_truth: jnp.ndarray,
    physical_identity_domains: jnp.ndarray | None,
    selected_action_id: jnp.ndarray,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Reduce output rows by destination after evaluating their gates.

    Action-subject outputs are candidate-local. Catalogue solving calls this
    reducer once for each authority-legal candidate, so evidence and focused
    meanings can only enter the signature of the candidate solve that owns
    their Canonical Action ID. Card and relationship outputs remain shared.
    """

    outputs = plan.output_contributions
    safe_output_guards = jnp.maximum(outputs.guard_id, 0)
    output_guard_active = (outputs.guard_id < 0) | plan.guards.valid[
        safe_output_guards
    ] & (state.guard_status[safe_output_guards] == int(GuardStatus.TRUE))
    output_source_active = jax.vmap(
        lambda source_id: source_is_active(plan, state, source_id, frame_id)
    )(outputs.source_id)
    safe_provenance = jnp.maximum(outputs.provenance_id, 0)
    provenance_active = provenance_activation(plan, state, frame_id)
    output_provenance_active = (outputs.provenance_id < 0) | provenance_active[
        safe_provenance
    ]
    output_predicate_sets_active = (
        outputs.physical_predicate_set_count == 0
        if physical_identity_domains is None
        else physical_predicate_set_conjunction_truth(
            plan.physical_predicate_sets,
            outputs.physical_predicate_set_count,
            outputs.physical_predicate_set_ids,
            outputs.physical_predicate_set_expected,
            physical_identity_domains,
            predicate_set_truth,
        )[1]
    )
    output_formula_active = predicate_formula_gate_holds(
        formula_truth, outputs.formula_id, outputs.formula_expected
    )
    safe_output_connections = jnp.maximum(outputs.connection_id, 0)
    has_connection_package = outputs.connection_id >= 0
    connection_package_holds = play_connection_package_holds(
        plan,
        frame_id,
        state,
        semantic_domains,
        formula_truth,
        predicate_set_truth,
    )
    output_contribution_active = (
        outputs.valid
        & output_guard_active
        & output_source_active
        & output_provenance_active
        & output_predicate_sets_active
        & output_formula_active
        & (~has_connection_package | connection_package_holds[safe_output_connections])
    )
    action_subject = outputs.application_subject_kind == int(
        OutputSubjectKind.CANONICAL_ACTION
    )
    output_contribution_active &= ~action_subject | (
        outputs.application_subject_id == selected_action_id.astype(jnp.int16)
    )
    safe_identity_decisions = jnp.maximum(outputs.identity_decision_id, 0)
    selected_identity_mask = jnp.where(
        has_connection_package,
        outputs.identity_mask,
        jnp.where(
            outputs.identity_decision_id >= 0,
            state.decision_domains[safe_identity_decisions],
            outputs.identity_mask,
        ),
    )
    if physical_identity_domains is not None:
        safe_physical_cards = jnp.maximum(outputs.physical_card_id, 0)
        physical_domain = physical_identity_domains[safe_physical_cards]
        has_physical_subject = (outputs.physical_card_id >= 0) & ~has_connection_package
        selected_identity_mask = jnp.where(
            has_physical_subject,
            selected_identity_mask & physical_domain,
            selected_identity_mask,
        )
        output_contribution_active &= ~has_physical_subject | (
            selected_identity_mask != 0
        )
    contributed_identity_mask = outputs.identity_mask & selected_identity_mask
    application_active = (
        output_contribution_active
        & outputs.positive
        & ((outputs.physical_card_id < 0) | (contributed_identity_mask != 0))
    )
    row_ids = jnp.arange(outputs.valid.shape[0], dtype=jnp.int32)
    order = jnp.lexsort(
        (
            row_ids,
            outputs.auxiliary_index,
            outputs.target_index,
            outputs.kind.astype(jnp.int32),
            ~outputs.valid,
        )
    )
    ordered_valid = outputs.valid[order]
    ordered_kind = outputs.kind[order]
    ordered_target = outputs.target_index[order]
    ordered_auxiliary = outputs.auxiliary_index[order]
    ordered_active = output_contribution_active[order]
    ordered_positive = outputs.positive[order]
    ordered_masks = contributed_identity_mask[order]

    def accumulate_destination(carry, row):
        """Accumulate assertions for one contiguous output destination."""

        (
            previous_valid,
            previous_kind,
            previous_target,
            previous_auxiliary,
            previous_asserted,
            previous_retracted,
            previous_mask,
        ) = carry
        valid, kind, target, auxiliary, active, positive, identity_mask = row
        same_destination = (
            valid
            & previous_valid
            & (kind == previous_kind)
            & (target == previous_target)
            & (auxiliary == previous_auxiliary)
        )
        asserted_here = active & positive
        retracted_here = active & ~positive
        mask_here = jnp.where(asserted_here, identity_mask, jnp.uint32(0))
        asserted = jnp.where(
            same_destination, previous_asserted | asserted_here, asserted_here
        )
        retracted = jnp.where(
            same_destination, previous_retracted | retracted_here, retracted_here
        )
        identity_mask = jnp.where(
            same_destination, previous_mask | mask_here, mask_here
        )
        next_carry = (
            valid,
            kind,
            target,
            auxiliary,
            asserted,
            retracted,
            identity_mask,
        )
        return (next_carry, (asserted, retracted, identity_mask))

    initial_destination = (
        jnp.asarray(False),
        jnp.asarray(0, dtype=ordered_kind.dtype),
        jnp.asarray(0, dtype=ordered_target.dtype),
        jnp.asarray(0, dtype=ordered_auxiliary.dtype),
        jnp.asarray(False),
        jnp.asarray(False),
        jnp.asarray(0, dtype=jnp.uint32),
    )
    _, cumulative = lax.scan(
        accumulate_destination,
        initial_destination,
        (
            ordered_valid,
            ordered_kind,
            ordered_target,
            ordered_auxiliary,
            ordered_active,
            ordered_positive,
            ordered_masks,
        ),
    )

    def broadcast_destination(carry, row):
        """Broadcast each destination's final reduction back across its rows."""

        (
            next_valid,
            next_kind,
            next_target,
            next_auxiliary,
            next_asserted,
            next_retracted,
            next_mask,
        ) = carry
        valid, kind, target, auxiliary, asserted, retracted, identity_mask = row
        same_destination = (
            valid
            & next_valid
            & (kind == next_kind)
            & (target == next_target)
            & (auxiliary == next_auxiliary)
        )
        final_asserted = jnp.where(same_destination, next_asserted, asserted)
        final_retracted = jnp.where(same_destination, next_retracted, retracted)
        final_mask = jnp.where(same_destination, next_mask, identity_mask)
        next_carry = (
            valid,
            kind,
            target,
            auxiliary,
            final_asserted,
            final_retracted,
            final_mask,
        )
        return (next_carry, (final_asserted, final_retracted, final_mask))

    _, destination = lax.scan(
        broadcast_destination,
        initial_destination,
        (
            ordered_valid,
            ordered_kind,
            ordered_target,
            ordered_auxiliary,
            cumulative[0],
            cumulative[1],
            cumulative[2],
        ),
        reverse=True,
    )
    reduced_active = ordered_valid & ordered_positive & destination[0] & ~destination[1]
    reduced_masks = jnp.where(reduced_active, destination[2], jnp.uint32(0))
    output_active = jnp.zeros_like(outputs.valid).at[order].set(reduced_active)
    output_identity_mask = (
        jnp.zeros_like(outputs.identity_mask).at[order].set(reduced_masks)
    )
    return application_active, output_active, output_identity_mask


def activate_action_licenses(
    plan: ActionLocalPlan,
    frame_id: jnp.ndarray,
    state: SolverState,
    physical_identity_domains: jnp.ndarray | None = None,
    *,
    license_row_active: jnp.ndarray | None = None,
    source_row_active: jnp.ndarray | None = None,
    selected_action_id: jnp.ndarray,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Evaluate one verified interpretation's fixed-shape reducer inputs.

    ``physical_identity_domains`` is one exact symbolic cell of the verified
    physical assignment space. Compiler-declared identity-valued applications
    are intersected with that cell before their semantic signature is reduced.
    This preserves compatible semantic support while preventing incompatible
    connections or beliefs from being unioned into an impossible result.
    """
    semantic_domains = (
        jnp.full((MAX_CARDS,), jnp.uint32(_FULL_IDENTITY_MASK))
        if physical_identity_domains is None
        else physical_identity_domains
    )
    predicate_set_truth = physical_predicate_set_truth(
        plan.physical_predicate_sets, semantic_domains
    )
    formula_truth = predicate_formula_truth(
        plan,
        frame_id,
        state,
        semantic_domains,
        predicate_set_truth=predicate_set_truth,
    )
    licenses = plan.action_licenses
    license_row_active = (
        licenses.valid if license_row_active is None else license_row_active
    )
    source_row_active = (
        plan.sources.valid if source_row_active is None else source_row_active
    )
    safe_guards = jnp.maximum(licenses.guard_id, 0)
    guard_active = (licenses.guard_id < 0) | plan.guards.valid[safe_guards] & (
        state.guard_status[safe_guards] == int(GuardStatus.TRUE)
    )
    source_active = jax.vmap(
        lambda source_id: source_is_active(plan, state, source_id, frame_id)
    )(licenses.source_id)
    safe_source_ids = jnp.maximum(licenses.source_id, 0)
    source_active &= (licenses.source_id < 0) | source_row_active[safe_source_ids]
    required_sources_active = license_required_sources_are_active(
        plan, state, licenses, frame_id
    )
    required_source_ids = licenses.required_source_ids
    required_source_slots = (
        jnp.arange(required_source_ids.shape[1], dtype=jnp.int32)[None, :]
        < licenses.required_source_count[:, None]
    )
    safe_required_sources = jnp.maximum(required_source_ids, 0)
    required_sources_active &= jnp.all(
        ~required_source_slots | source_row_active[safe_required_sources], axis=1
    )
    safe_decisions = jnp.maximum(licenses.decision_id, 0)
    decision_active = (licenses.decision_id < 0) | (
        state.decision_domains[safe_decisions] == jnp.uint32(2)
    )
    license_physical_active = (
        licenses.physical_predicate_count == 0
        if physical_identity_domains is None
        else physical_predicate_conjunction_holds(
            licenses.physical_predicate_count,
            licenses.physical_card_ids,
            licenses.physical_identity_masks,
            physical_identity_domains,
        )
    )
    license_predicate_sets_active = (
        licenses.physical_predicate_set_count == 0
        if physical_identity_domains is None
        else physical_predicate_set_conjunction_truth(
            plan.physical_predicate_sets,
            licenses.physical_predicate_set_count,
            licenses.physical_predicate_set_ids,
            licenses.physical_predicate_set_expected,
            physical_identity_domains,
            predicate_set_truth,
        )[1]
    )
    license_formula_active = predicate_formula_gate_holds(
        formula_truth, licenses.formula_id, licenses.formula_expected
    )
    active = (
        licenses.valid
        & license_row_active
        & guard_active
        & source_active
        & required_sources_active
        & decision_active
        & license_physical_active
        & license_predicate_sets_active
        & license_formula_active
    )
    safe_classifiers = jnp.maximum(licenses.classifier_id, 0)
    selected_action = licenses.action_id == selected_action_id
    positive = active & selected_action & licenses.positive
    negative = active & selected_action & ~licenses.positive

    def scatter_kind(kind: LicenseKind) -> jnp.ndarray:
        """Project active licenses of one kind into width-one classifier cells."""

        selected = licenses.kind == int(kind)
        asserted = (
            jnp.zeros((NUM_CLASSIFIERS,), dtype=jnp.bool_)
            .at[safe_classifiers]
            .max(positive & selected, mode="drop")
        )
        retracted = (
            jnp.zeros((NUM_CLASSIFIERS,), dtype=jnp.bool_)
            .at[safe_classifiers]
            .max(negative & selected, mode="drop")
        )
        return asserted & ~retracted

    application_active, output_active, output_identity_mask = (
        _reduce_output_contributions(
            plan,
            frame_id,
            state,
            semantic_domains,
            formula_truth,
            predicate_set_truth,
            physical_identity_domains,
            selected_action_id,
        )
    )
    rule_violation = scatter_kind(LicenseKind.VIOLATION)
    rule_follow = scatter_kind(LicenseKind.FOLLOW) & ~rule_violation
    return (
        rule_follow,
        rule_violation,
        application_active,
        output_active,
        output_identity_mask,
    )


def activate_selected_action_licenses(
    plan: ActionLocalPlan,
    frame_id: jnp.ndarray,
    state: SolverState,
    physical_identity_domains: jnp.ndarray,
    *,
    selected_action_id: jnp.ndarray,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Reduce only classifier truth for one selected canonical action.

    This compile-time projection deliberately never evaluates or allocates the
    profiler's output-contribution collector.
    """

    semantic_domains = physical_identity_domains
    predicate_set_truth = physical_predicate_set_truth(
        plan.physical_predicate_sets, semantic_domains
    )
    formula_truth = predicate_formula_truth(
        plan,
        frame_id,
        state,
        semantic_domains,
        predicate_set_truth=predicate_set_truth,
    )
    licenses = plan.action_licenses
    safe_guards = jnp.maximum(licenses.guard_id, 0)
    guard_active = (licenses.guard_id < 0) | plan.guards.valid[safe_guards] & (
        state.guard_status[safe_guards] == int(GuardStatus.TRUE)
    )
    source_active = jax.vmap(
        lambda source_id: source_is_active(plan, state, source_id, frame_id)
    )(licenses.source_id)
    required_sources_active = license_required_sources_are_active(
        plan, state, licenses, frame_id
    )
    safe_decisions = jnp.maximum(licenses.decision_id, 0)
    decision_active = (licenses.decision_id < 0) | (
        state.decision_domains[safe_decisions] == jnp.uint32(2)
    )
    physical_active = physical_predicate_conjunction_holds(
        licenses.physical_predicate_count,
        licenses.physical_card_ids,
        licenses.physical_identity_masks,
        physical_identity_domains,
    )
    predicate_sets_active = physical_predicate_set_conjunction_truth(
        plan.physical_predicate_sets,
        licenses.physical_predicate_set_count,
        licenses.physical_predicate_set_ids,
        licenses.physical_predicate_set_expected,
        physical_identity_domains,
        predicate_set_truth,
    )[1]
    formula_active = predicate_formula_gate_holds(
        formula_truth, licenses.formula_id, licenses.formula_expected
    )
    selected = licenses.action_id == selected_action_id
    active = (
        licenses.valid
        & selected
        & guard_active
        & source_active
        & required_sources_active
        & decision_active
        & physical_active
        & predicate_sets_active
        & formula_active
    )
    safe_classifiers = jnp.maximum(licenses.classifier_id, 0)

    def scatter_kind(kind: LicenseKind) -> jnp.ndarray:
        rows = licenses.kind == int(kind)
        asserted = (
            jnp.zeros((NUM_CLASSIFIERS,), dtype=jnp.bool_)
            .at[safe_classifiers]
            .max(active & rows & licenses.positive, mode="drop")
        )
        retracted = (
            jnp.zeros((NUM_CLASSIFIERS,), dtype=jnp.bool_)
            .at[safe_classifiers]
            .max(active & rows & ~licenses.positive, mode="drop")
        )
        return asserted & ~retracted

    rule_violation = scatter_kind(LicenseKind.VIOLATION)
    return scatter_kind(LicenseKind.FOLLOW) & ~rule_violation, rule_violation
