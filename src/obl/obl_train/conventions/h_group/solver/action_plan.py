"""Lower one literal-history candidate into the private shared ``SolverPlan``.

Canonical play IDs occupy the hand-sized block after discards. The lowering
keeps the boundary's one canonical physical-domain and multiplicity invariant.
"""

from __future__ import annotations


import jax.numpy as jnp
from flax import struct

from ..replay.limits import MAX_HAND_SIZE
from ..replay.projection import HSMEvaluationRequest
from ..replay.state import ActionKind
from ..replay.preparation import PreparedReplayBoundary
from .domains import (
    PhysicalDomains,
    physical_domains_from_boundary,
)


@struct.dataclass
class ConventionApplicationProgram:
    """World-local meanings guarded by canonical physical conditions.

    All emitted rows are structurally present; fixed array shape is their sole
    validity representation.

    Attributes:
        condition_ids: Condition row supplying each application's guard.
        condition_values: Boolean condition outcome making each application true.
    """

    condition_ids: jnp.ndarray
    condition_values: jnp.ndarray


@struct.dataclass
class MeaningConstraints:
    """Rule-justified multiplicity bounds over Convention Applications.

    All emitted rows are structurally present; fixed array shape is their sole
    validity representation.

    Attributes:
        application_membership: Convention Applications counted by each row.
        minimum_counts: Inclusive minimum number of true member applications.
        maximum_counts: Inclusive maximum number of true member applications.
    """

    application_membership: jnp.ndarray
    minimum_counts: jnp.ndarray
    maximum_counts: jnp.ndarray


@struct.dataclass
class ExecutionSlices:
    """Compiler-owned action-local solver topology.

    Attributes:
        search_order: Knowledge-query row IDs in compiler-priority order. The
            solver uses this stable order only to break equal MRV domain widths.
        relevance_closure: Applications relevant to each knowledge-query row.
        constraint_incidence: Meaning Constraints incident to each query row.
        query_dependency_order: Query IDs whose dependent applications are
            evaluated at each corresponding position in ``search_order``.
    """

    search_order: jnp.ndarray
    relevance_closure: jnp.ndarray
    constraint_incidence: jnp.ndarray
    query_dependency_order: jnp.ndarray


@struct.dataclass
class SolverPlan:
    """Minimal physical and semantic program for one candidate action.

    Attributes:
        active: Whether the migrated current-action family owns this legal action.
        action_kind: Compact current-hand Play or Discard geometry. Meaningful
            only when ``active``; inactive rows may contain either kind and all
            consumers must mask them with ``active``.
        physical: Exact domains and indistinguishable-copy multiplicities for
            every active card cell.
        condition_cells: Symbolic cells addressed by canonical conditions. The
            first row is also the selected HSM Hand Slot for this action family.
        condition_identity_membership: Identity predicates for those conditions.
        applications: Complementary world-local Convention Applications.
        meaning_constraints: Rule bounds over simultaneously true meanings.
        execution: Precompiled search, relevance, incidence, and dependency order.
    """

    active: jnp.ndarray
    action_kind: jnp.ndarray
    physical: PhysicalDomains
    condition_cells: jnp.ndarray
    condition_identity_membership: jnp.ndarray
    applications: ConventionApplicationProgram
    meaning_constraints: MeaningConstraints
    execution: ExecutionSlices


def compile_action(
    boundary: PreparedReplayBoundary,
    request: HSMEvaluationRequest,
    action_id: jnp.ndarray,
) -> SolverPlan:
    """Lower one candidate into the action-local physical and semantic plan.

    The current tracer compiles one playable- or Trash-identity query,
    complementary Convention Applications, their exact-one Meaning Constraint,
    and the execution topology that consumes those rows. ``active`` is false
    unless the action is a migrated legal play or discard; inactive plans
    retain the same static array shapes.

    Args:
        boundary: Observer-relative physical domains and current hand geometry.
        request: Workflow coordinate and authority-provided legal-action mask.
        action_id: Scalar Canonical Action ID for the candidate being lowered.

    Returns:
        A fixed-shape SolverPlan containing one query row, two Convention
        Application rows, one Meaning Constraint row, and their compiler-owned
        execution topology.
    """

    action = action_id.astype(jnp.int32)
    hand_size = boundary.hand_size.astype(jnp.int32)
    play_slot = action - hand_size
    is_play = (play_slot >= 0) & (play_slot < hand_size)
    is_discard = (action >= 0) & (action < hand_size)
    slot = jnp.where(is_play, play_slot, action)
    safe_slot = jnp.clip(slot, 0, MAX_HAND_SIZE - 1)
    action_legal = request.legal_action_mask[
        jnp.clip(action, 0, request.legal_action_mask.size - 1)
    ]
    active = (
        boundary.active
        & (is_play | is_discard)
        & action_legal
        & boundary.cell_valid[safe_slot]
    )
    # Every concrete world assigns exactly one complementary meaning. Folding
    # those assignments across worlds is what can leave both applications
    # UNRESOLVED; no padding or preferred meaning is involved.
    return SolverPlan(
        active=active,
        action_kind=jnp.where(
            is_play,
            int(ActionKind.PLAY),
            int(ActionKind.DISCARD),
        ).astype(jnp.int8),
        physical=physical_domains_from_boundary(boundary),
        condition_cells=safe_slot.astype(jnp.int8)[None],
        condition_identity_membership=jnp.where(
            is_play,
            boundary.playable_identity_membership,
            boundary.trash_identity_membership,
        )[None],
        applications=ConventionApplicationProgram(
            condition_ids=jnp.asarray([0, 0], dtype=jnp.int8),
            condition_values=jnp.asarray([True, False], dtype=jnp.bool_),
        ),
        meaning_constraints=MeaningConstraints(
            application_membership=jnp.asarray([[True, True]], dtype=jnp.bool_),
            minimum_counts=jnp.asarray([1], dtype=jnp.int8),
            maximum_counts=jnp.asarray([1], dtype=jnp.int8),
        ),
        execution=ExecutionSlices(
            search_order=jnp.asarray([0], dtype=jnp.int8),
            relevance_closure=jnp.asarray([[True, True]], dtype=jnp.bool_),
            constraint_incidence=jnp.asarray([[True]], dtype=jnp.bool_),
            query_dependency_order=jnp.asarray([0], dtype=jnp.int8),
        ),
    )
