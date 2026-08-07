"""Lower one literal-history candidate into the private shared ``SolverPlan``.

Canonical play IDs occupy the hand-sized block after discards. The lowering
keeps the boundary's one canonical physical-domain and multiplicity invariant.
"""

from __future__ import annotations

from enum import IntEnum

import jax.numpy as jnp
from flax import struct

from ..contract import HSMEvaluationRequest, MAX_HAND_SIZE
from .boundary import BoundaryPlan
from .physical import PhysicalDomains


class ConventionApplicationState(IntEnum):
    """The aggregate Convention Application State across feasible worlds.

    Attributes:
        UNRESOLVED: The application is true in some feasible worlds and false
            in others.
        FALSE: The application is false in every feasible world.
        TRUE: The application is true in every feasible world.
    """

    UNRESOLVED = 0
    FALSE = 1
    TRUE = 2


@struct.dataclass
class ConventionApplicationProgram:
    """World-local meanings guarded by canonical physical queries.

    Attributes:
        valid: Structurally present Convention Application rows.
        query_ids: Knowledge-query row supplying each application's guard.
        query_values: Boolean query outcome that makes each application true.
    """

    valid: jnp.ndarray
    query_ids: jnp.ndarray
    query_values: jnp.ndarray


@struct.dataclass
class MeaningConstraints:
    """Rule-justified multiplicity bounds over Convention Applications.

    Attributes:
        valid: Structurally present constraint rows.
        application_membership: Convention Applications counted by each row.
        minimum_counts: Inclusive minimum number of true member applications.
        maximum_counts: Inclusive maximum number of true member applications.
    """

    valid: jnp.ndarray
    application_membership: jnp.ndarray
    minimum_counts: jnp.ndarray
    maximum_counts: jnp.ndarray


@struct.dataclass
class JustificationFormula:
    """Canonical application-leaf formulas in topological node order.

    Attributes:
        valid: Structurally present formula nodes.
        application_ids: Convention Application row referenced by each leaf.
    """

    valid: jnp.ndarray
    application_ids: jnp.ndarray


@struct.dataclass
class ExecutionSlices:
    """Compiler-owned action-local solver topology.

    Attributes:
        search_order: Knowledge-query row IDs in solver decision order.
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
        is_play: Whether the candidate is a current-hand play.
        is_discard: Whether the candidate is a current-hand discard.
        slot: Canonical HSM Hand Slot selected by the action.
        exhaustive_training: Whether classification needs support for every hand
            cell rather than the play rule's first immutable Violation witness.
        physical: Exact domains and indistinguishable-copy multiplicities for
            every active card cell.
        query_cells: Symbolic cells addressed by exact knowledge queries.
        query_identity_masks: Identity predicates for those queries.
        applications: Complementary world-local Convention Applications.
        meaning_constraints: Rule bounds over simultaneously true meanings.
        justifications: Canonical acyclic formula leaves used by classification.
        execution: Precompiled search, relevance, incidence, and dependency order.
    """

    active: jnp.ndarray
    is_play: jnp.ndarray
    is_discard: jnp.ndarray
    slot: jnp.ndarray
    exhaustive_training: jnp.ndarray
    physical: PhysicalDomains
    query_cells: jnp.ndarray
    query_identity_masks: jnp.ndarray
    applications: ConventionApplicationProgram
    meaning_constraints: MeaningConstraints
    justifications: JustificationFormula
    execution: ExecutionSlices


def compile_action(
    boundary: BoundaryPlan,
    request: HSMEvaluationRequest,
    action_id: jnp.ndarray,
) -> SolverPlan:
    """Lower one candidate into the action-local physical and semantic plan.

    The current tracer compiles one playable- or Trash-identity query,
    complementary Convention Applications, their exact-one Meaning Constraint,
    canonical justification leaves, and the execution topology that consumes
    those rows. ``active`` is false unless the action is a migrated legal play
    or discard; inactive plans retain the same static array shapes.

    Args:
        boundary: Observer-relative physical domains and current hand geometry.
        request: Workflow coordinate and authority-provided legal-action mask.
        action_id: Scalar Canonical Action ID for the candidate being lowered.

    Returns:
        A fixed-shape SolverPlan containing one query row, two Convention
        Application rows, one Meaning Constraint row, two justification leaves,
        and their compiler-owned execution topology.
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
        & boundary.physical.cell_valid[safe_slot]
    )
    # Every concrete world assigns exactly one complementary meaning. Folding
    # those assignments across worlds is what can leave both applications
    # UNRESOLVED; no padding or preferred meaning is involved.
    return SolverPlan(
        active=active,
        is_play=is_play,
        is_discard=is_discard,
        slot=safe_slot.astype(jnp.int8),
        exhaustive_training=is_discard,
        physical=boundary.physical,
        query_cells=safe_slot.astype(jnp.int8)[None],
        query_identity_masks=jnp.where(
            is_play,
            boundary.playable_identity_mask,
            boundary.trash_identity_mask,
        ).astype(jnp.uint32)[None],
        applications=ConventionApplicationProgram(
            valid=jnp.asarray([True, True], dtype=jnp.bool_),
            query_ids=jnp.asarray([0, 0], dtype=jnp.int8),
            query_values=jnp.asarray([True, False], dtype=jnp.bool_),
        ),
        meaning_constraints=MeaningConstraints(
            valid=jnp.asarray([True], dtype=jnp.bool_),
            application_membership=jnp.asarray([[True, True]], dtype=jnp.bool_),
            minimum_counts=jnp.asarray([1], dtype=jnp.int8),
            maximum_counts=jnp.asarray([1], dtype=jnp.int8),
        ),
        justifications=JustificationFormula(
            valid=jnp.asarray([True, True], dtype=jnp.bool_),
            application_ids=jnp.asarray([0, 1], dtype=jnp.int8),
        ),
        execution=ExecutionSlices(
            search_order=jnp.asarray([0], dtype=jnp.int8),
            relevance_closure=jnp.asarray([[True, True]], dtype=jnp.bool_),
            constraint_incidence=jnp.asarray([[True]], dtype=jnp.bool_),
            query_dependency_order=jnp.asarray([0], dtype=jnp.int8),
        ),
    )
