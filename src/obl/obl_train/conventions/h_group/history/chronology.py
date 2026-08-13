"""Resolve accepted historical meanings and Mistaken Action dependencies.

The history preparation stage owns one chronological Source relation for both
retained workflows.  Each fixed-point pass solves every accepted historical
action against that same relation, disables newly proven Mistaken Action
Sources monotonically, and repeats until no Convention Application can be
retracted.  Literal and Grounded constraints are not Source rows and therefore
cannot be disabled by this stage.
"""

from __future__ import annotations

import jax.numpy as jnp
from flax import struct
from jax import lax

from ..replay.limits import MAX_TRANSITIONS
from ..replay.projection import HSMEvaluationRequest
from ..rules.meaning import NUM_CLASSIFIERS
from ..solver.catalogue import solve_exact_multi_root
from ..solver.executable import GuardedTemporalConstraintProgram
from ..solver.vocabulary import LicenseKind
from ..solver.results import KnowledgeWorkCounts, MultiRootExactSummary
from ..solver.cache import DEFAULT_KNOWLEDGE_CACHE_CAPACITY
from ..solver.work import (
    add_knowledge_work_counts,
    empty_knowledge_work_counts,
)
from .mistaken import MistakenActions


@struct.dataclass
class HistoricalSourceDependencies:
    """One chronological dependency relation shared by historical roots.

    Attributes:
        outer_observer: Scalar observer whose evidence bounds compatible worlds.
        root_valid: Boolean vector of structurally valid accepted-action roots.
        root_boundary: Pre-action Replay Boundary for each root.
        root_actor: Historical actor whose convention meaning is interpreted for
            each root.
        accepted_action_id: Accepted Canonical Action ID for each root.
        root_legal_action_mask: Boolean matrix shaped
            ``[root_count, MAX_ACTIONS]`` selecting each root's accepted action.
        root_source_transition_mask: Boolean matrix shaped
            ``[root_count, MAX_TRANSITIONS]`` identifying the earlier Sources
            available to each root.
    """

    outer_observer: jnp.ndarray
    root_valid: jnp.ndarray
    root_boundary: jnp.ndarray
    root_actor: jnp.ndarray
    accepted_action_id: jnp.ndarray
    root_legal_action_mask: jnp.ndarray
    root_source_transition_mask: jnp.ndarray


def _prove_mistaken_actions(
    request: HSMEvaluationRequest,
    dependencies: HistoricalSourceDependencies,
    summary: MultiRootExactSummary,
    initial: MistakenActions,
) -> MistakenActions:
    """Admit every newly universal historical violation simultaneously."""

    transition_axis = jnp.arange(MAX_TRANSITIONS, dtype=jnp.int16)
    root_count = min(dependencies.root_valid.shape[0], MAX_TRANSITIONS)
    historical_root = (
        summary.root_valid[:root_count]
        & dependencies.root_valid[:root_count]
        & (dependencies.root_boundary[:root_count] < request.target_boundary)
        & (dependencies.accepted_action_id[:root_count] >= 0)
    )
    proven_roots = (
        historical_root
        & summary.within_capacity
        & summary.satisfiable[:root_count]
        & summary.universal_final_violation[:root_count]
    )
    proven = (
        jnp.zeros((MAX_TRANSITIONS,), dtype=jnp.bool_).at[:root_count].set(proven_roots)
    )
    valid = initial.valid | proven
    return initial.replace(
        count=jnp.sum(valid, dtype=jnp.int16),
        valid=valid,
        transition_index=jnp.where(valid, transition_axis, jnp.int16(-1)),
        historical_actor=jnp.where(
            proven,
            jnp.full((MAX_TRANSITIONS,), -1, dtype=jnp.int8)
            .at[:root_count]
            .set(dependencies.root_actor[:root_count]),
            initial.historical_actor,
        ),
        action_id=jnp.where(
            proven,
            jnp.full((MAX_TRANSITIONS,), -1, dtype=jnp.int8)
            .at[:root_count]
            .set(dependencies.accepted_action_id[:root_count]),
            initial.action_id,
        ),
        rule_violation_mask=jnp.where(
            proven[:, None],
            jnp.zeros(
                (MAX_TRANSITIONS, NUM_CLASSIFIERS),
                dtype=jnp.bool_,
            )
            .at[:root_count]
            .set(summary.universal_rule_violation_mask[:root_count]),
            initial.rule_violation_mask,
        ),
    )


def resolve_mistaken_actions(
    request: HSMEvaluationRequest,
    program: GuardedTemporalConstraintProgram,
    dependencies: HistoricalSourceDependencies,
    initial: MistakenActions,
    *,
    iteration_bound: int = MAX_TRANSITIONS,
    knowledge_cache_capacity: int = DEFAULT_KNOWLEDGE_CACHE_CAPACITY,
    knowledge_queries_enabled: bool = True,
    license_row_capacity: int | None = None,
    physical_predicate_width: int | None = None,
    physical_predicate_set_capacity: int | None = None,
) -> tuple[MistakenActions, KnowledgeWorkCounts, jnp.ndarray]:
    """Return the least monotone Mistaken Action fixed point.

    The dependency relation is immutable across passes. Only the dense Source
    disable mask grows, so retraction cannot create a new Source or remove a
    Literal/Grounded fact. All newly proven roots are admitted together before
    the next pass, making the answer independent of historical row order.

    Args:
        request: Evaluation coordinate whose target bounds historical roots.
        program: Shared guarded program containing Source-owned applications.
        dependencies: Shared chronological Source dependency relation.
        initial: Mistaken Actions already established before this solve.
        iteration_bound: Static maximum number of fixed-point passes.
        knowledge_cache_capacity: Request-local exact-knowledge cache rows.
        knowledge_queries_enabled: Whether exact Knowledge Queries are present.
        license_row_capacity: Static Action License rows owned by one root.
        physical_predicate_width: Static physical predicates per license.
        physical_predicate_set_capacity: Static physical predicate-set rows.

    Returns:
        The least fixed point, accumulated exact work, and capacity status.
    """

    active_iteration_bound = jnp.minimum(
        request.target_boundary.astype(jnp.int32),
        jnp.asarray(iteration_bound, dtype=jnp.int32),
    )
    licenses = program.action_licenses
    historical_violation_possible = jnp.any(
        licenses.valid
        & licenses.positive
        & (licenses.kind == int(LicenseKind.VIOLATION))
        & (licenses.root_boundary >= 0)
        & (licenses.root_boundary < request.target_boundary)
    )
    historical_root_valid = (
        dependencies.root_valid
        & (dependencies.root_boundary < request.target_boundary)
        & (dependencies.accepted_action_id >= 0)
    )

    def continue_resolving(
        state: tuple[
            jnp.ndarray,
            MistakenActions,
            jnp.ndarray,
            KnowledgeWorkCounts,
            jnp.ndarray,
        ],
    ) -> jnp.ndarray:
        """Continue while another monotone pass can add a mistaken Source."""

        iteration, _, changed, _, within_capacity = state
        return (iteration < active_iteration_bound) & changed & within_capacity

    def solve_pass(
        state: tuple[
            jnp.ndarray,
            MistakenActions,
            jnp.ndarray,
            KnowledgeWorkCounts,
            jnp.ndarray,
        ],
    ) -> tuple[
        jnp.ndarray,
        MistakenActions,
        jnp.ndarray,
        KnowledgeWorkCounts,
        jnp.ndarray,
    ]:
        """Solve all roots once and admit newly proven violations together."""

        iteration, mistaken, _, work, within_capacity = state
        summary = solve_exact_multi_root(
            program,
            outer_observer=dependencies.outer_observer,
            root_valid=historical_root_valid,
            root_boundary=dependencies.root_boundary,
            root_actor=dependencies.root_actor,
            root_legal_action_mask=dependencies.root_legal_action_mask,
            root_source_transition_mask=(dependencies.root_source_transition_mask),
            disabled_source_transitions=mistaken.valid,
            knowledge_cache_capacity=knowledge_cache_capacity,
            knowledge_queries_enabled=knowledge_queries_enabled,
            license_row_capacity=license_row_capacity,
            physical_predicate_width=physical_predicate_width,
            physical_predicate_set_capacity=physical_predicate_set_capacity,
        )
        updated = _prove_mistaken_actions(
            request,
            dependencies,
            summary,
            mistaken,
        )
        pass_work = summary.knowledge_work.replace(
            mistaken_action_fixed_point_passes=jnp.asarray(1, dtype=jnp.int32),
            historical_multi_root_solver_invocations=jnp.asarray(
                1,
                dtype=jnp.int32,
            ),
            historical_roots_evaluated=jnp.sum(
                summary.root_valid,
                dtype=jnp.int32,
            ),
        )
        return (
            iteration + 1,
            updated,
            jnp.any(updated.valid != mistaken.valid),
            add_knowledge_work_counts(work, pass_work),
            within_capacity & summary.within_capacity,
        )

    _, resolved, _, work, within_capacity = lax.while_loop(
        continue_resolving,
        solve_pass,
        (
            jnp.asarray(0, dtype=jnp.int32),
            initial,
            (active_iteration_bound > 0) & historical_violation_possible,
            empty_knowledge_work_counts(),
            jnp.asarray(True, dtype=jnp.bool_),
        ),
    )
    return resolved, work, within_capacity
