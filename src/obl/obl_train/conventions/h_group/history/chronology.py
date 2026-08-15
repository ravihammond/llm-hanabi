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
from ..solver.executable import GuardedTemporalConstraintProgram
from ..solver.selected import solve_selected_action_plan
from ..solver.vocabulary import KnowledgeFrameKind, LicenseKind
from ..solver.results import KnowledgeWorkCounts
from ..solver.cache import DEFAULT_KNOWLEDGE_CACHE_CAPACITY
from ..solver.work import (
    add_knowledge_work_counts,
    empty_knowledge_work_counts,
    scheduler_knowledge_work_counts,
)
from .mistaken import MistakenActions


@struct.dataclass
class AcceptedActions:
    """One chronological dependency relation shared by historical roots.

    Attributes:
        observer: Scalar observer whose evidence bounds compatible worlds.
        valid: Boolean vector of structurally valid accepted actions.
        pre_action_boundary: Exact pre-action Replay Boundary for each action.
        historical_actor: Actor whose convention meaning is interpreted for
            each root.
        action_id: Accepted Canonical Action ID for each root.
        Earlier active Sources are selected chronologically from each root's
            pre-action Replay Boundary rather than stored as a second mask.
    """

    observer: jnp.ndarray
    valid: jnp.ndarray
    pre_action_boundary: jnp.ndarray
    historical_actor: jnp.ndarray
    action_id: jnp.ndarray


def _prove_mistaken_actions(
    request: HSMEvaluationRequest,
    dependencies: AcceptedActions,
    satisfiable: jnp.ndarray,
    universal_final_violation: jnp.ndarray,
    universal_rule_violation: jnp.ndarray,
    within_capacity: jnp.ndarray,
    initial: MistakenActions,
) -> MistakenActions:
    """Admit every newly universal historical violation simultaneously."""

    transition_axis = jnp.arange(MAX_TRANSITIONS, dtype=jnp.int16)
    root_count = min(dependencies.valid.shape[0], MAX_TRANSITIONS)
    historical_root = (
        dependencies.valid[:root_count]
        & (dependencies.pre_action_boundary[:root_count] < request.target_boundary)
        & (dependencies.action_id[:root_count] >= 0)
    )
    proven_roots = (
        historical_root
        & within_capacity
        & satisfiable[:root_count]
        & universal_final_violation[:root_count]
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
            .set(dependencies.historical_actor[:root_count]),
            initial.historical_actor,
        ),
        action_id=jnp.where(
            proven,
            jnp.full((MAX_TRANSITIONS,), -1, dtype=jnp.int8)
            .at[:root_count]
            .set(dependencies.action_id[:root_count]),
            initial.action_id,
        ),
        rule_violation_mask=jnp.where(
            proven[:, None],
            jnp.zeros(
                (MAX_TRANSITIONS, NUM_CLASSIFIERS),
                dtype=jnp.bool_,
            )
            .at[:root_count]
            .set(universal_rule_violation[:root_count]),
            initial.rule_violation_mask,
        ),
    )


def _solve_accepted_actions(
    program: GuardedTemporalConstraintProgram,
    dependencies: AcceptedActions,
    historical_root_valid: jnp.ndarray,
    disabled_source_transitions: jnp.ndarray,
    *,
    license_row_capacity: int,
    physical_predicate_width: int,
    knowledge_cache_capacity: int,
    knowledge_queries_enabled: bool,
) -> tuple[
    jnp.ndarray,
    jnp.ndarray,
    jnp.ndarray,
    KnowledgeWorkCounts,
    jnp.ndarray,
]:
    """Solve accepted roots independently through the selected-action owner."""

    root_count = dependencies.valid.size
    frames = program.knowledge_frames
    satisfiable = jnp.zeros((root_count,), dtype=jnp.bool_)
    universal_final = jnp.zeros((root_count,), dtype=jnp.bool_)
    universal_rule = jnp.zeros(
        (root_count, NUM_CLASSIFIERS), dtype=jnp.bool_
    )

    def solve_root(
        root_id: int,
        state: tuple[
            jnp.ndarray,
            jnp.ndarray,
            jnp.ndarray,
            KnowledgeWorkCounts,
            jnp.ndarray,
        ],
    ) -> tuple[
        jnp.ndarray,
        jnp.ndarray,
        jnp.ndarray,
        KnowledgeWorkCounts,
        jnp.ndarray,
    ]:
        """Solve one valid root through the action-local interpreter."""

        root_satisfiable, root_final, root_rule, work, all_fit = state
        boundary = dependencies.pre_action_boundary[root_id]
        frame_matches = (
            frames.valid
            & (frames.kind == int(KnowledgeFrameKind.ONTIC))
            & (frames.boundary == boundary)
            & (frames.observer_player == dependencies.observer)
        )
        frame_exists = jnp.any(frame_matches)
        frame_id = jnp.argmax(frame_matches).astype(jnp.int32)
        valid = historical_root_valid[root_id] & frame_exists

        def solve_valid(
            current: tuple[
                jnp.ndarray,
                jnp.ndarray,
                jnp.ndarray,
                KnowledgeWorkCounts,
                jnp.ndarray,
            ],
        ) -> tuple[
            jnp.ndarray,
            jnp.ndarray,
            jnp.ndarray,
            KnowledgeWorkCounts,
            jnp.ndarray,
        ]:
            """Collect one accepted action's canonical selected solve."""

            current_satisfiable, current_final, current_rule, current_work, fit = (
                current
            )
            exact, root_fit = solve_selected_action_plan(
                program,
                frame_id=frame_id,
                root_boundary=boundary,
                selected_action_id=dependencies.action_id[root_id],
                disabled_source_transitions=disabled_source_transitions,
                license_row_capacity=license_row_capacity,
                physical_predicate_width=physical_predicate_width,
                knowledge_cache_capacity=knowledge_cache_capacity,
                knowledge_queries_enabled=knowledge_queries_enabled,
            )
            root_work = scheduler_knowledge_work_counts(exact.scheduler).replace(
                historical_roots_evaluated=jnp.asarray(1, dtype=jnp.int32),
                retained_interpretations=exact.retained_interpretation_count,
            )
            return (
                current_satisfiable.at[root_id].set(exact.satisfiable),
                current_final.at[root_id].set(
                    exact.satisfiable & exact.universal_final_violation
                ),
                current_rule.at[root_id].set(
                    exact.satisfiable & exact.universal_rule_violation_mask
                ),
                add_knowledge_work_counts(current_work, root_work),
                fit & root_fit,
            )

        return lax.cond(valid, solve_valid, lambda current: current, state)

    return lax.fori_loop(
        0,
        root_count,
        solve_root,
        (
            satisfiable,
            universal_final,
            universal_rule,
            empty_knowledge_work_counts(),
            jnp.asarray(True, dtype=jnp.bool_),
        ),
    )


def resolve_mistaken_actions(
    request: HSMEvaluationRequest,
    program: GuardedTemporalConstraintProgram,
    dependencies: AcceptedActions,
    initial: MistakenActions,
    *,
    iteration_bound: int = MAX_TRANSITIONS,
    knowledge_cache_capacity: int = DEFAULT_KNOWLEDGE_CACHE_CAPACITY,
    knowledge_queries_enabled: bool = True,
    license_row_capacity: int | None = None,
    physical_predicate_width: int | None = None,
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
        dependencies.valid
        & (dependencies.pre_action_boundary < request.target_boundary)
        & (dependencies.action_id >= 0)
    )
    selected_license_capacity = (
        program.action_licenses.valid.size
        if license_row_capacity is None
        else license_row_capacity
    )
    selected_predicate_width = (
        program.action_licenses.physical_card_ids.shape[1]
        if physical_predicate_width is None
        else physical_predicate_width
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
        (
            satisfiable,
            universal_final_violation,
            universal_rule_violation,
            pass_work,
            pass_within_capacity,
        ) = _solve_accepted_actions(
            program,
            dependencies,
            historical_root_valid,
            mistaken.valid,
            license_row_capacity=selected_license_capacity,
            physical_predicate_width=selected_predicate_width,
            knowledge_cache_capacity=knowledge_cache_capacity,
            knowledge_queries_enabled=knowledge_queries_enabled,
        )
        updated = _prove_mistaken_actions(
            request,
            dependencies,
            satisfiable,
            universal_final_violation,
            universal_rule_violation,
            pass_within_capacity,
            mistaken,
        )
        pass_work = pass_work.replace(
            mistaken_action_fixed_point_passes=jnp.asarray(1, dtype=jnp.int32),
        )
        return (
            iteration + 1,
            updated,
            jnp.any(updated.valid != mistaken.valid),
            add_knowledge_work_counts(work, pass_work),
            within_capacity & pass_within_capacity,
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
