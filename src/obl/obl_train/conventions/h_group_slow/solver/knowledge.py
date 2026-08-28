"""Solve observer-relative knowledge frames.

The routines combine monotone domain propagation, bounded search, and
solver-owned caches without exposing intermediate mutable frames. Returned
truth and work evidence remain exact for the represented possible worlds.
"""

from __future__ import annotations

import jax.numpy as jnp
from jax import lax

from ..replay.limits import MAX_CARDS, NUM_IDENTITIES
from .plan import ActionLocalPlan

_FULL_IDENTITY_MASK = (1 << NUM_IDENTITIES) - 1

from .cache import (
    KnowledgeWorkCache,
    knowledge_key_hash,
    cardinality_cache_lookup,
    cardinality_cache_store,
    knowledge_frame_cache_lookup,
    knowledge_frame_cache_store,
)
from .cardinality import propagate_cardinalities
from .matching import has_complete_copy_assignment, enforce_copy_feasibility
from .propagation import prepare_knowledge_frame_domains
from .matching import FrameSolution
from .state import SolverState, initialize_solver_state
from .work import saturating_add_count


def solve_knowledge_frame(
    plan: ActionLocalPlan,
    frame_id: jnp.ndarray,
    state: SolverState | None = None,
    *,
    assumed_card_id: jnp.ndarray | None = None,
    assumed_identity_mask: jnp.ndarray | None = None,
    assumed_identity_domains: jnp.ndarray | None = None,
) -> FrameSolution:
    """Solve exact Physical Card Identity feasibility for one frame.

    Args:
        plan: Compiled Guarded Temporal Constraint Plan.
        frame_id: Knowledge Frame row to solve.
        state: Optional already-narrowed Solver State.
        assumed_card_id: Optional Stable Card constrained by a subsolve.
        assumed_identity_mask: Candidate Identity Mask required by the subsolve.
        assumed_identity_domains: Optional per-card domains conjoined with the
            compiled frame.

    Returns:
        Frame satisfiability and exactly supported identity domains.
    """

    if state is None:
        state = initialize_solver_state(plan)
    if assumed_card_id is None:
        assumed_card_id = jnp.asarray(-1, dtype=jnp.int32)
    if assumed_identity_mask is None:
        assumed_identity_mask = jnp.asarray(_FULL_IDENTITY_MASK, dtype=jnp.uint32)
    if assumed_identity_domains is None:
        assumed_identity_domains = jnp.zeros((MAX_CARDS,), dtype=jnp.uint32)
    domains, card_valid, nonempty = prepare_knowledge_frame_domains(
        plan,
        frame_id,
        state,
        assumed_card_id,
        assumed_identity_mask,
        assumed_identity_domains,
    )
    domains, cardinalities_consistent, _ = propagate_cardinalities(
        plan, frame_id, domains, state
    )
    solution = enforce_copy_feasibility(domains, card_valid)
    return solution.replace(
        satisfiable=(
            solution.satisfiable
            & state.consistent
            & nonempty
            & cardinalities_consistent
        )
    )


def solve_knowledge_frame_cached(
    plan: ActionLocalPlan,
    frame_id: jnp.ndarray,
    state: SolverState,
    work: KnowledgeWorkCache,
    *,
    assumed_card_id: jnp.ndarray | None = None,
    assumed_identity_mask: jnp.ndarray | None = None,
    assumed_identity_domains: jnp.ndarray | None = None,
) -> tuple[FrameSolution, KnowledgeWorkCache]:
    """Reuse one complete exact frame answer within the current request."""

    assumed_card_id = (
        jnp.asarray(-1, dtype=jnp.int32) if assumed_card_id is None else assumed_card_id
    )
    assumed_identity_mask = (
        jnp.asarray(_FULL_IDENTITY_MASK, dtype=jnp.uint32)
        if assumed_identity_mask is None
        else assumed_identity_mask
    )
    assumed_identity_domains = (
        jnp.zeros((MAX_CARDS,), dtype=jnp.uint32)
        if assumed_identity_domains is None
        else assumed_identity_domains
    )
    frame_hash = knowledge_key_hash(
        frame_id,
        state.decision_domains,
        state.consistent,
        assumed_card_id,
        assumed_identity_mask,
        assumed_identity_domains,
    )
    hit, cached, frame_avoided_passes = knowledge_frame_cache_lookup(
        work.frames,
        frame_hash=frame_hash,
        frame_id=frame_id,
        decision_domains=state.decision_domains,
        consistent=state.consistent,
        assumed_card_id=assumed_card_id,
        assumed_identity_mask=assumed_identity_mask,
        assumed_identity_domains=assumed_identity_domains,
    )
    frame_room = (
        jnp.any(~work.frames.valid)
        if work.frames.valid.shape[0] > 0
        else jnp.asarray(False)
    )
    work = work.replace(
        frame_solve_requests=saturating_add_count(
            work.frame_solve_requests, jnp.int32(1)
        ),
        frame_cache_hits=saturating_add_count(
            work.frame_cache_hits, hit.astype(jnp.int32)
        ),
        frame_cache_misses=saturating_add_count(
            work.frame_cache_misses, (~hit).astype(jnp.int32)
        ),
        frame_cache_fallbacks=saturating_add_count(
            work.frame_cache_fallbacks,
            (~hit & ~frame_room).astype(jnp.int32),
        ),
        cardinality_passes_avoided=saturating_add_count(
            work.cardinality_passes_avoided,
            jnp.where(hit, frame_avoided_passes, jnp.int32(0)),
        ),
    )

    def compute(current: KnowledgeWorkCache):
        """Solve and cache one exact Knowledge Frame on a cache miss.

        Args:
            current: Immutable work/cache state before this frame solve.

        Returns:
            A ``FrameSolution`` and updated work state. Identity domains retain
            the fixed Stable-Card axis; consistency is false when literal,
            grounded, decision, cardinality, or exact-copy constraints conflict.

        Notes:
            Cardinality propagation reaches its bounded fixed point before
            matching. Cache publication is atomic and occurs only for the
            complete frame result.
        """

        input_domains, card_valid, nonempty = prepare_knowledge_frame_domains(
            plan,
            frame_id,
            state,
            assumed_card_id,
            assumed_identity_mask,
            assumed_identity_domains,
        )
        cardinality_hash = knowledge_key_hash(
            frame_id,
            state.decision_domains,
            input_domains,
        )
        (
            cardinality_hit,
            propagated_domains,
            cardinalities_consistent,
            avoided_passes,
        ) = cardinality_cache_lookup(
            current.cardinalities,
            cardinality_hash=cardinality_hash,
            frame_id=frame_id,
            decision_domains=state.decision_domains,
            input_identity_domains=input_domains,
        )

        def propagate(_):
            """Compute and cache the cardinality fixed point on a cache miss."""

            domains, consistent, passes = propagate_cardinalities(
                plan,
                frame_id,
                input_domains,
                state,
            )
            updated = cardinality_cache_store(
                current.cardinalities,
                cardinality_hash=cardinality_hash,
                frame_id=frame_id,
                decision_domains=state.decision_domains,
                input_identity_domains=input_domains,
                output_identity_domains=domains,
                consistent=consistent,
                propagation_passes=passes,
            )
            return domains, consistent, passes, updated

        def reuse(_):
            """Reuse cached cardinality domains without charging new passes."""

            return (
                propagated_domains,
                cardinalities_consistent,
                jnp.asarray(0, dtype=jnp.int32),
                current.cardinalities,
            )

        domains, consistent, actual_passes, cardinality_cache = lax.cond(
            cardinality_hit,
            reuse,
            propagate,
            operand=None,
        )
        solution = enforce_copy_feasibility(domains, card_valid)
        solution = solution.replace(
            satisfiable=(
                solution.satisfiable & state.consistent & nonempty & consistent
            )
        )
        frames = knowledge_frame_cache_store(
            current.frames,
            frame_hash=frame_hash,
            frame_id=frame_id,
            decision_domains=state.decision_domains,
            consistent=state.consistent,
            assumed_card_id=assumed_card_id,
            assumed_identity_mask=assumed_identity_mask,
            assumed_identity_domains=assumed_identity_domains,
            solution=solution,
            cardinality_propagation_passes=jnp.where(
                cardinality_hit,
                avoided_passes,
                actual_passes,
            ),
        )
        return solution, current.replace(
            frames=frames,
            cardinalities=cardinality_cache,
            cardinality_passes_avoided=saturating_add_count(
                current.cardinality_passes_avoided,
                jnp.where(cardinality_hit, avoided_passes, jnp.int32(0)),
            ),
            cardinality_propagation_passes=saturating_add_count(
                current.cardinality_propagation_passes,
                actual_passes,
            ),
            matching_requests=saturating_add_count(
                current.matching_requests,
                solution.matching_requests,
            ),
            complete_matching_traversals=saturating_add_count(
                current.complete_matching_traversals,
                solution.complete_matching_traversals,
            ),
            exact_matching_reused_results=saturating_add_count(
                current.exact_matching_reused_results,
                solution.exact_reused_results,
            ),
            supported_identity_edges=saturating_add_count(
                current.supported_identity_edges,
                solution.supported_edges,
            ),
            matching_avoided_duplicate_work=saturating_add_count(
                current.matching_avoided_duplicate_work,
                solution.avoided_duplicate_work,
            ),
        )

    return lax.cond(hit, lambda current: (cached, current), compute, work)


def has_feasible_frame_candidate(
    plan: ActionLocalPlan,
    frame_id: jnp.ndarray,
    state: SolverState,
    solution: FrameSolution,
) -> jnp.ndarray:
    """Find one exact joint witness by iterative branch-and-propagate.

    Each stack depth owns one propagated domain matrix and the untried values
    of its selected card.  Descending fixes at least one non-singleton card;
    backtracking consumes one stored value.  The finite card/identity axes
    therefore guarantee termination without recursion or dynamic allocation.

    Every choice immediately reruns cardinality propagation and copy matching.
    Contradictory subtrees are discarded before another card is chosen; a
    singleton leaf is therefore already an exact feasible witness.
    """

    stack_capacity = MAX_CARDS + 1
    domain_stack = (
        jnp.zeros(
            (stack_capacity, MAX_CARDS),
            dtype=jnp.uint32,
        )
        .at[0]
        .set(solution.identity_domains)
    )
    branch_card = jnp.full((stack_capacity,), -1, dtype=jnp.int32)
    remaining_values = jnp.zeros((stack_capacity,), dtype=jnp.uint32)
    identity_axis = jnp.arange(NUM_IDENTITIES, dtype=jnp.uint32)
    identity_bits = jnp.left_shift(jnp.uint32(1), identity_axis)

    def condition(search_state):
        """Continue witness search until a leaf is found or the root exhausts."""

        _, _, _, _, _, found, done = search_state
        return ~found & ~done

    def body(search_state):
        """Enter, branch, or backtrack one bounded physical-search node."""

        (
            depth,
            current_stack,
            current_branch_card,
            current_remaining,
            entering,
            _,
            _,
        ) = search_state

        def enter_node(_):
            """Select the narrowest ambiguous card or accept a singleton leaf."""

            domains = current_stack[depth]
            widths = lax.population_count(domains).astype(jnp.int32)
            ambiguous = solution.card_valid & (widths > 1)
            has_branch = jnp.any(ambiguous)
            score = jnp.where(ambiguous, widths, NUM_IDENTITIES + 1)
            card = jnp.argmin(score).astype(jnp.int32)

            def prepare_branch(_):
                """Initialize the current depth's remaining identity choices."""

                return (
                    depth,
                    current_stack,
                    current_branch_card.at[depth].set(card),
                    current_remaining.at[depth].set(domains[card]),
                    jnp.asarray(False),
                    jnp.asarray(False),
                    jnp.asarray(False),
                )

            def accept_leaf(_):
                """Mark the fully singleton domain assignment as a witness."""

                return (
                    depth,
                    current_stack,
                    current_branch_card,
                    current_remaining,
                    jnp.asarray(False),
                    jnp.asarray(True),
                    jnp.asarray(False),
                )

            return lax.cond(has_branch, prepare_branch, accept_leaf, operand=None)

        def choose_or_backtrack(_):
            """Try the next identity choice or pop an exhausted search depth."""

            options = current_remaining[depth]
            has_option = options != 0

            def choose(_):
                """Propagate one card-identity choice and test exact feasibility."""

                card = current_branch_card[depth]
                eligible = (options & identity_bits) != 0
                identity = jnp.argmax(eligible).astype(jnp.uint32)
                bit = jnp.left_shift(jnp.uint32(1), identity)
                next_remaining = current_remaining.at[depth].set(options & ~bit)
                child_domains = current_stack[depth].at[card].set(bit)
                propagation_domains = jnp.where(
                    solution.card_valid,
                    child_domains,
                    jnp.uint32(_FULL_IDENTITY_MASK),
                )
                propagated_domains, cardinalities_consistent, _ = (
                    propagate_cardinalities(
                        plan,
                        frame_id,
                        propagation_domains,
                        state,
                    )
                )
                child_domains = jnp.where(
                    solution.card_valid,
                    propagated_domains,
                    jnp.uint32(0),
                )
                nonempty = jnp.all(
                    jnp.where(solution.card_valid, child_domains != 0, True)
                )
                child_satisfiable = (
                    cardinalities_consistent
                    & nonempty
                    & has_complete_copy_assignment(
                        child_domains,
                        solution.card_valid,
                    )
                )

                def descend(_):
                    """Push one feasible propagated child onto the search stack."""

                    return (
                        depth + 1,
                        current_stack.at[depth + 1].set(child_domains),
                        current_branch_card,
                        next_remaining,
                        jnp.asarray(True),
                        jnp.asarray(False),
                        jnp.asarray(False),
                    )

                def reject(_):
                    """Retain the depth after consuming an infeasible identity."""

                    return (
                        depth,
                        current_stack,
                        current_branch_card,
                        next_remaining,
                        jnp.asarray(False),
                        jnp.asarray(False),
                        jnp.asarray(False),
                    )

                return lax.cond(child_satisfiable, descend, reject, operand=None)

            def backtrack(_):
                """Pop one exhausted depth or mark the exhausted root done."""

                exhausted = depth == 0
                return (
                    jnp.maximum(depth - 1, 0),
                    current_stack,
                    current_branch_card,
                    current_remaining,
                    jnp.asarray(False),
                    jnp.asarray(False),
                    exhausted,
                )

            return lax.cond(has_option, choose, backtrack, operand=None)

        return lax.cond(entering, enter_node, choose_or_backtrack, operand=None)

    _, _, _, _, _, found, _ = lax.while_loop(
        condition,
        body,
        (
            jnp.asarray(0, dtype=jnp.int32),
            domain_stack,
            branch_card,
            remaining_values,
            jnp.asarray(True),
            jnp.asarray(False),
            ~solution.satisfiable,
        ),
    )
    return found
