"""Exact fixed-shape identity feasibility for compiled HSM programs."""

from __future__ import annotations

from enum import IntEnum

from flax import struct
import jax
import jax.numpy as jnp
from jax import lax
import numpy as np

from .contract import MAX_CARDS, NUM_IDENTITIES, STANDARD_IDENTITY_COPY_COUNTS
from .program import GuardedTemporalConstraintProgram, KnowledgeQueryKind

_FULL_IDENTITY_MASK = (1 << NUM_IDENTITIES) - 1
_COPY_SLOT_IDENTITIES = jnp.asarray(
    [
        identity
        for identity, count in enumerate(STANDARD_IDENTITY_COPY_COUNTS)
        for _ in range(count)
    ],
    dtype=jnp.int8,
)


class GuardStatus(IntEnum):
    """Exact status of a guard under current decision domains."""

    IMPOSSIBLE = -1
    UNRESOLVED = 0
    TRUE = 1


@struct.dataclass
class SolverState:
    """Explicitly threaded monotone state for one exact search node.

    Attributes:
        decision_domains: Current allowed-value masks for every Decision row.
        guard_status: Current three-valued status for every Guard row.
        consistent: Whether all narrowing performed at this node is consistent.
    """

    decision_domains: jnp.ndarray
    guard_status: jnp.ndarray
    consistent: jnp.ndarray


@struct.dataclass
class KnowledgeQueryCache:
    """Optional collision-safe exact-query cache with fixed capacity.

    Attributes:
        valid: Rows containing a stored exact answer.
        kind: Knowledge Query kind component of each key.
        frame_id: Owning Knowledge Frame component of each key.
        card_id: Stable Card ID component of each key.
        identity_mask: Candidate Identity Mask component of each key.
        decision_domains: Complete decision context component of each key.
        answer: Exact Boolean answer stored for each valid row.
    """

    valid: jnp.ndarray
    kind: jnp.ndarray
    frame_id: jnp.ndarray
    card_id: jnp.ndarray
    identity_mask: jnp.ndarray
    decision_domains: jnp.ndarray
    answer: jnp.ndarray


@struct.dataclass
class FrameSolution:
    """Exact feasible identity edges for one Knowledge Frame.

    Attributes:
        satisfiable: Whether the frame has at least one complete assignment.
        card_valid: Stable Cards represented in the selected frame.
        identity_domains: Identity edges belonging to complete assignments.
    """

    satisfiable: jnp.ndarray
    card_valid: jnp.ndarray
    identity_domains: jnp.ndarray


def empty_knowledge_query_cache(
    program: GuardedTemporalConstraintProgram,
    *,
    capacity: int,
) -> KnowledgeQueryCache:
    """Allocate an optional performance cache; zero disables caching.

    Args:
        program: Program whose Decision capacity determines exact-key shape.
        capacity: Maximum number of cached answers.

    Returns:
        An empty fixed-capacity Knowledge Query cache.
    """

    decision_capacity = program.decisions.domain_mask.shape[0]
    return KnowledgeQueryCache(
        valid=jnp.zeros((capacity,), dtype=jnp.bool_),
        kind=jnp.zeros((capacity,), dtype=jnp.uint8),
        frame_id=jnp.zeros((capacity,), dtype=jnp.int32),
        card_id=jnp.zeros((capacity,), dtype=jnp.int32),
        identity_mask=jnp.zeros((capacity,), dtype=jnp.uint32),
        decision_domains=jnp.zeros((capacity, decision_capacity), dtype=jnp.uint32),
        answer=jnp.zeros((capacity,), dtype=jnp.bool_),
    )


def query_cache_lookup(
    cache: KnowledgeQueryCache,
    *,
    kind: jnp.ndarray,
    frame_id: jnp.ndarray,
    card_id: jnp.ndarray,
    identity_mask: jnp.ndarray,
    decision_domains: jnp.ndarray,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Return a cached answer only after collision-safe exact-key equality.

    Args:
        cache: Fixed-capacity Knowledge Query cache.
        kind: Requested Knowledge Query kind.
        frame_id: Requested owning Knowledge Frame.
        card_id: Requested Stable Card ID.
        identity_mask: Requested Candidate Identity Mask.
        decision_domains: Complete current decision context.

    Returns:
        A pair containing the exact-key hit flag and cached answer.
    """

    if cache.valid.shape[0] == 0:
        return jnp.asarray(False), jnp.asarray(False)
    matches = (
        cache.valid
        & (cache.kind == kind)
        & (cache.frame_id == frame_id)
        & (cache.card_id == card_id)
        & (cache.identity_mask == identity_mask)
        & jnp.all(cache.decision_domains == decision_domains[None, :], axis=1)
    )
    hit = jnp.any(matches)
    row = jnp.argmax(matches).astype(jnp.int32)
    return hit, jnp.where(hit, cache.answer[row], False)


def query_cache_store(
    cache: KnowledgeQueryCache,
    *,
    kind: jnp.ndarray,
    frame_id: jnp.ndarray,
    card_id: jnp.ndarray,
    identity_mask: jnp.ndarray,
    decision_domains: jnp.ndarray,
    answer: jnp.ndarray,
) -> KnowledgeQueryCache:
    """Store into the first free row, leaving a full cache unchanged.

    Args:
        cache: Fixed-capacity Knowledge Query cache.
        kind: Knowledge Query kind to include in the key.
        frame_id: Owning Knowledge Frame to include in the key.
        card_id: Stable Card ID to include in the key.
        identity_mask: Candidate Identity Mask to include in the key.
        decision_domains: Complete decision context to include in the key.
        answer: Exact Boolean query answer.

    Returns:
        The updated cache, or the original cache when no row is free.
    """

    if cache.valid.shape[0] == 0:
        return cache
    free = ~cache.valid
    has_free = jnp.any(free)
    row = jnp.argmax(free).astype(jnp.int32)

    def store(value):
        return value.replace(
            valid=value.valid.at[row].set(True),
            kind=value.kind.at[row].set(kind),
            frame_id=value.frame_id.at[row].set(frame_id),
            card_id=value.card_id.at[row].set(card_id),
            identity_mask=value.identity_mask.at[row].set(identity_mask),
            decision_domains=value.decision_domains.at[row].set(decision_domains),
            answer=value.answer.at[row].set(answer),
        )

    return lax.cond(has_free, store, lambda value: value, cache)


def _guard_statuses(
    program: GuardedTemporalConstraintProgram,
    decision_domains: jnp.ndarray,
) -> jnp.ndarray:
    """Classify all guards from the complete referenced decision domains."""

    decision_ids = program.guards.decision_id
    safe_decisions = jnp.maximum(decision_ids, 0)
    domains = decision_domains[safe_decisions]
    allowed = program.guards.allowed_value_mask
    supported = domains & allowed
    resolved_true = (domains != 0) & ((domains & ~allowed) == 0)
    status = jnp.where(
        supported == 0,
        int(GuardStatus.IMPOSSIBLE),
        jnp.where(
            resolved_true,
            int(GuardStatus.TRUE),
            int(GuardStatus.UNRESOLVED),
        ),
    )
    return jnp.where(
        program.guards.valid,
        status,
        int(GuardStatus.UNRESOLVED),
    ).astype(jnp.int8)


def initialize_solver_state(
    program: GuardedTemporalConstraintProgram,
) -> SolverState:
    """Initialize one immutable root search node from compiled decisions.

    Args:
        program: Compiled Guarded Temporal Constraint Program.

    Returns:
        The root Solver State with all guards classified.
    """

    domains = program.decisions.domain_mask
    consistent = jnp.all(jnp.where(program.decisions.valid, domains != 0, True))
    return SolverState(
        decision_domains=domains,
        guard_status=_guard_statuses(program, domains),
        consistent=consistent,
    )


def narrow_decision(
    state: SolverState,
    program: GuardedTemporalConstraintProgram,
    decision_id: jnp.ndarray,
    allowed_value_mask: jnp.ndarray,
) -> SolverState:
    """Return a child node narrowed by an assumption, preserving the parent.

    Args:
        state: Parent Solver State.
        program: Compiled Guarded Temporal Constraint Program.
        decision_id: Decision row to narrow.
        allowed_value_mask: Values retained by the child assumption.

    Returns:
        A new child Solver State; the parent remains unchanged.
    """

    safe_decision = jnp.maximum(decision_id, 0)
    narrowed = state.decision_domains[safe_decision] & allowed_value_mask.astype(
        jnp.uint32
    )
    domains = state.decision_domains.at[safe_decision].set(narrowed)
    return SolverState(
        decision_domains=domains,
        guard_status=_guard_statuses(program, domains),
        consistent=state.consistent & (narrowed != 0),
    )


def _augment_matching(
    compatible: jnp.ndarray,
    match_slot_card: jnp.ndarray,
    start_card: jnp.ndarray,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Find and apply one augmenting path without recursion."""

    card_axis = jnp.arange(MAX_CARDS, dtype=jnp.int32)
    # Breadth-first state records the alternating path in reverse: each newly
    # reached slot remembers its source card, and each displaced card remembers
    # the occupied slot through which it was reached.
    frontier = card_axis == start_card
    seen_cards = frontier
    seen_slots = jnp.zeros((MAX_CARDS,), dtype=jnp.bool_)
    parent_slot = jnp.full((MAX_CARDS,), -1, dtype=jnp.int32)
    slot_from_card = jnp.full((MAX_CARDS,), -1, dtype=jnp.int32)
    found_slot = jnp.asarray(-1, dtype=jnp.int32)

    def expand(_, state):
        (
            current_frontier,
            current_seen_cards,
            current_seen_slots,
            current_parent_slot,
            current_slot_from_card,
            current_found_slot,
        ) = state
        active = (current_found_slot < 0) & jnp.any(current_frontier)
        edges = current_frontier[:, None] & compatible & ~current_seen_slots[None, :]
        new_slots = jnp.any(edges, axis=0) & active
        from_cards = jnp.argmax(edges, axis=0).astype(jnp.int32)
        current_slot_from_card = jnp.where(
            new_slots, from_cards, current_slot_from_card
        )
        free_slots = new_slots & (match_slot_card < 0)
        has_free = jnp.any(free_slots)
        first_free = jnp.argmax(free_slots).astype(jnp.int32)
        current_found_slot = jnp.where(
            (current_found_slot < 0) & has_free,
            first_free,
            current_found_slot,
        )

        occupied_edges = new_slots[:, None] & (
            match_slot_card[:, None] == card_axis[None, :]
        )
        discovered_cards = jnp.any(occupied_edges, axis=0) & ~current_seen_cards
        discovered_parent = jnp.argmax(occupied_edges, axis=0).astype(jnp.int32)
        current_parent_slot = jnp.where(
            discovered_cards, discovered_parent, current_parent_slot
        )
        next_frontier = discovered_cards & ~has_free
        return (
            next_frontier,
            current_seen_cards | discovered_cards,
            current_seen_slots | new_slots,
            current_parent_slot,
            current_slot_from_card,
            current_found_slot,
        )

    (
        _,
        _,
        _,
        parent_slot,
        slot_from_card,
        found_slot,
    ) = lax.fori_loop(
        0,
        MAX_CARDS,
        expand,
        (
            frontier,
            seen_cards,
            seen_slots,
            parent_slot,
            slot_from_card,
            found_slot,
        ),
    )

    def flip(_, state):
        # Walk those reverse links from the free slot and flip every alternating
        # edge. MAX_CARDS bounds the path length and keeps control flow static.
        matching, slot = state
        active = slot >= 0
        safe_slot = jnp.maximum(slot, 0)
        card = slot_from_card[safe_slot]
        safe_card = jnp.maximum(card, 0)
        previous_slot = parent_slot[safe_card]
        matching = lax.cond(
            active,
            lambda value: value.at[safe_slot].set(card),
            lambda value: value,
            matching,
        )
        return matching, jnp.where(active, previous_slot, slot)

    match_slot_card, _ = lax.fori_loop(
        0, MAX_CARDS, flip, (match_slot_card, found_slot)
    )
    return match_slot_card, found_slot >= 0


def _has_complete_copy_assignment(
    identity_domains: jnp.ndarray,
    card_valid: jnp.ndarray,
) -> jnp.ndarray:
    """Return whether all valid cards fit standard deck multiplicities."""

    slot_bits = jnp.left_shift(
        jnp.asarray(1, dtype=jnp.uint32),
        _COPY_SLOT_IDENTITIES.astype(jnp.uint32),
    )
    compatible = (identity_domains[:, None] & slot_bits[None, :]) != 0
    matching = jnp.full((MAX_CARDS,), -1, dtype=jnp.int32)
    satisfiable = jnp.asarray(True, dtype=jnp.bool_)

    def match_card(card, state):
        current_matching, current_satisfiable = state

        def augment(value):
            next_matching, found = _augment_matching(compatible, value[0], card)
            return next_matching, value[1] & found

        return lax.cond(card_valid[card], augment, lambda value: value, state)

    _, satisfiable = lax.fori_loop(0, MAX_CARDS, match_card, (matching, satisfiable))
    return satisfiable


def enforce_copy_feasibility(
    identity_domains: jnp.ndarray,
    card_valid: jnp.ndarray,
) -> FrameSolution:
    """Enforce generalized arc consistency for standard Hanabi copies.

    Each retained card--Identity edge is independently forced and kept only
    when a complete capacitated matching exists. This detects copy exhaustion,
    multiplicity conflicts, and Hall sets without relying on scalar counts.

    Args:
        identity_domains: Candidate Identity Mask for every Stable Card row.
        card_valid: Stable Cards participating in the selected frame.

    Returns:
        Frame feasibility and exactly supported card--Identity edges.
    """

    base_satisfiable = _has_complete_copy_assignment(identity_domains, card_valid)
    edge_axis = jnp.arange(MAX_CARDS * NUM_IDENTITIES, dtype=jnp.int32)

    def edge_supported(edge):
        card = edge // NUM_IDENTITIES
        identity = edge % NUM_IDENTITIES
        bit = jnp.left_shift(jnp.uint32(1), identity.astype(jnp.uint32))
        eligible = card_valid[card] & ((identity_domains[card] & bit) != 0)
        forced = identity_domains.at[card].set(bit)
        return lax.cond(
            eligible,
            lambda: _has_complete_copy_assignment(forced, card_valid),
            lambda: jnp.asarray(False, dtype=jnp.bool_),
        )

    supported = lax.map(edge_supported, edge_axis).reshape((MAX_CARDS, NUM_IDENTITIES))
    identity_bits = jnp.left_shift(
        jnp.uint32(1), jnp.arange(NUM_IDENTITIES, dtype=jnp.uint32)
    )
    filtered = jnp.bitwise_or.reduce(
        jnp.where(supported, identity_bits[None, :], jnp.uint32(0)), axis=1
    )
    filtered = jnp.where(card_valid & base_satisfiable, filtered, jnp.uint32(0))
    return FrameSolution(
        satisfiable=base_satisfiable,
        card_valid=card_valid,
        identity_domains=filtered,
    )


def _guard_is_true(
    program: GuardedTemporalConstraintProgram,
    decision_domains: jnp.ndarray,
    guard_id: jnp.ndarray,
) -> jnp.ndarray:
    """Return whether a guard is unconditionally active in current domains."""

    safe_guard = jnp.maximum(guard_id, 0)
    decision_id = program.guards.decision_id[safe_guard]
    safe_decision = jnp.maximum(decision_id, 0)
    domain = decision_domains[safe_decision]
    allowed = program.guards.allowed_value_mask[safe_guard]
    resolved_true = (domain != 0) & ((domain & ~allowed) == 0)
    return (guard_id < 0) | (
        program.guards.valid[safe_guard]
        & program.decisions.valid[safe_decision]
        & resolved_true
    )


def _frame_boundary(
    program: GuardedTemporalConstraintProgram, frame_id: jnp.ndarray
) -> jnp.ndarray:
    """Return the selected frame boundary through a padded-safe lookup."""

    safe_frame = jnp.maximum(frame_id, 0)
    return program.knowledge_frames.boundary[safe_frame]


def _source_is_active(
    program: GuardedTemporalConstraintProgram,
    state: SolverState,
    source_id: jnp.ndarray,
    frame_id: jnp.ndarray,
) -> jnp.ndarray:
    """Resolve boundary availability and source trust for one frame."""

    safe_source = jnp.maximum(source_id, 0)
    source_valid = program.sources.valid[safe_source]
    trust_decision = program.sources.trust_decision_id[safe_source]
    safe_trust = jnp.maximum(trust_decision, 0)
    trust_domain = state.decision_domains[safe_trust]
    trusted = program.sources.literal[safe_source] | (
        (trust_decision >= 0) & (trust_domain == jnp.uint32(2))
    )
    available = program.sources.available_from_boundary[safe_source] <= _frame_boundary(
        program, frame_id
    )
    return (source_id < 0) | (source_valid & trusted & available)


def _evidence_is_available(
    program: GuardedTemporalConstraintProgram,
    state: SolverState,
    evidence_id: jnp.ndarray,
    frame_id: jnp.ndarray,
) -> jnp.ndarray:
    """Resolve one explicit frame-local Evidence Availability row."""

    safe_evidence = jnp.maximum(evidence_id, 0)
    row = program.evidence_availability
    available = (
        row.valid[safe_evidence]
        & row.available[safe_evidence]
        & (row.frame_id[safe_evidence] == frame_id)
        & _guard_is_true(program, state.decision_domains, row.guard_id[safe_evidence])
        & _source_is_active(program, state, row.source_id[safe_evidence], frame_id)
    )
    return (evidence_id < 0) | available


def _provenance_activation(
    program: GuardedTemporalConstraintProgram,
    state: SolverState,
    frame_id: jnp.ndarray,
) -> jnp.ndarray:
    """Evaluate acyclic provenance rows in compiler order."""

    table = program.provenance
    parent_axis = jnp.arange(table.parent_ids.shape[1], dtype=jnp.int32)
    active = jnp.zeros_like(table.valid)

    def activate(index, current):
        parents = table.parent_ids[index]
        parent_valid = parent_axis < table.parent_count[index]
        safe_parents = jnp.maximum(parents, 0)
        parents_active = jnp.all(jnp.where(parent_valid, current[safe_parents], True))
        row_active = (
            table.valid[index]
            & (table.boundary[index] <= _frame_boundary(program, frame_id))
            & parents_active
            & _guard_is_true(program, state.decision_domains, table.guard_id[index])
            & _source_is_active(program, state, table.source_id[index], frame_id)
            & _evidence_is_available(program, state, table.evidence_id[index], frame_id)
        )
        return current.at[index].set(row_active)

    return lax.fori_loop(0, table.valid.shape[0], activate, active)


def _propagate_cardinalities(
    program: GuardedTemporalConstraintProgram,
    frame_id: jnp.ndarray,
    identity_domains: jnp.ndarray,
    state: SolverState,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Propagate exact lower and upper bounds to a monotone fixed point."""

    table = program.cardinalities
    member_axis = jnp.arange(MAX_CARDS, dtype=jnp.int32)

    def pass_once(propagation_state):
        start_domains, start_consistent, _ = propagation_state

        def apply_row(index, row_state):
            current_domains, current_consistent = row_state
            members = table.member_card_ids[index]
            member_valid = member_axis < table.member_count[index]
            safe_members = jnp.maximum(members, 0)
            member_domains = current_domains[safe_members]
            mask = table.identity_mask[index]
            possible = member_valid & ((member_domains & mask) != 0)
            definite = member_valid & ((member_domains & ~mask) == 0)
            possible_count = jnp.sum(possible, dtype=jnp.int32)
            definite_count = jnp.sum(definite, dtype=jnp.int32)
            applies = (
                table.valid[index]
                & (table.frame_id[index] == frame_id)
                & _guard_is_true(program, state.decision_domains, table.guard_id[index])
                & _source_is_active(program, state, table.source_id[index], frame_id)
            )
            row_consistent = (definite_count <= table.maximum_count[index]) & (
                possible_count >= table.minimum_count[index]
            )
            force_out = applies & (definite_count == table.maximum_count[index])
            force_in = applies & (possible_count == table.minimum_count[index])

            def update_member(member_index, domains):
                card = safe_members[member_index]
                old = domains[card]
                remove = force_out & possible[member_index] & ~definite[member_index]
                require = force_in & possible[member_index] & ~definite[member_index]
                narrowed = jnp.where(remove, old & ~mask, old)
                narrowed = jnp.where(require, narrowed & mask, narrowed)
                return lax.cond(
                    member_valid[member_index],
                    lambda value: value.at[card].set(narrowed),
                    lambda value: value,
                    domains,
                )

            current_domains = lax.fori_loop(
                0, MAX_CARDS, update_member, current_domains
            )
            current_consistent = current_consistent & (~applies | row_consistent)
            return current_domains, current_consistent

        next_domains, next_consistent = lax.fori_loop(
            0,
            table.valid.shape[0],
            apply_row,
            (start_domains, start_consistent),
        )
        changed = jnp.any(next_domains != start_domains)
        return next_domains, next_consistent, changed

    def condition(loop_state):
        iteration, _, consistent, changed = loop_state
        return (iteration < MAX_CARDS * NUM_IDENTITIES) & consistent & changed

    def body(loop_state):
        iteration, domains, consistent, _ = loop_state
        next_domains, next_consistent, changed = pass_once((domains, consistent, True))
        nonempty = jnp.all(domains != 0)
        return iteration + 1, next_domains, next_consistent & nonempty, changed

    _, domains, consistent, _ = lax.while_loop(
        condition,
        body,
        (
            jnp.asarray(0, dtype=jnp.int32),
            identity_domains,
            jnp.asarray(True, dtype=jnp.bool_),
            jnp.asarray(True, dtype=jnp.bool_),
        ),
    )
    return domains, consistent


def _apply_identity_relations(
    program: GuardedTemporalConstraintProgram,
    frame_id: jnp.ndarray,
    state: SolverState,
    identity_domains: jnp.ndarray,
    card_valid: jnp.ndarray,
) -> jnp.ndarray:
    """Apply active typed card--Identity relations without guessing guards."""

    provenance_active = _provenance_activation(program, state, frame_id)

    def apply_table(
        table,
        card_field: str,
        mask_field: str,
        decision_field: str,
        provenance_field: str | None = None,
    ):
        cards = getattr(table, card_field)
        masks = getattr(table, mask_field)
        decision_ids = getattr(table, decision_field)

        def apply_row(index, domains):
            card = cards[index]
            safe_card = jnp.maximum(card, 0)
            decision = decision_ids[index]
            safe_decision = jnp.maximum(decision, 0)
            relation_mask = masks[index] & jnp.where(
                decision >= 0,
                state.decision_domains[safe_decision],
                jnp.uint32(_FULL_IDENTITY_MASK),
            )
            provenance_id = (
                jnp.asarray(-1, dtype=jnp.int32)
                if provenance_field is None
                else getattr(table, provenance_field)[index]
            )
            safe_provenance = jnp.maximum(provenance_id, 0)
            active = (
                table.valid[index]
                & card_valid[safe_card]
                & _guard_is_true(program, state.decision_domains, table.guard_id[index])
                & _source_is_active(program, state, table.source_id[index], frame_id)
                & ((provenance_id < 0) | provenance_active[safe_provenance])
            )
            narrowed = domains[safe_card] & relation_mask
            return domains.at[safe_card].set(
                jnp.where(active, narrowed, domains[safe_card])
            )

        return lax.fori_loop(0, table.valid.shape[0], apply_row, identity_domains)

    identity_domains = apply_table(
        program.play_connections,
        "focus_card_id",
        "focus_identity_mask",
        "identity_decision_id",
    )
    identity_domains = apply_table(
        program.play_prerequisites,
        "card_id",
        "identity_mask",
        "identity_decision_id",
    )
    identity_domains = apply_table(
        program.witnesses,
        "card_id",
        "identity_mask",
        "identity_decision_id",
        "provenance_id",
    )
    return identity_domains


def solve_knowledge_frame(
    program: GuardedTemporalConstraintProgram,
    frame_id: jnp.ndarray,
    state: SolverState | None = None,
    *,
    assumed_card_id: jnp.ndarray | None = None,
    assumed_identity_mask: jnp.ndarray | None = None,
) -> FrameSolution:
    """Solve exact Physical Card Identity feasibility for one frame.

    Args:
        program: Compiled Guarded Temporal Constraint Program.
        frame_id: Knowledge Frame row to solve.
        state: Optional already-narrowed Solver State.
        assumed_card_id: Optional Stable Card constrained by a subsolve.
        assumed_identity_mask: Candidate Identity Mask required by the subsolve.

    Returns:
        Frame satisfiability and exactly supported identity domains.
    """

    if state is None:
        state = initialize_solver_state(program)
    if assumed_card_id is None:
        assumed_card_id = jnp.asarray(-1, dtype=jnp.int32)
    if assumed_identity_mask is None:
        assumed_identity_mask = jnp.asarray(_FULL_IDENTITY_MASK, dtype=jnp.uint32)
    restrictions = program.identity_restrictions
    domains = jnp.full((MAX_CARDS,), _FULL_IDENTITY_MASK, dtype=jnp.uint32)
    card_valid = jnp.zeros((MAX_CARDS,), dtype=jnp.bool_)

    def apply_restriction(index, restriction_state):
        current_domains, current_valid = restriction_state
        card = restrictions.card_id[index]
        safe_card = jnp.maximum(card, 0)
        applies = (
            restrictions.valid[index]
            & (restrictions.frame_id[index] == frame_id)
            & _guard_is_true(
                program, state.decision_domains, restrictions.guard_id[index]
            )
            & _source_is_active(program, state, restrictions.source_id[index], frame_id)
            & _evidence_is_available(
                program, state, restrictions.evidence_id[index], frame_id
            )
            & (card >= 0)
            & (card < MAX_CARDS)
        )
        narrowed = (
            current_domains[safe_card] & restrictions.allowed_identity_mask[index]
        )
        current_domains = current_domains.at[safe_card].set(
            jnp.where(applies, narrowed, current_domains[safe_card])
        )
        current_valid = current_valid.at[safe_card].set(
            current_valid[safe_card] | applies
        )
        return current_domains, current_valid

    domains, card_valid = lax.fori_loop(
        0,
        restrictions.valid.shape[0],
        apply_restriction,
        (domains, card_valid),
    )
    safe_assumed_card = jnp.maximum(assumed_card_id, 0)
    assumption_applies = (assumed_card_id >= 0) & (assumed_card_id < MAX_CARDS)
    assumed_domain = domains[safe_assumed_card] & assumed_identity_mask
    domains = domains.at[safe_assumed_card].set(
        jnp.where(
            assumption_applies,
            assumed_domain,
            domains[safe_assumed_card],
        )
    )
    card_valid = card_valid.at[safe_assumed_card].set(
        card_valid[safe_assumed_card] | assumption_applies
    )
    domains = _apply_identity_relations(program, frame_id, state, domains, card_valid)
    nonempty = jnp.all(jnp.where(card_valid, domains != 0, True))
    domains, cardinalities_consistent = _propagate_cardinalities(
        program, frame_id, domains, state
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


def solve_knowledge_queries(
    program: GuardedTemporalConstraintProgram,
    state: SolverState,
) -> SolverState:
    """Resolve acyclic POSSIBLE and KNOWN rows by exact subsolves.

    Args:
        program: Compiled Guarded Temporal Constraint Program.
        state: Solver State supplying the owning frame context.

    Returns:
        State narrowed by every active exact query answer.
    """

    queries = program.knowledge_queries

    def solve_query(index, current_state):
        active = (
            queries.valid[index]
            & _guard_is_true(
                program, current_state.decision_domains, queries.guard_id[index]
            )
            & _source_is_active(
                program,
                current_state,
                queries.source_id[index],
                queries.frame_id[index],
            )
        )

        def resolve(value):
            query_mask = queries.identity_mask[index]
            is_possible = queries.kind[index] == int(KnowledgeQueryKind.POSSIBLE)
            assumption = jnp.where(
                is_possible,
                query_mask,
                jnp.uint32(_FULL_IDENTITY_MASK) & ~query_mask,
            )
            subsolve = solve_knowledge_frame(
                program,
                queries.frame_id[index],
                value,
                assumed_card_id=queries.card_id[index],
                assumed_identity_mask=assumption,
            )
            satisfiable = subsolve.satisfiable & _has_verified_frame_candidate(
                program, queries.frame_id[index], value, subsolve
            )
            answer = jnp.where(is_possible, satisfiable, ~satisfiable)
            answer_domain = jnp.where(answer, jnp.uint32(2), jnp.uint32(1))
            return narrow_decision(
                value,
                program,
                queries.result_decision_id[index],
                answer_domain,
            )

        return lax.cond(active, resolve, lambda value: value, current_state)

    def condition(loop_state):
        iteration, _, changed = loop_state
        return (iteration < queries.count) & changed

    def body(loop_state):
        iteration, current_state, _ = loop_state
        next_state = lax.fori_loop(
            0, queries.valid.shape[0], solve_query, current_state
        )
        changed = jnp.any(next_state.decision_domains != current_state.decision_domains)
        return iteration + 1, next_state, changed

    _, solved, _ = lax.while_loop(
        condition,
        body,
        (
            jnp.asarray(0, dtype=jnp.int32),
            state,
            jnp.asarray(True, dtype=jnp.bool_),
        ),
    )
    return solved


def validate_query_dependencies(
    program: GuardedTemporalConstraintProgram,
) -> None:
    """Reject cycles in complete exact-query frame dependencies.

    This is a compile-time invariant check. Runtime solving remains pure JAX
    and assumes the compiler has supplied an acyclic dependency graph.

    Args:
        program: Compiled Guarded Temporal Constraint Program to validate.

    Raises:
        ValueError: If query result ownership is ambiguous or cyclic.
    """

    queries = program.knowledge_queries
    query_count = int(queries.count)
    valid = np.asarray(queries.valid[:query_count], dtype=bool)
    results = np.asarray(queries.result_decision_id[:query_count], dtype=np.int32)
    guard_decisions = np.asarray(program.guards.decision_id, dtype=np.int32)
    producers: dict[int, int] = {}
    for query_id in range(query_count):
        if not valid[query_id]:
            continue
        decision_id = int(results[query_id])
        if decision_id in producers:
            raise ValueError("exact query result decision has multiple producers")
        producers[decision_id] = query_id

    dependencies: list[list[int]] = [[] for _ in range(query_count)]

    def dependency_decisions(query_id: int) -> set[int]:
        """Collect decisions consumed by one query's complete frame subsolve."""

        frame_id = int(queries.frame_id[query_id])
        queried_card = int(queries.card_id[query_id])
        decisions: set[int] = set()
        visited_provenance: set[int] = set()

        def add_decision(decision_id: int) -> None:
            if decision_id >= 0:
                decisions.add(decision_id)

        def add_guard(guard_id: int) -> None:
            if guard_id >= 0:
                add_decision(int(guard_decisions[guard_id]))
                add_source(int(program.guards.source_id[guard_id]))

        def add_provenance(provenance_id: int) -> None:
            if provenance_id < 0 or provenance_id in visited_provenance:
                return
            visited_provenance.add(provenance_id)
            row = program.provenance
            add_guard(int(row.guard_id[provenance_id]))
            add_source(int(row.source_id[provenance_id]))
            add_decision(int(row.inherited_decision_id[provenance_id]))
            add_evidence(int(row.evidence_id[provenance_id]))
            parent_count = int(row.parent_count[provenance_id])
            for parent_id in np.asarray(
                row.parent_ids[provenance_id, :parent_count], dtype=np.int32
            ):
                add_provenance(int(parent_id))

        def add_source(source_id: int) -> None:
            if source_id < 0:
                return
            add_decision(int(program.sources.trust_decision_id[source_id]))
            add_provenance(int(program.sources.provenance_id[source_id]))

        def add_evidence(evidence_id: int) -> None:
            if evidence_id < 0:
                return
            row = program.evidence_availability
            add_guard(int(row.guard_id[evidence_id]))
            add_source(int(row.source_id[evidence_id]))
            add_provenance(int(row.provenance_id[evidence_id]))

        add_guard(int(queries.guard_id[query_id]))
        add_source(int(queries.source_id[query_id]))

        relevant_cards = {queried_card}
        restrictions = program.identity_restrictions
        for row_id in np.flatnonzero(np.asarray(restrictions.valid, dtype=bool)):
            if int(restrictions.frame_id[row_id]) != frame_id:
                continue
            relevant_cards.add(int(restrictions.card_id[row_id]))
            add_guard(int(restrictions.guard_id[row_id]))
            add_source(int(restrictions.source_id[row_id]))
            add_evidence(int(restrictions.evidence_id[row_id]))

        cardinalities = program.cardinalities
        for row_id in np.flatnonzero(np.asarray(cardinalities.valid, dtype=bool)):
            if int(cardinalities.frame_id[row_id]) == frame_id:
                add_guard(int(cardinalities.guard_id[row_id]))
                add_source(int(cardinalities.source_id[row_id]))

        relation_specs = (
            (program.play_connections, "focus_card_id", "identity_decision_id", None),
            (program.play_prerequisites, "card_id", "identity_decision_id", None),
            (program.witnesses, "card_id", "identity_decision_id", "provenance_id"),
        )
        for table, card_field, decision_field, provenance_field in relation_specs:
            table_cards = getattr(table, card_field)
            for row_id in np.flatnonzero(np.asarray(table.valid, dtype=bool)):
                if int(table_cards[row_id]) not in relevant_cards:
                    continue
                add_guard(int(table.guard_id[row_id]))
                add_source(int(table.source_id[row_id]))
                add_decision(int(getattr(table, decision_field)[row_id]))
                if provenance_field is not None:
                    add_provenance(int(getattr(table, provenance_field)[row_id]))
        return decisions

    for query_id in range(query_count):
        if not valid[query_id]:
            continue
        dependencies[query_id].extend(
            producer
            for decision_id in dependency_decisions(query_id)
            if (producer := producers.get(decision_id)) is not None
        )

    colors = [0] * query_count

    def visit(query_id: int) -> None:
        if colors[query_id] == 1:
            raise ValueError("exact query dependency cycle")
        if colors[query_id] == 2:
            return
        colors[query_id] = 1
        for dependency in dependencies[query_id]:
            visit(dependency)
        colors[query_id] = 2

    for query_id in range(query_count):
        if valid[query_id]:
            visit(query_id)


def _verify_candidate_with_state(
    program: GuardedTemporalConstraintProgram,
    frame_id: jnp.ndarray,
    identity_assignment: jnp.ndarray,
    state: SolverState,
) -> jnp.ndarray:
    """Independently verify one completed frame assignment from raw rows.

    This path deliberately does not trust propagated identity domains. It
    re-evaluates guard activation, restrictions, cardinalities, exact query
    decisions, and standard-deck multiplicities from the compiled program.
    """

    restrictions = program.identity_restrictions
    restriction_active = (
        restrictions.valid
        & (restrictions.frame_id == frame_id)
        & jax.vmap(
            lambda guard_id: _guard_is_true(program, state.decision_domains, guard_id)
        )(restrictions.guard_id)
        & jax.vmap(
            lambda source_id: _source_is_active(program, state, source_id, frame_id)
        )(restrictions.source_id)
        & jax.vmap(
            lambda evidence_id: _evidence_is_available(
                program, state, evidence_id, frame_id
            )
        )(restrictions.evidence_id)
    )
    safe_restriction_cards = jnp.maximum(restrictions.card_id, 0)
    assigned_identities = identity_assignment[safe_restriction_cards]
    assigned_bits = jnp.left_shift(
        jnp.uint32(1), jnp.maximum(assigned_identities, 0).astype(jnp.uint32)
    )
    restrictions_hold = jnp.all(
        ~restriction_active
        | (
            (assigned_identities >= 0)
            & ((assigned_bits & restrictions.allowed_identity_mask) != 0)
        )
    )

    card_axis = jnp.arange(MAX_CARDS, dtype=jnp.int32)
    card_valid = jnp.any(
        restriction_active[:, None]
        & (safe_restriction_cards[:, None] == card_axis[None, :]),
        axis=0,
    )
    assignment_shape_holds = jnp.all(
        jnp.where(
            card_valid,
            (identity_assignment >= 0) & (identity_assignment < NUM_IDENTITIES),
            identity_assignment < 0,
        )
    )
    safe_assignment = jnp.maximum(identity_assignment, 0).astype(jnp.int32)
    copy_counts = jnp.bincount(
        jnp.where(card_valid, safe_assignment, NUM_IDENTITIES),
        length=NUM_IDENTITIES + 1,
    )[:NUM_IDENTITIES]
    copy_limits_hold = jnp.all(
        copy_counts <= jnp.asarray(STANDARD_IDENTITY_COPY_COUNTS)
    )

    provenance_active = _provenance_activation(program, state, frame_id)

    def relations_hold(
        table,
        card_field: str,
        mask_field: str,
        decision_field: str,
        provenance_field: str | None = None,
    ):
        cards = getattr(table, card_field)
        safe_cards = jnp.maximum(cards, 0)
        decisions = getattr(table, decision_field)
        safe_decisions = jnp.maximum(decisions, 0)
        allowed = getattr(table, mask_field) & jnp.where(
            decisions >= 0,
            state.decision_domains[safe_decisions],
            jnp.uint32(_FULL_IDENTITY_MASK),
        )
        assigned = identity_assignment[safe_cards]
        bits = jnp.left_shift(
            jnp.uint32(1), jnp.maximum(assigned, 0).astype(jnp.uint32)
        )
        active = (
            table.valid
            & card_valid[safe_cards]
            & jax.vmap(
                lambda guard_id: _guard_is_true(
                    program, state.decision_domains, guard_id
                )
            )(table.guard_id)
            & jax.vmap(
                lambda source_id: _source_is_active(program, state, source_id, frame_id)
            )(table.source_id)
        )
        if provenance_field is not None:
            provenance_ids = getattr(table, provenance_field)
            safe_provenance = jnp.maximum(provenance_ids, 0)
            active = active & (
                (provenance_ids < 0) | provenance_active[safe_provenance]
            )
        return jnp.all(~active | ((assigned >= 0) & ((bits & allowed) != 0)))

    typed_relations_hold = (
        relations_hold(
            program.play_connections,
            "focus_card_id",
            "focus_identity_mask",
            "identity_decision_id",
        )
        & relations_hold(
            program.play_prerequisites,
            "card_id",
            "identity_mask",
            "identity_decision_id",
        )
        & relations_hold(
            program.witnesses,
            "card_id",
            "identity_mask",
            "identity_decision_id",
            "provenance_id",
        )
    )

    cardinalities = program.cardinalities
    member_axis = jnp.arange(MAX_CARDS, dtype=jnp.int32)

    def verify_cardinality(index, currently_valid):
        members = cardinalities.member_card_ids[index]
        member_valid = member_axis < cardinalities.member_count[index]
        safe_members = jnp.maximum(members, 0)
        identities = identity_assignment[safe_members]
        bits = jnp.left_shift(
            jnp.uint32(1), jnp.maximum(identities, 0).astype(jnp.uint32)
        )
        count = jnp.sum(
            member_valid & ((bits & cardinalities.identity_mask[index]) != 0),
            dtype=jnp.int32,
        )
        applies = (
            cardinalities.valid[index]
            & (cardinalities.frame_id[index] == frame_id)
            & _guard_is_true(
                program, state.decision_domains, cardinalities.guard_id[index]
            )
            & _source_is_active(
                program, state, cardinalities.source_id[index], frame_id
            )
        )
        row_holds = (count >= cardinalities.minimum_count[index]) & (
            count <= cardinalities.maximum_count[index]
        )
        return currently_valid & (~applies | row_holds)

    cardinalities_hold = lax.fori_loop(
        0,
        cardinalities.valid.shape[0],
        verify_cardinality,
        jnp.asarray(True, dtype=jnp.bool_),
    )
    return (
        state.consistent
        & restrictions_hold
        & assignment_shape_holds
        & copy_limits_hold
        & typed_relations_hold
        & cardinalities_hold
    )


def _has_verified_frame_candidate(
    program: GuardedTemporalConstraintProgram,
    frame_id: jnp.ndarray,
    state: SolverState,
    solution: FrameSolution,
) -> jnp.ndarray:
    """Search fixed storage for the first independently verified assignment."""

    cards = jnp.nonzero(solution.card_valid, size=MAX_CARDS, fill_value=0)[0]
    card_count = jnp.sum(solution.card_valid, dtype=jnp.int32)
    assignment = jnp.full((MAX_CARDS,), -1, dtype=jnp.int8)
    cursors = jnp.zeros((MAX_CARDS,), dtype=jnp.int8)

    def condition(search_state):
        _, _, _, found, done = search_state
        return ~found & ~done

    def body(search_state):
        # Each depth owns a next-identity cursor. Choosing advances the cursor
        # before descending; exhaustion clears the card and returns to the
        # parent, so restoration needs no Python stack or dynamic allocation.
        depth, current_assignment, current_cursors, _, _ = search_state

        def empty_frame(_):
            found = _verify_candidate_with_state(
                program, frame_id, current_assignment, state
            )
            return depth, current_assignment, current_cursors, found, ~found

        def nonempty_frame(_):
            card = cards[depth]
            identities = jnp.arange(NUM_IDENTITIES, dtype=jnp.int32)
            bits = jnp.left_shift(jnp.uint32(1), identities.astype(jnp.uint32))
            eligible = (identities >= current_cursors[depth].astype(jnp.int32)) & (
                (solution.identity_domains[card] & bits) != 0
            )
            has_value = jnp.any(eligible)
            identity = jnp.argmax(eligible).astype(jnp.int8)

            def choose(_):
                next_assignment = current_assignment.at[card].set(identity)
                next_cursors = current_cursors.at[depth].set(identity + 1)
                leaf = depth + 1 == card_count
                found = lax.cond(
                    leaf,
                    lambda: _verify_candidate_with_state(
                        program, frame_id, next_assignment, state
                    ),
                    lambda: jnp.asarray(False),
                )
                next_depth = jnp.where(leaf, depth, depth + 1)
                next_cursors = lax.cond(
                    leaf,
                    lambda value: value,
                    lambda value: value.at[next_depth].set(0),
                    next_cursors,
                )
                return (
                    next_depth,
                    next_assignment,
                    next_cursors,
                    found,
                    jnp.asarray(False),
                )

            def backtrack(_):
                next_assignment = current_assignment.at[card].set(-1)
                next_cursors = current_cursors.at[depth].set(0)
                exhausted = depth == 0
                return (
                    jnp.maximum(depth - 1, 0),
                    next_assignment,
                    next_cursors,
                    jnp.asarray(False),
                    exhausted,
                )

            return lax.cond(has_value, choose, backtrack, operand=None)

        return lax.cond(card_count == 0, empty_frame, nonempty_frame, operand=None)

    _, _, _, found, _ = lax.while_loop(
        condition,
        body,
        (
            jnp.asarray(0, dtype=jnp.int32),
            assignment,
            cursors,
            jnp.asarray(False),
            ~solution.satisfiable,
        ),
    )
    return found


def _knowledge_query_answers_hold(
    program: GuardedTemporalConstraintProgram,
    state: SolverState,
) -> jnp.ndarray:
    """Independently recompute every active exact-query result decision."""

    queries = program.knowledge_queries

    def verify_query(index, currently_valid):
        result_decision = queries.result_decision_id[index]
        safe_result = jnp.maximum(result_decision, 0)
        active = (
            queries.valid[index]
            & _guard_is_true(program, state.decision_domains, queries.guard_id[index])
            & _source_is_active(
                program,
                state,
                queries.source_id[index],
                queries.frame_id[index],
            )
        )

        def recompute(_):
            # The stored answer must not constrain its own subsolve. Restore
            # that result to its root domain while retaining its dependencies.
            verification_domains = state.decision_domains.at[safe_result].set(
                program.decisions.domain_mask[safe_result]
            )
            verification_state = state.replace(
                decision_domains=verification_domains,
                guard_status=_guard_statuses(program, verification_domains),
            )
            query_mask = queries.identity_mask[index]
            is_possible = queries.kind[index] == int(KnowledgeQueryKind.POSSIBLE)
            assumption = jnp.where(
                is_possible,
                query_mask,
                jnp.uint32(_FULL_IDENTITY_MASK) & ~query_mask,
            )
            subsolve = solve_knowledge_frame(
                program,
                queries.frame_id[index],
                verification_state,
                assumed_card_id=queries.card_id[index],
                assumed_identity_mask=assumption,
            )
            satisfiable = subsolve.satisfiable & _has_verified_frame_candidate(
                program, queries.frame_id[index], verification_state, subsolve
            )
            answer = jnp.where(is_possible, satisfiable, ~satisfiable)
            expected_domain = jnp.where(answer, jnp.uint32(2), jnp.uint32(1))
            return state.decision_domains[safe_result] == expected_domain

        answer_holds = lax.cond(
            active,
            recompute,
            lambda _: jnp.asarray(True, dtype=jnp.bool_),
            operand=None,
        )
        return currently_valid & answer_holds

    return lax.fori_loop(
        0,
        queries.valid.shape[0],
        verify_query,
        jnp.asarray(True, dtype=jnp.bool_),
    )


def verify_candidate(
    program: GuardedTemporalConstraintProgram,
    frame_id: jnp.ndarray,
    identity_assignment: jnp.ndarray,
    state: SolverState | None = None,
) -> jnp.ndarray:
    """Independently verify one completed candidate from raw program rows.

    Args:
        program: Compiled Guarded Temporal Constraint Program.
        frame_id: Knowledge Frame owning the candidate.
        identity_assignment: Completed Physical Card Identity assignment.
        state: Optional already-narrowed Solver State.

    Returns:
        Whether the assignment and every active exact query independently hold.
    """

    if state is None:
        state = initialize_solver_state(program)
        state = lax.cond(
            program.knowledge_queries.count > 0,
            lambda value: solve_knowledge_queries(program, value),
            lambda value: value,
            state,
        )
    return _verify_candidate_with_state(
        program, frame_id, identity_assignment, state
    ) & _knowledge_query_answers_hold(program, state)
