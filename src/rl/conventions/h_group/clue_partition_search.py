# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Try hand restrictions that may give a clue different meanings.

Find unresolved card-identity tests, then suspend at each complete restriction
until the selected scheduler supplies its clue meaning. Check card-copy
feasibility and clue meaning before keeping each result. The search returns a
plan without changing state. Shapes use B games, V original variants, P
observers, H hand slots, Q identity tests, and stack depth D=Q*H+1; a game can
keep at most MAX_OBSERVER_VARIANTS children.
"""

from __future__ import annotations

import functools
from typing import NamedTuple

import jax
import jax.numpy as jnp

from rl.conventions.h_group import copy_grounding
from rl.conventions.h_group import hsm_types
from rl.conventions.h_group import observer_state
from rl.conventions.h_group import query_frames
from rl.conventions.h_group import semantic_queries


class _GuardStack(NamedTuple):
    """Store the hand restrictions waiting to be checked.

    Keep a stack for each game and outer observer, with each pending
    restriction's next identity test. Use parents to identify the original
    variant being searched. Move to that observer's next selected parent once
    its current stack is empty.

    Attributes:
        guards: Pending identity restrictions [B, P, D, H].
        next_predicate: Int [B, P, D] first eligible flattened predicate/slot
            index for each pending guard; Q * H means no predicates remain.
        size: Int [B, P] number of pending stack entries.
        parents: Int [B, P] original parent indices; V marks no remaining
            parent.
    """

    guards: jax.Array
    next_predicate: jax.Array
    size: jax.Array
    parents: jax.Array


class SearchInputs(NamedTuple):
    """Keep immutable parent facts used by existing physical-search helpers.

    Attributes:
        state: Original pre-allocation convention state.
        views: Exact original views and physical matching witnesses.
        identities: Packed identity questions indexed by original parent.
        eligible: Original parent, question, and hand-slot eligibility.
    """

    state: object
    views: object
    identities: object
    eligible: object


class SearchState(NamedTuple):
    """Keep traversal progress without retaining a semantic evaluator.

    Attributes:
        stack: Existing per-game and per-observer pending guard stacks.
        plan: Existing accepted-child plan and sticky capacity failures.
        selected: Parents enabled after initial shared-capacity failures.
        changed: Whether each game originally requested guard refinement.
    """

    stack: object
    plan: object
    selected: object
    changed: object


class GuardRequest(NamedTuple):
    """Describe pending terminal guards and the exact suspended visit.

    Attributes:
        parents: Original parent row for each game and observer column.
        guards: Current top-of-stack restrictions for those parents.
        selected: Live terminal columns requiring a semantic proof.
        ready: Scalar readiness across every game and observer column.
        predicate: Next unresolved question, retained for physical branching.
        live: Columns with a pending stack entry at suspension.
    """

    parents: object
    guards: object
    selected: object
    ready: object
    predicate: object
    live: object


def _inherit(values: jax.Array, origins: jax.Array) -> jax.Array:
    """Read the original parent values for each requested search row.

    Use origins to select the parent axis separately in each game. Clip the
    parent indices before reading so placeholder indices remain safe; callers
    decide which returned rows are active.

    Args:
        values: Array [B, V, ...] of original per-variant values.
        origins: Int parent indices [B, P]; inactive entries may use sentinel V.

    Returns:
        Values [B, P, ...] from clipped parent indices. Callers must separately
        mask inactive origins because sentinel entries receive a real row.
    """
    # Read original rows first, then mask sentinels at their consuming operation.
    return values[
        jnp.arange(origins.shape[0])[:, None],
        jnp.clip(origins, 0, values.shape[1] - 1),
    ]


def _split_identity_guard(
    guards: jax.Array, slot: jax.Array, identity_bits: jax.Array
) -> jax.Array:
    """Split one hand slot into matching and nonmatching identities.

    Keep the supplied identity bits at the selected slot in one child and remove
    them in the other. Leave every other hand slot unchanged and stack the
    matching child before the nonmatching child.

    Args:
        guards: Packed observer-hand masks [..., H].
        slot: Int hand-slot indices broadcastable to the leading guard axes.
        identity_bits: Packed identity predicates broadcastable to those axes.

    Returns:
        Masks [..., 2, H]. Child 0 intersects the selected slot with
        identity_bits; child 1 intersects it with the complementary identity
        set. Other hand slots retain their restrictions. Physical feasibility is
        not checked.
    """
    # Separate the tested identity from its complement without adding identities.
    selected = jnp.arange(guards.shape[-1]) == jnp.asarray(slot)[..., None]
    matching = guards & jnp.where(
        selected, identity_bits[..., None], hsm_types.FULL_IDENTITY_MASK
    )
    remaining = guards & jnp.where(
        selected,
        hsm_types.FULL_IDENTITY_MASK ^ identity_bits[..., None],
        hsm_types.FULL_IDENTITY_MASK,
    )
    return jnp.stack((matching, remaining), axis=-2)


def _feasible_children(
    views: hsm_types.SafeProjection,
    origins: jax.Array,
    guards: jax.Array,
    selected: jax.Array,
) -> hsm_types.ClueMeaningValidity:
    """Check whether each proposed child still allows a card assignment.

    Read the saved observer assignment for each parent and apply the child's
    restrictions to its hand slots. Repeat the original copy counts and promise
    rules for both children, then try to repair each selected assignment and
    return its feasibility.

    Args:
        views: Safe original projections with leading axes [B, V].
        origins: Int original parent indices [B, P], one per outer observer.
        guards: Packed child restrictions [B, P, 2, H].
        selected: Boolean [B, P] active parent branches; sentinel parents must
            be unselected.

    Returns:
        ClueMeaningValidity with [B, P, 2] exact feasibility and proof-overflow
        flags. Inactive branches are false. Original witnesses and persistent
        state remain unchanged.
    """
    grounding = jax.tree.map(
        functools.partial(_inherit, origins=origins),
        views.grounding.replace(owners=None, program=None),
    )
    domains = grounding.observer_domains
    restriction = jnp.pad(
        guards,
        ((0, 0), (0, 0), (0, 0), (0, domains.shape[-1] - guards.shape[-1])),
        constant_values=hsm_types.FULL_IDENTITY_MASK,
    )

    def expand(value: jax.Array) -> jax.Array:
        """Repeat a parent assignment field for its proposed children.

        Add the child axis used by the enclosing restriction array. Repeat the
        parent's values over that axis so each child is checked against the same
        original assignment and copy limits.

        Args:
            value: Parent witness array [B, P, ...].

        Returns:
            Array [B, P, 2, ...] repeating each parent witness on the child
            axis.
        """
        # Repeat the original witness for each physical branch being checked.
        return jnp.broadcast_to(
            value[:, :, None], restriction.shape[:-1] + value.shape[2:]
        )

    query = query_frames.expand_query(
        query_frames.saved_query(
            grounding, "observer", _inherit(views.outer_observer, origins)
        ), restriction.shape[:-1],
    )
    query = query._replace(
        domains=query.domains & restriction,
        feasible=query.feasible & selected[..., None],
    )
    repaired = copy_grounding.repair_grounding(
        query.domains, query.valid, query.capacities, query.feasible, query.matching,
        promised=expand(grounding.observer_promised),
        promise_capacities=expand(grounding.observer_promise_capacities),
        promise_minimums=expand(grounding.observer_promise_minimums),
        publicly_useful_bits=query_frames.publicly_useful_bits(
            views.grounding.program, query.coordinates
        ),
        self_hand_size=guards.shape[-1],
    )
    # Every retained relationship must also fit the new observer-hand guard.
    feasible, overflow = semantic_queries.repair_queries(
        views.grounding.program, query, repaired, feasibility_only=True
    )
    return hsm_types.ClueMeaningValidity(feasible, overflow)


def _ambiguous_predicates(
    domains: jax.Array, identities: jax.Array, eligible: jax.Array
) -> jax.Array:
    """Find identity tests that can still be true or false for a slot.

    Compare each eligible slot's possibilities with the identity mask being
    tested. Keep a test only when the slot contains both a matching identity and
    an identity outside that mask.

    Args:
        domains: Packed observer-card domains [..., H].
        identities: Packed predicates [..., Q] sharing the leading domain axes.
        eligible: Boolean [..., Q, H] slots eligible for each predicate.

    Returns:
        Boolean [..., Q, H] tests having both matching and nonmatching
        identities in the slot's domain. This checks local support, not joint
        feasibility.
    """
    # Search only questions with both matching and nonmatching support.
    support = domains[..., None, :]
    identity = identities[..., None]
    return eligible & ((support & identity) != 0) & ((support & ~identity) != 0)


def deduplicate_identity_predicates(identities, eligible):
    """Combine repeated singleton questions without losing eligible hand slots.

    Args:
        identities: Singleton identity masks [..., Q], with zero for absent tests.
        eligible: Slots relevant to each identity question [..., Q, H].

    Returns:
        At most 25 singleton predicates and their combined slot eligibility,
        ordered by each identity's first eligible appearance.
    """
    # The same identity asks one question, even when several clue reasons need it.
    slot_bits = jnp.bitwise_or.reduce(
        jnp.where(eligible, identities[..., None], jnp.uint32(0)), axis=-2
    )
    questions = identities.shape[-1]
    masks = identities.reshape(-1, questions)
    active = (masks != 0) & jnp.any(eligible, axis=-1).reshape(masks.shape)
    positions = jnp.broadcast_to(jnp.arange(questions), masks.shape)
    # Leading zeros locate each singleton's identity without a question-by-identity
    # comparison table. Missing questions drop outside the 25-identity bank.
    identity = jnp.where(active, 31 - jax.lax.clz(masks).astype(jnp.int32), 25)
    first = jnp.full((masks.shape[0], 25), questions, dtype=jnp.int32)
    first = first.at[jnp.arange(masks.shape[0])[:, None], identity].min(
        positions, mode="drop"
    )
    order = jnp.argsort(first, axis=-1, stable=True)
    present = jnp.take_along_axis(first, order, axis=-1) < questions
    unique = jnp.where(present, hsm_types.IDENTITY_BITS[order], jnp.uint32(0))
    unique = unique.reshape(identities.shape[:-1] + (25,))
    slots = (slot_bits[..., None, :] & unique[..., None]) != 0
    return unique, slots


def _initial_plan(
    state: hsm_types.HSMState,
    projection: hsm_types.CluePromiseProjection,
    selected: jax.Array,
) -> observer_state.ChildPlan:
    """Keep unchanged parents while making room to search selected ones.

    Read the existing projected meaning groups and intersect their restrictions
    with each parent's guard. For a parent without a meaning, keep its original
    guard instead. Retain only live unselected parents in the starting plan and
    check their total against the child limit.

    Args:
        state: Original HSMState with guards [B, MAX_OBSERVER_VARIANTS, H].
        projection: Proven focus-group guards and validity with B * V rows.
        selected: Boolean [B, V] parents to search instead of reserving here.

    Returns:
        A child plan retaining live, unselected parents' focus groups. Parents
        with no valid focus group retain their original guard in child 0.
        Capacity failure is flagged only in games that request refinement.
    """
    # Reserve unchanged meanings before counting children against shared capacity.
    batch_size, variants = selected.shape
    hand_size = state.hand_card_ids.shape[-1]
    groups = projection.valid.shape[-1]
    valid = projection.valid.reshape(batch_size, variants, groups)
    guards = projection.guards.reshape(batch_size, variants, groups, hand_size)
    original = state.variant_guard_masks[:, :variants]
    guards &= original[:, :, None]
    has_meaning = jnp.any(valid, axis=-1)
    guards = guards.at[:, :, 0].set(
        jnp.where(has_meaning[..., None], guards[:, :, 0], original)
    )
    valid = valid.at[:, :, 0].set(valid[:, :, 0] | ~has_meaning)
    live = state.variant_outer[:, :variants] >= 0
    valid &= (live & ~selected)[..., None]
    parents = jnp.broadcast_to(jnp.arange(variants)[None, :, None], valid.shape)
    plan = observer_state.compact_child_plan(
        parents.reshape(batch_size, -1), guards.reshape(batch_size, -1, hand_size),
        valid.reshape(batch_size, -1), jnp.zeros(batch_size, dtype=jnp.bool_),
    )
    return plan._replace(overflow=plan.overflow & jnp.any(selected, axis=1))


def _next_parents(
    inputs: SearchInputs, selected: jax.Array, parents: jax.Array
) -> jax.Array:
    """Find the next selected parent for each outer observer.

    Consider selected variant indices after each observer's current parent. Keep
    only variants owned by that observer and return the lowest remaining index,
    or the variant count when no selected parent remains.

    Args:
        inputs: Original state containing each variant's outer observer.
        selected: Boolean [B, V] searchable original parents.
        parents: Int [B, P] last visited parent indices; -1 starts a traversal.

    Returns:
        Int [B, P] smallest selected parent greater than the current index and
        owned by that column's observer, or sentinel V when none remains.
    """
    # Continue with the next selected original row for each observer.
    variants = jnp.arange(selected.shape[1], dtype=jnp.int32)
    outer = jnp.arange(parents.shape[1], dtype=jnp.int32)
    eligible = selected[:, None] & (variants > parents[..., None])
    eligible &= (
        inputs.state.variant_outer[:, None, : selected.shape[1]] == outer[None, :, None]
    )
    return jnp.min(jnp.where(eligible, variants, selected.shape[1]), axis=-1)


def _initial_stack(inputs: SearchInputs, selected: jax.Array) -> _GuardStack:
    """Start one search stack for each game and outer observer.

    Find each observer's first selected parent and put its original hand guard
    in the first stack slot. Start its next-test index at zero and mark the
    stack empty when that observer has no selected parent.

    Args:
        inputs: Original guards and predicate geometry.
        selected: Boolean [B, V] original parents enabled for traversal.

    Returns:
        A stack with depth Q * H + 1, one original guard per active outer, and
        zero pending entries where no selected parent exists.
    """
    # Open one stack per observer at that observer's first selected parent.
    batch_size, _, predicates, hand_size = inputs.eligible.shape
    owners = inputs.state.hand_card_ids.shape[1]
    parents = _next_parents(
        inputs, selected, jnp.full((batch_size, owners), -1, dtype=jnp.int32)
    )
    depth = predicates * hand_size + 1
    guards = jnp.zeros((batch_size, owners, depth, hand_size), dtype=jnp.uint32)
    guards = guards.at[:, :, 0].set(_inherit(inputs.state.variant_guard_masks, parents))
    return _GuardStack(
        guards,
        jnp.zeros((batch_size, owners, depth), dtype=jnp.int32),
        (parents < selected.shape[1]).astype(jnp.int32),
        parents,
    )


def _next_predicate(
    inputs: SearchInputs,
    parents: jax.Array,
    guards: jax.Array,
    start: jax.Array,
) -> jax.Array:
    """Find the next unresolved identity test for the current guard.

    Intersect the parent's card possibilities with the current hand restriction
    and identify tests with both matching and nonmatching possibilities. Flatten
    the identity-test and slot axes, skip earlier positions, and return the
    first remaining test.

    Args:
        inputs: Original domains and eligible predicates.
        parents: Int [B, P] original parent indices for the current guards.
        guards: Packed observer restrictions [B, P, H].
        start: Int [B, P] first flattened predicate/slot index still eligible.

    Returns:
        Int [B, P] first ambiguous index at or after start, or Q * H if none
        remains. Divide by H for the predicate and take modulo H for the slot.
    """
    # Skip questions already settled by the current hand restriction.
    domains = _inherit(inputs.views.grounding.observer_domains, parents)
    ambiguous = _ambiguous_predicates(
        domains[..., : guards.shape[-1]] & guards,
        _inherit(inputs.identities, parents),
        _inherit(inputs.eligible, parents),
    ).reshape(guards.shape[:2] + (-1,))
    positions = jnp.arange(ambiguous.shape[-1], dtype=jnp.int32)
    eligible = ambiguous & (positions >= start[..., None])
    return jnp.min(jnp.where(eligible, positions, ambiguous.shape[-1]), axis=-1)


def _append_leaves(
    plan: observer_state.ChildPlan, parents: jax.Array, guards: jax.Array,
    accepted: jax.Array,
) -> observer_state.ChildPlan:
    """Append accepted hand restrictions to the shared compact child bank.

    Count the entries already used across the game. Append accepted results in
    observer order while space remains, retaining each original parent. Record
    overflow if all accepted results cannot fit, so the caller can reject the
    game's incomplete plan.

    Args:
        plan: Existing reservations and accepted children.
        parents: Int [B, P] original parents; accepted columns must name
            distinct valid parents within each game.
        guards: Packed terminal restrictions [B, P, H] to append.
        accepted: Boolean [B, P] leaves accepted by semantic validation.

    Returns:
        An updated plan with fitting leaves appended in outer-column order.
        Overflow becomes true when all requested leaves cannot fit; any partial
        scratch additions in such a plan must not be committed to state.
    """
    # One bank holds every accepted leaf, retaining its original parent index.
    batch = jnp.arange(parents.shape[0])[:, None]
    count = jnp.sum(plan.parents >= 0, axis=1)
    remaining = hsm_types.MAX_OBSERVER_VARIANTS - count
    rank = jnp.cumsum(accepted.astype(jnp.int32), axis=1)
    append = accepted & (rank <= remaining[:, None]) & ~plan.overflow[:, None]
    destinations = jnp.where(append, count[:, None] + rank - 1, plan.parents.shape[1])
    planned = plan.guards.at[batch, destinations].set(guards, mode="drop")
    origins = plan.parents.at[batch, destinations].set(
        parents.astype(jnp.int8), mode="drop"
    )
    overflow = plan.overflow | (jnp.sum(accepted, axis=1) > remaining)
    return observer_state.ChildPlan(origins, planned, overflow)


def _push_children(
    stack: _GuardStack,
    children: jax.Array,
    valid: jax.Array,
    predicate: jax.Array,
) -> _GuardStack:
    """Put feasible children on the observer search stacks.

    Push the nonmatching child first and the matching child second so the
    matching choice is visited next. For each valid child, save its guard and
    the next test index, then increase that observer's stack size.

    Args:
        stack: Stack after removal of the branched parent guard, with room for
            its feasible children.
        children: Packed masks [B, P, 2, H], matching child first.
        valid: Boolean [B, P, 2] physically feasible and enabled branches.
        predicate: Int [B, P] flattened predicate/slot indices just resolved.

    Returns:
        A stack containing nonmatching then matching children, so matching is
        popped first. Each child's next predicate starts after the resolved one.
    """
    # Keep feasible branches in deterministic order on the bounded stack.
    batch = jnp.arange(children.shape[0])[:, None]
    outer = jnp.arange(children.shape[1])[None]
    for child in (1, 0):
        slot = jnp.minimum(stack.size, stack.guards.shape[2] - 1)
        guards = stack.guards.at[batch, outer, slot].set(
            jnp.where(
                valid[..., child, None],
                children[..., child, :],
                stack.guards[batch, outer, slot],
            )
        )
        cursor = stack.next_predicate.at[batch, outer, slot].set(
            jnp.where(
                valid[..., child],
                predicate + 1,
                stack.next_predicate[batch, outer, slot],
            )
        )
        stack = _GuardStack(
            guards, cursor, stack.size + valid[..., child], stack.parents
        )
    return stack


def _branch_guard(
    inputs: SearchInputs,
    stack: _GuardStack,
    guards: jax.Array,
    predicate: jax.Array,
    selected: jax.Array,
) -> tuple[_GuardStack, jax.Array]:
    """Split the current guard at the selected identity test.

    Translate the flattened test index into an identity mask and hand slot.
    Build matching and nonmatching child guards, check each against the original
    card assignment, and push the feasible children onto their observer stacks.

    Args:
        inputs: Original identity predicates and matching witnesses.
        stack: Current stack after the parent guards have been popped.
        guards: Packed popped observer restrictions [B, P, H].
        predicate: Int [B, P] unresolved predicate/slot indices.
        selected: Boolean [B, P] branches to evaluate; selected indices must
            refer to unresolved predicates and live parents.

    Returns:
        The stack with feasible children, plus incomplete-proof flags per game.
    """
    # Test both physical restrictions before placing them on the pending stack.
    hand_size = guards.shape[-1]
    identity_slot = jnp.minimum(predicate // hand_size, inputs.identities.shape[-1] - 1)
    identity = jnp.take_along_axis(
        _inherit(inputs.identities, stack.parents),
        identity_slot[..., None],
        axis=-1,
    )[..., 0]
    children = _split_identity_guard(guards, predicate % hand_size, identity)
    checked = _feasible_children(inputs.views, stack.parents, children, selected)
    failed = jnp.any(checked.capacity_overflow, axis=(1, 2))
    valid = checked.valid & ~failed[:, None, None]
    return _push_children(stack, children, valid, predicate), failed


def _advance_parents(
    stack: _GuardStack,
    plan: observer_state.ChildPlan,
    inputs: SearchInputs,
    selected: jax.Array,
) -> tuple[_GuardStack, observer_state.ChildPlan]:
    """Start the next parent after an observer finishes its current search.

    Keep the original hand guard as a literal-only result when a finished parent
    has no accepted child. Move that observer to its next selected parent and
    start a new stack entry. Empty the stacks for games whose plan overflowed.

    Args:
        stack: Current per-outer traversal stacks and original parent indices.
        plan: Accepted leaves and accumulated capacity failures.
        inputs: Original state and guards used for fallback and new parents.
        selected: Boolean [B, V] original parents eligible for this search.

    Returns:
        A tuple of the updated stack and plan. A finished parent with no
        accepted meaning retains its original literal guard. Overflow stops
        every stack in that game; otherwise empty stacks advance in original
        parent order.
    """
    # Close exhausted parents before opening the next original alternatives.
    finished = (stack.size == 0) & (stack.parents < selected.shape[1])
    finished &= ~plan.overflow[:, None]
    literal_only = finished & ~jnp.any(
        plan.parents[:, None, :] == stack.parents[..., None], axis=-1
    )
    plan = _append_leaves(
        plan,
        stack.parents,
        _inherit(inputs.state.variant_guard_masks, stack.parents),
        literal_only,
    )
    parents = jnp.where(
        finished, _next_parents(inputs, selected, stack.parents), stack.parents
    )
    started = finished & (parents < selected.shape[1]) & ~plan.overflow[:, None]
    guards = stack.guards.at[:, :, 0].set(
        jnp.where(
            started[..., None],
            _inherit(inputs.state.variant_guard_masks, parents),
            stack.guards[:, :, 0],
        )
    )
    cursor = stack.next_predicate.at[:, :, 0].set(
        jnp.where(started, 0, stack.next_predicate[:, :, 0])
    )
    size = jnp.where(plan.overflow[:, None], 0, stack.size + started)
    return _GuardStack(guards, cursor, size, parents), plan


def guard_refinement_parents(
    state: hsm_types.HSMState,
    views: hsm_types.SafeProjection,
    identities: jax.Array,
    eligible: jax.Array,
    enabled: jax.Array,
) -> jax.Array:
    """Find enabled parents with an unresolved card-identity test.

    Intersect each observer's current possibilities with its stored hand guard.
    Select enabled parents with any eligible test that has both matching and
    nonmatching identities, excluding games already marked with capacity
    overflow.

    Args:
        state: Original HSMState for B games, including sticky overflow flags.
        views: Safe projections with leading axes [B, V] and grounded domains.
        identities: Packed identity tests [B, V, Q].
        eligible: Boolean [B, V, Q, H] slots where each test may affect meaning.
        enabled: Boolean [B, V] active parents allowed to refine.

    Returns:
        Boolean [B, V] parents with an ambiguous eligible slot after applying
        their original guard. Games with prior capacity overflow are excluded.
    """
    # Select only enabled observers with an unresolved identity question.
    domains = views.grounding.observer_domains[..., : state.hand_card_ids.shape[-1]]
    domains &= state.variant_guard_masks[:, : domains.shape[1]]
    ambiguous = _ambiguous_predicates(domains, identities, eligible)
    selected = enabled & jnp.any(ambiguous, axis=(-2, -1))
    return selected & ~state.capacity_overflow[:, None]


def initialize_search(state, views, identities, eligible, enabled, projection):
    """Reserve unchanged children and prepare exactly the existing search.

    Args:
        state: Original state before any child allocation.
        views: Original solved observer views.
        identities: Parent-indexed packed identity questions.
        eligible: Parent-indexed question and slot eligibility.
        enabled: Parents allowed to refine in this planning pass.
        projection: Original supported clue groups and literal restrictions.

    Returns:
        Immutable inputs and resumable search state.
    """
    # Reserve unchanged children before opening the first parent stack.
    selected = guard_refinement_parents(state, views, identities, eligible, enabled)
    plan = _initial_plan(state, projection, selected)
    inputs = SearchInputs(state, views, identities, eligible)
    searching = selected & ~plan.overflow[:, None]
    stack = _initial_stack(inputs, searching)
    return inputs, SearchState(stack, plan, searching, jnp.any(selected, axis=1))


def _observe_visit(inputs, search):
    """Read the next guard without consuming a pending semantic request.

    Args:
        inputs: Immutable physical-search inputs.
        search: Current stack, retained children, and selected parents.

    Returns:
        The exact request and physical-branch facts for this visit.
    """
    # Read the top guard and leave terminal work on its stack until answered.
    stack = search.stack
    batch = jnp.arange(stack.size.shape[0])[:, None]
    outer = jnp.arange(stack.size.shape[1])[None]
    slot = jnp.maximum(stack.size - 1, 0)
    guards = stack.guards[batch, outer, slot]
    predicate = _next_predicate(
        inputs, stack.parents, guards, stack.next_predicate[batch, outer, slot]
    )
    live = stack.size > 0
    limit = inputs.eligible.shape[-2] * inputs.eligible.shape[-1]
    terminal = live & (predicate == limit)
    # Readiness is intentionally global, preserving the existing batch order.
    ready = jnp.all(~live | terminal) & jnp.any(terminal)
    return GuardRequest(stack.parents, guards, terminal, ready, predicate, live)


def _finish_visit(inputs, search, request, meaning=None):
    """Advance a physical visit or accept an already terminal semantic request.

    Args:
        inputs: Immutable physical-search inputs.
        search: Unconsumed traversal state for this request.
        request: Non-ready physical visit, or a globally ready terminal request.
        meaning: Exact terminal validity and proof overflow [B, P], or None
            when the caller's loop condition guarantees physical progression.

    Returns:
        Search state after acceptance, branching, and parent advancement.
    """
    # The caller establishes readiness, so each path compiles only possible work.
    stack, plan = search.stack, search.plan
    if meaning is None:
        consumed = request.live & ~request.selected
        stack = stack._replace(size=stack.size - consumed.astype(jnp.int32))
        branch = consumed & ~plan.overflow[:, None]
        stack, failed = jax.lax.cond(
            jnp.any(branch),
            lambda current: _branch_guard(
                inputs, current, request.guards, request.predicate, branch
            ),
            lambda current: (current, jnp.zeros_like(plan.overflow)),
            stack,
        )
        plan = plan._replace(overflow=plan.overflow | failed)
    else:
        # Globally ready means every live column is terminal: no branch exists.
        stack = stack._replace(size=stack.size - request.live.astype(jnp.int32))
        plan = plan._replace(
            overflow=plan.overflow
            | jnp.any(request.selected & meaning.capacity_overflow, axis=-1)
        )
        plan = _append_leaves(
            plan, request.parents, request.guards, request.selected & meaning.valid
        )
    stack, plan = _advance_parents(stack, plan, inputs, search.selected)
    return search._replace(stack=stack, plan=plan)


def next_request(inputs, search):
    """Run physical visits until a semantic proof is needed or search ends.

    Args:
        inputs: Immutable original-bank physical-search inputs.
        search: Current traversal, either initialized or just resumed.

    Returns:
        Search state and request. A true request.ready requires evaluation;
        false means traversal is exhausted. No terminal is consumed here.
    """
    # Suspended terminals remain on the stack until resume_search accepts them.
    request = _observe_visit(inputs, search)

    def advance(carry):
        """Visit a physical branch without inventing semantic acceptance.

        Args:
            carry: Current physical-search progress and its pending observation.

        Returns:
            Updated search progress and the next observation.
        """
        current, pending = carry
        # This branch runs only when no semantic request is ready.
        current = _finish_visit(inputs, current, pending)
        return current, _observe_visit(inputs, current)

    return jax.lax.while_loop(
        lambda carry: jnp.any(carry[0].stack.size > 0) & ~carry[1].ready,
        advance,
        (search, request),
    )


def resume_search(inputs, search, request, meaning):
    """Apply exact semantic evidence and resume the suspended terminal visit.

    Args:
        inputs: Immutable original-bank physical-search inputs.
        search: Unchanged search returned with the pending request.
        request: Matching ready request returned by next_request.
        meaning: Exact selected-parent validity and overflow [B, P].

    Returns:
        Traversal ready for next_request. Exhausted requests are harmless.
    """
    # Never advance an exhausted request or evaluate a terminal a second time.
    return jax.lax.cond(
        request.ready,
        lambda current: _finish_visit(inputs, current, request, meaning),
        lambda current: current,
        search,
    )


def condition_request(inputs, request):
    """Restrict every same-observer alternative in the original parent bank.

    Args:
        inputs: Immutable original-bank physical-search inputs.
        request: Ready terminal restrictions for distinct observer columns.

    Returns:
        Scratch state retaining every original same-observer alternative.
    """
    # The proof must retain all same-observer alternatives, not just each parent.
    state = inputs.state
    batch = jnp.arange(state.variant_outer.shape[0])[:, None]
    parents = jnp.clip(request.parents, 0, state.variant_outer.shape[1] - 1)
    outer = state.variant_outer[batch, parents]
    same_outer = state.variant_outer[:, :, None] == outer[:, None]
    applies = same_outer & request.selected[:, None] & (outer[:, None] >= 0)
    restrictions = jnp.bitwise_and.reduce(
        jnp.where(
            applies[..., None], request.guards[:, None], hsm_types.FULL_IDENTITY_MASK
        ),
        axis=2,
    )
    return state.replace(
        variant_guard_masks=(
            state.variant_guard_masks & restrictions.astype(jnp.uint32)
        )
    )


def select_request_meaning(request, meaning):
    """Select requested original parents from a complete scratch-state proof.

    Args:
        request: Pending parents and terminal selection [B, P].
        meaning: Exact complete-bank validity and proof overflow [B, V].

    Returns:
        Validity and overflow [B, P], false for unselected columns.
    """
    # Sentinel parents are clipped before gathering and then masked away.
    batch = jnp.arange(meaning.valid.shape[0])[:, None]
    parents = jnp.clip(request.parents, 0, meaning.valid.shape[1] - 1)
    return jax.tree.map(lambda value: value[batch, parents] & request.selected, meaning)


def result(search):
    """Return the complete retained-child plan after traversal finishes.

    Args:
        search: Exhausted traversal with complete child plans and failures.

    Returns:
        The compact child plan and original requested-refinement flags.
    """
    # Preserve the original requested-change flag even if capacity stopped search.
    return search.plan, search.changed
