# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Try hand restrictions that may give a clue different meanings.

Use guard_refinement_parents to find unresolved card-identity tests, then
plan_guard_children to try the matching and nonmatching choices. Check card-copy
feasibility and clue meaning before keeping each result. The search returns a
plan without changing state. Shapes use B games, V original variants, P
observers, H hand slots, Q identity tests, and stack depth D=Q*H+1; a game can
keep at most MAX_OBSERVER_VARIANTS children.
"""

from __future__ import annotations

from collections.abc import Callable
import functools
from typing import NamedTuple

import jax
import jax.numpy as jnp

from obl.obl_train.conventions.h_group import copy_grounding
from obl.obl_train.conventions.h_group import hsm_types


class _GuardPlan(NamedTuple):
    """Store accepted hand restrictions and child-capacity failures.

    Keep each parent's planned children, including meanings saved without
    further searching. Count all observers against the same per-game child
    limit. Record overflow when accepted results exceed that limit so callers
    can avoid saving an incomplete plan.

    Attributes:
        guards: Identity restrictions [B, V, MAX_OBSERVER_VARIANTS, H] grouped
            by original parent and planned child.
        valid: Boolean [B, V, MAX_OBSERVER_VARIANTS] retained child entries.
        overflow: Sticky boolean [B] indicating that retained children exceed
            the game's shared variant capacity; such plans must not be
            committed.
    """

    guards: jax.Array
    valid: jax.Array
    overflow: jax.Array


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


class _SearchInputs(NamedTuple):
    """Store the original cards, identity tests, and meaning checker.

    Read card assignments from the original state and views throughout the
    search. Use identities and eligible to choose card tests, and call
    evaluate_meaning to check whether a fully tested hand restriction gives an
    accepted clue meaning.

    Attributes:
        state: Original HSMState for B games throughout the traversal.
        views: Safe original projections with leading axes [B, V].
        identities: Packed identity predicates [B, V, Q].
        eligible: Boolean [B, V, Q, H] slots eligible for each predicate.
        evaluate_meaning: Callable(state, parents, guards, selected) -> bool[B,
            P]. Parents and selected have shape [B, P], guards [B, P, H].
            Selected columns name distinct outers while all original
            alternatives remain available in state.
    """

    state: hsm_types.HSMState
    views: hsm_types.SafeProjection
    identities: jax.Array
    eligible: jax.Array
    evaluate_meaning: Callable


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
) -> jax.Array:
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
        Boolean [B, P, 2] exact assignment feasibility, including inherited
        promises and copy capacities. Inactive branches are false. Original
        witnesses and persistent state remain unchanged.
    """
    grounding = jax.tree.map(
        functools.partial(_inherit, origins=origins),
        views.grounding.replace(owners=None),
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
        return jnp.broadcast_to(
            value[:, :, None], restriction.shape[:-1] + value.shape[2:]
        )

    repaired = copy_grounding.repair_grounding(
        expand(domains) & restriction,
        expand(grounding.observer_valid),
        expand(grounding.observer_capacities),
        expand(grounding.observer_feasible) & selected[..., None],
        expand(grounding.observer_matching),
        max_repairs=domains.shape[-1],
        promised=expand(grounding.observer_promised),
        promise_capacities=expand(grounding.observer_promise_capacities),
        promise_minimums=expand(grounding.observer_promise_minimums),
    )
    return repaired.feasible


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
    support = domains[..., None, :]
    identity = identities[..., None]
    return eligible & ((support & identity) != 0) & ((support & ~identity) != 0)


def _initial_plan(
    state: hsm_types.HSMState,
    projection: hsm_types.CluePromiseProjection,
    selected: jax.Array,
) -> _GuardPlan:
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
    padding = hsm_types.MAX_OBSERVER_VARIANTS - groups
    guards = jnp.pad(guards, ((0, 0), (0, 0), (0, padding), (0, 0)))
    valid = jnp.pad(valid, ((0, 0), (0, 0), (0, padding)))
    overflow = jnp.any(selected, axis=1) & (
        jnp.sum(valid, axis=(1, 2)) > hsm_types.MAX_OBSERVER_VARIANTS
    )
    return _GuardPlan(guards, valid, overflow)


def _next_parents(
    inputs: _SearchInputs, selected: jax.Array, parents: jax.Array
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
    variants = jnp.arange(selected.shape[1], dtype=jnp.int32)
    outer = jnp.arange(parents.shape[1], dtype=jnp.int32)
    eligible = selected[:, None] & (variants > parents[..., None])
    eligible &= (
        inputs.state.variant_outer[:, None, : selected.shape[1]]
        == outer[None, :, None]
    )
    return jnp.min(jnp.where(eligible, variants, selected.shape[1]), axis=-1)


def _initial_stack(inputs: _SearchInputs, selected: jax.Array) -> _GuardStack:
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
    batch_size, _, predicates, hand_size = inputs.eligible.shape
    owners = inputs.state.hand_card_ids.shape[1]
    parents = _next_parents(
        inputs, selected, jnp.full((batch_size, owners), -1, dtype=jnp.int32)
    )
    depth = predicates * hand_size + 1
    guards = jnp.zeros((batch_size, owners, depth, hand_size), dtype=jnp.uint32)
    guards = guards.at[:, :, 0].set(
        _inherit(inputs.state.variant_guard_masks, parents)
    )
    return _GuardStack(
        guards,
        jnp.zeros((batch_size, owners, depth), dtype=jnp.int32),
        (parents < selected.shape[1]).astype(jnp.int32),
        parents,
    )


def _next_predicate(
    inputs: _SearchInputs,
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
    plan: _GuardPlan, parents: jax.Array, guards: jax.Array, accepted: jax.Array
) -> _GuardPlan:
    """Add accepted hand restrictions to their parents' child lists.

    Count the entries already used by each parent and the space left in the
    game. Append accepted results in observer order while space remains. Record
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
    batch = jnp.arange(parents.shape[0])[:, None]
    safe_parents = jnp.clip(parents, 0, plan.valid.shape[1] - 1)
    count = jnp.sum(plan.valid[batch, safe_parents], axis=-1)
    remaining = hsm_types.MAX_OBSERVER_VARIANTS - jnp.sum(
        plan.valid, axis=(1, 2)
    )
    rank = jnp.cumsum(accepted.astype(jnp.int32), axis=1)
    append = accepted & (rank <= remaining[:, None]) & ~plan.overflow[:, None]
    # Active parents are distinct. Dropped indices prevent inactive seats from
    # overwriting an active parent's leaf through a clipped sentinel index.
    destinations = jnp.where(append, parents, plan.valid.shape[1])
    slot = jnp.minimum(count, hsm_types.MAX_OBSERVER_VARIANTS - 1)
    planned = plan.guards.at[batch, destinations, slot].set(guards, mode="drop")
    valid = plan.valid.at[batch, destinations, slot].set(True, mode="drop")
    overflow = plan.overflow | (jnp.sum(accepted, axis=1) > remaining)
    return _GuardPlan(planned, valid, overflow)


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
    inputs: _SearchInputs,
    stack: _GuardStack,
    guards: jax.Array,
    predicate: jax.Array,
    selected: jax.Array,
) -> _GuardStack:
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
        The stack with physically feasible matching and nonmatching children
        pushed for each selected parent.
    """
    hand_size = guards.shape[-1]
    identity_slot = jnp.minimum(
        predicate // hand_size, inputs.identities.shape[-1] - 1
    )
    identity = jnp.take_along_axis(
        _inherit(inputs.identities, stack.parents),
        identity_slot[..., None],
        axis=-1,
    )[..., 0]
    children = _split_identity_guard(guards, predicate % hand_size, identity)
    valid = _feasible_children(inputs.views, stack.parents, children, selected)
    return _push_children(stack, children, valid, predicate)


def _advance_parents(
    stack: _GuardStack,
    plan: _GuardPlan,
    inputs: _SearchInputs,
    selected: jax.Array,
) -> tuple[_GuardStack, _GuardPlan]:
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
    finished = (stack.size == 0) & (stack.parents < selected.shape[1])
    finished &= ~plan.overflow[:, None]
    literal_only = finished & ~jnp.any(
        _inherit(plan.valid, stack.parents), axis=-1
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


def _visit_guard(
    carry: tuple[_GuardStack, _GuardPlan],
    *,
    inputs: _SearchInputs,
    selected: jax.Array,
) -> tuple[_GuardStack, _GuardPlan]:
    """Check the next pending hand restriction for every observer.

    Read each stack's top guard and find its next unresolved test. Split guards
    that still need a test. Once every live observer is at a finished guard,
    check their clue meanings together and save accepted results, then move on
    to any next parents.

    Args:
        carry: Tuple of the current traversal stack and accepted-child plan.
        inputs: Immutable original witnesses and semantic-validation callback.
        selected: Boolean [B, V] original parents enabled for traversal.

    Returns:
        An updated (stack, plan) tuple after one traversal step. Terminal guards
        wait until all live outer stacks reach terminals, then validate
        together; nonterminal guards branch, and exhausted parents advance. No
        persistent state is changed.
    """
    stack, plan = carry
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
    # Keep each terminal guard at its stack top while other outers branch.
    # The immutable scratch state makes these pending meanings independent.
    ready = jnp.all(~live | terminal)
    consumed = live & (~terminal | ready)
    stack = stack._replace(size=stack.size - consumed.astype(jnp.int32))

    def accept(current: _GuardPlan) -> _GuardPlan:
        """Check completed guards and append the accepted clue meanings.

        Call the supplied meaning checker with the current parent IDs and
        completed hand restrictions. Keep only completed guards that the checker
        accepts, then add them to the carried child plan.

        Args:
            current: Child plan before this batch of terminal validations.

        Returns:
            A plan containing the captured terminal guards accepted by the
            semantic callback, with shared capacity failures recorded.
        """
        valid = inputs.evaluate_meaning(
            inputs.state, stack.parents, guards, terminal
        )
        return _append_leaves(current, stack.parents, guards, terminal & valid)

    plan = jax.lax.cond(
        ready & jnp.any(terminal), accept, lambda value: value, plan
    )
    branch = live & ~terminal & ~plan.overflow[:, None]
    stack = jax.lax.cond(
        jnp.any(branch),
        lambda value: _branch_guard(inputs, value, guards, predicate, branch),
        lambda value: value,
        stack,
    )
    return _advance_parents(stack, plan, inputs, selected)


def _search_guards(
    plan: _GuardPlan, *, inputs: _SearchInputs, selected: jax.Array
) -> _GuardPlan:
    """Search until no observer has a pending hand restriction.

    Disable selected parents in games that already overflowed and build the
    observer stacks. Repeatedly visit pending guards until all stacks are empty,
    then return the accumulated child plan.

    Args:
        plan: Initial reservations and any preexisting capacity failures.
        inputs: Original guards, predicates, and terminal-meaning validator.
        selected: Boolean [B, V] parents requested for refinement.

    Returns:
        The final accepted-child plan. Games already over capacity do not
        search. Execution uses a JAX while loop with bounded stack storage;
        rejected leaves can increase traversal time without consuming final
        child slots.
    """
    enabled = selected & ~plan.overflow[:, None]
    stack = _initial_stack(inputs, enabled)
    visit = functools.partial(_visit_guard, inputs=inputs, selected=enabled)
    return jax.lax.while_loop(
        lambda carry: jnp.any(carry[0].size > 0), visit, (stack, plan)
    )[1]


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
    domains = views.grounding.observer_domains[
        ..., : state.hand_card_ids.shape[-1]
    ]
    domains &= state.variant_guard_masks[:, : domains.shape[1]]
    ambiguous = _ambiguous_predicates(domains, identities, eligible)
    selected = enabled & jnp.any(ambiguous, axis=(-2, -1))
    return selected & ~state.capacity_overflow[:, None]


def plan_guard_children(
    state: hsm_types.HSMState,
    views: hsm_types.SafeProjection,
    identities: jax.Array,
    eligible: jax.Array,
    enabled: jax.Array,
    projection: hsm_types.CluePromiseProjection,
    evaluate_meaning: Callable,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Build the accepted child-hand restrictions for a proposed clue.

    Find parents that need more identity tests and keep unchanged parents in the
    starting plan. Search the selected parents, checking card feasibility and
    clue meanings, then return their guards, validity flags, selected-game
    flags, and overflow flags.

    Args:
        state: Original persistent state for B games, unchanged during search.
        views: Original observer views and witnesses with leading axes [B, V].
        identities: Packed relevant identity predicates [B, V, Q].
        eligible: Boolean [B, V, Q, H] slots eligible for each predicate.
        enabled: Boolean [B, V] active parents allowed to refine.
        projection: Original proven focus groups with B * V flattened rows.
        evaluate_meaning: Callable(state, parents, guards, selected) -> bool[B,
            P]. Parent indices and selection have shape [B, P], guards [B, P,
            H]. Selected columns refer to distinct outers; the callback must
            retain all original same-observer alternatives when validating a
            guard.

    Returns:
        A tuple of packed guards [B, V, MAX_OBSERVER_VARIANTS, H], boolean valid
        children [B, V, MAX_OBSERVER_VARIANTS], requested-refinement games [B],
        and capacity-overflow flags [B]. Unselected live parents reserve their
        proven focus groups or a literal fallback. Plans with overflow must be
        discarded atomically; the input state is never mutated.
    """
    selected = guard_refinement_parents(
        state, views, identities, eligible, enabled
    )
    plan = _initial_plan(state, projection, selected)
    inputs = _SearchInputs(state, views, identities, eligible, evaluate_meaning)
    plan = _search_guards(plan, inputs=inputs, selected=selected)
    return plan.guards, plan.valid, jnp.any(selected, axis=1), plan.overflow
