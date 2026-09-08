"""Stream feasible conditional clue guards before allocating observer variants."""

from __future__ import annotations

from collections.abc import Callable
from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp

from .copy_grounding import repair_grounding
from .types import (
    FULL_IDENTITY_MASK,
    MAX_OBSERVER_VARIANTS,
    HSMState,
    _CluePromiseProjection,
    _SafeProjection,
)


class _GuardPlan(NamedTuple):
    """Complete accepted guards and their shared final-capacity status."""

    guards: jax.Array
    valid: jax.Array
    overflow: jax.Array


class _GuardStack(NamedTuple):
    """Depth-first pending guards, without any allocated variant state."""

    guards: jax.Array
    next_predicate: jax.Array
    size: jax.Array


class _SearchInputs(NamedTuple):
    """Original witnesses and the callback validating complete clue meanings."""

    state: HSMState
    views: _SafeProjection
    identities: jax.Array
    eligible: jax.Array
    evaluate_meaning: Callable


def _inherit(values: jax.Array, origins: jax.Array) -> jax.Array:
    """Gather original observer witnesses for each proposed child."""

    return values[jnp.arange(origins.shape[0])[:, None], origins]


def _split_identity_guard(
    guards: jax.Array, slot: jax.Array, identity_bits: jax.Array
) -> jax.Array:
    """Partition guards by one observer-card identity predicate.

    Args:
        guards: Observer-hand masks with arbitrary leading batch axes.
        slot: Selected hand slot, broadcastable over those leading axes.
        identity_bits: Identity predicate for each proposed split.

    Returns:
        Matching and nonmatching guards on a new penultimate child axis.
    """

    selected = jnp.arange(guards.shape[-1]) == jnp.asarray(slot)[..., None]
    matching = guards & jnp.where(
        selected, identity_bits[..., None], FULL_IDENTITY_MASK
    )
    remaining = guards & jnp.where(
        selected, FULL_IDENTITY_MASK ^ identity_bits[..., None], FULL_IDENTITY_MASK
    )
    return jnp.stack((matching, remaining), axis=-2)


def _feasible_children(
    views: _SafeProjection,
    origins: jax.Array,
    guards: jax.Array,
    selected: jax.Array,
) -> jax.Array:
    """Check prospective guards against the original exact matching witness."""

    grounding = jax.tree.map(partial(_inherit, origins=origins), views.grounding)
    domains = grounding.observer_domains
    restriction = jnp.pad(
        guards,
        ((0, 0), (0, 0), (0, 0), (0, domains.shape[-1] - guards.shape[-1])),
        constant_values=FULL_IDENTITY_MASK,
    )

    def expand(value: jax.Array) -> jax.Array:
        """Broadcast one original witness over its two candidate children."""

        return jnp.broadcast_to(
            value[:, :, None], restriction.shape[:-1] + value.shape[2:]
        )

    repaired = repair_grounding(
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
    """Find unresolved identity predicates without expanding full hands."""

    support = domains[..., None, :]
    identity = identities[..., None]
    return eligible & ((support & identity) != 0) & ((support & ~identity) != 0)


def _initial_plan(
    state: HSMState,
    projection: _CluePromiseProjection,
    selected: jax.Array,
) -> _GuardPlan:
    """Reserve unchanged parents and their already-proven focused meanings."""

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
    padding = MAX_OBSERVER_VARIANTS - groups
    guards = jnp.pad(guards, ((0, 0), (0, 0), (0, padding), (0, 0)))
    valid = jnp.pad(valid, ((0, 0), (0, 0), (0, padding)))
    overflow = jnp.any(selected, axis=1) & (
        jnp.sum(valid, axis=(1, 2)) > MAX_OBSERVER_VARIANTS
    )
    return _GuardPlan(guards, valid, overflow)


def _initial_stack(
    inputs: _SearchInputs, parent: int, selected: jax.Array
) -> _GuardStack:
    """Reserve only enough pending-guard storage for the predicate depth."""

    batch_size, _, predicates, hand_size = inputs.eligible.shape
    depth = predicates * hand_size + 1
    guards = jnp.zeros((batch_size, depth, hand_size), dtype=jnp.uint32)
    guards = guards.at[:, 0].set(inputs.state.variant_guard_masks[:, parent])
    return _GuardStack(
        guards,
        jnp.zeros((batch_size, depth), dtype=jnp.int32),
        selected.astype(jnp.int32),
    )


def _next_predicate(
    inputs: _SearchInputs, parent: int, guards: jax.Array, start: jax.Array
) -> jax.Array:
    """Select the first still-unresolved predicate in the current guard."""

    domains = inputs.views.grounding.observer_domains[:, parent, : guards.shape[-1]]
    ambiguous = _ambiguous_predicates(
        domains & guards, inputs.identities[:, parent], inputs.eligible[:, parent]
    ).reshape(guards.shape[0], -1)
    positions = jnp.arange(ambiguous.shape[-1], dtype=jnp.int32)
    eligible = ambiguous & (positions >= start[:, None])
    return jnp.min(jnp.where(eligible, positions, ambiguous.shape[-1]), axis=1)


def _append_leaf(
    plan: _GuardPlan, parent: int, guards: jax.Array, accepted: jax.Array
) -> _GuardPlan:
    """Charge capacity only for a complete feasible clue interpretation."""

    count = jnp.sum(plan.valid[:, parent], axis=1)
    available = jnp.sum(plan.valid, axis=(1, 2)) < MAX_OBSERVER_VARIANTS
    append = accepted & available & ~plan.overflow
    slot = jnp.minimum(count, MAX_OBSERVER_VARIANTS - 1)
    batch = jnp.arange(guards.shape[0])
    stored = plan.guards[batch, parent, slot]
    planned = plan.guards.at[batch, parent, slot].set(
        jnp.where(append[:, None], guards, stored)
    )
    valid = plan.valid.at[batch, parent, slot].set(
        plan.valid[batch, parent, slot] | append
    )
    return _GuardPlan(planned, valid, plan.overflow | (accepted & ~available))


def _push_children(
    stack: _GuardStack, children: jax.Array, valid: jax.Array, predicate: jax.Array
) -> _GuardStack:
    """Push feasible children in reverse order for matching-first traversal."""

    batch = jnp.arange(children.shape[0])
    for child in (1, 0):
        slot = jnp.minimum(stack.size, stack.guards.shape[1] - 1)
        guards = stack.guards.at[batch, slot].set(
            jnp.where(
                valid[:, child, None], children[:, child], stack.guards[batch, slot]
            )
        )
        cursor = stack.next_predicate.at[batch, slot].set(
            jnp.where(valid[:, child], predicate + 1, stack.next_predicate[batch, slot])
        )
        stack = _GuardStack(guards, cursor, stack.size + valid[:, child])
    return stack


def _branch_guard(
    inputs: _SearchInputs,
    parent: int,
    stack: _GuardStack,
    guards: jax.Array,
    predicate: jax.Array,
    selected: jax.Array,
) -> _GuardStack:
    """Repair both predicate branches without allocating observer variants."""

    hand_size = guards.shape[-1]
    batch = jnp.arange(guards.shape[0])
    identity_slot = jnp.minimum(predicate // hand_size, inputs.identities.shape[-1] - 1)
    identity = inputs.identities[batch, parent, identity_slot]
    children = _split_identity_guard(guards, predicate % hand_size, identity)
    origins = jnp.full((guards.shape[0], 1), parent, dtype=jnp.int32)
    valid = _feasible_children(
        inputs.views, origins, children[:, None], selected[:, None]
    )[:, 0]
    return _push_children(stack, children, valid, predicate)


def _visit_guard(
    carry: tuple[_GuardStack, _GuardPlan], *, inputs: _SearchInputs, parent: int
) -> tuple[_GuardStack, _GuardPlan]:
    """Expand one feasible guard or validate its complete terminal meaning."""

    stack, plan = carry
    batch = jnp.arange(stack.size.shape[0])
    slot = jnp.maximum(stack.size - 1, 0)
    guards = stack.guards[batch, slot]
    predicate = _next_predicate(
        inputs, parent, guards, stack.next_predicate[batch, slot]
    )
    live = stack.size > 0
    limit = inputs.eligible.shape[-2] * inputs.eligible.shape[-1]
    terminal = live & (predicate == limit)
    stack = stack._replace(size=stack.size - live.astype(jnp.int32))

    def accept(current: _GuardPlan) -> _GuardPlan:
        """Retain terminal guards only after complete semantic validation."""

        valid = inputs.evaluate_meaning(inputs.state, parent, guards)
        return _append_leaf(current, parent, guards, terminal & valid)

    plan = jax.lax.cond(jnp.any(terminal), accept, lambda value: value, plan)
    branch = live & ~terminal & ~plan.overflow
    stack = jax.lax.cond(
        jnp.any(branch),
        lambda value: _branch_guard(inputs, parent, value, guards, predicate, branch),
        lambda value: value,
        stack,
    )
    return stack._replace(size=jnp.where(plan.overflow, 0, stack.size)), plan


def _search_parent(
    parent: int, plan: _GuardPlan, *, inputs: _SearchInputs, selected: jax.Array
) -> _GuardPlan:
    """Stream one parent's feasible predicate leaves into the shared plan."""

    enabled = selected[:, parent] & ~plan.overflow

    def search(current: _GuardPlan) -> _GuardPlan:
        """Traverse pending guards while preserving exact parent witnesses."""

        stack = _initial_stack(inputs, parent, enabled)
        visit = partial(_visit_guard, inputs=inputs, parent=parent)
        return jax.lax.while_loop(
            lambda carry: jnp.any(carry[0].size > 0), visit, (stack, current)
        )[1]

    planned = jax.lax.cond(jnp.any(enabled), search, lambda value: value, plan)
    literal_only = enabled & ~jnp.any(planned.valid[:, parent], axis=-1)
    return _append_leaf(
        planned, parent, inputs.state.variant_guard_masks[:, parent], literal_only
    )


def guard_refinement_parents(
    state: HSMState,
    views: _SafeProjection,
    identities: jax.Array,
    eligible: jax.Array,
    enabled: jax.Array,
) -> jax.Array:
    """Select active parents with unresolved eligible identity predicates."""

    domains = views.grounding.observer_domains[..., : state.hand_card_ids.shape[-1]]
    domains &= state.variant_guard_masks[:, : domains.shape[1]]
    ambiguous = _ambiguous_predicates(domains, identities, eligible)
    selected = enabled & jnp.any(ambiguous, axis=(-2, -1))
    return selected & ~state.capacity_overflow[:, None]


def plan_guard_children(
    state: HSMState,
    views: _SafeProjection,
    identities: jax.Array,
    eligible: jax.Array,
    enabled: jax.Array,
    projection: _CluePromiseProjection,
    evaluate_meaning: Callable,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Plan all accepted conditional and focused children before allocation.

    Args:
        state: Original persistent state, unchanged throughout the search.
        views: Original observer views and exact matching witnesses.
        identities: Relevant identity predicates per game and original parent.
        eligible: Observer slots to which each predicate can apply.
        enabled: Parents belonging to originally following selected clues.
        projection: Original complete focused-meaning partitions.
        evaluate_meaning: Validate a terminal parent guard while conditioning
            every compatible same-observer interpretation in scratch state.

    Returns:
        Planned guards, valid children, changed games, and final overflow flags.
    """

    selected = guard_refinement_parents(state, views, identities, eligible, enabled)
    plan = _initial_plan(state, projection, selected)
    inputs = _SearchInputs(state, views, identities, eligible, evaluate_meaning)
    search = partial(_search_parent, inputs=inputs, selected=selected)
    plan = jax.lax.fori_loop(0, selected.shape[1], search, plan)
    return plan.guards, plan.valid, jnp.any(selected, axis=1), plan.overflow
