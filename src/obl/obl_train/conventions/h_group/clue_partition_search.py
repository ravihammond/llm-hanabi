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
    """One pending depth-first traversal per game and outer observer."""

    guards: jax.Array
    next_predicate: jax.Array
    size: jax.Array
    parents: jax.Array


class _SearchInputs(NamedTuple):
    """Original witnesses and the callback validating complete clue meanings."""

    state: HSMState
    views: _SafeProjection
    identities: jax.Array
    eligible: jax.Array
    evaluate_meaning: Callable


def _inherit(values: jax.Array, origins: jax.Array) -> jax.Array:
    """Gather original witnesses while keeping inactive parent sentinels safe."""

    return values[
        jnp.arange(origins.shape[0])[:, None],
        jnp.clip(origins, 0, values.shape[1] - 1),
    ]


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

    grounding = jax.tree.map(
        partial(_inherit, origins=origins), views.grounding.replace(owners=None)
    )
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


def _next_parents(
    inputs: _SearchInputs, selected: jax.Array, parents: jax.Array
) -> jax.Array:
    """Find each outer observer's next selected parent in original row order."""

    variants = jnp.arange(selected.shape[1], dtype=jnp.int32)
    outer = jnp.arange(parents.shape[1], dtype=jnp.int32)
    eligible = selected[:, None] & (variants > parents[..., None])
    eligible &= (
        inputs.state.variant_outer[:, None, : selected.shape[1]] == outer[None, :, None]
    )
    return jnp.min(jnp.where(eligible, variants, selected.shape[1]), axis=-1)


def _initial_stack(inputs: _SearchInputs, selected: jax.Array) -> _GuardStack:
    """Start each outer's first selected parent with a bounded DFS stack."""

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
    inputs: _SearchInputs, parents: jax.Array, guards: jax.Array, start: jax.Array
) -> jax.Array:
    """Select each outer's first unresolved predicate in its current guard."""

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
    """Charge distinct parents' complete leaves against shared remaining capacity."""

    batch = jnp.arange(parents.shape[0])[:, None]
    safe_parents = jnp.clip(parents, 0, plan.valid.shape[1] - 1)
    count = jnp.sum(plan.valid[batch, safe_parents], axis=-1)
    remaining = MAX_OBSERVER_VARIANTS - jnp.sum(plan.valid, axis=(1, 2))
    rank = jnp.cumsum(accepted.astype(jnp.int32), axis=1)
    append = accepted & (rank <= remaining[:, None]) & ~plan.overflow[:, None]
    # Active parents are distinct. Dropped indices prevent inactive seats from
    # overwriting an active parent's leaf through a clipped sentinel index.
    destinations = jnp.where(append, parents, plan.valid.shape[1])
    slot = jnp.minimum(count, MAX_OBSERVER_VARIANTS - 1)
    planned = plan.guards.at[batch, destinations, slot].set(guards, mode="drop")
    valid = plan.valid.at[batch, destinations, slot].set(True, mode="drop")
    overflow = plan.overflow | (jnp.sum(accepted, axis=1) > remaining)
    return _GuardPlan(planned, valid, overflow)


def _push_children(
    stack: _GuardStack, children: jax.Array, valid: jax.Array, predicate: jax.Array
) -> _GuardStack:
    """Push each outer's feasible children for matching-first DFS traversal."""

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
    """Repair each outer's predicate branches using its original witnesses."""

    hand_size = guards.shape[-1]
    identity_slot = jnp.minimum(predicate // hand_size, inputs.identities.shape[-1] - 1)
    identity = jnp.take_along_axis(
        _inherit(inputs.identities, stack.parents), identity_slot[..., None], axis=-1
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
    """Finish empty traversals and start each outer's next original parent."""

    finished = (stack.size == 0) & (stack.parents < selected.shape[1])
    finished &= ~plan.overflow[:, None]
    literal_only = finished & ~jnp.any(_inherit(plan.valid, stack.parents), axis=-1)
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
    carry: tuple[_GuardStack, _GuardPlan], *, inputs: _SearchInputs, selected: jax.Array
) -> tuple[_GuardStack, _GuardPlan]:
    """Validate distinct-outer leaves together while preserving each outer's DFS."""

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
        """Condition one guard per outer and charge every accepted leaf."""

        valid = inputs.evaluate_meaning(inputs.state, stack.parents, guards, terminal)
        return _append_leaves(current, stack.parents, guards, terminal & valid)

    plan = jax.lax.cond(ready & jnp.any(terminal), accept, lambda value: value, plan)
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
    """Traverse one stack per outer without splitting its inherited variants."""

    enabled = selected & ~plan.overflow[:, None]
    stack = _initial_stack(inputs, enabled)
    visit = partial(_visit_guard, inputs=inputs, selected=enabled)
    return jax.lax.while_loop(
        lambda carry: jnp.any(carry[0].size > 0), visit, (stack, plan)
    )[1]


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
        evaluate_meaning: Validate selected terminal parents shaped [B, P], with
            guards [B, P, H] and a selected mask [B, P]. Each column belongs
            to one distinct outer; every same-outer interpretation remains.

    Returns:
        Planned guards, valid children, changed games, and final overflow flags.
    """

    selected = guard_refinement_parents(state, views, identities, eligible, enabled)
    plan = _initial_plan(state, projection, selected)
    inputs = _SearchInputs(state, views, identities, eligible, evaluate_meaning)
    plan = _search_guards(plan, inputs=inputs, selected=selected)
    return plan.guards, plan.valid, jnp.any(selected, axis=1), plan.overflow
