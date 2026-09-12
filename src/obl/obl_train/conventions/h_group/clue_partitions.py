"""Bounded observer-hand partitions for conditional useful side touches."""

from __future__ import annotations

from collections.abc import Callable
from typing import NamedTuple

import jax
import jax.numpy as jnp

from .clue_analysis import ClueAnalysis
from .clue_partition_search import guard_refinement_parents, plan_guard_children
from .connection_semantics import _finesse_positions
from .good_touch_semantics import selected_clue_geometry
from .perspective_state import split_all_variants_with_membership
from .types import (
    IDENTITY_BITS,
    MAX_CARDS,
    MAX_OBSERVER_VARIANTS,
    HSMState,
    _CluePromiseProjection,
    _PreAction,
    _SafeProjection,
)


class _CluePredicates(NamedTuple):
    """Relevant side identities and inherited observer-card eligibility."""

    identities: jax.Array
    eligible: jax.Array
    enabled: jax.Array


class _ChildPlan(NamedTuple):
    """Proposed guards, retained children, and final-capacity failures."""

    guards: jax.Array
    valid: jax.Array
    failed: jax.Array


class _PartitionInputs(NamedTuple):
    """Shared witnesses and semantic callbacks for both planning paths."""

    state: HSMState
    views: _SafeProjection
    predicates: _CluePredicates
    projection: _CluePromiseProjection
    selected: jax.Array
    prepare_meaning: Callable
    evaluate_all_meanings: Callable


def _connection_predicates(
    pre: _PreAction, analysis: ClueAnalysis, cards: jax.Array, gotten: jax.Array
) -> tuple[jax.Array, jax.Array]:
    """Find hidden clued and finesse cards affecting supported connections."""

    plan = analysis.connection_plan
    supported = (plan.identity_mask & pre.focus_visible_identity_mask[:, None]) != 0
    masks = jnp.where(supported[..., None], plan.prerequisite_masks, jnp.uint32(0))
    identities = masks.reshape(masks.shape[0], -1)
    candidate_cards, _, candidate_valid = _finesse_positions(pre.view)
    row = jnp.arange(cards.shape[0])
    outer = jnp.clip(pre.view.outer_observer, 0, candidate_cards.shape[1] - 1)
    players = candidate_cards.shape[1]
    distance = (outer - pre.actor) % players
    between = (distance > 0) & (distance < (pre.target_player - pre.actor) % players)
    finesse = cards == candidate_cards[row, outer, None]
    finesse &= (candidate_valid[row, outer] & between)[:, None]
    first = jnp.tile(jnp.arange(masks.shape[-1]) == 0, masks.shape[1])
    eligible = gotten[:, None] | (first[None, :, None] & finesse[:, None])
    return identities, eligible


def _clue_predicates(
    views: _SafeProjection, pre: _PreAction, analysis: ClueAnalysis, enabled: jax.Array
) -> _CluePredicates:
    """Find receiver-supported identities that can change complete clue meanings."""

    batch_size, variants = views.variant_active.shape
    hand_size = views.hand_card_ids.shape[-1]
    geometry = selected_clue_geometry(pre.view, pre)
    side = geometry.newly_touched & (geometry.card_ids != pre.focus_card_id[:, None])
    side &= ~analysis.good_touch.known_trash_by_card
    relevant = jnp.bitwise_or.reduce(
        jnp.where(side, geometry.recipient_identity_masks, jnp.uint32(0)), axis=-1
    )
    identities = jnp.where(
        (relevant[:, None] & IDENTITY_BITS) != 0, IDENTITY_BITS, jnp.uint32(0)
    )
    row = jnp.arange(pre.active.shape[0])
    outer = jnp.clip(pre.view.outer_observer, 0, views.hand_card_ids.shape[2] - 1)
    cards = pre.view.hand_card_ids[row, outer]
    gotten = (cards >= 0) & pre.view.gotten[
        row[:, None], jnp.clip(cards, 0, MAX_CARDS - 1)
    ]
    side_eligible = jnp.broadcast_to(gotten[:, None], identities.shape + (hand_size,))
    prerequisites, connection_eligible = _connection_predicates(
        pre, analysis, cards, gotten
    )
    identities = jnp.concatenate((identities, prerequisites), axis=1)
    eligible = jnp.concatenate((side_eligible, connection_eligible), axis=1)
    applies = pre.active & (pre.action_kind >= 2)
    applies &= pre.view.outer_observer != pre.target_player
    return _CluePredicates(
        identities.reshape(batch_size, variants, -1),
        eligible.reshape(batch_size, variants, -1, hand_size),
        applies.reshape(batch_size, variants) & enabled[:, None],
    )


def _plan_children(
    inputs: _PartitionInputs, selected: jax.Array, evaluate_meaning: Callable
) -> _ChildPlan:
    """Reuse the same predicate traversal with the chosen leaf validator."""

    guards, valid, _, failed = plan_guard_children(
        inputs.state,
        inputs.views,
        inputs.predicates.identities,
        inputs.predicates.eligible,
        selected,
        inputs.projection,
        evaluate_meaning,
    )
    return _ChildPlan(guards, valid, failed)


def _allocate_children(
    state: HSMState, plan: _ChildPlan, selected: jax.Array
) -> tuple[HSMState, jax.Array]:
    """Allocate selected outside-observer guards while retaining receiver scope.

    Receiver focus groups reserve capacity in the plan, but their guards are
    applied later by ordinary clue insertion, after receiver proof evaluation.
    """

    return split_all_variants_with_membership(
        state,
        partition_guard_masks=plan.guards,
        partition_valid=plan.valid,
        selected_parents=selected,
    )


def _single_parent_outers(inputs: _PartitionInputs) -> jax.Array:
    """Allow packed proofs only for independently partitioned observer hands."""

    outer = inputs.views.outer_observer
    same_outer = outer[:, :, None] == outer[:, None, :]
    count = jnp.sum(same_outer & inputs.views.variant_active[:, None], axis=-1)
    return jnp.all(~inputs.selected | (count == 1), axis=-1)


def _physical_leaf(
    state: HSMState, parents: jax.Array, guards: jax.Array, selected: jax.Array
) -> jax.Array:
    """Collect feasible terminal guards before charging semantic work."""

    del state, parents, guards
    return selected


def _validate_packed_children(
    inputs: _PartitionInputs, plan: _ChildPlan, enabled: jax.Array
) -> _ChildPlan:
    """Validate independent physical leaves in one shared observer projection."""

    selected = inputs.selected & enabled[:, None]
    scratch, memberships = _allocate_children(inputs.state, plan, selected)
    meaningful = inputs.evaluate_all_meanings(scratch)
    bits = jnp.left_shift(
        jnp.uint32(1), jnp.arange(MAX_OBSERVER_VARIANTS, dtype=jnp.uint32)
    )
    accepted_bits = jnp.bitwise_or.reduce(
        jnp.where(meaningful, bits, jnp.uint32(0)), axis=-1
    )
    accepted = (memberships & accepted_bits[:, None, None]) != 0
    valid = plan.valid & (~selected[..., None] | accepted)
    literal_only = selected & ~jnp.any(valid, axis=-1)
    guards = plan.guards.at[:, :, 0].set(
        jnp.where(
            literal_only[..., None],
            inputs.state.variant_guard_masks,
            plan.guards[:, :, 0],
        )
    )
    valid = valid.at[:, :, 0].set(valid[:, :, 0] | literal_only)
    return _ChildPlan(guards, valid, plan.failed)


def _complete_child_plan(inputs: _PartitionInputs) -> _ChildPlan:
    """Batch small independent partitions and stream all remaining cases."""

    independent = _single_parent_outers(inputs)
    physical = _plan_children(
        inputs, inputs.selected & independent[:, None], _physical_leaf
    )
    packed = independent & ~physical.failed & jnp.any(inputs.selected, axis=-1)
    validated = jax.lax.cond(
        jnp.any(packed),
        lambda: _validate_packed_children(inputs, physical, packed),
        lambda: physical,
    )
    remaining = inputs.selected & ~packed[:, None]

    def stream() -> _ChildPlan:
        """Prepare immutable raw constraints only for an actual streamed search."""

        evaluate = inputs.prepare_meaning(inputs.state)
        return _plan_children(inputs, remaining, evaluate)

    streamed = jax.lax.cond(
        jnp.any(remaining),
        stream,
        lambda: validated,
    )

    def choose(fast: jax.Array, slow: jax.Array) -> jax.Array:
        """Select complete planning results independently for every game."""

        mask = packed.reshape(packed.shape + (1,) * (fast.ndim - 1))
        return jnp.where(mask, fast, slow)

    return jax.tree.map(choose, validated, streamed)


def _refine_children(inputs: _PartitionInputs) -> HSMState:
    """Commit only complete accepted children or the atomic overflow signal."""

    plan = _complete_child_plan(inputs)
    refined, _ = _allocate_children(
        inputs.state, plan, inputs.selected & ~plan.failed[:, None]
    )
    return refined.replace(capacity_overflow=refined.capacity_overflow | plan.failed)


def refine_clue_variants(
    state: HSMState,
    views: _SafeProjection,
    pre: _PreAction,
    analysis: ClueAnalysis,
    enabled: jax.Array,
    projection: _CluePromiseProjection,
    prepare_meaning: Callable,
    evaluate_all_meanings: Callable,
) -> tuple[HSMState, jax.Array]:
    """Allocate complete conditional clue meanings in one atomic operation.

    Args:
        state: Current bounded convention state before the accepted clue.
        views: Original exact observer views and reusable matching witnesses.
        pre: Flattened safe facts for the selected clue.
        analysis: Supported focus and prerequisite identity evidence.
        enabled: Games whose giver has accepted the original clue meaning.
        projection: Original validated focus-group guards and feasibility.
        prepare_meaning: Build a streamed validator for the unchanged parent
            record bank, retaining all same-observer conditional alternatives.
        evaluate_all_meanings: Validate independently partitioned observer rows
            together, using the same complete semantic projection.

    Returns:
        A state with inherited, guarded alternatives and a changed-game mask.
        Allocation failure uses the existing atomic capacity-overflow signal.
    """

    predicates = _clue_predicates(views, pre, analysis, enabled)
    selected = guard_refinement_parents(
        state,
        views,
        predicates.identities,
        predicates.eligible,
        predicates.enabled,
    )
    changed = jnp.any(selected, axis=-1)
    inputs = _PartitionInputs(
        state,
        views,
        predicates,
        projection,
        selected,
        prepare_meaning,
        evaluate_all_meanings,
    )
    refined = jax.lax.cond(
        jnp.any(changed), lambda: _refine_children(inputs), lambda: state
    )
    return refined, changed
