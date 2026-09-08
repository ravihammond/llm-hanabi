"""Atomic accepted-clue insertion and selected-transition lifecycle."""

from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp

from .authority import _initialize_state
from .clue_update import (
    _retain_literal_clue_knowledge,
    apply_following_clue,
    prepare_following_clue_variants,
)
from .perspective_state import (
    advance_variant_hands,
    clear_good_touch_cards,
    condition_revealed_variants,
    merge_variants,
    restrict_variant_guards,
    retain_variants,
)
from .relationship_lifecycle import advance_route_lifecycle, retract_impossible_routes
from .topology import Topology
from .types import MAX_CARDS, MAX_OBSERVER_VARIANTS, HSMState, _PreAction

if TYPE_CHECKING:
    from .machine import HSM, _ClassificationWork


def _overflow_by_outer(work: _ClassificationWork, num_players: int) -> jax.Array:
    """Reduce selected capacity failures for each outer observer."""

    variant = work.variants
    active = variant.pre.active.reshape(work.shape)[:, 0]
    outer = variant.pre.view.outer_observer.reshape(work.shape)[:, 0]
    players = jnp.arange(num_players, dtype=jnp.int8)
    applies = active[:, None, :] & (outer[:, None, :] == players[None, :, None])
    focused = (variant.pre.focus_card_id.reshape(work.shape)[:, 0] >= 0) & jnp.any(
        variant.pre.touched_card_mask.reshape(work.shape + (MAX_CARDS,))[:, 0],
        axis=2,
    )
    capacity_ok = variant.analysis.capacity_ok.reshape(work.shape)[:, 0]
    view_overflow = variant.pre.view.capacity_overflow.reshape(work.shape)[:, 0]
    return jnp.any(
        applies & (view_overflow | (focused & ~capacity_ok))[:, None], axis=2
    )


def _gather_selected_variant(
    tree: object,
    parent: jax.Array,
    batch_size: int,
    variants: int,
) -> object:
    """Gather one possibly different selected parent in each game lane."""

    batch = jnp.arange(batch_size, dtype=jnp.int32)

    def select(value: jax.Array) -> jax.Array:
        """Select one parent row for each game."""

        reshaped = value.reshape((batch_size, variants) + value.shape[1:])
        return reshaped[batch, parent]

    return jax.tree.map(select, tree)


def _advance_variant_early_game(
    state: HSMState,
    work: _ClassificationWork,
    accepted: jax.Array,
) -> HSMState:
    """End Early Game in variants that observe a real non-Trash chop discard."""

    batch_size, _, variants = work.shape
    active = work.variants.pre.active.reshape(work.shape)[:, 0]
    known_trash = work.variants.known_trash.reshape(work.shape)[:, 0]
    chop = work.variants.chop.reshape(work.shape)[:, 0]
    ended = accepted[:, None] & active & chop & ~known_trash
    ended = jnp.pad(
        ended, ((0, 0), (0, MAX_OBSERVER_VARIANTS - variants)), constant_values=False
    )
    return state.replace(variant_early_game=state.variant_early_game & ~ended)


def _apply_clue_group(
    item: int,
    current: HSMState,
    *,
    work: _ClassificationWork,
    flat_memberships: jax.Array,
    group_count: int,
    touch_identity_masks: jax.Array,
    filters: jax.Array,
    recipient_masks: jax.Array,
    follows: jax.Array,
    ordered: jax.Array,
) -> HSMState:
    """Apply one prepared clue group using its parent variant's meanings."""

    batch_size, _, variants = work.shape
    batch = jnp.arange(batch_size, dtype=jnp.int32)
    candidate = ordered[:, item]
    valid = candidate < flat_memberships.shape[1]
    safe_candidate = jnp.where(valid, candidate, 0)
    parent = safe_candidate // group_count
    group = safe_candidate % group_count
    pre = _gather_selected_variant(work.variants.pre, parent, batch_size, variants)
    analysis = _gather_selected_variant(
        work.variants.analysis, parent, batch_size, variants
    )
    recipient = _gather_selected_variant(recipient_masks, parent, batch_size, variants)
    touches = _gather_selected_variant(
        touch_identity_masks, parent, batch_size, variants
    )
    return apply_following_clue(
        current,
        pre,
        analysis,
        valid & follows[batch, parent],
        flat_memberships[batch, safe_candidate],
        touches[batch, group],
        filters[batch, parent, group],
        recipient,
    )


def _apply_following_views(
    state: HSMState,
    work: _ClassificationWork,
    selected_accepted: jax.Array,
    selected_follows: jax.Array,
    topology: Topology,
) -> HSMState:
    """Insert actor-trusted clue semantics into each grounded outer view."""

    batch_size, _, variants = work.shape
    flat_pre = work.variants.pre
    flat_outer = flat_pre.view.outer_observer.astype(jnp.int32)
    flat_batch = jnp.repeat(jnp.arange(batch_size, dtype=jnp.int32), variants)
    valid_outer = (flat_outer >= 0) & (flat_outer < topology.num_players)
    flat_follows = selected_follows[flat_batch] & valid_outer & flat_pre.active
    flat_accepted = selected_accepted[flat_batch] & valid_outer & flat_pre.active
    clue_projection = work.variants.clue_projection
    follows = flat_follows.reshape(batch_size, variants)
    prepared, memberships, filters, recipient_masks, touch_identity_masks = (
        prepare_following_clue_variants(
            state,
            flat_pre,
            clue_projection,
            flat_accepted,
            flat_follows,
            batch_size,
        )
    )
    flat_memberships = memberships.reshape(batch_size, -1)
    candidate_count = flat_memberships.shape[1]
    candidates = jnp.arange(candidate_count, dtype=jnp.int32)
    ordered = jnp.sort(
        jnp.where(flat_memberships != 0, candidates[None, :], candidate_count),
        axis=1,
    )[:, :MAX_OBSERVER_VARIANTS]

    apply = partial(
        _apply_clue_group,
        work=work,
        flat_memberships=flat_memberships,
        group_count=memberships.shape[2],
        touch_identity_masks=touch_identity_masks,
        filters=filters,
        recipient_masks=recipient_masks,
        follows=follows,
        ordered=ordered,
    )
    return jax.lax.fori_loop(0, MAX_OBSERVER_VARIANTS, apply, prepared)


def _select_lanes(
    choose: jax.Array, selected: HSMState, otherwise: HSMState
) -> HSMState:
    """Select complete persistent states independently by game lane."""

    def select(left: jax.Array, right: jax.Array) -> jax.Array:
        """Choose all fields from the same complete game state."""

        mask = choose.reshape((choose.shape[0],) + (1,) * (left.ndim - 1))
        return jnp.where(mask, left, right)

    return jax.tree.map(select, selected, otherwise)


def _advance_selected_registry(
    machine: "HSM",
    state: HSMState,
    semantic: HSMState,
    transition: object,
    actor: jax.Array,
    selected_legal: jax.Array,
    reset_mask: jax.Array,
    authority_after: object,
) -> HSMState:
    """Advance public card storage, reclaim semantics, and apply reset."""

    advanced = advance_variant_hands(
        semantic,
        actor=actor,
        removed_slot=transition.removed_slot,
        drew=transition.drawn_card_id >= 0,
        accepted=transition.accepted,
    ).replace(hand_card_ids=transition.next_hand_card_ids)
    advanced = restrict_variant_guards(advanced, transition.owner_identity_masks)
    advanced = clear_good_touch_cards(advanced, transition.removed_card_id)
    advanced = retract_impossible_routes(advanced)
    advanced = merge_variants(advanced, MAX_OBSERVER_VARIANTS)
    advanced = _select_lanes(selected_legal, advanced, state)
    reset_state = _initialize_state(
        authority_after, machine.topology, machine.route_capacity
    )
    return _select_lanes(reset_mask, reset_state, advanced)


def _retain_live_variants(state: HSMState, work: _ClassificationWork) -> HSMState:
    """Reclaim infeasible observer frames before any selected-state allocation."""

    live = state.variant_outer[:, : work.shape[2]] >= 0
    return retain_variants(state, ~live | work.views.variant_live, work.shape[2])


def _prepare_selected_clue_state(
    state: HSMState, work: _ClassificationWork, accepted: jax.Array
) -> HSMState:
    """Reclaim old and literally contradicted frames before clue allocation."""

    pre = work.variants.pre
    accepted_rows = jnp.broadcast_to(
        accepted[:, None], work.views.variant_active.shape
    ).reshape(-1)
    clues = accepted_rows & pre.active & (pre.action_kind >= 2)
    prepared, _ = _retain_literal_clue_knowledge(
        _retain_live_variants(state, work),
        pre,
        work.variants.clue_projection,
        clues,
        state.hand_card_ids.shape[0],
    )
    return prepared


def _selected_lifecycle(
    state: HSMState,
    work: _ClassificationWork,
    transition: object,
) -> tuple[HSMState, _PreAction]:
    """Advance existing routes and Early Game facts for the selected action."""

    batch_size = state.hand_card_ids.shape[0]
    selected_pre = _gather_selected_variant(
        work.variants.pre,
        jnp.zeros((batch_size,), dtype=jnp.int32),
        batch_size,
        work.shape[2],
    )
    working = _retain_live_variants(state, work)
    lifecycle = advance_route_lifecycle(
        working,
        selected_pre.actor,
        selected_pre.action_kind,
        selected_pre.card_id,
        transition,
        work.views.effective_route_indices,
        work.views.variant_active,
    )
    lifecycle = _advance_variant_early_game(lifecycle, work, transition.accepted)
    return lifecycle, selected_pre


def _advance_selected_meanings(
    state: HSMState,
    work: _ClassificationWork,
    transition: object,
    topology: Topology,
    variant_limit: int,
) -> tuple[HSMState, jax.Array, jax.Array]:
    """Advance trusted meanings atomically and retain allocation failures."""

    lifecycle, selected_pre = _selected_lifecycle(state, work, transition)
    actor = selected_pre.actor.astype(jnp.int32)
    outer_overflow = _overflow_by_outer(work, topology.num_players)
    semantic = _apply_following_views(
        lifecycle,
        work,
        transition.accepted,
        work.result.follows[:, 0],
        topology,
    )
    semantic = condition_revealed_variants(
        semantic,
        actor=actor,
        removed_slot=transition.removed_slot,
        revealed_identity=transition.revealed_identity,
        accepted=transition.accepted,
        observer_domains=work.views.grounding.observer_domains,
        variant_limit=variant_limit,
    )
    allocation_failed = (
        (semantic.capacity_overflow & ~state.capacity_overflow)
        | work.result.capacity_overflow[:, 0]
        | jnp.any(outer_overflow, axis=1)
    )
    semantic = _select_lanes(~allocation_failed, semantic, lifecycle).replace(
        capacity_overflow=state.capacity_overflow | allocation_failed
    )
    return semantic, actor, allocation_failed
