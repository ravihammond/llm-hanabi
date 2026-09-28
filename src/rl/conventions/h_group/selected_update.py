# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Update convention state after the one action actually taken.

Advance existing Routes and Early Game, retain accepted clue information, and
add the meanings of following clues. Update card locations and observer
interpretations, keep Capacity Overflow when an update cannot fit, and replace
finished games with reset state.
"""

from __future__ import annotations

import functools
from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp

from rl.conventions.h_group import authority
from rl.conventions.h_group import batching
from rl.conventions.h_group import clue_update
from rl.conventions.h_group import deferred_finesse
from rl.conventions.h_group import finesse_resolution
from rl.conventions.h_group import game_topology
from rl.conventions.h_group import hsm_types
from rl.conventions.h_group import observer_state
from rl.conventions.h_group import relationship_lifecycle
from rl.conventions.h_group import response_queries
from rl.conventions.h_group import route_state
from rl.conventions.h_group import route_store
from rl.conventions.h_group import route_support
from rl.conventions.h_group import trash_semantics

if TYPE_CHECKING:
    from rl.conventions.h_group import semantic_model


def _overflow_by_outer(
    work: semantic_model.ClassificationWork, num_players: int
) -> jax.Array:
    """Check which observers ran out of space for the selected action.

    Group active interpretations by their outer observer. For each observer,
    report an existing view overflow or a focused, touching clue whose meaning
    could not fit in the available capacity.

    Args:
        work: Selected-action classification with shape [B, 1, V].
        num_players: Number P of physical observer seats.

    Returns:
        Boolean [B, P] failures. Active variants contribute existing view
        overflow or failed capacity analysis for a touched, focused action.
        Observers without applicable active variants contribute false.
    """
    # Collect failed allocations by observer before changing their meanings.
    variant = work.variants
    active = variant.pre.active.reshape(work.shape)[:, 0]
    outer = variant.pre.view.outer_observer.reshape(work.shape)[:, 0]
    players = jnp.arange(num_players, dtype=jnp.int8)
    applies = active[:, None, :] & (
        outer[:, None, :] == players[None, :, None]
    )
    focused = (
        variant.pre.focus_card_id.reshape(work.shape)[:, 0] >= 0
    ) & jnp.any(
        variant.pre.touched_card_mask.reshape(
            work.shape + (hsm_types.MAX_CARDS,)
        )[:, 0],
        axis=2,
    )
    capacity_ok = variant.analysis.capacity_ok.reshape(work.shape)[:, 0]
    view_overflow = variant.pre.view.capacity_overflow.reshape(work.shape)[
        :, 0
    ]
    return jnp.any(
        applies & (view_overflow | (focused & ~capacity_ok))[:, None], axis=2
    )


def _gather_selected_variant(
    tree: object,
    parent: jax.Array,
    batch_size: int,
    variants: int,
) -> object:
    """Choose one parent interpretation per game from a state tree.

    Visit each array in the flattened tree and restore its separate game and
    interpretation dimensions. Select the requested parent for each game and
    return the selected arrays in the same tree structure.

    Args:
        tree: PyTree whose array leaves have leading dimension B*V.
        parent: In-range selected parent indices shaped [B].
        batch_size: Number B of games represented in tree.
        variants: Number V of variants per game.

    Returns:
        The same PyTree structure with each array's first axis reduced to B,
        preserving trailing dimensions and non-array empty tree nodes.
    """
    # Gather each game's requested parent interpretation.
    batch = jnp.arange(batch_size, dtype=jnp.int32)

    def select(value: jax.Array) -> jax.Array:
        """Take one parent interpretation from each game's array values.

        Reshape the leading rows into games and interpretations while keeping
        the remaining dimensions. Use the captured parent index for each game to
        select its values.

        Args:
            value: Array shaped [B*V, ...] using the enclosing game/variant
                counts.

        Returns:
            An array shaped [B, ...] using the enclosing per-game parent
            indices.
        """
        # Select that parent while preserving every trailing fact dimension.
        reshaped = value.reshape((batch_size, variants) + value.shape[1:])
        return reshaped[batch, parent]

    return jax.tree.map(select, tree)


def advance_early_game(
    state: hsm_types.HSMState, transition: object
) -> hsm_types.HSMState:
    """End Early Game after an accepted discard of an unclued card.

    Read the transition's discarded_unclued flag for each game. Clear Early Game
    where that event occurred and keep its current value elsewhere, so a game
    that has left Early Game stays out of it.

    Args:
        state: Batched persistent state with early_game_active shaped [B].
        transition: Public transition with acceptance-gated discarded_unclued
            flags shaped [B].

    Returns:
        A new state whose Early Game flag is cleared for those discards and
        never reenabled. Other fields are retained; convention interpretations
        of the discarded card do not affect this public phase change.
    """
    # Use accepted public discards to update the opening phase.
    return state.replace(
        early_game_active=state.early_game_active
        & ~transition.discarded_unclued
    )


def _apply_clue_group(
    item: int,
    current: hsm_types.HSMState,
    *,
    work: semantic_model.ClassificationWork,
    flat_memberships: jax.Array,
    group_count: int,
    touch_identity_masks: jax.Array,
    filters: jax.Array,
    recipient_masks: jax.Array,
    follows: jax.Array,
    ordered: jax.Array,
    clue_group_id: jax.Array,
) -> hsm_types.HSMState:
    """Apply one clue meaning group using its parent interpretation.

    Read this group's ordered entry and identify its parent interpretation.
    Gather the parent's clue analysis, recipient identities, and touch
    identities. Apply the group's memberships and restrictions only for a valid
    entry with an active parent when the actor classified the action as
    following.

    Args:
        item: Scalar loop index into the final axis of ordered.
        clue_group_id: Shared persistent group ID for this accepted clue.
        current: Batched state carrying previous groups' updates.
        work: Selected-action classification with shape [B, 1, V].
        flat_memberships: Allocated uint32 child bitsets shaped [B, V*G].
        group_count: Number G of groups per parent variant.
        touch_identity_masks: Useful-touch masks shaped [B*V, G, H].
        filters: Focus identity filters shaped [B, V, G].
        recipient_masks: Recipient-hand support shaped [B*V, H].
        follows: Boolean parent-following flags shaped [B, V].
        ordered: Child indices shaped [B, MAX_OBSERVER_VARIANTS], with V*G
            sentinels for unused entries.

    Returns:
        A new state with this child's trusted facts inserted. Sentinel entries
        are disabled; storage failures are recorded for the caller's rollback.
        This function is the state-carry body of a bounded JAX fori_loop.
    """
    # Recover the group's parent before inserting its trusted meaning.
    batch_size, _, variants = work.shape
    batch = jnp.arange(batch_size, dtype=jnp.int32)
    candidate = ordered[:, item]
    valid = candidate < flat_memberships.shape[1]
    safe_candidate = jnp.where(valid, candidate, 0)
    parent = safe_candidate // group_count
    group = safe_candidate % group_count
    pre = _gather_selected_variant(
        work.variants.pre, parent, batch_size, variants
    )
    analysis = _gather_selected_variant(
        work.variants.analysis, parent, batch_size, variants
    )
    recipient = _gather_selected_variant(
        recipient_masks, parent, batch_size, variants
    )
    touches = _gather_selected_variant(
        touch_identity_masks, parent, batch_size, variants
    )
    return clue_update.apply_following_clue(
        current,
        pre,
        analysis,
        valid & follows[batch, parent],
        flat_memberships[batch, safe_candidate],
        touches[batch, group],
        filters[batch, parent, group],
        recipient,
        clue_group_id,
    )


def _insert_allocated_groups(state, ordered, candidate_count, apply):
    """Insert allocated meanings before returning to the persistent row limit.

    Args:
        state: Prepared state with allocated observer memberships.
        ordered: Sorted nonempty membership coordinates followed by sentinels.
        candidate_count: Sentinel identifying unused membership coordinates.
        apply: Function inserting one allocated group's accepted meanings.

    Returns:
        Original-width state, with overflow if the complete result cannot fit.
    """
    # Shared rows can be freed only after their last observer is updated.
    working = route_store.extend_routes(state, hsm_types.MAX_CONNECTION_LANES + 4)
    allocated_count = jnp.max(jnp.sum(ordered < candidate_count, axis=1))
    updated = jax.lax.fori_loop(0, allocated_count, apply, working)
    return route_store.fit_routes(updated, state.route_variant_bits.shape[1])


def _apply_following_views(
    state: hsm_types.HSMState,
    work: semantic_model.ClassificationWork,
    selected_accepted: jax.Array,
    selected_follows: jax.Array,
    topology: game_topology.Topology,
) -> hsm_types.HSMState:
    """Add a following clue's meanings to the participating views.

    Find the active observer views for the accepted action and use the same
    actor-level Follow decision in each view. Prepare their new clue
    interpretations, sort the nonempty meaning groups, and apply each group
    using its parent's analysis.

    Args:
        state: Batched state after existing Route lifecycle updates.
        work: Selected-action classification with shape [B, 1, V], including
            exact literal and semantic child projections.
        selected_accepted: Boolean authority acceptance flags shaped [B].
        selected_follows: Boolean actor-following decisions shaped [B].
        topology: Static geometry supplying the valid observer seat range.

    Returns:
        A new state after literal conditioning, atomic child allocation, and
        insertion of each allocated child's compact meanings. Inactive or
        invalid observers do not participate. Storage failures set overflow;
        the enclosing selected update decides whole-update rollback.
    """
    # Apply accepted Follow decisions to observer-safe clue groups.
    batch_size, _, variants = work.shape
    flat_pre = work.variants.pre
    flat_outer = flat_pre.view.outer_observer.astype(jnp.int32)
    flat_batch = jnp.repeat(jnp.arange(batch_size, dtype=jnp.int32), variants)
    valid_outer = (flat_outer >= 0) & (flat_outer < topology.num_players)
    retained = (state.variant_outer[:, :variants] >= 0).reshape(-1)
    flat_follows = selected_follows[flat_batch] & valid_outer & flat_pre.active & retained
    flat_accepted = (
        selected_accepted[flat_batch] & valid_outer & flat_pre.active & retained
    )
    clue_projection = work.variants.clue_projection
    follows = flat_follows.reshape(batch_size, variants)
    prepared, memberships, filters, recipient_masks, touch_identity_masks = (
        clue_update.prepare_following_clue_variants(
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
    )[:, : hsm_types.MAX_OBSERVER_VARIANTS]

    apply = functools.partial(
        _apply_clue_group,
        work=work,
        flat_memberships=flat_memberships,
        group_count=memberships.shape[2],
        touch_identity_masks=touch_identity_masks,
        filters=filters,
        recipient_masks=recipient_masks,
        follows=follows,
        ordered=ordered,
        clue_group_id=route_store.available_group_id(prepared),
    )
    return _insert_allocated_groups(prepared, ordered, candidate_count, apply)


def _advance_public_registry(state, transition, actor):
    """Advance public facts and retire disproved positive meanings.

    Args:
        state: Semantic state or its lifecycle-only rollback boundary.
        transition: Accepted public event and resulting literal hand knowledge.
        actor: Acting seats shaped [B].

    Returns:
        State with current stable cards and only publicly useful relationships.
    """
    # Both successful updates and rollbacks retain the same real card movement.
    advanced = observer_state.advance_variant_hands(
        state,
        actor=actor,
        removed_slot=transition.removed_slot,
        drew=transition.drawn_card_id >= 0,
        accepted=transition.accepted,
    ).replace(hand_card_ids=transition.next_hand_card_ids)
    advanced = observer_state.restrict_variant_guards(
        advanced, transition.owner_identity_masks
    )
    # Keep literal Trash identities in guards, but remove obsolete useful claims.
    unreachable = trash_semantics.unreachable_identity_mask(
        transition.public_fireworks, transition.public_discards
    )
    useful = transition.owner_identity_masks & ~unreachable[:, None, None]
    fact_masks = route_state.gather_card_values(
        advanced.hand_card_ids, useful, advanced.good_touch_card_id
    )
    advanced = observer_state.retain_good_touch_identities(
        advanced, fact_masks
    )
    return relationship_lifecycle.retract_impossible_routes(
        advanced, useful
    )


def advance_selected_registry(
    machine: semantic_model.HSM,
    state: hsm_types.HSMState,
    semantic: hsm_types.HSMState,
    lifecycle: hsm_types.HSMState,
    transition: object,
    actor: jax.Array,
    selected_legal: jax.Array,
    reset_mask: jax.Array,
    authority_after: object,
) -> hsm_types.HSMState:
    """Update current card locations and reset finished games.

    Move observer hand restrictions after the card leaves or a new card is
    drawn, then store the new card IDs. Clear meanings for removed cards, remove
    impossible Routes, and merge matching interpretations. Keep the old state
    for illegal actions and use fresh initialized state for reset games.

    Args:
        machine: HSM supplying static topology and Route capacity for resets.
        state: Original pre-transition state, retained for illegal selections.
        semantic: State after selected semantic and public lifecycle updates.
        lifecycle: Public lifecycle state before accepting new clue meanings.
        transition: Public transition with next hand IDs and owner knowledge.
        actor: Acting seats shaped [B].
        selected_legal: Boolean [B] flags accepting the advanced state.
        reset_mask: Boolean [B] flags requesting fresh state after advancement.
        authority_after: Authority boundary supplying initialization data for
            reset lanes; those lanes must already represent their new game.

    Returns:
        A new state with guard compaction, new hand IDs, public restrictions,
        removed-card cleanup, impossible-Route retraction, and variant merging.
        Illegal lanes keep state; reset lanes override either outcome with a
        fresh initialize_state projection from authority_after.
    """
    # Check complete support only after the real public boundary is available.
    advanced = _advance_public_registry(semantic, transition, actor)
    prepared = authority.prepare_action_boundary(
        advanced, authority_after, jnp.zeros((actor.shape[0], 1), jnp.int32),
        machine.topology,
    )
    advanced = route_support.retain_supported_routes(advanced, prepared)
    failed = advanced.capacity_overflow & ~semantic.capacity_overflow
    overflow = advanced.capacity_overflow
    # A new traversal failure rolls back the whole clue, retaining public facts.
    rollback = jax.lax.cond(
        jnp.any(failed),
        lambda: _advance_public_registry(lifecycle, transition, actor),
        lambda: advanced,
    )
    advanced = batching.select_lanes(failed, rollback, advanced).replace(
        capacity_overflow=overflow
    )
    # Once evidence and rollback are settled, retain only current dependencies.
    advanced = route_state.retire_completed_connections(advanced)
    advanced = observer_state.merge_variants(
        advanced, hsm_types.MAX_OBSERVER_VARIANTS
    )
    advanced = batching.select_lanes(selected_legal, advanced, state)
    reset_state = authority.initialize_state(
        authority_after, machine.topology, machine.route_capacity
    )
    return batching.select_lanes(reset_mask, reset_state, advanced)


def _retain_live_variants(
    state: hsm_types.HSMState, work: semantic_model.ClassificationWork
) -> hsm_types.HSMState:
    """Remove observer interpretations that the action check ruled out.

    Identify which stored interpretation slots are in use. Keep unused slots and
    interpretations still marked possible by the current projection, then clear
    the active interpretations that no longer have a valid meaning.

    Args:
        state: Batched state containing the classified observer variants.
        work: Selected-action classification with [B, V] variant_live flags.

    Returns:
        A new state with occupied but non-live variants and their memberships
        removed. Unoccupied slots and variants beyond work.shape[2] are kept.
    """
    # Remove interpretations whose current owner grounding is infeasible.
    live = state.variant_outer[:, : work.shape[2]] >= 0
    return observer_state.retain_variants(
        state, ~live | work.views.variant_live, work.shape[2]
    )


def prepare_selected_clue_state(
    state: hsm_types.HSMState,
    work: semantic_model.ClassificationWork,
    accepted: jax.Array,
) -> hsm_types.HSMState:
    """Keep accepted literal clue information after removing bad views.

    Remove observer interpretations already shown to be impossible. Select the
    active rows for accepted clue actions and retain their literal clue
    information, even when no convention meaning is added.

    Args:
        state: Batched state at the classified selected-action boundary.
        work: Selected-action classification with shape [B, 1, V].
        accepted: Boolean authority acceptance flags shaped [B].

    Returns:
        A new state with infeasible existing observers reclaimed and literal
        clue guards applied through retain_literal_clue_knowledge. Accepted,
        active clue rows control retraction; no semantic child is allocated.
    """
    # Check selected clue storage before retaining any partial meaning.
    pre = work.variants.pre
    accepted_rows = jnp.broadcast_to(
        accepted[:, None], work.views.variant_active.shape
    ).reshape(-1)
    clues = accepted_rows & pre.active & (pre.action_kind >= 2)
    # Resolve the original cohort before new clue guards can create child rows.
    passed = finesse_resolution.passed_clue_state(state, work.views, work.response)
    applies = jnp.any(clues.reshape(work.views.variant_active.shape), axis=1)
    original = batching.select_lanes(applies, passed, state)
    prepared, _ = clue_update.retain_literal_clue_knowledge(
        _retain_live_variants(original, work),
        pre,
        work.variants.clue_projection,
        clues,
        state.hand_card_ids.shape[0],
    )
    return prepared


def selected_lifecycle(
    state: hsm_types.HSMState,
    work: semantic_model.ClassificationWork,
    transition: object,
    *,
    resolve_response: bool = True,
) -> tuple[hsm_types.HSMState, hsm_types.PreAction, jax.Array]:
    """Advance existing Routes and Early Game for the selected action.

    Read the common actor and action fields from the first interpretation in
    each game. Remove impossible interpretations, update Routes using each
    view's selected candidates, and end Early Game when the public transition
    calls for it. Return the updated state and the selected action fields.
    Establish deferred same-owner obligations from their original complete proof
    before returning the surviving connections.

    Args:
        state: Batched state at the selected-action boundary.
        work: Selected-action classification with shape [B, 1, V], including
            effective candidates and feasible variant flags.
        transition: Public consequences of that selected authority step.
        resolve_response: Whether this is the original cohort's response proof.
            False advances an already prepared clue bank without proving again.

    Returns:
        A tuple (lifecycle_state, selected_pre, parents). lifecycle_state removes
        infeasible variants and updates Route lifecycle and Early Game.
        selected_pre is a PreAction with [B] rows gathered from variant zero
        for its variant-independent action fields; its view need not be active.
        parents maps response children to their original evidence rows.
    """
    # Reuse classification's observer facts for the real transition.
    batch_size = state.hand_card_ids.shape[0]
    selected_pre = _gather_selected_variant(
        work.variants.pre,
        jnp.zeros((batch_size,), dtype=jnp.int32),
        batch_size,
        work.shape[2],
    )
    working = _retain_live_variants(state, work)
    parents = jnp.broadcast_to(
        jnp.arange(work.shape[2]), (batch_size, work.shape[2])
    )
    # Resolve once, before public progress or clue refinement changes the cohort.
    if resolve_response:
        eligible = deferred_finesse.eligible_routes(
            state, work.views, selected_pre, transition
        )
        evidence, overflow = response_queries.deferred_suppliers(
            state, work.views, eligible, (selected_pre.actor, selected_pre.card_id)
        )
        working, parents = finesse_resolution.resolve_responses(
            working, work.views, work.response,
            selected_pre.action_kind, selected_pre.card_id, transition,
        )
    lifecycle = relationship_lifecycle.advance_route_lifecycle(
        working,
        selected_pre.actor,
        selected_pre.action_kind,
        selected_pre.card_id,
        transition,
        _response_parent_values(work.views.effective_route_indices, parents),
        _response_parent_values(work.views.variant_active, parents)
        & (working.variant_outer[:, :work.shape[2]] >= 0),
        jax.tree.map(lambda value: _response_parent_values(value, parents), work.response),
    )
    if resolve_response:
        lifecycle = deferred_finesse.establish(
            state, lifecycle, parents, evidence, overflow, transition
        )
    lifecycle = advance_early_game(lifecycle, transition)
    return lifecycle, selected_pre, parents


def _response_parent_values(values, parents):
    """Read original observer evidence for each retained response child.

    Args:
        values: Original boundary evidence with leading game and variant axes.
        parents: Original parent row for each current observer variant.

    Returns:
        Evidence in the new row order, preserving each child's original proof.
    """
    # Children inherit evidence from their exact parent, not merely its observer.
    return values[jnp.arange(parents.shape[0])[:, None], parents]


def _meaning_lifecycle(state, work, transition, original_lifecycle, original_parents):
    """Reuse original card responses while preserving prepared clue guards.

    Args:
        state: Prepared or refined bank aligned with the current evidence.
        work: Current selected-action evidence on this bank's observer rows.
        transition: Accepted public action and revealed identity.
        original_lifecycle: Original response and lifecycle result, or None.
        original_parents: Original response-child mapping when reusing lifecycle.

    Returns:
        Lifecycle state, selected action, and corresponding evidence-parent rows.
    """
    # Standalone callers still resolve their original response here.
    if original_lifecycle is None:
        return selected_lifecycle(state, work, transition)

    # Clues retain their freshly prepared guards and need only public progress.
    lifecycle, selected_pre, parents = selected_lifecycle(
        state, work, transition, resolve_response=False
    )
    cards = selected_pre.action_kind < int(hsm_types.ActionKind.REVEAL_COLOR)
    lifecycle = batching.select_lanes(cards, original_lifecycle, lifecycle)
    parents = jnp.where(cards[:, None], original_parents, parents)
    return lifecycle, selected_pre, parents


def advance_selected_meanings(
    state: hsm_types.HSMState,
    work: semantic_model.ClassificationWork,
    transition: object,
    topology: game_topology.Topology,
    variant_limit: int,
    *,
    original_lifecycle: hsm_types.HSMState | None = None,
    original_parents: jax.Array | None = None,
) -> tuple[hsm_types.HSMState, jax.Array, jax.Array]:
    """Apply selected-action meanings and record any capacity failure.

    Advance existing Routes and Early Game, then add accepted following-clue
    meanings and restrict interpretations using the revealed card. Check all
    observers for capacity failures. If the update cannot fit, keep only the
    lifecycle changes and retain a sticky Capacity Overflow flag.

    Args:
        state: Batched pre-transition state aligned with work.
        work: Selected-action classification with shape [B, 1, V].
        transition: Public consequences of the actual selected action.
        topology: Static game geometry matching work and state.
        variant_limit: Number V of observer frames in the reveal projection.
        original_lifecycle: Optional original response result to reuse for card
            actions; clue banks already passed the original response before
            their literal guards were prepared.
        original_parents: Original response-child mapping, required when
            original_lifecycle is supplied.

    Returns:
        A tuple (semantic_state, actor, allocation_failed). actor is int32 [B]
        and allocation_failed is boolean [B]. The state includes public
        lifecycle, trusted clue insertion, and reveal conditioning. Any new
        allocation or classification capacity failure rolls semantic updates
        back to the public lifecycle state for that game and sets sticky
        overflow. Hand registry advancement and resets are handled separately.
    """
    # Retain trusted meanings and roll back incomplete allocations.
    lifecycle, selected_pre, parents = _meaning_lifecycle(
        state, work, transition, original_lifecycle, original_parents
    )
    actor = selected_pre.actor.astype(jnp.int32)
    outer_overflow = _overflow_by_outer(work, topology.num_players)
    semantic = _apply_following_views(
        lifecycle,
        work,
        transition.accepted,
        work.result.follows[:, 0],
        topology,
    )
    semantic = observer_state.condition_revealed_variants(
        semantic,
        actor=actor,
        removed_slot=transition.removed_slot,
        revealed_identity=transition.revealed_identity,
        accepted=transition.accepted,
        observer_domains=_response_parent_values(
            work.views.grounding.observer_domains, parents
        ),
        variant_limit=variant_limit,
    )
    allocation_failed = (
        (semantic.capacity_overflow & ~state.capacity_overflow)
        | work.result.capacity_overflow[:, 0]
        | jnp.any(outer_overflow, axis=1)
    )
    semantic = batching.select_lanes(
        ~allocation_failed, semantic, lifecycle
    ).replace(capacity_overflow=state.capacity_overflow | allocation_failed)
    return semantic, actor, allocation_failed
