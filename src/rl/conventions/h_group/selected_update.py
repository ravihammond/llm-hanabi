# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Update convention state after the one action actually taken.

Advance existing Routes and Early Game, retain accepted clue information, and
add the meanings of following clues. Update card locations and observer
interpretations, keep Capacity Overflow when an update cannot fit, and replace
finished games with reset state.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp

from rl.conventions.h_group import authority
from rl.conventions.h_group import batching
from rl.conventions.h_group import clue_storage
from rl.conventions.h_group import clue_update
from rl.conventions.h_group import conditional_response
from rl.conventions.h_group import deferred_finesse
from rl.conventions.h_group import discard_semantics
from rl.conventions.h_group import constraint_propagation
from rl.conventions.h_group import game_topology
from rl.conventions.h_group import hsm_types
from rl.conventions.h_group import identity_relationships
from rl.conventions.h_group import observer_state
from rl.conventions.h_group import relationship_lifecycle
from rl.conventions.h_group import route_constraints
from rl.conventions.h_group import response_queries
from rl.conventions.h_group import response_resolution
from rl.conventions.h_group import route_state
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
    return clue_storage.insert_clue(
        state, flat_pre, work.variants.analysis, work.variants.clue_projection,
        flat_accepted, flat_follows,
    )


def _advance_public_registry(state, transition, actor):
    """Advance public facts without erasing identities whose roles expire.

    Args:
        state: Semantic state or its lifecycle-only rollback boundary.
        transition: Accepted public event and resulting literal hand knowledge.
        actor: Acting seats shaped [B].

    Returns:
        State with current stable cards, retained identities, and live roles.
    """
    # Both successful updates and rollbacks retain the same real card movement.
    state = identity_relationships.condition_revealed(state, transition)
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
    advanced = observer_state.retain_revealed_constant(advanced, transition)
    # Keep literal Trash identities in guards, but remove obsolete useful claims.
    unreachable = trash_semantics.unreachable_identity_mask(
        transition.public_fireworks, transition.public_discards
    )
    fact_masks = route_state.gather_card_values(
        advanced.hand_card_ids, transition.owner_identity_masks,
        advanced.good_touch_card_id,
    )
    # Removed suppliers remain exact public constants only while a frozen
    # relation still needs their original position and observer membership.
    constants = observer_state.retained_public_constants(advanced)
    cards = jnp.clip(advanced.good_touch_card_id, 0, hsm_types.MAX_CARDS - 1)
    fact_masks |= jnp.take_along_axis(constants, cards, axis=1)
    advanced = observer_state.retain_good_touch_identities(
        advanced, fact_masks, fact_masks & ~unreachable[:, None]
    )
    advanced = relationship_lifecycle.retire_public_roles(
        advanced, transition.public_fireworks, transition.public_discards
    )
    advanced = relationship_lifecycle.retract_impossible_routes(
        advanced, transition.owner_identity_masks
    )
    return observer_state.reclaim_public_constants(advanced)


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
    # Propagate only after real reveals and hand movement have conditioned records.
    advanced = _advance_public_registry(semantic, transition, actor)
    advanced = _retain_current_routes(advanced, semantic, lifecycle, transition, actor,
                                     authority_after, machine.topology)
    advanced = constraint_propagation.advance(
        advanced, transition.owner_identity_masks,
        authority._pack_identities(authority_after.player_hands),
    )
    # Existing support cleanup and optional inference are settled before retirement.
    advanced = route_state.retire_completed_connections(advanced)
    advanced = observer_state.merge_variants(
        advanced, hsm_types.MAX_OBSERVER_VARIANTS
    )
    # Complete support may retire another relation after literal retraction.
    # Release its public constants only after observer memberships are settled.
    advanced = observer_state.reclaim_public_constants(advanced)
    advanced = batching.select_lanes(selected_legal, advanced, state)
    reset_state = authority.initialize_state(
        authority_after, machine.topology, machine.route_capacity
    )
    # Reset clears evidence within the caller's existing storage geometry.
    # Lane selection must neither expand a short bank nor broadcast its records.
    reset_state = reset_state.replace(relation_words=jnp.zeros_like(state.relation_words))
    return batching.select_lanes(reset_mask, reset_state, advanced)


def _retain_current_routes(advanced, semantic, lifecycle, transition, actor,
                          authority_after, topology):
    """Keep the original post-action support cleanup and atomic rollback.

    Args:
        advanced: State after the real public transition.
        semantic: Pre-registry state including accepted new meanings.
        lifecycle: Public-only rollback state before new meanings.
        transition: Real public event and literal card knowledge.
        actor: Acting seats for the hand movement.
        authority_after: Actual post-action authority boundary.
        topology: Static game geometry.

    Returns:
        The original supported bank, or its public-only rollback on overflow.
        This existing exact cleanup is separate from bounded new inference.
    """
    prepared = authority.prepare_action_boundary(
        advanced, authority_after, jnp.zeros((actor.shape[0], 1), jnp.int32), topology,
    )
    advanced = route_support.retain_supported_routes(advanced, prepared)
    failed = advanced.capacity_overflow & ~semantic.capacity_overflow
    overflow = advanced.capacity_overflow
    rollback = jax.lax.cond(
        jnp.any(failed),
        lambda: _advance_public_registry(lifecycle, transition, actor),
        lambda: advanced,
    )
    return batching.select_lanes(failed, rollback, advanced).replace(
        capacity_overflow=overflow
    )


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
    passed = response_resolution.passed_clue_state(state, work.views, work.response)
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


def _resolve_original_responses(state, working, work, selected_pre, transition):
    """Share original response proofs before either result changes observer rows.

    Args:
        state: Original bank for deferred supplier evidence.
        working: Live-retained bank for ordinary response evidence.
        work: Original selected-action classification and matching witnesses.
        selected_pre: Selected actor, action kind, and original card IDs.
        transition: Accepted real public event.

    Returns:
        Response state, original parents, deferred candidates, deferred overflow,
        and effective supplier indices for the explicit response alternatives.
    """
    # Requests retain their own bank even though they share one matching callsite.
    eligible = deferred_finesse.eligible_routes(state, work.views, selected_pre, transition)
    # Preserve the original epistemic premise before an explicit conditional
    # branch can appear to be an already established response obligation.
    original_plan = response_resolution.prepare_responses(
        working, work.views, work.response, selected_pre.action_kind,
        selected_pre.card_id, transition,
    )
    working, views = conditional_response.expand_answered_alternatives(
        working, work.views, selected_pre, transition, work.result.follows[:, 0]
    )
    plan = response_resolution.prepare_responses(
        working, views, work.response, selected_pre.action_kind,
        selected_pre.card_id, transition,
    )
    proof, deferred = response_queries.prove_responses(
        state, working, views, plan.supports, plan.needs_proof, eligible,
        (selected_pre.actor, selected_pre.card_id),
    )
    resolved, parents = response_resolution.apply_responses(
        working, views, plan, proof,
        conditional_identity=plan.needs_proof & ~original_plan.needs_proof,
    )
    # Supplier overflow remains separate until public route lifecycle has advanced.
    return resolved, parents, *deferred, views.effective_route_indices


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
    selected_pre = clue_storage.select_parent(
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
    response_indices = work.views.effective_route_indices
    if resolve_response:
        working, parents, evidence, overflow, response_indices = _resolve_original_responses(
            state, working, work, selected_pre, transition
        )
    working = route_constraints.freeze_before_transition(
        working, selected_pre.view.public_fireworks,
        selected_pre.view.public_discards, transition,
    )
    lifecycle = relationship_lifecycle.advance_route_lifecycle(
        working,
        selected_pre.actor,
        selected_pre.action_kind,
        selected_pre.card_id,
        transition,
        _response_parent_values(response_indices, parents),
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
    # Infer from original knowledge, then keep the deduction through real removal.
    inferred = discard_semantics.retain_discard_evidence(state, work, transition)
    # Optional inference cannot rewrite the action's original verdict. A full
    # relationship bank skips this whole deduction while retaining old evidence.
    inference_failed = inferred.capacity_overflow & ~state.capacity_overflow
    semantic = semantic.replace(
        relation_words=jnp.where(
            inference_failed[:, None, None], state.relation_words, inferred.relation_words
        ),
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
