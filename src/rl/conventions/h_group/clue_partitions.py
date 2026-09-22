# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Split observer possibilities when a clue's meaning depends on a card.

Find the card-identity tests that can change a side touch or connection. The
selected scheduler searches those choices and supplies complete clue proofs;
retain the accepted children only where they fit. Shapes use B games, V original
variants, P players, H hand slots, Q identity tests, and N=B*V rows. Each game
has MAX_OBSERVER_VARIANTS available child slots.
"""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp

from rl.conventions.h_group import batching
from rl.conventions.h_group import clue_analysis
from rl.conventions.h_group import connection_semantics
from rl.conventions.h_group import established_connections
from rl.conventions.h_group import good_touch_semantics
from rl.conventions.h_group import hsm_types
from rl.conventions.h_group import mask_reductions
from rl.conventions.h_group import observer_state


class _CluePredicates(NamedTuple):
    """Store card-identity tests that may change a clue's meaning.

    List the side-touch and prerequisite identities to test. Mark the observer's
    hand slots relevant to each test in eligible, and use enabled to limit the
    work to accepted outside-observer clue rows.

    Attributes:
        identities: Packed masks [B, V, Q] for side identities and
            prerequisites.
        eligible: Boolean [B, V, Q, H] observer slots eligible for each test.
        enabled: Boolean [B, V] outside-observer rows for giver-approved clues.
    """

    identities: jax.Array
    eligible: jax.Array
    enabled: jax.Array


class _ChildPlan(NamedTuple):
    """Store proposed child-hand restrictions before saving them.

    Keep each original parent's proposed guards and the flags marking which
    children to retain. Mark games without enough shared variant space in
    failed. Let the planner check these guards in temporary state before saving
    any children.

    Attributes:
        guards: Packed masks [B, V, MAX_OBSERVER_VARIANTS, H] by original parent
            and child. Entries whose valid bit is false have no meaning.
        valid: Boolean [B, V, MAX_OBSERVER_VARIANTS] retained children.
        failed: Boolean [B] indicating insufficient shared variant capacity.
    """

    guards: jax.Array
    valid: jax.Array
    failed: jax.Array


class _PartitionInputs(NamedTuple):
    """Store original clue data for suspended child-meaning checks.

    Collect the original state, observer views, identity tests, and selected
    parents so every fresh proof uses the same original row mapping.

    Attributes:
        state: Immutable pre-clue HSMState for B games.
        views: Safe original observer projections with leading axes [B, V].
        predicates: Identity tests and eligible slots in the original variants.
        projection: Original focus groups and literal constraints with N rows.
        selected: Boolean [B, V] original parents needing guard refinement.
    """

    state: hsm_types.HSMState
    views: hsm_types.SafeProjection
    predicates: _CluePredicates
    projection: hsm_types.CluePromiseProjection
    selected: jax.Array


def _connection_predicates(
    pre: hsm_types.PreAction,
    analysis: clue_analysis.ClueAnalysis,
    cards: jax.Array,
    gotten: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Find prerequisite identities and observer cards worth testing.

    Read prerequisites from connection plans supported by the clue's focus.
    Allow tests on cards that already count as clued. A possible blind stage
    also tests original finesse positions before its supplier is established.

    Args:
        pre: Selected clue facts with N flattened observer rows.
        analysis: Unconditioned clue evidence with compact prerequisite plans.
        cards: Int Stable Card IDs [N, H] in each outer observer's hand.
        gotten: Boolean [N, H] cards already touched by a clue.

    Returns:
        A tuple of packed prerequisite masks [N, L * K] and eligible observer
        slots [N, L * K, H], where L is the compact focus-lane count and K the
        prerequisite-stage count. Gotten cards may satisfy any stage; blind
        cards are tested only at their planned stage. Unsupported focus lanes
        contribute zero predicates.
    """
    plan = analysis.connection_plan
    supported = (plan.identity_mask & pre.focus_visible_identity_mask[:, None]) != 0
    # Established-only correlations are already retained by the shared group
    # compiler. Mixed response plans still need their existing guard questions.
    supported &= ~established_connections.only_established(plan)[:, None]
    masks = jnp.where(supported[..., None], plan.prerequisite_masks, jnp.uint32(0))
    # Complete group choices already constrain a Prompt's original suppliers.
    # Splitting their complement would invent a competing blind interpretation.
    masks = jnp.where(
        plan.prerequisite_kinds == int(hsm_types.RouteKind.PROMPT), 0, masks
    )
    identities = masks.reshape(masks.shape[0], -1)
    # A guard can establish a missing supplier, so ask about original positions
    # even when an unrefined lane has no complete solution yet.
    candidate_cards, _, candidate_valid = connection_semantics.finesse_positions(
        pre.view
    )
    row = jnp.arange(cards.shape[0])
    outer = jnp.clip(pre.view.outer_observer, 0, candidate_cards.shape[1] - 1)
    players = candidate_cards.shape[1]
    distance = (outer - pre.actor) % players
    between = (distance > 0) & (distance < (pre.target_player - pre.actor) % players)
    finesse = cards == candidate_cards[row, outer, None]
    finesse &= (candidate_valid[row, outer] & between)[:, None]
    kinds = plan.prerequisite_kinds
    stages = connection_semantics.finesse_stage_eligibility(
        plan.prerequisite_masks != 0, kinds == int(hsm_types.RouteKind.PLAY)
    )
    # Deferred owner choices remain attached to their public response conditions.
    stages &= kinds != int(hsm_types.RouteKind.CONDITIONAL_FINESSE)
    eligible = gotten[:, None] | (
        stages.reshape(identities.shape)[..., None] & finesse[:, None]
    )
    return identities, eligible


def _clue_predicates(
    views: hsm_types.SafeProjection,
    pre: hsm_types.PreAction,
    analysis: clue_analysis.ClueAnalysis,
    enabled: jax.Array,
) -> _CluePredicates:
    """Collect card tests for side touches and connection prerequisites.

    Read new non-Trash side touches and collect the identities they could have.
    Match those identities to the observer's clued cards, add the connection
    tests, and reshape the results by game and variant. Enable only active clues
    where the outer observer is not the recipient.

    Args:
        views: Safe projections with leading axes [B, V].
        pre: Selected clue facts flattened to N = B * V rows.
        analysis: Unconditioned clue evidence aligned with pre.
        enabled: Boolean [B] games whose giver accepted the original clue.

    Returns:
        Predicate masks [B, V, Q], eligible slots [B, V, Q, H], and enabled
        parents [B, V]. Q combines 25 possible side identities with the compact
        prerequisite lanes. Receiver variants and non-clue rows are disabled.
    """
    # Combine side-touch questions with the clue's established dependencies.
    batch_size, variants = views.variant_active.shape
    hand_size = views.hand_card_ids.shape[-1]
    geometry = good_touch_semantics.selected_clue_geometry(pre.view, pre)
    side = geometry.newly_touched & (geometry.card_ids != pre.focus_card_id[:, None])
    side &= ~analysis.good_touch.known_trash_by_card
    relevant = mask_reductions.union(
        jnp.where(side, geometry.recipient_identity_masks, jnp.uint32(0)),
        axis=-1,
    )
    identities = jnp.where(
        (relevant[:, None] & hsm_types.IDENTITY_BITS) != 0,
        hsm_types.IDENTITY_BITS,
        jnp.uint32(0),
    )
    row = jnp.arange(pre.active.shape[0])
    outer = jnp.clip(pre.view.outer_observer, 0, views.hand_card_ids.shape[2] - 1)
    cards = pre.view.hand_card_ids[row, outer]
    gotten = (cards >= 0) & pre.view.gotten[
        row[:, None], jnp.clip(cards, 0, hsm_types.MAX_CARDS - 1)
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


def _allocate_children(
    state: hsm_types.HSMState, plan: _ChildPlan, selected: jax.Array
) -> tuple[hsm_types.HSMState, jax.Array]:
    """Save the selected parents' planned children in observer storage.

    Pass the planned guard masks and valid-child flags to the shared variant
    allocator. It returns updated state and the exact child membership bits,
    preserving a game's existing storage if the whole allocation does not fit.

    Args:
        state: Original HSMState for B games.
        plan: Child guards and validity indexed by original parent.
        selected: Boolean [B, V] parents whose children should be allocated.

    Returns:
        A tuple containing the resulting state and uint32 child memberships [B,
        V, MAX_OBSERVER_VARIANTS]. Membership bits identify the allocated
        storage rows. Capacity failure is recorded atomically in the returned
        state; the input state is unchanged.
    """
    # Allocate the complete plan together so a failed allocation stays atomic.
    return observer_state.split_all_variants_with_membership(
        state,
        partition_guard_masks=plan.guards,
        partition_valid=plan.valid,
        selected_parents=selected,
    )


def _single_parent_outers(inputs: _PartitionInputs) -> jax.Array:
    """Check whether each selected observer has just one active parent.

    Count active variants with the same outer observer as each original row.
    Return true for a game only when every selected parent belongs to an
    observer with exactly one active variant.

    Args:
        inputs: Original projections and boolean [B, V] selected parents.

    Returns:
        Boolean [B] allowing a packed proof only when every selected observer
        has exactly one active parent. Games with no selection also pass.
    """
    # A shared proof is safe only when each selected observer has one parent.
    outer = inputs.views.outer_observer
    same_outer = outer[:, :, None] == outer[:, None, :]
    count = jnp.sum(same_outer & inputs.views.variant_active[:, None], axis=-1)
    return jnp.all(~inputs.selected | (count == 1), axis=-1)


def _validate_packed_children(
    inputs: _PartitionInputs,
    plan: _ChildPlan,
    enabled: jax.Array,
    memberships: jax.Array,
    meaning: hsm_types.ClueMeaningValidity,
) -> _ChildPlan:
    """Keep planned children whose meanings survive a combined check.

    Read the temporary allocation's evaluated child meanings. Map accepted
    child bits back to the parent lists and remove
    rejected children. If a selected parent loses every child, restore its
    original guard as a literal-only result.

    Args:
        inputs: Original state and a validator for all allocated scratch rows.
        plan: Complete physically feasible children for independent parents.
        enabled: Boolean [B] games eligible for the packed validation path.
        memberships: Exact child membership bits in the temporary allocation.
        meaning: Fresh validity and overflow flags for those temporary rows.

    Returns:
        A plan retaining semantically accepted children. A selected parent with
        no accepted meaning keeps its original literal guard as child 0.
        Existing failure flags and unselected parents are retained. Scratch
        allocation does not modify inputs.state.
    """
    # Filter exactly the allocated rows checked with their own fresh promises.
    selected = inputs.selected & enabled[:, None]
    bits = jnp.left_shift(
        jnp.uint32(1),
        jnp.arange(hsm_types.MAX_OBSERVER_VARIANTS, dtype=jnp.uint32),
    )
    accepted_bits = mask_reductions.union(
        jnp.where(meaning.valid, bits, jnp.uint32(0)), axis=-1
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
    failed = plan.failed | (enabled & jnp.any(meaning.capacity_overflow, axis=-1))
    return _ChildPlan(guards, valid, failed)


def clue_meaning_validity(evidence: object) -> hsm_types.ClueMeaningValidity:
    """Reduce fresh clue evidence to observer validity and proof overflow.

    Args:
        evidence: Conditional clue evidence for the exact evaluated state.

    Returns:
        Validity and overflow arrays shaped [B, V].
    """
    # A rejected meaning and an incomplete proof must remain distinguishable.
    shape = evidence.views.variant_active.shape
    valid = evidence.projection.valid.reshape(shape + (-1,))
    overflow = evidence.projection.capacity_overflow.reshape(shape)
    return hsm_types.ClueMeaningValidity(
        jnp.any(valid, axis=-1), overflow | evidence.views.capacity_overflow
    )


def _finish_packed_refinement(
    meaning,
    *,
    inputs,
    physical,
    packed,
    memberships,
    streamed,
    rollback_state,
):
    """Combine completed proofs, allocate children, and roll back failed games.

    Args:
        meaning: Fresh validity and overflow for packed scratch rows.
        inputs: Original state, witnesses, and selected parents.
        physical: Independent parents' physically feasible children.
        packed: Boolean [B] games using the packed proof.
        memberships: Child rows in the evaluated temporary allocation.
        streamed: Already validated original-bank child plan.
        rollback_state: Original pre-action state for atomic failure recovery.

    Returns:
        Exact state for final evaluation and allocation-failure flags [B].
    """
    # Both proofs are complete; no semantic work is repeated during allocation.
    validated = jax.lax.cond(
        jnp.any(packed),
        lambda: _validate_packed_children(
            inputs, physical, packed, memberships, meaning
        ),
        lambda: physical,
    )
    plan = batching.select_lanes(packed, validated, streamed)
    refined, _ = _allocate_children(
        inputs.state, plan, inputs.selected & ~plan.failed[:, None]
    )
    refined = refined.replace(capacity_overflow=refined.capacity_overflow | plan.failed)
    failed = refined.capacity_overflow & ~rollback_state.capacity_overflow
    return batching.select_lanes(~failed, refined, rollback_state), failed
