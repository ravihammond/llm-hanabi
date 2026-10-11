# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Find possible card identities from literal clues and kept conventions.

Assign identities using only clues and remaining card copies, then add hand
restrictions and kept H-group promises. Check which assignments still work and
build card notes. Use project_beliefs to get the combined result. Keep literal
knowledge separately so it remains available when a convention interpretation
fails.

Use B games, V stored observer variants, P players, H hand slots, and C =
MAX_CARDS Stable Card IDs to read the array shapes. Place the outer observer's
hand before the modeled player's hand in a joint frame of 2H slots; use only the
first half for equal owners. Return new values without changing input arrays.
"""

from __future__ import annotations

import functools
from typing import NamedTuple

import jax
import jax.numpy as jnp

from rl.conventions.h_group import (
    card_notes,
    conditional_finesse,
    convention_trash,
    copy_grounding,
    grouped_grounding,
    grouped_query_cache,
    hsm_types,
    identity_coverage,
    identity_masks,
    owner_grounding,
    promise_frames,
    promise_preparation,
    route_projection,
    trash_semantics,
)


class _PreparedLiteralBoundary(NamedTuple):
    """Keep literal assignments indexed by physical seats, before variants.

    Attributes:
        frames: Literal assignment inputs for each observer-owner pair.
        grounded: Exact literal support and witnesses on those same pairs.
        unreachable: Identities made unreachable by the public board.
        playable: Identities immediately playable on the public board.
    """

    frames: promise_frames.AssignmentFrames
    grounded: copy_grounding.GroundedDomains
    unreachable: jax.Array
    playable: jax.Array


class _OwnerBeliefs(NamedTuple):
    """Store possible identities, card notes, and Routes for each owner.

    Keep literal card support separate from support after convention promises.
    It also stores which observer variants remain possible and which Route
    candidates are currently supported.

    Attributes:
        grounded: Literal identity masks shaped [B, V, P, H].
        semantic: Trusted identity masks on the same hand coordinates.
        feasible: Stored-and-feasible outer-observer flags shaped [B, V].
        notes: Concrete meanings and response readiness on the hand coordinates.
        effective_indices: Supported candidate indices shaped [B, V, routes].
        conditional_finesses: Paired conditional responders and earlier cards.
        capacity_overflow: Incomplete conditional repair for each observer row.
    """

    grounded: jax.Array
    semantic: jax.Array
    feasible: jax.Array
    notes: hsm_types.CardNoteProjection
    effective_indices: jax.Array
    conditional_finesses: hsm_types.ConditionalFinesseProjection
    capacity_overflow: jax.Array


def scatter_hand_values(
    hand_card_ids: jax.Array,
    values: jax.Array,
    *,
    fill: int | bool,
) -> jax.Array:
    """Put hand-slot values at their Stable Card IDs.

    Flatten the player and slot axes within each game and create a Stable Card
    array filled with the requested default. Write each supplied hand value at
    its card ID and return the updated array.

    Args:
        hand_card_ids: Integer indices shaped [B, P, H]. JAX indexing applies,
            including negative-index wrapping and dropping out-of-range updates.
        values: Values with the same shape as hand_card_ids.
        fill: Initial value for Stable Card IDs receiving no update.

    Returns:
        An array shaped [B, C], preserving values.dtype. Multiple updates to one
        index follow JAX scatter-set semantics; inputs remain unchanged.
    """
    # Move current hand facts onto stable card IDs without changing owners.
    batch_size = hand_card_ids.shape[0]
    cards = hand_card_ids.reshape(batch_size, -1)
    flat_values = values.reshape(batch_size, -1)
    result = jnp.full(
        (batch_size, hsm_types.MAX_CARDS), fill, dtype=values.dtype
    )
    batch = jnp.arange(batch_size, dtype=jnp.int32)[:, None]
    return result.at[batch, cards].set(flat_values, mode="drop")


def _physical_counts_by_owner(physical_domains: jax.Array) -> jax.Array:
    """Count each actual card identity in each player's hand.

    Compare every packed card mask with the 25 single-identity bits. Sum matches
    over hand slots, counting only cards whose mask contains exactly that one
    identity.

    Args:
        physical_domains: Packed identity masks shaped [B, P, H]; only singleton
            masks contribute a count.

    Returns:
        Int8 copy counts shaped [B, P, 25].
    """
    # Count visible identities once for each physical hand.
    membership = physical_domains[..., None] == hsm_types.IDENTITY_BITS
    return jnp.sum(membership, axis=2, dtype=jnp.int8)


def _literal_frame_grid(
    state: hsm_types.HSMState,
    owner_domains: jax.Array,
    physical_domains: jax.Array,
    public_capacities: jax.Array,
) -> promise_frames.AssignmentFrames:
    """Build the cards and copy limits for every observer-owner pair.

    Place the observer's hand before the modeled owner's hand, omitting the
    second hand when both owners are the same. Start from literal card knowledge
    and subtract copies visible in all other hands from the available-copy
    limits.

    Args:
        state: HSMState whose current hand card IDs have shape [B, P, H].
        owner_domains: Literal owner identity masks shaped [B, P, H].
        physical_domains: Exact physical identity masks shaped [B, P, H].
        public_capacities: Copies not publicly used, shaped [B, 25].

    Returns:
        AssignmentFrames indexed [B, outer_observer, modeled_owner]. Each frame
        has 2H cards and excludes outside visible hands from its capacities.
        Equal outer and modeled owners leave the second hand half invalid.
    """
    # Build each pair of hidden hands while subtracting outside visible copies.
    batch_size, num_players, hand_size = state.hand_card_ids.shape
    shape = (batch_size, num_players, num_players, hand_size)
    outer_cards = jnp.broadcast_to(state.hand_card_ids[:, :, None], shape)
    owner_cards = jnp.broadcast_to(state.hand_card_ids[:, None], shape)
    outer_domains = jnp.broadcast_to(owner_domains[:, :, None], shape)
    modeled_domains = jnp.broadcast_to(owner_domains[:, None], shape)
    players = jnp.arange(num_players, dtype=jnp.int8)
    distinct = players[None, :, None] != players[None, None, :]
    distinct = jnp.broadcast_to(distinct, shape[:-1])
    valid = jnp.concatenate(
        (outer_cards >= 0, distinct[..., None] & (owner_cards >= 0)), axis=-1
    )
    domains = jnp.concatenate((outer_domains, modeled_domains), axis=-1)
    counts = _physical_counts_by_owner(physical_domains)
    visible = jnp.sum(counts, axis=1, dtype=jnp.int8)[:, None, None]
    visible -= counts[:, :, None]
    visible -= jnp.where(distinct[..., None], counts[:, None], jnp.int8(0))
    capacities = jnp.maximum(
        public_capacities[:, None, None] - visible, jnp.int8(0)
    )
    return promise_frames.AssignmentFrames(
        domains, valid, capacities, outer_cards, owner_cards, distinct
    )


def _gather_outer(values: jax.Array, outer: jax.Array) -> jax.Array:
    """Read observer-indexed values for each stored variant.

    Use each variant's observer seat to select a row from the supplied values.
    Clip unused observer indices for the lookup; callers still need their active
    flags to ignore those placeholder rows.

    Args:
        values: Data shaped [B, observers, ...].
        outer: Observer indices shaped [B, V], clipped to the valid observer
            range.

    Returns:
        Data shaped [B, V, ...]. Unused variants therefore gather a placeholder
        observer; callers must apply their variant-validity masks separately.
    """
    # Read the requested observer hand from the shared owner table.
    batch = jnp.arange(values.shape[0], dtype=jnp.int32)[:, None]
    safe = jnp.clip(outer.astype(jnp.int32), 0, values.shape[1] - 1)
    return values[batch, safe]


def _variant_frames(
    frames: promise_frames.AssignmentFrames, outer: jax.Array
) -> promise_frames.AssignmentFrames:
    """Select each stored variant's literal assignment data.

    Read the observer seat of each stored variant and use it to select every
    array in the literal frame table. Keep the modeled-owner and card axes after
    the new variant axis.

    Args:
        frames: Literal frames indexed [B, outer_observer, modeled_owner].
        outer: Stored outer-observer indices shaped [B, V].

    Returns:
        AssignmentFrames indexed [B, V, modeled_owner], with invalid observer
        indices clipped for gathering but not marked feasible by this helper.
    """
    # Align the literal frames with the currently retained observer variants.
    return promise_frames.AssignmentFrames(
        *(_gather_outer(value, outer) for value in frames)
    )


def _owner_hand_masks(
    grid: promise_frames.AssignmentFrames,
    identity_masks: jax.Array,
    hand_size: int,
) -> jax.Array:
    """Read the modeled owner's half of each joint card assignment.

    Use the second hand when the observer and modeled owner differ. When they
    are the same player, use the first hand because the duplicate second half is
    not part of the assignment.

    Args:
        grid: AssignmentFrames specifying whether the two frame owners differ.
        identity_masks: Joint-frame masks shaped [B, V, P, 2H].
        hand_size: H, the width of each hand half.

    Returns:
        Masks shaped [B, V, P, H], using the first half for equal owners and the
        second half for distinct owners.
    """
    # Read the modeled hand from the correct half of its joint frame.
    return jnp.where(
        grid.distinct[..., None],
        identity_masks[..., hand_size:],
        identity_masks[..., :hand_size],
    )


def _scatter_view_cards(
    result: jax.Array, card_ids: jax.Array, values: jax.Array
) -> jax.Array:
    """Write variant values at present Stable Card IDs.

    Flatten games and variants into rows and replace negative card IDs with an
    out-of-range index. Write the supplied values into the destination while
    dropping those absent-card updates, then restore the original array shape.

    Args:
        result: Initial destination values shaped [B, V, C].
        card_ids: Stable Card IDs shaped [B, V, ...]; negative IDs are absent.
        values: Values with the same shape as card_ids.

    Returns:
        A new array with result's shape and supplied card updates. Negative and
        out-of-range IDs are dropped; valid repeated IDs use scatter-set
        semantics.
    """
    # Place each observer's card facts at their stable references.
    batch_size, variant_count = card_ids.shape[:2]
    rows = batch_size * variant_count
    cards = card_ids.reshape(rows, -1)
    flat_values = values.reshape(rows, -1)
    valid = cards >= 0
    cards = jnp.where(valid, cards, hsm_types.MAX_CARDS)
    flat_values = jnp.where(valid, flat_values, jnp.zeros((), values.dtype))
    row = jnp.arange(rows, dtype=jnp.int32)[:, None]
    scattered = (
        result.reshape(rows, hsm_types.MAX_CARDS)
        .at[row, cards]
        .set(flat_values, mode="drop")
    )
    return scattered.reshape(result.shape)


def stable_observer_masks(state, identity_masks, physical_domains):
    """Retain observer-safe visibility before choosing another modeled hand.

    Args:
        state: Current Stable Card IDs and outer-observer variants.
        identity_masks: Repaired joint support indexed by game/variant/owner.
        physical_domains: Visible physical hand masks from the authority seam.

    Returns:
        Stable-card masks with every outer observer's own hand hidden.
    """
    # Visible hands remain visible when switching the modeled player later.
    outer = state.variant_outer[:, : identity_masks.shape[1]]
    selected = promise_frames.gather_owner(identity_masks, jnp.maximum(outer, 0))
    physical = scatter_hand_values(state.hand_card_ids, physical_domains, fill=0)
    result = jnp.broadcast_to(physical[:, None], outer.shape + (hsm_types.MAX_CARDS,))
    cards = state.hand_card_ids[
        jnp.arange(state.hand_card_ids.shape[0])[:, None], jnp.maximum(outer, 0)
    ]
    return _scatter_view_cards(
        result,
        cards,
        selected[..., : state.hand_card_ids.shape[2]],
    )


def stable_subject_masks(
    state: hsm_types.HSMState,
    identity_masks: jax.Array,
    physical_domains: jax.Array,
    subject: jax.Array,
) -> jax.Array:
    """Build Stable Card masks for what the subject can know.

    Start with visible physical cards in the Stable Card array. Replace the
    observer's hidden hand and any separate subject hand with identities allowed
    by their joint assignment, leaving other visible hands unchanged.

    Args:
        state: Current Stable Card IDs and stored outer-observer coordinates.
        identity_masks: Exact joint support shaped [B, V, P, 2H].
        physical_domains: Physical identity masks shaped [B, P, H].
        subject: Valid modeled-subject seat index per game, shaped [B].

    Returns:
        Masks shaped [B, V, C]. Visible hands retain physical identities; outer
        and subject hidden hands are overwritten with the selected joint
        support.
    """
    # Combine visible cards with supported identities inside the hidden hands.
    batch_size, variants = state.variant_outer[:, : identity_masks.shape[1]].shape
    hand_size = state.hand_card_ids.shape[2]
    selected = promise_frames.gather_owner(identity_masks, subject)
    physical = scatter_hand_values(state.hand_card_ids, physical_domains, fill=0)
    result = jnp.broadcast_to(
        physical[:, None], (batch_size, variants, hsm_types.MAX_CARDS)
    )
    outer_cards = state.hand_card_ids[
        jnp.arange(batch_size)[:, None],
        jnp.maximum(state.variant_outer[:, :variants], 0),
    ]
    result = _scatter_view_cards(result, outer_cards, selected[..., :hand_size])
    modeled = state.hand_card_ids[jnp.arange(batch_size), subject]
    modeled = jnp.broadcast_to(modeled[:, None], outer_cards.shape)
    distinct = state.variant_outer[:, :variants] != subject[:, None]
    return _scatter_view_cards(
        result,
        jnp.where(distinct[..., None], modeled, jnp.int8(-1)),
        selected[..., hand_size:],
    )


def _grounding_context(
    state: hsm_types.HSMState,
    grid: promise_frames.AssignmentFrames,
    semantic_support: copy_grounding.GroundedDomains,
    promised: jax.Array,
    promise_capacities: jax.Array,
    promise_minimums: jax.Array,
    stable_promised: jax.Array,
    subject: jax.Array,
    recipient: jax.Array,
    program: hsm_types.GroundingProgram,
) -> hsm_types.GroundingContext:
    """Collect saved assignments for the subject, observer, and recipient.

    Put each modeled owner's possible cards, copy limits, and assignments into
    one table. Select the three requested owners, place useful-promise flags at
    Stable Card IDs, and keep the full owner table for later action checks.

    Args:
        state: Current Stable Card IDs and observer-variant indices.
        grid: Joint-frame validity and physical capacities indexed [B, V, P].
        semantic_support: Exact identities allowed by kept conventions and
            matching for those frames.
        promised: Useful-promise flags shaped [B, V, P, 2H].
        promise_capacities: Maximum useful copies shaped [B, V, P, 25].
        promise_minimums: Minimum useful copies with the same capacity shape.
        stable_promised: Frame-specific useful-card flags shaped [B, V, P, C].
        subject: Modeled-subject seat indices shaped [B].
        recipient: Modeled-recipient seat indices shaped [B].
        program: Shared retained constraints for subsequent conditional queries.

    Returns:
        A GroundingContext carrying the three selected joint card assignments,
        Stable Card promise flags [B, V, C], and all modeled-owner card
        assignments for reuse.
    """
    # Carry the same established promises into every reused grounding view.
    variants = semantic_support.identity_masks.shape[1]
    outer = state.variant_outer[:, :variants]
    safe_outer = jnp.clip(
        outer.astype(jnp.int32), 0, grid.owner_cards.shape[2] - 1
    )
    owners = hsm_types.OwnerGrounding(
        semantic_support.identity_masks,
        grid.valid,
        grid.capacities,
        semantic_support.feasible,
        semantic_support.matching,
        promised,
        promise_capacities,
        promise_minimums,
        stable_promised,
    )

    def gather(owner: jax.Array) -> tuple[jax.Array, ...]:
        """Read one owner's assignment fields from the saved table.

        Use the supplied owner seats to select the same modeled-owner row from
        each field. Return those fields in OwnerGrounding order, keeping the
        game, variant, and card or identity axes.

        Args:
            owner: Valid modeled-owner seat indices shaped [B] or [B, V].

        Returns:
            A tuple (domains, valid, capacities, feasible, matching, promised,
            promise_capacities, promise_minimums) in OwnerGrounding field order.
            Every field retains leading [B, V] coordinates and its card or
            identity axis, with the modeled-owner axis removed.
        """
        # Gather every constraint from the same modeled owner to preserve alignment.
        return tuple(
            promise_frames.gather_owner(value, owner) for value in owners[:-1]
        )

    subject_values = gather(subject)
    observer_values = gather(safe_outer)
    recipient_values = gather(recipient)
    return hsm_types.GroundingContext(
        *subject_values,
        *observer_values,
        *recipient_values,
        promise_frames.gather_owner(stable_promised, recipient),
        owners,
        program,
        jnp.stack(jnp.indices(outer.shape, dtype=jnp.int32), axis=-1),
    )


def _literal_fallback(
    state: hsm_types.HSMState,
    frames: promise_frames.AssignmentFrames,
    literal_distinct: copy_grounding.GroundedDomains,
    unreachable: jax.Array,
    subject: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Keep the subject's literal card knowledge and public trash.

    Select the subject as the outer observer in the literal assignments and read
    each modeled player's own hand. Return those supported identities together
    with the subset already made useless by the public board.

    Args:
        state: Current state supplying hand width.
        frames: Literal frames indexed [B, outer_observer, modeled_owner].
        literal_distinct: Exact grounding of frames before convention promises.
        unreachable: Packed public Trash identities shaped [B].
        subject: Acting-subject seat indices shaped [B].

    Returns:
        A tuple (grounded, trash), each shaped [B, P, H], from the subject's
        literal perspective. Trash intersects that support with public Trash.
    """
    # Keep literal facts available even when convention meanings are infeasible.
    outer = subject[:, None]
    grid = _variant_frames(frames, outer)
    literal = jax.tree.map(
        lambda value: _gather_outer(value, outer), literal_distinct
    )
    hand_size = state.hand_card_ids.shape[2]
    grounded = _owner_hand_masks(grid, literal.identity_masks, hand_size)[:, 0]
    return grounded, grounded & unreachable[:, None, None]


def _repair_semantic_support(
    state: hsm_types.HSMState,
    grid: promise_frames.AssignmentFrames,
    literal: copy_grounding.GroundedDomains,
    raw: hsm_types.PromiseProjection,
    physical_domains: jax.Array,
    unreachable: jax.Array,
    outer: jax.Array,
) -> tuple[
    copy_grounding.GroundedDomains,
    tuple[jax.Array, ...],
    conditional_finesse._CompactPendingResponses,
]:
    """Recheck card assignments after adding kept convention promises.

    Combine the original literal assignments with hand restrictions, useful-card
    promises, and visible-copy limits. Repair the remaining assignments only in
    stored variants whose literal cards and visible promises are possible.

    Args:
        state: Current observer guards and retained convention state.
        grid: Joint frames indexed [B, V, modeled_owner].
        literal: Exact literal grounding for the same frames.
        raw: Compiled per-hand promises for the first V stored variants.
        physical_domains: Exact physical masks shaped [B, P, H].
        unreachable: Packed public Trash identities shaped [B].
        outer: Stored outer-observer coordinates shaped [B, V]; -1 is unused.

    Returns:
        A tuple (ordinary support, constraints, responses). Constraints contain
        promised flags, useful-copy upper/lower bounds, and frame-specific stable
        shared promises. Conditional prerequisites are compiled per complete
        choice. Unused variants and impossible visible promises are infeasible.
    """
    # Repair the joint assignments using the shared established promises.
    domains, promised, capacities, minimums, visible, responses, stable = (
        promise_frames.conditioned_frames(
            state, grid, literal, raw,
            physical_domains, unreachable,
        )
    )
    stored = outer >= 0
    base_feasible = literal.feasible & stored[..., None] & visible
    reused = base_feasible & copy_grounding.literal_support_is_complete(
        domains, promised, minimums, grid.valid, literal.identity_masks
    )
    problem = copy_grounding.GroundingProblem(
        domains, grid.valid, grid.capacities, promised, capacities, minimums,
        (~unreachable & hsm_types.FULL_IDENTITY_MASK)[:, None, None],
    )
    semantic_support = copy_grounding.repair_hand_frames(
        problem, base_feasible & ~reused, literal.matching, self_frames=~grid.distinct,
    )
    # Unchanged literal frames keep the exact witness that repair would retain.
    semantic_support = semantic_support._replace(
        identity_masks=jnp.where(
            reused[..., None], literal.identity_masks, semantic_support.identity_masks
        ),
        feasible=semantic_support.feasible | reused,
        matching=jnp.where(
            reused[..., None], literal.matching, semantic_support.matching
        ),
    )
    constraints = (promised, capacities, minimums, stable)
    return semantic_support, constraints, responses


def _owner_identity_support(grid, literal, semantic_support, outer):
    """Separate literal and retained identities for each compatible owner frame.

    Args:
        grid: Joint owner/observer card geometry.
        literal: Grounded identities before convention restrictions.
        semantic_support: Complete compatible convention identities and feasibility.
        outer: Stored outer-observer seats, with negative values for inactive rows.

    Returns:
        Literal masks, retained masks, observer feasibility, and active owner frames.
    """
    # First recover each owner's hand, then suppress explanations without a witness.
    stored = outer >= 0
    hand_size = grid.owner_cards.shape[-1]
    grounded = _owner_hand_masks(grid, literal.identity_masks, hand_size)
    conditioned = _owner_hand_masks(grid, semantic_support.identity_masks, hand_size)
    grounded = jnp.where(stored[..., None, None], grounded, jnp.uint32(0))
    conditioned = jnp.where(semantic_support.feasible[..., None], conditioned, 0)
    observer_feasible = promise_frames.gather_owner(
        semantic_support.feasible, jnp.clip(outer, 0)
    )
    feasible = stored & observer_feasible
    active = feasible[..., None] & semantic_support.feasible
    return grounded, conditioned, feasible, active


def _project_owner_beliefs(
    state: hsm_types.HSMState,
    grid: promise_frames.AssignmentFrames,
    literal: copy_grounding.GroundedDomains,
    semantic_support: copy_grounding.GroundedDomains,
    raw: hsm_types.PromiseProjection,
    trash: jax.Array,
    outer: jax.Array,
    redundancy: tuple[jax.Array, jax.Array],
    responses: conditional_finesse._CompactPendingResponses,
    grouped: grouped_grounding.GroupedSupport,
    playable: jax.Array,
) -> _OwnerBeliefs:
    """Build owner card notes from the remaining possible assignments.

    Read each owner's literal and convention-supported hand identities and clear
    impossible convention rows. Find supported Route candidates, then use those
    candidates and the card masks to calculate notes and response readiness.

    Args:
        state: Current retained Routes and observer-variant state.
        grid: Joint frames indexed [B, V, modeled_owner].
        literal: Exact literal grounding for the joint frames.
        semantic_support: Exact grounding after trusted promises and guards.
        raw: Compiled per-hand promises for the same variants.
        trash: Public Trash masks broadcastable to [B, V, P].
        outer: Stored outer-observer coordinates shaped [B, V].
        redundancy: Ordered (ordinary, useful) comparison masks, each [B, V, P,
            H].
        responses: Conditional and established response records for these views.
        grouped: Supported Route alternatives and explicit repair overflow.
        playable: Public immediately playable identities shaped [B].

    Returns:
        _OwnerBeliefs with literal masks kept separate from trusted masks and
        convention notes enabled only in feasible observer/owner frames.
    """
    # Keep responses compact while grounding finishes. Later consumers decode
    # the same original window only after that complete support is available.
    response_feasible, responses = grouped_grounding.optimization_barrier(
        (semantic_support.feasible, responses)
    )
    semantic_support = semantic_support._replace(feasible=response_feasible)
    # Turn feasible joint support into owner notes and response readiness.
    grounded, conditioned, feasible, active = _owner_identity_support(
        grid, literal, semantic_support, outer
    )
    routes, recipient_ready = _response_routes(
        state, conditioned, responses, grouped.candidate_bits)
    raw = card_notes.retain_supported_focus_notes(state, raw, grouped.focus_masks)
    # A resolved fallback adds readiness without promoting reused prerequisites.
    raw = raw.replace(play_ready_masks=raw.play_ready_masks | recipient_ready)
    notes = card_notes.condition_card_notes(
        raw,
        grounded_masks=grounded,
        semantic_identity_masks=conditioned,
        redundancy_masks=redundancy,
        trash_identity_masks=trash,
        active=active,
        routes=routes,
        playable_identity_masks=playable[:, None, None, None],
        established_live=grouped.established_live,
    )
    # Final owner support determines which recipient ambiguities still exist.
    conditional = conditional_finesse.retain_supported_conditions(
        state, responses.conditional, grouped.focus_masks, active
    )
    return _OwnerBeliefs(
        grounded,
        conditioned,
        feasible,
        notes,
        routes.effective_indices,
        conditional,
        jnp.any(grouped.overflow, axis=-1),
    )


def _response_routes(state, conditioned, responses, candidate_bits):
    """Add inferred responses to the existing Route meanings and readiness.

    Args:
        state: Current stable card references and retained Routes.
        conditioned: Exact supported owner-hand identities.
        responses: Conditional annotations and currently established responses.
        candidate_bits: Original candidate support from complete group choices.

    Returns:
        Route projection and resolved recipient readiness on current hand slots.
    """
    # Reuse the inferred identity on its current card instead of inferring again.
    routes = route_projection.project_routes(state, conditioned, candidate_bits)
    # Established meaning can wait; only the public current stage is playable.
    active = conditional_finesse.retained_response_stage(state) == state.route_cursor
    ready_responses = conditional_finesse.retain_required(
        responses, active[:, None, None, :]
    )
    # Recipient fallbacks establish ordinary plays; blind suppliers owe finesses.
    recipient_ready = None
    for lane, finesse in ((0, False), (2, True)):
        required = conditional_finesse.response_hand_masks(
            state, responses, finesse=finesse
        )
        ready = conditional_finesse.response_hand_masks(
            state, ready_responses, finesse=finesse
        )
        if not finesse:
            recipient_ready = ready
        routes = routes._replace(
            meanings=routes.meanings.at[..., lane].set(
                routes.meanings[..., lane] | required
            ),
            ready_masks=routes.ready_masks.at[..., lane].set(
                routes.ready_masks[..., lane] | ready
            ),
        )
    return routes, recipient_ready


def _assemble_beliefs(
    state: hsm_types.HSMState,
    grid: promise_frames.AssignmentFrames,
    semantic_support: copy_grounding.GroundedDomains,
    constraints: tuple[jax.Array, ...],
    owner: _OwnerBeliefs,
    fallback: tuple[jax.Array, jax.Array],
    physical_domains: jax.Array,
    subject: jax.Array,
    recipient: jax.Array,
    program: hsm_types.GroundingProgram,
) -> hsm_types.BeliefProjection:
    """Put card identities, notes, and saved assignments into one result.

    Build the subject's Stable Card masks from visible hands and allowed hidden
    identities. Combine them with owner notes, literal fallback values, and the
    selected subject, observer, and recipient assignments.

    Args:
        state: Current Stable Card IDs and observer variants.
        grid: Joint frames indexed [B, V, modeled_owner].
        semantic_support: Repaired semantic grounding for those frames.
        constraints: Tuple (promised, capacities, minimums, stable_promised)
            from semantic repair, preserving each joint frame's constraints.
        owner: Per-owner Grounded/semantic masks, notes, and Route indices.
        fallback: Tuple (literal_grounded, literal_trash), each [B, P, H].
        physical_domains: Exact physical masks shaped [B, P, H].
        subject: Acting-subject seat indices shaped [B].
        recipient: Recipient seat indices shaped [B].
        program: Original shared constraints for later restricted matching.

    Returns:
        A BeliefProjection combining safe Stable Card domains, owner hand views,
        shared across variants literal fallback, and reusable grounding card
        assignments.
    """
    # Attach the supported notes and matching witnesses to one safe result.
    return hsm_types.BeliefProjection(
        observer_identity_masks=stable_observer_masks(
            state, semantic_support.identity_masks, physical_domains
        ),
        subject_identity_masks=stable_subject_masks(
            state,
            semantic_support.identity_masks,
            physical_domains,
            subject,
        ),
        grounded_masks=owner.grounded,
        semantic_identity_masks=owner.semantic,
        literal_grounded_masks=fallback[0],
        literal_trash_masks=fallback[1],
        effective_route_indices=owner.effective_indices,
        card_notes=owner.notes,
        conditional_finesses=owner.conditional_finesses,
        variant_feasible=owner.feasible,
        capacity_overflow=owner.capacity_overflow,
        grounding=_grounding_context(
            state,
            grid,
            semantic_support,
            *constraints,
            subject,
            recipient,
            program,
        ),
    )


def _ordinary_literal(state, literal):
    """Enable ordinary repairs only where grouped queries will not replace them.

    Args:
        state: Current observer memberships and retained group prerequisites.
        literal: Full literal support and witnesses for each observer-owner frame.

    Returns:
        Original facts with only guaranteed-to-be-replaced baseline repairs disabled.
    """
    # Grouped queries retain their own original witnesses. Skip only answers
    # they will replace, while preserving every ordinary result in an empty bank.
    variants = literal.feasible.shape[1]
    replaced = owner_grounding.required_owner_repairs(state, variants)
    replaced &= owner_grounding.has_retained_constraints(state)[:, None, None]
    return literal._replace(feasible=literal.feasible & ~replaced)


@functools.partial(jax.jit, static_argnames=("project_observer_finesses",))
def _project_convention_beliefs(
    state: hsm_types.HSMState,
    grid: promise_frames.AssignmentFrames,
    literal: copy_grounding.GroundedDomains,
    physical_domains: jax.Array,
    unreachable: jax.Array,
    playable: jax.Array,
    prepared_promises: promise_preparation.PreparedPromises | None,
    query_cache: grouped_query_cache.GroupedQueryCache | None,
    *, project_observer_finesses: bool = False,
):
    """Check kept promises and calculate convention card notes.

    Read or prepare the current promises, then repair the literal assignments
    under those promises and hand restrictions. Calculate the separate trash
    comparisons and use the resulting card support to build each owner's notes.

    Args:
        state: Current retained convention state and observer guards.
        grid: Joint frames indexed [B, V, modeled_owner].
        literal: Exact literal grounding for those frames.
        physical_domains: Exact physical masks shaped [B, P, H].
        unreachable: Packed public Trash identities shaped [B].
        playable: Public immediately playable identities shaped [B].
        prepared_promises: Optional bank with unchanged hands, memberships,
            Route cursors, and variant width; guard-only changes are allowed.
        query_cache: Previous completed owner queries at this physical boundary.
        project_observer_finesses: Whether to retain observer certainty for reports.

    Returns:
        Updated query cache and (support, constraints, owner): grounding, useful-copy
        constraints and current projected owner beliefs.
        Redundancy comparisons do not prune variants.
    """
    # Prepare promises once before solving their support and redundancy.
    variant_limit = literal.identity_masks.shape[1]
    if prepared_promises is None:
        prepared_promises = promise_preparation.prepare_promises(state, variant_limit)
    outer = state.variant_outer[:, :variant_limit]
    raw = promise_preparation.current_promises(
        state, variant_limit, prepared_promises
    )
    ordinary_literal = _ordinary_literal(state, literal)
    baseline, constraints, responses = _repair_semantic_support(
        state, grid, ordinary_literal, raw, physical_domains, unreachable, outer
    )
    comparisons = convention_trash.prepare_redundancy_baseline(
        state,
        grid,
        ordinary_literal,
        physical_domains,
        unreachable,
        prepared_promises=prepared_promises,
    )
    # One scalar traversal keeps normal meanings separate from target omissions.
    grouped, comparisons = owner_grounding.repair_owner_queries(
        state, grid, literal, physical_domains, unreachable, baseline, comparisons,
        cache=query_cache, project_observer_finesses=project_observer_finesses,
        baseline_live_roles=identity_coverage.established_positive_roles(
            state, raw, unreachable,
            owner_domains=grid.domains[..., state.hand_card_ids.shape[-1]:],
        ),
    )
    owner = _project_owner_beliefs(
        state, grid, literal, grouped.grounding, raw,
        unreachable[:, None, None], outer,
        (comparisons[..., 0], comparisons[..., 1]),
        responses, grouped, playable,
    )
    cache = grouped_query_cache.capture(state, grouped, comparisons)
    return cache, (grouped.grounding, constraints, owner)


def _ground_literal_families(frames, hand_size):
    """Solve fixed SELF and foreign families before restoring owner coordinates.

    Args:
        frames: Literal frames indexed by game, observer and modeled owner.
        hand_size: Static number of slots in each physical hand.

    Returns:
        Complete grounding on the unchanged semantic two-hand frame layout.
    """
    # Diagonal questions have one hidden hand. Every off-diagonal question has
    # two; their numerical widths are fixed before any game-specific work runs.
    games, players = frames.valid.shape[:2]
    seats = jnp.arange(players, dtype=jnp.int32)
    other_owners = (seats[:, None] + jnp.arange(1, players)) % players
    own = copy_grounding.ground_domains(
        frames.domains[:, seats, seats], frames.valid[:, seats, seats],
        frames.capacities[:, seats, seats], self_hand_size=hand_size,
    )
    foreign = copy_grounding.ground_domains(
        frames.domains[:, seats[:, None], other_owners],
        frames.valid[:, seats[:, None], other_owners],
        frames.capacities[:, seats[:, None], other_owners],
    )

    def restore(own_values, foreign_values):
        """Put both complete families back into their original owner positions.

        Args:
            own_values: One-hand results indexed by game and observer.
            foreign_values: Other-owner results indexed by game and observer.

        Returns:
            One result field covering every original observer-owner coordinate.
        """
        # The two families cover every coordinate exactly once, including holes.
        values = jnp.zeros((games, players, players) + own_values.shape[2:], own_values.dtype)
        values = values.at[:, seats, seats].set(own_values)
        return values.at[:, seats[:, None], other_owners].set(foreign_values)

    return jax.tree.map(restore, own, foreign)


def prepare_literal_boundary(
    state: hsm_types.HSMState,
    owner_domains: jax.Array,
    physical_domains: jax.Array,
    public_capacities: jax.Array,
    fireworks: jax.Array,
    discards: jax.Array,
) -> _PreparedLiteralBoundary:
    """Solve literal hands once for unchanged engine and hand boundaries.

    Args:
        state: State supplying current Stable Card IDs, shaped [B, P, H].
        owner_domains: Literal owner identity masks shaped [B, P, H].
        physical_domains: Exact physical identity masks on the same hands.
        public_capacities: Copies not publicly used, shaped [B, 25].
        fireworks: Public color heights shaped [B, 5].
        discards: Public discarded-copy counts shaped [B, 25] or [B, 5, 5].

    Returns:
        Private literal facts reusable across convention guards, memberships,
        and row allocation. Changed hands, literal clues, or board invalidate it.
    """
    # Physical seats stay fixed while convention interpretations are refined.
    frames = _literal_frame_grid(
        state, owner_domains, physical_domains, public_capacities
    )
    grounded = _ground_literal_families(frames, state.hand_card_ids.shape[-1])
    unreachable = trash_semantics.unreachable_identity_mask(fireworks, discards)
    playable = identity_masks.playable_mask(fireworks)
    return _PreparedLiteralBoundary(frames, grounded, unreachable, playable)


def project_beliefs(
    state: hsm_types.HSMState,
    owner_domains: jax.Array,
    physical_domains: jax.Array,
    public_capacities: jax.Array,
    fireworks: jax.Array,
    discards: jax.Array,
    subject: jax.Array,
    recipient: jax.Array,
    variant_limit: int,
    *,
    prepared_promises: promise_preparation.PreparedPromises | None = None,
) -> hsm_types.BeliefProjection:
    """Calculate literal knowledge and convention beliefs for player views.

    Build and solve the literal card assignments before selecting the stored
    observer variants. Apply convention promises, calculate card notes and
    literal fallback masks, and combine them with the subject's allowed card
    knowledge.

    Args:
        state: Current Stable Card IDs, retained promises, and observer guards.
        owner_domains: Literal owner identity masks shaped [B, P, H].
        physical_domains: Exact physical identity masks shaped [B, P, H].
        public_capacities: Copies not publicly used, shaped [B, 25].
        fireworks: Public color heights shaped [B, 5].
        discards: Public discarded-copy counts shaped [B, 5, 5] or [B, 25].
        subject: Valid acting-subject seat index per game, shaped [B].
        recipient: Valid recipient seat index per game, shaped [B].
        variant_limit: Number V of leading stored observer variants to project.
        prepared_promises: Optional compatible bank for guard-only reuse; hands,
            memberships, Route cursors, and variant_limit must match its
            capture.

    Returns:
        A BeliefProjection with hand fields [B, V, P, H], subject Stable Card
        masks [B, V, C], and literal fallback [B, P, H]. Displayed Grounded
        masks exclude convention promises. Physical truth is retained only for
        hands visible in the selected joint perspective. Stored H-group state is
        unchanged.
    """
    # Ordinary callers prepare their literal boundary before projecting it.
    prepared = prepare_literal_boundary(
        state, owner_domains, physical_domains, public_capacities,
        fireworks, discards,
    )
    return project_prepared_beliefs(
        state, prepared, physical_domains, subject, recipient, variant_limit,
        prepared_promises=prepared_promises,
    )


def project_prepared_beliefs(
    state: hsm_types.HSMState,
    prepared: _PreparedLiteralBoundary,
    physical_domains: jax.Array,
    subject: jax.Array,
    recipient: jax.Array,
    variant_limit: int,
    *,
    prepared_promises: promise_preparation.PreparedPromises | None = None,
) -> hsm_types.BeliefProjection:
    """Rebuild current convention beliefs from unchanged literal assignments.

    Args:
        state: Current guards, memberships, row mapping, and retained meanings.
        prepared: Literal boundary whose hands, clues, and board still match.
        physical_domains: Unchanged physical identity masks shaped [B, P, H].
        subject: Acting-subject seat index per game, shaped [B].
        recipient: Recipient seat index per game, shaped [B].
        variant_limit: Number of leading stored observer variants to project.
        prepared_promises: Optional guard-only bank; memberships, cursors,
            contents, hand IDs, row mapping, and variant width must still match.

    Returns:
        Fresh support, notes, feasibility, and grounding program for state.
    """
    # Ordinary projection keeps its established result and discards transient reuse.
    _, beliefs = project_prepared_beliefs_with_cache(
        state, prepared, physical_domains, subject, recipient, variant_limit,
        prepared_promises=prepared_promises,
    )
    return beliefs


def project_prepared_beliefs_with_cache(
    state: hsm_types.HSMState,
    prepared: _PreparedLiteralBoundary,
    physical_domains: jax.Array,
    subject: jax.Array,
    recipient: jax.Array,
    variant_limit: int,
    *,
    prepared_promises: promise_preparation.PreparedPromises | None = None,
    query_cache: grouped_query_cache.GroupedQueryCache | None = None,
    project_observer_finesses: bool = False,
):
    """Rebuild current convention beliefs from unchanged literal assignments.

    Args:
        state: Current guards, memberships, row mapping, and retained meanings.
        prepared: Literal boundary whose hands, clues, and board still match.
        physical_domains: Unchanged physical identity masks shaped [B, P, H].
        subject: Acting-subject seat index per game, shaped [B].
        recipient: Recipient seat index per game, shaped [B].
        variant_limit: Number of leading stored observer variants to project.
        prepared_promises: Optional guard-only bank; memberships, cursors,
            contents, hand IDs, row mapping, and variant width must still match.
        query_cache: Previous complete queries at this unchanged physical boundary.
        project_observer_finesses: Whether this report needs observer observations.

    Returns:
        Updated owner-query cache and fresh complete beliefs for the current state.
    """
    # New children gather literal facts by their current physical observer seat.
    frames, literal_distinct, unreachable, playable = prepared
    outer = state.variant_outer[:, :variant_limit]
    grid = _variant_frames(frames, outer)
    literal = jax.tree.map(
        lambda value: _gather_outer(value, outer), literal_distinct
    )
    # Every convention-dependent result uses the supplied scratch state.
    query_cache, (semantic_support, constraints, owner) = _project_convention_beliefs(
        state, grid, literal, physical_domains, unreachable, playable, prepared_promises,
        query_cache,
        project_observer_finesses=project_observer_finesses,
    )
    fallback = _literal_fallback(
        state, frames, literal_distinct, unreachable, subject
    )
    beliefs = _assemble_beliefs(
        state,
        grid,
        semantic_support,
        constraints,
        owner,
        fallback,
        physical_domains,
        subject,
        recipient,
        hsm_types.GroundingProgram(state, physical_domains, unreachable),
    )

    return query_cache, beliefs.replace(
        observation_masks=query_cache.support.observation_masks
    )
