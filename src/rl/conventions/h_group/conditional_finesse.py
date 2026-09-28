# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Read conditional responses from the original, ordered finesse window."""

from __future__ import annotations

import functools
from typing import TYPE_CHECKING, NamedTuple

import jax
import jax.numpy as jnp

from rl.conventions.h_group import (
    group_choices,
    hsm_types,
    mask_reductions,
    observer_state,
    route_state,
)

if TYPE_CHECKING:
    from rl.conventions.h_group import promise_frames


class PendingResponses(NamedTuple):
    """Keep conditional annotations separate from established requirements.

    Attributes:
        conditional: Paired response and blocker records shaped [B, V, P, R].
        required_card_ids: Sole required supplier in each joint frame, with the
            same shape. The supplier may be outside the modeled owner's hand.
        required_identity_masks: Required identities in the same shape.
    """

    conditional: hsm_types.ConditionalFinesseProjection
    required_card_ids: jax.Array
    required_identity_masks: jax.Array


class ClueResponses(NamedTuple):
    """Keep only the response facts settled by passing the actor's opportunity.

    Attributes:
        finesse_masks: Established identities on current hands [B, V, P, H].
        unresolved_masks: Identities still waiting on another card [B, V, P, H].
    """

    finesse_masks: jax.Array
    unresolved_masks: jax.Array


def unresolved_response_masks(conditional, hand_card_ids, resolved=None):
    """Read unresolved conditional identities directly in current hand order.

    Args:
        conditional: Original paired conditional response records.
        hand_card_ids: Stable Card IDs in each modeled owner's current hand.
        resolved: Optional flags identifying records settled by a proposed clue.

    Returns:
        Identity masks on current hands, retaining every unresolved alternative.
    """
    # Remove settled records before combining identities on the same card.
    masks = conditional.identity_masks
    if resolved is not None:
        masks = jnp.where(resolved, jnp.uint32(0), masks)
    return mask_reductions.lookup(conditional.card_ids, masks, hand_card_ids)


def is_recipient_fallback(card_ids: jax.Array, focus_card_ids: jax.Array) -> jax.Array:
    """Identify suppliers that are the clue's own focus.

    Args:
        card_ids: Response card IDs, with negative IDs marking absence.
        focus_card_ids: Route focus IDs broadcastable to the response IDs.

    Returns:
        Boolean flags identifying recipient fallbacks.
    """
    # The focus supplies its lower identity without becoming a blind responder.
    return (card_ids >= 0) & (card_ids == focus_card_ids)


def retain_supported_conditions(
    state: hsm_types.HSMState,
    conditional: hsm_types.ConditionalFinesseProjection,
    focus_masks: jax.Array,
    active: jax.Array,
) -> hsm_types.ConditionalFinesseProjection:
    """Remove recipient conditions whose competing interpretation disappeared.

    Args:
        state: Current routes and their focus card IDs.
        conditional: Conditional records shaped [batch, variant, owner, route].
        focus_masks: Supported focus identities shaped [batch, variant, route].
        active: Feasible frames shaped [batch, variant, owner].

    Returns:
        Supported conditional records with absent entries cleared consistently.
    """
    # A recipient fallback needs both possible interpretations of the focus.
    recipient = is_recipient_fallback(
        conditional.card_ids, state.route_focus_card_id[:, None, None, :]
    )
    supported = focus_masks[:, :, None, :]
    lower_supported = (supported & conditional.identity_masks) != 0
    higher_supported = (supported & ~conditional.identity_masks) != 0
    keep = (
        (conditional.card_ids >= 0)
        & active[..., None]
        & (~recipient | (lower_supported & higher_supported))
    )

    # Clear the whole record so no detached identity or blocker survives.
    return hsm_types.ConditionalFinesseProjection(
        jnp.where(keep, conditional.card_ids, jnp.int8(-1)),
        jnp.where(keep, conditional.identity_masks, jnp.uint32(0)),
        jnp.where(keep, conditional.blocker_card_ids, jnp.int8(-1)),
    )


def retained_response_stage(state: hsm_types.HSMState) -> jax.Array:
    """Find each route's remaining conditional finesse stage.

    Args:
        state: Stored routes with prerequisite kinds and public cursors.

    Returns:
        Stage indices [B, R], using MAX_PREREQUISITES when none remains.
    """
    # A future obligation remains meaningful before its prerequisites play.
    stages = jnp.arange(hsm_types.MAX_PREREQUISITES, dtype=jnp.int8)
    remaining = route_state.remaining_prerequisites(state)
    conditional = state.route_prerequisite_kinds == int(
        hsm_types.RouteKind.CONDITIONAL_FINESSE
    )
    return jnp.min(
        jnp.where(remaining & conditional, stages, hsm_types.MAX_PREREQUISITES),
        axis=-1,
    )


def retained_window(state: hsm_types.HSMState) -> tuple[jax.Array, ...]:
    """Read the original conditional candidates even before they can respond.

    Args:
        state: Stored routes and public progress.

    Returns:
        Original cards, identities, retained positions, and pending-stage flags.
    """
    # Meaning follows the unfinished obligation rather than today's readiness.
    return _response_window(state, retained_response_stage(state))


def current_window(state: hsm_types.HSMState) -> tuple[jax.Array, ...]:
    """Read the original candidates whose response can currently be required.

    Args:
        state: Stored routes and public progress.

    Returns:
        Original cards, identities, retained positions, and pending-stage flags.
    """
    # Only the stack-derived current stage can lose a response opportunity.
    return _response_window(state, state.route_cursor)


def _response_window(
    state: hsm_types.HSMState, stage: jax.Array
) -> tuple[jax.Array, ...]:
    """Read each connection's original candidates at the requested step.

    Args:
        state: Stored routes and public progress.
        stage: Requested prerequisite indices [B, R], possibly the absent sentinel.

    Returns:
        Candidate IDs [B, R, H], required identities [B, R], retained candidate
        flags [B, R, H], and conditional-stage flags [B, R].
    """
    # Clip only for safe gathering; an absent stage remains inactive below.
    cursor = jnp.clip(stage, 0, hsm_types.MAX_PREREQUISITES - 1)
    cards = jnp.take_along_axis(
        state.route_candidate_card_ids, cursor[..., None, None], axis=2, mode="clip"
    )[..., 0, :]
    required = jnp.take_along_axis(
        state.route_prerequisite_identity_masks, cursor[..., None], axis=2, mode="clip"
    )[..., 0]
    kind = jnp.take_along_axis(
        state.route_prerequisite_kinds, cursor[..., None], axis=2, mode="clip"
    )[..., 0]
    count = jnp.take_along_axis(
        state.route_candidate_counts, cursor[..., None], axis=2, mode="clip"
    )[..., 0]
    index = jnp.take_along_axis(
        state.route_candidate_indices, cursor[..., None], axis=2, mode="clip"
    )[..., 0]

    # Passed positions stay passed, even if a new card enters that hand slot.
    positions = jnp.arange(cards.shape[-1], dtype=jnp.int8)
    retained = (positions >= index[..., None]) & (positions < count[..., None])
    pending = (kind == int(hsm_types.RouteKind.CONDITIONAL_FINESSE)) & (
        stage < state.route_prerequisite_count
    )
    return cards, required, retained, pending


def _supports_window_position(stable, query):
    """Check one candidate position against the shared safe card table.

    Args:
        stable: Safe identity masks indexed by game, variant, owner, and card.
        query: Stable Card IDs and required masks, each shaped [B, R].

    Returns:
        Boolean compatibility shaped [B, V, P, R].
    """
    # Keep only one position's identity lookup live before storing its Boolean.
    cards, required = query
    indices = jnp.clip(cards[:, None, None], 0, hsm_types.MAX_CARDS - 1)
    support = jnp.take_along_axis(stable, indices, axis=-1, mode="clip")
    return (cards[:, None, None] >= 0) & (
        (support & required[:, None, None]) != 0
    )


def _supports_required_identities(
    state: hsm_types.HSMState,
    frame_cards: jax.Array,
    frame_valid: jax.Array,
    domains: jax.Array,
    physical_domains: jax.Array,
    cards: jax.Array,
    required: jax.Array,
) -> jax.Array:
    """Check card requirements without revealing either hidden hand.

    Args:
        state: Current Stable Card IDs.
        frame_cards: Joint observer-owner Stable Card IDs [B, V, P, 2H].
        frame_valid: Present positions on those same hidden hands.
        domains: Allowed identities on those frame positions.
        physical_domains: Exact visible card masks [B, P, H].
        cards: Queried Stable Card IDs [B, R, W], including the focus position.
        required: Required identity masks broadcastable to the queried cards.

    Returns:
        Boolean compatibility for each queried card [B, V, P, R, W].
    """
    # Start with visible facts on Stable Card IDs, then hide both complete hands.
    # Overwriting an empty hidden domain preserves its emptiness without a
    # second lookup that might expose the physical identity of that card.
    batch, variants, owners = domains.shape[:3]
    hand_ids = state.hand_card_ids.reshape(batch, -1)
    hand_slots = jnp.where(hand_ids >= 0, hand_ids, hsm_types.MAX_CARDS)
    visible = jnp.zeros((batch, hsm_types.MAX_CARDS), dtype=jnp.uint32)
    visible = visible.at[jnp.arange(batch)[:, None], hand_slots].set(
        physical_domains.reshape(batch, -1), mode="drop"
    )
    stable = jnp.broadcast_to(
        visible[:, None, None],
        (batch, variants, owners, hsm_types.MAX_CARDS),
    )
    slots = jnp.where(frame_valid, frame_cards, hsm_types.MAX_CARDS)
    stable = stable.at[
        jnp.arange(batch)[:, None, None, None],
        jnp.arange(variants)[None, :, None, None],
        jnp.arange(owners)[None, None, :, None],
        slots,
    ].set(domains, mode="drop")
    # Visit the short candidate window without retaining all identity lookups.
    queries = jax.tree.map(
        lambda value: jnp.moveaxis(value, -1, 0),
        (cards, jnp.broadcast_to(required, cards.shape)),
    )
    supported = jax.lax.map(
        functools.partial(_supports_window_position, stable), queries
    )
    return jnp.moveaxis(supported, 0, -1)


def _supported_window(
    state, frame_cards, frame_valid, domains, physical_domains, omitted_card_ids
):
    """Keep response candidates only where their focus meaning is possible.

    Args:
        state: Original candidates, current progress, and variant memberships.
        frame_cards: Joint observer-owner Stable Card IDs.
        frame_valid: Present positions on those same hidden hands.
        domains: Current permitted frame identities [B, V, P, 2H].
        physical_domains: Exact identities outside the joint hidden hands.
        omitted_card_ids: Optional targets exempt from their own focus meaning.

    Returns:
        Original candidate IDs, required identities, and possible suppliers.
    """
    # Recipient possibilities cannot impose a response in an outer frame that
    # sees a different focus identity. Read both from the same safe card lookup.
    cards, required, retained, pending = retained_window(state)
    queries = jnp.concatenate((cards, state.route_focus_card_id[..., None]), axis=-1)
    requirements = jnp.concatenate(
        (jnp.broadcast_to(required[..., None], cards.shape),
         state.route_identity_mask[..., None]), axis=-1
    )
    supported = _supports_required_identities(
        state, frame_cards, frame_valid, domains, physical_domains, queries,
        requirements,
    )
    compatible = supported[..., -1]
    if omitted_card_ids is not None:
        # Convention Trash comparisons remove the target's own focus constraint.
        compatible |= (
            state.route_focus_card_id == omitted_card_ids[:, None]
        )[:, None, None]
    possible = retained[:, None, None] & supported[..., :-1]
    membership = observer_state.variant_membership(
        state.route_variant_bits, domains.shape[1]
    )
    possible &= (
        membership[:, :, None, :, None] & pending[:, None, None, :, None]
        & compatible[..., None]
    )
    return cards, required, possible


def project_pending(
    state: hsm_types.HSMState,
    grid: promise_frames.AssignmentFrames,
    domains: jax.Array,
    physical_domains: jax.Array,
    omitted_card_ids: jax.Array | None = None,
) -> PendingResponses:
    """Infer each modeled owner's response from the remaining turn window.

    Args:
        state: Original candidates, current progress, and variant memberships.
        grid: Joint observer-owner assignment frames.
        domains: Current permitted frame identities [B, V, P, 2H].
        physical_domains: Exact identities outside the joint hidden hands.
        omitted_card_ids: Optional targets exempt from their own focus meaning.

    Returns:
        Conditional notes and established requirements [B, V, P, R].
    """
    # No response can survive without an unfinished conditional stage in one
    # of these observers. Keep the exact absent-record sentinels in that case.
    membership = observer_state.variant_membership(
        state.route_variant_bits, domains.shape[1]
    )
    pending = jnp.any(
        route_state.remaining_prerequisites(state)
        & (
            state.route_prerequisite_kinds
            == int(hsm_types.RouteKind.CONDITIONAL_FINESSE)
        ),
        axis=-1,
    )
    shape = domains.shape[:-1] + (state.route_variant_bits.shape[-1],)
    cards = jnp.full(shape, -1, dtype=state.route_candidate_card_ids.dtype)
    masks = jnp.zeros(shape, dtype=state.route_prerequisite_identity_masks.dtype)
    empty = PendingResponses(
        hsm_types.ConditionalFinesseProjection(cards, masks, cards), cards, masks
    )
    return jax.lax.cond(
        jnp.any(membership & pending[:, None]),
        lambda: _project_active_responses(
            state, grid, domains, physical_domains, omitted_card_ids
        ),
        lambda: empty,
    )


def _project_active_responses(state, grid, domains, physical_domains, omitted_card_ids):
    """Infer conditional responses when at least one observer retains a window.

    Args:
        state: Original candidates, current progress, and variant memberships.
        grid: Joint observer-owner assignment frames.
        domains: Current permitted frame identities [B, V, P, 2H].
        physical_domains: Exact identities outside the joint hidden hands.
        omitted_card_ids: Optional targets exempt from their own focus meaning.

    Returns:
        Conditional notes and established requirements [B, V, P, R].
    """
    # Only supported meanings can contribute to this frame's response window.
    cards, required, possible = _supported_window(
        state, jnp.concatenate((grid.outer_cards, grid.owner_cards), axis=-1),
        grid.valid, domains, physical_domains, omitted_card_ids,
    )

    # A player expects a later surviving supplier before inferring their own.
    own = jnp.any(
        cards[:, None, None, ..., None]
        == grid.owner_cards[..., None, None, :],
        axis=-1,
    ) & (cards[:, None, None] >= 0)
    positions = jnp.arange(cards.shape[-1], dtype=jnp.int8)
    own_index = jnp.max(jnp.where(own, positions, jnp.int8(-1)), axis=-1)
    later = has_later_supplier(possible, own_index)
    responds = jnp.any(own & possible, axis=-1) & ~later
    previous = possible & (positions < own_index[..., None])
    blocker_index = jnp.max(
        jnp.where(previous, positions, jnp.int8(-1)), axis=-1
    )
    expanded_cards = jnp.broadcast_to(cards[:, None, None], possible.shape)
    # The window is short. Select its position directly without building large
    # multidimensional gather indices for every observer and Route.
    own_card = _window_card(expanded_cards, own_index)
    blocker = _window_card(expanded_cards, blocker_index)

    # Earlier unresolved players make this a conditional note, not a promise.
    waiting = responds & (blocker_index >= 0)
    conditional = hsm_types.ConditionalFinesseProjection(
        jnp.where(waiting, own_card, jnp.int8(-1)),
        jnp.where(waiting, required[:, None, None], jnp.uint32(0)),
        jnp.where(waiting, blocker, jnp.int8(-1)),
    )
    return PendingResponses(
        conditional, *_frame_required_card(possible, expanded_cards, required)
    )


def has_later_supplier(possible, position):
    """Check whether an original later supplier still explains this response.

    Args:
        possible: Supported candidates with the original window axis last.
        position: Candidate position on the matching leading coordinates.

    Returns:
        Flags indicating that the candidate must still consider a later supplier.
    """
    # Owner inference and observer evidence must use the same original order.
    positions = jnp.arange(possible.shape[-1], dtype=jnp.int8)
    return jnp.any(possible & (positions > position[..., None]), axis=-1)


def _window_card(cards, index):
    """Read one original response-window position using its compact axis.

    Args:
        cards: Stable Card IDs with the candidate window as the final axis.
        index: Selected positions on the leading frame and Route coordinates.

    Returns:
        Selected Stable Card IDs; inactive negative indices use position zero.
    """
    # Read precisely one position, retaining the ordinary inactive placeholder.
    selected = jnp.arange(cards.shape[-1]) == jnp.maximum(index, 0)[..., None]
    return jnp.max(jnp.where(selected, cards, jnp.int8(-1)), axis=-1)


def _frame_required_card(possible, cards, required):
    """Find the sole remaining supplier from this joint frame's information.

    Args:
        possible: Supported unpassed original candidates [B, V, P, R, H].
        cards: Original stable IDs expanded to the same frame coordinates.
        required: Current connector identities [B, R].

    Returns:
        Established stable IDs and identity masks [B, V, P, R].
    """
    # Another player's separate self-view cannot settle this frame's choices.
    unique = jnp.sum(possible, axis=-1) == 1
    # A unique supplier needs no gather-index tensor; ambiguous rows are ignored.
    selected = jnp.max(jnp.where(possible, cards, jnp.int8(-1)), axis=-1)
    return (
        jnp.where(unique, selected, jnp.int8(-1)),
        jnp.where(unique, required[:, None, None], jnp.uint32(0)),
    )


def response_hand_masks(
    state: hsm_types.HSMState, responses: PendingResponses, *, finesse: bool
) -> jax.Array:
    """Place established response identities in their owner's hand by role.

    Args:
        state: Current hands [B, P, H].
        responses: Derived required response records [B, V, P, R].
        finesse: Whether to select blind responders instead of recipient plays.

    Returns:
        Identity masks for the selected response role [B, V, P, H].
    """
    # Choose each route's role before combining cards with independent duties.
    recipient = is_recipient_fallback(
        responses.required_card_ids, state.route_focus_card_id[:, None, None, :]
    )
    eligible = ~recipient if finesse else recipient
    # MAX_CARDS matches neither a real card ID nor an empty hand slot (-1).
    selected = responses._replace(
        required_card_ids=jnp.where(
            eligible, responses.required_card_ids, jnp.int8(hsm_types.MAX_CARDS)
        )
    )

    # Stable IDs keep the selected response on its card through hand movement.
    return required_card_masks(state.hand_card_ids[:, None], selected)


def required_card_masks(cards, responses):
    """Read this frame's required identities at the supplied stable card IDs.

    Args:
        cards: Queried IDs with broadcastable frame axes [B, V, P, C].
        responses: Established requirements for those same joint frames.

    Returns:
        Required identity masks with the broadcast query shape.
    """
    # Stable references connect each requirement to exactly its original card.
    return mask_reductions.lookup(
        responses.required_card_ids, responses.required_identity_masks, cards
    )


def response_opportunity(
    state: hsm_types.HSMState,
    actor: jax.Array,
    required_card_ids: jax.Array,
    variant_active: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Find original candidates whose response opportunity the actor may pass.

    Args:
        state: Original candidate windows before the public action.
        actor: Acting seats [B].
        required_card_ids: All cached observer-established required IDs
            [B, V, H], including obligations deferred by the leftmost card.
        variant_active: Usable observer variants [B, V].

    Returns:
        First positions and Stable Card IDs [B, R], and passable flags [B, V, R].
    """
    # Later clues can remove candidates without changing the remaining order.
    cards, _, retained, pending = current_window(state)
    positions = jnp.arange(cards.shape[-1], dtype=jnp.int8)
    first = jnp.min(
        jnp.where(retained & (cards >= 0), positions, cards.shape[-1]), axis=-1
    )
    candidate = jnp.take_along_axis(
        cards, jnp.minimum(first, cards.shape[-1] - 1)[..., None], axis=-1, mode="clip"
    )[..., 0]
    owners, _ = route_state.card_owner_and_slot(state.hand_card_ids)
    batch = jnp.arange(cards.shape[0])[:, None]
    candidate_owner = owners[batch, jnp.maximum(candidate, 0)]

    # Natural clue rows contain one outer cohort; a refusal stays in that row.
    membership = observer_state.variant_membership(
        state.route_variant_bits, required_card_ids.shape[1]
    )
    # A different required card does not turn this connection's wait into refusal.
    required = jnp.any(
        candidate[:, None, :, None] == required_card_ids[:, :, None], axis=-1
    )
    # A known duty in the acting player's original cohort remains a refusal,
    # even when another observer still imagines a lower-focus alternative.
    actor_view = (state.variant_outer[:, :required.shape[1]] == actor[:, None])
    established = jnp.any(required & (actor_view & variant_active)[..., None], axis=1)
    required |= established[:, None] & _linked_side_groups(state)[:, None]
    waiting = membership & variant_active[..., None] & ~required
    opportunity = pending & (first < cards.shape[-1])
    opportunity &= (candidate >= 0) & (candidate_owner == actor[:, None])
    # A resolved recipient play survives an unrelated action by its owner.
    opportunity &= ~is_recipient_fallback(candidate, state.route_focus_card_id)
    return first, candidate, waiting & opportunity[:, None]


def _resolved_clue_window(views, candidate, eligible):
    """Prove a sole surviving response using the complete safe original window.

    Args:
        views: Original boundary with reusable owner assignment support.
        candidate: Original actor candidate at the current opportunity [B, R].
        eligible: Paired conditions whose current blocker may pass [B, V, P, R].

    Returns:
        Compact established identities and remaining conditional hand masks.
    """
    # Reconstruct card coordinates only; the existing bank supplies every domain.
    grounding = views.grounding
    state = grounding.program.state
    outer = jnp.clip(views.outer_observer, 0, state.hand_card_ids.shape[1] - 1)
    outer_cards = state.hand_card_ids[jnp.arange(outer.shape[0])[:, None], outer]
    owners = views.hand_card_ids
    frame_cards = jnp.concatenate(
        (jnp.broadcast_to(outer_cards[:, :, None], owners.shape), owners), axis=-1
    )
    cards, required, possible = _supported_window(
        state, frame_cards, grounding.owners.valid, grounding.owners.domains,
        grounding.program.physical, None,
    )

    # Removing one opportunity never removes another player's unresolved choice.
    possible &= cards[:, None, None] != candidate[:, None, None, :, None]
    remaining, masks = _frame_required_card(
        possible, cards[:, None, None], required
    )
    conditional = views.conditional_finesses
    resolved = eligible & (remaining == conditional.card_ids)
    resolved &= (masks & conditional.identity_masks) == conditional.identity_masks
    responses = PendingResponses(
        conditional,
        jnp.where(resolved, remaining, jnp.int8(-1)),
        jnp.where(resolved, masks, jnp.uint32(0)),
    )
    return ClueResponses(
        response_hand_masks(state, responses, finesse=True),
        unresolved_response_masks(conditional, views.hand_card_ids, resolved),
    )


def resolved_clue_responses(views, required_card_ids) -> ClueResponses:
    """Find conditional finesses established when the acting player gives a clue.

    Args:
        views: Original boundary with paired conditions and safe owner support.
        required_card_ids: Original observer-established actor duties [B, V, H].

    Returns:
        Temporary finesse and unresolved identities, without readiness
        changes, new assignments, or persistent convention state.
    """
    # Planning and real transitions pass precisely the same current opportunity.
    state = views.grounding.program.state
    _, candidate, passing = response_opportunity(
        state, views.subject_player[:, 0], required_card_ids, views.variant_active
    )
    conditional = views.conditional_finesses
    current = retained_response_stage(state) == state.route_cursor
    eligible = (
        passing[:, :, None] & current[:, None, None]
        & (conditional.blocker_card_ids == candidate[:, None, None])
        & (conditional.card_ids >= 0) & views.variant_active[..., None, None]
        & ~is_recipient_fallback(
            conditional.card_ids, state.route_focus_card_id[:, None, None]
        )
    )
    empty = ClueResponses(
        jnp.zeros_like(views.semantic_identity_masks),
        unresolved_response_masks(conditional, views.hand_card_ids),
    )
    return jax.lax.cond(
        jnp.any(eligible),
        lambda: _resolved_clue_window(views, candidate, eligible),
        lambda: empty,
    )


def _linked_side_groups(state):
    """Find same-stack recipient explanations with different side promises.

    Args:
        state: Stored clue groups and their exact useful-card memberships.

    Returns:
        Boolean route flags for same-stack groups with linked side facts.
    """
    # Compare only the recipient's own alternatives. Different outside observers
    # can know different cards without creating a linked focus/side choice.
    owners, _ = route_state.card_owner_and_slot(state.hand_card_ids)
    rows = jnp.arange(state.variant_outer.shape[0])[:, None]
    focus = state.route_focus_card_id
    recipient = owners[rows, jnp.maximum(focus, 0)]
    variants = jnp.arange(state.variant_outer.shape[1], dtype=jnp.uint32)
    recipient_bits = mask_reductions.union(jnp.where(
        state.variant_outer[:, None] == recipient[..., None],
        jnp.uint32(1) << variants, 0,
    ), -1)
    keys = group_choices.group_keys(state)
    members = mask_reductions.lookup(keys, state.route_variant_bits, keys)
    members &= recipient_bits
    meanings = mask_reductions.lookup(keys, state.route_identity_mask, keys)
    # Completion and its lower fallback belong to one stack. Rank-clue choices
    # across different colors keep their existing response treatment.
    colors = jnp.uint32(31) << (jnp.arange(5, dtype=jnp.uint32) * 5)
    same_stack = jnp.sum((meanings[..., None] & colors) != 0, axis=-1) == 1
    alternatives = (meanings & (meanings - jnp.uint32(1))) != 0

    # A same-hand side fact belonging to some, but not all, alternatives must
    # disappear together with the focus explanation that promised it.
    cards = state.good_touch_card_id
    side_owner = owners[rows, jnp.maximum(cards, 0)]
    side = (cards[:, None] >= 0) & (cards[:, None] != focus[..., None])
    side &= side_owner[:, None] == recipient[..., None]
    overlap = members[..., None] & state.good_touch_variant_bits[:, None]
    return (focus >= 0) & same_stack & alternatives & jnp.any(
        side & (overlap != 0) & (overlap != members[..., None]), axis=-1
    )


def retain_explanations(original, changed):
    """Retire linked side meanings when a conditional focus explanation disappears.

    Args:
        original: Routes and memberships before support or public-identity cleanup.
        changed: The same bank after unsupported routes have been removed.

    Returns:
        Updated bank without orphan guards or useful-touch facts from lost groups.
    """
    # Finishing a played focus is ordinary lifecycle, not contradictory evidence.
    # Only a still-held focus's rejected conditional explanation retires its group.
    focus = original.route_focus_card_id
    live = jnp.any(original.hand_card_ids.reshape(focus.shape[0], -1)[:, None]
                   == focus[..., None], axis=-1) & (focus >= 0)
    conditional = original.route_prerequisite_kinds == int(hsm_types.RouteKind.CONDITIONAL_FINESSE)
    relevant = live & jnp.any(conditional, axis=-1) & _linked_side_groups(original)
    keys = group_choices.group_keys(original)
    relevant = mask_reductions.lookup(keys, relevant.astype(jnp.uint32), keys) != 0
    width = original.variant_outer.shape[1]
    membership = observer_state.variant_membership(original.route_variant_bits, width)
    keep = observer_state.variant_membership(changed.route_variant_bits, width)
    return observer_state.retain_route_groups(
        changed, keys, membership & relevant[:, None], keep & relevant[:, None]
    )


def advance_waiting(
    state: hsm_types.HSMState,
    actor: jax.Array,
    accepted: jax.Array,
    required_card_ids: jax.Array,
    variant_active: jax.Array,
) -> hsm_types.HSMState:
    """Pass an original candidate only when that card is not required.

    Args:
        state: Original candidate windows before the public action.
        actor: Acting seats [B].
        accepted: Publicly accepted actions [B].
        required_card_ids: All observer-established duties [B, V, H].
        variant_active: Usable observer variants [B, V].

    Returns:
        State advancing only the accepted action's original response opportunity.
    """
    # Apply the same opportunity predicate used by read-only clue planning.
    first, _, advance = response_opportunity(
        state, actor, required_card_ids, variant_active
    )
    advance = jnp.any(advance, axis=1) & accepted[:, None]
    stages = jnp.arange(hsm_types.MAX_PREREQUISITES, dtype=jnp.int8)
    update = advance[..., None] & (stages == state.route_cursor[..., None])
    return state.replace(
        route_candidate_indices=jnp.where(
            update,
            first[..., None] + 1,
            state.route_candidate_indices,
        ).astype(jnp.int8)
    )
