# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Read conditional responses from the original, ordered finesse window."""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple

import jax
import jax.numpy as jnp

from obl.obl_train.conventions.h_group import (
    hsm_types,
    observer_state,
    route_state,
)

if TYPE_CHECKING:
    from obl.obl_train.conventions.h_group import promise_frames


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


def current_window(state: hsm_types.HSMState) -> tuple[jax.Array, ...]:
    """Read each connection's original candidates at its current step.

    Args:
        state: Stored routes and public progress.

    Returns:
        Candidate IDs [B, R, H], required identities [B, R], retained candidate
        flags [B, R, H], and conditional-stage flags [B, R].
    """
    # The public cursor selects a stage without changing its original cards.
    cursor = jnp.clip(state.route_cursor, 0, hsm_types.MAX_PREREQUISITES - 1)
    cards = jnp.take_along_axis(
        state.route_candidate_card_ids, cursor[..., None, None], axis=2
    )[..., 0, :]
    required = jnp.take_along_axis(
        state.route_prerequisite_identity_masks, cursor[..., None], axis=2
    )[..., 0]
    kind = jnp.take_along_axis(
        state.route_prerequisite_kinds, cursor[..., None], axis=2
    )[..., 0]
    count = jnp.take_along_axis(
        state.route_candidate_counts, cursor[..., None], axis=2
    )[..., 0]
    index = jnp.take_along_axis(
        state.route_candidate_indices, cursor[..., None], axis=2
    )[..., 0]

    # Passed positions stay passed, even if a new card enters that hand slot.
    positions = jnp.arange(cards.shape[-1], dtype=jnp.int8)
    retained = (positions >= index[..., None]) & (positions < count[..., None])
    pending = (kind == int(hsm_types.RouteKind.CONDITIONAL_FINESSE)) & (
        state.route_cursor < state.route_prerequisite_count
    )
    return cards, required, retained, pending


def _card_support(
    state: hsm_types.HSMState,
    grid: promise_frames.AssignmentFrames,
    domains: jax.Array,
    physical_domains: jax.Array,
    cards: jax.Array,
) -> jax.Array:
    """Look up cards without revealing either hidden hand in a joint frame.

    Args:
        state: Current Stable Card IDs.
        grid: Observer-owner joint frames [B, V, P, 2H].
        domains: Allowed identities on those frame positions.
        physical_domains: Exact visible card masks [B, P, H].
        cards: Queried Stable Card IDs [B, R, H].

    Returns:
        Safe queried identity masks [B, V, P, R, H].
    """
    # Outside both hidden hands the physical identity is visible to this frame.
    visible = route_state.gather_card_values(
        state.hand_card_ids, physical_domains, cards
    )
    frame_cards = jnp.concatenate(
        (grid.outer_cards, grid.owner_cards), axis=-1
    )
    matches = (
        cards[:, None, None, ..., None] == frame_cards[..., None, None, :]
    )
    matches &= grid.valid[..., None, None, :]
    hidden = jnp.bitwise_or.reduce(
        jnp.where(matches, domains[..., None, None, :], jnp.uint32(0)), axis=-1
    )
    return jnp.where(jnp.any(matches, axis=-1), hidden, visible[:, None, None])


def project_pending(
    state: hsm_types.HSMState,
    grid: promise_frames.AssignmentFrames,
    domains: jax.Array,
    physical_domains: jax.Array,
) -> PendingResponses:
    """Infer each modeled owner's response from the remaining turn window.

    Args:
        state: Original candidates, current progress, and variant memberships.
        grid: Joint observer-owner assignment frames.
        domains: Current permitted frame identities [B, V, P, 2H].
        physical_domains: Exact identities outside the joint hidden hands.

    Returns:
        Conditional notes and established requirements [B, V, P, R].
    """
    cards, required, retained, pending = current_window(state)
    support = _card_support(state, grid, domains, physical_domains, cards)
    possible = retained[:, None, None] & (
        (support & required[:, None, None, :, None]) != 0
    )
    membership = observer_state.variant_membership(
        state.route_variant_bits, domains.shape[1]
    )
    possible &= (
        membership[:, :, None, :, None] & pending[:, None, None, :, None]
    )

    # A player expects a later surviving supplier before inferring their own.
    own = jnp.any(
        cards[:, None, None, ..., None]
        == grid.owner_cards[..., None, None, :],
        axis=-1,
    ) & (cards[:, None, None] >= 0)
    positions = jnp.arange(cards.shape[-1], dtype=jnp.int8)
    own_index = jnp.max(jnp.where(own, positions, jnp.int8(-1)), axis=-1)
    later = jnp.any(possible & (positions > own_index[..., None]), axis=-1)
    responds = jnp.any(own & possible, axis=-1) & ~later
    previous = possible & (positions < own_index[..., None])
    blocker_index = jnp.max(
        jnp.where(previous, positions, jnp.int8(-1)), axis=-1
    )
    expanded_cards = jnp.broadcast_to(cards[:, None, None], possible.shape)
    own_card = jnp.take_along_axis(
        expanded_cards, jnp.maximum(own_index, 0)[..., None], axis=-1
    )[..., 0]
    blocker = jnp.take_along_axis(
        expanded_cards, jnp.maximum(blocker_index, 0)[..., None], axis=-1
    )[..., 0]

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
    index = jnp.argmax(possible, axis=-1)
    selected = jnp.take_along_axis(cards, index[..., None], axis=-1)[..., 0]
    return (
        jnp.where(unique, selected, jnp.int8(-1)),
        jnp.where(unique, required[:, None, None], jnp.uint32(0)),
    )


def required_hand_masks(
    state: hsm_types.HSMState, responses: PendingResponses
) -> jax.Array:
    """Place established identities on their current owner hand positions.

    Args:
        state: Current hands [B, P, H].
        responses: Derived required response records [B, V, P, R].

    Returns:
        Required finesse identity masks [B, V, P, H].
    """
    # Stable IDs keep the response on its card when lower slots disappear.
    return required_card_masks(state.hand_card_ids[:, None], responses)


def required_card_masks(cards, responses):
    """Read this frame's required identities at the supplied stable card IDs.

    Args:
        cards: Queried IDs with broadcastable frame axes [B, V, P, C].
        responses: Established requirements for those same joint frames.

    Returns:
        Required identity masks with the broadcast query shape.
    """
    # Stable references connect each requirement to exactly its original card.
    matches = cards[..., None] == responses.required_card_ids[..., None, :]
    return jnp.bitwise_or.reduce(
        jnp.where(
            matches,
            responses.required_identity_masks[..., None, :],
            jnp.uint32(0),
        ),
        axis=-1,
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
        required_card_ids: All cached observer-established required IDs
            [B, V, H], including obligations deferred by the leftmost card.
        variant_active: Usable observer variants [B, V].

    Returns:
        State with ordinary waiting advanced within each observer's own rows.
    """
    cards, _, retained, pending = current_window(state)
    positions = jnp.arange(cards.shape[-1], dtype=jnp.int8)
    first = jnp.min(jnp.where(retained, positions, cards.shape[-1]), axis=-1)
    candidate = jnp.take_along_axis(
        cards, jnp.minimum(first, cards.shape[-1] - 1)[..., None], axis=-1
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
    waiting = membership & variant_active[..., None] & ~required
    advance = jnp.any(waiting, axis=1) & pending & accepted[:, None]
    advance &= (candidate >= 0) & (candidate_owner == actor[:, None])
    stages = jnp.arange(hsm_types.MAX_PREREQUISITES, dtype=jnp.int8)
    update = advance[..., None] & (stages == state.route_cursor[..., None])
    return state.replace(
        route_candidate_indices=jnp.where(
            update,
            state.route_candidate_indices + 1,
            state.route_candidate_indices,
        ).astype(jnp.int8)
    )
