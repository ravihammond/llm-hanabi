# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Find the reasons a card can be played under the conventions.

Read each card's possible identities and stored Play, Prompt, Finesse, and Good
Touch meanings. Use them to check immediate plays, choose response priority, and
find established Plays that can support a later connection.
"""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp

from obl.obl_train.conventions.h_group import good_touch_semantics
from obl.obl_train.conventions.h_group import hsm_types
from obl.obl_train.conventions.h_group import identity_masks
from obl.obl_train.conventions.h_group import route_state


class PlayReasons(NamedTuple):
    """Store the separate reasons a current card can be played.

    Keep known playability, direct Play, Prompt, Finesse, and playable Good
    Touch as separate flags. Later rules can combine ordinary reasons while
    still giving Prompt and Finesse responses their required priority.

    Attributes:
        known_playable: Whether support is nonempty, entirely playable, and
            contains no Trash identity.
        direct: Whether an active direct Play prescription is ready.
        prompt: Whether a current Prompt candidate is ready.
        finesse: Whether a current Finesse candidate is ready.
        good_touch_playable: Whether a Good Touch meaning establishes a playable
            card.
    """

    known_playable: jax.Array
    direct: jax.Array
    prompt: jax.Array
    finesse: jax.Array
    good_touch_playable: jax.Array


class ResponsePriority(NamedTuple):
    """Record whether the actor should answer a Prompt or a Finesse.

    Keep a flag for an available Prompt and a flag for an available Finesse.
    When the hand has both kinds of ready response, the Finesse takes priority
    and the Prompt flag is false.

    Attributes:
        prompt: Whether the acting player must answer an active Prompt.
        finesse: Whether the acting player must answer an active Finesse.
        finesse_card_id: Stable ID of the leftmost required card, or -1.
        required_finesse_card_ids: All established required IDs on the final
            hand-slot axis, with -1 where no finesse is required.
    """

    prompt: jax.Array
    finesse: jax.Array
    finesse_card_id: jax.Array
    required_finesse_card_ids: jax.Array


def _known_playable(
    view: hsm_types.SafeProjection, masks: jax.Array
) -> jax.Array:
    """Check whether every possible identity can be played now.

    Compare each possible identity with the next rank needed on its firework
    stack. Return true only when the card has at least one possible identity and
    all of them are immediately playable.

    Args:
        view: Flattened safe views with firework heights for each row.
        masks: Packed uint32 identity masks shaped [rows, ...] for those views.

    Returns:
        Boolean flags with the same shape as masks; empty support is false.
    """
    # Compare every supported identity with its stack's next rank.
    supported = (masks[..., None] & hsm_types.IDENTITY_BITS) != 0
    playable = (
        view.public_fireworks[:, hsm_types.IDENTITY_COLORS]
        == hsm_types.IDENTITY_RANKS
    )
    playable = playable.reshape(
        (playable.shape[0],) + (1,) * (masks.ndim - 1) + (playable.shape[1],)
    )
    return jnp.any(supported, axis=-1) & jnp.all(
        ~supported | playable, axis=-1
    )


def play_reasons(
    view: hsm_types.SafeProjection, card_ids: jax.Array
) -> PlayReasons:
    """Read the current reasons to play each requested card.

    Look up the card's possible identities, convention notes, and ready
    responses. Check whether all its identities are playable without Trash
    support, read ready Play, Prompt, and Finesse flags, and check whether its
    Good Touch identities are all playable.

    Args:
        view: Safe views with flattened leading rows and current card notes.
        card_ids: Stable Card IDs shaped [rows, ...], matching the view rows.

    Returns:
        PlayReasons with Boolean fields shaped like card_ids. Known playability
        requires nonempty, entirely playable support with no Trash identity;
        ready Route and Good Touch reasons are reported independently.
    """
    # Gather each card's beliefs and established response meanings.
    beliefs = route_state.gather_card_values(
        view.hand_card_ids, view.semantic_identity_masks, card_ids
    )
    notes = route_state.gather_card_values(
        view.hand_card_ids, view.card_notes.masks, card_ids
    )
    ready = route_state.gather_card_values(
        view.hand_card_ids, view.card_notes.ready_masks, card_ids
    )
    return PlayReasons(
        known_playable=_known_playable(view, beliefs)
        & ((beliefs & notes[..., int(hsm_types.CardNoteKind.TRASH)]) == 0),
        direct=ready[..., 0] != 0,
        prompt=ready[..., 1] != 0,
        finesse=ready[..., 2] != 0,
        good_touch_playable=_known_playable(
            view, notes[..., int(hsm_types.CardNoteKind.GOOD_TOUCH)]
        ),
    )


def leftmost_required_card(
    hand_card_ids: jax.Array, required_cards: jax.Array
) -> jax.Array:
    """Select the leftmost required card from the current hand.

    Args:
        hand_card_ids: Current stable card IDs with a final hand-slot axis.
        required_cards: Established response flags with the same shape.

    Returns:
        Stable card IDs without the hand axis, or -1 when none is required.
    """
    # Larger canonical slots lie farther left, even after the hand changes.
    slots = jnp.arange(hand_card_ids.shape[-1], dtype=jnp.int32)
    eligible = required_cards & (hand_card_ids >= 0)
    selected_slot = jnp.max(jnp.where(eligible, slots, -1), axis=-1)

    # Keep the physical card's stable identity rather than its current slot.
    selected_card = jnp.take_along_axis(
        hand_card_ids, jnp.maximum(selected_slot, 0)[..., None], axis=-1
    )[..., 0]
    return jnp.where(selected_slot >= 0, selected_card, -1)


def response_priority(
    view: hsm_types.SafeProjection, actor: jax.Array
) -> ResponsePriority:
    """Establish each observer's required response before checking actions.

    Keep a finesse card only when that observer's surviving interpretations
    all require it. Choose the current leftmost card and defer ready Prompts.

    Args:
        view: Safe boundary views with leading game and variant axes [B, V].
        actor: Acting Seat IDs shaped [B].

    Returns:
        ResponsePriority with [B, V] priority fields and [B, V, H] required
        IDs. Variants of the same observer agree on required finesses;
        different observers remain independent.
    """
    rows = jnp.arange(actor.shape[0])
    variants = jnp.arange(view.variant_active.shape[1])
    ready = view.card_notes.ready_masks[
        rows[:, None], variants[None, :], actor[:, None]
    ]

    # Each observer proves the obligation using only their surviving views.
    observers = jnp.arange(view.hand_card_ids.shape[2])
    cohort = (
        view.outer_observer[:, None, :] == observers[None, :, None]
    ) & view.variant_active[:, None, :]
    required = (
        jnp.all(~cohort[..., None] | (ready[:, None, ..., 2] != 0), axis=2)
        & jnp.any(cohort, axis=2)[..., None]
    )
    hands = view.hand_card_ids[rows, 0, actor]
    selected = leftmost_required_card(
        jnp.broadcast_to(hands[:, None, :], required.shape), required
    )

    # Return the observer's chosen stable card to every corresponding variant.
    outer = jnp.clip(view.outer_observer, 0, observers.shape[0] - 1)
    finesse_card = jnp.where(
        view.outer_observer >= 0, selected[rows[:, None], outer], -1
    )
    finesse = finesse_card >= 0
    prompt = ~finesse & jnp.any(ready[..., 1] != 0, axis=-1)

    # Retain deferred required cards so answering another duty cannot erase one.
    required_cards = jnp.where(required, hands[:, None], jnp.int8(-1))
    required_cards = jnp.where(
        view.outer_observer[..., None] >= 0,
        required_cards[rows[:, None], outer],
        jnp.int8(-1),
    )
    return ResponsePriority(prompt, finesse, finesse_card, required_cards)


def expand_response_priority(
    response: ResponsePriority, action_width: int
) -> ResponsePriority:
    """Reuse boundary response decisions for each requested action.

    Args:
        response: Observer-established fields shaped [B, V], with a final
            hand-slot axis on the complete set of required card IDs.
        action_width: Number of requested actions per game.

    Returns:
        ResponsePriority flattened in [B, A, V] order for rule checks.
    """

    def expand(value: jax.Array) -> jax.Array:
        """Repeat one established field without recomputing its meaning.

        Args:
            value: Boundary response field shaped [B, V, ...].

        Returns:
            Values flattened across games, requested actions, and variants.
        """
        # Every action at this boundary receives the same observer decision.
        shape = (value.shape[0], action_width) + value.shape[1:]
        return jnp.broadcast_to(value[:, None], shape).reshape(
            (-1,) + value.shape[2:]
        )

    # Keep the selected card alongside the two response-priority flags.
    return ResponsePriority(
        expand(response.prompt),
        expand(response.finesse),
        expand(response.finesse_card_id),
        expand(response.required_finesse_card_ids),
    )


def ordinary_play_supported(reasons: PlayReasons) -> jax.Array:
    """Check whether a card has an ordinary reason to be played.

    Combine direct Play, playable Good Touch, and known-playable flags. A card
    has ordinary play support when any of those three reasons is present.

    Args:
        reasons: Boolean play reasons sharing one query shape.

    Returns:
        Boolean flags in that shape, excluding Prompt and Finesse as independent
        justifications.
    """
    # Keep ordinary play evidence separate from required responses.
    return (
        reasons.direct | reasons.good_touch_playable | reasons.known_playable
    )


def answers_finesse(
    response: ResponsePriority, action_kind: jax.Array, card_id: jax.Array
) -> jax.Array:
    """Recognize the action that answers the established required finesse.

    Args:
        response: Shared required-response fields for the relevant views.
        action_kind: Canonical action kinds broadcastable to those fields.
        card_id: Selected stable card IDs with matching action dimensions.

    Returns:
        Boolean flags identifying plays of the selected required card.
    """
    # Classification and lifecycle recognize the same physical response.
    return (
        response.finesse
        & (action_kind == int(hsm_types.ActionKind.PLAY))
        & (card_id == response.finesse_card_id)
    )


class EstablishedPlayProof(NamedTuple):
    """Store owners and cards that can supply an established Play.

    Keep owner-level identity flags for plays that are ready now and for Play
    meanings that are still waiting. Also keep the eligible identities for each
    card so a later connection can choose a supplier with the required evidence.

    Attributes:
        ready: Owner identity guarantees from currently justified ordinary
            plays.
        retained: Owner guarantees including waiting established Play meanings.
        retained_card_masks: Identity-specific established Play eligibility for
            each card.
    """

    ready: jax.Array
    retained: jax.Array
    retained_card_masks: jax.Array


def _owner_play_membership(
    view: hsm_types.SafeProjection,
    pre: hsm_types.PreAction,
    context: good_touch_semantics.GoodTouchContext,
    eligible: jax.Array,
) -> jax.Array:
    """Check which identities each owner can supply as eligible plays.

    Look for gotten cards known to be an eligible copy of each identity. For the
    actor's hidden hand, also accept an identity that must be present when every
    gotten card that could supply it is eligible. Combine these results by
    owner.

    Args:
        view: Flattened safe views for the current action interpretations.
        pre: Matching action inputs identifying the acting seat.
        context: Good Touch context containing actor-required supplier
            identities.
        eligible: Boolean eligibility shaped [rows, players * hand_size, 25].

    Returns:
        Boolean guarantees shaped [rows, players, 25]. An exactly identified
        eligible gotten card suffices for any owner. Otherwise, an actor
        guarantee requires at least one gotten supplier of a required identity
        and eligibility for every gotten supplier option.
    """
    hands = view.hand_card_ids
    cards = hands.reshape(hands.shape[0], -1)
    batch = jnp.arange(cards.shape[0], dtype=jnp.int32)[:, None]
    safe_cards = jnp.clip(cards, 0, hsm_types.MAX_CARDS - 1)
    gotten = (cards >= 0) & view.gotten[batch, safe_cards]
    domains = view.subject_identity_masks[batch, safe_cards]
    membership = (domains[..., None] & hsm_types.IDENTITY_BITS) != 0
    exact = (
        gotten[..., None]
        & eligible
        & (domains[..., None] == hsm_types.IDENTITY_BITS)
    )
    exact = jnp.any(
        exact.reshape(hands.shape + (hsm_types.NUM_IDENTITIES,)), axis=2
    )
    owners = jnp.repeat(jnp.arange(hands.shape[1]), hands.shape[2])
    actor_cards = owners[None, :] == pre.actor[:, None]
    actor_options = gotten[..., None] & actor_cards[..., None] & membership
    required = (
        context.actor_required_identity_mask[:, None] & hsm_types.IDENTITY_BITS
    ) != 0
    # Every possible hidden supplier must carry the relevant play evidence;
    # a single visible or independently identified card suffices otherwise.
    actor_proven = (
        required
        & jnp.any(actor_options, axis=1)
        & jnp.all(~actor_options | eligible, axis=1)
    )
    actor_owner = jnp.arange(hands.shape[1])[None, :] == pre.actor[:, None]
    return exact | (actor_owner[..., None] & actor_proven[:, None])


def established_play_membership(
    view: hsm_types.SafeProjection,
    pre: hsm_types.PreAction,
    context: good_touch_semantics.GoodTouchContext,
) -> EstablishedPlayProof:
    """Find ready plays and Play meanings that can support later cards.

    Check ordinary play reasons for every current card. Add stored Play
    identities to include meanings that are not ready yet. Prove which
    identities each owner can supply under both sets of choices and keep the
    eligible identities for each card.

    Args:
        view: Flattened safe views containing current card support and notes.
        pre: Matching action inputs identifying the acting seat.
        context: Prepared Good Touch context for the same views and actions.

    Returns:
        EstablishedPlayProof with ready and retained guarantees shaped [rows,
        players, 25], plus retained uint32 card masks shaped [rows, players,
        hand_size]. Waiting Play notes contribute only to retained support.
    """
    # Combine current play evidence with retained future dependencies.
    cards = view.hand_card_ids.reshape(view.hand_card_ids.shape[0], -1)
    ready = ordinary_play_supported(play_reasons(view, cards))
    ready = jnp.broadcast_to(
        ready[..., None], ready.shape + (hsm_types.NUM_IDENTITIES,)
    )
    notes = route_state.gather_card_values(
        view.hand_card_ids, view.card_notes.masks, cards
    )
    play_masks = notes[..., int(hsm_types.CardNoteKind.PLAY)]
    retained = ready | ((play_masks[..., None] & hsm_types.IDENTITY_BITS) != 0)
    return EstablishedPlayProof(
        ready=_owner_play_membership(view, pre, context, ready),
        retained=_owner_play_membership(view, pre, context, retained),
        retained_card_masks=identity_masks.pack_membership(retained).reshape(
            view.hand_card_ids.shape
        ),
    )


def established_two_play_lanes(
    view: hsm_types.SafeProjection,
    pre: hsm_types.PreAction,
    context: good_touch_semantics.GoodTouchContext,
) -> jax.Array:
    """Find twos whose ones already have a supported play.

    Find identities that an owner can supply as a ready established Play. Keep
    ones whose color stack has not started, then mark the two of each of those
    colors.

    Args:
        view: Flattened safe views with public firework heights.
        pre: Action inputs aligned with the view rows.
        context: Prepared Good Touch context for those action interpretations.

    Returns:
        Boolean flags shaped [rows, 25]. Only rank twos whose rank one is
        established and whose firework has not started can be true.
    """
    # Reuse the established-play proof when checking each two identity.
    established = jnp.any(
        established_play_membership(view, pre, context).ready, axis=1
    )
    ready_ones = (
        established
        & (hsm_types.IDENTITY_RANKS == 0)
        & (view.public_fireworks[:, hsm_types.IDENTITY_COLORS] == 0)
    )
    predecessor_mask = identity_masks.pack_membership(ready_ones)
    successor_mask = predecessor_mask << jnp.uint32(1)
    return (successor_mask[:, None] & hsm_types.IDENTITY_BITS) != 0
