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

from rl.conventions.h_group import card_knowledge
from rl.conventions.h_group import good_touch_semantics
from rl.conventions.h_group import hsm_types
from rl.conventions.h_group import identity_masks
from rl.conventions.h_group import mask_reductions
from rl.conventions.h_group import route_state
from rl.conventions.h_group import trash_semantics


class PlayReasons(NamedTuple):
    """Store the separate reasons a current card can be played.

    Keep known playability, direct Play, Prompt, Finesse, and playable Good
    Touch as separate flags. Later rules can combine ordinary reasons while
    allowing ready Prompts and enforcing required Finesse responses.

    Attributes:
        known_playable: Whether strict retained knowledge or legitimate Good
            Touch establishes that the card can be played immediately.
        direct: Whether an active direct Play prescription is ready.
        prompt: Whether a current Prompt candidate is ready.
        finesse: Whether a current Finesse candidate is ready.
        good_touch_playable: Whether the filtered Good Touch set is nonempty
            and entirely playable, regardless of duplicated alternatives.
    """

    known_playable: jax.Array
    direct: jax.Array
    prompt: jax.Array
    finesse: jax.Array
    good_touch_playable: jax.Array


class ResponsePriority(NamedTuple):
    """Record available Prompts and required Finesse responses.

    Keep a flag for an available Prompt and a flag for an available Finesse.
    When the hand has both kinds of ready response, the Finesse takes priority
    and the Prompt flag is false.

    Attributes:
        prompt: Whether a ready Prompt is available without a required Finesse.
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
    # Every supported bit must belong to the board's playable identity set.
    playable = identity_masks.playable_mask(view.public_fireworks)
    playable = playable.reshape(
        (playable.shape[0],) + (1,) * (masks.ndim - 1)
    )
    return card_knowledge.known_playable(masks, jnp.uint32(0), playable)


def positive_role_playable(masks, fireworks, discards, *, duplicated=0):
    """Check live identity alternatives for an already established positive role.

    Args:
        masks: Complete retained identity support on arbitrary card coordinates.
        fireworks: Public completed ranks with matching leading game axes.
        discards: Public discarded-copy counts with those same game axes.
        duplicated: Independently established duplicate alternatives to omit
            when checking Good Touch permission; ordinary roles leave this zero.

    Returns:
        Flags requiring nonempty remaining support consisting entirely of
        playable identities, after public Trash and any explicitly supplied
        duplicates are removed. Callers separately establish a positive role.
    """
    # Retained dead alternatives preserve identity without extending the useful
    # role. Independent Good Touch checks can also exclude proved duplicates.
    unavailable = trash_semantics.unreachable_identity_mask(fireworks, discards)
    playable = identity_masks.playable_mask(fireworks)
    shape = unavailable.shape + (1,) * (masks.ndim - unavailable.ndim)
    live = masks & ~unavailable.reshape(shape) & ~jnp.asarray(duplicated, jnp.uint32)
    return (live != 0) & ((live & ~playable.reshape(shape)) == 0)


def _play_reasons_from_masks(view, beliefs, good_touch, trash, ready):
    """Interpret aligned beliefs and notes without resolving card references.

    Args:
        view: Observer views supplying the public firework heights.
        beliefs: Supported identity masks on arbitrary card coordinates.
        good_touch: Good Touch identity masks on those coordinates.
        trash: Trash identity masks on those coordinates.
        ready: Ready Play, Prompt, and Finesse masks on those coordinates.

    Returns:
        PlayReasons with Boolean flags on the supplied card coordinates.
    """
    # Strict knowledge uses every retained alternative; positive roles concern
    # their still-useful identities without erasing the other supported bits.
    all_playable = _known_playable(view, beliefs)
    good_touch_playable = _known_playable(view, good_touch)
    role_playable = positive_role_playable(
        beliefs, view.public_fireworks, view.public_discards
    )
    return PlayReasons(
        known_playable=(all_playable & ((beliefs & trash) == 0)) | good_touch_playable,
        direct=(ready[..., 0] != 0) & role_playable,
        prompt=ready[..., 1] != 0,
        finesse=ready[..., 2] != 0,
        # Good Touch permission concerns its useful category. Other retained
        # identities still matter to independent knowledge and connector proofs.
        good_touch_playable=good_touch_playable,
    )


def play_reasons(
    view: hsm_types.SafeProjection, card_ids: jax.Array
) -> PlayReasons:
    """Read the current reasons to play each requested card.

    Look up the card's possible identities, convention notes, and ready
    responses. Check whether all its identities are playable without Trash
    support, read ready Play, Prompt, and Finesse flags, and check whether its
    filtered Good Touch identities are nonempty and all playable. Duplicated
    alternatives remain relevant to independent identity guarantees.

    Args:
        view: Safe views with flattened leading rows and current card notes.
        card_ids: Stable Card IDs shaped [rows, ...], matching the view rows.

    Returns:
        PlayReasons with Boolean fields shaped like card_ids. Known playability
        accepts strict retained knowledge or legitimate Good Touch playability.
        Direct Play requires entirely playable live support. Good Touch checks
        only its nonempty filtered category, excluding Trash and Duplicated.
        Prompt and Finesse retain their established response readiness.
    """
    # Gather each card's beliefs and established response meanings.
    beliefs = route_state.gather_card_values(
        view.hand_card_ids, view.semantic_identity_masks, card_ids
    )
    good_touch = route_state.gather_card_values(
        view.hand_card_ids,
        view.card_notes.masks[..., int(hsm_types.CardNoteKind.GOOD_TOUCH)], card_ids,
    )
    trash = route_state.gather_card_values(
        view.hand_card_ids,
        view.card_notes.masks[..., int(hsm_types.CardNoteKind.TRASH)], card_ids,
    )
    ready = route_state.gather_card_values(
        view.hand_card_ids, view.card_notes.ready_masks, card_ids
    )
    return _play_reasons_from_masks(view, beliefs, good_touch, trash, ready)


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

    Keep owner-level identity flags for ordinary plays that are ready now and
    established Play or Finesse meanings that are still waiting. Also keep each
    card's eligible identities so later connections retain the original duty.

    Attributes:
        ready: Owner identity guarantees from currently justified ordinary
            plays.
        retained: Owner guarantees including waiting Play and Finesse meanings.
        retained_card_masks: Identity-specific established Play eligibility for
            each card.
        independent: Owner guarantees that do not depend on an unresolved
            conditional finesse response. New blind connections require these
            existing prerequisites before they can establish another obligation.
    """

    ready: jax.Array
    retained: jax.Array
    retained_card_masks: jax.Array
    independent: jax.Array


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
        eligible: Packed eligibility shaped [rows, players * hand_size].

    Returns:
        Boolean guarantees shaped [rows, players, 25]. An exactly identified
        eligible gotten card or independently established unique live role
        suffices for any owner. Otherwise, an actor
        guarantee requires at least one gotten supplier of a required identity
        and eligibility for every gotten supplier option.
    """
    hands = view.hand_card_ids
    cards = hands.reshape(hands.shape[0], -1)
    batch = jnp.arange(cards.shape[0], dtype=jnp.int32)[:, None]
    safe_cards = jnp.clip(cards, 0, hsm_types.MAX_CARDS - 1)
    gotten = (cards >= 0) & view.gotten[batch, safe_cards]
    domains = view.subject_identity_masks[batch, safe_cards]
    roles = view.card_notes.established_live
    roles = False if roles is None else roles.reshape(cards.shape)
    public_trash = trash_semantics.unreachable_identity_mask(
        view.public_fireworks, view.public_discards
    )
    guaranteed = card_knowledge.identity_witnesses(domains, roles, public_trash[:, None])
    exact = jnp.where(gotten, guaranteed & eligible, 0)
    exact = mask_reductions.union(exact.reshape(hands.shape), axis=2)
    owners = jnp.repeat(jnp.arange(hands.shape[1]), hands.shape[2])
    actor_cards = owners[None, :] == pre.actor[:, None]
    actor_options = jnp.where(gotten & actor_cards, domains, 0)
    required = context.actor_required_identity_mask
    # A required identity qualifies only when every possible gotten supplier
    # is eligible. Keep those sets packed until the owner-level result is ready.
    actor_proven = (
        required
        & mask_reductions.union(actor_options, axis=1)
        & ~mask_reductions.union(actor_options & ~eligible, axis=1)
    )
    actor_owner = jnp.arange(hands.shape[1])[None, :] == pre.actor[:, None]
    return identity_masks.unpack_membership(
        exact | jnp.where(actor_owner, actor_proven[:, None], 0)
    )


def retained_play_masks(view):
    """Read possible retained Play and Finesse identities without granting duty.

    Args:
        view: Original card meanings aligned to the current hand slots.

    Returns:
        Identity masks with the hand shape, zero for absent cards. A possible
        identity alone does not establish permission to play its card.
    """
    # Keep an unresolved Play beside a Save available for later interpretation.
    notes = view.card_notes.masks
    retained = (
        notes[..., int(hsm_types.CardNoteKind.PLAY)]
        | notes[..., int(hsm_types.CardNoteKind.FINESSE)]
    )
    return jnp.where(view.hand_card_ids >= 0, retained, jnp.uint32(0))


def _established_hand_masks(view, permissions=None):
    """Read ready and retained Play eligibility directly in current hand order.

    Args:
        view: Pre-clue observer evidence aligned to current hand slots.
        permissions: Optional packed original hand-position eligibility [rows].

    Returns:
        Ready and retained identity masks, both shaped like the current hands.
        Absent cards have zero masks even if their stored note arrays are nonzero.
    """
    # Hand slots already identify these cards; only absent-slot sentinels need care.
    present = view.hand_card_ids >= 0
    beliefs = jnp.where(present, view.semantic_identity_masks, jnp.uint32(0))
    notes = view.card_notes.masks
    good_touch = jnp.where(present, notes[..., int(hsm_types.CardNoteKind.GOOD_TOUCH)], 0)
    trash = jnp.where(present, notes[..., int(hsm_types.CardNoteKind.TRASH)], 0)
    ready = jnp.where(present[..., None], view.card_notes.ready_masks, jnp.uint32(0))
    playable = ordinary_play_supported(
        _play_reasons_from_masks(view, beliefs, good_touch, trash, ready)
    )
    ready_masks = jnp.where(playable, hsm_types.FULL_IDENTITY_MASK, jnp.uint32(0))

    # Waiting duties remain established only when they explain every surviving
    # identity. A possible Play beside an unplayable Save is still unresolved.
    retained = retained_play_masks(view)
    established = (beliefs != 0) & ((beliefs & ~retained) == 0)
    retained = jnp.where(present & established, retained, jnp.uint32(0))
    if permissions is not None:
        # A hypothetical assignment cannot create permission the owner lacked.
        positions = jnp.arange(present.shape[1] * present.shape[2], dtype=jnp.uint32)
        allowed = ((permissions[:, None] >> positions) & 1).reshape(present.shape) != 0
        ready_masks = jnp.where(allowed, ready_masks, jnp.uint32(0))
        retained = jnp.where(allowed, retained, jnp.uint32(0))
        playable &= allowed
    return ready_masks, jnp.where(playable, hsm_types.FULL_IDENTITY_MASK, retained)


def established_play_permissions(view, variant_count):
    """Require existing play permission across the owner's compatible alternatives.

    Args:
        view: Flattened safe views before the proposed clue.
        variant_count: Number of adjacent observer variants in each game.

    Returns:
        Packed hand-position permission bits, one uint32 for each view row.
    """
    # A hidden Save alternative can veto Play even when one branch is playable.
    allowed = _established_hand_masks(view)[1] != 0
    if variant_count > 1:
        owners = jnp.arange(allowed.shape[1])[None, :, None]
        allowed = good_touch_semantics._reduce_observer_variants(
            view, allowed, variant_count, jnp.all, True, recipients=owners
        )
    positions = jnp.arange(allowed.shape[1] * allowed.shape[2], dtype=jnp.uint32)
    return mask_reductions.union(jnp.where(
        allowed.reshape(allowed.shape[0], -1), jnp.uint32(1) << positions, 0
    ), axis=-1)


def _context_permissions(view, context):
    """Resolve established permission from shared context or a standalone view.

    Args:
        view: Original safe supplier knowledge.
        context: Optional clue facts retaining original permission and grouping.

    Returns:
        Original packed permissions, freshly agreed permissions, or no restriction
        when only an individual view was supplied.
    """
    # Every clue consumer shares the same owner-level permission rule.
    if context is None:
        return None
    permissions = getattr(context, "established_play_cards", None)
    if permissions is not None:
        return permissions
    return established_play_permissions(view, getattr(context, "variant_count", 1))


def established_card_masks(view: hsm_types.SafeProjection, context=None) -> jax.Array:
    """Read pre-clue established play eligibility for every current card.

    Args:
        view: Safe boundary before applying the proposed clue's literal facts.
        context: Optional clue context with original owner-agreed permissions.

    Returns:
        Packed identity eligibility shaped like the current hands. Ordinary
        readiness allows any compatible identity; waiting Play and Finesse
        notes allow only retained identities. Eligibility alone proves no copy.
    """
    # A clue may use an existing play, but cannot establish its own connector.
    return _established_hand_masks(view, _context_permissions(view, context))[1]


def established_play_membership(
    view: hsm_types.SafeProjection,
    pre: hsm_types.PreAction,
    context: good_touch_semantics.GoodTouchContext,
) -> EstablishedPlayProof:
    """Find ready plays and established meanings that support later cards.

    Check ordinary play reasons for every current card. Add stored Play and
    Finesse identities to include duties that are not ready yet. Prove which
    identities each owner can supply and keep eligible identities for each card.
    Separate unresolved conditional responses from independent prerequisites.

    Args:
        view: Flattened safe views containing current card support and notes.
        pre: Matching action inputs identifying the acting seat.
        context: Prepared Good Touch context for the same views and actions.

    Returns:
        EstablishedPlayProof with ready, retained, and independent guarantees
        shaped [rows, players, 25], plus retained uint32 card masks shaped
        [rows, players, hand_size]. Waiting duties remain available, but an
        unresolved response cannot independently justify a new blind connector.
    """
    # Combine current play evidence with retained future dependencies.
    cards = view.hand_card_ids.reshape(view.hand_card_ids.shape[0], -1)
    ready, masks = _established_hand_masks(view, _context_permissions(view, context))

    # Only conditions still pending after this clue exclude independent support.
    independent = masks & ~context.unresolved_response_masks
    return EstablishedPlayProof(
        ready=_owner_play_membership(view, pre, context, ready.reshape(cards.shape)),
        retained=_owner_play_membership(
            view, pre, context, masks.reshape(cards.shape)
        ),
        retained_card_masks=masks,
        independent=_owner_play_membership(
            view, pre, context, independent.reshape(cards.shape)
        ),
    )


def agreed_actor_play_masks(view, pre, context, proof=None):
    """Share the giver's established-play guarantees across boundary actions.

    Args:
        view: Safe clue-boundary views before choosing a focus or recipient.
        pre: Matching actor seats and enabled interpretation rows.
        context: Boundary facts, optionally including already agreed guarantees.
        proof: Optional established-play proof already needed by the caller.

    Returns:
        Packed required, retained, and independent giver identity masks [T, 3].
    """
    # The boundary agrees once; inactive action rows must still expose no proof.
    cached = getattr(context, "actor_play_proof_masks", None)
    if cached is not None:
        active = pre.active & view.variant_active
        return jnp.where(active[:, None], cached, jnp.uint32(0))

    # Standalone callers use exactly the same visibility and permission rules.
    if proof is None:
        proof = established_play_membership(view, pre, context)
    rows = jnp.arange(pre.actor.shape[0])
    retained = identity_masks.pack_membership(proof.retained)
    independent = identity_masks.pack_membership(proof.independent)
    masks = jnp.stack(
        (context.actor_required_identity_mask, retained[rows, pre.actor],
         independent[rows, pre.actor]), axis=-1,
    )
    return good_touch_semantics.agreed_actor_proof_masks(view, pre, context, masks)


def established_two_play_lanes(
    view: hsm_types.SafeProjection,
    pre: hsm_types.PreAction,
    context: good_touch_semantics.GoodTouchContext,
    recipient_view: hsm_types.SafeProjection,
) -> jax.Array:
    """Find twos whose ones already have a supported play.

    Find identities that an owner can supply as a ready established Play. Keep
    ones whose color stack has not started, then mark the two of each of those
    colors.

    Args:
        view: Flattened safe views with public firework heights.
        pre: Action inputs aligned with the view rows.
        context: Prepared Good Touch context for those action interpretations.
        recipient_view: Shared giver-restored visibility proving identity guarantees,
            while ordinary readiness still comes from the pre-clue boundary.

    Returns:
        Boolean flags shaped [rows, 25]. Only rank twos whose rank one is
        established and whose firework has not started can be true.
    """
    # A visible physical one cannot erase the recipient's other possible Saves.
    recipient_view = recipient_view.replace(
        semantic_identity_masks=view.semantic_identity_masks
    )
    established = jnp.any(
        established_play_membership(recipient_view, pre, context).ready, axis=1
    )
    ready_ones = (
        established
        & (hsm_types.IDENTITY_RANKS == 0)
        & identity_masks.playable_membership(view.public_fireworks)
    )
    predecessor_mask = identity_masks.pack_membership(ready_ones)
    successor_mask = predecessor_mask << jnp.uint32(1)
    return (successor_mask[:, None] & hsm_types.IDENTITY_BITS) != 0
