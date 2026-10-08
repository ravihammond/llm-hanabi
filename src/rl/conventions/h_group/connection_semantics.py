# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Find the plays needed before a clue's focus card can be played.

List the missing lower ranks for each possible focus identity and find cards
that can supply them. Use established Play meanings first, then Prompts, and
then a Finesse when its position and turn order allow it.
"""

from __future__ import annotations

import functools

from flax import struct
import jax
import jax.numpy as jnp

from rl.conventions.h_group import game_topology
from rl.conventions.h_group import established_connections
from rl.conventions.h_group import good_touch_semantics
from rl.conventions.h_group import hsm_types
from rl.conventions.h_group import mask_reductions
from rl.conventions.h_group import identity_masks
from rl.conventions.h_group import play_semantics
from rl.conventions.h_group import trash_semantics

MAX_CONNECTION_LANES = hsm_types.MAX_CONNECTION_LANES


@struct.dataclass
class ConnectionPlan:
    """Store focus identities and the plays needed before them.

    Keep a separate connection plan for each supported focus identity. For every
    required play, store its identity, owner, convention role, and candidate
    cards so later turns can follow the connection.

    Attributes:
        identity: Normalized identities in [0, 25), shaped [T, L]. Invalid lanes
            contain a safe gather index.
        identity_mask: Focus uint32 masks [T, L], zero for padding. A recipient
            contingency keeps its lower and higher identities together.
        valid: Boolean [T, L] mask of complete, non-trash delayed connections.
        giver_valid: Boolean [T, L] prerequisite proof from giver knowledge,
            separate from conditional recipient possibilities.
        prerequisite_count: Int8 stage counts [T, L], zero for invalid lanes.
        prerequisite_masks: Uint32 required identities [T, L, S]; unused stages
            are zero.
        candidate_card_ids: Int8 Stable Card IDs [T, L, S, H], ordered by
            current hand slot for Prompts or original turn order for conditional
            responses, and padded with -1.
        candidate_counts: Retained candidate counts [T, L, S].
        prerequisite_kinds: Uint8 RouteKind values [T, L, S] for established
            Play, Prompt, or Finesse; unused stages have NONE.
        prerequisite_owners: Owner seats [T, L, S], -1 for unused stages.
    """

    identity: jax.Array
    identity_mask: jax.Array
    valid: jax.Array
    giver_valid: jax.Array
    prerequisite_count: jax.Array
    prerequisite_masks: jax.Array
    candidate_card_ids: jax.Array
    candidate_counts: jax.Array
    prerequisite_kinds: jax.Array
    prerequisite_owners: jax.Array


def _identity_lanes(pre: hsm_types.PreAction) -> tuple[jax.Array, ...]:
    """List the possible focus identities in five fixed entries.

    Read the lowest allowed identity bits in order. Keep the first five entries,
    mark unused entries as invalid, and give each valid identity its bit.

    Args:
        pre: Candidate actions with focus_visible_identity_mask shaped [T].

    Returns:
        A tuple (identities, masks, valid), each shaped [T, L]. Identities are
        safe normalized gather indices, masks are uint32 single-identity bits,
        and valid distinguishes supported identities from padding.
    """
    # Ignore bits outside the identity universe, just as the original comparison.
    word = pre.focus_visible_identity_mask & hsm_types.FULL_IDENTITY_MASK
    positions, valid = mask_reductions.lowest_positions(word, MAX_CONNECTION_LANES)
    safe = jnp.where(valid, positions, hsm_types.NUM_IDENTITIES - 1)
    bits = jnp.uint32(1) << safe.astype(jnp.uint32)
    return safe, jnp.where(valid, bits, jnp.uint32(0)), valid


@struct.dataclass
class PrerequisitePlan:
    """Store the cards and convention roles found for each required play.

    Record whether a supplier was found for each missing rank and whether it
    needs a Finesse. Keep the owner, role, and candidate cards together so a
    connection can use the same choices.

    Attributes:
        found: Boolean [Q] mask indicating a supported supplier.
        giver_found: Boolean [Q] supplier proof before recipient alternatives.
        finesse: Boolean [Q] mask indicating a newly required Finesse.
        kinds: Int8 RouteKind values [Q] for Play, Prompt, Finesse, or NONE.
        owners: Int8 responsible owner seats [Q].
        candidate_card_ids: Int8 Stable Card IDs [Q, H], newest slot first, with
            -1 padding. A Finesse has one candidate in the first position.
        candidate_counts: Int8 retained candidate counts [Q].
    """

    found: jax.Array
    giver_found: jax.Array
    finesse: jax.Array
    kinds: jax.Array
    owners: jax.Array
    candidate_card_ids: jax.Array
    candidate_counts: jax.Array


def _expand_queries(values: jax.Array, queries: jax.Array) -> jax.Array:
    """Add array dimensions so each query can use the same game facts.

    Keep the leading game dimension and all dimensions containing the original
    facts. Insert size-one dimensions between them so JAX can reuse those facts
    for each query without changing their values.

    Args:
        values: Facts shaped [T, *fact_axes].
        queries: Query array shaped [T, *query_axes]; only its rank is used.

    Returns:
        Values reshaped to [T, *singleton_query_axes, *fact_axes].
    """
    # Align shared facts with every query without copying their meaning.
    return values.reshape(
        (values.shape[0],) + (1,) * (queries.ndim - 1) + values.shape[1:]
    )


def _hand_facts(view: hsm_types.SafeProjection) -> tuple[jax.Array, ...]:
    """Read card IDs, gotten flags, and known identities for each hand.

    Find which hand slots contain cards and use their card IDs to look up gotten
    flags and identity sets. Return these values together so the connection
    checks use the same card positions.

    Args:
        view: Observer-safe state with hand_card_ids shaped [T, P, H].

    Returns:
        A tuple (hands, present, gotten, domains), each shaped [T, P, H]. Hands
        contain Stable Card IDs or -1, present and gotten are Boolean, and
        domains contain packed uint32 identity masks in the actor's view.
    """
    # Keep physical card references, clue status, and safe support aligned.
    batch = jnp.arange(view.early_game.shape[0])[:, None, None]
    hands = view.hand_card_ids
    cards = jnp.clip(hands, 0, hsm_types.MAX_CARDS - 1)
    return (
        hands,
        hands >= 0,
        view.gotten[batch, cards],
        view.subject_identity_masks[batch, cards],
    )


def _prompt_options(
    view: hsm_types.SafeProjection,
    pre: hsm_types.PreAction,
    required_bits: jax.Array,
    focus_card_ids: jax.Array,
    context: good_touch_semantics.GoodTouchContext,
    suppliers: established_connections.SupplierMasks,
) -> tuple[jax.Array, ...]:
    """Find gotten cards that could supply a required identity.

    Prove which owners hold the required identity using the giver's safe view.
    Separately retain the cards those owners could attempt using their own
    supported possibilities, excluding the focus card.

    Args:
        view: Observer-safe hand and card facts for T rows.
        pre: Candidate actions supplying actor seats [T].
        required_bits: Required identity masks shaped [T, *query_axes].
        focus_card_ids: Excluded Stable Card IDs, with required_bits.shape.
        context: Good Touch evidence including actor domains [T, H] and required
            identity masks [T] and owner-relative useful possibilities.
        suppliers: Recipient alternatives and separate owner-attempt evidence.

    Returns:
        A tuple (hands, selected, owner_proven, possible). Hands and the selected
        mask have shape [T, *query_axes, P, H]; owner_proven has shape [T,
        *query_axes, P] and records the giver's independent supplier guarantees.
        Possible has shape [T, *query_axes, P] and retains each owner's original
        eligible attempts even when a hypothetical guard removes current proof.
    """
    # A gotten card can answer a Prompt only with an identity its owner still
    # considers. Literal uncertainty in the actor's frame must not repurpose
    # an already established response as a different connecting card.
    hands, valid, gotten, domains = _hand_facts(view)
    domains &= view.semantic_identity_masks
    players = jnp.arange(hands.shape[1])
    actor_owner = players[None, :] == pre.actor[:, None]
    domains = jnp.where(
        actor_owner[..., None],
        context.actor_identity_domains[:, None],
        domains,
    )
    # Public clue facts narrow giver proof without importing recipient copy deductions.
    domains &= pre.clue_evidence.literal_hand_restrictions
    shape = required_bits.shape + hands.shape[1:]
    expanded_hands = jnp.broadcast_to(_expand_queries(hands, required_bits), shape)
    expanded_domains = _expand_queries(domains, required_bits)
    option = (
        _expand_queries(valid & gotten, required_bits)
        & ((expanded_domains & required_bits[..., None, None]) != 0)
        & (expanded_hands != focus_card_ids[..., None, None])
    )
    actor_mask = _expand_queries(actor_owner, required_bits)
    actor_options = jnp.any(option & actor_mask[..., None], axis=-2)
    required = _expand_queries(context.actor_required_identity_mask, required_bits)
    actor_proven = jnp.any(actor_options, axis=-1) & ((required & required_bits) != 0)
    owner_proven = (jnp.any(option, axis=-1) & ~actor_mask) | (
        actor_mask & actor_proven[..., None]
    )
    # A giver's visible identity cannot silently skip an owner's earlier attempt.
    owner_domains = _expand_queries(suppliers.attempts, required_bits)
    selected = (
        _expand_queries(valid & gotten, required_bits)
        & ((owner_domains & required_bits[..., None, None]) != 0)
        & (expanded_hands != focus_card_ids[..., None, None])
    )
    # Preserve original eligibility without skipping any earlier owner attempt.
    eligible = _expand_queries(suppliers.eligibility, required_bits)
    possible = jnp.any(
        selected & ((eligible & required_bits[..., None, None]) != 0), axis=-1
    )
    return expanded_hands, selected & owner_proven[..., None], owner_proven, possible


def _ordered_candidates(
    hands: jax.Array, selected: jax.Array
) -> tuple[jax.Array, jax.Array]:
    """List candidate cards from highest to lowest hand slot.

    Put all owners' cards into one list and sort selected candidates by
    descending slot number. Keep at most one hand's worth of candidates, fill
    unused entries with -1, and return the candidate count.

    Args:
        hands: Stable Card IDs shaped [*query_axes, P, H].
        selected: Boolean candidate mask with hands.shape.

    Returns:
        A tuple (cards, counts). Cards are int8 IDs shaped [*query_axes, H],
        padded with -1; counts are int8 values shaped [*query_axes], capped at
        H.

    Raises:
        ValueError: More than 32 physical hand positions are supplied.
    """
    players, hand_size = hands.shape[-2:]
    if players * hand_size > 32:
        raise ValueError(
            "Packed candidate ordering requires at most 32 hand positions."
        )
    # Stable descending sort breaks equal-slot ties by original ascending owner.
    order = (
        jnp.arange(hand_size - 1, -1, -1, dtype=jnp.int32)[:, None]
        + hand_size * jnp.arange(players, dtype=jnp.int32)[None]
    ).reshape(-1)
    flat_shape = hands.shape[:-2] + (players * hand_size,)
    present = jnp.take(selected.reshape(flat_shape), order, axis=-1)
    bits = jnp.uint32(1) << jnp.arange(order.size, dtype=jnp.uint32)
    word = mask_reductions.union(jnp.where(present, bits, jnp.uint32(0)), axis=-1)
    positions, valid = mask_reductions.lowest_positions(word, hand_size)
    indices = order[positions]
    # Packed positions select original hand slots; padding selects the valid first slot.
    cards = jnp.take_along_axis(
        hands.reshape(flat_shape), indices, axis=-1, mode="clip"
    )
    counts = jnp.minimum(jax.lax.population_count(word), hand_size).astype(jnp.int8)
    return jnp.where(valid, cards, -1).astype(jnp.int8), counts


def _agreed_established_plays(view, pre, context):
    """Combine established suppliers with the giver's shared identity proof.

    Args:
        view: Observer-safe cards and existing play meanings.
        pre: Candidate action facts identifying the giver.
        context: Good Touch evidence for the same interpretations.

    Returns:
        Established play proofs, owner masks, and agreed giver identity masks.
    """
    # Other hands retain their owner evidence; the giver must agree across views.
    proof = play_semantics.established_play_membership(view, pre, context)
    owner_masks = identity_masks.pack_membership(proof.retained)
    rows = jnp.arange(pre.actor.shape[0])
    agreed = play_semantics.agreed_actor_play_masks(
        view, pre, context, proof
    )
    owner_masks = owner_masks.at[rows, pre.actor].set(agreed[:, 1])
    proof = proof._replace(
        independent=proof.independent.at[rows, pre.actor].set(
            identity_masks.unpack_membership(agreed[:, 2])
        )
    )
    return proof, owner_masks, agreed


def _clued_prerequisites(
    view: hsm_types.SafeProjection,
    pre: hsm_types.PreAction,
    required_bits: jax.Array,
    focus_card_ids: jax.Array,
    context: good_touch_semantics.GoodTouchContext,
    conditional_masks: established_connections.SupplierMasks,
) -> tuple[jax.Array, ...]:
    """Find a single owner for a required gotten card.

    Find the gotten cards and owners that can supply the required identity.
    Check whether exactly one owner qualifies and whether that owner already has
    an established Play. When it is established, keep only candidates with that
    Play evidence, then order the candidate cards.

    Args:
        view: Observer-safe hand and established-role evidence for T rows.
        pre: Candidate actions supplying actor seats [T].
        required_bits: Required identity masks shaped [T, *query_axes].
        focus_card_ids: Excluded Stable Card IDs with required_bits.shape.
        context: Good Touch context for the same rows.
        conditional_masks: Recipient-compatible retained supplier possibilities
            and original Prompt attempts, separated by independent permission.

    Returns:
        A tuple (unique, owner_count, owner, cards, counts, established, proven,
        independent, possible). Cards append an H axis and possible appends a P
        axis to required_bits.shape; the other arrays have required_bits.shape.
        Unique marks exactly one proven owner, owner_count counts proven owners,
        owner gives the selected seat, cards and counts describe its candidates,
        and established marks an existing Play guarantee. Owner and candidate
        fields are placeholders when unique is false. Proven retains the
        original giver proof; owner_count likewise retains giver evidence.
        Independent requires support without an unresolved earlier response.
        Possible preserves each owner's original eligible attempts independently
        of proof, without vetoing another owner's blind response.
    """
    # Agree on identities before selecting cards; different cards may supply them.
    proof, owner_masks, agreed = _agreed_established_plays(view, pre, context)
    supplier_context = context.replace(actor_required_identity_mask=agreed[:, 0])
    hands, selected, owner_proven, possible = _prompt_options(
        view, pre, required_bits, focus_card_ids, supplier_context, conditional_masks
    )
    owner_count = jnp.sum(owner_proven, axis=-1)
    owner = jnp.argmax(owner_proven, axis=-1)
    established, eligible = _established_dependencies(
        owner_masks, proof.retained_card_masks, required_bits, owner
    )
    unique = owner_count == 1
    proven = unique
    established &= unique
    selected &= ~established[..., None, None] | eligible

    # Keep existing Play precedence; a new Prompt cannot bypass giver ambiguity.
    alternatives, conditional_owner, conditional, conditional_play = (
        established_connections.recipient_suppliers(
            view.hand_card_ids, conditional_masks, required_bits, focus_card_ids,
            pre.actor, agreed,
        )
    )
    use_conditional = conditional & ~established & (conditional_play | (owner_count == 0))
    selected = jnp.where(use_conditional[..., None, None], alternatives, selected)
    owner = jnp.where(use_conditional, conditional_owner, owner)
    unique |= use_conditional
    established |= use_conditional & conditional_play
    independent, _ = _established_dependencies(
        identity_masks.pack_membership(proof.independent),
        proof.retained_card_masks, required_bits, owner,
    )
    cards, counts = _ordered_candidates(hands, selected)
    return (
        unique, owner_count, owner, cards, counts, established, proven,
        established & independent, possible,
    )


def finesse_positions(
    view: hsm_types.SafeProjection, compatible: jax.Array | None = None,
) -> tuple[jax.Array, ...]:
    """Find each owner's next possible Finesse card.

    Choose the highest-numbered occupied slot whose card is not gotten. Read
    that card's possible identities and mark the position as unavailable if the
    hand has no such card or already contains a Finesse meaning.

    Args:
        view: Observer-safe state with hands and card notes shaped [T, P, H,
            ...].
        compatible: Optional clue-conditioned hand masks, preserving original positions.

    Returns:
        A tuple (cards, domains, eligible), each shaped [T, P]. Cards contain
        Stable Card IDs, domains contain packed actor-view identity masks, and
        eligible marks owners with an unblocked Finesse position.
    """
    # Find each hand's leftmost ungotten card and any existing obligation.
    hands, valid, gotten, domains = _hand_facts(view)
    if compatible is not None:
        domains &= compatible
    slots = jnp.arange(hands.shape[2])
    position = jnp.max(jnp.where(valid & ~gotten, slots, -1), axis=-1)
    safe_position = jnp.clip(position, 0, hands.shape[2] - 1)[..., None]
    cards = jnp.take_along_axis(hands, safe_position, axis=-1, mode="clip")[..., 0]
    domains = jnp.take_along_axis(domains, safe_position, axis=-1, mode="clip")[..., 0]
    meanings = view.card_notes.masks[..., int(hsm_types.CardNoteKind.FINESSE)]
    blocked = jnp.any(valid & (meanings != 0), axis=-1)
    return cards, domains, (position >= 0) & ~blocked


def _ordered_finesse_positions(
    cards: jax.Array,
    eligible: jax.Array,
    distances: jax.Array,
    hand_size: int,
) -> tuple[jax.Array, jax.Array]:
    """Remember eligible response positions in their original turn order.

    Args:
        cards: Stable Card IDs shaped [..., players].
        eligible: Positions inside the original response window, like cards.
        distances: Giver-relative turn distances with the same shape.
        hand_size: Existing candidate storage width.

    Returns:
        Ordered Stable Card IDs [..., hand_size] and retained counts [...].
    """
    # Sort the original positions before any later draw can change the hands.
    order = jnp.argsort(jnp.where(eligible, distances, cards.shape[-1]), axis=-1)
    order = order[..., :hand_size]
    # Sorting returns valid original positions, including every inactive placeholder.
    ordered = jnp.take_along_axis(cards, order, axis=-1, mode="clip")
    present = jnp.take_along_axis(eligible, order, axis=-1, mode="clip")
    padding = [(0, 0)] * (cards.ndim - 1) + [(0, max(hand_size - cards.shape[-1], 0))]
    ordered = jnp.pad(ordered, padding, constant_values=-1)
    present = jnp.pad(present, padding, constant_values=False)

    # The window has at most players minus two cards, which fits this width.
    return (
        jnp.where(present, ordered, -1).astype(jnp.int8),
        jnp.sum(present, axis=-1, dtype=jnp.int8),
    )


def _finesse_candidate(
    view: hsm_types.SafeProjection,
    pre: hsm_types.PreAction,
    required_bits: jax.Array,
    target_players: jax.Array,
    prompt_owner_count: jax.Array,
    topology: game_topology.Topology,
    recipient_fallback: jax.Array,
    prompt_possible: jax.Array,
) -> tuple[jax.Array, ...]:
    """Find Finesse support and remember unresolved response positions.

    Look at each owner's available Finesse position. Keep owners who act after
    the giver but before the recipient and whose card could supply the required
    identity. Preserve multiple possible owners as a conditional connection,
    keeping its original eligible positions instead of promising every card.

    Args:
        view: Observer-safe hand and Finesse-note evidence for T rows.
        pre: Candidate actions supplying actor seats [T].
        required_bits: Selected-stage identity masks shaped [T, *query_axes].
        target_players: Target seats with required_bits.shape.
        prompt_owner_count: Proven clued-owner counts with required_bits.shape.
        topology: Static player count used for cyclic turn distances.
        recipient_fallback: Whether each query permits the lower focus meaning.
        prompt_possible: Original clued eligibility [T, *query_axes, P].

    Returns:
        A tuple (found, owner, cards, count, conditional). Scalar fields use
        required_bits.shape; cards adds the existing hand-size candidate axis.
        A conditional stage has owner -1 until its response is established.
    """
    # Narrow compatibility without removing earlier owner-attempt positions.
    cards, domains, eligible = finesse_positions(view, pre.clue_evidence.literal_hand_restrictions)
    players = jnp.arange(view.hand_card_ids.shape[1])
    owner_distance = (players[None] - pre.actor[:, None]) % topology.num_players
    actor = _expand_queries(pre.actor, required_bits)
    target_distance = (target_players - actor) % topology.num_players
    distance = _expand_queries(owner_distance, required_bits)
    window = (
        _expand_queries(eligible, required_bits)
        & (distance > 0) & (distance < target_distance[..., None])
        & (prompt_owner_count[..., None] == 0)
        & ~prompt_possible
    )
    # A known focus cannot be its own missing rank outside the narrow contingency.
    allowed = recipient_fallback | (
        required_bits != _expand_queries(pre.focus_visible_identity_mask, required_bits)
    )
    window &= allowed[..., None]
    qualifies = window & (
        (_expand_queries(domains, required_bits) & required_bits[..., None]) != 0
    )
    owner, card, expanded_cards = _first_finesse_candidate(cards, qualifies)
    # A recipient can be the final supplier of its own lower focus identity.
    expanded_cards, window, recipient = _include_recipient(
        pre,
        required_bits,
        expanded_cards,
        window,
        target_players,
        recipient_fallback & jnp.any(qualifies, axis=-1),
    )
    conditional = (jnp.sum(qualifies, axis=-1) > 1) | recipient
    ordered, counts = _ordered_finesse_positions(
        expanded_cards, window, distance, view.hand_card_ids.shape[-1]
    )
    single = jnp.where(jnp.arange(ordered.shape[-1]) == 0, card[..., None], -1)
    return (
        jnp.any(qualifies, axis=-1),
        jnp.where(conditional, -1, owner).astype(jnp.int8),
        jnp.where(conditional[..., None], ordered, single).astype(jnp.int8),
        jnp.where(conditional, counts, 1).astype(jnp.int8),
        conditional,
    )


def _first_finesse_candidate(cards, qualifies):
    """Read the first qualifying supplier without losing the full card window.

    Args:
        cards: Original finesse-position IDs shaped [T, P].
        qualifies: Qualifying owners with the query axes before the player axis.

    Returns:
        First owner, its stable card ID, and IDs expanded across all queries.
    """
    # Unique-owner connections use this card; conditional ones keep the window.
    owner = jnp.argmax(qualifies, axis=-1)
    # Argmax selects an in-range owner even when no candidate qualifies.
    expanded = jnp.broadcast_to(
        _expand_queries(cards, qualifies[..., 0]), qualifies.shape
    )
    selected = jnp.take_along_axis(
        expanded, owner[..., None], axis=-1, mode="clip"
    )[..., 0]
    return owner, selected, expanded


def _include_recipient(pre, required, cards, window, targets, enabled):
    """Keep a supported lower focus identity at the end of its response window.

    Args:
        pre: Observer-safe clue facts and modeled-owner card support.
        required: Missing connector masks on the current query axes.
        cards: Original finesse-position IDs with a final player axis.
        window: Original intervening-player eligibility, shaped like cards.
        targets: Recipient seats with the required mask shape.
        enabled: Queries that have an intervening supplier and allow fallback.

    Returns:
        Original IDs and eligibility including the supported focus, plus
        flags identifying queries that retain the recipient alternative.
    """
    # Read the recipient's hidden-card support, rather than its actual identity.
    rows = jnp.arange(pre.active.shape[0])
    target = jnp.clip(pre.target_player, 0, pre.view.hand_card_ids.shape[1] - 1)
    hand = pre.view.hand_card_ids[rows, target]
    domains = pre.view.semantic_identity_masks[rows, target]
    focus = mask_reductions.union(
        jnp.where(hand == pre.focus_card_id[:, None], domains, jnp.uint32(0)),
        axis=-1,
    )
    clue = pre.clue_evidence.geometry.clue_identity_mask
    supported = (_expand_queries(focus & clue, required) & required) != 0
    included = enabled & supported

    # Its clue-time card ID occupies the recipient's final turn-order position.
    recipient = jnp.arange(cards.shape[-1]) == targets[..., None]
    focus_ids = _expand_queries(pre.focus_card_id, required)[..., None]
    return (
        jnp.where(recipient, focus_ids, cards),
        window | (recipient & included[..., None]),
        included,
    )


def _established_dependencies(
    owner_masks: jax.Array,
    card_masks: jax.Array,
    required_bits: jax.Array,
    owners: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Read which owners and cards already support the required Play.

    Read the previously prepared owner guarantees and candidate eligibility.
    Check the required identity and return the selected owner's proof together
    with its eligible-card flags, without computing those guarantees again.

    Args:
        owner_masks: Agreed established identity masks shaped [T, P].
        card_masks: Existing established card eligibility shaped [T, P, H].
        required_bits: Required identities shaped [T, *query_axes].
        owners: Owner seats to gather, with required_bits.shape.

    Returns:
        A tuple (proven, eligible). Proven is Boolean with required_bits.shape;
        eligible is Boolean shaped [T, *query_axes, P, H] and identifies cards
        carrying retained Play evidence for the queried identity.
    """
    # Read each prerequisite from the proof prepared before supplier selection.
    # Owners come from the bounded argmax in the shared prerequisite selection.
    proven = (_expand_queries(owner_masks, required_bits) & required_bits[..., None]) != 0
    eligible = (
        _expand_queries(card_masks, required_bits)
        & required_bits[..., None, None]
    ) != 0
    return (
        jnp.take_along_axis(proven, owners[..., None], axis=-1, mode="clip")[..., 0],
        eligible,
    )


def _prerequisite_kinds(
    established: jax.Array, prompt: jax.Array, use_finesse: jax.Array
) -> jax.Array:
    """Choose Play, Prompt, or Finesse for each required step.

    Choose an established Play when one is available. Otherwise choose a Prompt,
    then a Finesse; use NONE when none of those choices applies.

    Args:
        established: Boolean mask of established Play guarantees.
        prompt: Boolean mask of unique clued suppliers with established.shape.
        use_finesse: Boolean mask of Finesse suppliers with established.shape.

    Returns:
        Integer RouteKind values with established.shape.
    """
    # Preserve established Play, then Prompt, then Finesse interpretation.
    kinds = jnp.where(
        established,
        int(hsm_types.RouteKind.PLAY),
        jnp.where(
            prompt,
            int(hsm_types.RouteKind.PROMPT),
            jnp.where(
                use_finesse,
                int(hsm_types.RouteKind.FINESSE),
                int(hsm_types.RouteKind.NONE),
            ),
        ),
    )
    return kinds


def finesse_stage_eligibility(needed: jax.Array, established: jax.Array) -> jax.Array:
    """Find stages whose other prerequisites are already established.

    Args:
        needed: Required stages, excluding padded entries.
        established: Stages with existing established suppliers, shaped like needed.

    Returns:
        Boolean eligibility for each possible single blind connector.
    """
    # A hidden-card question may change this stage's supplier, but not its peers.
    missing = needed & ~established
    other_missing = jnp.sum(missing, axis=-1, keepdims=True) - missing
    return needed & (other_missing == 0)


def _finesse_prerequisite(
    view, pre, required_bits, needed, established, owner_count,
    target_players, topology, recipient_fallback, prompt_possible,
):
    """Find one new blind supplier among otherwise established dependencies.

    Args:
        view: Observer-safe cards and existing meanings.
        pre: Clue giver and recipient facts.
        required_bits: Identity masks with a final prerequisite-stage axis.
        needed: Required stages, excluding padded entries.
        established: Stages already supplied by established plays.
        owner_count: Proven clued-supplier counts for each stage.
        target_players: Recipient seats without the stage axis.
        topology: Static player and hand geometry.
        recipient_fallback: Existing one-rank recipient-contingency eligibility.
        prompt_possible: Original clued eligibility with an appended owner axis.

    Returns:
        Selected-stage flags and the supplier's owner, cards, count, and
        conditional status. No stage is selected unless exactly one is missing.
    """
    # Preserve the complete chain while locating its only unestablished rank.
    missing = finesse_stage_eligibility(needed, established) & ~established
    stage = jnp.argmax(missing, axis=-1)
    # Argmax keeps the gathered stage valid when no prerequisite is missing.
    required = jnp.take_along_axis(
        required_bits, stage[..., None], axis=-1, mode="clip"
    )[..., 0]
    clued_owners = jnp.take_along_axis(
        owner_count, stage[..., None], axis=-1, mode="clip"
    )[..., 0]
    # An owner tries their own eligible clued card before their blind card.
    # Another owner's uncertainty cannot hide this owner's recognizable finesse.
    clued_attempts = jnp.take_along_axis(
        prompt_possible, stage[..., None, None], axis=-2, mode="clip"
    )[..., 0, :]
    found, owner, cards, counts, conditional = _finesse_candidate(
        view, pre, required, target_players, clued_owners, topology,
        recipient_fallback, clued_attempts,
    )

    # Search once, then place that original-card obligation at its actual stage.
    selected = jnp.arange(required_bits.shape[-1]) == stage[..., None]
    selected &= missing & found[..., None]
    return selected, owner, cards, counts, conditional


def resolve_prerequisites(
    view: hsm_types.SafeProjection,
    pre: hsm_types.PreAction,
    required_bits: jax.Array,
    needed: jax.Array,
    focus_card_ids: jax.Array,
    target_players: jax.Array,
    topology: game_topology.Topology,
    context: good_touch_semantics.GoodTouchContext,
    recipient_fallback: jax.Array,
    conditional_masks: established_connections.SupplierMasks,
) -> PrerequisitePlan:
    """Choose suppliers and roles for the plays a connection needs.

    Look for gotten suppliers and established Plays for every missing rank. Also
    look for one new Finesse supplier when every other required rank is already
    established. Choose each step's role and retain its original candidate cards.

    Args:
        view: Observer-safe hand and role evidence for T rows.
        pre: Candidate actions supplying actor seats [T].
        required_bits: Required identity masks shaped [T, *query_axes, S], with
            a nonempty final prerequisite-stage axis.
        needed: Required stages with required_bits.shape, excluding padding.
        focus_card_ids: Excluded Stable Card IDs with required_bits.shape.
        target_players: Target seats shaped [T, *query_axes], without stage
            axis.
        topology: Static player count for turn-order checks.
        context: Good Touch context for the same rows.
        recipient_fallback: Queries whose focus may supply the missing rank.
        conditional_masks: Recipient-compatible retained Play and Prompt suppliers.

    Returns:
        An immutable PrerequisitePlan preserving required_bits.shape in scalar
        fields and appending H to candidate_card_ids. Consumers must honor
        found; this function does not allocate routes or update the supplied
        state.
    """
    # Find established dependencies before looking for one new blind connector.
    (prompt, owner_count, owners, cards, counts, established, proven,
     independent, prompt_possible) = _clued_prerequisites(
        view, pre, required_bits, focus_card_ids, context, conditional_masks
    )
    finesse, finesse_owner, finesse_cards, finesse_counts, conditional = (
        _finesse_prerequisite(
            view, pre, required_bits, needed, independent, owner_count,
            target_players, topology, recipient_fallback, prompt_possible,
        )
    )
    # Each blind candidate already excludes its owner's eligible clued attempts.
    use_finesse = finesse & ~prompt
    kinds = _prerequisite_kinds(established, prompt, use_finesse)
    kinds = jnp.where(
        use_finesse & conditional[..., None],
        int(hsm_types.RouteKind.CONDITIONAL_FINESSE),
        kinds,
    )
    return PrerequisitePlan(
        found=prompt | use_finesse,
        giver_found=proven | use_finesse,
        finesse=use_finesse,
        kinds=kinds.astype(jnp.int8),
        owners=jnp.where(use_finesse, finesse_owner[..., None], owners).astype(
            jnp.int8
        ),
        candidate_card_ids=jnp.where(
            use_finesse[..., None], finesse_cards[..., None, :], cards
        ).astype(jnp.int8),
        candidate_counts=jnp.where(
            use_finesse, finesse_counts[..., None], counts
        ).astype(jnp.int8),
    )


def prerequisite_identities(
    view: hsm_types.SafeProjection, focus_identity: jax.Array
) -> tuple[jax.Array, ...]:
    """List the lower ranks missing before each focus identity.

    Read the current firework height for the focus card's color and count how
    many ranks are missing. List those ranks in play order, convert them to
    identity bits, and mark which entries are needed.

    Args:
        view: Observer-safe state with public_fireworks shaped [T, 5].
        focus_identity: Normalized identities shaped [T, *query_axes, L], with
            at least two dimensions and values in [0, 25).

    Returns:
        A tuple (gap, required_bits, needed). Gap has focus_identity.shape and
        may be zero or negative for already playable or obsolete ranks. Uint32
        required_bits and Boolean needed append the bounded S stage axis; bits
        outside needed are placeholders.
    """
    # Read the board to list only ranks below this focus.
    colors = focus_identity // 5
    # Normalized focus identities keep every color within the five firework stacks.
    firework_shape = (
        (focus_identity.shape[0],) + (1,) * (focus_identity.ndim - 2) + (5,)
    )
    heights = jnp.take_along_axis(
        view.public_fireworks.reshape(firework_shape), colors, axis=-1, mode="clip"
    )
    gap = focus_identity % 5 - heights
    position = jnp.arange(hsm_types.MAX_PREREQUISITES)
    required_identity = colors[..., None] * 5 + heights[..., None] + position
    required_bits = jnp.left_shift(
        jnp.uint32(1),
        jnp.clip(required_identity, 0, hsm_types.NUM_IDENTITIES - 1).astype(jnp.uint32),
    )
    return gap, required_bits, position < gap[..., None]


@functools.partial(jax.jit, static_argnames=("topology",))
def connection_plan(
    view: hsm_types.SafeProjection,
    pre: hsm_types.PreAction,
    topology: game_topology.Topology,
    context: good_touch_semantics.GoodTouchContext,
    recipient_pre: hsm_types.PreAction,
) -> ConnectionPlan:
    """Build the possible play sequences leading to a clue's focus.

    List the possible focus identities and the lower ranks each needs. Find a
    supplier for every needed rank. Keep plans only when the focus is not Trash,
    the missing ranks fit the stored limit, and all required suppliers were
    found; clear unused step entries.

    Args:
        view: Observer-safe state for T candidate-action rows.
        pre: Candidate actions with focus IDs, target seats, and visible focus
            identity masks, each shaped [T].
        topology: Static game dimensions and player turn order.
        context: Good Touch evidence for the same rows.
        recipient_pre: Complete prepared recipient interpretation of this clue.

    Returns:
        An immutable ConnectionPlan with five focus lanes per row. Valid marks
        complete delayed connections; stage fields may retain intermediate
        evidence in invalid lanes. No persistent state is advanced or allocated.
    """
    # Keep each focus identity paired with its original response condition.
    identity, identity_mask, lane_supported = _identity_lanes(recipient_pre)
    conditional_masks = established_connections.candidate_masks(
        view, recipient_pre, context
    )
    gap, planned_gap, required_bits, needed, plan = _plan_focus_prerequisites(
        view, pre, identity, topology, context, conditional_masks,
        recipient_pre.focus_visible_identity_mask,
    )
    recipient, identity_mask = _conditional_focus_masks(
        pre, plan, required_bits[..., 0], identity_mask
    )
    all_found = jnp.all(~needed | plan.found, axis=-1)
    # Identity lanes normalize absent entries to a valid identity before gathering.
    trash = jnp.take_along_axis(
        trash_semantics.expendable_identity_membership(view, pre.focus_card_id),
        identity,
        axis=1, mode="clip",
    )
    valid = (
        lane_supported
        & ((gap > 0) | recipient)
        & (planned_gap <= hsm_types.MAX_PREREQUISITES)
        & ~trash
        & all_found
    )
    return ConnectionPlan(
        identity=identity.astype(jnp.int8),
        identity_mask=identity_mask,
        valid=valid,
        giver_valid=valid & jnp.all(~needed | plan.giver_found, axis=-1),
        prerequisite_count=jnp.where(valid, planned_gap, 0).astype(jnp.int8),
        prerequisite_masks=jnp.where(needed, required_bits, jnp.uint32(0)),
        candidate_card_ids=jnp.where(needed[..., None], plan.candidate_card_ids, -1),
        candidate_counts=jnp.where(needed, plan.candidate_counts, 0),
        prerequisite_kinds=jnp.where(needed, plan.kinds, 0).astype(jnp.uint8),
        prerequisite_owners=jnp.where(needed, plan.owners, -1),
    )


def _plan_focus_prerequisites(
    view, pre, identity, topology, context, conditional_masks, recipient_focus_masks
):
    """Plan ordinary dependencies and the recipient's one-rank contingency.

    Args:
        view: Safe clue-boundary facts.
        pre: Clue focus and recipient coordinates.
        identity: Supported focus identity lanes.
        topology: Static hand and turn-order geometry.
        context: Prepared Good Touch constraints.
        conditional_masks: Recipient-compatible retained Play and Prompt suppliers.
        recipient_focus_masks: Identities still possible for the clued focus.

    Returns:
        Original gaps, planned gaps, required identities, needed-stage flags,
        and the resolved prerequisite plan.
    """
    # A prior response can raise the focus only if its successor is still possible.
    gap, _, _ = prerequisite_identities(view, identity)
    successor_bits = jnp.uint32(1) << (identity + 1).astype(jnp.uint32)
    successor_supported = (recipient_focus_masks[:, None] & successor_bits) != 0
    higher = identity + ((gap == 0) & (identity % 5 < 4) & successor_supported)
    planned_gap, required, needed = prerequisite_identities(view, higher)
    focus = jnp.broadcast_to(pre.focus_card_id[:, None, None], required.shape)
    target = jnp.broadcast_to(pre.target_player[:, None], identity.shape)
    plan = resolve_prerequisites(
        view,
        pre,
        required,
        needed,
        focus,
        target,
        topology,
        context,
        recipient_fallback=(planned_gap == 1) & pre.clue_is_color[:, None],
        conditional_masks=conditional_masks,
    )
    return gap, planned_gap, required, needed, plan


def _conditional_focus_masks(pre, plan, lower, identity_mask):
    """Keep lower and higher focus identities attached to the same condition.

    Args:
        pre: Clue facts identifying the stable focus card.
        plan: Resolved prerequisite roles and original candidate IDs.
        lower: First missing identity masks shaped like the focus lanes.
        identity_mask: Original single-identity focus masks.

    Returns:
        Recipient-fallback flags and correlated focus identity masks.
    """
    # The focus's original ID marks its place in the shared conditional window.
    recipient = jnp.any(
        plan.candidate_card_ids[..., 0, :] == pre.focus_card_id[:, None, None],
        axis=-1,
    ) & (plan.kinds[..., 0] == int(hsm_types.RouteKind.CONDITIONAL_FINESSE))
    return recipient, jnp.where(recipient, lower | (lower << 1), identity_mask)


def resolve_self_supply_fallbacks(
    plan: ConnectionPlan, focus_card_ids: jax.Array, surviving_focus_masks: jax.Array
) -> ConnectionPlan:
    """Replace a resolved self-supply contingency with its direct Play meaning.

    Args:
        plan: Connection alternatives after an identity-support filter.
        focus_card_ids: Stable focus card IDs for the same action rows.
        surviving_focus_masks: All Play and Save meanings before local matching.

    Returns:
        The remaining connection plan after resolved direct Plays are released.
    """
    # The lower focus needs no response only when every higher meaning is gone.
    focus_fallback = jnp.any(
        plan.candidate_card_ids[..., 0, :] == focus_card_ids[:, None, None],
        axis=-1,
    )
    resolved = (
        plan.valid & focus_fallback & (plan.prerequisite_count == 1)
        & (plan.prerequisite_kinds[..., 0]
           == int(hsm_types.RouteKind.CONDITIONAL_FINESSE))
        & (plan.identity_mask == plan.prerequisite_masks[..., 0])
        & ((surviving_focus_masks[:, None]
            & (plan.prerequisite_masks[..., 0] << 1)) == 0)
    )
    # Keep genuine lower-or-higher contingencies and their original candidates.
    return plan.replace(
        valid=plan.valid & ~resolved,
        giver_valid=plan.giver_valid & ~resolved,
        identity_mask=jnp.where(resolved, jnp.uint32(0), plan.identity_mask),
    )


def expand_connection_lanes(plan: ConnectionPlan) -> jax.Array:
    """Mark every identity that has a valid connection plan.

    Combine valid plans while their identities remain packed, then expand that
    union into one true-or-false flag per identity.

    Args:
        plan: Connection plan with identity_mask and valid shaped [T, L].

    Returns:
        Boolean supported-identity membership shaped [T, 25].
    """
    # Union compact masks before expanding, avoiding a plan-by-identity array.
    supported = mask_reductions.union(
        jnp.where(plan.valid, plan.identity_mask, jnp.uint32(0)),
        axis=1,
    )
    return (supported[:, None] & hsm_types.IDENTITY_BITS) != 0


def unique_connection_count(plan: ConnectionPlan) -> jax.Array:
    """Count different required-play sequences among valid plans.

    Compare each pair of plans' required ranks, roles, owners, and candidate
    cards. Mark a plan as a duplicate when an earlier valid plan has the same
    steps, then count the valid plans that remain.

    Args:
        plan: Connection plan with five focus lanes per candidate-action row.

    Returns:
        Int8 counts shaped [T], counting each distinct valid prescription once.
    """
    # Count identical prescriptions once when checking available storage.
    fields = (
        plan.prerequisite_count,
        plan.prerequisite_masks,
        plan.candidate_card_ids,
        plan.candidate_counts,
        plan.prerequisite_kinds,
        plan.prerequisite_owners,
    )
    same = jnp.ones(
        (plan.valid.shape[0], MAX_CONNECTION_LANES, MAX_CONNECTION_LANES),
        dtype=jnp.bool_,
    )
    for field in fields:
        equal = field[:, :, None, ...] == field[:, None, :, ...]
        if equal.ndim > 3:
            equal = jnp.all(equal, axis=tuple(range(3, equal.ndim)))
        same &= equal
    lane = jnp.arange(MAX_CONNECTION_LANES, dtype=jnp.int8)
    earlier = lane[None, None, :] < lane[None, :, None]
    duplicate = jnp.any(
        same & earlier & plan.valid[:, None, :],
        axis=2,
    )
    return jnp.sum(plan.valid & ~duplicate, axis=1, dtype=jnp.int8)
