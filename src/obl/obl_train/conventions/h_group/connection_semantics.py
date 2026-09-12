# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Find the plays needed before a clue's focus card can be played.

List the missing lower ranks for each possible focus identity and find cards
that can supply them. Use established Play meanings first, then Prompts, and
then a Finesse when its position and turn order allow it.
"""

from __future__ import annotations

from flax import struct
import jax
import jax.numpy as jnp

from obl.obl_train.conventions.h_group import game_topology
from obl.obl_train.conventions.h_group import good_touch_semantics
from obl.obl_train.conventions.h_group import hsm_types
from obl.obl_train.conventions.h_group import identity_masks
from obl.obl_train.conventions.h_group import play_semantics
from obl.obl_train.conventions.h_group import trash_semantics

MAX_CONNECTION_LANES = 5


@struct.dataclass
class ConnectionPlan:
    """Store focus identities and the plays needed before them.

    Keep a separate connection plan for each supported focus identity. For every
    required play, store its identity, owner, convention role, and candidate
    cards so later turns can follow the connection.

    Attributes:
        identity: Normalized identities in [0, 25), shaped [T, L]. Invalid lanes
            contain a safe gather index.
        identity_mask: Single-identity uint32 masks [T, L], zero for padding.
        valid: Boolean [T, L] mask of complete, non-trash delayed connections.
        prerequisite_count: Int8 stage counts [T, L], zero for invalid lanes.
        prerequisite_masks: Uint32 required identities [T, L, S]; unused stages
            are zero.
        candidate_card_ids: Int8 Stable Card IDs [T, L, S, H], ordered from
            newest to oldest hand slot and padded with -1.
        candidate_counts: Retained candidate counts [T, L, S].
        prerequisite_kinds: Uint8 RouteKind values [T, L, S] for established
            Play, Prompt, or Finesse; unused stages have NONE.
        prerequisite_owners: Owner seats [T, L, S], -1 for unused stages.
    """

    identity: jax.Array
    identity_mask: jax.Array
    valid: jax.Array
    prerequisite_count: jax.Array
    prerequisite_masks: jax.Array
    candidate_card_ids: jax.Array
    candidate_counts: jax.Array
    prerequisite_kinds: jax.Array
    prerequisite_owners: jax.Array


def _identity_lanes(pre: hsm_types.PreAction) -> tuple[jax.Array, ...]:
    """List the possible focus identities in five fixed entries.

    Read the identities allowed for the focus card and sort their identity
    numbers. Keep the first five entries, mark unused entries as invalid, and
    give each valid identity its corresponding bit.

    Args:
        pre: Candidate actions with focus_visible_identity_mask shaped [T].

    Returns:
        A tuple (identities, masks, valid), each shaped [T, L]. Identities are
        safe normalized gather indices, masks are uint32 single-identity bits,
        and valid distinguishes supported identities from padding.
    """
    supported = (
        pre.focus_visible_identity_mask[:, None] & hsm_types.IDENTITY_BITS
    ) != 0
    sentinel = jnp.int32(hsm_types.NUM_IDENTITIES)
    ordered = jnp.sort(
        jnp.where(supported, hsm_types.IDENTITY_INDEX[None, :], sentinel),
        axis=1,
    )
    lanes = ordered[:, :MAX_CONNECTION_LANES]
    valid = lanes < hsm_types.NUM_IDENTITIES
    safe = jnp.clip(lanes, 0, hsm_types.NUM_IDENTITIES - 1)
    lane_bits = jnp.left_shift(jnp.uint32(1), safe.astype(jnp.uint32))
    return safe, jnp.where(valid, lane_bits, jnp.uint32(0)), valid


@struct.dataclass
class PrerequisitePlan:
    """Store the cards and convention roles found for each required play.

    Record whether a supplier was found for each missing rank and whether it
    needs a Finesse. Keep the owner, role, and candidate cards together so a
    connection can use the same choices.

    Attributes:
        found: Boolean [Q] mask indicating a supported supplier.
        finesse: Boolean [Q] mask indicating a newly required Finesse.
        kinds: Int8 RouteKind values [Q] for Play, Prompt, Finesse, or NONE.
        owners: Int8 responsible owner seats [Q].
        candidate_card_ids: Int8 Stable Card IDs [Q, H], newest slot first, with
            -1 padding. A Finesse has one candidate in the first position.
        candidate_counts: Int8 retained candidate counts [Q].
    """

    found: jax.Array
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
) -> tuple[jax.Array, ...]:
    """Find gotten cards that could supply a required identity.

    Read the current cards and the identities the actor can consider, then
    exclude the focus card. Check which owners are known to hold the required
    identity, using the actor's hidden-hand proof for their own cards. Prefer
    exactly known matching cards when any are available.

    Args:
        view: Observer-safe hand and card facts for T rows.
        pre: Candidate actions supplying actor seats [T].
        required_bits: Required identity masks shaped [T, *query_axes].
        focus_card_ids: Excluded Stable Card IDs, with required_bits.shape.
        context: Good Touch evidence including actor domains [T, H] and required
            identity masks [T].

    Returns:
        A tuple (hands, selected, owner_proven). Hands and the Boolean selected
        mask have shape [T, *query_axes, P, H]; owner_proven has shape [T,
        *query_axes, P] and records supplier guarantees before exact-candidate
        preference.
    """
    hands, valid, gotten, domains = _hand_facts(view)
    players = jnp.arange(hands.shape[1])
    actor_owner = players[None, :] == pre.actor[:, None]
    domains = jnp.where(
        actor_owner[..., None], context.actor_identity_domains[:, None], domains
    )
    shape = required_bits.shape + hands.shape[1:]
    expanded_hands = jnp.broadcast_to(
        _expand_queries(hands, required_bits), shape
    )
    expanded_domains = _expand_queries(domains, required_bits)
    option = (
        _expand_queries(valid & gotten, required_bits)
        & ((expanded_domains & required_bits[..., None, None]) != 0)
        & (expanded_hands != focus_card_ids[..., None, None])
    )
    actor_mask = _expand_queries(actor_owner, required_bits)
    actor_options = jnp.any(option & actor_mask[..., None], axis=-2)
    required = _expand_queries(
        context.actor_required_identity_mask, required_bits
    )
    actor_proven = jnp.any(actor_options, axis=-1) & (
        (required & required_bits) != 0
    )
    owner_proven = (jnp.any(option, axis=-1) & ~actor_mask) | (
        actor_mask & actor_proven[..., None]
    )
    exact = option & (expanded_domains == required_bits[..., None, None])
    has_exact = jnp.any(exact, axis=(-2, -1))
    selected = jnp.where(has_exact[..., None, None], exact, option)
    return expanded_hands, selected & owner_proven[..., None], owner_proven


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
    """
    players, hand_size = hands.shape[-2:]
    flat_shape = hands.shape[:-2] + (players * hand_size,)
    flat_selected = selected.reshape(flat_shape)
    flat_hands = hands.reshape(flat_shape)
    slots = jnp.tile(jnp.arange(hand_size, dtype=jnp.int32), players)
    order = jnp.argsort(
        jnp.where(flat_selected, slots, -1), axis=-1, descending=True
    )
    ordered = jnp.take_along_axis(flat_hands, order, axis=-1)
    valid = jnp.take_along_axis(flat_selected, order, axis=-1)
    cards = jnp.where(valid, ordered, -1)[..., :hand_size]
    counts = jnp.minimum(jnp.sum(flat_selected, axis=-1), hand_size)
    return cards.astype(jnp.int8), counts.astype(jnp.int8)


def _clued_prerequisites(
    view: hsm_types.SafeProjection,
    pre: hsm_types.PreAction,
    required_bits: jax.Array,
    focus_card_ids: jax.Array,
    context: good_touch_semantics.GoodTouchContext,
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

    Returns:
        A tuple (unique, owner_count, owner, cards, counts, established). Except
        cards, all arrays have required_bits.shape; cards appends an H axis.
        Unique marks exactly one proven owner, owner_count counts proven owners,
        owner gives the selected seat, cards and counts describe its candidates,
        and established marks an existing Play guarantee. Owner and candidate
        fields are placeholders when unique is false.
    """
    hands, selected, owner_proven = _prompt_options(
        view, pre, required_bits, focus_card_ids, context
    )
    owner_count = jnp.sum(owner_proven, axis=-1)
    owner = jnp.argmax(owner_proven, axis=-1)
    established, eligible = _established_dependencies(
        view, pre, context, required_bits, owner
    )
    unique = owner_count == 1
    established &= unique
    selected &= ~established[..., None, None] | eligible
    cards, counts = _ordered_candidates(hands, selected)
    return unique, owner_count, owner, cards, counts, established


def finesse_positions(
    view: hsm_types.SafeProjection,
) -> tuple[jax.Array, ...]:
    """Find each owner's next possible Finesse card.

    Choose the highest-numbered occupied slot whose card is not gotten. Read
    that card's possible identities and mark the position as unavailable if the
    hand has no such card or already contains a Finesse meaning.

    Args:
        view: Observer-safe state with hands and card notes shaped [T, P, H,
            ...].

    Returns:
        A tuple (cards, domains, eligible), each shaped [T, P]. Cards contain
        Stable Card IDs, domains contain packed actor-view identity masks, and
        eligible marks owners with an unblocked Finesse position.
    """
    hands, valid, gotten, domains = _hand_facts(view)
    slots = jnp.arange(hands.shape[2])
    position = jnp.max(jnp.where(valid & ~gotten, slots, -1), axis=-1)
    safe_position = jnp.clip(position, 0, hands.shape[2] - 1)[..., None]
    cards = jnp.take_along_axis(hands, safe_position, axis=-1)[..., 0]
    domains = jnp.take_along_axis(domains, safe_position, axis=-1)[..., 0]
    meanings = view.card_notes.masks[..., int(hsm_types.CardNoteKind.FINESSE)]
    blocked = jnp.any(valid & (meanings != 0), axis=-1)
    return cards, domains, (position >= 0) & ~blocked


def _finesse_candidate(
    view: hsm_types.SafeProjection,
    pre: hsm_types.PreAction,
    required_bits: jax.Array,
    target_players: jax.Array,
    prompt_owner_count: jax.Array,
    topology: game_topology.Topology,
) -> tuple[jax.Array, ...]:
    """Find a single Finesse supplier before the clue recipient's turn.

    Look at each owner's available Finesse position. Keep owners who act after
    the giver but before the recipient and whose card could supply the required
    identity. Allow a Finesse only when there is no Prompt owner and exactly one
    owner qualifies.

    Args:
        view: Observer-safe hand and Finesse-note evidence for T rows.
        pre: Candidate actions supplying actor seats [T].
        required_bits: First-stage identity masks shaped [T, *query_axes].
        target_players: Target seats with required_bits.shape.
        prompt_owner_count: Proven clued-owner counts with required_bits.shape.
        topology: Static player count used for cyclic turn distances.

    Returns:
        A tuple (unique, owner, card), each with required_bits.shape. Unique is
        a Boolean validity mask; owner and card are int8 seat and Stable Card ID
        values, meaningful only where unique is true.
    """
    cards, domains, eligible = finesse_positions(view)
    players = jnp.arange(view.hand_card_ids.shape[1])
    owner_distance = (players[None] - pre.actor[:, None]) % topology.num_players
    actor = _expand_queries(pre.actor, required_bits)
    target_distance = (target_players - actor) % topology.num_players
    distance = _expand_queries(owner_distance, required_bits)
    qualifies = (
        _expand_queries(eligible, required_bits)
        & (distance > 0)
        & (distance < target_distance[..., None])
        & (
            (_expand_queries(domains, required_bits) & required_bits[..., None])
            != 0
        )
        & (prompt_owner_count[..., None] == 0)
    )
    owner = jnp.argmax(qualifies, axis=-1)
    expanded_cards = jnp.broadcast_to(
        _expand_queries(cards, required_bits), qualifies.shape
    )
    card = jnp.take_along_axis(expanded_cards, owner[..., None], axis=-1)[
        ..., 0
    ]
    return (
        jnp.sum(qualifies, axis=-1) == 1,
        owner.astype(jnp.int8),
        card.astype(jnp.int8),
    )


def _established_dependencies(
    view: hsm_types.SafeProjection,
    pre: hsm_types.PreAction,
    context: good_touch_semantics.GoodTouchContext,
    required_bits: jax.Array,
    owners: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Read which owners and cards already support the required Play.

    Find the established Play identities and candidate cards for each owner.
    Check them against the required identity and return the selected owner's
    proof together with the eligible-card flags.

    Args:
        view: Observer-safe state for T rows.
        pre: Candidate actions for the same rows.
        context: Good Touch evidence consumed by established Play projection.
        required_bits: Required identities shaped [T, *query_axes].
        owners: Owner seats to gather, with required_bits.shape.

    Returns:
        A tuple (proven, eligible). Proven is Boolean with required_bits.shape;
        eligible is Boolean shaped [T, *query_axes, P, H] and identifies cards
        carrying retained Play evidence for the queried identity.
    """
    proof = play_semantics.established_play_membership(view, pre, context)
    masks = identity_masks.pack_membership(proof.retained)
    proven = (
        _expand_queries(masks, required_bits) & required_bits[..., None]
    ) != 0
    eligible = (
        _expand_queries(proof.retained_card_masks, required_bits)
        & required_bits[..., None, None]
    ) != 0
    return (
        jnp.take_along_axis(proven, owners[..., None], axis=-1)[..., 0],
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


def resolve_prerequisites(
    view: hsm_types.SafeProjection,
    pre: hsm_types.PreAction,
    required_bits: jax.Array,
    focus_card_ids: jax.Array,
    target_players: jax.Array,
    topology: game_topology.Topology,
    context: good_touch_semantics.GoodTouchContext,
) -> PrerequisitePlan:
    """Choose suppliers and roles for the plays a connection needs.

    Look for gotten suppliers and established Plays for every missing rank. Also
    look for a Finesse supplier for the first missing rank when no Prompt is
    available. Choose each step's role and return its owner and candidate cards.

    Args:
        view: Observer-safe hand and role evidence for T rows.
        pre: Candidate actions supplying actor seats [T].
        required_bits: Required identity masks shaped [T, *query_axes, S], with
            a nonempty final prerequisite-stage axis.
        focus_card_ids: Excluded Stable Card IDs with required_bits.shape.
        target_players: Target seats shaped [T, *query_axes], without stage
            axis.
        topology: Static player count for turn-order checks.
        context: Good Touch context for the same rows.

    Returns:
        An immutable PrerequisitePlan preserving required_bits.shape in scalar
        fields and appending H to candidate_card_ids. Consumers must honor
        found; this function does not allocate routes or update the supplied
        state.
    """
    prompt, owner_count, owners, cards, counts, established = (
        _clued_prerequisites(view, pre, required_bits, focus_card_ids, context)
    )
    finesse, finesse_owner, finesse_card = _finesse_candidate(
        view,
        pre,
        required_bits[..., 0],
        target_players,
        owner_count[..., 0],
        topology,
    )
    first = jnp.arange(required_bits.shape[-1]) == 0
    use_finesse = first & finesse[..., None] & ~prompt
    kinds = _prerequisite_kinds(established, prompt, use_finesse)
    candidate_axis = jnp.arange(cards.shape[-1])
    finesse_cards = jnp.where(
        candidate_axis == 0, finesse_card[..., None, None], -1
    )
    return PrerequisitePlan(
        found=prompt | use_finesse,
        finesse=use_finesse,
        kinds=kinds.astype(jnp.int8),
        owners=jnp.where(use_finesse, finesse_owner[..., None], owners).astype(
            jnp.int8
        ),
        candidate_card_ids=jnp.where(
            use_finesse[..., None], finesse_cards, cards
        ).astype(jnp.int8),
        candidate_counts=jnp.where(use_finesse, 1, counts).astype(jnp.int8),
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
    colors = focus_identity // 5
    firework_shape = (
        (focus_identity.shape[0],) + (1,) * (focus_identity.ndim - 2) + (5,)
    )
    heights = jnp.take_along_axis(
        view.public_fireworks.reshape(firework_shape), colors, axis=-1
    )
    gap = focus_identity % 5 - heights
    position = jnp.arange(hsm_types.MAX_PREREQUISITES)
    required_identity = colors[..., None] * 5 + heights[..., None] + position
    required_bits = jnp.left_shift(
        jnp.uint32(1),
        jnp.clip(required_identity, 0, hsm_types.NUM_IDENTITIES - 1).astype(
            jnp.uint32
        ),
    )
    return gap, required_bits, position < gap[..., None]


def connection_plan(
    view: hsm_types.SafeProjection,
    pre: hsm_types.PreAction,
    topology: game_topology.Topology,
    context: good_touch_semantics.GoodTouchContext,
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

    Returns:
        An immutable ConnectionPlan with five focus lanes per row. Valid marks
        complete delayed connections; stage fields may retain intermediate
        evidence in invalid lanes. No persistent state is advanced or allocated.
    """
    identity, identity_mask, lane_supported = _identity_lanes(pre)
    gap, required_bits, needed = prerequisite_identities(view, identity)
    focus_ids = jnp.broadcast_to(
        pre.focus_card_id[:, None, None], required_bits.shape
    )
    target = jnp.broadcast_to(pre.target_player[:, None], identity.shape)
    plan = resolve_prerequisites(
        view, pre, required_bits, focus_ids, target, topology, context
    )
    all_found = jnp.all(~needed | plan.found, axis=-1)
    trash = jnp.take_along_axis(
        trash_semantics.trash_identity_membership(view, pre.focus_card_id),
        identity,
        axis=1,
    )
    valid = (
        lane_supported
        & (gap > 0)
        & (gap <= hsm_types.MAX_PREREQUISITES)
        & ~trash
        & all_found
    )
    return ConnectionPlan(
        identity=identity.astype(jnp.int8),
        identity_mask=identity_mask,
        valid=valid,
        prerequisite_count=jnp.where(valid, gap, 0).astype(jnp.int8),
        prerequisite_masks=jnp.where(needed, required_bits, jnp.uint32(0)),
        candidate_card_ids=jnp.where(
            needed[..., None], plan.candidate_card_ids, -1
        ),
        candidate_counts=jnp.where(needed, plan.candidate_counts, 0),
        prerequisite_kinds=jnp.where(needed, plan.kinds, 0).astype(jnp.uint8),
        prerequisite_owners=jnp.where(needed, plan.owners, -1),
    )


def expand_connection_lanes(plan: ConnectionPlan) -> jax.Array:
    """Mark every identity that has a valid connection plan.

    Compare each valid plan's focus identity with the full list of card
    identities. Combine matching plans into one true-or-false flag per identity.

    Args:
        plan: Connection plan with identity and valid shaped [T, L].

    Returns:
        Boolean supported-identity membership shaped [T, 25].
    """
    return jnp.any(
        plan.valid[:, :, None]
        & (
            plan.identity[:, :, None]
            == hsm_types.IDENTITY_INDEX.astype(jnp.int8)[None, None]
        ),
        axis=1,
    )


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
