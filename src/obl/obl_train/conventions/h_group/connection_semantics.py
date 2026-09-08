"""Fixed-shape Prompt/Finesse construction for the reward prototype."""

from __future__ import annotations

import jax.numpy as jnp
from flax import struct

from .good_touch_semantics import GoodTouchContext
from .play_semantics import established_play_membership
from .topology import Topology
from .trash_semantics import trash_identity_membership
from .types import (
    IDENTITY_BITS,
    IDENTITY_INDEX,
    MAX_CARDS,
    MAX_PREREQUISITES,
    NUM_IDENTITIES,
    CardNoteKind,
    RouteKind,
    _PreAction,
    _SafeProjection,
)

MAX_CONNECTION_LANES = 5


@struct.dataclass
class ConnectionPlan:
    """One bounded connection route per compatible focus identity."""

    identity: jnp.ndarray
    identity_mask: jnp.ndarray
    valid: jnp.ndarray
    prerequisite_count: jnp.ndarray
    prerequisite_masks: jnp.ndarray
    candidate_card_ids: jnp.ndarray
    candidate_counts: jnp.ndarray
    prerequisite_kinds: jnp.ndarray
    prerequisite_owners: jnp.ndarray


def _identity_lanes(pre: _PreAction) -> tuple[jnp.ndarray, ...]:
    """Compact supported focus identities into five fixed route lanes."""

    supported = (pre.focus_visible_identity_mask[:, None] & IDENTITY_BITS) != 0
    sentinel = jnp.int32(NUM_IDENTITIES)
    ordered = jnp.sort(jnp.where(supported, IDENTITY_INDEX[None, :], sentinel), axis=1)
    lanes = ordered[:, :MAX_CONNECTION_LANES]
    valid = lanes < NUM_IDENTITIES
    safe = jnp.clip(lanes, 0, NUM_IDENTITIES - 1)
    lane_bits = jnp.left_shift(jnp.uint32(1), safe.astype(jnp.uint32))
    return safe, jnp.where(valid, lane_bits, jnp.uint32(0)), valid


@struct.dataclass
class PrerequisitePlan:
    """One shared role and candidate prescription per queried prerequisite."""

    found: jnp.ndarray
    finesse: jnp.ndarray
    kinds: jnp.ndarray
    owners: jnp.ndarray
    candidate_card_ids: jnp.ndarray
    candidate_counts: jnp.ndarray


def _expand_queries(values: jnp.ndarray, queries: jnp.ndarray) -> jnp.ndarray:
    """Broadcast batch-first facts over arbitrary leading identity queries."""

    return values.reshape(
        (values.shape[0],) + (1,) * (queries.ndim - 1) + values.shape[1:]
    )


def _hand_facts(summary: _SafeProjection) -> tuple[jnp.ndarray, ...]:
    """Gather current hands, touches, and actor-view identity domains."""

    batch = jnp.arange(summary.early_game.shape[0])[:, None, None]
    hands = summary.hand_card_ids
    cards = jnp.clip(hands, 0, MAX_CARDS - 1)
    return (
        hands,
        hands >= 0,
        summary.gotten[batch, cards],
        summary.subject_identity_masks[batch, cards],
    )


def _prompt_options(
    summary: _SafeProjection,
    pre: _PreAction,
    required_bits: jnp.ndarray,
    focus_card_ids: jnp.ndarray,
    context: GoodTouchContext,
) -> tuple[jnp.ndarray, ...]:
    """Gather clued suppliers using safe actor domains and visible evidence."""

    hands, valid, gotten, domains = _hand_facts(summary)
    players = jnp.arange(hands.shape[1])
    actor_owner = players[None, :] == pre.actor[:, None]
    domains = jnp.where(
        actor_owner[..., None], context.actor_identity_domains[:, None], domains
    )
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
    exact = option & (expanded_domains == required_bits[..., None, None])
    has_exact = jnp.any(exact, axis=(-2, -1))
    selected = jnp.where(has_exact[..., None, None], exact, option)
    return expanded_hands, selected & owner_proven[..., None], owner_proven


def _ordered_candidates(
    hands: jnp.ndarray, selected: jnp.ndarray
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Keep one owner's matching candidates in canonical left-to-right order."""

    players, hand_size = hands.shape[-2:]
    flat_shape = hands.shape[:-2] + (players * hand_size,)
    flat_selected = selected.reshape(flat_shape)
    flat_hands = hands.reshape(flat_shape)
    slots = jnp.tile(jnp.arange(hand_size, dtype=jnp.int32), players)
    order = jnp.argsort(jnp.where(flat_selected, slots, -1), axis=-1, descending=True)
    ordered = jnp.take_along_axis(flat_hands, order, axis=-1)
    valid = jnp.take_along_axis(flat_selected, order, axis=-1)
    cards = jnp.where(valid, ordered, -1)[..., :hand_size]
    counts = jnp.minimum(jnp.sum(flat_selected, axis=-1), hand_size)
    return cards.astype(jnp.int8), counts.astype(jnp.int8)


def _clued_prerequisites(
    summary: _SafeProjection,
    pre: _PreAction,
    required_bits: jnp.ndarray,
    focus_card_ids: jnp.ndarray,
    context: GoodTouchContext,
) -> tuple[jnp.ndarray, ...]:
    """Retain only candidates carrying their established owner's Play evidence."""

    hands, selected, owner_proven = _prompt_options(
        summary, pre, required_bits, focus_card_ids, context
    )
    owner_count = jnp.sum(owner_proven, axis=-1)
    owner = jnp.argmax(owner_proven, axis=-1)
    established, eligible = _established_dependencies(
        summary, pre, context, required_bits, owner
    )
    unique = owner_count == 1
    established &= unique
    selected &= ~established[..., None, None] | eligible
    cards, counts = _ordered_candidates(hands, selected)
    return unique, owner_count, owner, cards, counts, established


def _finesse_positions(summary: _SafeProjection) -> tuple[jnp.ndarray, ...]:
    """Gather each owner's effective unclued position and blocking obligation."""

    hands, valid, gotten, domains = _hand_facts(summary)
    slots = jnp.arange(hands.shape[2])
    position = jnp.max(jnp.where(valid & ~gotten, slots, -1), axis=-1)
    safe_position = jnp.clip(position, 0, hands.shape[2] - 1)[..., None]
    cards = jnp.take_along_axis(hands, safe_position, axis=-1)[..., 0]
    domains = jnp.take_along_axis(domains, safe_position, axis=-1)[..., 0]
    meanings = summary.card_notes.masks[..., int(CardNoteKind.FINESSE)]
    blocked = jnp.any(valid & (meanings != 0), axis=-1)
    return cards, domains, (position >= 0) & ~blocked


def _finesse_candidate(
    summary: _SafeProjection,
    pre: _PreAction,
    required_bits: jnp.ndarray,
    target_players: jnp.ndarray,
    prompt_owner_count: jnp.ndarray,
    topology: Topology,
) -> tuple[jnp.ndarray, ...]:
    """Resolve the first prerequisite across any candidate-clue query shape."""

    cards, domains, eligible = _finesse_positions(summary)
    players = jnp.arange(summary.hand_card_ids.shape[1])
    owner_distance = (players[None] - pre.actor[:, None]) % topology.num_players
    actor = _expand_queries(pre.actor, required_bits)
    target_distance = (target_players - actor) % topology.num_players
    distance = _expand_queries(owner_distance, required_bits)
    qualifies = (
        _expand_queries(eligible, required_bits)
        & (distance > 0)
        & (distance < target_distance[..., None])
        & ((_expand_queries(domains, required_bits) & required_bits[..., None]) != 0)
        & (prompt_owner_count[..., None] == 0)
    )
    owner = jnp.argmax(qualifies, axis=-1)
    expanded_cards = jnp.broadcast_to(
        _expand_queries(cards, required_bits), qualifies.shape
    )
    card = jnp.take_along_axis(expanded_cards, owner[..., None], axis=-1)[..., 0]
    return (
        jnp.sum(qualifies, axis=-1) == 1,
        owner.astype(jnp.int8),
        card.astype(jnp.int8),
    )


def _established_dependencies(
    summary: _SafeProjection,
    pre: _PreAction,
    context: GoodTouchContext,
    required_bits: jnp.ndarray,
    owners: jnp.ndarray,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Return the selected owner's guarantee and each candidate's Play evidence."""

    proof = established_play_membership(summary, pre, context)
    masks = jnp.bitwise_or.reduce(
        jnp.where(proof.retained, IDENTITY_BITS, jnp.uint32(0)), axis=-1
    )
    proven = (_expand_queries(masks, required_bits) & required_bits[..., None]) != 0
    eligible = (
        _expand_queries(proof.retained_card_masks, required_bits)
        & required_bits[..., None, None]
    ) != 0
    return jnp.take_along_axis(proven, owners[..., None], axis=-1)[..., 0], eligible


def resolve_prerequisites(
    summary: _SafeProjection,
    pre: _PreAction,
    required_bits: jnp.ndarray,
    focus_card_ids: jnp.ndarray,
    target_players: jnp.ndarray,
    topology: Topology,
    context: GoodTouchContext,
) -> PrerequisitePlan:
    """Resolve established Play, new Prompt, and Finesse roles once."""

    prompt, owner_count, owners, cards, counts, established = _clued_prerequisites(
        summary, pre, required_bits, focus_card_ids, context
    )
    finesse, finesse_owner, finesse_card = _finesse_candidate(
        summary,
        pre,
        required_bits[..., 0],
        target_players,
        owner_count[..., 0],
        topology,
    )
    first = jnp.arange(required_bits.shape[-1]) == 0
    use_finesse = first & finesse[..., None] & ~prompt
    kinds = jnp.where(
        established,
        int(RouteKind.PLAY),
        jnp.where(
            prompt,
            int(RouteKind.PROMPT),
            jnp.where(use_finesse, int(RouteKind.FINESSE), int(RouteKind.NONE)),
        ),
    )
    candidate_axis = jnp.arange(cards.shape[-1])
    finesse_cards = jnp.where(candidate_axis == 0, finesse_card[..., None, None], -1)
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
    summary: _SafeProjection, focus_identity: jnp.ndarray
) -> tuple[jnp.ndarray, ...]:
    """Return missing rank identities for arbitrary focus query dimensions."""

    colors = focus_identity // 5
    firework_shape = (
        (focus_identity.shape[0],) + (1,) * (focus_identity.ndim - 2) + (5,)
    )
    heights = jnp.take_along_axis(
        summary.public_fireworks.reshape(firework_shape), colors, axis=-1
    )
    gap = focus_identity % 5 - heights
    position = jnp.arange(MAX_PREREQUISITES)
    required_identity = colors[..., None] * 5 + heights[..., None] + position
    required_bits = jnp.left_shift(
        jnp.uint32(1),
        jnp.clip(required_identity, 0, NUM_IDENTITIES - 1).astype(jnp.uint32),
    )
    return gap, required_bits, position < gap[..., None]


def connection_plan(
    summary: _SafeProjection,
    pre: _PreAction,
    topology: Topology,
    context: GoodTouchContext,
) -> ConnectionPlan:
    """Construct complete bounded connections using shared prerequisite roles."""

    identity, identity_mask, lane_supported = _identity_lanes(pre)
    gap, required_bits, needed = prerequisite_identities(summary, identity)
    focus_ids = jnp.broadcast_to(pre.focus_card_id[:, None, None], required_bits.shape)
    target = jnp.broadcast_to(pre.target_player[:, None], identity.shape)
    plan = resolve_prerequisites(
        summary, pre, required_bits, focus_ids, target, topology, context
    )
    all_found = jnp.all(~needed | plan.found, axis=-1)
    trash = jnp.take_along_axis(
        trash_identity_membership(summary, pre.focus_card_id), identity, axis=1
    )
    valid = lane_supported & (gap > 0) & (gap <= MAX_PREREQUISITES) & ~trash & all_found
    return ConnectionPlan(
        identity=identity.astype(jnp.int8),
        identity_mask=identity_mask,
        valid=valid,
        prerequisite_count=jnp.where(valid, gap, 0).astype(jnp.int8),
        prerequisite_masks=jnp.where(needed, required_bits, jnp.uint32(0)),
        candidate_card_ids=jnp.where(needed[..., None], plan.candidate_card_ids, -1),
        candidate_counts=jnp.where(needed, plan.candidate_counts, 0),
        prerequisite_kinds=jnp.where(needed, plan.kinds, 0).astype(jnp.uint8),
        prerequisite_owners=jnp.where(needed, plan.owners, -1),
    )


def expand_connection_lanes(plan: ConnectionPlan) -> jnp.ndarray:
    """Expand compact connection lanes to the 25-identity rule axis."""

    return jnp.any(
        plan.valid[:, :, None]
        & (plan.identity[:, :, None] == IDENTITY_INDEX.astype(jnp.int8)[None, None]),
        axis=1,
    )


def unique_connection_count(plan: ConnectionPlan) -> jnp.ndarray:
    """Count distinct future behaviors after compatible identity merging."""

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
