"""Fixed-shape Prompt/Finesse construction for the reward prototype."""

from __future__ import annotations

import jax.numpy as jnp
from flax import struct

from .good_touch_semantics import GoodTouchContext, good_touch_context, hall_feasible
from .types import (
    MAX_CARDS,
    MAX_PREREQUISITES,
    NUM_IDENTITIES,
    _PreAction,
    HSMState,
    RouteKind,
)
from .topology import Topology
from .trash_semantics import trash_identity_membership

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

    identities = jnp.arange(NUM_IDENTITIES, dtype=jnp.int32)
    bits = jnp.left_shift(jnp.uint32(1), identities.astype(jnp.uint32))
    supported = (pre.focus_visible_identity_mask[:, None] & bits) != 0
    sentinel = jnp.int32(NUM_IDENTITIES)
    ordered = jnp.sort(jnp.where(supported, identities[None, :], sentinel), axis=1)
    lanes = ordered[:, :MAX_CONNECTION_LANES]
    valid = lanes < NUM_IDENTITIES
    safe = jnp.clip(lanes, 0, NUM_IDENTITIES - 1)
    lane_bits = jnp.left_shift(jnp.uint32(1), safe.astype(jnp.uint32))
    return safe, jnp.where(valid, lane_bits, jnp.uint32(0)), valid


def _hand_facts(summary: HSMState, pre: _PreAction) -> tuple[jnp.ndarray, ...]:
    """Gather card ids, validity, gotten state, and actor-view domains."""

    batch_size = summary.early_game.shape[0]
    batch = jnp.arange(batch_size, dtype=jnp.int32)[:, None, None]
    hands = summary.hand_card_ids
    valid = hands >= 0
    safe_cards = jnp.clip(hands, 0, MAX_CARDS - 1)
    gotten = summary.literal_gotten[batch, safe_cards]
    domains = pre.observer_identity_masks[batch, safe_cards]
    return hands, valid, gotten, domains


def prompt_candidates(
    summary: HSMState,
    pre: _PreAction,
    required_bits: jnp.ndarray,
    focus_card_ids: jnp.ndarray,
    topology: Topology,
    context: GoodTouchContext | None = None,
) -> tuple[jnp.ndarray, ...]:
    """Prove required Prompt presence and return one owner's candidates."""

    context = good_touch_context(summary, pre) if context is None else context
    hands, valid, gotten, domains = _hand_facts(summary, pre)
    batch_size = summary.early_game.shape[0]
    num_players = summary.hand_card_ids.shape[1]
    hand_size = summary.hand_card_ids.shape[2]
    players = jnp.arange(num_players, dtype=jnp.int32)
    query_dims = required_bits.ndim - 1
    query_shape = (batch_size,) + (1,) * query_dims
    actor = jnp.clip(pre.actor.astype(jnp.int32), 0, num_players - 1)
    actor_owner = players[None, :] == actor[:, None]
    domains = jnp.where(
        actor_owner[:, :, None], context.actor_identity_domains[:, None], domains
    )
    hand_shape = required_bits.shape + (num_players, hand_size)
    owner_shape = required_bits.shape + (num_players,)
    expanded_hands = jnp.broadcast_to(
        hands.reshape((batch_size,) + (1,) * query_dims + hands.shape[1:]),
        hand_shape,
    )
    expanded_domains = domains.reshape(
        (batch_size,) + (1,) * query_dims + domains.shape[1:]
    )
    support = (expanded_domains & required_bits[..., None, None]) != 0
    option = (
        valid.reshape((batch_size,) + (1,) * query_dims + valid.shape[1:])
        & gotten.reshape((batch_size,) + (1,) * query_dims + gotten.shape[1:])
        & support
        & (expanded_hands != focus_card_ids[..., None, None])
        & (players < topology.num_players).reshape(
            (1,) + (1,) * query_dims + (num_players, 1)
        )
    )
    exact = option & (expanded_domains == required_bits[..., None, None])
    owner_options = jnp.any(option, axis=-1)
    actor_mask = jnp.broadcast_to(
        actor_owner.reshape((batch_size,) + (1,) * query_dims + (num_players,)),
        owner_shape,
    )
    actor_options = jnp.any(option & actor_mask[..., None], axis=-2)
    actor_domains = jnp.broadcast_to(
        context.actor_identity_domains.reshape(query_shape + (hand_size,)),
        required_bits.shape + (hand_size,),
    )
    excluded = jnp.where(
        actor_options,
        actor_domains & ~required_bits[..., None],
        actor_domains,
    )
    actor_valid = jnp.broadcast_to(
        context.actor_card_valid.reshape(query_shape + (hand_size,)), excluded.shape
    )
    capacities = jnp.broadcast_to(
        context.remaining_copy_capacities.reshape(query_shape + (NUM_IDENTITIES,)),
        required_bits.shape + (NUM_IDENTITIES,),
    )
    base_feasible = context.base_feasible.reshape(query_shape)
    actor_proven = base_feasible & ~hall_feasible(excluded, actor_valid, capacities)
    owner_proven = (owner_options & ~actor_mask) | (
        actor_mask & actor_proven[..., None]
    )
    owner_count = jnp.sum(owner_proven, axis=-1)
    owner = jnp.argmax(owner_proven.astype(jnp.int8), axis=-1)
    unique = owner_count == 1
    has_exact = jnp.any(exact, axis=(-2, -1))
    selected = jnp.where(has_exact[..., None, None], exact, option)
    selected &= owner_proven[..., None]
    flat_option = selected.reshape(required_bits.shape + (num_players * hand_size,))
    flat_hands = expanded_hands.reshape(
        required_bits.shape + (num_players * hand_size,)
    )
    flat_slots = jnp.tile(jnp.arange(hand_size, dtype=jnp.int32), num_players)
    # Higher slots are leftmost in the canonical hand representation.
    slot_shape = (1,) * required_bits.ndim + (num_players * hand_size,)
    order_key = jnp.where(flat_option, flat_slots.reshape(slot_shape), -1)
    order = jnp.argsort(order_key, axis=-1, descending=True)
    ordered_cards = jnp.take_along_axis(flat_hands, order, axis=-1)
    ordered_valid = jnp.take_along_axis(flat_option, order, axis=-1)
    candidates = jnp.where(ordered_valid, ordered_cards, -1)[..., :hand_size]
    counts = jnp.minimum(jnp.sum(flat_option, axis=-1), hand_size)
    return (
        unique,
        owner_count,
        owner,
        candidates.astype(jnp.int8),
        counts.astype(jnp.int8),
    )


def _blocked_finesse_owners(summary: HSMState) -> jnp.ndarray:
    """Mark players already carrying an unresolved Finesse obligation."""

    player_axis = jnp.arange(summary.hand_card_ids.shape[1], dtype=jnp.int8)
    blocked = (
        summary.route_active[:, :, None]
        & (summary.route_kind[:, :, None] == int(RouteKind.FINESSE))
        & (summary.route_owner[:, :, None] == player_axis[None, None, :])
    )
    return jnp.any(blocked, axis=1)


def _finesse_candidate(
    summary: HSMState,
    pre: _PreAction,
    required_bits: jnp.ndarray,
    target_distance: jnp.ndarray,
    prompt_owner_count: jnp.ndarray,
    topology: Topology,
) -> tuple[jnp.ndarray, ...]:
    """Return the unique intervening owner's effective finesse position."""

    hands, valid, gotten, visible = _hand_facts(summary, pre)
    num_players = summary.hand_card_ids.shape[1]
    hand_size = summary.hand_card_ids.shape[2]
    players = jnp.arange(num_players, dtype=jnp.int32)
    slots = jnp.arange(hand_size, dtype=jnp.int32)
    active = players[None, :] < topology.num_players
    effective_gotten = gotten | jnp.any(
        summary.route_active[:, :, None, None]
        & (summary.route_candidate_card_id[:, :, None, None] == hands[:, None, :, :]),
        axis=1,
    )
    finesse_slot = jnp.max(
        jnp.where(valid & ~effective_gotten, slots[None, None, :], -1), axis=2
    )
    safe_slot = jnp.clip(finesse_slot, 0, hand_size - 1)
    finesse_card = jnp.take_along_axis(hands, safe_slot[..., None], axis=2)[..., 0]
    safe_card = jnp.clip(finesse_card, 0, MAX_CARDS - 1)
    batch = jnp.arange(summary.early_game.shape[0], dtype=jnp.int32)[:, None]
    finesse_domain = visible[batch, players[None, :], safe_slot]
    distance = (players[None, :] - pre.actor[:, None]) % topology.num_players
    between = (distance > 0) & (distance < target_distance[:, None])
    blocked = _blocked_finesse_owners(summary)
    qualifies = (
        active[:, None, :]
        & between[:, None, :]
        & ~blocked[:, None, :]
        & (finesse_slot[:, None, :] >= 0)
        & ((finesse_domain[:, None, :] & required_bits[:, :, None]) != 0)
        & (prompt_owner_count[:, :, 0, None] == 0)
    )
    owner_count = jnp.sum(qualifies, axis=2)
    owner = jnp.argmax(qualifies.astype(jnp.int8), axis=2)
    unique = owner_count == 1
    card = jnp.take_along_axis(finesse_card[:, None, :], owner[..., None], axis=2)[
        ..., 0
    ]
    return unique, owner.astype(jnp.int8), card.astype(jnp.int8)


def connection_plan(
    summary: HSMState,
    pre: _PreAction,
    topology: Topology,
    context: GoodTouchContext | None = None,
) -> ConnectionPlan:
    """Construct every bounded multi-rank Prompt/Finesse connection route."""

    identity, identity_mask, lane_supported = _identity_lanes(pre)
    colors = identity // 5
    ranks = identity % 5
    heights = jnp.take_along_axis(summary.fireworks, colors, axis=1)
    gap = ranks - heights
    position = jnp.arange(MAX_PREREQUISITES, dtype=jnp.int32)
    prerequisite_rank = heights[:, :, None] + position[None, None, :]
    required_identity = colors[:, :, None] * 5 + prerequisite_rank
    required_bits = jnp.left_shift(
        jnp.uint32(1),
        jnp.clip(required_identity, 0, NUM_IDENTITIES - 1).astype(jnp.uint32),
    )
    needed = position[None, None, :] < gap[:, :, None]
    focus_ids = jnp.broadcast_to(pre.focus_card_id[:, None, None], required_bits.shape)
    prompt = prompt_candidates(
        summary, pre, required_bits, focus_ids, topology, context
    )
    target_distance = (pre.target_player - pre.actor) % topology.num_players
    finesse = _finesse_candidate(
        summary,
        pre,
        required_bits[:, :, 0],
        target_distance,
        prompt[1],
        topology,
    )
    first = position[None, None, :] == 0
    use_finesse = first & finesse[0][:, :, None] & ~prompt[0]
    found = prompt[0] | use_finesse
    all_found = jnp.all(~needed | found, axis=2)
    trash = jnp.take_along_axis(
        trash_identity_membership(summary, pre), identity, axis=1
    )
    valid = lane_supported & (gap > 0) & (gap <= MAX_PREREQUISITES) & ~trash & all_found

    candidate_axis = jnp.arange(summary.hand_card_ids.shape[2], dtype=jnp.int32)
    finesse_cards = jnp.where(
        candidate_axis[None, None, None, :] == 0,
        finesse[2][:, :, None, None],
        -1,
    )
    candidates = jnp.where(use_finesse[..., None], finesse_cards, prompt[3])
    counts = jnp.where(use_finesse, 1, prompt[4])
    owners = jnp.where(use_finesse, finesse[1][:, :, None], prompt[2])
    kinds = jnp.where(use_finesse, int(RouteKind.FINESSE), int(RouteKind.PROMPT))
    return ConnectionPlan(
        identity=identity.astype(jnp.int8),
        identity_mask=identity_mask,
        valid=valid,
        prerequisite_count=jnp.where(valid, gap, 0).astype(jnp.int8),
        prerequisite_masks=jnp.where(needed, required_bits, jnp.uint32(0)),
        candidate_card_ids=jnp.where(needed[..., None], candidates, -1).astype(
            jnp.int8
        ),
        candidate_counts=jnp.where(needed, counts, 0).astype(jnp.int8),
        prerequisite_kinds=jnp.where(needed, kinds, 0).astype(jnp.uint8),
        prerequisite_owners=jnp.where(needed, owners, -1).astype(jnp.int8),
    )


def expand_connection_lanes(plan: ConnectionPlan) -> jnp.ndarray:
    """Expand compact connection lanes to the 25-identity rule axis."""

    identities = jnp.arange(NUM_IDENTITIES, dtype=jnp.int8)
    return jnp.any(
        plan.valid[:, :, None] & (plan.identity[:, :, None] == identities[None, None]),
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
