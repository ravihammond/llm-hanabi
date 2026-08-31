"""Central information firewall over raw JAXMARL authority buffers."""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp

from .perspective_state import (
    empty_good_touch_facts,
    initialize_variants,
    project_variant_reasons,
)
from .route_state import effective_gotten
from .route_store import empty_routes
from .topology import Topology
from .types import (
    FULL_IDENTITY_MASK,
    MAX_CARDS,
    MAX_OBSERVER_VARIANTS,
    NUM_IDENTITIES,
    ActionKind,
    HSMState,
    _PublicTransition,
    _SafeProjection,
)


class _ActionFacts(NamedTuple):
    """Public candidate-action geometry projected by the firewall."""

    actor: jax.Array
    action_kind: jax.Array
    card_id: jax.Array
    target_player: jax.Array
    target_card_ids: jax.Array
    clue_value: jax.Array
    clue_is_color: jax.Array
    touched_slots: jax.Array
    touched_card_mask: jax.Array


_COPY_COUNTS = jnp.asarray([3, 2, 2, 2, 1] * 5, dtype=jnp.int8)


def _project_physical_truth(authority_state: object) -> jax.Array:
    """Return physical hands solely for host-side profiler overlay formatting."""

    return authority_state.player_hands


def _pack_identities(values: jax.Array) -> jax.Array:
    """Pack the final 25 identity lanes into uint32 masks."""

    lanes = (
        values
        if values.shape[-1] == NUM_IDENTITIES
        else values.reshape(values.shape[:-2] + (NUM_IDENTITIES,))
    )
    bits = jnp.left_shift(jnp.uint32(1), jnp.arange(NUM_IDENTITIES, dtype=jnp.uint32))
    return jnp.bitwise_or.reduce(jnp.where(lanes != 0, bits, jnp.uint32(0)), axis=-1)


def _initial_hand_ids(batch_size: int, topology: Topology) -> jax.Array:
    """Create reset Stable Card IDs in canonical hand order."""

    born = topology.num_players * topology.hand_size
    ids = jnp.arange(born, dtype=jnp.int8).reshape(
        topology.num_players, topology.hand_size
    )
    return jnp.broadcast_to(ids, (batch_size,) + ids.shape)


def _initialize_state(
    authority_state: object, topology: Topology, route_capacity: int
) -> HSMState:
    """Project a reset authority state into leak-free persistent state."""

    batch_size = authority_state.player_hands.shape[0]
    owner_masks = _pack_identities(authority_state.card_knowledge)
    return HSMState(
        hand_card_ids=_initial_hand_ids(batch_size, topology),
        **initialize_variants(owner_masks),
        **empty_good_touch_facts(batch_size),
        **empty_routes(batch_size, route_capacity, topology.hand_size),
        capacity_overflow=jnp.zeros((batch_size,), dtype=jnp.bool_),
    )


def _scatter_hand_values(
    hand_card_ids: jax.Array,
    values: jax.Array,
    *,
    fill: int | bool,
) -> jax.Array:
    """Scatter current hand-slot values onto the Stable Card axis."""

    batch_size, num_players, hand_size = hand_card_ids.shape
    result = jnp.full((batch_size, MAX_CARDS), fill, dtype=values.dtype)
    batch = jnp.arange(batch_size, dtype=jnp.int32)
    for owner in range(num_players):
        for slot in range(hand_size):
            card = hand_card_ids[:, owner, slot]
            safe_card = jnp.clip(card, 0, MAX_CARDS - 1)
            current = result[batch, safe_card]
            result = result.at[batch, safe_card].set(
                jnp.where(card >= 0, values[:, owner, slot], current)
            )
    return result


def _literal_and_gotten(
    state: HSMState, authority_state: object
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Project current owner literals, positive touches, and physical masks."""

    owner_literals = _pack_identities(authority_state.card_knowledge)
    literal = _scatter_hand_values(state.hand_card_ids, owner_literals, fill=0)
    revealed = jnp.any(
        (authority_state.colors_revealed != 0) | (authority_state.ranks_revealed != 0),
        axis=-1,
    )
    gotten = _scatter_hand_values(state.hand_card_ids, revealed, fill=False)
    physical = _pack_identities(authority_state.player_hands)
    return literal, gotten, physical


def _safe_identities(
    state: HSMState,
    subject: jax.Array,
    owner_literals: jax.Array,
    physical: jax.Array,
    variant_limit: int,
) -> jax.Array:
    """Apply the shared outer-observer/subject-player hiding rule."""

    batch_size, num_players, hand_size = state.hand_card_ids.shape
    result = jnp.zeros((batch_size, variant_limit, MAX_CARDS), dtype=jnp.uint32)
    batch = jnp.arange(batch_size, dtype=jnp.int32)[:, None]
    variant = jnp.arange(variant_limit, dtype=jnp.int32)[None, :]
    outer = state.variant_outer[:, :variant_limit]
    for owner in range(num_players):
        for slot in range(hand_size):
            card = state.hand_card_ids[:, owner, slot]
            safe_card = jnp.clip(card, 0, MAX_CARDS - 1)
            identities = jnp.where(
                outer == owner,
                state.variant_guard_masks[:, :variant_limit, slot],
                jnp.where(
                    subject[:, None] == owner,
                    owner_literals[:, owner, slot, None],
                    physical[:, owner, slot, None],
                ),
            )
            current = result[batch, variant, safe_card[:, None]]
            result = result.at[batch, variant, safe_card[:, None]].set(
                jnp.where(card[:, None] >= 0, identities, current)
            )
    return jnp.where(outer[..., None] >= 0, result, jnp.uint32(0))


def _outer_copy_capacities(
    state: HSMState,
    physical_masks: jax.Array,
    fireworks: jax.Array,
    discards: jax.Array,
    variant_limit: int,
) -> jax.Array:
    """Return exact remaining copies visible outside each outer hand."""

    identities = jnp.arange(NUM_IDENTITIES, dtype=jnp.int32)
    bits = jnp.left_shift(jnp.uint32(1), identities.astype(jnp.uint32))
    played = fireworks[:, identities // 5] > identities % 5
    base = _COPY_COUNTS - discards - played.astype(jnp.int8)
    owner = jnp.arange(state.hand_card_ids.shape[1], dtype=jnp.int8)
    outer = state.variant_outer[:, :variant_limit]
    outside = owner[None, None, :, None] != outer[:, :, None, None]
    visible = outside[..., None] & (
        physical_masks[:, None, :, :, None] == bits[None, None, None, None, :]
    )
    visible_counts = jnp.sum(visible, axis=(2, 3), dtype=jnp.int8)
    return jnp.maximum(base[:, None, :] - visible_counts, 0)


def _project_safe_views(
    state: HSMState,
    authority_state: object,
    subject: jax.Array,
    *,
    all_outer: bool,
    other_outer_only: bool,
    variant_limit: int,
) -> _SafeProjection:
    """Build all fixed observer variants without exposing raw authority."""

    literal, literal_gotten, physical = _literal_and_gotten(state, authority_state)
    identities = _safe_identities(
        state,
        subject,
        _pack_identities(authority_state.card_knowledge),
        physical,
        variant_limit,
    )
    meanings = project_variant_reasons(state, variant_limit)
    meanings &= literal[:, None, :, None]
    gotten = effective_gotten(state, literal_gotten, variant_limit)
    outer = state.variant_outer[:, :variant_limit]
    active = outer >= 0
    if other_outer_only:
        active &= outer != subject[:, None]
    elif not all_outer:
        active &= outer == subject[:, None]
    batch_size = state.hand_card_ids.shape[0]
    variants = jnp.broadcast_to(
        jnp.arange(variant_limit, dtype=jnp.int8)[None, :], outer.shape
    )
    literal_views = jnp.broadcast_to(literal[:, None, :], identities.shape)
    public_fireworks = jnp.sum(authority_state.fireworks, axis=-1).astype(jnp.int8)
    public_discards = (
        jnp.sum(authority_state.discard_pile, axis=1)
        .reshape(batch_size, NUM_IDENTITIES)
        .astype(jnp.int8)
    )
    public_tokens = jnp.sum(authority_state.info_tokens, axis=1).astype(jnp.int8)
    return _SafeProjection(
        outer,
        jnp.broadcast_to(subject[:, None], outer.shape),
        variants,
        active,
        jnp.broadcast_to(
            state.hand_card_ids[:, None],
            (batch_size, variant_limit) + state.hand_card_ids.shape[1:],
        ),
        identities,
        literal_views,
        gotten,
        meanings,
        state.variant_early_game[:, :variant_limit],
        jnp.broadcast_to(
            jnp.sum(state.route_variant_bits == 0, axis=1)[:, None], outer.shape
        ),
        jnp.broadcast_to(
            jnp.sum(state.good_touch_variant_bits == 0, axis=1)[:, None], outer.shape
        ),
        jnp.broadcast_to(state.capacity_overflow[:, None], outer.shape),
        jnp.broadcast_to(public_fireworks[:, None, :], outer.shape + (5,)),
        jnp.broadcast_to(public_discards[:, None, :], outer.shape + (NUM_IDENTITIES,)),
        jnp.broadcast_to(public_tokens[:, None], outer.shape),
        _outer_copy_capacities(
            state, physical, public_fireworks, public_discards, variant_limit
        ),
    )


def _decode_actions(
    state: HSMState,
    authority_state: object,
    action_ids: jax.Array,
    topology: Topology,
) -> _ActionFacts:
    """Decode public action and clue-touch geometry at one boundary."""

    batch_size, action_width = action_ids.shape
    actor_row = jnp.argmax(authority_state.cur_player_idx, axis=1).astype(jnp.int8)
    actor = jnp.broadcast_to(actor_row[:, None], action_ids.shape)
    color_start = 2 * topology.hand_size
    rank_start = color_start + 5 * (topology.num_players - 1)
    is_discard = action_ids < topology.hand_size
    is_play = (action_ids >= topology.hand_size) & (action_ids < color_start)
    is_color = (action_ids >= color_start) & (action_ids < rank_start)
    is_rank = (action_ids >= rank_start) & (action_ids < topology.noop_action_id)
    kind = jnp.where(
        is_discard,
        int(ActionKind.DISCARD),
        jnp.where(is_play, int(ActionKind.PLAY), jnp.where(is_color, 2, 3)),
    ).astype(jnp.int8)
    kind = jnp.where(is_discard | is_play | is_color | is_rank, kind, -1)
    slot = jnp.where(is_play, action_ids - topology.hand_size, action_ids)
    batch = jnp.arange(batch_size, dtype=jnp.int32)[:, None]
    card_id = state.hand_card_ids[
        batch, actor.astype(jnp.int32), jnp.clip(slot, 0, topology.hand_size - 1)
    ]
    card_id = jnp.where(is_discard | is_play, card_id, -1).astype(jnp.int8)
    clue_local = jnp.where(is_color, action_ids - color_start, action_ids - rank_start)
    target = (actor + clue_local // 5 + 1) % topology.num_players
    target = jnp.where(is_color | is_rank, target, -1).astype(jnp.int8)
    clue_value = jnp.where(is_color | is_rank, clue_local % 5, -1).astype(jnp.int8)
    target_hands = authority_state.player_hands[batch, jnp.clip(target, 0)]
    identities = jnp.argmax(
        target_hands.reshape(target_hands.shape[:-2] + (NUM_IDENTITIES,)), axis=-1
    )
    attributes = jnp.where(is_color[..., None], identities // 5, identities % 5)
    touched_slots = (is_color | is_rank)[..., None] & (
        attributes == clue_value[..., None]
    )
    target_cards = state.hand_card_ids[batch, jnp.clip(target, 0)]
    touched = jnp.zeros((batch_size, action_width, MAX_CARDS), dtype=jnp.bool_)
    action_axis = jnp.arange(action_width, dtype=jnp.int32)[None, :, None]
    touched = touched.at[batch[..., None], action_axis, target_cards].set(
        touched_slots, mode="drop"
    )
    return _ActionFacts(
        actor,
        kind,
        card_id,
        target,
        target_cards,
        clue_value,
        is_color,
        touched_slots,
        touched,
    )


def _project_safe_actions(
    state: HSMState,
    authority_state: object,
    action_ids: jax.Array,
    topology: Topology,
    *,
    all_outer: bool = False,
    other_outer_only: bool = False,
    variant_limit: int = MAX_OBSERVER_VARIANTS,
) -> tuple[_SafeProjection, _ActionFacts]:
    """Project safe observer views and public action facts once."""

    subject = jnp.argmax(authority_state.cur_player_idx, axis=1).astype(jnp.int8)
    return (
        _project_safe_views(
            state,
            authority_state,
            subject,
            all_outer=all_outer or other_outer_only,
            other_outer_only=other_outer_only,
            variant_limit=variant_limit,
        ),
        _decode_actions(state, authority_state, action_ids, topology),
    )


def _advance_hand_ids(
    state: HSMState,
    actor: jax.Array,
    slot: jax.Array,
    drawn_card_id: jax.Array,
    apply: jax.Array,
) -> jax.Array:
    """Compact an acted hand and append the real public draw ID."""

    batch = jnp.arange(state.hand_card_ids.shape[0], dtype=jnp.int32)
    row = state.hand_card_ids[batch, actor]
    hand_size = row.shape[1]
    slots = jnp.arange(hand_size, dtype=jnp.int32)
    sources = jnp.minimum(
        jnp.where(slots[None, :] < slot[:, None], slots, slots + 1), hand_size - 1
    )
    compacted = jnp.take_along_axis(row, sources, axis=1)
    compacted = compacted.at[:, -1].set(-1)
    draw_slot = jnp.clip(jnp.sum(compacted >= 0, axis=1), 0, hand_size - 1)
    compacted = compacted.at[batch, draw_slot].set(
        jnp.where(drawn_card_id >= 0, drawn_card_id, compacted[batch, draw_slot])
    )
    owner = jnp.arange(state.hand_card_ids.shape[1])[None, :] == actor[:, None]
    return jnp.where(
        apply[:, None, None] & owner[:, :, None],
        compacted[:, None, :],
        state.hand_card_ids,
    )


def _project_public_transition(
    state: HSMState,
    authority_before: object,
    authority_after: object,
    selected_action_ids: jax.Array,
    accepted: jax.Array,
    topology: Topology,
) -> _PublicTransition:
    """Project only public consequences of one real authority transition."""

    actor = jnp.argmax(authority_before.cur_player_idx, axis=1).astype(jnp.int32)
    is_discard = selected_action_ids < topology.hand_size
    is_play = (selected_action_ids >= topology.hand_size) & (
        selected_action_ids < 2 * topology.hand_size
    )
    slot = jnp.where(
        is_play, selected_action_ids - topology.hand_size, selected_action_ids
    ).astype(jnp.int32)
    batch = jnp.arange(selected_action_ids.shape[0], dtype=jnp.int32)
    removed_id = state.hand_card_ids[
        batch, actor, jnp.clip(slot, 0, topology.hand_size - 1)
    ]
    physical = authority_before.player_hands[
        batch, actor, jnp.clip(slot, 0, topology.hand_size - 1)
    ]
    revealed = jnp.argmax(physical.reshape(physical.shape[0], NUM_IDENTITIES), axis=1)
    card_action = is_discard | is_play
    revealed = jnp.where(card_action, revealed, -1).astype(jnp.int8)
    removed_id = jnp.where(card_action, removed_id, -1).astype(jnp.int8)
    drew = authority_after.num_cards_dealt > authority_before.num_cards_dealt
    drawn = jnp.where(drew, authority_before.num_cards_dealt, -1).astype(jnp.int8)
    next_hands = _advance_hand_ids(state, actor, slot, drawn, accepted & card_action)
    before_score = jnp.sum(authority_before.fireworks, axis=(1, 2))
    after_score = jnp.sum(authority_after.fireworks, axis=(1, 2))
    batch_size = selected_action_ids.shape[0]
    discards = jnp.sum(authority_after.discard_pile, axis=1).reshape(
        batch_size, NUM_IDENTITIES
    )
    return _PublicTransition(
        accepted,
        jnp.argmax(authority_after.cur_player_idx, axis=1).astype(jnp.int8),
        next_hands,
        _pack_identities(authority_after.card_knowledge),
        removed_id,
        jnp.where(card_action, slot, -1).astype(jnp.int8),
        jnp.sum(authority_after.fireworks, axis=-1).astype(jnp.int8),
        discards.astype(jnp.int8),
        jnp.sum(authority_after.info_tokens, axis=1).astype(jnp.int8),
        authority_after.terminal,
        revealed,
        is_play & (after_score > before_score),
        drawn,
    )
