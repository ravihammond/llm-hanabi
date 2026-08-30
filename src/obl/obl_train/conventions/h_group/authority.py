"""Private transient projection from JAXMARL authority buffers."""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp

from .topology import Topology
from .types import (
    FULL_IDENTITY_MASK,
    MAX_CARDS,
    MAX_PREREQUISITES,
    MAX_SOURCES,
    NUM_IDENTITIES,
    NUM_MEANINGS,
    SOURCE_WORDS,
    ActionKind,
    CardZone,
    HSMState,
    RouteKind,
)


class _BoundaryFacts(NamedTuple):
    actor: jax.Array
    observer_identity_masks: jax.Array
    observer_meaning_masks: jax.Array


class _ActionFacts(NamedTuple):
    actor: jax.Array
    action_kind: jax.Array
    card_id: jax.Array
    target_player: jax.Array
    clue_value: jax.Array
    clue_is_color: jax.Array
    touched_card_mask: jax.Array
    focus_card_id: jax.Array
    focus_visible_identity_mask: jax.Array


class _OutcomeFacts(NamedTuple):
    next_player: jax.Array
    information_tokens: jax.Array
    fireworks: jax.Array
    discard_counts: jax.Array
    terminal: jax.Array
    revealed_identity: jax.Array
    play_successful: jax.Array
    drawn_card_id: jax.Array


def _pack_identities(values: jax.Array) -> jax.Array:
    """Pack the final 25 identity lanes into uint32 masks."""

    lanes = (
        values
        if values.shape[-1] == NUM_IDENTITIES
        else values.reshape(values.shape[:-2] + (NUM_IDENTITIES,))
    )
    lanes = lanes != 0
    bits = jnp.left_shift(jnp.uint32(1), jnp.arange(NUM_IDENTITIES, dtype=jnp.uint32))
    return jnp.bitwise_or.reduce(jnp.where(lanes, bits, jnp.uint32(0)), axis=-1)


def _initial_registry(
    batch_size: int, topology: Topology
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Create the initial Stable Card registry with topology-sized hands."""

    born = topology.num_players * topology.hand_size
    ids = jnp.arange(born, dtype=jnp.int8).reshape(
        topology.num_players, topology.hand_size
    )
    hand_ids = jnp.broadcast_to(ids, (batch_size,) + ids.shape)
    valid = jnp.broadcast_to(jnp.arange(MAX_CARDS) < born, (batch_size, MAX_CARDS))
    owners = jnp.repeat(
        jnp.arange(topology.num_players, dtype=jnp.int8), topology.hand_size
    )
    slots = jnp.tile(
        jnp.arange(topology.hand_size, dtype=jnp.int8), topology.num_players
    )
    owner = jnp.full((batch_size, MAX_CARDS), -1, dtype=jnp.int8)
    owner = owner.at[:, :born].set(owners)
    slot = jnp.full((batch_size, MAX_CARDS), -1, dtype=jnp.int8)
    slot = slot.at[:, :born].set(slots)
    zone = jnp.where(valid, int(CardZone.HAND), int(CardZone.UNBORN)).astype(jnp.int8)
    return hand_ids, valid, zone, owner, slot


def _initial_literal_masks(authority_state: object, topology: Topology) -> jax.Array:
    """Install owner knowledge and observer-visible physical identities."""

    knowledge = _pack_identities(authority_state.card_knowledge)
    physical = _pack_identities(authority_state.player_hands)
    batch_size = knowledge.shape[0]
    masks = jnp.zeros((batch_size, topology.num_players, MAX_CARDS), dtype=jnp.uint32)
    observer = jnp.arange(topology.num_players)
    for owner in range(topology.num_players):
        for slot in range(topology.hand_size):
            stable_id = owner * topology.hand_size + slot
            visible = jnp.where(
                observer[None, :] == owner,
                knowledge[:, owner, slot, None],
                physical[:, owner, slot, None],
            )
            masks = masks.at[:, :, stable_id].set(visible)
    return masks


def _empty_routes(batch_size: int, route_capacity: int, hand_size: int) -> dict:
    """Create empty topology-sized route arrays."""

    shape = (batch_size, route_capacity)
    prerequisites = shape + (MAX_PREREQUISITES,)
    return {
        "route_active": jnp.zeros(shape, dtype=jnp.bool_),
        "route_kind": jnp.zeros(shape, dtype=jnp.int8),
        "route_priority": jnp.zeros(shape, dtype=jnp.int8),
        "route_owner": jnp.full(shape, -1, dtype=jnp.int8),
        "route_focus_card_id": jnp.full(shape, -1, dtype=jnp.int8),
        "route_candidate_card_id": jnp.full(shape, -1, dtype=jnp.int8),
        "route_candidate_card_ids": jnp.full(
            prerequisites + (hand_size,), -1, dtype=jnp.int8
        ),
        "route_candidate_counts": jnp.zeros(prerequisites, dtype=jnp.int8),
        "route_candidate_indices": jnp.zeros(prerequisites, dtype=jnp.int8),
        "route_identity_mask": jnp.zeros(shape, dtype=jnp.uint32),
        "route_prerequisite_identity_masks": jnp.zeros(prerequisites, dtype=jnp.uint32),
        "route_prerequisite_kinds": jnp.zeros(prerequisites, dtype=jnp.int8),
        "route_prerequisite_owners": jnp.full(prerequisites, -1, dtype=jnp.int8),
        "route_prerequisite_count": jnp.zeros(shape, dtype=jnp.int8),
        "route_cursor": jnp.zeros(shape, dtype=jnp.int8),
        "route_source_id": jnp.full(shape, -1, dtype=jnp.int8),
    }


def _empty_sources(batch_size: int, hand_size: int) -> dict:
    """Create empty fixed-capacity Source arrays."""

    source_shape = (batch_size, MAX_SOURCES)
    notes = source_shape + (hand_size,)
    return {
        "card_source_mask_words": jnp.zeros(
            (batch_size, MAX_CARDS, SOURCE_WORDS), dtype=jnp.uint32
        ),
        "source_active": jnp.zeros(source_shape, dtype=jnp.bool_),
        "source_focus_card_id": jnp.full(source_shape, -1, dtype=jnp.int8),
        "source_recipient": jnp.full(source_shape, -1, dtype=jnp.int8),
        "source_good_touch_accepted": jnp.zeros(source_shape, dtype=jnp.bool_),
        "source_note_card_ids": jnp.full(notes, -1, dtype=jnp.int8),
        "source_recipient_note_masks": jnp.zeros(notes, dtype=jnp.uint32),
        "source_outside_note_masks": jnp.zeros(notes, dtype=jnp.uint32),
    }


def _initialize_state(
    authority_state: object, topology: Topology, route_capacity: int
) -> HSMState:
    """Project a batched reset authority state into bounded HSM state."""

    batch_size = authority_state.player_hands.shape[0]
    hand_ids, valid, zone, owner, slot = _initial_registry(batch_size, topology)
    discard_counts = jnp.sum(authority_state.discard_pile, axis=1).reshape(
        batch_size, NUM_IDENTITIES
    )
    return HSMState(
        information_tokens=jnp.sum(authority_state.info_tokens, axis=1).astype(
            jnp.int8
        ),
        fireworks=jnp.sum(authority_state.fireworks, axis=-1).astype(jnp.int8),
        discard_counts=discard_counts.astype(jnp.int8),
        early_game=jnp.ones((batch_size,), dtype=jnp.bool_),
        hand_card_ids=hand_ids,
        card_valid=valid,
        card_zone=zone,
        card_owner=owner,
        card_slot=slot,
        literal_identity_masks=_initial_literal_masks(authority_state, topology),
        literal_gotten=jnp.zeros((batch_size, MAX_CARDS), dtype=jnp.bool_),
        meaning_identity_masks=jnp.zeros(
            (batch_size, topology.num_players, MAX_CARDS, NUM_MEANINGS),
            dtype=jnp.uint32,
        ),
        **_empty_sources(batch_size, topology.hand_size),
        **_empty_routes(batch_size, route_capacity, topology.hand_size),
        capacity_overflow=jnp.zeros((batch_size,), dtype=jnp.bool_),
    )


def _effective_gotten(state: HSMState) -> jax.Array:
    """Include live Prompt and Finesse candidate obligations."""

    batch = jnp.arange(state.literal_gotten.shape[0], dtype=jnp.int32)[:, None]
    relationship = state.route_active & (state.route_kind >= int(RouteKind.PROMPT))
    cards = jnp.where(relationship, state.route_candidate_card_id, MAX_CARDS)
    obligated = jnp.zeros_like(state.literal_gotten)
    obligated = obligated.at[batch, cards].set(relationship, mode="drop")
    return state.literal_gotten | obligated


def _focus_slot(touched: jax.Array, gotten: jax.Array, valid: jax.Array) -> jax.Array:
    """Select clue focus using the accepted four-case rule."""

    hand_size = touched.shape[-1]
    slots = jnp.arange(hand_size, dtype=jnp.int8)
    newly_touched = touched & ~gotten
    new_count = jnp.sum(newly_touched, axis=-1)
    chop = jnp.min(jnp.where(valid & ~gotten, slots, hand_size), axis=-1)
    safe_chop = jnp.clip(chop, 0, hand_size - 1)
    chop_new = (chop < hand_size) & jnp.take_along_axis(
        newly_touched, safe_chop[..., None], axis=-1
    )[..., 0]
    last_touched = jnp.max(jnp.where(touched, slots, -1), axis=-1)
    last_new = jnp.max(jnp.where(newly_touched, slots, -1), axis=-1)
    return jnp.where(
        new_count == 0,
        last_touched,
        jnp.where(new_count == 1, last_new, jnp.where(chop_new, chop, last_new)),
    )


def _project_boundary(
    state: HSMState, authority_state: object, topology: Topology
) -> _BoundaryFacts:
    """Build action-independent facts once per authority boundary."""

    actor = jnp.argmax(authority_state.cur_player_idx, axis=1).astype(jnp.int8)
    batch = jnp.arange(actor.shape[0], dtype=jnp.int32)
    physical = _pack_identities(authority_state.player_hands)
    visible = jnp.zeros((actor.shape[0], MAX_CARDS), dtype=jnp.uint32)
    for owner in range(topology.num_players):
        for slot in range(topology.hand_size):
            card = state.hand_card_ids[:, owner, slot]
            safe_card = jnp.clip(card, 0, MAX_CARDS - 1)
            own_mask = state.literal_identity_masks[batch, actor, safe_card]
            mask = jnp.where(actor == owner, own_mask, physical[:, owner, slot])
            visible = visible.at[batch, safe_card].set(
                jnp.where(card >= 0, mask, visible[batch, safe_card])
            )
    meanings = state.meaning_identity_masks[batch, actor]
    return _BoundaryFacts(actor, visible, meanings)


def _project_actions(
    state: HSMState,
    authority_state: object,
    action_ids: jax.Array,
    topology: Topology,
) -> tuple[_BoundaryFacts, _ActionFacts]:
    """Decode topology-local action facts without producing candidate states."""

    boundary = _project_boundary(state, authority_state, topology)
    batch_size, action_width = action_ids.shape
    actor = jnp.broadcast_to(boundary.actor[:, None], action_ids.shape)
    color_start = 2 * topology.hand_size
    rank_start = color_start + 5 * (topology.num_players - 1)
    is_discard = action_ids < topology.hand_size
    is_play = (action_ids >= topology.hand_size) & (action_ids < color_start)
    is_color = (action_ids >= color_start) & (action_ids < rank_start)
    is_rank = (action_ids >= rank_start) & (action_ids < topology.noop_action_id)
    action_kind = jnp.where(
        is_discard,
        int(ActionKind.DISCARD),
        jnp.where(
            is_play,
            int(ActionKind.PLAY),
            jnp.where(
                is_color, int(ActionKind.REVEAL_COLOR), int(ActionKind.REVEAL_RANK)
            ),
        ),
    ).astype(jnp.int8)
    action_kind = jnp.where(is_discard | is_play | is_color | is_rank, action_kind, -1)
    slot = jnp.where(is_play, action_ids - topology.hand_size, action_ids)
    safe_slot = jnp.clip(slot, 0, topology.hand_size - 1)
    batch = jnp.arange(batch_size, dtype=jnp.int32)[:, None]
    card_id = state.hand_card_ids[batch, actor.astype(jnp.int32), safe_slot]
    card_id = jnp.where(is_discard | is_play, card_id, -1).astype(jnp.int8)
    clue_local = jnp.where(is_color, action_ids - color_start, action_ids - rank_start)
    target = (actor + clue_local // 5 + 1) % topology.num_players
    target = jnp.where(is_color | is_rank, target, -1).astype(jnp.int8)
    clue_value = jnp.where(is_color | is_rank, clue_local % 5, -1).astype(jnp.int8)
    target_hands = authority_state.player_hands[batch, jnp.clip(target, 0)]
    identities = _pack_identities(target_hands)
    identity_axis = jnp.arange(NUM_IDENTITIES, dtype=jnp.int8)
    identity_values = jnp.argmax(
        (identities[..., None] & jnp.left_shift(jnp.uint32(1), identity_axis)) != 0,
        axis=-1,
    ).astype(jnp.int8)
    attributes = jnp.where(
        is_color[..., None], identity_values // 5, identity_values % 5
    )
    touched_slots = (is_color | is_rank)[..., None] & (
        attributes == clue_value[..., None]
    )
    target_cards = state.hand_card_ids[batch, jnp.clip(target, 0)]
    touched = jnp.zeros((batch_size, action_width, MAX_CARDS), dtype=jnp.bool_)
    action_axis = jnp.arange(action_width, dtype=jnp.int32)[None, :, None]
    touched = touched.at[batch[..., None], action_axis, target_cards].set(
        touched_slots, mode="drop"
    )
    safe_cards = jnp.clip(target_cards, 0, MAX_CARDS - 1)
    gotten = _effective_gotten(state)[batch[..., None], safe_cards]
    valid = target_cards >= 0
    focus_slot = _focus_slot(touched_slots, gotten & valid, valid)
    safe_focus_slot = jnp.clip(focus_slot, 0, topology.hand_size - 1)
    focus_card = jnp.take_along_axis(target_cards, safe_focus_slot[..., None], axis=2)[
        ..., 0
    ]
    focus_mask = jnp.take_along_axis(identities, safe_focus_slot[..., None], axis=2)[
        ..., 0
    ]
    focus_card = jnp.where(is_color | is_rank, focus_card, -1).astype(jnp.int8)
    focus_mask = jnp.where(focus_card >= 0, focus_mask, jnp.uint32(0))
    return boundary, _ActionFacts(
        actor,
        action_kind,
        card_id,
        target,
        clue_value,
        is_color,
        touched,
        focus_card,
        focus_mask,
    )


def _project_outcome(
    authority_before: object,
    authority_after: object,
    selected_action_ids: jax.Array,
    topology: Topology,
) -> _OutcomeFacts:
    """Derive public consequences already computed by the real authority step."""

    actor = jnp.argmax(authority_before.cur_player_idx, axis=1)
    is_discard = selected_action_ids < topology.hand_size
    is_play = (selected_action_ids >= topology.hand_size) & (
        selected_action_ids < 2 * topology.hand_size
    )
    slot = jnp.where(
        is_play, selected_action_ids - topology.hand_size, selected_action_ids
    )
    batch = jnp.arange(selected_action_ids.shape[0], dtype=jnp.int32)
    card = authority_before.player_hands[
        batch, actor, jnp.clip(slot, 0, topology.hand_size - 1)
    ]
    revealed = jnp.argmax(card.reshape(card.shape[0], NUM_IDENTITIES), axis=1)
    revealed = jnp.where(is_discard | is_play, revealed, -1).astype(jnp.int8)
    before_score = jnp.sum(authority_before.fireworks, axis=(1, 2))
    after_score = jnp.sum(authority_after.fireworks, axis=(1, 2))
    drew = authority_after.num_cards_dealt > authority_before.num_cards_dealt
    drawn_id = jnp.where(drew, authority_before.num_cards_dealt, -1).astype(jnp.int8)
    discard_counts = jnp.sum(authority_after.discard_pile, axis=1).reshape(
        selected_action_ids.shape[0], NUM_IDENTITIES
    )
    return _OutcomeFacts(
        next_player=jnp.argmax(authority_after.cur_player_idx, axis=1).astype(jnp.int8),
        information_tokens=jnp.sum(authority_after.info_tokens, axis=1).astype(
            jnp.int8
        ),
        fireworks=jnp.sum(authority_after.fireworks, axis=-1).astype(jnp.int8),
        discard_counts=discard_counts.astype(jnp.int8),
        terminal=authority_after.terminal,
        revealed_identity=revealed,
        play_successful=is_play & (after_score > before_score),
        drawn_card_id=drawn_id,
    )
