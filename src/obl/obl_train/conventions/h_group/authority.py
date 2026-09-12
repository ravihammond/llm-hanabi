"""Central information firewall over raw JAXMARL authority buffers."""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp

from .belief_projection import project_beliefs, scatter_hand_values
from .copy_grounding import public_copy_capacities
from .hand_geometry import select_chop_slots
from .perspective_state import (
    empty_good_touch_facts,
    initialize_variants,
)
from .promise_preparation import PreparedPromises
from .route_state import effective_gotten
from .route_store import empty_routes
from .topology import Topology
from .types import (
    IDENTITY_BITS,
    MAX_CARDS,
    MAX_OBSERVER_VARIANTS,
    NUM_IDENTITIES,
    ActionKind,
    HSMState,
    _BeliefProjection,
    _CardNoteProjection,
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
    return jnp.bitwise_or.reduce(
        jnp.where(lanes != 0, IDENTITY_BITS, jnp.uint32(0)), axis=-1
    )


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
        early_game_active=jnp.ones((batch_size,), dtype=jnp.bool_),
        **initialize_variants(owner_masks),
        **empty_good_touch_facts(batch_size),
        **empty_routes(batch_size, route_capacity, topology.hand_size),
        capacity_overflow=jnp.zeros((batch_size,), dtype=jnp.bool_),
    )


def _literal_clued_slots(authority_state: object) -> jax.Array:
    """Project public positive clue markers without semantic inference."""
    return jnp.any(
        (authority_state.colors_revealed != 0) | (authority_state.ranks_revealed != 0),
        axis=-1,
    )


def _current_hand_facts(
    state: HSMState, authority_state: object
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Project hand domains, literal touches, and positional chop together.

    Args:
        state: Current stable card registry for each game.
        authority_state: Authority boundary containing physical hands and clues.

    Returns:
        Owner domains, stable-card touch flags, physical domains, and chop slots.
    """

    owner_domains = _pack_identities(authority_state.card_knowledge)
    revealed = _literal_clued_slots(authority_state)
    gotten = scatter_hand_values(state.hand_card_ids, revealed, fill=False)
    physical = _pack_identities(authority_state.player_hands)
    chop = select_chop_slots(state.hand_card_ids, revealed)
    return owner_domains, gotten, physical, chop


def _broadcast_literal_fallbacks(
    beliefs: object, batch_size: int, variant_limit: int
) -> tuple[jax.Array, jax.Array]:
    """Broadcast variant-free literal beliefs over transient variant rows."""

    shape = (batch_size, variant_limit) + beliefs.literal_grounded_masks.shape[1:]
    grounded = jnp.broadcast_to(beliefs.literal_grounded_masks[:, None], shape)
    trash = jnp.broadcast_to(beliefs.literal_trash_masks[:, None], shape)
    return grounded, trash


def _public_card_counts(authority_state: object) -> tuple[jax.Array, jax.Array]:
    """Return public firework heights and discarded identity counts."""

    fireworks = jnp.sum(authority_state.fireworks, axis=-1).astype(jnp.int8)
    discards = (
        jnp.sum(authority_state.discard_pile, axis=1)
        .reshape(fireworks.shape[0], NUM_IDENTITIES)
        .astype(jnp.int8)
    )
    return fireworks, discards


def _masked_card_notes(
    notes: _CardNoteProjection, active: jax.Array, literal_active: jax.Array
) -> _CardNoteProjection:
    """Keep literal notes available while masking inactive semantic readiness."""

    return notes.replace(
        masks=jnp.where(literal_active[..., None, None, None], notes.masks, 0),
        ready_masks=jnp.where(active[..., None, None, None], notes.ready_masks, 0),
        redundancy_possible_masks=jnp.where(
            active[..., None, None], notes.redundancy_possible_masks, 0
        ),
        redundancy_useful_masks=jnp.where(
            active[..., None, None], notes.redundancy_useful_masks, 0
        ),
    )


def _variant_belief_fields(
    state: HSMState,
    beliefs: _BeliefProjection,
    gotten: jax.Array,
    subject: jax.Array,
    all_outer: bool,
    variant_limit: int,
) -> dict[str, object]:
    """Mask observer-relative belief fields for the requested subject views."""

    outer = state.variant_outer[:, :variant_limit]
    selected = all_outer | (outer == subject[:, None])
    live = beliefs.variant_feasible & selected
    active = live & beliefs.grounding.subject_feasible
    literal_active = (outer >= 0) & selected
    literal_grounded, literal_trash = _broadcast_literal_fallbacks(
        beliefs, state.hand_card_ids.shape[0], variant_limit
    )
    return dict(
        outer_observer=outer,
        subject_player=jnp.broadcast_to(subject[:, None], outer.shape),
        variant_index=jnp.broadcast_to(
            jnp.arange(variant_limit, dtype=jnp.int8)[None, :], outer.shape
        ),
        variant_live=live,
        variant_active=active,
        hand_card_ids=jnp.broadcast_to(
            state.hand_card_ids[:, None], outer.shape + state.hand_card_ids.shape[1:]
        ),
        subject_identity_masks=jnp.where(
            active[..., None], beliefs.subject_identity_masks, 0
        ),
        grounded_masks=jnp.where(
            literal_active[..., None, None], beliefs.grounded_masks, 0
        ),
        semantic_identity_masks=jnp.where(
            active[..., None, None], beliefs.semantic_identity_masks, 0
        ),
        literal_grounded_masks=literal_grounded,
        literal_trash_masks=literal_trash,
        effective_route_indices=beliefs.effective_route_indices,
        gotten=jnp.where(active[..., None], gotten, False),
        card_notes=_masked_card_notes(beliefs.card_notes, active, literal_active),
        grounding=beliefs.grounding,
    )


def _project_safe_views(
    state: HSMState,
    authority_state: object,
    subject: jax.Array,
    recipient: jax.Array,
    *,
    all_outer: bool,
    variant_limit: int,
    prepared_promises: PreparedPromises | None = None,
) -> _SafeProjection:
    """Build exact observer variants without exposing raw authority."""

    owner_domains, owner_gotten, physical, chop = _current_hand_facts(
        state, authority_state
    )
    public_fireworks, public_discards = _public_card_counts(authority_state)
    gotten = effective_gotten(state, owner_gotten, variant_limit)
    beliefs = project_beliefs(
        state,
        owner_domains,
        physical,
        public_copy_capacities(public_fireworks, public_discards),
        public_fireworks,
        public_discards,
        subject,
        recipient,
        variant_limit,
        prepared_promises=prepared_promises,
    )
    shape = state.variant_outer[:, :variant_limit].shape
    public_tokens = jnp.sum(authority_state.info_tokens, axis=1).astype(jnp.int8)
    return _SafeProjection(
        **_variant_belief_fields(
            state, beliefs, gotten, subject, all_outer, variant_limit
        ),
        chop_slots=jnp.broadcast_to(
            chop[:, None], shape + (state.hand_card_ids.shape[1],)
        ),
        early_game=jnp.broadcast_to(state.early_game_active[:, None], shape),
        route_slots_available=jnp.broadcast_to(
            jnp.sum(state.route_variant_bits == 0, axis=1)[:, None], shape
        ),
        good_touch_slots_available=jnp.broadcast_to(
            jnp.sum(state.good_touch_variant_bits == 0, axis=1)[:, None], shape
        ),
        capacity_overflow=jnp.broadcast_to(state.capacity_overflow[:, None], shape),
        public_fireworks=jnp.broadcast_to(public_fireworks[:, None], shape + (5,)),
        public_discards=jnp.broadcast_to(
            public_discards[:, None], shape + (NUM_IDENTITIES,)
        ),
        public_tokens=jnp.broadcast_to(public_tokens[:, None], shape),
    )


def _clue_touch_facts(
    state: HSMState,
    authority_state: object,
    target: jax.Array,
    clue_value: jax.Array,
    is_color: jax.Array,
    is_clue: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Project public clue touches into hand slots and Stable Card IDs."""

    batch_size, action_width = target.shape
    batch = jnp.arange(batch_size, dtype=jnp.int32)[:, None]
    target_hands = authority_state.player_hands[batch, jnp.clip(target, 0)]
    identities = jnp.argmax(
        target_hands.reshape(target_hands.shape[:-2] + (NUM_IDENTITIES,)), axis=-1
    )
    attributes = jnp.where(is_color[..., None], identities // 5, identities % 5)
    touched_slots = is_clue[..., None] & (attributes == clue_value[..., None])
    target_cards = state.hand_card_ids[batch, jnp.clip(target, 0)]
    touched = jnp.zeros((batch_size, action_width, MAX_CARDS), dtype=jnp.bool_)
    action_axis = jnp.arange(action_width, dtype=jnp.int32)[None, :, None]
    touched = touched.at[batch[..., None], action_axis, target_cards].set(
        touched_slots, mode="drop"
    )
    return target_cards, touched_slots, touched


def _decode_actions(
    state: HSMState,
    authority_state: object,
    action_ids: jax.Array,
    topology: Topology,
) -> _ActionFacts:
    """Decode public action and clue-touch geometry at one boundary."""

    batch_size = action_ids.shape[0]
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
    target_cards, touched_slots, touched = _clue_touch_facts(
        state, authority_state, target, clue_value, is_color, is_color | is_rank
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
    variant_limit: int = MAX_OBSERVER_VARIANTS,
    prepared_promises: PreparedPromises | None = None,
) -> tuple[_SafeProjection, _ActionFacts]:
    """Project safe observer views and public action facts once."""

    subject = jnp.argmax(authority_state.cur_player_idx, axis=1).astype(jnp.int8)
    actions = _decode_actions(state, authority_state, action_ids, topology)
    if action_ids.shape[1] == 1:
        recipient = jnp.where(
            actions.target_player[:, 0] >= 0,
            actions.target_player[:, 0],
            subject,
        )
    else:
        recipient = subject
    return (
        _project_safe_views(
            state,
            authority_state,
            subject,
            recipient,
            all_outer=all_outer,
            variant_limit=variant_limit,
            prepared_promises=prepared_promises,
        ),
        actions,
    )


def _alternative_action_facts(
    state: HSMState,
    authority_state: object,
    topology: Topology,
) -> tuple[jax.Array, _ActionFacts, jax.Array]:
    """Decode legal play and clue candidates without repeating belief projection.

    Args:
        state: Persistent state holding current public card identifiers.
        authority_state: Game state holding public legality and clue touches.
        topology: Static game geometry.

    Returns:
        Candidate identifiers, decoded facts, and legal play/clue masks.
    """

    ids = jnp.arange(topology.hand_size, topology.noop_action_id, dtype=jnp.int32)
    ids = jnp.broadcast_to(ids, (state.hand_card_ids.shape[0], ids.shape[0]))
    actions = _decode_actions(state, authority_state, ids, topology)
    is_play = actions.action_kind == int(ActionKind.PLAY)
    touched = actions.touched_slots & (actions.target_card_ids >= 0)
    tokens = jnp.sum(authority_state.info_tokens, axis=-1) > 0
    legal = jnp.where(
        is_play, actions.card_id >= 0, tokens[:, None] & jnp.any(touched, axis=-1)
    )
    return ids, actions, legal & ~authority_state.terminal[:, None]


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


def _removed_card_facts(
    state: HSMState,
    authority_before: object,
    actor: jax.Array,
    slot: jax.Array,
    card_action: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Return the selected removal's card ID, revealed identity, and clue flag.

    Args:
        state: Current stable hand card registry.
        authority_before: Authority state before the selected action.
        actor: Acting seat in each game lane.
        slot: Selected hand slot before removal.
        card_action: Whether each action plays or discards a card.

    Returns:
        Card IDs and identities masked to removals, and positive literal clues.
    """
    batch = jnp.arange(actor.shape[0], dtype=jnp.int32)
    selected_slot = jnp.clip(slot, 0, state.hand_card_ids.shape[-1] - 1)
    removed_id = state.hand_card_ids[batch, actor, selected_slot]
    physical = authority_before.player_hands[batch, actor, selected_slot]
    revealed = jnp.argmax(physical.reshape(physical.shape[0], NUM_IDENTITIES), axis=1)
    selected_clued = _literal_clued_slots(authority_before)[batch, actor, selected_slot]
    return (
        jnp.where(card_action, removed_id, -1).astype(jnp.int8),
        jnp.where(card_action, revealed, -1).astype(jnp.int8),
        selected_clued,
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
    card_action = is_discard | is_play
    removed_id, revealed, selected_clued = _removed_card_facts(
        state, authority_before, actor, slot, card_action
    )
    drew = authority_after.num_cards_dealt > authority_before.num_cards_dealt
    drawn = jnp.where(drew, authority_before.num_cards_dealt, -1).astype(jnp.int8)
    next_hands = _advance_hand_ids(state, actor, slot, drawn, accepted & card_action)
    before_score = jnp.sum(authority_before.fireworks, axis=(1, 2))
    after_score = jnp.sum(authority_after.fireworks, axis=(1, 2))
    fireworks, discards = _public_card_counts(authority_after)
    discarded_unclued = (
        accepted & is_discard & (slot >= 0) & (removed_id >= 0) & ~selected_clued
    )
    return _PublicTransition(
        accepted,
        jnp.argmax(authority_after.cur_player_idx, axis=1).astype(jnp.int8),
        next_hands,
        _pack_identities(authority_after.card_knowledge),
        removed_id,
        jnp.where(card_action, slot, -1).astype(jnp.int8),
        fireworks,
        discards,
        jnp.sum(authority_after.info_tokens, axis=1).astype(jnp.int8),
        authority_after.terminal,
        revealed,
        is_play & (after_score > before_score),
        drawn,
        discarded_unclued,
    )
