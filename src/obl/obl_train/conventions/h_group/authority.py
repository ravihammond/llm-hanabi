"""Central information firewall over raw JAXMARL authority buffers."""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp

from .card_notes import project_card_notes
from .copy_grounding import ground_domains, public_copy_capacities
from .perspective_state import (
    empty_good_touch_facts,
    initialize_variants,
)
from .route_state import effective_gotten
from .route_store import empty_routes
from .topology import Topology
from .trash_semantics import unreachable_identity_mask
from .types import (
    IDENTITY_BITS,
    MAX_CARDS,
    MAX_OBSERVER_VARIANTS,
    NUM_IDENTITIES,
    ActionKind,
    HSMState,
    _GroundingContext,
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

    batch_size = hand_card_ids.shape[0]
    cards = hand_card_ids.reshape(batch_size, -1)
    flat_values = values.reshape(batch_size, -1)
    result = jnp.full((batch_size, MAX_CARDS), fill, dtype=values.dtype)
    batch = jnp.arange(batch_size, dtype=jnp.int32)[:, None]
    return result.at[batch, cards].set(flat_values, mode="drop")


def _current_hand_facts(
    state: HSMState, authority_state: object
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Return raw owner domains, Stable Card touches, and physical domains."""

    owner_domains = _pack_identities(authority_state.card_knowledge)
    revealed = jnp.any(
        (authority_state.colors_revealed != 0) | (authority_state.ranks_revealed != 0),
        axis=-1,
    )
    gotten = _scatter_hand_values(state.hand_card_ids, revealed, fill=False)
    physical = _pack_identities(authority_state.player_hands)
    return owner_domains, gotten, physical


class _GroundedViews(NamedTuple):
    """Grounded modeled hands and retained frame witnesses."""

    subject_identity_masks: jax.Array
    owner_identity_masks: jax.Array
    owner_feasible: jax.Array
    trash_identity_masks: jax.Array
    grounding: _GroundingContext


class _FrameGrid(NamedTuple):
    """Independent observer-variant/modeled-owner assignment frames."""

    domains: jax.Array
    valid: jax.Array
    capacities: jax.Array
    outer_cards: jax.Array
    owner_cards: jax.Array
    distinct: jax.Array


def _physical_counts_by_owner(physical_domains: jax.Array) -> jax.Array:
    """Count exact physical hand identities per owner."""

    membership = physical_domains[..., None] == IDENTITY_BITS
    return jnp.sum(membership, axis=2, dtype=jnp.int8)


def _gather_view_values(values: jax.Array, cards: jax.Array) -> jax.Array:
    """Gather Stable Card values for a batch/variant card grid."""

    batch_size, variant_count = values.shape[:2]
    batch = jnp.arange(batch_size, dtype=jnp.int32).reshape(
        (batch_size, 1) + (1,) * (cards.ndim - 2)
    )
    variant = jnp.arange(variant_count, dtype=jnp.int32).reshape(
        (1, variant_count) + (1,) * (cards.ndim - 2)
    )
    gathered = values[batch, variant, jnp.clip(cards, 0, MAX_CARDS - 1)]
    return jnp.where(cards >= 0, gathered, jnp.zeros((), values.dtype))


def _exact_gotten_counts(
    domains: jax.Array, gotten: jax.Array
) -> jax.Array:
    """Count exact gotten identities along the final card axis."""

    exact = (domains != 0) & (domains & (domains - jnp.uint32(1)) == 0)
    membership = gotten[..., None] & exact[..., None] & (
        domains[..., None] == IDENTITY_BITS
    )
    return jnp.sum(membership, axis=-2, dtype=jnp.int8)


def _owner_trash_masks(
    state: HSMState,
    grid: _FrameGrid,
    grounded_masks: jax.Array,
    physical_domains: jax.Array,
    gotten: jax.Array,
    fireworks: jax.Array,
    discards: jax.Array,
) -> jax.Array:
    """Return known-useless identities for every O/S relation."""

    batch_size, variant_count, num_players = grid.owner_cards.shape[:3]
    hand_size = grid.owner_cards.shape[-1]
    all_cards = jnp.broadcast_to(
        state.hand_card_ids[:, None], grid.owner_cards.shape
    )
    hand_gotten = _gather_view_values(gotten, all_cards)
    physical = jnp.broadcast_to(
        physical_domains[:, None], grid.owner_cards.shape
    )
    visible_by_owner = _exact_gotten_counts(physical, hand_gotten)
    total_visible = jnp.sum(visible_by_owner, axis=2, dtype=jnp.int8)
    outer = state.variant_outer[:, :variant_count]
    safe_outer = jnp.clip(outer.astype(jnp.int32), 0, num_players - 1)
    outer_visible = _gather_frame(visible_by_owner, safe_outer)
    visible = total_visible[:, :, None] - outer_visible[:, :, None]
    visible -= jnp.where(grid.distinct[..., None], visible_by_owner, jnp.int8(0))

    outer_gotten = _gather_view_values(gotten, grid.outer_cards)
    owner_gotten = _gather_view_values(gotten, grid.owner_cards)
    outer_hidden = _exact_gotten_counts(
        grounded_masks[..., :hand_size],
        jnp.broadcast_to(
            outer_gotten[:, :, None], grid.owner_cards.shape
        ),
    )
    owner_hidden = _exact_gotten_counts(
        grounded_masks[..., hand_size:], owner_gotten
    )
    counts = visible + outer_hidden + jnp.where(
        grid.distinct[..., None], owner_hidden, jnp.int8(0)
    )
    duplicate = jnp.bitwise_or.reduce(
        jnp.where(counts >= 2, IDENTITY_BITS, jnp.uint32(0)), axis=-1
    )
    unreachable = unreachable_identity_mask(fireworks, discards)
    return duplicate | unreachable[:, None, None]


def _scatter_view_cards(
    result: jax.Array,
    card_ids: jax.Array,
    values: jax.Array,
) -> jax.Array:
    """Scatter batched variant card rows onto Stable Card IDs once."""

    batch_size, variant_count = card_ids.shape[:2]
    row_count = batch_size * variant_count
    cards = card_ids.reshape(row_count, -1)
    flat_values = values.reshape(row_count, -1)
    valid = cards >= 0
    cards = jnp.where(valid, cards, MAX_CARDS)
    flat_values = jnp.where(valid, flat_values, jnp.zeros((), values.dtype))
    rows = jnp.arange(row_count, dtype=jnp.int32)[:, None]
    scattered = (
        result.reshape(row_count, MAX_CARDS)
        .at[rows, cards]
        .set(flat_values, mode="drop")
    )
    return scattered.reshape(result.shape)


def _safe_frame_grid(
    state: HSMState,
    owner_domains: jax.Array,
    physical_counts: jax.Array,
    public_capacities: jax.Array,
    variant_limit: int,
) -> _FrameGrid:
    """Build the complete ``[batch, variant, owner, 2 * hand]`` grid."""

    batch_size, num_players, hand_size = state.hand_card_ids.shape
    batch = jnp.arange(batch_size, dtype=jnp.int32)[:, None]
    outer = state.variant_outer[:, :variant_limit]
    stored = outer >= 0
    safe_outer = jnp.clip(outer.astype(jnp.int32), 0, num_players - 1)
    outer_cards = state.hand_card_ids[batch, safe_outer]
    owner_cards = jnp.broadcast_to(
        state.hand_card_ids[:, None],
        (batch_size, variant_limit, num_players, hand_size),
    )
    modeled = jnp.broadcast_to(
        owner_domains[:, None], owner_cards.shape
    )
    guarded = jnp.broadcast_to(
        state.variant_guard_masks[:, :variant_limit, None, :], owner_cards.shape
    )
    owners = jnp.arange(num_players, dtype=jnp.int8)[None, None, :]
    distinct = outer[:, :, None] != owners
    domains = jnp.concatenate(
        (guarded, modeled), axis=-1
    )
    valid = jnp.concatenate(
        (
            jnp.broadcast_to(
                stored[:, :, None, None] & (outer_cards[:, :, None, :] >= 0),
                owner_cards.shape,
            ),
            stored[:, :, None, None] & distinct[..., None] & (owner_cards >= 0),
        ),
        axis=-1,
    )
    outer_counts = physical_counts[batch, safe_outer]
    owner_counts = physical_counts[:, None]
    visible = (
        jnp.sum(physical_counts, axis=1, dtype=jnp.int8)[:, None, None, :]
        - outer_counts[:, :, None, :]
    )
    visible -= jnp.where(distinct[..., None], owner_counts, jnp.int8(0))
    capacities = jnp.maximum(
        public_capacities[:, None, None, :] - visible, jnp.int8(0)
    )
    return _FrameGrid(domains, valid, capacities, outer_cards, owner_cards, distinct)


def _gather_frame(values: jax.Array, owner: jax.Array) -> jax.Array:
    """Gather one modeled-owner frame for every batch/variant coordinate."""

    batch_size, variant_count = values.shape[:2]
    batch = jnp.arange(batch_size, dtype=jnp.int32)[:, None]
    variant = jnp.arange(variant_count, dtype=jnp.int32)[None, :]
    selected = (
        jnp.broadcast_to(owner[:, None], (batch_size, variant_count))
        if owner.ndim == 1
        else owner
    )
    return values[batch, variant, selected]


def _ground_safe_views(
    state: HSMState,
    owner_domains: jax.Array,
    physical_domains: jax.Array,
    public_capacities: jax.Array,
    gotten: jax.Array,
    fireworks: jax.Array,
    discards: jax.Array,
    subject: jax.Array,
    recipient: jax.Array,
    variant_limit: int,
) -> _GroundedViews:
    """Ground one flattened batch of all independent owner frames."""

    batch_size, num_players, hand_size = state.hand_card_ids.shape
    physical_counts = _physical_counts_by_owner(physical_domains)
    grid = _safe_frame_grid(
        state,
        owner_domains,
        physical_counts,
        public_capacities,
        variant_limit,
    )
    grounded = ground_domains(grid.domains, grid.valid, grid.capacities)
    owner_hands = jnp.where(
        grid.distinct[..., None],
        grounded.identity_masks[..., hand_size:],
        grounded.identity_masks[..., :hand_size],
    )
    physical_by_card = _scatter_hand_values(
        state.hand_card_ids, physical_domains, fill=0
    )
    physical_stable = jnp.broadcast_to(
        physical_by_card[:, None], (batch_size, variant_limit, MAX_CARDS)
    )
    selected_masks = _gather_frame(grounded.identity_masks, subject)
    outer = state.variant_outer[:, :variant_limit]
    batch = jnp.arange(batch_size, dtype=jnp.int32)[:, None]
    safe_outer = jnp.clip(outer.astype(jnp.int32), 0, num_players - 1)
    observer_masks = _gather_frame(grounded.identity_masks, safe_outer)
    modeled_cards = state.hand_card_ids[jnp.arange(batch_size), subject]
    modeled_cards = jnp.broadcast_to(modeled_cards[:, None], grid.outer_cards.shape)
    distinct = outer != subject[:, None]
    identities = _scatter_view_cards(
        physical_stable,
        grid.outer_cards,
        selected_masks[..., :hand_size],
    )
    identities = _scatter_view_cards(
        identities,
        jnp.where(distinct[..., None], modeled_cards, jnp.int8(-1)),
        selected_masks[..., hand_size:],
    )
    trash = _owner_trash_masks(
        state,
        grid,
        grounded.identity_masks,
        physical_domains,
        gotten,
        fireworks,
        discards,
    )
    context = _GroundingContext(
        subject_domains=selected_masks,
        subject_valid=_gather_frame(grid.valid, subject),
        subject_capacities=_gather_frame(grid.capacities, subject),
        subject_feasible=_gather_frame(grounded.feasible, subject),
        subject_matching=_gather_frame(grounded.matching, subject),
        observer_domains=observer_masks,
        observer_valid=_gather_frame(grid.valid, safe_outer),
        observer_capacities=_gather_frame(grid.capacities, safe_outer),
        observer_feasible=_gather_frame(grounded.feasible, safe_outer),
        observer_matching=_gather_frame(grounded.matching, safe_outer),
        recipient_domains=_gather_frame(grounded.identity_masks, recipient),
        recipient_valid=_gather_frame(grid.valid, recipient),
        recipient_capacities=_gather_frame(grid.capacities, recipient),
        recipient_feasible=_gather_frame(grounded.feasible, recipient),
        recipient_matching=_gather_frame(grounded.matching, recipient),
    )
    return _GroundedViews(
        identities,
        owner_hands,
        grounded.feasible,
        trash,
        context,
    )


def _mask_grounding(
    grounding: _GroundingContext, active: jax.Array
) -> _GroundingContext:
    """Clear transient witness rows that are not safe active variants."""

    def mask(value: jax.Array, fill: int | bool = 0) -> jax.Array:
        enabled = active.reshape(active.shape + (1,) * (value.ndim - active.ndim))
        return jnp.where(enabled, value, jnp.asarray(fill, dtype=value.dtype))

    return grounding.replace(
        subject_domains=mask(grounding.subject_domains),
        subject_valid=mask(grounding.subject_valid),
        subject_capacities=mask(grounding.subject_capacities),
        subject_feasible=grounding.subject_feasible & active,
        subject_matching=mask(grounding.subject_matching, -1),
        observer_domains=mask(grounding.observer_domains),
        observer_valid=mask(grounding.observer_valid),
        observer_capacities=mask(grounding.observer_capacities),
        observer_feasible=grounding.observer_feasible & active,
        observer_matching=mask(grounding.observer_matching, -1),
        recipient_domains=mask(grounding.recipient_domains),
        recipient_valid=mask(grounding.recipient_valid),
        recipient_capacities=mask(grounding.recipient_capacities),
        recipient_feasible=grounding.recipient_feasible & active,
        recipient_matching=mask(grounding.recipient_matching, -1),
    )


def _project_safe_views(
    state: HSMState,
    authority_state: object,
    subject: jax.Array,
    recipient: jax.Array,
    *,
    all_outer: bool,
    variant_limit: int,
) -> _SafeProjection:
    """Build grounded observer variants without exposing raw authority."""

    owner_domains, owner_gotten, physical = _current_hand_facts(state, authority_state)
    batch_size = state.hand_card_ids.shape[0]
    public_fireworks = jnp.sum(authority_state.fireworks, axis=-1).astype(jnp.int8)
    public_discards = (
        jnp.sum(authority_state.discard_pile, axis=1)
        .reshape(batch_size, NUM_IDENTITIES)
        .astype(jnp.int8)
    )
    gotten = effective_gotten(state, owner_gotten, variant_limit)
    grounded = _ground_safe_views(
        state,
        owner_domains,
        physical,
        public_copy_capacities(public_fireworks, public_discards),
        gotten,
        public_fireworks,
        public_discards,
        subject,
        recipient,
        variant_limit,
    )
    outer = state.variant_outer[:, :variant_limit]
    active = (
        (outer >= 0)
        & grounded.grounding.subject_feasible
        & grounded.grounding.observer_feasible
    )
    if not all_outer:
        active &= outer == subject[:, None]
    grounding = _mask_grounding(grounded.grounding, active)
    identity_masks = jnp.where(
        active[..., None], grounded.subject_identity_masks, 0
    )
    owner_active = active[..., None] & grounded.owner_feasible
    owner_masks = jnp.where(
        owner_active[..., None], grounded.owner_identity_masks, 0
    )
    trash_masks = jnp.where(owner_active, grounded.trash_identity_masks, 0)
    gotten = jnp.where(active[..., None], gotten, False)
    hand_card_ids = jnp.broadcast_to(
        state.hand_card_ids[:, None],
        (batch_size, variant_limit) + state.hand_card_ids.shape[1:],
    )
    fireworks = jnp.broadcast_to(public_fireworks[:, None, :], outer.shape + (5,))
    discards = jnp.broadcast_to(
        public_discards[:, None, :], outer.shape + (NUM_IDENTITIES,)
    )
    card_notes = project_card_notes(
        state,
        grounded_masks=owner_masks,
        trash_identity_masks=trash_masks,
        hand_card_ids=hand_card_ids,
        active=owner_active,
        variant_limit=variant_limit,
    )
    variants = jnp.broadcast_to(
        jnp.arange(variant_limit, dtype=jnp.int8)[None, :], outer.shape
    )
    public_tokens = jnp.sum(authority_state.info_tokens, axis=1).astype(jnp.int8)
    return _SafeProjection(
        outer_observer=outer,
        subject_player=jnp.broadcast_to(subject[:, None], outer.shape),
        variant_index=variants,
        variant_active=active,
        hand_card_ids=hand_card_ids,
        subject_identity_masks=identity_masks,
        grounded_masks=owner_masks,
        gotten=gotten,
        card_notes=card_notes,
        early_game=state.variant_early_game[:, :variant_limit],
        route_slots_available=jnp.broadcast_to(
            jnp.sum(state.route_variant_bits == 0, axis=1)[:, None], outer.shape
        ),
        good_touch_slots_available=jnp.broadcast_to(
            jnp.sum(state.good_touch_variant_bits == 0, axis=1)[:, None], outer.shape
        ),
        capacity_overflow=jnp.broadcast_to(state.capacity_overflow[:, None], outer.shape),
        public_fireworks=fireworks,
        public_discards=discards,
        public_tokens=jnp.broadcast_to(public_tokens[:, None], outer.shape),
        grounding=grounding,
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
    variant_limit: int = MAX_OBSERVER_VARIANTS,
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
        ),
        actions,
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
