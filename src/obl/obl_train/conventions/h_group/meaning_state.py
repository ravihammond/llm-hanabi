"""Fixed observer-relative convention reasons attached to Stable Cards."""

from __future__ import annotations

from enum import IntEnum

import jax
import jax.numpy as jnp

from .types import (
    FULL_IDENTITY_MASK,
    MAX_CARDS,
    MAX_PREREQUISITES,
    NUM_IDENTITIES,
    HSMState,
    RouteKind,
)
from .source_state import MAX_SOURCES
from .topology import Topology
from .trash_semantics import unreachable_identity_mask


class MeaningKind(IntEnum):
    """Bounded reasons retained in each observer's current card note."""

    PLAY_READY = 0
    PLAY_WAITING = 1
    SAVE = 2
    GOOD_TOUCH = 3
    PROMPT = 4
    FINESSE = 5


NUM_MEANINGS = len(MeaningKind)


def empty_meaning_masks(batch_size: int, num_players: int) -> jnp.ndarray:
    """Return an empty observer-by-card reason table."""

    return jnp.zeros(
        (batch_size, num_players, MAX_CARDS, NUM_MEANINGS),
        dtype=jnp.uint32,
    )


def pack_identity_lanes(valid_lanes: jnp.ndarray) -> jnp.ndarray:
    """Pack a final axis of 25 Boolean identity lanes into uint32 masks."""

    bits = jnp.left_shift(jnp.uint32(1), jnp.arange(NUM_IDENTITIES, dtype=jnp.uint32))
    return jnp.bitwise_or.reduce(
        jnp.where(valid_lanes, bits[None, :], jnp.uint32(0)),
        axis=-1,
    )


def write_focus_reason(
    meaning_masks: jnp.ndarray,
    *,
    focus_card_id: jnp.ndarray,
    identity_mask: jnp.ndarray,
    reason: MeaningKind,
    enabled: jnp.ndarray,
    topology: Topology,
) -> jnp.ndarray:
    """Narrow one focus reason from scalar or observer-relative masks."""

    batch = jnp.arange(meaning_masks.shape[0], dtype=jnp.int32)
    safe_focus = jnp.clip(focus_card_id.astype(jnp.int32), 0, MAX_CARDS - 1)
    current = meaning_masks[batch, :, safe_focus, int(reason)]
    observer_masks = (
        identity_mask[:, None] if identity_mask.ndim == 1 else identity_mask
    )
    narrowed = jnp.where(
        current != 0,
        current & observer_masks,
        observer_masks,
    )
    observer = jnp.arange(meaning_masks.shape[1], dtype=jnp.int32)
    observer_enabled = enabled[:, None] if enabled.ndim == 1 else enabled
    write = observer_enabled & (observer[None, :] < topology.num_players)
    return meaning_masks.at[batch, :, safe_focus, int(reason)].set(
        jnp.where(write, narrowed, current)
    )


def write_card_reasons(
    meaning_masks: jnp.ndarray,
    *,
    identity_masks: jnp.ndarray,
    reason: MeaningKind,
    enabled: jnp.ndarray,
    topology: Topology,
) -> jnp.ndarray:
    """Narrow one reason independently for every Stable Card and observer."""

    current = meaning_masks[:, :, :, int(reason)]
    observer_masks = (
        identity_masks[:, None, :] if identity_masks.ndim == 2 else identity_masks
    )
    narrowed = jnp.where(
        current != 0,
        current & observer_masks,
        observer_masks,
    )
    observer = jnp.arange(meaning_masks.shape[1], dtype=jnp.int32)
    live = observer[None, :, None] < topology.num_players
    observer_enabled = enabled[:, None, :] if enabled.ndim == 2 else enabled
    write = observer_enabled & live
    return meaning_masks.at[:, :, :, int(reason)].set(
        jnp.where(write, narrowed, current)
    )


def clear_card_reasons(
    meaning_masks: jnp.ndarray,
    clear_card: jnp.ndarray,
) -> jnp.ndarray:
    """Clear all observers and reasons for removed or newly born cards."""

    return jnp.where(
        clear_card[:, None, :, None],
        jnp.uint32(0),
        meaning_masks,
    )


def rebuild_good_touch_reasons(
    summary: HSMState,
    topology: Topology,
) -> jnp.ndarray:
    """Rebuild consolidated Good Touch notes from active source-local facts."""

    batch_size = summary.early_game.shape[0]
    batch = jnp.arange(batch_size, dtype=jnp.int32)[:, None, None]
    num_players = summary.hand_card_ids.shape[1]
    observer = jnp.arange(num_players, dtype=jnp.int32)
    observer_grid = observer[None, :, None]

    def merge_source(source: int, current: jnp.ndarray) -> jnp.ndarray:
        card_ids = summary.source_note_card_ids[:, source]
        safe_cards = jnp.where(card_ids >= 0, card_ids, MAX_CARDS)
        is_recipient = observer[None, :, None] == summary.source_recipient[
            :, source, None, None
        ]
        masks = jnp.where(
            is_recipient,
            summary.source_recipient_note_masks[:, source, None, :],
            summary.source_outside_note_masks[:, source, None, :],
        )
        enabled = (
            summary.source_active[:, source, None, None]
            & summary.source_good_touch_accepted[:, source, None, None]
            & (card_ids[:, None, :] >= 0)
            & (masks != 0)
        )
        projected = jnp.zeros(
            (batch_size, num_players, MAX_CARDS), dtype=jnp.uint32
        )
        projected = projected.at[
            batch,
            observer_grid,
            safe_cards[:, None, :],
        ].set(jnp.where(enabled, masks, jnp.uint32(0)), mode="drop")
        contributes = projected != 0
        narrowed = jnp.where(current != 0, current & projected, projected)
        return jnp.where(contributes, narrowed, current)

    source_axis = jnp.arange(MAX_SOURCES, dtype=jnp.int32)
    scan_limit = jnp.max(
        jnp.where(summary.source_active, source_axis[None, :] + 1, 0)
    )
    consolidated = jax.lax.fori_loop(
        0,
        scan_limit,
        merge_source,
        jnp.zeros((batch_size, num_players, MAX_CARDS), dtype=jnp.uint32),
    )
    literal = summary.literal_identity_masks
    consolidated = jnp.where(literal != 0, consolidated & literal, consolidated)
    reachable = FULL_IDENTITY_MASK ^ unreachable_identity_mask(
        summary.fireworks, summary.discard_counts
    )
    identities = jnp.arange(NUM_IDENTITIES, dtype=jnp.int32)
    ranks = identities % 5
    played = summary.fireworks[:, identities // 5] > ranks[None, :]
    copies = jnp.asarray([3, 2, 2, 2, 1], dtype=jnp.int8)[ranks]
    available = (
        copies[None, :] - summary.discard_counts - played.astype(jnp.int8)
    ) > 0
    bits = jnp.left_shift(jnp.uint32(1), identities.astype(jnp.uint32))
    available_mask = jnp.bitwise_or.reduce(
        jnp.where(available, bits[None, :], jnp.uint32(0)), axis=1
    )
    consolidated &= (reachable & available_mask)[:, None, None]
    live_observer = observer[None, :, None] < topology.num_players
    live_card = summary.card_valid[:, None, :]
    consolidated = jnp.where(live_observer & live_card, consolidated, jnp.uint32(0))
    return summary.meaning_identity_masks.at[
        :, :, :, int(MeaningKind.GOOD_TOUCH)
    ].set(consolidated)


def _relationship_card_masks(
    *,
    route_active: jnp.ndarray,
    route_kind: jnp.ndarray,
    route_candidate_card_id: jnp.ndarray,
    route_prerequisite_identity_masks: jnp.ndarray,
    route_cursor: jnp.ndarray,
    kind: RouteKind,
) -> jnp.ndarray:
    """Project all live routes of one kind onto their current Stable Cards."""

    cursor = jnp.clip(route_cursor.astype(jnp.int32), 0, MAX_PREREQUISITES - 1)
    required = jnp.take_along_axis(
        route_prerequisite_identity_masks,
        cursor[..., None],
        axis=2,
    )[..., 0]
    card_axis = jnp.arange(MAX_CARDS, dtype=jnp.int32)
    owns_card = route_candidate_card_id[:, :, None] == card_axis[None, None, :]
    contributes = route_active & (route_kind == int(kind))
    return jnp.bitwise_or.reduce(
        jnp.where(
            contributes[:, :, None] & owns_card,
            required[:, :, None],
            jnp.uint32(0),
        ),
        axis=1,
    )


def refresh_relationship_reasons(
    meaning_masks: jnp.ndarray,
    *,
    route_active: jnp.ndarray,
    route_kind: jnp.ndarray,
    route_candidate_card_id: jnp.ndarray,
    route_prerequisite_identity_masks: jnp.ndarray,
    route_cursor: jnp.ndarray,
    topology: Topology,
) -> jnp.ndarray:
    """Replace Prompt/Finesse notes with projections of current live routes."""

    route_args = {
        "route_active": route_active,
        "route_kind": route_kind,
        "route_candidate_card_id": route_candidate_card_id,
        "route_prerequisite_identity_masks": route_prerequisite_identity_masks,
        "route_cursor": route_cursor,
    }
    prompt = _relationship_card_masks(kind=RouteKind.PROMPT, **route_args)
    finesse = _relationship_card_masks(kind=RouteKind.FINESSE, **route_args)
    observer = jnp.arange(meaning_masks.shape[1], dtype=jnp.int32)
    live = observer[None, :, None] < topology.num_players
    meaning_masks = meaning_masks.at[:, :, :, int(MeaningKind.PROMPT)].set(
        jnp.where(live, prompt[:, None, :], jnp.uint32(0))
    )
    return meaning_masks.at[:, :, :, int(MeaningKind.FINESSE)].set(
        jnp.where(live, finesse[:, None, :], jnp.uint32(0))
    )
