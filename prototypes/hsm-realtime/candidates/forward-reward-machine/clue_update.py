"""Accepted-clue advancement from one shared pre-action analysis."""

from __future__ import annotations

import jax
import jax.numpy as jnp

from clue_analysis import ClueAnalysis, direct_clue_routes
from connection_semantics import (
    ConnectionPlan,
    MAX_CONNECTION_LANES,
    connection_plan,
    expand_connection_lanes,
)
from good_touch_semantics import GoodTouchProjection
from meaning_state import (
    MeaningKind,
    pack_identity_lanes,
    write_focus_reason,
)
from reward_types import (
    FULL_IDENTITY_MASK,
    MAX_CARDS,
    MAX_HAND_SIZE,
    MAX_PLAYERS,
    MAX_PREREQUISITES,
    NUM_IDENTITIES,
    ActionKind,
    PreActionEvidence,
    RewardSummary,
    RouteKind,
)
from route_store import insert_route
from save_semantics import save_principle_lanes
from source_state import add_card_sources, write_good_touch_source_notes
from topology import TopologySpec


def _empty_route_fields(summary: RewardSummary) -> tuple[jnp.ndarray, ...]:
    """Return shared empty prerequisite arrays for direct and Save routes."""

    masks = jnp.zeros(summary.turn.shape + (MAX_PREREQUISITES,), dtype=jnp.uint32)
    cards = jnp.full(
        summary.turn.shape + (MAX_PREREQUISITES, MAX_HAND_SIZE),
        -1,
        dtype=jnp.int8,
    )
    counts = jnp.zeros(summary.turn.shape + (MAX_PREREQUISITES,), dtype=jnp.int8)
    kinds = jnp.zeros(summary.turn.shape + (MAX_PREREQUISITES,), dtype=jnp.uint8)
    owners = jnp.full(
        summary.turn.shape + (MAX_PREREQUISITES,), -1, dtype=jnp.int8
    )
    return masks, cards, counts, kinds, owners


def _spawn_identity_routes(
    summary: RewardSummary,
    pre: PreActionEvidence,
    accepted: jnp.ndarray,
    source_id: jnp.ndarray,
    valid: jnp.ndarray,
    kind: RouteKind,
) -> RewardSummary:
    """Spawn one direct Play or Save route per supported identity lane."""

    bits = jnp.left_shift(jnp.uint32(1), jnp.arange(NUM_IDENTITIES, dtype=jnp.uint32))
    masks, cards, counts, kinds, owners = _empty_route_fields(summary)

    def insert(identity: int, carry: RewardSummary) -> RewardSummary:
        route_kind = jnp.full(carry.turn.shape, int(kind), dtype=jnp.uint8)
        provenance = source_id.astype(jnp.int16) * NUM_IDENTITIES + identity
        return insert_route(
            carry,
            valid=accepted & (source_id >= 0) & valid[:, identity],
            kind=route_kind,
            owner=pre.target_player,
            focus_card_id=pre.focus_card_id,
            candidate_card_id=pre.focus_card_id,
            identity_mask=jnp.full(carry.turn.shape, bits[identity], dtype=jnp.uint32),
            source_id=source_id,
            provenance_id=provenance,
            prerequisite_masks=masks,
            candidate_card_ids=cards,
            candidate_counts=counts,
            candidate_indices=counts,
            prerequisite_kinds=kinds,
            prerequisite_owners=owners,
            prerequisite_count=jnp.zeros_like(carry.turn, dtype=jnp.int8),
        )

    return jax.lax.fori_loop(0, NUM_IDENTITIES, insert, summary)


def _spawn_connection_routes(
    summary: RewardSummary,
    pre: PreActionEvidence,
    accepted: jnp.ndarray,
    source_id: jnp.ndarray,
    plan: ConnectionPlan,
) -> RewardSummary:
    """Spawn bounded connection configurations with ordered route cursors."""

    def insert(lane: int, carry: RewardSummary) -> RewardSummary:
        provenance = source_id.astype(jnp.int16) * NUM_IDENTITIES + plan.identity[
            :, lane
        ].astype(jnp.int16)
        return insert_route(
            carry,
            valid=accepted & (source_id >= 0) & plan.valid[:, lane],
            kind=plan.prerequisite_kinds[:, lane, 0],
            owner=plan.prerequisite_owners[:, lane, 0],
            focus_card_id=pre.focus_card_id,
            candidate_card_id=plan.candidate_card_ids[:, lane, 0, 0],
            identity_mask=plan.identity_mask[:, lane],
            source_id=source_id,
            provenance_id=provenance,
            prerequisite_masks=plan.prerequisite_masks[:, lane],
            candidate_card_ids=plan.candidate_card_ids[:, lane],
            candidate_counts=plan.candidate_counts[:, lane],
            candidate_indices=jnp.zeros_like(plan.candidate_counts[:, lane]),
            prerequisite_kinds=plan.prerequisite_kinds[:, lane],
            prerequisite_owners=plan.prerequisite_owners[:, lane],
            prerequisite_count=plan.prerequisite_count[:, lane],
        )

    return jax.lax.fori_loop(0, MAX_CONNECTION_LANES, insert, summary)


def _observer_masks(
    target: jnp.ndarray,
    recipient_masks: jnp.ndarray,
    outside_masks: jnp.ndarray,
) -> jnp.ndarray:
    """Combine recipient uncertainty with exact outside-observer masks."""

    observer = jnp.arange(MAX_PLAYERS, dtype=jnp.int32)
    selector_shape = (target.shape[0], MAX_PLAYERS) + (1,) * (recipient_masks.ndim - 1)
    recipient = (observer[None, :] == target[:, None]).reshape(selector_shape)
    return jnp.where(
        recipient,
        recipient_masks[:, None, ...],
        outside_masks[:, None, ...],
    )


def _clue_meaning_updates(
    summary: RewardSummary,
    pre: PreActionEvidence,
    *,
    apply: jnp.ndarray,
    source_id: jnp.ndarray,
    topology: TopologySpec,
    literal_masks: jnp.ndarray,
    actual_direct: jnp.ndarray,
    actual_connection: jnp.ndarray,
    actual_save: jnp.ndarray,
    good_touch: GoodTouchProjection,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Return accepted clue meanings and their compact Source references."""

    batch = jnp.arange(summary.turn.shape[0], dtype=jnp.int32)
    target = jnp.clip(pre.target_player.astype(jnp.int32), 0, MAX_PLAYERS - 1)
    safe_focus = jnp.clip(pre.focus_card_id.astype(jnp.int32), 0, MAX_CARDS - 1)
    focus_literal = literal_masks[batch, target, safe_focus]
    hypothetical_pre = pre.replace(focus_visible_identity_mask=focus_literal)
    direct_possible, _, _ = direct_clue_routes(summary, hypothetical_pre)
    connection_possible = expand_connection_lanes(
        connection_plan(summary, hypothetical_pre, topology)
    )
    ready_note = pack_identity_lanes(direct_possible)
    waiting_note = pack_identity_lanes(connection_possible)
    save_possible = save_principle_lanes(
        summary,
        hypothetical_pre,
        direct_possible | connection_possible,
        good_touch,
    ).valid
    observer_ready = _observer_masks(
        target, ready_note, pack_identity_lanes(actual_direct)
    )
    observer_waiting = _observer_masks(
        target, waiting_note, pack_identity_lanes(actual_connection)
    )
    observer_save = _observer_masks(
        target, pack_identity_lanes(save_possible), pack_identity_lanes(actual_save)
    )
    play_note = ready_note | waiting_note
    narrow_play = (
        apply
        & (pre.focus_card_id >= 0)
        & jnp.any(actual_direct | actual_connection, axis=1)
        & (play_note != 0)
    )
    meanings = _write_focus_meanings(
        summary,
        pre,
        topology,
        observer_ready,
        observer_waiting,
        observer_save,
        narrow_play,
        apply,
    )
    source_words = _attach_source_cards(
        summary, pre, source_id, meanings[1], narrow_play
    )
    return meanings[0], source_words


def _write_focus_meanings(
    summary: RewardSummary,
    pre: PreActionEvidence,
    topology: TopologySpec,
    ready: jnp.ndarray,
    waiting: jnp.ndarray,
    save: jnp.ndarray,
    narrow_play: jnp.ndarray,
    apply: jnp.ndarray,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Write observer-relative Play and Save reasons on the focus."""

    meanings = write_focus_reason(
        summary.meaning_identity_masks,
        focus_card_id=pre.focus_card_id,
        identity_mask=ready,
        reason=MeaningKind.PLAY_READY,
        enabled=narrow_play[:, None] & (ready != 0),
        topology=topology,
    )
    meanings = write_focus_reason(
        meanings,
        focus_card_id=pre.focus_card_id,
        identity_mask=waiting,
        reason=MeaningKind.PLAY_WAITING,
        enabled=narrow_play[:, None] & (waiting != 0),
        topology=topology,
    )
    save_meaning = apply[:, None] & (pre.focus_card_id >= 0)[:, None] & (save != 0)
    meanings = write_focus_reason(
        meanings,
        focus_card_id=pre.focus_card_id,
        identity_mask=save,
        reason=MeaningKind.SAVE,
        enabled=save_meaning,
        topology=topology,
    )
    return meanings, jnp.any(save_meaning, axis=1)


def _attach_source_cards(
    summary: RewardSummary,
    pre: PreActionEvidence,
    source_id: jnp.ndarray,
    save_meaning: jnp.ndarray,
    narrow_play: jnp.ndarray,
) -> jnp.ndarray:
    """Attach compact Source provenance to route and Good Touch cards."""

    batch = jnp.arange(summary.turn.shape[0], dtype=jnp.int32)
    card_axis = jnp.arange(MAX_CARDS, dtype=jnp.int32)
    focus_card = card_axis[None, :] == pre.focus_card_id[:, None]
    safe_source = jnp.clip(
        source_id.astype(jnp.int32), 0, summary.source_active.shape[1] - 1
    )
    note_ids = summary.source_note_card_ids[batch, safe_source]
    safe_note_ids = jnp.where(note_ids >= 0, note_ids, MAX_CARDS)
    note_cards = jnp.zeros_like(summary.literal_gotten).at[
        batch[:, None], safe_note_ids
    ].set(note_ids >= 0, mode="drop")
    source_cards = (focus_card & (narrow_play | save_meaning)[:, None]) | (
        note_cards & (source_id[:, None] >= 0)
    )
    return add_card_sources(
        summary.card_source_mask_words,
        enabled_cards=source_cards,
        source_id=source_id,
    )


def _advance_literal_clue(
    summary: RewardSummary,
    pre: PreActionEvidence,
    accepted: jnp.ndarray,
    source_id: jnp.ndarray,
    topology: TopologySpec,
    direct: jnp.ndarray,
    connection: jnp.ndarray,
    save: jnp.ndarray,
    good_touch: GoodTouchProjection,
) -> RewardSummary:
    """Apply positive and negative Literal Fact masks for one accepted clue."""

    identities = jnp.arange(NUM_IDENTITIES, dtype=jnp.int32)
    matches = jnp.where(
        pre.clue_is_color[:, None],
        identities[None, :] // 5 == pre.clue_value[:, None],
        identities[None, :] % 5 == pre.clue_value[:, None],
    )
    bits = jnp.left_shift(jnp.uint32(1), identities.astype(jnp.uint32))
    clue_mask = jnp.bitwise_or.reduce(
        jnp.where(matches, bits[None, :], jnp.uint32(0)), axis=1
    )
    apply = accepted & (pre.action_kind >= int(ActionKind.REVEAL_COLOR))
    target = jnp.clip(pre.target_player.astype(jnp.int32), 0, MAX_PLAYERS - 1)
    target_owner = jnp.arange(MAX_PLAYERS)[None, :] == target[:, None]
    target_cards = summary.card_owner == target[:, None]
    allowed = jnp.where(
        pre.touched_card_mask,
        clue_mask[:, None],
        FULL_IDENTITY_MASK ^ clue_mask[:, None],
    )
    change = apply[:, None, None] & target_owner[:, :, None] & target_cards[:, None, :]
    literal_masks = jnp.where(
        change,
        summary.literal_identity_masks & allowed[:, None, :],
        summary.literal_identity_masks,
    )
    meanings, source_words = _clue_meaning_updates(
        summary,
        pre,
        apply=apply,
        source_id=source_id,
        topology=topology,
        literal_masks=literal_masks,
        actual_direct=direct,
        actual_connection=connection,
        actual_save=save,
        good_touch=good_touch,
    )
    return summary.replace(
        literal_identity_masks=literal_masks,
        literal_gotten=summary.literal_gotten
        | (apply[:, None] & pre.touched_card_mask),
        meaning_identity_masks=meanings,
        card_source_mask_words=source_words,
    )


def apply_accepted_clue(
    summary: RewardSummary,
    pre: PreActionEvidence,
    accepted: jnp.ndarray,
    source_id: jnp.ndarray,
    source_available: jnp.ndarray,
    topology: TopologySpec,
    analysis: ClueAnalysis,
) -> RewardSummary:
    """Apply clue literals, source-local notes, meanings, and trusted routes."""

    route_accepted = accepted & source_available
    trusted_play = route_accepted & analysis.good_touch.source_accepted
    trusted_save = route_accepted & (
        analysis.good_touch.source_accepted | analysis.side_bad_save_override
    )
    summary = write_good_touch_source_notes(
        summary,
        pre,
        source_id=source_id,
        source_accepted=accepted & analysis.good_touch.source_accepted,
        useful_identity_masks=analysis.good_touch.useful_identity_masks,
    )
    summary = _advance_literal_clue(
        summary,
        pre,
        accepted,
        source_id,
        topology,
        analysis.direct_play_lanes & trusted_play[:, None],
        analysis.connection_lanes & trusted_play[:, None],
        analysis.save.valid & trusted_save[:, None],
        analysis.good_touch,
    )
    summary = _spawn_identity_routes(
        summary,
        pre,
        trusted_play,
        source_id,
        analysis.direct_play_lanes,
        RouteKind.PLAY,
    )
    summary = _spawn_connection_routes(
        summary, pre, trusted_play, source_id, analysis.connection_plan
    )
    return _spawn_identity_routes(
        summary,
        pre,
        trusted_save,
        source_id,
        analysis.save.valid,
        RouteKind.SAVE,
    )
