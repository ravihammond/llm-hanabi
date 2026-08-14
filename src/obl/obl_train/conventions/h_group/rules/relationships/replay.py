"""Replay surviving relationships at an actor-relative boundary."""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jax import jit

from ...replay.limits import MAX_CARDS, MAX_HAND_SIZE, NUM_IDENTITIES
from .schema import (
    MAX_REPLAY_RELATIONSHIPS,
    HistoricalSemanticReplay,
    HistoricalSemanticTape,
    Obligations,
    PlayConnections,
    RelationshipState,
)

_MAX_HISTORICAL_FOCUS_LANES = 5


def _pack_replay_prerequisites(
    prerequisite_card_ids: jnp.ndarray,
    prerequisite_identities: jnp.ndarray,
    prerequisite_count: jnp.ndarray,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Pack compact prerequisite facts into replay relationship storage."""

    prerequisite_axis = jnp.arange(MAX_HAND_SIZE, dtype=jnp.int16)
    valid = prerequisite_axis < prerequisite_count[..., None]
    cards = jnp.where(valid, prerequisite_card_ids, -1)
    masks = jnp.where(
        valid,
        jnp.left_shift(
            jnp.uint32(1),
            jnp.clip(prerequisite_identities, 0, NUM_IDENTITIES - 1).astype(
                jnp.uint32
            ),
        ),
        jnp.uint32(0),
    )
    public_shape = prerequisite_card_ids.shape[:-1] + (MAX_CARDS,)
    return (
        jnp.full(public_shape, -1, dtype=cards.dtype).at[..., :MAX_HAND_SIZE].set(
            cards
        ),
        jnp.zeros(public_shape, dtype=jnp.uint32).at[..., :MAX_HAND_SIZE].set(
            masks
        ),
    )


@jit
def replay_relationships_at_boundary(
    tape: HistoricalSemanticTape,
    boundary: jnp.ndarray,
) -> HistoricalSemanticReplay:
    """Materialize the relationship lifecycle at one Replay Boundary.

    The returned state is a direct projection of creation-time relationship
    identities and their boundary advancement. It does not rebuild a clue
    interpretation or translate through the generic profiler result.

    Args:
        tape: Root-independent chronology compiled through the requested view.
        boundary: Replay Boundary to select.

    Returns:
        Boundary-specific historical relationship semantics.
    """

    transition_capacity = tape.sources.active.shape[0]
    boundary_capacity = tape.boundary_projections.connection_supported.shape[0]
    lane_capacity = transition_capacity * _MAX_HISTORICAL_FOCUS_LANES
    safe_boundary = jnp.clip(boundary, 0, boundary_capacity - 1)
    boundary_available = (boundary >= 0) & (boundary <= tape.built_through_boundary)
    target_projection = jax.tree.map(
        lambda values: values[safe_boundary],
        tape.boundary_projections,
    )
    target_projection = target_projection.replace(
        connection_supported=(
            target_projection.connection_supported & boundary_available
        ),
        obligation_valid=target_projection.obligation_valid & boundary_available,
    )
    sources = tape.sources
    packed_sources = jax.tree.map(
        lambda values: values.reshape((lane_capacity,) + values.shape[2:]),
        sources,
    )
    packed_target = jax.tree.map(
        lambda values: values.reshape((lane_capacity,) + values.shape[2:]),
        target_projection,
    )
    transition_axis = jnp.arange(transition_capacity, dtype=jnp.int16)
    source_transition = jnp.broadcast_to(
        transition_axis[:, None],
        (transition_capacity, _MAX_HISTORICAL_FOCUS_LANES),
    ).reshape(lane_capacity)

    connection_source_indices = jnp.nonzero(
        packed_target.connection_supported,
        size=MAX_REPLAY_RELATIONSHIPS,
        fill_value=0,
    )[0]
    connection_count = jnp.sum(
        packed_target.connection_supported,
        dtype=jnp.int32,
    )
    relationship_axis = jnp.arange(MAX_REPLAY_RELATIONSHIPS, dtype=jnp.int32)
    connection_valid = relationship_axis < connection_count
    selected_source = connection_source_indices[relationship_axis]
    prerequisite_count = packed_sources.prerequisite_count[selected_source]
    prerequisite_cards, prerequisite_masks = _pack_replay_prerequisites(
        packed_target.current_candidate_card_ids_by_prerequisite[selected_source],
        packed_sources.prerequisite_identities[selected_source],
        prerequisite_count,
    )
    connections = PlayConnections(
        valid=connection_valid,
        relationship_id=jnp.where(
            connection_valid,
            packed_sources.relationship_id[selected_source],
            -1,
        ).astype(jnp.int32),
        source_transition_index=jnp.where(
            connection_valid,
            source_transition[selected_source],
            -1,
        ).astype(jnp.int16),
        focus_card_id=jnp.where(
            connection_valid,
            packed_sources.focus_card_id[selected_source],
            -1,
        ).astype(jnp.int8),
        focus_identity_mask=jnp.where(
            connection_valid,
            packed_target.focus_identity_mask[selected_source],
            jnp.uint32(0),
        ),
        prerequisite_count=jnp.where(
            connection_valid,
            prerequisite_count,
            0,
        ).astype(jnp.int8),
        prerequisite_card_ids=jnp.where(
            connection_valid[:, None],
            prerequisite_cards,
            -1,
        ).astype(jnp.int8),
        prerequisite_identity_masks=jnp.where(
            connection_valid[:, None],
            prerequisite_masks,
            jnp.uint32(0),
        ),
    )

    obligation_source_indices = jnp.nonzero(
        packed_target.obligation_valid,
        size=MAX_REPLAY_RELATIONSHIPS,
        fill_value=0,
    )[0]
    obligation_count = jnp.sum(packed_target.obligation_valid, dtype=jnp.int32)
    obligation_valid = relationship_axis < obligation_count
    selected_obligation_source = obligation_source_indices[relationship_axis]
    selected_current_prerequisite = jnp.clip(
        packed_target.current_prerequisite[selected_obligation_source],
        0,
        MAX_HAND_SIZE - 1,
    )
    candidate_card_ids = packed_sources.candidate_card_ids[
        selected_obligation_source,
        selected_current_prerequisite,
    ]
    candidate_count = packed_sources.candidate_counts[
        selected_obligation_source,
        selected_current_prerequisite,
    ]
    candidate_identity = packed_sources.prerequisite_identities[
        selected_obligation_source,
        selected_current_prerequisite,
    ]
    candidate_identity_mask = jnp.left_shift(
        jnp.uint32(1),
        jnp.clip(candidate_identity, 0, NUM_IDENTITIES - 1).astype(jnp.uint32),
    )
    candidate_axis = jnp.arange(MAX_HAND_SIZE, dtype=jnp.int8)
    obligations = Obligations(
        valid=obligation_valid,
        obligation_id=jnp.where(
            obligation_valid,
            packed_target.obligation_id[selected_obligation_source],
            -1,
        ).astype(jnp.int32),
        relationship_id=jnp.where(
            obligation_valid,
            packed_target.relationship_id[selected_obligation_source],
            -1,
        ).astype(jnp.int32),
        kind=jnp.where(
            obligation_valid,
            packed_target.obligation_kind[selected_obligation_source],
            0,
        ).astype(jnp.uint8),
        owner_player=jnp.where(
            obligation_valid,
            packed_target.obligation_owner[selected_obligation_source],
            -1,
        ).astype(jnp.int8),
        candidate_count=jnp.where(
            obligation_valid,
            candidate_count,
            0,
        ).astype(jnp.int8),
        current_candidate_index=jnp.where(
            obligation_valid,
            packed_target.current_candidate_index[selected_obligation_source],
            -1,
        ).astype(jnp.int8),
        candidate_card_ids=jnp.where(
            obligation_valid[:, None]
            & (candidate_axis[None, :] < candidate_count[:, None]),
            candidate_card_ids,
            -1,
        ).astype(jnp.int8),
        candidate_identity_masks=jnp.where(
            obligation_valid[:, None]
            & (candidate_axis[None, :] < candidate_count[:, None]),
            candidate_identity_mask[:, None],
            jnp.uint32(0),
        ),
    )

    grouped_source_valid = packed_target.connection_supported.reshape(
        transition_capacity,
        _MAX_HISTORICAL_FOCUS_LANES,
    )
    grouped_source_ready = (
        packed_target.connection_supported
        & (
            packed_target.current_prerequisite
            >= packed_sources.prerequisite_count
        )
    ).reshape(transition_capacity, _MAX_HISTORICAL_FOCUS_LANES)
    source_unconditionally_ready = jnp.any(
        grouped_source_valid,
        axis=1,
    ) & jnp.all(
        ~grouped_source_valid | grouped_source_ready,
        axis=1,
    )
    grouped_focus = packed_sources.focus_card_id.reshape(
        transition_capacity,
        _MAX_HISTORICAL_FOCUS_LANES,
    )
    ready_focus = jnp.max(
        jnp.where(grouped_source_ready, grouped_focus, jnp.int8(-1)),
        axis=1,
    )
    card_axis = jnp.arange(MAX_CARDS, dtype=jnp.int16)
    ready_play_source_by_card = jnp.min(
        jnp.where(
            source_unconditionally_ready[:, None]
            & (ready_focus[:, None] == card_axis[None, :]),
            transition_axis[:, None],
            jnp.int16(transition_capacity),
        ),
        axis=0,
    )
    ready_play_source_by_card = jnp.where(
        ready_play_source_by_card < transition_capacity,
        ready_play_source_by_card,
        jnp.int16(-1),
    )
    return HistoricalSemanticReplay(
        relationships=RelationshipState(
            play_connections=connections,
            obligations=obligations,
            within_capacity=(
                (connection_count <= MAX_REPLAY_RELATIONSHIPS)
                & (obligation_count <= MAX_REPLAY_RELATIONSHIPS)
            ),
        ),
        sources=sources,
        target=target_projection,
        timeline=tape.timeline,
        ready_play_source_by_card=ready_play_source_by_card,
    )
