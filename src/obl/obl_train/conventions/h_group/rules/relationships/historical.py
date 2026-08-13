"""Project Play Connections at each actor-relative historical boundary."""

from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp
from jax import jit

from ...projections.semantic import HSMResult
from ...replay.limits import (
    MAX_CARDS,
    MAX_HAND_SIZE,
    MAX_PLAYERS,
    NUM_IDENTITIES,
    STANDARD_IDENTITY_COPY_COUNTS,
)
from ...replay.projection import HSMEvaluationRequest, ObserverReplayProjection
from ...replay.preparation import PreparedReplayBoundary
from ...solver.capacities import license_contribution_count
from .connections import current_obligation_candidate_card_ids
from .state import MAX_CONNECTIONS, ObligationKind

if TYPE_CHECKING:
    pass
from ...solver.vocabulary import KnowledgeFrameKind

_FULL_IDENTITY_MASK = (1 << NUM_IDENTITIES) - 1
_RANK_ZERO_IDENTITY_MASK = sum(1 << identity for identity in range(0, 25, 5))
_FRAME_KIND_COUNT = len(KnowledgeFrameKind)
_COPY_COUNTS = jnp.asarray(STANDARD_IDENTITY_COPY_COUNTS, dtype=jnp.uint8)
_LICENSE_CONTRIBUTION_COUNT = license_contribution_count(MAX_HAND_SIZE)
_MAX_PLAY_PREREQUISITES = MAX_HAND_SIZE
_MAX_HISTORICAL_FOCUS_LANES = 5
_PHYSICAL_SEMANTIC_VARIANT_COUNT = MAX_PLAYERS + 1
from ...history.semantic_tape import compile_historical_semantic_tape
from .projection import (
    HistoricalSemanticReplay,
    HistoricalSemanticTape,
    pack_public_play_prerequisites,
)


@jit
def project_historical_connections_at_boundary(
    tape: HistoricalSemanticTape,
    boundary: jnp.ndarray,
    result: HSMResult,
) -> HistoricalSemanticReplay:
    """Materialize one boundary view from a compiled historical tape.

    Args:
        tape: Root-independent chronology compiled through the requested view.
        boundary: Replay Boundary to select.
        result: Seed result receiving historical connections and obligations.

    Returns:
        Boundary-specific historical semantics.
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
    source_facts_by_transition = tape.sources
    timeline = tape.timeline
    transition_axis = jnp.arange(transition_capacity, dtype=jnp.int16)
    card_axis = jnp.arange(MAX_CARDS, dtype=jnp.int16)
    packed_sources = jax.tree.map(
        lambda values: values.reshape((lane_capacity,) + values.shape[2:]),
        source_facts_by_transition,
    )
    packed_target = jax.tree.map(
        lambda values: values.reshape((lane_capacity,) + values.shape[2:]),
        target_projection,
    )
    source_transition = jnp.broadcast_to(
        transition_axis[:, None],
        (transition_capacity, _MAX_HISTORICAL_FOCUS_LANES),
    ).reshape(lane_capacity)
    source_valid = packed_target.connection_supported
    source_focus = packed_sources.focus_card_id
    source_identity_mask = packed_target.focus_identity_mask
    source_prerequisite_count = packed_sources.prerequisite_count
    source_prerequisite_identities = packed_sources.prerequisite_identities
    source_obligation_valid = packed_target.obligation_valid
    source_obligation_kind = packed_target.obligation_kind
    source_obligation_owner = packed_target.obligation_owner
    source_ordered_candidates = packed_sources.candidate_card_ids
    source_candidate_count = packed_sources.candidate_counts
    source_prerequisite_cards = packed_target.current_candidate_card_ids_by_prerequisite
    source_active_candidate_index = packed_target.current_candidate_index
    source_current_prerequisite = packed_target.current_prerequisite
    source_indices = jnp.nonzero(source_valid, size=MAX_CONNECTIONS, fill_value=0)[0]
    source_count = jnp.sum(source_valid, dtype=jnp.int32)
    existing_count = jnp.sum(result.play_connections.valid, dtype=jnp.int32)
    connection_axis = jnp.arange(MAX_CONNECTIONS, dtype=jnp.int32)
    appended_axis = connection_axis - existing_count
    appended_valid = (appended_axis >= 0) & (appended_axis < source_count)
    safe_appended_axis = jnp.clip(appended_axis, 0, MAX_CONNECTIONS - 1)
    selected_source = source_indices[safe_appended_axis]
    selected_source_transition = source_transition[selected_source]
    selected_focus = source_focus[selected_source]
    selected_identity_mask = source_identity_mask[selected_source]
    selected_prerequisite_count = source_prerequisite_count[selected_source]
    selected_prerequisite_cards_internal = source_prerequisite_cards[selected_source]
    selected_prerequisite_identities_internal = source_prerequisite_identities[
        selected_source
    ]
    (
        selected_prerequisite_cards,
        selected_prerequisite_identity_masks,
    ) = pack_public_play_prerequisites(
        selected_prerequisite_cards_internal,
        selected_prerequisite_identities_internal,
        selected_prerequisite_count,
    )
    valid = result.play_connections.valid | appended_valid
    connections = result.play_connections.replace(
        valid=valid,
        source_transition_index=jnp.where(
            appended_valid,
            selected_source_transition,
            result.play_connections.source_transition_index,
        ).astype(jnp.int16),
        available_from_boundary=jnp.where(
            appended_valid,
            selected_source_transition + 1,
            result.play_connections.available_from_boundary,
        ).astype(jnp.int16),
        provenance_id=jnp.where(
            appended_valid,
            selected_source,
            result.play_connections.provenance_id,
        ).astype(jnp.int16),
        focus_card_id=jnp.where(
            appended_valid, selected_focus, result.play_connections.focus_card_id
        ).astype(jnp.int8),
        focus_identity_mask=jnp.where(
            appended_valid,
            selected_identity_mask,
            result.play_connections.focus_identity_mask,
        ),
        prerequisite_count=jnp.where(
            appended_valid,
            selected_prerequisite_count,
            result.play_connections.prerequisite_count,
        ).astype(jnp.int8),
        prerequisite_card_ids=jnp.where(
            appended_valid[:, None],
            selected_prerequisite_cards,
            result.play_connections.prerequisite_card_ids,
        ).astype(jnp.int8),
        prerequisite_identity_masks=jnp.where(
            appended_valid[:, None],
            selected_prerequisite_identity_masks,
            result.play_connections.prerequisite_identity_masks,
        ).astype(jnp.uint32),
    )
    obligation_source_indices = jnp.nonzero(
        source_obligation_valid, size=MAX_CONNECTIONS, fill_value=0
    )[0]
    obligation_count = jnp.sum(source_obligation_valid, dtype=jnp.int32)
    obligation_axis = jnp.arange(result.obligations.valid.shape[0], dtype=jnp.int32)
    existing_obligation_count = jnp.sum(result.obligations.valid, dtype=jnp.int32)
    appended_obligation_axis = obligation_axis - existing_obligation_count
    appended_obligation_valid = (appended_obligation_axis >= 0) & (
        appended_obligation_axis < obligation_count
    )
    safe_appended_obligation_axis = jnp.clip(
        appended_obligation_axis, 0, MAX_CONNECTIONS - 1
    )
    selected_obligation_source = obligation_source_indices[
        safe_appended_obligation_axis
    ]
    selected_obligation_transition = source_transition[selected_obligation_source]
    selected_current_prerequisite = jnp.clip(
        source_current_prerequisite[selected_obligation_source],
        0,
        _MAX_PLAY_PREREQUISITES - 1,
    )
    selected_obligation_candidates = source_ordered_candidates[
        selected_obligation_source, selected_current_prerequisite
    ]
    selected_obligation_candidate_count = source_candidate_count[
        selected_obligation_source, selected_current_prerequisite
    ]
    selected_obligation_candidate_index = source_active_candidate_index[
        selected_obligation_source
    ]
    selected_obligation_identity = source_prerequisite_identities[
        selected_obligation_source,
        selected_current_prerequisite,
    ]
    selected_obligation_identity_mask = jnp.left_shift(
        jnp.uint32(1),
        jnp.clip(
            selected_obligation_identity,
            0,
            NUM_IDENTITIES - 1,
        ).astype(jnp.uint32),
    )
    obligation_valid = result.obligations.valid | appended_obligation_valid
    obligations = result.obligations.replace(
        valid=obligation_valid,
        source_transition_index=jnp.where(
            appended_obligation_valid,
            selected_obligation_transition,
            result.obligations.source_transition_index,
        ).astype(jnp.int16),
        available_from_boundary=jnp.where(
            appended_obligation_valid,
            selected_obligation_transition + 1,
            result.obligations.available_from_boundary,
        ).astype(jnp.int16),
        provenance_id=jnp.where(
            appended_obligation_valid,
            selected_obligation_source,
            result.obligations.provenance_id,
        ).astype(jnp.int16),
        kind=jnp.where(
            appended_obligation_valid,
            source_obligation_kind[selected_obligation_source],
            result.obligations.kind,
        ).astype(jnp.uint8),
        owner_player=jnp.where(
            appended_obligation_valid,
            source_obligation_owner[selected_obligation_source],
            result.obligations.owner_player,
        ).astype(jnp.int8),
        focus_card_id=jnp.where(
            appended_obligation_valid,
            source_focus[selected_obligation_source],
            result.obligations.focus_card_id,
        ).astype(jnp.int8),
        focus_identity_mask=jnp.where(
            appended_obligation_valid,
            source_identity_mask[selected_obligation_source],
            result.obligations.focus_identity_mask,
        ).astype(jnp.uint32),
        candidate_count=jnp.where(
            appended_obligation_valid,
            selected_obligation_candidate_count,
            result.obligations.candidate_count,
        ).astype(jnp.int8),
        current_candidate_index=jnp.where(
            appended_obligation_valid,
            selected_obligation_candidate_index,
            result.obligations.current_candidate_index,
        ).astype(jnp.int8),
        candidate_card_ids=jnp.where(
            appended_obligation_valid[:, None]
            & (
                jnp.arange(MAX_HAND_SIZE)[None, :]
                < selected_obligation_candidate_count[:, None]
            ),
            selected_obligation_candidates,
            result.obligations.candidate_card_ids,
        ).astype(jnp.int8),
        candidate_identity_masks=jnp.where(
            appended_obligation_valid[:, None]
            & (
                jnp.arange(MAX_HAND_SIZE)[None, :]
                < selected_obligation_candidate_count[:, None]
            ),
            selected_obligation_identity_mask[:, None],
            result.obligations.candidate_identity_masks,
        ).astype(jnp.uint32),
    )
    total_connection_count = existing_count + source_count
    total_obligation_count = existing_obligation_count + obligation_count
    within_capacity = (
        result.capacity_diagnostics.within_proven_capacity
        & (total_connection_count <= connections.valid.shape[0])
        & (total_obligation_count <= obligations.valid.shape[0])
    )
    capacity = result.capacity_diagnostics.replace(
        within_proven_capacity=within_capacity,
        connection_count=total_connection_count.astype(jnp.int8),
        obligation_count=total_obligation_count.astype(jnp.int8),
    )
    projected_result = result.replace(
        play_connections=connections,
        obligations=obligations,
        capacity_diagnostics=capacity,
    )
    grouped_source_valid = source_valid.reshape(
        transition_capacity,
        _MAX_HISTORICAL_FOCUS_LANES,
    )
    grouped_source_ready = (
        source_valid & (packed_target.current_prerequisite >= source_prerequisite_count)
    ).reshape(transition_capacity, _MAX_HISTORICAL_FOCUS_LANES)
    source_unconditionally_ready = jnp.any(
        grouped_source_valid,
        axis=1,
    ) & jnp.all(
        ~grouped_source_valid | grouped_source_ready,
        axis=1,
    )
    grouped_focus = source_focus.reshape(
        transition_capacity,
        _MAX_HISTORICAL_FOCUS_LANES,
    )
    ready_focus = jnp.max(
        jnp.where(grouped_source_ready, grouped_focus, jnp.int8(-1)),
        axis=1,
    )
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
        result=projected_result,
        sources=source_facts_by_transition,
        target=target_projection,
        timeline=timeline,
        ready_play_source_by_card=ready_play_source_by_card,
    )


@partial(jit, static_argnames=("transition_capacity",))
def project_historical_connections(
    boundary: PreparedReplayBoundary,
    request: HSMEvaluationRequest,
    result: HSMResult,
    disabled_source_transitions: jnp.ndarray,
    *,
    transition_capacity: int,
) -> HistoricalSemanticReplay:
    """Compile chronology and materialize the request's target boundary."""

    archive = boundary.replay
    tape = compile_historical_semantic_tape(
        boundary,
        request.target_boundary,
        disabled_source_transitions,
        transition_capacity=transition_capacity,
    )
    return project_historical_connections_at_boundary(
        tape,
        request.target_boundary,
        result,
    )


@jit
def project_obligation_notes(
    archive: ObserverReplayProjection,
    request: HSMEvaluationRequest,
    result: HSMResult,
    semantic_actor: jnp.ndarray,
) -> HSMResult:
    """Project current Prompt and Finesse candidates into profiler notes.

    Selected-action and catalogue response classifications are owned by the
    shared analyzer so both durable workflows pass through one hierarchy
    reducer. This projection retains only same-solve explanatory card notes.
    """

    obligation_axis = jnp.arange(result.obligations.valid.shape[0])
    current_index = jnp.clip(
        result.obligations.current_candidate_index, 0, MAX_HAND_SIZE - 1
    )
    candidate = current_obligation_candidate_card_ids(
        obligation_valid=result.obligations.valid,
        obligation_candidate_card_ids=result.obligations.candidate_card_ids,
        obligation_current_candidate_index=(result.obligations.current_candidate_index),
    )
    current_hand = archive.hand_card_ids[request.target_boundary, semantic_actor]
    owned = (
        result.obligations.valid
        & (result.obligations.owner_player == semantic_actor)
        & jnp.any(current_hand[None, :] == candidate[:, None], axis=1)
    )
    candidate_mask = result.obligations.candidate_identity_masks[
        obligation_axis, current_index
    ]
    slot_matches = owned[:, None] & (current_hand[None, :] == candidate[:, None])
    prompt_note = jnp.bitwise_or.reduce(
        jnp.where(
            slot_matches
            & (result.obligations.kind[:, None] == int(ObligationKind.PROMPT)),
            candidate_mask[:, None],
            jnp.uint32(0),
        ),
        axis=0,
    )
    finesse_note = jnp.bitwise_or.reduce(
        jnp.where(
            slot_matches
            & (result.obligations.kind[:, None] == int(ObligationKind.FINESSE)),
            candidate_mask[:, None],
            jnp.uint32(0),
        ),
        axis=0,
    )
    card_notes = result.card_notes.replace(
        prompt_identity_mask=prompt_note,
        finesse_identity_mask=finesse_note,
    )
    return result.replace(card_notes=card_notes)
