"""Advance, retract, and project accepted relationship Sources."""

from __future__ import annotations

import jax
import jax.numpy as jnp
from ...replay.limits import (
    MAX_BOUNDARIES,
    MAX_CARDS,
    MAX_HAND_SIZE,
    MAX_PLAYERS,
    NUM_IDENTITIES,
)
from ...replay.projection import ObserverReplayProjection
from ...replay.state import CardZone
from .identity import connection_obligation_identity
from .obligations import effective_gotten, unresolved_finesse_owner_mask
from .schema import (
    HistoricalBoundaryProjection,
    HistoricalSemanticTimeline,
    HistoricalSourceFacts,
    ObligationKind,
)

_MAX_PLAY_PREREQUISITES = MAX_HAND_SIZE
_MAX_HISTORICAL_FOCUS_LANES = 5


def successful_play_identity_outcome(
    successful_play: jnp.ndarray,
    candidate_identity_domain: jnp.ndarray,
    expected_identity: jnp.ndarray,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Return exact match/nonmatch evidence from a successful public play."""

    expected_bit = jnp.left_shift(
        jnp.uint32(1),
        jnp.clip(expected_identity, 0, NUM_IDENTITIES - 1).astype(jnp.uint32),
    )
    nonempty = candidate_identity_domain != 0
    proved_match = (
        successful_play
        & nonempty
        & ((candidate_identity_domain & ~expected_bit) == 0)
    )
    proved_nonmatch = (
        successful_play
        & nonempty
        & ((candidate_identity_domain & expected_bit) == 0)
    )
    return proved_match, proved_nonmatch


def empty_historical_source_facts() -> HistoricalSourceFacts:
    """Return padding for one historical clue source."""

    return HistoricalSourceFacts(
        relationship_id=jnp.asarray(-1, dtype=jnp.int32),
        active=jnp.asarray(False),
        play_established=jnp.asarray(False),
        good_touch_accepted=jnp.asarray(False),
        focus_card_id=jnp.asarray(-1, dtype=jnp.int8),
        focus_identity_mask=jnp.asarray(0, dtype=jnp.uint32),
        prerequisite_count=jnp.asarray(0, dtype=jnp.int16),
        prerequisite_identities=jnp.full(
            (_MAX_PLAY_PREREQUISITES,),
            -1,
            dtype=jnp.int16,
        ),
        prerequisite_kinds=jnp.zeros(
            (_MAX_PLAY_PREREQUISITES,),
            dtype=jnp.uint8,
        ),
        prerequisite_owners=jnp.full(
            (_MAX_PLAY_PREREQUISITES,),
            -1,
            dtype=jnp.int8,
        ),
        candidate_card_ids=jnp.full(
            (_MAX_PLAY_PREREQUISITES, MAX_HAND_SIZE),
            -1,
            dtype=jnp.int8,
        ),
        candidate_counts=jnp.zeros(
            (_MAX_PLAY_PREREQUISITES,),
            dtype=jnp.int8,
        ),
    )


def batch_historical_source_facts(
    source_capacity: int,
) -> HistoricalSourceFacts:
    """Return empty guarded lanes for every bounded clue transition."""

    return jax.tree.map(
        lambda value: jnp.broadcast_to(
            value,
            (
                source_capacity,
                _MAX_HISTORICAL_FOCUS_LANES,
            )
            + value.shape,
        ),
        empty_historical_source_facts(),
    )


def successful_play_by_boundary(
    archive: ObserverReplayProjection,
    transition_capacity: int,
) -> jnp.ndarray:
    """Return successful-play membership before every Replay Boundary."""

    card_axis = jnp.arange(MAX_CARDS, dtype=jnp.int16)
    played_at_transition = archive.play_successful[:transition_capacity, None] & (
        archive.transition_card_id[:transition_capacity, None] == card_axis[None, :]
    )
    return jnp.concatenate(
        (
            jnp.zeros((1, MAX_CARDS), dtype=jnp.bool_),
            jnp.cumsum(played_at_transition.astype(jnp.int8), axis=0) > 0,
        ),
        axis=0,
    )


def empty_historical_semantic_timeline(
    archive: ObserverReplayProjection,
) -> HistoricalSemanticTimeline:
    """Return the no-history geometry used by the boundary-zero executable."""

    return HistoricalSemanticTimeline(
        focus_card_id=archive.focus_card_id,
        already_gotten_before=jnp.zeros(
            (MAX_BOUNDARIES, MAX_CARDS),
            dtype=jnp.bool_,
        ),
        effective_identity_mask_before=jnp.zeros(
            (MAX_BOUNDARIES, MAX_CARDS),
            dtype=jnp.uint32,
        ),
        blocked_finesse_owner_before=jnp.zeros(
            (MAX_BOUNDARIES, MAX_PLAYERS),
            dtype=jnp.bool_,
        ),
    )


def _same_connection_semantics(
    sources: HistoricalSourceFacts,
    first_supported_lane: jnp.ndarray,
) -> jnp.ndarray:
    """Compare every Source lane with its first surviving relationship lane.

    Args:
        sources: Creation facts on ``[source, 5, ...]`` lanes.
        first_supported_lane: Reference lane index per Source.

    Returns:
        ``[source, 5]`` equality across every relationship-defining field.
    """

    source_count = sources.active.shape[0]

    def matches(values: jnp.ndarray) -> jnp.ndarray:
        gather = first_supported_lane.reshape(
            (source_count, 1) + (1,) * (values.ndim - 2)
        )
        gather = jnp.broadcast_to(gather, (source_count, 1) + values.shape[2:])
        equal = values == jnp.take_along_axis(values, gather, axis=1)
        return (
            jnp.all(equal, axis=tuple(range(2, values.ndim)))
            if values.ndim > 2
            else equal
        )

    return (
        matches(sources.prerequisite_count)
        & matches(sources.prerequisite_identities)
        & matches(sources.prerequisite_kinds)
        & matches(sources.prerequisite_owners)
        & matches(sources.candidate_card_ids)
        & matches(sources.candidate_counts)
    )


def project_historical_sources_at_boundary(
    archive: ObserverReplayProjection,
    boundary: jnp.ndarray,
    sources: HistoricalSourceFacts,
    literal_identity_masks: jnp.ndarray,
    successful_play_before: jnp.ndarray,
) -> HistoricalBoundaryProjection:
    """Advance and validate every accepted Source at one Replay Boundary.

    Args:
        archive: Privacy-filtered observer replay with public zones/fireworks.
        boundary: Scalar Replay Boundary to project.
        sources: Creation facts on ``[source_capacity, 5, ...]`` lanes.
        literal_identity_masks: ``[boundary_capacity, MAX_PLAYERS,
            MAX_CARDS]`` literal observer domains.
        successful_play_before: ``[boundary_capacity, MAX_CARDS]`` public
            successful-play mask.

    Returns:
        Source/ five-lane boundary projection. Only earlier active Sources can
        survive; relationship and obligation IDs remain their creation-time
        stable identities. Candidate progress uses public plays and
        observer-relative domains without reading hidden physical identity.
    """

    source_count = sources.active.shape[0]
    source_axis = jnp.arange(source_count, dtype=jnp.int16)
    prerequisite_axis = jnp.arange(_MAX_PLAY_PREREQUISITES, dtype=jnp.int16)
    candidate_axis = jnp.arange(MAX_HAND_SIZE, dtype=jnp.int8)
    prerequisite_valid = (
        prerequisite_axis[None, None, :] < sources.prerequisite_count[:, :, None]
    )
    prerequisite_identity = sources.prerequisite_identities
    safe_prerequisite_identity = jnp.clip(
        prerequisite_identity,
        0,
        NUM_IDENTITIES - 1,
    )
    prerequisite_color = safe_prerequisite_identity // 5
    prerequisite_rank = safe_prerequisite_identity % 5
    prerequisite_fulfilled = (
        archive.fireworks[boundary, prerequisite_color] > prerequisite_rank
    )

    candidate_valid = (
        candidate_axis[None, None, None, :] < sources.candidate_counts[:, :, :, None]
    )
    candidate_cards = sources.candidate_card_ids
    safe_candidate_cards = jnp.clip(candidate_cards, 0, MAX_CARDS - 1)
    candidate_in_hand = archive.card_zone[boundary, safe_candidate_cards] == int(
        CardZone.HAND
    )
    candidate_identity_domain = archive.card_identity_mask[safe_candidate_cards]
    candidate_successful_play = successful_play_before[
        boundary,
        safe_candidate_cards,
    ]
    _, successful_nonmatching = successful_play_identity_outcome(
        candidate_successful_play,
        candidate_identity_domain,
        prerequisite_identity[:, :, :, None],
    )
    successful_nonmatching &= candidate_valid
    current_candidate_index_by_prerequisite = jnp.min(
        jnp.where(
            candidate_valid & ~successful_nonmatching,
            candidate_axis[None, None, None, :],
            MAX_HAND_SIZE,
        ),
        axis=3,
    )
    safe_candidate_index = jnp.clip(
        current_candidate_index_by_prerequisite,
        0,
        MAX_HAND_SIZE - 1,
    )
    current_candidate_exists = (
        current_candidate_index_by_prerequisite < sources.candidate_counts
    )
    current_candidate_by_prerequisite = jnp.take_along_axis(
        candidate_cards,
        safe_candidate_index[:, :, :, None],
        axis=3,
    )[:, :, :, 0]
    current_candidate_identity_domain = jnp.take_along_axis(
        candidate_identity_domain,
        safe_candidate_index[:, :, :, None],
        axis=3,
    )[:, :, :, 0]
    current_candidate_successful_play = jnp.take_along_axis(
        candidate_successful_play,
        safe_candidate_index[:, :, :, None],
        axis=3,
    )[:, :, :, 0]
    current_candidate_by_prerequisite = jnp.where(
        current_candidate_exists,
        current_candidate_by_prerequisite,
        jnp.int8(-1),
    )
    current_candidate_in_hand = (
        jnp.take_along_axis(
            candidate_in_hand,
            safe_candidate_index[:, :, :, None],
            axis=3,
        )[:, :, :, 0]
        & current_candidate_exists
    )
    safe_current_candidate = jnp.clip(
        current_candidate_by_prerequisite,
        0,
        MAX_CARDS - 1,
    )
    current_candidate_owner = archive.card_owner_seat[
        boundary,
        safe_current_candidate,
    ]
    safe_current_candidate_owner = jnp.clip(
        current_candidate_owner,
        0,
        MAX_PLAYERS - 1,
    )
    prerequisite_bits = jnp.left_shift(
        jnp.uint32(1),
        safe_prerequisite_identity.astype(jnp.uint32),
    )
    current_candidate_still_possible = (
        literal_identity_masks[
            boundary,
            safe_current_candidate_owner,
            safe_current_candidate,
        ]
        & prerequisite_bits
        != 0
    )
    current_candidate_supported = (
        current_candidate_in_hand
        & (current_candidate_owner == sources.prerequisite_owners)
        & current_candidate_still_possible
    )
    (
        current_candidate_played_correctly,
        _,
    ) = successful_play_identity_outcome(
        current_candidate_successful_play,
        current_candidate_identity_domain,
        prerequisite_identity,
    )
    current_candidate_played_correctly &= (
        current_candidate_exists & prerequisite_fulfilled
    )
    every_prerequisite_supported = jnp.all(
        ~prerequisite_valid
        | current_candidate_supported
        | current_candidate_played_correctly,
        axis=2,
    )
    safe_focus = jnp.clip(sources.focus_card_id, 0, MAX_CARDS - 1)
    focus_in_hand = archive.card_zone[boundary, safe_focus] == int(CardZone.HAND)
    raw_connection_supported = (
        sources.active
        & sources.play_established
        & sources.good_touch_accepted
        & (source_axis[:, None] < boundary)
        & focus_in_hand
        & every_prerequisite_supported
    )

    # A hidden focus may support several distinct connection meanings. Until
    # public response chronology distinguishes them, only a semantically
    # identical group can be projected as one concrete connection. A played
    # source candidate is lane-local evidence and admits exactly the meanings
    # that owned that response; this is what disambiguates a fulfilled Finesse
    # without choosing the focus's hidden physical identity.
    lane_count = _MAX_HISTORICAL_FOCUS_LANES
    grouped_possible = (
        sources.active & sources.play_established & sources.good_touch_accepted
    )
    grouped_supported = raw_connection_supported
    lane_axis = jnp.arange(lane_count, dtype=jnp.int8)
    first_supported_lane = jnp.min(
        jnp.where(grouped_supported, lane_axis[None, :], lane_count),
        axis=1,
    )
    safe_first_supported_lane = jnp.clip(
        first_supported_lane,
        0,
        lane_count - 1,
    )

    same_semantics = _same_connection_semantics(
        sources,
        safe_first_supported_lane,
    )
    every_possible_lane_supported = jnp.all(
        ~grouped_possible | grouped_supported,
        axis=1,
    )
    all_supported_semantics_equal = (
        jnp.any(grouped_possible, axis=1)
        & every_possible_lane_supported
        & jnp.all(~grouped_possible | same_semantics, axis=1)
    )
    response_observed = jnp.any(
        candidate_valid & candidate_successful_play,
        axis=(2, 3),
    )
    representative_lane = lane_axis[None, :] == first_supported_lane[:, None]
    selected_lane = grouped_supported & jnp.where(
        all_supported_semantics_equal[:, None],
        representative_lane,
        response_observed,
    )
    connection_supported = selected_lane
    grouped_focus_masks = sources.focus_identity_mask
    equivalent_focus_mask = jnp.bitwise_or.reduce(
        jnp.where(grouped_supported, grouped_focus_masks, jnp.uint32(0)),
        axis=1,
    )
    projected_focus_identity_mask = jnp.where(
        all_supported_semantics_equal[:, None] & representative_lane,
        equivalent_focus_mask[:, None],
        grouped_focus_masks,
    )
    projected_focus_identity_mask = jnp.where(
        connection_supported,
        projected_focus_identity_mask,
        jnp.uint32(0),
    )
    current_prerequisite = jnp.min(
        jnp.where(
            prerequisite_valid & ~prerequisite_fulfilled,
            prerequisite_axis[None, None, :],
            _MAX_PLAY_PREREQUISITES,
        ),
        axis=2,
    )
    safe_current_prerequisite = jnp.clip(
        current_prerequisite,
        0,
        _MAX_PLAY_PREREQUISITES - 1,
    )
    obligation_valid = connection_supported & (
        current_prerequisite < sources.prerequisite_count
    )
    obligation_kind = jnp.take_along_axis(
        sources.prerequisite_kinds,
        safe_current_prerequisite[:, :, None],
        axis=2,
    )[:, :, 0]
    obligation_owner = jnp.take_along_axis(
        sources.prerequisite_owners,
        safe_current_prerequisite[:, :, None],
        axis=2,
    )[:, :, 0]
    obligation_candidates = jnp.take_along_axis(
        sources.candidate_card_ids,
        safe_current_prerequisite[:, :, None, None],
        axis=2,
    )[:, :, 0]
    obligation_candidate_count = jnp.take_along_axis(
        sources.candidate_counts,
        safe_current_prerequisite[:, :, None],
        axis=2,
    )[:, :, 0]
    obligation_candidate_index = jnp.take_along_axis(
        current_candidate_index_by_prerequisite,
        safe_current_prerequisite[:, :, None],
        axis=2,
    )[:, :, 0]
    obligation_candidate_card = jnp.take_along_axis(
        current_candidate_by_prerequisite,
        safe_current_prerequisite[:, :, None],
        axis=2,
    )[:, :, 0]
    return HistoricalBoundaryProjection(
        relationship_id=sources.relationship_id,
        connection_supported=connection_supported,
        focus_identity_mask=projected_focus_identity_mask,
        current_prerequisite=current_prerequisite,
        obligation_id=connection_obligation_identity(
            sources.relationship_id, current_prerequisite
        ),
        obligation_valid=obligation_valid,
        obligation_kind=obligation_kind,
        obligation_owner=obligation_owner,
        candidate_card_ids=obligation_candidates,
        candidate_count=obligation_candidate_count,
        current_candidate_index=obligation_candidate_index,
        current_candidate_card_id=obligation_candidate_card,
        current_candidate_card_ids_by_prerequisite=jnp.where(
            prerequisite_valid & current_candidate_exists,
            current_candidate_by_prerequisite,
            jnp.int8(-1),
        ),
    )


def effective_geometry_from_projection(
    literal_gotten: jnp.ndarray,
    sources: HistoricalSourceFacts,
    projection: HistoricalBoundaryProjection,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Project only lane-independent obligations into hand geometry.

    Historical connection rows remain guarded by focused-identity lanes. The
    unguarded focus/chop/finesse-position timeline may consume an obligation
    only when every surviving meaning for its source agrees on the current
    Stable Card, kind, and identity. This prevents facts from incompatible
    lanes being existentially combined into a history no observer world owns.

    Args:
        literal_gotten: Literal clue-touch membership by Stable Card ID.
        sources: Guarded source-lane facts.
        projection: Lane-local survival state at one Replay Boundary.

    Returns:
        Canonical already-gotten membership, effective identity masks, and
        universally blocked Finesse-owner membership.
    """

    safe_prerequisite = jnp.clip(
        projection.current_prerequisite,
        0,
        _MAX_PLAY_PREREQUISITES - 1,
    )
    identity = jnp.take_along_axis(
        sources.prerequisite_identities,
        safe_prerequisite[:, :, None],
        axis=2,
    )[:, :, 0]
    identity_bits = jnp.left_shift(
        jnp.uint32(1),
        jnp.clip(identity, 0, NUM_IDENTITIES - 1).astype(jnp.uint32),
    )
    lane_count = _MAX_HISTORICAL_FOCUS_LANES
    source_count = sources.active.shape[0]
    selected = projection.connection_supported
    lane_axis = jnp.arange(lane_count, dtype=jnp.int8)
    first_selected_lane = jnp.min(
        jnp.where(selected, lane_axis[None, :], lane_count),
        axis=1,
    )
    safe_first_selected_lane = jnp.clip(
        first_selected_lane,
        0,
        lane_count - 1,
    )

    def selected_reference(values: jnp.ndarray) -> tuple[jnp.ndarray, jnp.ndarray]:
        """Return grouped lanes and the first supported lane per Source."""

        grouped = values
        gather_index = safe_first_selected_lane.reshape(
            (source_count, 1) + (1,) * (grouped.ndim - 2)
        )
        gather_index = jnp.broadcast_to(
            gather_index,
            (source_count, 1) + grouped.shape[2:],
        )
        reference = jnp.take_along_axis(grouped, gather_index, axis=1)
        return grouped, reference[:, 0]

    grouped_obligation_valid, reference_obligation_valid = selected_reference(
        projection.obligation_valid
    )
    grouped_kind, reference_kind = selected_reference(projection.obligation_kind)
    grouped_owner, reference_owner = selected_reference(projection.obligation_owner)
    grouped_card, reference_card = selected_reference(
        projection.current_candidate_card_id
    )
    grouped_identity_bits, reference_identity_bit = selected_reference(identity_bits)
    lane_agrees = (
        grouped_obligation_valid
        & (grouped_kind == reference_kind[:, None])
        & (grouped_owner == reference_owner[:, None])
        & (grouped_card == reference_card[:, None])
        & (grouped_identity_bits == reference_identity_bit[:, None])
    )
    unconditional_obligation = (
        jnp.any(selected, axis=1)
        & reference_obligation_valid
        & jnp.all(~selected | lane_agrees, axis=1)
    )
    candidate_card_ids = (
        jnp.full(
            (source_count, MAX_HAND_SIZE),
            -1,
            dtype=jnp.int8,
        )
        .at[:, 0]
        .set(reference_card)
    )
    already_gotten = effective_gotten(
        literal_gotten,
        obligation_valid=unconditional_obligation,
        obligation_kind=reference_kind,
        obligation_candidate_card_ids=candidate_card_ids,
        obligation_current_candidate_index=jnp.zeros(
            (source_count,),
            dtype=jnp.int8,
        ),
    )
    card_axis = jnp.arange(MAX_CARDS, dtype=jnp.int16)
    effective_identity_mask = jnp.bitwise_or.reduce(
        jnp.where(
            unconditional_obligation[:, None]
            & (reference_card[:, None] == card_axis[None, :]),
            reference_identity_bit[:, None],
            jnp.uint32(0),
        ),
        axis=0,
    )
    blocked_finesse_owner = unresolved_finesse_owner_mask(
        unconditional_obligation,
        reference_kind,
        reference_owner,
    )
    return already_gotten, effective_identity_mask, blocked_finesse_owner
