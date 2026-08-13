"""Compile guarded Finesse relationships and their semantic references."""

from __future__ import annotations

from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp
from flax import struct

from ...projections.semantic import HSMResult
from ...replay.limits import (
    MAX_CARDS,
    MAX_HAND_SIZE,
    MAX_PLAYERS,
    MAX_TRANSITIONS,
    NUM_IDENTITIES,
    STANDARD_IDENTITY_COPY_COUNTS,
)
from ...replay.projection import HSMEvaluationRequest, ObserverReplayProjection
from ...replay.state import CardZone
from ...solver.capacities import license_contribution_count
from .state import ObligationKind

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
from ...solver.knowledge_plan import CompiledCluePhysicalSemantics
from .projection import pack_public_play_prerequisites


def mask_invalid_projected_rows(tree, padding, row_valid):
    """Replace every invalid projected carrier row with canonical padding.

    Projection can make a connection or obligation invalid even though its
    base semantic carrier was valid. Replacing only the validity bit and
    identity masks would leave source, provenance, focus, count, and child
    metadata behind on an invalid row. The host contract correctly rejects
    that state, so all row-owned fields must be selected from the empty
    carrier together.
    """

    return jax.tree_util.tree_map(
        lambda value, empty: jnp.where(
            row_valid.reshape((row_valid.size,) + (1,) * (value.ndim - 1)),
            value,
            empty,
        ),
        tree,
        padding,
    )


@struct.dataclass
class GuardedSemanticRowReferences:
    """Canonical semantic guard aligned with one fixed-capacity row table.

    Attributes:
        predicate_set_count: Owned predicate set count value; array axes, padding, and validity align with this record's documented fixed-shape contract.
        predicate_set_ids: Owned predicate set ids value; array axes, padding, and validity align with this record's documented fixed-shape contract.
        predicate_set_expected: Owned predicate set expected value; array axes, padding, and validity align with this record's documented fixed-shape contract.
        predicate_source_transition: Owned predicate source transition value; array axes, padding, and validity align with this record's documented fixed-shape contract.
        formula_id: Owned formula id value; array axes, padding, and validity align with this record's documented fixed-shape contract.
        formula_expected: Owned formula expected value; array axes, padding, and validity align with this record's documented fixed-shape contract.
    """

    predicate_set_count: jnp.ndarray
    predicate_set_ids: jnp.ndarray
    predicate_set_expected: jnp.ndarray
    predicate_source_transition: jnp.ndarray
    formula_id: jnp.ndarray
    formula_expected: jnp.ndarray


@struct.dataclass
class GuardedResultSemanticReferences:
    """Canonical guards for compiler-augmented result relationships.

    Attributes:
        connections: Owned connections value; array axes, padding, and validity align with this record's documented fixed-shape contract.
        obligations: Owned obligations value; array axes, padding, and validity align with this record's documented fixed-shape contract.
    """

    connections: GuardedSemanticRowReferences
    obligations: GuardedSemanticRowReferences


def _guarded_semantic_row_references(
    capacity: int,
    predicate_width: int = MAX_HAND_SIZE,
) -> GuardedSemanticRowReferences:
    """Return empty canonical guard storage for one semantic row table."""

    predicate_shape = (capacity, predicate_width)
    return GuardedSemanticRowReferences(
        predicate_set_count=jnp.zeros((capacity,), dtype=jnp.int32),
        predicate_set_ids=jnp.full(predicate_shape, -1, dtype=jnp.int32),
        predicate_set_expected=jnp.ones(predicate_shape, dtype=jnp.bool_),
        predicate_source_transition=jnp.full(
            predicate_shape,
            -1,
            dtype=jnp.int16,
        ),
        formula_id=jnp.full((capacity,), -1, dtype=jnp.int32),
        formula_expected=jnp.ones((capacity,), dtype=jnp.bool_),
    )


def append_guarded_finesse_relationships(
    result: HSMResult,
    semantics: CompiledCluePhysicalSemantics,
    root_valid: jnp.ndarray,
    source_transition_by_root: jnp.ndarray,
) -> tuple[HSMResult, GuardedResultSemanticReferences]:
    """Append every root's owner-specific conditional Finesse relationship.

    Args:
        result: Base semantic projection for the selected root.
        semantics: Packed guarded clue metadata for every semantic root.
        root_valid: Semantic roots available at the selected Replay Boundary.
        source_transition_by_root: Canonical Transition owned by every root.

    Returns:
        Augmented result plus physical-set IDs aligned with added relationship
        rows. Overflow is all-or-nothing and marks result capacity invalid.
    """

    root_count = semantics.finesse_valid.shape[0]
    if root_valid.shape != (root_count,):
        raise ValueError("guarded Finesse root mask must align with semantics")
    if source_transition_by_root.shape != (root_count,):
        raise ValueError("guarded Finesse sources must align with semantics")

    alternative_valid = (semantics.finesse_valid & root_valid[:, None, None]).reshape(
        -1
    )
    alternative_count = jnp.sum(alternative_valid, dtype=jnp.int32)
    connection_capacity = result.play_connections.valid.size
    obligation_capacity = result.obligations.valid.size
    existing_connection_count = jnp.sum(
        result.play_connections.valid,
        dtype=jnp.int32,
    )
    existing_obligation_count = jnp.sum(
        result.obligations.valid,
        dtype=jnp.int32,
    )
    within_capacity = (
        existing_connection_count + alternative_count <= connection_capacity
    ) & (existing_obligation_count + alternative_count <= obligation_capacity)
    packed_alternative = jnp.nonzero(
        alternative_valid,
        size=connection_capacity,
        fill_value=0,
    )[0]
    alternative_axis = jnp.arange(connection_capacity, dtype=jnp.int32)
    append_valid = within_capacity & (alternative_axis < alternative_count)
    alternatives_per_root = _MAX_HISTORICAL_FOCUS_LANES * MAX_PLAYERS
    root_id = packed_alternative // alternatives_per_root
    root_alternative = packed_alternative % alternatives_per_root
    lane = root_alternative // MAX_PLAYERS
    owner = root_alternative % MAX_PLAYERS
    source_transition = source_transition_by_root[root_id]
    connection_row = existing_connection_count + alternative_axis
    obligation_row = existing_obligation_count + alternative_axis
    focus_identity_mask = semantics.focus_identity_mask[root_id, lane]
    prerequisite_count = semantics.finesse_prerequisite_count[root_id, lane, owner]
    internal_prerequisite_cards = semantics.finesse_prerequisite_card_ids[
        root_id, lane, owner
    ]
    internal_prerequisite_masks = semantics.finesse_prerequisite_identity_masks[
        root_id, lane, owner
    ]
    internal_prerequisite_identity = jnp.argmax(
        (
            internal_prerequisite_masks[..., None]
            & jnp.left_shift(
                jnp.uint32(1),
                jnp.arange(NUM_IDENTITIES, dtype=jnp.uint32),
            )[None, :]
        )
        != 0,
        axis=-1,
    ).astype(jnp.int16)
    prerequisite_cards, prerequisite_masks = pack_public_play_prerequisites(
        internal_prerequisite_cards,
        internal_prerequisite_identity,
        prerequisite_count,
    )
    provenance_id = (
        source_transition.astype(jnp.int32) * connection_capacity + packed_alternative
    ).astype(jnp.int16)
    connections = result.play_connections.replace(
        valid=result.play_connections.valid.at[connection_row].set(
            append_valid,
            mode="drop",
        ),
        source_transition_index=(
            result.play_connections.source_transition_index.at[connection_row].set(
                jnp.where(append_valid, source_transition, -1).astype(jnp.int16),
                mode="drop",
            )
        ),
        available_from_boundary=(
            result.play_connections.available_from_boundary.at[connection_row].set(
                jnp.where(append_valid, source_transition + 1, -1).astype(jnp.int16),
                mode="drop",
            )
        ),
        provenance_id=result.play_connections.provenance_id.at[connection_row].set(
            jnp.where(append_valid, provenance_id, -1),
            mode="drop",
        ),
        focus_card_id=result.play_connections.focus_card_id.at[connection_row].set(
            jnp.where(
                append_valid,
                semantics.focus_card_id[root_id],
                -1,
            ).astype(jnp.int8),
            mode="drop",
        ),
        focus_identity_mask=(
            result.play_connections.focus_identity_mask.at[connection_row].set(
                jnp.where(append_valid, focus_identity_mask, jnp.uint32(0)),
                mode="drop",
            )
        ),
        prerequisite_count=(
            result.play_connections.prerequisite_count.at[connection_row].set(
                jnp.where(append_valid, prerequisite_count, 0).astype(jnp.int8),
                mode="drop",
            )
        ),
        prerequisite_card_ids=(
            result.play_connections.prerequisite_card_ids.at[connection_row].set(
                jnp.where(append_valid[:, None], prerequisite_cards, -1),
                mode="drop",
            )
        ),
        prerequisite_identity_masks=(
            result.play_connections.prerequisite_identity_masks.at[connection_row].set(
                jnp.where(
                    append_valid[:, None],
                    prerequisite_masks,
                    jnp.uint32(0),
                ),
                mode="drop",
            )
        ),
    )
    candidate_card = semantics.finesse_card_id[root_id, lane, owner]
    candidate_identity_mask = internal_prerequisite_masks[:, 0]
    obligations = result.obligations.replace(
        valid=result.obligations.valid.at[obligation_row].set(
            append_valid,
            mode="drop",
        ),
        source_transition_index=(
            result.obligations.source_transition_index.at[obligation_row].set(
                jnp.where(append_valid, source_transition, -1).astype(jnp.int16),
                mode="drop",
            )
        ),
        available_from_boundary=(
            result.obligations.available_from_boundary.at[obligation_row].set(
                jnp.where(append_valid, source_transition + 1, -1).astype(jnp.int16),
                mode="drop",
            )
        ),
        provenance_id=result.obligations.provenance_id.at[obligation_row].set(
            jnp.where(append_valid, provenance_id, -1),
            mode="drop",
        ),
        kind=result.obligations.kind.at[obligation_row].set(
            jnp.where(append_valid, int(ObligationKind.FINESSE), 0).astype(jnp.uint8),
            mode="drop",
        ),
        owner_player=result.obligations.owner_player.at[obligation_row].set(
            jnp.where(
                append_valid,
                semantics.finesse_owner[root_id, lane, owner],
                -1,
            ).astype(jnp.int8),
            mode="drop",
        ),
        focus_card_id=result.obligations.focus_card_id.at[obligation_row].set(
            jnp.where(
                append_valid,
                semantics.focus_card_id[root_id],
                -1,
            ).astype(jnp.int8),
            mode="drop",
        ),
        focus_identity_mask=(
            result.obligations.focus_identity_mask.at[obligation_row].set(
                jnp.where(append_valid, focus_identity_mask, jnp.uint32(0)),
                mode="drop",
            )
        ),
        candidate_count=result.obligations.candidate_count.at[obligation_row].set(
            append_valid.astype(jnp.int8),
            mode="drop",
        ),
        current_candidate_index=(
            result.obligations.current_candidate_index.at[obligation_row].set(
                jnp.where(append_valid, 0, -1).astype(jnp.int8),
                mode="drop",
            )
        ),
        candidate_card_ids=(
            result.obligations.candidate_card_ids.at[obligation_row, 0].set(
                jnp.where(append_valid, candidate_card, -1).astype(jnp.int8),
                mode="drop",
            )
        ),
        candidate_identity_masks=(
            result.obligations.candidate_identity_masks.at[obligation_row, 0].set(
                jnp.where(
                    append_valid,
                    candidate_identity_mask,
                    jnp.uint32(0),
                ),
                mode="drop",
            )
        ),
    )
    set_id = semantics.predicate_set_id[root_id, lane, owner]
    connection_set_count = (
        jnp.zeros(
            (connection_capacity,),
            dtype=jnp.int32,
        )
        .at[connection_row]
        .set(append_valid.astype(jnp.int32), mode="drop")
    )
    connection_set_ids = (
        jnp.full(
            (connection_capacity, MAX_HAND_SIZE),
            -1,
            dtype=jnp.int32,
        )
        .at[connection_row, 0]
        .set(jnp.where(append_valid, set_id, -1), mode="drop")
    )
    obligation_set_count = (
        jnp.zeros(
            (obligation_capacity,),
            dtype=jnp.int32,
        )
        .at[obligation_row]
        .set(append_valid.astype(jnp.int32), mode="drop")
    )
    obligation_set_ids = (
        jnp.full(
            (obligation_capacity, MAX_HAND_SIZE),
            -1,
            dtype=jnp.int32,
        )
        .at[obligation_row, 0]
        .set(jnp.where(append_valid, set_id, -1), mode="drop")
    )
    capacity = result.capacity_diagnostics.replace(
        within_proven_capacity=(
            result.capacity_diagnostics.within_proven_capacity & within_capacity
        ),
        connection_count=(existing_connection_count + alternative_count).astype(
            jnp.int8
        ),
        obligation_count=(existing_obligation_count + alternative_count).astype(
            jnp.int8
        ),
    )
    connection_references = _guarded_semantic_row_references(connection_capacity)
    connection_references = connection_references.replace(
        predicate_set_count=connection_set_count,
        predicate_set_ids=connection_set_ids,
        predicate_source_transition=(
            connection_references.predicate_source_transition.at[connection_row, 0].set(
                jnp.where(append_valid, source_transition, -1).astype(jnp.int16),
                mode="drop",
            )
        ),
    )
    obligation_references = _guarded_semantic_row_references(obligation_capacity)
    obligation_references = obligation_references.replace(
        predicate_set_count=obligation_set_count,
        predicate_set_ids=obligation_set_ids,
        predicate_source_transition=(
            obligation_references.predicate_source_transition.at[obligation_row, 0].set(
                jnp.where(append_valid, source_transition, -1).astype(jnp.int16),
                mode="drop",
            )
        ),
    )
    return (
        result.replace(
            play_connections=connections,
            obligations=obligations,
            capacity_diagnostics=capacity,
        ),
        GuardedResultSemanticReferences(
            connections=connection_references,
            obligations=obligation_references,
        ),
    )


@struct.dataclass
class ConditionalEffectiveGeometry:
    """Surviving guarded obligations that can alter later hand geometry.

    Attributes:
        valid: Owned valid value; array axes, padding, and validity align with this record's documented fixed-shape contract.
        obligation_row: Owned obligation row value; array axes, padding, and validity align with this record's documented fixed-shape contract.
        candidate_card_id: Owned candidate card id value; array axes, padding, and validity align with this record's documented fixed-shape contract.
        candidate_identity_mask: Owned candidate identity mask value; array axes, padding, and validity align with this record's documented fixed-shape contract.
        owner_player: Owned owner player value; array axes, padding, and validity align with this record's documented fixed-shape contract.
        predicate_set_id: Owned predicate set id value; array axes, padding, and validity align with this record's documented fixed-shape contract.
        source_transition: Owned source transition value; array axes, padding, and validity align with this record's documented fixed-shape contract.
        within_capacity: Owned within capacity value; array axes, padding, and validity align with this record's documented fixed-shape contract.
    """

    valid: jnp.ndarray
    obligation_row: jnp.ndarray
    candidate_card_id: jnp.ndarray
    candidate_identity_mask: jnp.ndarray
    owner_player: jnp.ndarray
    predicate_set_id: jnp.ndarray
    source_transition: jnp.ndarray
    within_capacity: jnp.ndarray


def conditional_effective_geometry(
    archive: ObserverReplayProjection,
    request: HSMEvaluationRequest,
    result: HSMResult,
    references: GuardedResultSemanticReferences,
    disabled_source_transitions: jnp.ndarray,
) -> ConditionalEffectiveGeometry:
    """Pack guarded Prompt/Finesse candidates active before one boundary.

    The returned rows are the canonical conditional part of
    ``already_gotten(world, boundary)``. Every downstream geometry consumer
    uses these same candidate, physical-set, and Source coordinates.
    Overflow is explicit and publishes no partial prefix.
    """

    obligations = result.obligations
    safe_source = jnp.clip(
        obligations.source_transition_index,
        0,
        MAX_TRANSITIONS - 1,
    )
    safe_candidate_index = jnp.clip(
        obligations.current_candidate_index,
        0,
        MAX_HAND_SIZE - 1,
    )
    candidate_card = jnp.take_along_axis(
        obligations.candidate_card_ids,
        safe_candidate_index[:, None],
        axis=1,
    )[:, 0]
    candidate_identity_mask = jnp.take_along_axis(
        obligations.candidate_identity_masks,
        safe_candidate_index[:, None],
        axis=1,
    )[:, 0]
    safe_candidate = jnp.clip(candidate_card, 0, MAX_CARDS - 1)
    predicate_set_id = references.obligations.predicate_set_ids[:, 0]
    conditional = (
        obligations.valid
        & (obligations.source_transition_index >= 0)
        & (obligations.source_transition_index < request.target_boundary)
        & ~disabled_source_transitions[safe_source]
        & (references.obligations.predicate_set_count == 1)
        & references.obligations.predicate_set_expected[:, 0]
        & (predicate_set_id >= 0)
        & (candidate_card >= 0)
        & (
            archive.card_zone[request.target_boundary, safe_candidate]
            == int(CardZone.HAND)
        )
        & (
            archive.card_owner_seat[request.target_boundary, safe_candidate]
            == obligations.owner_player
        )
        & (archive.card_identity_mask[safe_candidate] & candidate_identity_mask != 0)
    )
    capacity = MAX_HAND_SIZE
    count = jnp.sum(conditional, dtype=jnp.int32)
    within_capacity = count <= capacity
    axis = jnp.arange(capacity, dtype=jnp.int32)
    packed_row = jnp.nonzero(
        conditional,
        size=capacity,
        fill_value=0,
    )[0]
    valid = within_capacity & (axis < count)
    return ConditionalEffectiveGeometry(
        valid=valid,
        obligation_row=packed_row,
        candidate_card_id=candidate_card[packed_row],
        candidate_identity_mask=candidate_identity_mask[packed_row],
        owner_player=obligations.owner_player[packed_row],
        predicate_set_id=predicate_set_id[packed_row],
        source_transition=obligations.source_transition_index[packed_row],
        within_capacity=within_capacity,
    )
