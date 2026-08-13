"""Pack relationship obligations into stable bounded Action License rows."""

from __future__ import annotations

from typing import TYPE_CHECKING

import jax.numpy as jnp
from flax import struct

from ...replay.limits import (
    MAX_HAND_SIZE,
    MAX_PLAYERS,
    MAX_TRANSITIONS,
    NUM_IDENTITIES,
    STANDARD_IDENTITY_COPY_COUNTS,
)
from ...solver.capacities import license_contribution_count
from ..meaning import NUM_CLASSIFIERS, Classifier

if TYPE_CHECKING:
    pass
from ...solver.license_schema import ActionLicenseTable
from ...solver.vocabulary import (
    KnowledgeFrameKind,
    LicenseKind,
)

_FULL_IDENTITY_MASK = (1 << NUM_IDENTITIES) - 1
_RANK_ZERO_IDENTITY_MASK = sum(1 << identity for identity in range(0, 25, 5))
_FRAME_KIND_COUNT = len(KnowledgeFrameKind)
_COPY_COUNTS = jnp.asarray(STANDARD_IDENTITY_COPY_COUNTS, dtype=jnp.uint8)
_LICENSE_CONTRIBUTION_COUNT = license_contribution_count(MAX_HAND_SIZE)
_MAX_PLAY_PREREQUISITES = MAX_HAND_SIZE
_MAX_HISTORICAL_FOCUS_LANES = 5
_PHYSICAL_SEMANTIC_VARIANT_COUNT = MAX_PLAYERS + 1
from ...solver.license_opportunities import (
    GUARDED_CLUE_LICENSE_COUNT,
    ROOT_PHYSICAL_SEMANTIC_SET_COUNT,
    RootActionLicenseOpportunities,
)


@struct.dataclass
class PackedActionLicenses:
    """Canonical action-license table and its root-local prefix slices.

    Attributes:
        table: Owned table value; array axes, padding, and validity align with this record's documented fixed-shape contract.
        root_start: Owned root start value; array axes, padding, and validity align with this record's documented fixed-shape contract.
        root_count: Owned root count value; array axes, padding, and validity align with this record's documented fixed-shape contract.
    """

    table: ActionLicenseTable
    root_start: jnp.ndarray
    root_count: jnp.ndarray


def _validate_opportunity_axes(
    ordinary,
    duplicates,
    guarded,
    root_boundaries,
    action_ids_by_root,
    physical_predicate_set_ids_by_root,
) -> tuple[int, int]:
    """Validate the shared root/action geometry of sparse license carriers."""

    root_count = ordinary.valid.shape[0]
    action_count = ordinary.valid.shape[3]
    if root_boundaries.shape != (root_count,):
        raise ValueError("root boundaries must align with opportunity roots")
    if action_ids_by_root.shape != (root_count, action_count):
        raise ValueError("root action IDs must align with opportunity actions")
    if duplicates.valid.shape[:1] != (root_count,):
        raise ValueError("duplicate opportunities must align with ordinary roots")
    if duplicates.valid.shape[2] != action_count:
        raise ValueError("duplicate opportunities must align with ordinary actions")
    if guarded.valid.shape != (root_count, GUARDED_CLUE_LICENSE_COUNT):
        raise ValueError("guarded clue licenses must align with semantic roots")
    if physical_predicate_set_ids_by_root.shape != (
        root_count,
        ROOT_PHYSICAL_SEMANTIC_SET_COUNT,
    ):
        raise ValueError("physical predicate sets must align with semantic roots")
    return root_count, action_count


def _combine_root_rows(
    ordinary_rows: jnp.ndarray,
    duplicate_rows: jnp.ndarray,
    guarded_rows: jnp.ndarray,
) -> jnp.ndarray:
    """Join all sparse carriers without interleaving semantic roots."""

    root_count = ordinary_rows.shape[0]
    trailing_shape = ordinary_rows.shape[4:]
    return jnp.concatenate(
        (
            ordinary_rows.reshape((root_count, -1) + trailing_shape),
            duplicate_rows.reshape((root_count, -1) + trailing_shape),
            guarded_rows.reshape((root_count, -1) + trailing_shape),
        ),
        axis=1,
    )


def _pack_resolved_license_rows(
    resolved_valid,
    action_license_template,
    dense_valid,
    dense_root_ids,
    dense_positive,
    dense_actions,
    dense_classifiers,
    dense_decision_id,
    dense_guard_id,
    dense_kind,
    dense_physical_predicate_count,
    dense_physical_card_ids,
    dense_physical_identity_masks,
    dense_physical_predicate_set_count,
    dense_physical_predicate_set_ids,
    dense_physical_predicate_set_expected,
    root_boundaries,
    opportunity_source_transition,
    opportunity_source_id,
    opportunity_required_count,
    opportunity_required_source_ids,
    required_slot_axis,
) -> PackedActionLicenses:
    """Compact resolved root-major opportunities into the canonical table."""

    license_count = jnp.sum(resolved_valid, dtype=jnp.int32)
    license_capacity = action_license_template.valid.size
    packed_indices = jnp.nonzero(resolved_valid, size=license_capacity, fill_value=0)[0]
    license_axis = jnp.arange(license_capacity, dtype=jnp.int32)
    license_valid = license_axis < license_count
    packed_root_id = dense_root_ids.reshape(-1)[packed_indices]
    packed_source_transition = opportunity_source_transition[packed_indices]
    packed_source_id = opportunity_source_id[packed_indices]
    table = action_license_template.replace(
        count=license_count,
        valid=license_valid,
        positive=jnp.where(
            license_valid, dense_positive.reshape(-1)[packed_indices], False
        ),
        root_boundary=jnp.where(
            license_valid,
            root_boundaries[packed_root_id],
            jnp.asarray(-1, dtype=jnp.int16),
        ),
        action_id=jnp.where(
            license_valid,
            dense_actions.reshape(-1)[packed_indices],
            jnp.asarray(-1, dtype=jnp.int16),
        ).astype(jnp.int8),
        classifier_id=jnp.where(
            license_valid,
            dense_classifiers.reshape(-1)[packed_indices],
            jnp.asarray(-1, dtype=jnp.int8),
        ),
        decision_id=jnp.where(
            license_valid, dense_decision_id.reshape(-1)[packed_indices], -1
        ),
        guard_id=jnp.where(
            license_valid, dense_guard_id.reshape(-1)[packed_indices], -1
        ),
        source_id=jnp.where(
            license_valid & (packed_source_transition >= 0), packed_source_id, -1
        ),
        required_source_count=jnp.where(
            license_valid, opportunity_required_count[packed_indices], 0
        ),
        required_source_ids=jnp.where(
            license_valid[:, None]
            & (
                required_slot_axis[None, :]
                < opportunity_required_count[packed_indices, None]
            ),
            opportunity_required_source_ids[packed_indices],
            -1,
        ),
        physical_predicate_count=jnp.where(
            license_valid, dense_physical_predicate_count.reshape(-1)[packed_indices], 0
        ),
        physical_card_ids=jnp.where(
            license_valid[:, None],
            dense_physical_card_ids.reshape(-1, MAX_HAND_SIZE)[packed_indices],
            -1,
        ),
        physical_identity_masks=jnp.where(
            license_valid[:, None],
            dense_physical_identity_masks.reshape(-1, MAX_HAND_SIZE)[packed_indices],
            jnp.uint32(0),
        ),
        physical_predicate_set_count=jnp.where(
            license_valid,
            dense_physical_predicate_set_count.reshape(-1)[packed_indices],
            0,
        ),
        physical_predicate_set_ids=jnp.where(
            license_valid[:, None],
            dense_physical_predicate_set_ids.reshape(-1, MAX_HAND_SIZE)[packed_indices],
            -1,
        ),
        physical_predicate_set_expected=jnp.where(
            license_valid[:, None],
            dense_physical_predicate_set_expected.reshape(-1, MAX_HAND_SIZE)[
                packed_indices
            ],
            True,
        ),
        kind=jnp.where(
            license_valid, dense_kind.reshape(-1)[packed_indices], jnp.uint8(0)
        ),
    )
    resolved_by_root = resolved_valid.reshape(dense_valid.shape)
    root_license_count = jnp.sum(resolved_by_root, axis=1, dtype=jnp.int32)
    root_license_end = jnp.cumsum(root_license_count, dtype=jnp.int32)
    return PackedActionLicenses(
        table=table,
        root_start=root_license_end - root_license_count,
        root_count=root_license_count,
    )


def pack_action_license_opportunities(
    opportunities: RootActionLicenseOpportunities,
    *,
    action_license_template: ActionLicenseTable,
    root_boundaries: jnp.ndarray,
    action_ids_by_root: jnp.ndarray,
    source_by_transition: jnp.ndarray,
    physical_predicate_set_ids_by_root: jnp.ndarray,
) -> PackedActionLicenses:
    """Materialize sparse clauses and pack them in root-major order.

    Ordinary classifier contributions and correlated Good Touch duplicate
    clauses use different bounded carriers. This representation boundary
    converts both carriers into the public Action License schema, resolves
    their chronological Source dependencies, and preserves one contiguous
    slice per semantic root.

    Args:
        opportunities: Root-major ordinary and correlated duplicate rows.
        action_license_template: Canonically padded destination table.
        root_boundaries: Replay Boundary owned by every root.
        action_ids_by_root: Canonical Action ID for each root/action column.
        source_by_transition: Source row indexed by Canonical Transition, or
            the null sentinel when that transition has no available Source.
        physical_predicate_set_ids_by_root: Packed physical-set row for each
            root-local guarded clue opportunity.

    Returns:
        Packed table plus the start and count of each root-local slice.

    Raises:
        ValueError: If the root/action axes disagree across the inputs.
    """
    ordinary = opportunities.ordinary
    duplicates = opportunities.correlated_good_touch_duplicates
    guarded = opportunities.guarded_clue_licenses
    root_count, action_count = _validate_opportunity_axes(
        ordinary,
        duplicates,
        guarded,
        root_boundaries,
        action_ids_by_root,
        physical_predicate_set_ids_by_root,
    )
    duplicate_shape = duplicates.valid.shape
    classifier_axis = jnp.arange(NUM_CLASSIFIERS, dtype=jnp.int8)
    ordinary_classifiers = jnp.broadcast_to(
        classifier_axis[None, None, :, None], ordinary.valid.shape
    )
    duplicate_classifiers = jnp.full(
        duplicate_shape, int(Classifier.GOOD_TOUCH), dtype=jnp.int8
    )
    ordinary_actions = jnp.broadcast_to(
        action_ids_by_root[:, None, None, :], ordinary.valid.shape
    )
    duplicate_actions = jnp.broadcast_to(
        action_ids_by_root[:, None, :], duplicate_shape
    )

    duplicate_references = jnp.full(duplicate_shape, -1, dtype=jnp.int32)
    duplicate_required_sources = jnp.full(
        duplicate_shape + (MAX_HAND_SIZE,), -1, dtype=jnp.int16
    )
    safe_physical_set_handle = jnp.clip(
        ordinary.physical_predicate_set_handle, 0, ROOT_PHYSICAL_SEMANTIC_SET_COUNT - 1
    )
    root_physical_set_ids = jnp.broadcast_to(
        physical_predicate_set_ids_by_root[:, None, None, None, :],
        ordinary.physical_predicate_set_handle.shape[:-1]
        + (ROOT_PHYSICAL_SEMANTIC_SET_COUNT,),
    )
    resolved_ordinary_physical_set_ids = jnp.take_along_axis(
        root_physical_set_ids, safe_physical_set_handle, axis=-1
    )
    ordinary_physical_set_slot = (
        jnp.arange(MAX_HAND_SIZE, dtype=jnp.int32)
        < ordinary.physical_predicate_set_count[..., None]
    )
    ordinary_physical_sets_resolved = jnp.all(
        ~ordinary_physical_set_slot
        | (ordinary.physical_predicate_set_handle >= 0)
        & (resolved_ordinary_physical_set_ids >= 0),
        axis=-1,
    )
    safe_guarded_physical_set_handle = jnp.clip(
        guarded.physical_predicate_set_handle, 0, ROOT_PHYSICAL_SEMANTIC_SET_COUNT - 1
    )
    guarded_root_physical_set_ids = jnp.broadcast_to(
        physical_predicate_set_ids_by_root[:, None, :],
        guarded.physical_predicate_set_handle.shape[:-1]
        + (ROOT_PHYSICAL_SEMANTIC_SET_COUNT,),
    )
    resolved_guarded_physical_set_ids = jnp.take_along_axis(
        guarded_root_physical_set_ids, safe_guarded_physical_set_handle, axis=-1
    )
    guarded_physical_set_slot = (
        jnp.arange(MAX_HAND_SIZE, dtype=jnp.int32)
        < guarded.physical_predicate_set_count[..., None]
    )
    guarded_physical_sets_resolved = jnp.all(
        ~guarded_physical_set_slot
        | (guarded.physical_predicate_set_handle >= 0)
        & (resolved_guarded_physical_set_ids >= 0),
        axis=-1,
    )
    guarded_references = jnp.full(guarded.valid.shape, -1, dtype=jnp.int32)
    guarded_required_sources = jnp.full(
        guarded.valid.shape + (MAX_HAND_SIZE,), -1, dtype=jnp.int16
    )
    dense_valid = _combine_root_rows(ordinary.valid, duplicates.valid, guarded.valid)
    dense_positive = _combine_root_rows(
        ordinary.positive, duplicates.valid, guarded.positive
    )
    dense_kind = _combine_root_rows(
        ordinary.kind,
        jnp.full(duplicate_shape, int(LicenseKind.VIOLATION), dtype=jnp.uint8),
        guarded.kind,
    )
    dense_decision_id = _combine_root_rows(
        ordinary.decision_id, duplicate_references, guarded_references
    )
    dense_guard_id = _combine_root_rows(
        ordinary.guard_id, duplicate_references, guarded_references
    )
    dense_source_transition = _combine_root_rows(
        ordinary.source_transition_index,
        duplicate_references.astype(jnp.int16),
        guarded_references.astype(jnp.int16),
    )
    dense_required_count = _combine_root_rows(
        ordinary.required_source_count,
        jnp.zeros(duplicate_shape, dtype=jnp.int32),
        jnp.zeros(guarded.valid.shape, dtype=jnp.int32),
    )
    dense_required_transitions = _combine_root_rows(
        ordinary.required_source_transition_indices,
        duplicate_required_sources,
        guarded_required_sources,
    )
    dense_physical_predicate_count = _combine_root_rows(
        ordinary.physical_predicate_count,
        jnp.where(duplicates.valid, 2, 0).astype(jnp.int32),
        jnp.zeros(guarded.valid.shape, dtype=jnp.int32),
    )
    duplicate_physical_card_ids = (
        jnp.full(duplicate_shape + (MAX_HAND_SIZE,), -1, dtype=jnp.int32)
        .at[..., 0]
        .set(duplicates.new_card_id)
        .at[..., 1]
        .set(duplicates.gotten_card_id)
    )
    duplicate_physical_identity_masks = (
        jnp.zeros(duplicate_shape + (MAX_HAND_SIZE,), dtype=jnp.uint32)
        .at[..., 0]
        .set(duplicates.identity_mask)
        .at[..., 1]
        .set(duplicates.identity_mask)
    )
    dense_physical_card_ids = _combine_root_rows(
        ordinary.physical_card_ids,
        duplicate_physical_card_ids,
        jnp.full(guarded.valid.shape + (MAX_HAND_SIZE,), -1, dtype=jnp.int32),
    )
    dense_physical_identity_masks = _combine_root_rows(
        ordinary.physical_identity_masks,
        duplicate_physical_identity_masks,
        jnp.zeros(guarded.valid.shape + (MAX_HAND_SIZE,), dtype=jnp.uint32),
    )
    dense_physical_predicate_set_count = _combine_root_rows(
        ordinary.physical_predicate_set_count,
        jnp.zeros(duplicate_shape, dtype=jnp.int32),
        guarded.physical_predicate_set_count,
    )
    dense_physical_predicate_set_ids = _combine_root_rows(
        jnp.where(ordinary_physical_set_slot, resolved_ordinary_physical_set_ids, -1),
        jnp.full(duplicate_shape + (MAX_HAND_SIZE,), -1, dtype=jnp.int32),
        jnp.where(guarded_physical_set_slot, resolved_guarded_physical_set_ids, -1),
    )
    dense_physical_predicate_set_expected = _combine_root_rows(
        ordinary.physical_predicate_set_expected,
        jnp.ones(duplicate_shape + (MAX_HAND_SIZE,), dtype=jnp.bool_),
        guarded.physical_predicate_set_expected,
    )
    dense_classifiers = _combine_root_rows(
        ordinary_classifiers, duplicate_classifiers, guarded.classifier_id
    )
    dense_actions = _combine_root_rows(
        ordinary_actions, duplicate_actions, guarded.action_id
    )
    dense_root_ids = jnp.broadcast_to(
        jnp.arange(root_count, dtype=jnp.int16)[:, None], dense_valid.shape
    )
    opportunity_source_transition = dense_source_transition.reshape(-1)
    safe_opportunity_source = jnp.clip(
        opportunity_source_transition, 0, MAX_TRANSITIONS - 1
    )
    opportunity_source_id = source_by_transition[safe_opportunity_source]
    source_dependency_resolved = (opportunity_source_transition < 0) | (
        opportunity_source_transition < MAX_TRANSITIONS
    ) & (opportunity_source_id >= 0)
    opportunity_required_count = dense_required_count.reshape(-1)
    opportunity_required_transition = dense_required_transitions.reshape(
        -1, MAX_HAND_SIZE
    )
    required_slot_axis = jnp.arange(MAX_HAND_SIZE, dtype=jnp.int32)
    required_slot = required_slot_axis[None, :] < opportunity_required_count[:, None]
    safe_required_transition = jnp.clip(
        opportunity_required_transition, 0, MAX_TRANSITIONS - 1
    )
    opportunity_required_source_ids = source_by_transition[safe_required_transition]
    required_dependencies_resolved = (
        (opportunity_required_count >= 0)
        & (opportunity_required_count <= MAX_HAND_SIZE)
        & jnp.all(
            ~required_slot
            | (opportunity_required_transition >= 0)
            & (opportunity_required_transition < MAX_TRANSITIONS)
            & (opportunity_required_source_ids >= 0),
            axis=1,
        )
    )
    resolved_valid = (
        dense_valid.reshape(-1)
        & source_dependency_resolved
        & required_dependencies_resolved
        & _combine_root_rows(
            ordinary_physical_sets_resolved,
            jnp.ones(duplicate_shape, dtype=jnp.bool_),
            guarded_physical_sets_resolved,
        ).reshape(-1)
    )
    return _pack_resolved_license_rows(
        resolved_valid,
        action_license_template,
        dense_valid,
        dense_root_ids,
        dense_positive,
        dense_actions,
        dense_classifiers,
        dense_decision_id,
        dense_guard_id,
        dense_kind,
        dense_physical_predicate_count,
        dense_physical_card_ids,
        dense_physical_identity_masks,
        dense_physical_predicate_set_count,
        dense_physical_predicate_set_ids,
        dense_physical_predicate_set_expected,
        root_boundaries,
        opportunity_source_transition,
        opportunity_source_id,
        opportunity_required_count,
        opportunity_required_source_ids,
        required_slot_axis,
    )
