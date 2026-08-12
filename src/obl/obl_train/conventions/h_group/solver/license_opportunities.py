"""Fixed-shape action-license opportunities supplied to exact solving."""

from __future__ import annotations

from typing import TYPE_CHECKING

import jax.numpy as jnp
from flax import struct

from .._runtime_shapes import correlated_duplicate_predicate_count
from ..replay.limits import MAX_HAND_SIZE, MAX_PLAYERS

if TYPE_CHECKING:
    from ..physical_semantics import PhysicalPredicateSetOpportunities


MAX_HISTORICAL_FOCUS_LANES = 5
PHYSICAL_SEMANTIC_VARIANT_COUNT = MAX_PLAYERS + 1
TWO_SAVE_PHYSICAL_SEMANTIC_VARIANT = MAX_PLAYERS
ROOT_PHYSICAL_SEMANTIC_SET_COUNT = (
    MAX_HISTORICAL_FOCUS_LANES * PHYSICAL_SEMANTIC_VARIANT_COUNT
)
GUARDED_CLUE_LICENSE_ROWS_PER_SET = 3
GUARDED_CLUE_LICENSE_COUNT = (
    ROOT_PHYSICAL_SEMANTIC_SET_COUNT * GUARDED_CLUE_LICENSE_ROWS_PER_SET
)
CORRELATED_DUPLICATE_PREDICATE_COUNT = correlated_duplicate_predicate_count(
    MAX_PLAYERS,
    MAX_HAND_SIZE,
)


@struct.dataclass
class ActionLicenseOpportunities:
    """Dense canonical Follow/Violation rows before fixed-prefix packing.

    The leading axis contains bounded assertion/retraction contributions,
    followed by classifier and Canonical Action. Current-root and
    historical-root compilation both consume this exact carrier.
    """

    valid: jnp.ndarray
    positive: jnp.ndarray
    kind: jnp.ndarray
    decision_id: jnp.ndarray
    guard_id: jnp.ndarray
    source_transition_index: jnp.ndarray
    required_source_count: jnp.ndarray
    required_source_transition_indices: jnp.ndarray
    physical_predicate_count: jnp.ndarray
    physical_card_ids: jnp.ndarray
    physical_identity_masks: jnp.ndarray
    physical_predicate_set_count: jnp.ndarray
    physical_predicate_set_handle: jnp.ndarray
    physical_predicate_set_expected: jnp.ndarray
    focused_meaning_valid: jnp.ndarray
    focused_meaning_physical_card_id: jnp.ndarray
    focused_meaning_identity_mask: jnp.ndarray


@struct.dataclass
class CluePhysicalSemanticOpportunities:
    """Canonical guarded meaning packages for one clue branch.

    The first axis is the five identities compatible with the literal clue.
    The second axis uses player seats for owner-specific Finesse uniqueness
    and one final slot for visible-copy 2-Save. Every valid package owns one
    physical predicate set and all downstream semantic rows reuse that set.
    """

    focus_identity_mask: jnp.ndarray
    set_opportunities: PhysicalPredicateSetOpportunities
    focus_card_id: jnp.ndarray
    finesse_valid: jnp.ndarray
    finesse_owner: jnp.ndarray
    finesse_card_id: jnp.ndarray
    finesse_prerequisite_count: jnp.ndarray
    finesse_prerequisite_card_ids: jnp.ndarray
    finesse_prerequisite_identity_masks: jnp.ndarray
    two_save_valid: jnp.ndarray
    save_principle_valid: jnp.ndarray


@struct.dataclass
class GuardedClueLicenseOpportunities:
    """Sparse classifier contributions owned by guarded clue packages."""

    valid: jnp.ndarray
    positive: jnp.ndarray
    kind: jnp.ndarray
    action_id: jnp.ndarray
    classifier_id: jnp.ndarray
    physical_predicate_set_count: jnp.ndarray
    physical_predicate_set_handle: jnp.ndarray
    physical_predicate_set_expected: jnp.ndarray


@struct.dataclass
class CorrelatedGoodTouchDuplicateOpportunities:
    """Observer-relative two-card Good Touch Violation clauses."""

    valid: jnp.ndarray
    new_card_id: jnp.ndarray
    gotten_card_id: jnp.ndarray
    identity_mask: jnp.ndarray


@struct.dataclass
class RootActionLicenseOpportunities:
    """Ordinary classifier rows plus sparse correlated Good Touch rows."""

    ordinary: ActionLicenseOpportunities
    correlated_good_touch_duplicates: CorrelatedGoodTouchDuplicateOpportunities
    clue_physical_semantics: CluePhysicalSemanticOpportunities
    guarded_clue_licenses: GuardedClueLicenseOpportunities
