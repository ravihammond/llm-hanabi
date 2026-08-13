"""Fixed-shape action-license opportunities supplied to exact solving."""

from __future__ import annotations

from typing import TYPE_CHECKING

import jax.numpy as jnp
from flax import struct

from ..replay.limits import MAX_HAND_SIZE, MAX_PLAYERS
from .capacities import correlated_duplicate_predicate_count

if TYPE_CHECKING:
    from .physical_predicates import PhysicalPredicateSetOpportunities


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

    Attributes:
        valid: Owned valid value; array axes, padding, and validity align with this record's documented fixed-shape contract.
        positive: Owned positive value; array axes, padding, and validity align with this record's documented fixed-shape contract.
        kind: Owned kind value; array axes, padding, and validity align with this record's documented fixed-shape contract.
        decision_id: Owned decision id value; array axes, padding, and validity align with this record's documented fixed-shape contract.
        guard_id: Owned guard id value; array axes, padding, and validity align with this record's documented fixed-shape contract.
        source_transition_index: Owned source transition index value; array axes, padding, and validity align with this record's documented fixed-shape contract.
        required_source_count: Owned required source count value; array axes, padding, and validity align with this record's documented fixed-shape contract.
        required_source_transition_indices: Owned required source transition indices value; array axes, padding, and validity align with this record's documented fixed-shape contract.
        physical_predicate_count: Owned physical predicate count value; array axes, padding, and validity align with this record's documented fixed-shape contract.
        physical_card_ids: Owned physical card ids value; array axes, padding, and validity align with this record's documented fixed-shape contract.
        physical_identity_masks: Owned physical identity masks value; array axes, padding, and validity align with this record's documented fixed-shape contract.
        physical_predicate_set_count: Owned physical predicate set count value; array axes, padding, and validity align with this record's documented fixed-shape contract.
        physical_predicate_set_handle: Owned physical predicate set handle value; array axes, padding, and validity align with this record's documented fixed-shape contract.
        physical_predicate_set_expected: Owned physical predicate set expected value; array axes, padding, and validity align with this record's documented fixed-shape contract.
        focused_meaning_valid: Owned focused meaning valid value; array axes, padding, and validity align with this record's documented fixed-shape contract.
        focused_meaning_physical_card_id: Owned focused meaning physical card id value; array axes, padding, and validity align with this record's documented fixed-shape contract.
        focused_meaning_identity_mask: Owned focused meaning identity mask value; array axes, padding, and validity align with this record's documented fixed-shape contract.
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

    Attributes:
        focus_identity_mask: Owned focus identity mask value; array axes, padding, and validity align with this record's documented fixed-shape contract.
        set_opportunities: Owned set opportunities value; array axes, padding, and validity align with this record's documented fixed-shape contract.
        focus_card_id: Owned focus card id value; array axes, padding, and validity align with this record's documented fixed-shape contract.
        finesse_valid: Owned finesse valid value; array axes, padding, and validity align with this record's documented fixed-shape contract.
        finesse_owner: Owned finesse owner value; array axes, padding, and validity align with this record's documented fixed-shape contract.
        finesse_card_id: Owned finesse card id value; array axes, padding, and validity align with this record's documented fixed-shape contract.
        finesse_prerequisite_count: Owned finesse prerequisite count value; array axes, padding, and validity align with this record's documented fixed-shape contract.
        finesse_prerequisite_card_ids: Owned finesse prerequisite card ids value; array axes, padding, and validity align with this record's documented fixed-shape contract.
        finesse_prerequisite_identity_masks: Owned finesse prerequisite identity masks value; array axes, padding, and validity align with this record's documented fixed-shape contract.
        two_save_valid: Owned two save valid value; array axes, padding, and validity align with this record's documented fixed-shape contract.
        save_principle_valid: Owned save principle valid value; array axes, padding, and validity align with this record's documented fixed-shape contract.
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
    """Sparse classifier contributions owned by guarded clue packages.

    Attributes:
        valid: Owned valid value; array axes, padding, and validity align with this record's documented fixed-shape contract.
        positive: Owned positive value; array axes, padding, and validity align with this record's documented fixed-shape contract.
        kind: Owned kind value; array axes, padding, and validity align with this record's documented fixed-shape contract.
        action_id: Owned action id value; array axes, padding, and validity align with this record's documented fixed-shape contract.
        classifier_id: Owned classifier id value; array axes, padding, and validity align with this record's documented fixed-shape contract.
        physical_predicate_set_count: Owned physical predicate set count value; array axes, padding, and validity align with this record's documented fixed-shape contract.
        physical_predicate_set_handle: Owned physical predicate set handle value; array axes, padding, and validity align with this record's documented fixed-shape contract.
        physical_predicate_set_expected: Owned physical predicate set expected value; array axes, padding, and validity align with this record's documented fixed-shape contract.
    """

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
    """Observer-relative two-card Good Touch Violation clauses.

    Attributes:
        valid: Owned valid value; array axes, padding, and validity align with this record's documented fixed-shape contract.
        new_card_id: Owned new card id value; array axes, padding, and validity align with this record's documented fixed-shape contract.
        gotten_card_id: Owned gotten card id value; array axes, padding, and validity align with this record's documented fixed-shape contract.
        identity_mask: Owned identity mask value; array axes, padding, and validity align with this record's documented fixed-shape contract.
    """

    valid: jnp.ndarray
    new_card_id: jnp.ndarray
    gotten_card_id: jnp.ndarray
    identity_mask: jnp.ndarray


@struct.dataclass
class RootActionLicenseOpportunities:
    """Ordinary classifier rows plus sparse correlated Good Touch rows.

    Attributes:
        ordinary: Owned ordinary value; array axes, padding, and validity align with this record's documented fixed-shape contract.
        correlated_good_touch_duplicates: Owned correlated good touch duplicates value; array axes, padding, and validity align with this record's documented fixed-shape contract.
        clue_physical_semantics: Owned clue physical semantics value; array axes, padding, and validity align with this record's documented fixed-shape contract.
        guarded_clue_licenses: Owned guarded clue licenses value; array axes, padding, and validity align with this record's documented fixed-shape contract.
    """

    ordinary: ActionLicenseOpportunities
    correlated_good_touch_duplicates: CorrelatedGoodTouchDuplicateOpportunities
    clue_physical_semantics: CluePhysicalSemanticOpportunities
    guarded_clue_licenses: GuardedClueLicenseOpportunities
