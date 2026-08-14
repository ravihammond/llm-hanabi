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
        valid: Rows containing an emitted classifier contribution.
        positive: Whether each row asserts rather than retracts its contribution.
        kind: Follow or Violation license kind for each row.
        decision_id: Optional exact-search Decision guarding each contribution.
        guard_id: Optional semantic Guard reference before program compilation.
        source_transition_index: Chronological Source transition for each row.
        required_source_count: Valid prefix length on each required-Source axis.
        required_source_transition_indices: Source transitions that must remain active.
        physical_predicate_count: Valid direct physical atom count per row.
        physical_card_ids: Stable Cards referenced by the direct physical atoms.
        physical_identity_masks: Required identity masks aligned with those cards.
        physical_predicate_set_count: Number of shared predicate sets per row.
        physical_predicate_set_handle: Root-local handles of the shared sets.
        physical_predicate_set_expected: Required truth aligned with each handle.
        focused_meaning_valid: Whether the row carries a focused clue meaning.
        focused_meaning_physical_card_id: Stable Card focused by that meaning.
        focused_meaning_identity_mask: Candidate identities asserted for the focus.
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
        focus_identity_mask: Candidate identity represented by each clue branch.
        set_opportunities: Signed physical clauses for every branch variant.
        focus_card_id: Stable Card serving as each branch's clue focus.
        finesse_valid: Whether an owner-specific branch establishes Finesse.
        finesse_owner: Seat expected to provide the Finesse response.
        finesse_card_id: Stable Card expected to satisfy that response.
        finesse_prerequisite_count: Valid ordered prerequisite count per branch.
        finesse_prerequisite_card_ids: Stable Cards required before the response.
        finesse_prerequisite_identity_masks: Identities aligned with prerequisites.
        two_save_valid: Whether the visible-copy branch establishes Two Save.
        save_principle_valid: Whether the branch establishes Save Principle.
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
        valid: Sparse rows containing a guarded clue contribution.
        positive: Whether each row asserts rather than retracts a classifier.
        kind: Follow or Violation license kind for the contribution.
        action_id: Canonical Action ID classified by each row.
        classifier_id: Stable H-Group classifier receiving the contribution.
        physical_predicate_set_count: Number of branch predicates in the guard.
        physical_predicate_set_handle: Root-local handles of those predicates.
        physical_predicate_set_expected: Required truth aligned with each handle.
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
        valid: Clauses grounded by both referenced cards.
        new_card_id: Newly touched Stable Card in each duplicate clause.
        gotten_card_id: Already-gotten Stable Card correlated with the new card.
        identity_mask: Singleton identity that both cards may share.
    """

    valid: jnp.ndarray
    new_card_id: jnp.ndarray
    gotten_card_id: jnp.ndarray
    identity_mask: jnp.ndarray


@struct.dataclass
class RootActionLicenseOpportunities:
    """Ordinary classifier rows plus sparse correlated Good Touch rows.

    Attributes:
        ordinary: Dense unguarded classifier contributions for the root.
        correlated_good_touch_duplicates: Two-card duplicate clauses for Good Touch.
        clue_physical_semantics: Shared signed physical conditions for clue meanings.
        guarded_clue_licenses: Sparse classifier rows guarded by those conditions.
    """

    ordinary: ActionLicenseOpportunities
    correlated_good_touch_duplicates: CorrelatedGoodTouchDuplicateOpportunities
    clue_physical_semantics: CluePhysicalSemanticOpportunities
    guarded_clue_licenses: GuardedClueLicenseOpportunities
