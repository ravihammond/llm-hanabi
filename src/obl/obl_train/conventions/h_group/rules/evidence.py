"""Observer-relative semantic notes and action classifications."""

from __future__ import annotations

import jax.numpy as jnp
from flax import struct

from ..replay.limits import MAX_ACTIONS
from ..solver.vocabulary import NUM_CLASSIFIERS
from .meaning import NUM_EVIDENCE_FLAGS, NUM_FOCUSED_MEANINGS


@struct.dataclass
class CardNotes:
    """Observer-relative semantic identity masks for current HSM Hand Slots.

    Attributes:
        valid: Valid current HSM Hand Slots.
        stable_card_id: Stable Card ID occupying each valid slot.
        candidate_identity_mask: Observer-possible identities for each card.
        play_identity_mask: Identities supported by the unified Play meaning.
        ready_play_identity_mask: Play identities with no unmet prerequisite.
        waiting_play_identity_mask: Play identities with ordered prerequisites.
        five_save_identity_mask: Identities supported by 5 Save.
        two_save_identity_mask: Identities supported by 2 Save.
        critical_save_identity_mask: Identities supported by Critical Save.
        prompt_identity_mask: Identities supported by a Prompt obligation.
        finesse_identity_mask: Identities supported by a Finesse obligation.
        good_touch_identity_mask: Identities supported by Good Touch.
        trash_identity_mask: Identities known to be Trash.
    """

    valid: jnp.ndarray
    stable_card_id: jnp.ndarray
    candidate_identity_mask: jnp.ndarray
    play_identity_mask: jnp.ndarray
    ready_play_identity_mask: jnp.ndarray
    waiting_play_identity_mask: jnp.ndarray
    five_save_identity_mask: jnp.ndarray
    two_save_identity_mask: jnp.ndarray
    critical_save_identity_mask: jnp.ndarray
    prompt_identity_mask: jnp.ndarray
    finesse_identity_mask: jnp.ndarray
    good_touch_identity_mask: jnp.ndarray
    trash_identity_mask: jnp.ndarray


@struct.dataclass
class ActionClassification:
    """Final, per-rule, focused-meaning, and evidence action axes.

    Attributes:
        available: Whether the perspective owns the decision boundary.
        action_valid: Valid Canonical Action IDs for the selected topology.
        final_follow_mask: Final convention-following actions.
        final_violation_mask: Final convention-violating actions.
        rule_follow_mask: Per-classifier convention-following actions.
        rule_violation_mask: Per-classifier convention-violating actions.
        focused_meaning_mask: Peer focused meanings by action.
        semantic_evidence_mask: Explanatory evidence flags by action.
        clue_focus_slot: Selected HSM Hand Slot for each legal clue, or -1.
    """

    available: jnp.ndarray
    action_valid: jnp.ndarray
    final_follow_mask: jnp.ndarray
    final_violation_mask: jnp.ndarray
    rule_follow_mask: jnp.ndarray
    rule_violation_mask: jnp.ndarray
    focused_meaning_mask: jnp.ndarray
    semantic_evidence_mask: jnp.ndarray
    clue_focus_slot: jnp.ndarray


def empty_action_classification(action_count: jnp.ndarray) -> ActionClassification:
    """Return the padded classification state for one action topology."""

    action_axis = jnp.arange(MAX_ACTIONS, dtype=jnp.int8)
    action_bool = jnp.zeros((MAX_ACTIONS,), dtype=jnp.bool_)
    return ActionClassification(
        available=jnp.asarray(False, dtype=jnp.bool_),
        action_valid=action_axis < action_count,
        final_follow_mask=action_bool,
        final_violation_mask=action_bool,
        rule_follow_mask=jnp.zeros((NUM_CLASSIFIERS, MAX_ACTIONS), dtype=jnp.bool_),
        rule_violation_mask=jnp.zeros((NUM_CLASSIFIERS, MAX_ACTIONS), dtype=jnp.bool_),
        focused_meaning_mask=jnp.zeros(
            (MAX_ACTIONS, NUM_FOCUSED_MEANINGS), dtype=jnp.bool_
        ),
        semantic_evidence_mask=jnp.zeros(
            (MAX_ACTIONS, NUM_EVIDENCE_FLAGS), dtype=jnp.bool_
        ),
        clue_focus_slot=jnp.full((MAX_ACTIONS,), -1, dtype=jnp.int8),
    )
