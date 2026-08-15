"""Compile canonical action-local Play and Discard rows before exact solving.

This module owns the three generic current-action classifiers and their two
discard explanation flags. Prompt and Finesse lifecycle behavior remains in
the relationship owner; this compiler consumes only its durable current facts.
The resulting rows become Action Licenses and semantic outputs in the one exact
solve used by selected training and profiling.
"""

from __future__ import annotations

import jax.numpy as jnp
from flax import struct

from ...replay.limits import MAX_HAND_SIZE, NUM_IDENTITIES
from ...replay.preparation import PreparedReplayBoundary
from ...replay.projection import HSMEvaluationRequest
from ..relationships.responses import ActionRelationshipFacts


@struct.dataclass
class PlayDiscardFacts:
    """Play/Discard facts emitted for one canonical action.

    Attributes:
        active: Whether the authority-legal action owns a valid current card.
        play_follow: Current play is known playable or a ready connection.
        play_violation: Current play lacks every supported response meaning.
        trash_follow: Current discard is known Trash or the ordinary chop.
        trash_violation: Current discard is neither permitted target.
        early_follow: Early Game positively licenses this discard.
        early_violation: A qualifying clue vetoes this Early Game chop discard.
        known_trash: Selected discard is known Trash in exact actor knowledge.
        chop: Selected discard occupies the stable ordinary chop slot.
    """

    active: jnp.ndarray
    play_follow: jnp.ndarray
    play_violation: jnp.ndarray
    trash_follow: jnp.ndarray
    trash_violation: jnp.ndarray
    early_follow: jnp.ndarray
    early_violation: jnp.ndarray
    known_trash: jnp.ndarray
    chop: jnp.ndarray


def classify_play_discard_action(
    boundary: PreparedReplayBoundary,
    request: HSMEvaluationRequest,
    action_id: jnp.ndarray,
    relationships: ActionRelationshipFacts,
    candidate_identity_masks: jnp.ndarray,
    qualifying_clue_remains: jnp.ndarray,
    early_game: jnp.ndarray,
) -> PlayDiscardFacts:
    """Derive one current-action classification from canonical exact inputs.

    Args:
        boundary: Prepared observer boundary. Physical truth is restricted to
            public fireworks, legality, and stable hand geometry.
        request: Authority legality and evaluation coordinate.
        action_id: Scalar Canonical Action ID on the fixed action axis.
        relationships: Relationship-owned readiness, response, and effective-
            gotten facts for this action.
        candidate_identity_masks: Exact Knowledge Frame masks with shape
            ``[MAX_HAND_SIZE]`` for the current actor; zero marks padding.
        qualifying_clue_remains: Whether a non-Tempo direct clue still follows.
        early_game: Whether no earlier ordinary non-Trash chop was discarded.

    Returns:
        Scalar Play/Discard classifier and evidence facts. Candidate identity
        masks are tested universally; no hidden identity or private relationship
        implementation is consulted.
    """

    action = action_id.astype(jnp.int32)
    hand_size = boundary.hand_size.astype(jnp.int32)
    play_slot = action - hand_size
    is_play = (play_slot >= 0) & (play_slot < hand_size)
    is_discard = (action >= 0) & (action < hand_size)
    slot = jnp.clip(jnp.where(is_play, play_slot, action), 0, MAX_HAND_SIZE - 1)
    action_legal = request.legal_action_mask[
        jnp.clip(action, 0, request.legal_action_mask.size - 1)
    ]
    active = (
        boundary.active
        & boundary.fixed_evidence_feasible
        & action_legal
        & (is_play | is_discard)
        & boundary.cell_valid[slot]
    )
    identity_bits = jnp.left_shift(
        jnp.uint32(1), jnp.arange(NUM_IDENTITIES, dtype=jnp.uint32)
    )
    supported = (candidate_identity_masks[:, None] & identity_bits[None, :]) != 0
    query_membership = jnp.where(
        is_play,
        boundary.playable_identity_membership,
        boundary.trash_identity_membership,
    )
    selected_supported = supported[slot]
    known_query = jnp.any(selected_supported) & jnp.all(
        ~selected_supported | query_membership
    )
    play_follow = active & is_play & (known_query | relationships.ready_play)
    play_violation = (
        active
        & is_play
        & ~(play_follow | relationships.prompt_follow | relationships.finesse_follow)
    )

    known_trash_by_slot = (
        boundary.cell_valid
        & jnp.any(supported, axis=1)
        & jnp.all(~supported | boundary.trash_identity_membership, axis=1)
    )
    chop_slot = jnp.min(
        jnp.where(
            boundary.cell_valid
            & ~(relationships.effective_gotten_by_slot | known_trash_by_slot),
            jnp.arange(MAX_HAND_SIZE, dtype=jnp.int32),
            MAX_HAND_SIZE,
        )
    )
    known_trash = active & is_discard & known_trash_by_slot[slot]
    chop = active & is_discard & (slot == chop_slot) & (chop_slot < boundary.hand_size)
    discard_target = jnp.where(jnp.any(known_trash_by_slot), known_trash, chop)
    trash_follow = active & is_discard & discard_target
    trash_violation = active & is_discard & ~discard_target
    early_follow = (
        active
        & is_discard
        & early_game
        & (known_trash | (chop & ~qualifying_clue_remains))
    )
    early_violation = (
        active & is_discard & early_game & chop & qualifying_clue_remains & ~known_trash
    )
    return PlayDiscardFacts(
        active=active,
        play_follow=play_follow,
        play_violation=play_violation,
        trash_follow=trash_follow,
        trash_violation=trash_violation,
        early_follow=early_follow,
        early_violation=early_violation,
        known_trash=known_trash,
        chop=chop,
    )
