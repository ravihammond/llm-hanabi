"""Prepare Prompt/Finesse connection facts for one historical clue."""

from __future__ import annotations

from typing import NamedTuple

import jax.numpy as jnp

from ...replay.limits import NUM_IDENTITIES
from ...replay.preparation import PreparedReplayBoundary
from ...replay.state import CardZone
from .projection import (
    HistoricalSemanticReplay,
    CanonicalPlayConnectionProjection,
    apply_effective_identity_restrictions,
    canonical_play_connection_projection,
)


class HistoricalClueRelationshipContext(NamedTuple):
    """Durable relationship facts consumed by clue-license compilation."""

    effective_identity_masks: jnp.ndarray
    source_domains: jnp.ndarray
    blocked_finesse_owner: jnp.ndarray
    connections: CanonicalPlayConnectionProjection
    waiting_play: jnp.ndarray


def prepare_historical_clue_relationship_context(
    boundary: PreparedReplayBoundary,
    historical_replay: HistoricalSemanticReplay,
    *,
    transition: jnp.ndarray,
    acting_player: jnp.ndarray,
    focus_card: jnp.ndarray,
    actor_domains: jnp.ndarray,
) -> HistoricalClueRelationshipContext:
    """Construct relationship-owned Prompt/Finesse facts for one clue.

    Args:
        boundary: Prepared observer-relative replay boundary. The construction
            uses literal owner knowledge and observer-safe domains, never hidden
            Physical Card Identity.
        historical_replay: Chronological relationship timeline whose effective
            identity masks and blocked Finesse owners precede ``transition``.
        transition: Scalar source Replay Boundary for the clue.
        acting_player: Historical clue giver's Seat ID.
        focus_card: Stable Card ID selected by clue focus projection.
        actor_domains: Giver-relative Candidate Identity Masks by Stable Card.

    Returns:
        Effective domains, connection projection, and waiting-Play membership.
        Connection lanes use the fixed ``NUM_IDENTITIES`` focus axis; invalid
        Prompt/Finesse alternatives remain false structural padding.
    """

    archive = boundary.replay
    timeline = historical_replay.timeline
    recipient = archive.transition_target_player[transition].astype(jnp.int32)
    effective_identity_masks = timeline.effective_identity_mask_before[transition]
    prompt_identity_domains = boundary.actors.literal_owner_identity_domains[transition]
    source_domains = apply_effective_identity_restrictions(
        effective_identity_masks,
        actor_domains,
    )
    blocked_finesse_owner = timeline.blocked_finesse_owner_before[transition]
    identity_axis = jnp.arange(NUM_IDENTITIES, dtype=jnp.int16)
    connections = canonical_play_connection_projection(
        focus_identity=identity_axis,
        focus_card_id=jnp.broadcast_to(focus_card, (NUM_IDENTITIES,)),
        giver=acting_player,
        recipient=jnp.broadcast_to(recipient, (NUM_IDENTITIES,)),
        num_players=archive.num_players,
        fireworks=archive.fireworks[transition],
        hand_card_ids=boundary.actors.hand_card_ids_by_player[transition],
        card_in_hand=(archive.card_zone[transition] == int(CardZone.HAND)),
        card_owner=archive.card_owner_seat[transition],
        card_slot=archive.card_slot[transition],
        already_gotten_by_card=timeline.already_gotten_before[transition],
        prompt_candidate_gotten_by_card=archive.literal_gotten_before[transition],
        prompt_identity_domains=prompt_identity_domains,
        finesse_identity_domains=source_domains,
        blocked_finesse_owner=blocked_finesse_owner,
    )
    return HistoricalClueRelationshipContext(
        effective_identity_masks=effective_identity_masks,
        source_domains=source_domains,
        blocked_finesse_owner=blocked_finesse_owner,
        connections=connections,
        waiting_play=connections.waiting_play,
    )
