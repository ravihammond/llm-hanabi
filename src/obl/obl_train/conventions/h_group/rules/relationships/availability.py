"""Project Prompt/Finesse connectors for direct clue availability."""

from __future__ import annotations

import jax.numpy as jnp

from ...replay.limits import MAX_CARDS, MAX_PLAYERS
from ...replay.preparation import PreparedReplayBoundary
from .connections import select_finesse_position_slot
from .state import ObligationKind, Obligations


def direct_clue_connector_found(
    boundary: PreparedReplayBoundary,
    obligations: Obligations,
    *,
    actor: jnp.ndarray,
    recipient: jnp.ndarray,
    prerequisite_bits: jnp.ndarray,
    visible_hands: jnp.ndarray,
    visible_valid: jnp.ndarray,
    visible_gotten: jnp.ndarray,
    observer_domains: jnp.ndarray,
) -> jnp.ndarray:
    """Return Prompt/Finesse availability for each direct clue prerequisite.

    Args:
        boundary: Prepared current replay boundary. Literal gotten state is read
            at its target only; hidden physical identities are never read.
        obligations: Durable relationship obligations used solely to block an
            already-owned Finesse seat.
        actor: Current clue giver Seat ID.
        recipient: Candidate clue recipient by Canonical Action.
        prerequisite_bits: Required singleton identity bits with shape
            ``[action, prerequisite]``.
        visible_hands: Stable Card IDs with shape ``[player, hand_slot]``.
        visible_valid: Structural validity mask aligned with ``visible_hands``.
        visible_gotten: Effective gotten mask aligned with visible hands.
        observer_domains: Observer-safe identity masks by Stable Card ID.

    Returns:
        Boolean connector availability with shape ``[action, prerequisite]``.
        Prompt requires one unique visible owner; the first prerequisite may
        instead use one unique intervening, unblocked Finesse owner.
    """

    replay = boundary.replay
    target_boundary = replay.target_boundary
    literal_gotten_by_card = replay.literal_gotten_before[target_boundary]
    visible_safe = jnp.clip(visible_hands, 0, MAX_CARDS - 1)
    visible_literal_gotten = literal_gotten_by_card[visible_safe] & visible_valid
    owner_domains = boundary.actors.literal_owner_identity_domains[
        target_boundary, visible_safe
    ]
    prompt_match = (
        visible_valid[None, None, :, :]
        & visible_literal_gotten[None, None, :, :]
        & ((owner_domains[None, None, :, :] & prerequisite_bits[:, :, None, None]) != 0)
    )
    prompt_owner = jnp.any(prompt_match, axis=3)
    prompt_owner_count = jnp.sum(prompt_owner, axis=2, dtype=jnp.int8)
    prompt_found = prompt_owner_count == 1

    finesse_slot = select_finesse_position_slot(visible_valid, visible_gotten)
    finesse_card = jnp.take_along_axis(
        visible_hands,
        jnp.clip(finesse_slot, 0, visible_hands.shape[1] - 1)[:, None],
        axis=1,
    )[:, 0]
    safe_finesse_card = jnp.clip(finesse_card, 0, MAX_CARDS - 1)
    finesse_domains = observer_domains[safe_finesse_card]
    blocked_finesse_owner = jnp.any(
        obligations.valid[:, None]
        & (obligations.kind[:, None] == int(ObligationKind.FINESSE))
        & (
            obligations.owner_player[:, None]
            == jnp.arange(MAX_PLAYERS, dtype=jnp.int8)[None, :]
        ),
        axis=0,
    )
    player_axis = jnp.arange(MAX_PLAYERS, dtype=jnp.int32)
    turn_distance = (player_axis[None, :] - actor) % replay.num_players.astype(
        jnp.int32
    )
    recipient_distance = (recipient - actor) % replay.num_players.astype(jnp.int32)
    intervening = (
        (player_axis[None, :] < replay.num_players)
        & (turn_distance > 0)
        & (turn_distance < recipient_distance[:, None])
    )
    finesse_candidate = (
        (finesse_card[None, :] >= 0)
        & ((finesse_domains[None, :] & prerequisite_bits[:, :1]) != 0)
        & intervening
        & ~blocked_finesse_owner[None, :]
    )
    finesse_found = (prompt_owner_count[:, 0] == 0) & (
        jnp.sum(finesse_candidate, axis=1, dtype=jnp.int8) == 1
    )
    return prompt_found.at[:, 0].set(prompt_found[:, 0] | finesse_found)
