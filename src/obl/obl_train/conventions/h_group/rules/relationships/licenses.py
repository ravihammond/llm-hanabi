"""Prompt and Finesse response-license source projection."""

from __future__ import annotations

import jax.numpy as jnp

from ...projections.semantic import HSMResult
from ...replay.limits import MAX_ACTIONS, MAX_HAND_SIZE
from ...replay.projection import ObserverReplayProjection
from ...replay.state import ActionKind
from ..meaning import NUM_CLASSIFIERS, Classifier
from .state import ObligationKind


def _response_license_source_values(
    *,
    archive,
    request,
    result,
    semantic_actor,
    connection_source_values,
    obligation_source_values,
    missing_value,
    action_ids: jnp.ndarray | None = None,
) -> jnp.ndarray:
    """Return the unique source value for the requested classifier/actions."""

    action_axis = (
        jnp.arange(MAX_ACTIONS, dtype=jnp.int32)
        if action_ids is None
        else action_ids.astype(jnp.int32)
    )
    selected_play_slot = action_axis - archive.hand_size.astype(jnp.int32)
    selected_is_play = (selected_play_slot >= 0) & (
        selected_play_slot < archive.hand_size.astype(jnp.int32)
    )
    selected_action_card = archive.hand_card_ids[
        request.target_boundary,
        semantic_actor,
        jnp.clip(selected_play_slot, 0, MAX_HAND_SIZE - 1),
    ]
    connection_support = (
        selected_is_play[:, None]
        & result.play_connections.valid[None, :]
        & (connection_source_values[None, :] >= 0)
        & (
            result.play_connections.focus_card_id[None, :]
            == selected_action_card[:, None]
        )
    )
    candidate_axis = jnp.arange(MAX_HAND_SIZE, dtype=jnp.int32)
    obligation_candidate_valid = (
        candidate_axis[None, :] < result.obligations.candidate_count[:, None]
    )
    obligation_support = (
        selected_is_play[:, None]
        & result.obligations.valid[None, :]
        & (obligation_source_values[None, :] >= 0)
        & jnp.any(
            obligation_candidate_valid[None, :, :]
            & (
                result.obligations.candidate_card_ids[None, :, :]
                == selected_action_card[:, None, None]
            ),
            axis=2,
        )
    )
    prompt_support = obligation_support & (
        result.obligations.kind[None, :] == int(ObligationKind.PROMPT)
    )
    finesse_support = obligation_support & (
        result.obligations.kind[None, :] == int(ObligationKind.FINESSE)
    )
    response_support = jnp.stack(
        (
            connection_support,
            prompt_support,
            finesse_support,
        )
    )
    response_source_values = jnp.stack(
        (
            jnp.broadcast_to(connection_source_values, connection_support.shape),
            jnp.broadcast_to(obligation_source_values, prompt_support.shape),
            jnp.broadcast_to(obligation_source_values, finesse_support.shape),
        )
    )
    response_support_count = jnp.sum(response_support, axis=2, dtype=jnp.int32)
    response_source_value = jnp.min(
        jnp.where(response_support, response_source_values, missing_value),
        axis=2,
    )
    unique_source = jnp.where(
        response_support_count == 1,
        response_source_value,
        -1,
    )
    dense = jnp.full(
        (NUM_CLASSIFIERS, action_axis.shape[0]),
        -1,
        dtype=unique_source.dtype,
    )
    dense = dense.at[int(Classifier.PLAY_RESPONSE)].set(unique_source[0])
    dense = dense.at[int(Classifier.PROMPT_RESPONSE)].set(unique_source[1])
    return dense.at[int(Classifier.FINESSE_RESPONSE)].set(unique_source[2])
