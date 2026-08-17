"""Profiler-private acceptance of one raw-authority transition."""

from __future__ import annotations

from typing import Any, NamedTuple

import jax
import jax.numpy as jnp

from ..replay import CanonicalReplay, HGroupLaneState


class TransitionValidation(NamedTuple):
    """Pre-action facts that determine whether one action is accepted."""

    physical_actor_valid: jnp.ndarray
    physical_actor: jnp.ndarray
    archive_actor: jnp.ndarray
    roster_mapping_valid: jnp.ndarray
    acting_roster_player: jnp.ndarray
    action_in_range: jnp.ndarray
    authority_action_legal: jnp.ndarray
    chronology_valid: jnp.ndarray
    pre_authority_turn: jnp.ndarray
    pre_transition_count: jnp.ndarray


class AcceptedTransitionEvidence(NamedTuple):
    """Validation and post-action facts for one attempted transition."""

    accepted: jnp.ndarray
    physical_actor_valid: jnp.ndarray
    physical_actor: jnp.ndarray
    archive_actor: jnp.ndarray
    roster_mapping_valid: jnp.ndarray
    acting_roster_player: jnp.ndarray
    action_in_range: jnp.ndarray
    authority_action_legal: jnp.ndarray
    chronology_valid: jnp.ndarray
    pre_authority_turn: jnp.ndarray
    post_authority_turn: jnp.ndarray
    pre_transition_count: jnp.ndarray
    post_transition_count: jnp.ndarray
    post_physical_actor: jnp.ndarray
    post_archive_actor: jnp.ndarray
    post_actor_valid: jnp.ndarray
    authority_advanced_once: jnp.ndarray
    archive_advanced_once: jnp.ndarray
    same_action_archived: jnp.ndarray
    archived_action_id: jnp.ndarray
    returned_episode: jnp.ndarray
    terminal_state_matches: jnp.ndarray
    archive_consistent: jnp.ndarray


class AcceptedTransitionResult(NamedTuple):
    """Authority, archive, RNG, and audit evidence after one attempt."""

    authority_state: Any
    hsm_lane: HGroupLaneState
    rng: jnp.ndarray
    evidence: AcceptedTransitionEvidence


def _validate_transition(
    environment: Any,
    authority_state: Any,
    hsm_lane: HGroupLaneState,
    action_id: jnp.ndarray,
) -> TransitionValidation:
    """Validate actor identity, roster mapping, chronology, and raw legality."""

    actor_flags = authority_state.cur_player_idx == 1
    physical_actor = jnp.argmax(actor_flags).astype(jnp.int8)
    pre_transition_count = hsm_lane.archive.transition_count
    archive_actor = hsm_lane.archive.current_player[pre_transition_count]
    physical_actor_valid = (jnp.sum(actor_flags) == 1) & (
        physical_actor == archive_actor
    )
    seat_order = authority_state.seat_order
    roster_mapping_valid = jnp.all(
        jnp.sort(seat_order) == jnp.arange(len(environment.agents), dtype=seat_order.dtype)
    )
    acting_roster_player = seat_order[physical_actor].astype(jnp.int8)
    safe_roster_player = jnp.clip(
        acting_roster_player.astype(jnp.int32), 0, len(environment.agents) - 1
    )
    legal_moves = environment.get_legal_moves(authority_state)
    legal_by_agent = jnp.stack(
        [legal_moves[agent_id] for agent_id in environment.agents]
    ).astype(jnp.bool_)
    action_in_range = (action_id >= 0) & (action_id < legal_by_agent.shape[1] - 1)
    safe_action_id = jnp.clip(action_id, 0, legal_by_agent.shape[1] - 1)
    authority_action_legal = (
        roster_mapping_valid
        & action_in_range
        & legal_by_agent[safe_roster_player, safe_action_id]
    )
    pre_authority_turn = authority_state.turn
    chronology_valid = pre_authority_turn == pre_transition_count
    return TransitionValidation(
        physical_actor_valid=physical_actor_valid,
        physical_actor=physical_actor,
        archive_actor=archive_actor,
        roster_mapping_valid=roster_mapping_valid,
        acting_roster_player=acting_roster_player,
        action_in_range=action_in_range,
        authority_action_legal=authority_action_legal,
        chronology_valid=chronology_valid,
        pre_authority_turn=pre_authority_turn,
        pre_transition_count=pre_transition_count,
    )


def _evidence(
    validation: TransitionValidation,
    *,
    accepted: jnp.ndarray,
    authority_state: Any,
    hsm_lane: HGroupLaneState,
    action_id: jnp.ndarray,
    archived_action_id: jnp.ndarray,
    returned_episode: jnp.ndarray,
) -> AcceptedTransitionEvidence:
    """Project pre/post state into divergence-detection evidence."""

    post_authority_turn = authority_state.turn
    post_transition_count = hsm_lane.archive.transition_count
    post_actor_flags = authority_state.cur_player_idx == 1
    post_physical_actor = jnp.argmax(post_actor_flags).astype(jnp.int8)
    post_archive_actor = hsm_lane.archive.current_player[post_transition_count]
    post_actor_valid = (jnp.sum(post_actor_flags) == 1) & (
        post_physical_actor == post_archive_actor
    )
    authority_advanced_once = (
        post_authority_turn == validation.pre_authority_turn + 1
    )
    archive_advanced_once = (
        post_transition_count == validation.pre_transition_count + 1
    )
    same_action_archived = archived_action_id == action_id
    terminal_state_matches = (
        authority_state.terminal == hsm_lane.archive.terminal[post_transition_count]
    )
    archive_consistent = (
        accepted
        & (post_authority_turn == post_transition_count)
        & post_actor_valid
        & authority_advanced_once
        & archive_advanced_once
        & same_action_archived
        & terminal_state_matches
    )
    return AcceptedTransitionEvidence(
        accepted=accepted,
        physical_actor_valid=validation.physical_actor_valid,
        physical_actor=validation.physical_actor,
        archive_actor=validation.archive_actor,
        roster_mapping_valid=validation.roster_mapping_valid,
        acting_roster_player=validation.acting_roster_player,
        action_in_range=validation.action_in_range,
        authority_action_legal=validation.authority_action_legal,
        chronology_valid=validation.chronology_valid,
        pre_authority_turn=validation.pre_authority_turn,
        post_authority_turn=post_authority_turn,
        pre_transition_count=validation.pre_transition_count,
        post_transition_count=post_transition_count,
        post_physical_actor=post_physical_actor,
        post_archive_actor=post_archive_actor,
        post_actor_valid=post_actor_valid,
        authority_advanced_once=authority_advanced_once,
        archive_advanced_once=archive_advanced_once,
        same_action_archived=same_action_archived,
        archived_action_id=archived_action_id,
        returned_episode=returned_episode,
        terminal_state_matches=terminal_state_matches,
        archive_consistent=archive_consistent,
    )


def accept_transition(
    environment: Any,
    replay: CanonicalReplay,
    *,
    authority_state: Any,
    hsm_lane: HGroupLaneState,
    rng: jnp.ndarray,
    action_id: jnp.ndarray,
) -> AcceptedTransitionResult:
    """Validate and advance one accepted action through both state owners."""

    validation = _validate_transition(
        environment, authority_state, hsm_lane, action_id
    )
    accepted = (
        validation.physical_actor_valid
        & validation.roster_mapping_valid
        & validation.action_in_range
        & validation.authority_action_legal
        & validation.chronology_valid
    )

    def advance(accepted_action: jnp.ndarray) -> AcceptedTransitionResult:
        next_rng, environment_key = jax.random.split(rng)
        actions = {
            agent_id: accepted_action.astype(jnp.int32)
            for agent_id in environment.agents
        }
        _, next_authority_state, _, done, _ = environment.step_env(
            environment_key, authority_state, actions
        )
        next_lane = replay.advance(hsm_lane, selected_action_id=accepted_action)
        archived_action_id = next_lane.archive.transition_action_id[
            validation.pre_transition_count
        ].astype(jnp.int32)
        evidence = _evidence(
            validation,
            accepted=jnp.asarray(True, dtype=jnp.bool_),
            authority_state=next_authority_state,
            hsm_lane=next_lane,
            action_id=accepted_action,
            archived_action_id=archived_action_id,
            returned_episode=done["__all__"],
        )
        return AcceptedTransitionResult(
            next_authority_state, next_lane, next_rng, evidence
        )

    def reject(rejected_action: jnp.ndarray) -> AcceptedTransitionResult:
        evidence = _evidence(
            validation,
            accepted=jnp.asarray(False, dtype=jnp.bool_),
            authority_state=authority_state,
            hsm_lane=hsm_lane,
            action_id=rejected_action,
            archived_action_id=jnp.asarray(-1, dtype=jnp.int32),
            returned_episode=jnp.asarray(False, dtype=jnp.bool_),
        )
        return AcceptedTransitionResult(authority_state, hsm_lane, rng, evidence)

    if isinstance(accepted, jax.core.Tracer):
        return jax.lax.cond(accepted, advance, reject, operand=action_id)
    if bool(accepted):
        return advance(action_id)
    return reject(action_id)
