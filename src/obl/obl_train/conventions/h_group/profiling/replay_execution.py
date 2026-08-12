"""Replay preset actions and inspect one observer-relative boundary."""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import textwrap
from dataclasses import dataclass, field, fields
from pathlib import Path
from time import monotonic, perf_counter_ns
from typing import Any, Callable, NamedTuple

import jax
import jax.numpy as jnp
import jaxmarl
import numpy as np

from llm_hanabi.game_seed import (
    game_seed_from_run_coordinates,
    keys_from_game_seed_range,
    runtime_key_from_game_seed,
)
from llm_hanabi.game_seed_contract import GAME_SEED_CONTRACT_VERSION
from obl.obl_train.hanabi_render import (
    format_card_identity,
    format_profiler_game_state,
)
from ..replay.archive import ArchiveReplay
from ..replay.state import generation_id_from_game_seed_key
from ..rules.meaning import (
    EvidenceFlag,
    FocusedMeaning,
    Classifier,
)
from ..projections.profile_result import (
    HSMEvaluationFailureCategory,
    HSMEvaluationPhase,
    HSMProfileCounter,
    HSMProfileTelemetry,
    empty_hsm_profile_telemetry,
)
from ..solver.capacities import standard_topology_shape
from .supervision_models import (
    DEFAULT_HEARTBEAT_INTERVAL_SECONDS,
    DEFAULT_SAMPLE_INTERVAL_SECONDS,
    DEFAULT_TERMINATION_GRACE_SECONDS,
    DEFAULT_TIMEOUT_SECONDS,
)
from .protocol import ProfileWorkerFailureKind, ProfileWorkerPhase
from ..solver.program import DecisionKind
from ..runtime import (
    HGroupLaneState,
    evaluate_h_group_profiled_catalogue,
    initialize_h_group_lane,
)
from ..replay.normalization import (
    JAXMARLHSMAdapter,
    boundary_zero_from_jaxmarl_state,
)


from .model import (
    ProfileConfig,
    BoundaryInspectionMetrics,
    ProfileStepState,
    ReplayMetrics,
)


def initialize_profile_environment(
    config: ProfileConfig,
) -> tuple[Any, ArchiveReplay, ProfileStepState]:
    """Initialize one raw Hanabi authority and canonical archive lane."""

    authority = jaxmarl.make("hanabi", num_agents=config.num_players)
    hsm = ArchiveReplay()
    reset_key = keys_from_game_seed_range(config.game_seed, 1)[0]
    _, authority_state = authority.reset(reset_key)
    hsm_lane = initialize_h_group_lane(
        hsm,
        generation_id=generation_id_from_game_seed_key(reset_key),
        boundary_zero_game=boundary_zero_from_jaxmarl_state(authority_state),
    )
    state = ProfileStepState(
        authority_state=authority_state,
        hsm_lane=hsm_lane,
        rng=runtime_key_from_game_seed(config.game_seed),
        active=jnp.asarray(True, dtype=jnp.bool_),
        replay_valid=jnp.asarray(True, dtype=jnp.bool_),
    )
    return authority, hsm, state


def acting_legal_actions(
    environment: Any,
    authority_state: Any,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Return the acting Roster Player and authority-legal action mask.

    Returns:
        The acting Roster Player index and its one-dimensional Boolean mask in
        authority action-space order.
    """

    actor_seat = jnp.argmax(authority_state.cur_player_idx).astype(jnp.int8)
    acting_roster_player = authority_state.seat_order[actor_seat].astype(jnp.int8)
    legal_moves = environment.get_legal_moves(authority_state)
    legal_by_agent = jnp.stack(
        [legal_moves[agent_id] for agent_id in environment.agents]
    )
    return acting_roster_player, legal_by_agent[acting_roster_player].astype(jnp.bool_)


def make_replay_scan(
    environment: Any,
    replay: ArchiveReplay,
) -> Callable[[ProfileStepState, jnp.ndarray], tuple[ProfileStepState, Any]]:
    """Build the canonical raw-authority preset replay scan.

    The returned operation consumes a one-dimensional Canonical Action ID array
    and threads raw authority plus HSM Archive State through one ``lax.scan``.
    An illegal action or an action after a terminal boundary makes the remaining
    scan elements inert so no rejected suffix can enter the archive.
    """

    adapter = JAXMARLHSMAdapter(replay)

    def replay_one(
        state: ProfileStepState,
        action_id: jnp.ndarray,
    ) -> tuple[ProfileStepState, ReplayMetrics]:
        """Apply one accepted preset action to authority and archive state."""

        _, acting_legal = acting_legal_actions(
            environment,
            state.authority_state,
        )
        # NOOP is the final authority action and cannot be an accepted Canonical
        # Transition. Clipping keeps traced indexing in bounds without making an
        # invalid ID legal.
        action_in_range = (action_id >= 0) & (action_id < acting_legal.shape[0] - 1)
        safe_action_id = jnp.clip(action_id, 0, acting_legal.shape[0] - 1)
        authority_action_legal = action_in_range & acting_legal[safe_action_id]
        accepted = state.active & authority_action_legal

        def advance(
            current: ProfileStepState,
        ) -> tuple[ProfileStepState, ReplayMetrics]:
            """Advance both state owners after authority accepts the action."""

            actions = {
                agent_id: action_id.astype(jnp.int32) for agent_id in environment.agents
            }
            next_rng, environment_key = jax.random.split(current.rng)
            _, next_authority_state, _, done, _ = environment.step_env(
                environment_key,
                current.authority_state,
                actions,
            )
            next_archive = adapter.record_action_archive(
                current.hsm_lane.archive,
                action_id,
            )
            returned_episode = done["__all__"]
            next_state = ProfileStepState(
                authority_state=next_authority_state,
                hsm_lane=current.hsm_lane.replace(archive=next_archive),
                rng=next_rng,
                active=~returned_episode,
                replay_valid=current.replay_valid,
            )
            return next_state, ReplayMetrics(
                step_executed=jnp.asarray(True, dtype=jnp.bool_),
                authority_action_legal=jnp.asarray(True, dtype=jnp.bool_),
                returned_episode=returned_episode,
            )

        def skip(
            current: ProfileStepState,
        ) -> tuple[ProfileStepState, ReplayMetrics]:
            """Reject this action and keep every later scan element inert."""

            # Once inactive, the scan preserves the first rejection while
            # reporting later padded iterations as inert rather than illegal.
            next_state = current._replace(
                active=jnp.asarray(False, dtype=jnp.bool_),
                replay_valid=jnp.asarray(False, dtype=jnp.bool_),
            )
            metrics = ReplayMetrics(
                step_executed=jnp.asarray(False, dtype=jnp.bool_),
                authority_action_legal=(~current.active) | authority_action_legal,
                returned_episode=jnp.asarray(False, dtype=jnp.bool_),
            )
            return next_state, metrics

        return jax.lax.cond(
            accepted,
            advance,
            skip,
            state,
        )

    def replay_scan(
        state: ProfileStepState,
        action_ids: jnp.ndarray,
    ) -> tuple[ProfileStepState, Any]:
        """Replay the fixed-length action vector in one compiled scan."""

        return jax.lax.scan(replay_one, state, action_ids)

    return replay_scan


def make_boundary_inspection(
    environment: Any,
    replay: ArchiveReplay,
    *,
    num_players: int,
    include_decisions: bool,
) -> Callable[[ProfileStepState], tuple[ProfileStepState, BoundaryInspectionMetrics]]:
    """Build one read-only catalogue inspection over the replay result.

    The returned operation derives the acting player's legal catalogue from the
    synchronized authority/archive boundary and returns the input state
    unchanged alongside the sole HSM evaluation result. ``include_decisions``
    selects whether the compiled result retains the bounded search-choice ledger.

    Args:
        environment: Raw Hanabi authority supplying the legal-action mask.
        replay: Canonical archive replay owner.
        num_players: Static authority topology for profiler compilation.
        include_decisions: Whether to retain the bounded search-choice ledger.

    Returns:
        A pure read-only boundary-inspection operation.
    """

    adapter = JAXMARLHSMAdapter(replay)

    def evaluate_boundary(
        state: ProfileStepState,
    ) -> tuple[ProfileStepState, BoundaryInspectionMetrics]:
        """Evaluate the legal catalogue without advancing either state owner."""

        archive = state.hsm_lane.archive
        acting_roster_player, acting_legal = acting_legal_actions(
            environment,
            state.authority_state,
        )
        fixed_legal = adapter.project_legal_actions_archive(
            archive,
            acting_legal,
        )
        perspective = archive.current_player[archive.transition_count].astype(jnp.int8)
        _, success, profile_telemetry = evaluate_h_group_profiled_catalogue(
            state.hsm_lane,
            perspective_player=perspective,
            legal_action_mask=fixed_legal,
            include_decisions=include_decisions,
            num_players=num_players,
        )
        return state, BoundaryInspectionMetrics(
            hsm_evaluated=jnp.asarray(True, dtype=jnp.bool_),
            hsm_failure_valid=~success,
            acting_roster_player=acting_roster_player,
            hsm_profile_telemetry=profile_telemetry,
        )

    def reject_boundary(
        state: ProfileStepState,
    ) -> tuple[ProfileStepState, BoundaryInspectionMetrics]:
        """Skip semantics when preset replay did not reach its boundary."""

        return state, BoundaryInspectionMetrics(
            hsm_evaluated=jnp.asarray(False, dtype=jnp.bool_),
            hsm_failure_valid=jnp.asarray(False, dtype=jnp.bool_),
            acting_roster_player=jnp.asarray(-1, dtype=jnp.int8),
            hsm_profile_telemetry=empty_hsm_profile_telemetry(
                include_decisions=include_decisions
            ),
        )

    def inspect_boundary(
        state: ProfileStepState,
    ) -> tuple[ProfileStepState, BoundaryInspectionMetrics]:
        """Evaluate only a Replay Boundary accepted by the raw scan."""

        return jax.lax.cond(
            state.replay_valid,
            evaluate_boundary,
            reject_boundary,
            state,
        )

    return inspect_boundary
