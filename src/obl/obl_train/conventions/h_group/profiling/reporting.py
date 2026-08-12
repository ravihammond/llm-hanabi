"""Construct the canonical structured profiler report and failures."""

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
    ProfileRun,
    AuthorityCardSnapshot,
    AuthorityHandSnapshot,
    BoundaryInspectionMetrics,
    IdentityContext,
    ProfileStepState,
    ReplayMetrics,
    seconds,
)
from .rendering import (
    CARD_ANNOTATIONS,
    PLAYER_NAMES,
    REPORT_TIMING_KEYS,
    STRUCTURED_RESULT_SCHEMA_VERSION,
    action_description,
    action_calculation_rows,
    action_catalogue_rows,
    card_belief_rows,
    canonical_action_ids,
    format_production_failure_report,
    format_production_success_report,
    profile_rate_records,
    render_seconds,
    technical_telemetry_rows,
)


def compact_authority_game_rows(
    environment: Any,
    profile_state: ProfileStepState,
    config: ProfileConfig,
    telemetry: HSMProfileTelemetry,
    identity_context: IdentityContext,
) -> tuple[str, ...]:
    """Materialize the synchronized, unchanged JAXMARL authority state."""

    authority_state = profile_state.authority_state
    authority_turn = int(authority_state.turn)
    if authority_turn != config.replay_boundary:
        raise AssertionError(
            "synchronized authority turn does not match the Replay Boundary"
        )
    return format_profiler_game_state(
        environment,
        authority_state,
        turn=authority_turn,
        player_names=identity_context.names_by_seat,
    )


def authority_hand_snapshot(
    environment: Any,
    profile_state: ProfileStepState,
    config: ProfileConfig,
    identity_context: IdentityContext,
) -> tuple[AuthorityHandSnapshot, ...]:
    """Materialize display-only physical truth by Seat ID and HSM Hand Slot."""

    authority_state = profile_state.authority_state
    hands = np.asarray(authority_state.player_hands)
    return tuple(
        AuthorityHandSnapshot(
            player_name=identity_context.names_by_seat[seat],
            seat=seat,
            cards=tuple(
                AuthorityCardSnapshot(
                    slot=slot,
                    physical_identity=format_card_identity(
                        environment,
                        hands[seat, slot],
                    ),
                )
                for slot in range(int(environment.hand_size))
            ),
        )
        for seat in range(config.num_players)
    )


def identity_context(
    profile_state: ProfileStepState,
    config: ProfileConfig,
    telemetry: HSMProfileTelemetry,
) -> IdentityContext:
    """Materialize the shared host-side identity coordinates for the report."""

    authority_state = profile_state.authority_state
    first_seat = int(telemetry.game_state.first_player)
    names_by_seat = [""] * config.num_players
    for offset in range(config.num_players):
        seat = (first_seat + offset) % config.num_players
        names_by_seat[seat] = PLAYER_NAMES[offset]
    return IdentityContext(
        names_by_seat=tuple(names_by_seat),
        roster_player_by_seat=tuple(
            int(authority_state.seat_order[seat]) for seat in range(config.num_players)
        ),
        observer_seat=int(telemetry.outer_observer_seat),
        acting_seat=int(telemetry.game_state.current_player),
    )


def _json_value(value: Any) -> Any:
    """Convert one synchronized host scalar or array to JSON-native data."""

    host = np.asarray(value)
    return host.item() if host.ndim == 0 else host.tolist()


def _json_dataclass_fields(value: Any) -> dict[str, Any]:
    """Project a Flax/dataclass record without embedding implementation types."""

    return {
        coordinate.name: _json_value(getattr(value, coordinate.name))
        for coordinate in fields(value)
    }


def report_timings(
    timings: dict[str, float | None],
) -> dict[str, float | None]:
    """Project only the non-overlapping command report phases."""

    return {key: timings.get(key) for key in REPORT_TIMING_KEYS}


def host_snapshot_bytes(value: Any) -> int:
    """Return the exact bytes materialized by one synchronized host snapshot."""

    return sum(np.asarray(leaf).nbytes for leaf in jax.tree.leaves(value))


def profile_structured_result(
    config: ProfileConfig,
    telemetry: HSMProfileTelemetry,
    *,
    timings: dict[str, float | None],
    replay_device_dispatches: int,
    catalogue_device_dispatches: int,
    canonical_transitions: int,
    identity_context: IdentityContext | None = None,
    authority_hands: tuple[AuthorityHandSnapshot, ...] = (),
    host_transfer_bytes: int = 0,
    xla_result_bytes: int = 0,
) -> dict[str, Any]:
    """Build the versioned structured result underlying the human report.

    The action list contains every authority-legal action in Canonical Action ID
    order and preserves Follow and Violation as independent Booleans.

    Args:
        config: Public profiler coordinates and operational limits.
        telemetry: Synchronized results from the read-only catalogue solve.
        timings: Host phase durations in seconds.
        replay_device_dispatches: Device executions used by preset replay.
        catalogue_device_dispatches: Device executions used by inspection.
        canonical_transitions: Accepted transitions appended during replay.
        identity_context: Optional host identity mapping for names and Seat IDs.
        authority_hands: Display-only Physical Truth Overlay by HSM Hand Slot.
        host_transfer_bytes: Bytes in the single synchronized host snapshot.
        xla_result_bytes: Compiled catalogue executable output size in bytes.

    Returns:
        The command-owned, JSON-serializable structured profiler result.
    """

    classification = telemetry.action_classification
    names_by_seat = (
        identity_context.names_by_seat
        if identity_context is not None
        else PLAYER_NAMES[: config.num_players]
    )
    actions = [
        {
            "action_id": action_id,
            "description": action_description(
                action_id,
                acting_seat=int(telemetry.game_state.current_player),
                num_players=config.num_players,
                player_names_by_seat=names_by_seat,
            ),
            "follows": bool(classification.final_follow_mask[action_id]),
            "violates": bool(classification.final_violation_mask[action_id]),
            "rule_candidates": _json_value(telemetry.rule_candidate_mask[:, action_id]),
            "rule_follows": _json_value(classification.rule_follow_mask[:, action_id]),
            "rule_violations": _json_value(
                classification.rule_violation_mask[:, action_id]
            ),
            "semantic_evidence": _json_value(
                classification.semantic_evidence_mask[action_id]
            ),
            "focused_meanings": _json_value(
                classification.focused_meaning_mask[action_id]
            ),
            "focus_slot": int(classification.clue_focus_slot[action_id]),
        }
        for action_id in canonical_action_ids(config.num_players)
        if bool(telemetry.legal_action_mask[action_id])
    ]
    modeled = telemetry.modeled_self_beliefs
    physical_by_coordinate = {
        (hand.seat, card.slot): card.physical_identity
        for hand in authority_hands
        for card in hand.cards
    }
    beliefs = [
        {
            "seat": seat,
            "hand_slot": slot,
            "candidate_identity_mask": int(
                modeled.card_notes.candidate_identity_mask[seat, slot]
            ),
            "semantic_evidence": {
                label: int(getattr(modeled.card_notes, field)[seat, slot])
                for label, field in CARD_ANNOTATIONS
            },
            **(
                {"physical_truth_overlay": physical_by_coordinate[(seat, slot)]}
                if (seat, slot) in physical_by_coordinate
                else {}
            ),
        }
        for seat in range(config.num_players)
        if bool(modeled.player_valid[seat])
        for slot in range(modeled.card_notes.valid.shape[1])
        if bool(modeled.card_notes.valid[seat, slot])
    ]
    outcome: dict[str, Any] = {
        "kind": "success",
        "coordinates": {
            "run_seed": config.run_seed,
            "game_index": config.game_index,
            "game_seed": config.game_seed,
            "game_seed_contract_version": GAME_SEED_CONTRACT_VERSION,
            "replay_boundary": config.replay_boundary,
            "num_players": config.num_players,
            "observer_player": int(telemetry.outer_observer_seat),
            "current_player": int(telemetry.game_state.current_player),
        },
        "turn_order": list(PLAYER_NAMES[: config.num_players]),
        "players": [
            {
                "name": names_by_seat[seat],
                "seat": seat,
                **(
                    {"roster_player": identity_context.roster_player_by_seat[seat]}
                    if identity_context is not None
                    else {}
                ),
            }
            for seat in range(config.num_players)
        ],
        "authority": {
            "game_state": _json_dataclass_fields(telemetry.game_state),
            "hands": [
                {
                    "player_name": hand.player_name,
                    "seat": hand.seat,
                    "cards": [
                        {
                            "hand_slot": card.slot,
                            "physical_identity": card.physical_identity,
                        }
                        for card in hand.cards
                    ],
                }
                for hand in authority_hands
            ],
        },
        "beliefs": beliefs,
        "classifications": actions,
        "summary": {
            "replay_boundary": config.replay_boundary,
            "legal_action_count": len(actions),
            "follow_count": sum(action["follows"] for action in actions),
            "violation_count": sum(action["violates"] for action in actions),
        },
        "calculation": {
            "hierarchy_work": {
                "training_worlds_visited": int(
                    telemetry.training_hierarchy_worlds_visited
                ),
                "profiler_worlds_visited": int(
                    telemetry.profiler_hierarchy_worlds_visited
                ),
                "local_propagation_steps": int(telemetry.local_propagation_steps),
            },
            "program": _json_dataclass_fields(telemetry.program),
            "search": _json_dataclass_fields(telemetry.search),
            "rates": profile_rate_records(telemetry),
            "capacity": _json_dataclass_fields(telemetry.capacity_diagnostics),
        },
        "timings": report_timings(timings),
        "transfer": {
            "host_snapshot_count": 1,
            "host_transfer_bytes": host_transfer_bytes,
            "xla_result_bytes": xla_result_bytes,
        },
        "replay": {
            "device_dispatches": replay_device_dispatches,
            "canonical_transitions": canonical_transitions,
            "convention_evaluations": 0,
        },
        "catalogue": {
            "device_dispatches": catalogue_device_dispatches,
        },
    }
    if config.hsm_detail == "decisions" and telemetry.decisions is not None:
        outcome["search_choices"] = _json_dataclass_fields(telemetry.decisions)
    return {
        "schema_version": STRUCTURED_RESULT_SCHEMA_VERSION,
        "outcome": outcome,
    }


def base_timings(
    *,
    started: int,
    startup_finished: int,
    preparation_finished: int,
    lowering_started: int,
    lowering_finished: int,
    compilation_started: int,
    compilation_finished: int,
) -> dict[str, float | None]:
    return {
        "initialization": seconds(started, compilation_finished),
        "startup": seconds(started, startup_finished),
        "preparation": seconds(startup_finished, preparation_finished),
        "lowering": seconds(lowering_started, lowering_finished),
        "compilation": seconds(compilation_started, compilation_finished),
        "boundary_advancement": None,
        "target_dispatch": None,
        "target_synchronization": None,
        "replay": None,
        "catalogue_dispatch": None,
        "catalogue_synchronization": None,
        "host_projection": None,
        "rendering": None,
        "materialization": None,
    }


def failure_structured_result(
    config: ProfileConfig,
    *,
    failure: str,
    message: str,
    timings: dict[str, float | None],
    telemetry: HSMProfileTelemetry | None = None,
) -> dict[str, Any]:
    """Build a compact discriminated failure without unavailable semantics."""

    outcome: dict[str, Any] = {
        "kind": "failure",
        "code": failure,
        "message": message,
        "coordinates": {
            "run_seed": config.run_seed,
            "game_index": config.game_index,
            "game_seed": config.game_seed,
            "replay_boundary": config.replay_boundary,
            "num_players": config.num_players,
        },
        "timings": report_timings(timings),
        "summary": {"completed": False, "code": failure},
    }
    if telemetry is not None:
        outcome["partial_calculation"] = {
            "failure_phase": int(telemetry.failure_phase),
            "failure_category": int(telemetry.failure_category),
            "search": _json_dataclass_fields(telemetry.search),
        }
    return {
        "schema_version": STRUCTURED_RESULT_SCHEMA_VERSION,
        "outcome": outcome,
    }


def finish_failure(
    config: ProfileConfig,
    *,
    failure: str,
    message: str,
    timings: dict[str, float | None],
    step_executions: int,
    earlier_hsm_evaluations: int,
    target_hsm_evaluations: int,
    clock_ns: Callable[[], int],
    rendering_started: int,
    failure_kind: ProfileWorkerFailureKind,
    telemetry: HSMProfileTelemetry | None = None,
) -> ProfileRun:
    """Render one compact failure and preserve its structured envelope."""

    report = format_production_failure_report(
        config,
        failure=failure,
        message=message,
        timings=timings,
        step_executions=step_executions,
        earlier_hsm_evaluations=earlier_hsm_evaluations,
        target_hsm_evaluations=target_hsm_evaluations,
        telemetry=telemetry,
    )
    timings["rendering"] = seconds(rendering_started, clock_ns())
    timings["materialization"] = timings["rendering"]
    report = report.replace(
        "Rendering: n/a",
        f"Rendering: {render_seconds(timings['rendering'])}",
    )
    structured_result = failure_structured_result(
        config,
        failure=failure,
        message=message,
        timings=timings,
        telemetry=telemetry,
    )
    structured_result["outcome"]["presentations"] = {"text": report}
    return ProfileRun(
        success=False,
        report=report,
        failure_kind=failure_kind,
        timings=timings,
        structured_result=structured_result,
    )
