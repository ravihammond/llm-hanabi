# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Project arranged finesse boundaries into reports for evidence and rendering tests."""

import dataclasses
from typing import Any
import jax
import jax.numpy as jnp
import jaxmarl
from rl.conventions.h_group import semantic_model
from rl.hsm_profiler import boundary_inspection
from rl.hsm_profiler import report as report_lib
from tests.src.rl.hsm_profiler import (
    profiler_test_support as profiler_cases,
)


def _conditional_report(
    beliefs: tuple[dict[str, Any], ...],
    snapshot: dict[str, Any],
) -> report_lib.BoundaryReport:
    """Build a completed report containing conditional card notes.

    Args:
        beliefs: Structured card beliefs already projected for the report.
        snapshot: Explicit canonical semantic values before presentation.

    Returns:
        A named five-player report with shuffled roster coordinates.
    """
    # Keep physical names independent of the shuffled roster's player numbers.
    names = ("Alice", "Bob", "Cathy", "Donald", "Emily")
    roster = (2, 3, 1, 0, 4)
    return report_lib.BoundaryReport(
        run_seed=0,
        game_index=0,
        game_seed=0,
        replay_boundary=1,
        num_players=5,
        hand_size=4,
        action_count=0,
        turn=1,
        played_actions=(23,),
        observer_seat=1,
        acting_seat=1,
        acting_roster_player=3,
        player_names_by_seat=names,
        physical_turn_order=names,
        roster_player_by_seat=roster,
        players=tuple(
            dict(name=name, seat=seat, roster_player=roster[seat])
            for seat, name in enumerate(names)
        ),
        authority_hands=(),
        game_state_rows=(),
        beliefs=beliefs,
        actions=(),
        snapshot=snapshot,
        hsm_state_bytes=0,
        existing_capacity_overflow=False,
        legal_action_count=0,
        hsm_call_count=1,
        timings=dict.fromkeys(
            (
                "initialization",
                "selected_step_compilation",
                "prefix_replay",
                "catalogue_compilation",
                "catalogue_hsm_call",
                "host_projection",
            ),
            0.0,
        ),
    )


def _profile_current_boundary(
    topology: Any, authority: Any, state: Any, *, actions: tuple[int, ...] = (23,),
) -> report_lib.BoundaryReport:
    """Inspect an aligned current boundary through the public profiler seam.

    Args:
        topology: Static five-player game layout.
        authority: Current batched engine facts.
        state: Matching HSM state with retained stable references.
        actions: Real accepted actions leading to the constructed boundary.

    Returns:
        A completed report from one actual catalogue classification.
    """
    # Classify current facts before formatting their retained evidence.
    environment = jaxmarl.make(
        "hanabi", num_agents=5, shuffle_player_order=False
    )
    raw_authority = jax.tree.map(lambda value: value[0], authority)
    acting_seat, _, legal = boundary_inspection.acting_legal(
        environment, raw_authority
    )

    # Classify once, then project only facts retained by that completed call.
    profiled = jax.jit(
        semantic_model.evaluate_actions_profiled, static_argnames=("topology",)
    )(
        state,
        authority,
        jnp.arange(topology.action_count)[None],
        legal[None],
        topology=topology,
    )
    config = dataclasses.replace(
        profiler_cases.boundary_config(), turn=int(raw_authority.turn),
        preset_actions=actions,
    )
    projection, _ = boundary_inspection.project_boundary(
        config,
        topology,
        environment,
        raw_authority,
        state,
        profiled,
        legal,
        0,
        acting_seat,
    )
    # Report metadata follows the same actual observer as its canonical snapshot.
    return dataclasses.replace(
        _conditional_report((), projection["snapshot"]),
        turn=config.turn,
        replay_boundary=config.turn,
        played_actions=actions,
        observer_seat=acting_seat,
        acting_seat=acting_seat,
        acting_roster_player=int(raw_authority.seat_order[acting_seat]),
        **projection,
    )
