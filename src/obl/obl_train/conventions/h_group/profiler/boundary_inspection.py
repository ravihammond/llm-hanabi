# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Replay real actions and build an HSM inspection report.

Use inspect_boundary to reach a point in a seeded game and check its legal
actions. The other helpers advance the game, measure the HSM call, and turn
its existing facts into player, card, and action rows for the report.
"""

from __future__ import annotations

from collections.abc import Callable
import time
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from obl.obl_train import hanabi_render
from obl.obl_train.conventions.h_group import game_topology
from obl.obl_train.conventions.h_group import hsm_types
from obl.obl_train.conventions.h_group import profiler_evidence
from obl.obl_train.conventions.h_group.profiler import action_report
from obl.obl_train.conventions.h_group.profiler import compilation
from obl.obl_train.conventions.h_group.profiler import configuration
from obl.obl_train.conventions.h_group.profiler import report
from obl.obl_train.conventions.h_group.profiler import snapshot as snapshot_lib
from obl.obl_train.conventions.h_group.profiler import snapshot_display
from obl.obl_train.conventions.h_group.profiler import runtime as runtime_lib

__all__ = ["inspect_boundary"]

_PLAYER_NAMES = ("Alice", "Bob", "Cathy", "Donald", "Emily")


def batch(value: Any) -> Any:
    """Add a game dimension of size one to every state array.

    Visit each array in the given JAX tree and add a new first dimension.
    Keep the tree's structure so an unbatched game-engine state can be
    passed to an HSM call that expects a game batch.

    Args:
        value: An unbatched pytree whose leaves support array indexing.

    Returns:
        A pytree with the same structure and a leading dimension of one on
        each leaf.
    """
    # Give each authority leaf the single-game axis expected by the HSM.
    return jax.tree.map(lambda item: item[None], value)


def acting_legal(environment: Any, state: Any) -> tuple[int, int, jax.Array]:
    """Find the actor's seat, roster number, and legal actions.

    Find the physical seat marked as current, then read that seat's roster
    player number. Use the corresponding game-engine agent name to fetch its
    legal moves and convert the mask to Boolean values.

    Args:
        environment: Hanabi game engine with roster-indexed agents and legal
            moves.
        state: Game-engine state without a batch dimension at the current
            boundary.

    Returns:
        A tuple (seat, roster_player, legal), containing physical Seat ID,
        roster player index, and a Boolean [actions] legality array.
    """
    # Translate the acting physical seat to the engine's roster-indexed agent.
    seat = int(jnp.argmax(state.cur_player_idx))
    roster_player = int(state.seat_order[seat])
    legal = environment.get_legal_moves(state)[
        environment.agents[roster_player]
    ]
    return seat, roster_player, legal.astype(jnp.bool_)


def environment_actions(
    environment: Any,
    acting_roster_player: int | jax.Array,
    action_id: int | jax.Array,
) -> dict[str, jax.Array]:
    """Give the selected action to the acting roster player.

    Build the agent-name dictionary expected by the game engine. Put the
    selected action on the acting player's entry and NOOP on every other
    entry, keeping scalar or batched action shapes as given.

    Args:
        environment: Game engine exposing agent names and num_moves.
        acting_roster_player: Acting roster player index, scalar or [games]
            array.
        action_id: Selected action ID, scalar or matching [games] array.

    Returns:
        A dictionary from agent names to int32 action arrays in the
        broadcast input shape. Nonacting roster players receive the final
        NOOP action ID.
    """
    # Only the acting agent receives the action; everyone else receives NOOP.
    selected = jnp.asarray(action_id, dtype=jnp.int32)
    noop = jnp.asarray(environment.num_moves - 1, dtype=jnp.int32)
    return {
        agent: jnp.where(acting_roster_player == player, selected, noop)
        for player, agent in enumerate(environment.agents)
    }


def replay_prefix(
    environment: Any,
    selected_step: Callable[..., hsm_types.HSMUpdate],
    authority_state: Any,
    hsm_state: hsm_types.HSMState,
    actions: tuple[int, ...],
    rng: jax.Array,
    authority_step: Callable[..., Any] | None = None,
) -> tuple[Any, hsm_types.HSMState, jax.Array]:
    """Apply the given action history to the game and HSM.

    Reject a finished game or an illegal move before each action, then split
    the random key and step the game engine. Pass the before and after
    states to the selected HSM call, wait for its new state, and continue
    with that state. Reject any history that continues after terminal.

    Args:
        environment: Hanabi game engine used for legality and advancement.
        selected_step: Selected-action HSM operation for a size-one batch.
        authority_state: Game-engine state without a batch dimension before
            the given prefix.
        hsm_state: Matching HSM state with a leading size-one batch axis.
        actions: action IDs to apply in order.
        rng: Random key for the next game-engine step.
        authority_step: Optional compiled replacement for
            environment.step_env.

    Returns:
        A tuple (authority_state, hsm_state, rng) containing final unbatched
        authority, size-one batched convention state, and the next runtime
        key. The given state objects are not mutated.

    Raises:
        ValueError: An action is illegal or the prefix continues after
            terminal.
    """
    # Use the same accepted-action operation as the incremental runtime.
    for action_id in actions:
        authority_state, update, rng = advance_action(
            environment, selected_step, authority_state, hsm_state,
            action_id, rng, authority_step,
        )
        hsm_state = update.next_state
    return authority_state, hsm_state, rng


def advance_action(
    environment: Any,
    selected_step: Callable[..., hsm_types.HSMUpdate],
    authority_state: Any,
    hsm_state: hsm_types.HSMState,
    action_id: int,
    rng: jax.Array,
    authority_step: Callable[..., Any] | None = None,
) -> tuple[Any, hsm_types.HSMUpdate, jax.Array]:
    """Apply one authority-legal action and retain its selected HSM verdict.

    Args:
        environment: Hanabi authority with roster-indexed action dictionaries.
        selected_step: Shared compiled or direct selected-action HSM operation.
        authority_state: Current unbatched authority before this action.
        hsm_state: Matching current HSM state with batch width one.
        action_id: Real non-NOOP Canonical Action ID to apply.
        rng: Runtime random key for the authority transition.
        authority_step: Reusable compiled authority operation when available.

    Returns:
        New authority, the complete selected update, and the next random key.

    Raises:
        ValueError: The action is illegal, NOOP, or follows game-over.
    """
    # Reject invalid history before either authority or convention state advances.
    if bool(authority_state.terminal):
        raise ValueError("preset action prefix continues after terminal")
    _, roster, legal = acting_legal(environment, authority_state)
    if (
        isinstance(action_id, bool)
        or not isinstance(action_id, (int, np.integer))
        or not 0 <= action_id < environment.num_moves - 1
        or not bool(legal[action_id])
    ):
        raise ValueError(
            f"preset action {action_id} is illegal or NOOP at turn "
            f"{int(authority_state.turn)}"
        )

    # Authority accepts the action first; convention violations still advance.
    rng, step_key = jax.random.split(rng)
    step = environment.step_env if authority_step is None else authority_step
    _, after, _, _, _ = step(
        step_key, authority_state, environment_actions(environment, roster, action_id)
    )
    update = jax.block_until_ready(selected_step(
        hsm_state, batch(authority_state), batch(after),
        jnp.asarray([action_id], dtype=jnp.int32),
        jnp.ones((1,), dtype=jnp.bool_), jnp.zeros((1,), dtype=jnp.bool_),
    ))
    return after, update, rng


def measurement_time(enabled: bool) -> float:
    """Read the profiler clock only when measurements were requested.

    Args:
        enabled: Whether this operation belongs to a measured profiler workload.

    Returns:
        The current measurement time, or zero without consulting the clock.
    """
    # Capture and verification share the runtime without collecting measurements.
    return time.perf_counter() if enabled else 0.0


def compile_and_run_catalogue(
    topology: game_topology.Topology,
    hsm_state: hsm_types.HSMState,
    authority_state: Any,
    action_ids: jax.Array,
    legal_mask: jax.Array,
    *,
    compiled: (
        Callable[..., profiler_evidence.ProfiledClassification] | None
    ) = None,
    measure: bool = True,
) -> tuple[
    profiler_evidence.ProfiledClassification,
    float,
    float,
    Callable[..., profiler_evidence.ProfiledClassification],
]:
    """Check the action list once and time the HSM call.

    Add the one-game batch dimension to the engine state. Compile the
    action-list evaluator if none was given, then run it and wait for the
    full result. Return the executable for reuse, with compilation and
    execution times kept separate.

    Args:
        topology: Statically compiled game layout.
        hsm_state: Current HSM state with a size-one batch axis.
        authority_state: Matching game-engine state without a batch
            dimension.
        action_ids: Complete action ID catalogue, shaped [1, actions].
        legal_mask: Authority legality with the same shape as action_ids.
        compiled: Optional cached callable compiled for these input shapes.
        measure: Whether to collect compilation and execution durations.

    Returns:
        A tuple (profiled, compilation_seconds, call_seconds, executable).
        ProfiledClassification contains classification and same-call
        evidence; compilation_seconds is zero for a given executable, and
        call_seconds includes waiting for its output. The executable can be
        reused with the same game layout, shapes, and dtypes.
    """
    authority = batch(authority_state)
    compilation_seconds = 0.0
    if compiled is None:
        started = measurement_time(measure)
        compiled = compilation.compile_catalogue(
            topology, hsm_state, authority, action_ids, legal_mask
        )
        compilation_seconds = measurement_time(measure) - started
    # Match selected-step timing by finishing input preparation first.
    jax.block_until_ready((hsm_state, authority, action_ids, legal_mask))
    started = measurement_time(measure)
    profiled = jax.block_until_ready(
        compiled(hsm_state, authority, action_ids, legal_mask)
    )
    return (
        profiled,
        compilation_seconds,
        measurement_time(measure) - started,
        compiled,
    )


def state_bytes(state: hsm_types.HSMState) -> int:
    """Count the HSM array bytes used by one game.

    Read the first game in each HSM state array, multiply its item count by
    its dtype size, and add the totals. This measures stored array values;
    compiler objects and temporary calculation buffers are outside that sum.

    Args:
        state: Batched HSM state with at least one game and uniform leaf
            shapes across lanes.

    Returns:
        The summed byte size of lane zero's leaves, excluding Python
        objects, compiled executables, and temporary device allocations.
    """
    # Count retained arrays separately from the executable's temporary buffers.
    return sum(
        int(leaf[0].size * leaf.dtype.itemsize)
        for leaf in jax.tree.leaves(state)
    )


def _physical_turn_order(
    names_by_seat: tuple[str, ...], first_seat: int
) -> tuple[str, ...]:
    """List player names in turn order from the starting seat.

    Walk the physical seats from first_seat, wrapping around the player
    count. Return the corresponding names so the report shows turn order
    independently of the roster numbering.

    Args:
        names_by_seat: Display names indexed by physical Seat ID.
        first_seat: Physical Seat ID that should start the returned order.

    Returns:
        A tuple containing every name exactly once, wrapping at the final
        seat.
    """
    # Rotate physical seats without changing the roster-to-seat assignment.
    return tuple(
        names_by_seat[seat]
        for seat in hanabi_render.iter_seats(len(names_by_seat), first_seat)
    )


def inspect_boundary(
    config: configuration.ProfilerConfig,
) -> report.BoundaryReport:
    """Replay the configured actions and inspect the resulting game.

    Create a runtime from the requested seed and player count. Advance it
    through every preset action, then inspect the resulting state once and
    return that report.

    Args:
        config: Profiler configuration supplying the initial Game Seed,
            topology, and preset_actions. The full prefix determines the
            actual inspected turn.

    Returns:
        A BoundaryReport from one catalogue evaluation after real authority
        and HSM advancement through the prefix.

    Raises:
        ValueError: The topology is unsupported, a prefix action is illegal,
            or the prefix continues after terminal.
    """
    # Reach the requested real boundary before making its one catalogue call.
    runtime = runtime_lib.BoundaryRuntime(config)
    for action_id in config.preset_actions:
        runtime.advance(action_id)
    return runtime.inspect()


def _display_actions(
    semantic: dict, topology, names: tuple, profiled
) -> tuple:
    """Attach operational capacity evidence to transient action presentation.

    Args:
        semantic: Complete canonical action and hand facts.
        topology: Fixed action geometry.
        names: Display names by physical seat.
        profiled: Original result containing operational capacity flags.

    Returns:
        Legal action presentation rows with their operational warning flags.
    """
    # Capacity belongs in the profiler appendix, never in approved semantic data.
    rows = action_report.action_rows(
        semantic, topology=topology, names_by_seat=names
    )
    return tuple(
        {
            **row,
            "capacity_overflow": bool(
                profiled.result.capacity_overflow[0, row["action_id"]]
            ),
        }
        for row in rows
    )


def project_boundary(
    config: configuration.ProfilerConfig,
    topology: game_topology.Topology,
    environment: Any,
    authority_state: Any,
    hsm_state: hsm_types.HSMState,
    profiled: profiler_evidence.ProfiledClassification,
    legal: jax.Array,
    first_seat: int,
    acting_seat: int,
    *,
    semantic: dict | None = None,
    measure: bool = True,
) -> tuple[dict[str, Any], float]:
    """Build the display fields and time that work.

    Assign names from the starting seat, then build the player, actual-hand,
    legal-action, game-state, and card-note rows. Collect those Python
    values into a dictionary and return it with the elapsed formatting time.

    Args:
        config: Current boundary metadata.
        topology: Statically compiled game layout.
        environment: Hanabi game engine used to format public game facts.
        authority_state: Current game-engine state without a batch
            dimension.
        hsm_state: Matching HSM state with a size-one batch axis.
        profiled: Classification and evidence from the single catalogue
            call.
        legal: Unbatched game-engine legality for the acting player.
        first_seat: Seat ID of the reset starter, anchoring display names.
        acting_seat: Seat ID of the current player.
        semantic: Already projected canonical facts, when supplied by the runtime.
        measure: Whether to measure host presentation preparation.

    Returns:
        A tuple (fields, seconds) containing the host field dictionary
        accepted by boundary_report and the measured projection duration.
    """
    # Format the completed calculation; none of these rows reruns semantics.
    projection_started = measurement_time(measure)
    names_by_seat = tuple(
        _PLAYER_NAMES[(seat - first_seat) % config.num_players]
        for seat in range(config.num_players)
    )
    if semantic is None:
        semantic = snapshot_lib.project_snapshot(
            authority_state, hsm_state, profiled, legal, config.turn
        )
    roster_by_seat = tuple(map(int, authority_state.seat_order))
    players, authority_hands = snapshot_display.player_rows(
        semantic, names_by_seat, roster_by_seat
    )
    actions = _display_actions(semantic, topology, names_by_seat, profiled)
    rows = snapshot_display.game_state_rows(
        semantic, names_by_seat, roster_by_seat
    )
    beliefs = snapshot_display.belief_rows(semantic)
    fields = {
        "player_names_by_seat": names_by_seat,
        "physical_turn_order": _physical_turn_order(names_by_seat, first_seat),
        "roster_player_by_seat": roster_by_seat,
        "players": players,
        "authority_hands": authority_hands,
        "game_state_rows": rows,
        "snapshot": semantic,
        "beliefs": beliefs,
        "actions": actions,
        "legal_action_count": int(np.asarray(legal, dtype=bool).sum()),
    }
    return fields, measurement_time(measure) - projection_started


def boundary_report(
    config: configuration.ProfilerConfig,
    topology: game_topology.Topology,
    hsm_state: hsm_types.HSMState,
    acting_seat: int,
    acting_roster: int,
    projection: dict[str, Any],
    timings: dict[str, float],
    *,
    measure: bool = True,
) -> report.BoundaryReport:
    """Combine display fields with game details and timings.

    Read the configured seed, action history, actor, and game layout into a
    BoundaryReport. Add the HSM state size, stored overflow flag, and
    one-call count, then attach the given display fields and timing values.

    Args:
        config: Initial layout and inspected action-prefix metadata.
        topology: Statically compiled game layout.
        hsm_state: Inspected HSM state with a size-one batch axis.
        acting_seat: Seat ID of the current player.
        acting_roster: Corresponding roster player coordinate.
        projection: Host fields returned by project_boundary.
        timings: Durations in seconds for completed profiling stages.
        measure: Whether to count persistent state bytes for the profiler.

    Returns:
        The complete boundary report, including capacity and work counters.
    """
    # Attach measured work and boundary metadata to the completed display rows.
    return report.BoundaryReport(
        run_seed=config.seed,
        game_index=config.game_index,
        game_seed=config.seed + config.game_index,
        replay_boundary=config.turn,
        num_players=topology.num_players,
        hand_size=topology.hand_size,
        action_count=topology.action_count,
        turn=config.turn,
        played_actions=config.preset_actions,
        observer_seat=acting_seat,
        acting_seat=acting_seat,
        acting_roster_player=acting_roster,
        hsm_state_bytes=state_bytes(hsm_state) if measure else 0,
        existing_capacity_overflow=bool(hsm_state.capacity_overflow[0]),
        hsm_call_count=1,
        timings=timings,
        **projection,
    )
