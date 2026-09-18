# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Measure selected-action HSM calls while replaying saved games.

Use time_rollout to run the saved histories for a player count as one game
batch. The game engine advances outside the HSM timer, and completed games
keep their final state while the remaining histories finish.
"""

from __future__ import annotations

from collections.abc import Callable
import time
from typing import Any

import jax
import jax.numpy as jnp
import jaxmarl
import numpy as np

from rl import game_seed
from rl.hsm_profiler.performance import PerformanceMetrics
from rl.conventions.h_group import batching
from rl.conventions.h_group import game_topology
from rl.conventions.h_group import hsm_types
from rl.conventions.h_group import semantic_model
from rl.conventions.h_group.profiler import boundary_inspection
from rl.conventions.h_group.profiler import compilation
from rl.conventions.h_group.profiler import configuration
from rl.conventions.h_group.profiler import corpus
from rl.conventions.h_group.profiler import report as report_lib
from rl.conventions.h_group.profiler import report_text


def _reset_games(environment: Any, seeds: tuple[int, ...]) -> Any:
    """Reset a game batch from the given seeds.

    Turn each Game Seed into its reset key, preserving the input order.
    Apply the game engine's reset function across those keys and return the
    stacked states in the same order as the saved histories.

    Args:
        environment: JAXMARL Hanabi environment exposing reset(key).
        seeds: Nonempty tuple of Game Seeds, one per synchronized lane.

    Returns:
        Game-engine state with a leading game axis of len(seeds), in the
        given seed order.
    """

    # Turn each Game Seed into its reset key, preserving the input order.
    keys = jnp.stack([game_seed.key_from_game_seed(seed) for seed in seeds])
    _, authority = jax.vmap(environment.reset)(keys)
    return authority


def _selected_legality(
    environment: Any, authority: Any, selected: jax.Array
) -> tuple[jax.Array, jax.Array]:
    """Find the acting roster player and check each selected action.

    Read the current physical seat in each game and translate it through
    seat_order. Build the legal-action arrays from the game engine, then
    select the chosen action's legality for the correct roster player.

    Args:
        environment: Hanabi game engine exposing roster-indexed legal moves.
        authority: Game-engine state with a leading game dimension at the
            current turn.
        selected: action ID for each game lane.

    Returns:
        A tuple (acting_roster, selected_legal), each shaped [batch],
        containing integer roster player indices and Boolean selected-action
        legality.
    """

    # Read the current physical seat in each game and translate it through seat_order.
    actor_seat = jnp.argmax(authority.cur_player_idx, axis=1)
    acting_roster = jnp.take_along_axis(
        authority.seat_order, actor_seat[:, None], axis=1
    )[:, 0].astype(jnp.int32)
    legal_dict = jax.vmap(environment.get_legal_moves)(authority)
    legal = jnp.stack([legal_dict[agent] for agent in environment.agents], axis=1)
    lanes = jnp.arange(selected.shape[0], dtype=jnp.int32)
    selected_legal = legal[lanes, acting_roster, selected].astype(jnp.bool_)
    return acting_roster, selected_legal


def _compile_step(
    machine: semantic_model.HSM,
    enabled: bool,
    state: hsm_types.HSMState,
    authority: Any,
    metrics: PerformanceMetrics,
) -> tuple[Callable[..., hsm_types.HSMUpdate], float]:
    """Compile the selected HSM step and measure compilation time.

    Call the shared compiler with the given states and HSM enablement
    setting. Return its executable together with the elapsed time, keeping
    that cost separate from the later per-turn measurements.

    Args:
        machine: HSM configured for the shared game layout.
        enabled: Whether selected execution should advance and classify HSM
            state.
        state: Representative batched HSM state for compilation.
        authority: Example game-engine state matching the game batch.
        metrics: Shared owner of compiler timing, cache evidence, and buffers.

    Returns:
        A tuple (executable, seconds) containing the fixed-shape
        selected-step callable and its measured compilation duration.
    """

    # Call the shared compiler with the given states and HSM enablement setting.
    compiled = metrics.compile(
        "selected",
        lambda: compilation.compile_selected_step(
            machine, state, authority, enabled=enabled
        ),
    )
    return compiled, metrics.compilations["selected"]["seconds"]


def _game_actions(
    games: list[dict[str, Any]], turn: int, active: jax.Array, noop: int
) -> jax.Array:
    """Read the next saved action for each unfinished game.

    Use the shared turn number to read each active game's action history.
    Give finished games NOOP instead, so their shorter histories are not
    read past their last action.

    Args:
        games: Seed and action-history rows for each synchronized game lane.
        turn: Common action-history index for this batch step.
        active: Boolean vector identifying lanes that have not terminated.
        noop: action ID used to pad completed game lanes.

    Returns:
        Selected action IDs with shape [batch].
    """

    # Use the shared turn number to read each active game's action history.
    return jnp.asarray(
        [
            game["actions"][turn] if bool(active[index]) else noop
            for index, game in enumerate(games)
        ],
        dtype=jnp.int32,
    )


def _validate_corpus(
    document: list[list[int]], num_players: int, num_games: int, seed: int = 0
) -> list[dict[str, Any]]:
    """Check the history lists and fill the requested game batch.

    Reject an empty corpus or any entry that is not a nonempty list. Repeat
    entries in file order from seed until the requested batch is full,
    keeping each history paired with its original list index as Game Seed.

    Args:
        document: Nonempty list of nonempty action-history lists indexed by
            Game Seed. Individual action IDs are checked during execution.
        num_players: Player count included in validation error messages.
        num_games: Number of synchronized lanes to populate.
        seed: Starting Game Seed, which must exist in the corpus.

    Returns:
        A list of game_seed/actions dictionaries in cyclic corpus order.
        History lists are shared with document; this function does not
        mutate them.

    Raises:
        ValueError: The document is invalid or the starting seed is unavailable.
    """

    # Reject an empty corpus or any entry that is not a nonempty list.
    if not isinstance(document, list) or not document:
        raise ValueError(f"{num_players}p profiler corpus is empty or invalid")
    if any(not isinstance(actions, list) or not actions for actions in document):
        raise ValueError(f"{num_players}p profiler corpus has an invalid history")
    if not 0 <= seed < len(document):
        raise ValueError(
            f"{num_players}p profiler corpus has no Game Seed {seed}; "
            f"choose 0 through {len(document) - 1}"
        )
    return [
        {
            "game_seed": (seed + lane) % len(document),
            "actions": document[(seed + lane) % len(document)],
        }
        for lane in range(num_games)
    ]


def _complete_games(
    games: list[dict[str, Any]], authority: Any
) -> tuple[dict[str, Any], ...]:
    """Check that every game finished and collect its score.

    Read each game's final score and terminal flag in batch order. Raise an
    error if any game is unfinished; otherwise return its Game Seed, saved
    action count, and final score.

    Args:
        games: Seed/history dictionaries in game-batch order, with game_seed
            and actions keys.
        authority: Final batched game engine state with score and terminal
            arrays.

    Returns:
        A tuple of dictionaries, one per game, containing integer game_seed,
        action_count from the given history length, and terminal score.

    Raises:
        ValueError: A game has not finished.
    """

    # Read each game's final score and terminal flag in batch order.
    rows = []
    for index, game in enumerate(games):
        score = int(np.asarray(authority.score[index]))
        if not bool(np.asarray(authority.terminal[index])):
            raise ValueError(f"Game Seed {game['game_seed']} did not terminate")
        rows.append(
            {
                "game_seed": int(game["game_seed"]),
                "action_count": len(game["actions"]),
                "score": score,
            }
        )
    return tuple(rows)


def _time_selected_step(
    compiled: Callable[..., hsm_types.HSMUpdate],
    step_arguments: tuple[Any, ...],
) -> tuple[hsm_types.HSMUpdate, float]:
    """Measure one HSM call after waiting for its inputs.

    Wait for all input arrays to finish their previous work before starting
    the timer. Call the compiled HSM step and wait for its whole result
    before stopping the timer, so game-engine work is excluded.

    Args:
        compiled: Selected-action HSM executable for the batch shape.
        step_arguments: Positional arguments in HSM.step_selected order.

    Returns:
        A tuple (update, seconds) containing the completed HSMUpdate and the
        call duration after synchronizing inputs and outputs. Authority
        advancement and unfinished input work are excluded from the
        duration.
    """
    # Exclude unfinished authority work and input preparation from HSM time.
    jax.block_until_ready(step_arguments)
    started = time.perf_counter()
    update = jax.block_until_ready(compiled(*step_arguments))
    duration = time.perf_counter() - started
    return update, duration


def _step_authority(
    environment: Any,
    authority: Any,
    acting_roster: jax.Array,
    selected: jax.Array,
    active: jax.Array,
    rng: jax.Array,
) -> tuple[Any, jax.Array, jax.Array]:
    """Advance the game batch and keep finished games unchanged.

    Split each game's random key and step the game engine with its selected
    action. Choose the new state only for active games, keep the old state
    for finished games, and return the terminal flags and next keys.

    Args:
        environment: Hanabi game engine used to step the batch.
        authority: Game-engine state with a leading game dimension before
            the turn.
        acting_roster: Roster player number for each game's current actor.
        selected: action ID for each game lane.
        active: Boolean vector identifying lanes that have not terminated.
        rng: Runtime random keys, one per lane.

    Returns:
        A tuple (after, terminal, next_rng): the batched authority with
        inactive lanes preserved, Boolean [batch] flags from game-engine
        stepping, and the next random keys. Keys are advanced for every
        lane.
    """

    # Split each game's random key and step the game engine with its selected action.
    split_keys = jax.vmap(jax.random.split)(rng)
    rng, step_keys = split_keys[:, 0], split_keys[:, 1]
    _, stepped, _, done, _ = jax.vmap(environment.step_env)(
        step_keys,
        authority,
        boundary_inspection.environment_actions(environment, acting_roster, selected),
    )
    after = batching.select_lanes(active, stepped, authority)
    return after, done["__all__"], rng


def _run_turns(
    environment: Any,
    compiled: Callable[..., hsm_types.HSMUpdate],
    authority: Any,
    state: hsm_types.HSMState,
    games: list[dict[str, Any]],
    rng: jax.Array,
) -> tuple[Any, hsm_types.HSMState, tuple[dict[str, Any], ...], tuple[int, int, int]]:
    """Replay the histories and time each shared HSM step.

    Read the active games' actions at each saved turn and reject illegal
    ones. Advance the game engine, time the HSM update, add its Follow,
    Violation, and overflow counts, then mark newly finished games inactive.
    Reject histories that end while any game is still active.

    Args:
        environment: Hanabi game engine used to step the batch.
        compiled: Selected-action HSM executable for the batch shape.
        authority: Initial game-engine state with a leading game dimension.
        state: Matching batched HSM state.
        games: Seed and real action-history rows for each game lane.
        rng: Runtime random keys, one per lane.

    Returns:
        A tuple (authority, state, timed_turns, totals) containing final
        batched states, a tuple of turn/duration_seconds dictionaries, and a
        tuple of Follow, Violation, and Capacity Overflow counts over active
        game-turns.

    Raises:
        ValueError: A selected corpus action is illegal, or games remain
            active after the complete synchronized history has been
            consumed.
    """

    # Read the active games' actions at each saved turn and reject illegal ones.
    active = jnp.ones((len(games),), dtype=jnp.bool_)
    timed_turns = []
    totals = [0, 0, 0]
    max_turns = max(len(game["actions"]) for game in games)
    for turn in range(max_turns):
        selected = _game_actions(games, turn, active, environment.num_moves - 1)
        acting_roster, legal = _selected_legality(environment, authority, selected)
        if not bool(jnp.all(~active | legal)):
            raise ValueError(f"corpus action is illegal at synchronized turn {turn}")
        after, terminal, rng = _step_authority(
            environment, authority, acting_roster, selected, active, rng
        )
        step_arguments = (
            state,
            authority,
            after,
            selected,
            active & legal,
            jnp.zeros_like(active),
        )
        update, duration = _time_selected_step(compiled, step_arguments)
        timed_turns.append({"turn": turn, "duration_seconds": duration})
        totals[0] += int(jnp.sum(update.follows & active))
        totals[1] += int(jnp.sum(update.violations & active))
        totals[2] += int(jnp.sum(update.capacity_overflow & active))
        state = update.next_state
        authority = after
        active &= ~terminal
    if bool(jnp.any(active)):
        raise ValueError("corpus histories ended before authority termination")
    return authority, state, tuple(timed_turns), tuple(totals)


def time_rollout(config: configuration.ProfilerConfig) -> dict[str, object]:
    """Time the HSM while running the saved games to completion.

    Load and repeat the chosen player-count corpus, reset its game batch,
    and initialize the HSM. Compile the selected step, run all saved
    actions, check terminal scores, and return the timing report in text and
    JSON-ready form.

    Args:
        config: Player count, synchronized game count, starting Game Seed,
            and HSM enablement. A configured action prefix does not select
            histories for this workload.

    Returns:
        A versioned rollout dictionary with schema, workload, result, and
        text keys. The result includes synchronized timings and terminal
        game facts.

    Raises:
        ValueError: The player count or history lists are unsupported, an
            action is illegal, or games remain active at the end of the
            histories.
        OSError: The packaged corpus resource cannot be read.
    """

    # Load and repeat the chosen player-count corpus, reset its game batch, and initialize
    # the HSM.
    started = time.perf_counter()
    metrics = PerformanceMetrics(
        config.num_players, config.num_games, not config.disable_hsm
    )
    document = corpus.load_corpus(config.num_players)
    games = _validate_corpus(
        document, config.num_players, config.num_games, config.seed
    )
    topology = game_topology.Topology.standard(config.num_players)
    environment = jaxmarl.make("hanabi", num_agents=config.num_players)
    seeds = tuple(int(game["game_seed"]) for game in games)
    authority = _reset_games(environment, seeds)
    machine = semantic_model.HSM(topology)
    state = machine.initialize(authority)
    jax.block_until_ready(state)
    initialization = time.perf_counter() - started
    compiled, compilation_seconds = _compile_step(
        machine, not config.disable_hsm, state, authority, metrics
    )
    rng = jnp.stack([game_seed.runtime_key_from_game_seed(seed) for seed in seeds])
    metrics.ready("selected step ready (before timed rollout)")
    authority, state, timed_turns, totals = _run_turns(
        environment, compiled, authority, state, games, rng
    )
    for turn in timed_turns:
        metrics.record_turn(turn["duration_seconds"])
    report = report_lib.RolloutReport(
        num_players=config.num_players,
        num_games=config.num_games,
        hsm_enabled=not config.disable_hsm,
        game_seeds=seeds,
        timed_turns=timed_turns,
        games=_complete_games(games, authority),
        follow_count=totals[0],
        violation_count=totals[1],
        capacity_overflow_count=totals[2],
        hsm_call_count=len(timed_turns),
        hsm_state_bytes_per_game=boundary_inspection.state_bytes(state),
        initialization_seconds=initialization,
        compilation_seconds=compilation_seconds,
        performance=metrics.snapshot(boundary_inspection.state_bytes(state)),
    )
    result = report_lib.structured_rollout(report)
    result["text"] = report_text.render_rollout(report)
    return result
