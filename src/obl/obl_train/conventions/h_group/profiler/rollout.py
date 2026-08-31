"""Selected Rollout Timing for committed real-action corpora."""

from __future__ import annotations

from time import perf_counter
from typing import Any, Callable

import jax
import jax.numpy as jnp
import jaxmarl
import numpy as np

from llm_hanabi.game_seed import key_from_game_seed, runtime_key_from_game_seed

from ..machine import HSM
from ..topology import Topology
from ..types import HSMState, HSMUpdate
from .configuration import ProfilerConfig
from .corpus import load_corpus
from .inspection import _state_bytes
from .report import RolloutReport, structured_rollout
from .text import render_rollout


def _select_lanes(choose: jax.Array, selected: Any, otherwise: Any) -> Any:
    """Freeze inactive authority lanes after their games complete."""

    def select(left: jax.Array, right: jax.Array) -> jax.Array:
        mask = choose.reshape((choose.shape[0],) + (1,) * (left.ndim - 1))
        return jnp.where(mask, left, right)

    return jax.tree.map(select, selected, otherwise)


def _reset_games(environment: Any, seeds: tuple[int, ...]) -> Any:
    """Reset the synchronized authority batch under the Game Seed contract."""

    keys = jnp.stack([key_from_game_seed(seed) for seed in seeds])
    _, authority = jax.vmap(environment.reset)(keys)
    return authority


def _selected_legality(
    environment: Any, authority: Any, selected: jax.Array
) -> tuple[jax.Array, jax.Array]:
    """Return acting roster players and selected legality from one mask build."""

    actor_seat = jnp.argmax(authority.cur_player_idx, axis=1)
    acting_roster = jnp.take_along_axis(
        authority.seat_order, actor_seat[:, None], axis=1
    )[:, 0].astype(jnp.int32)
    legal_dict = jax.vmap(environment.get_legal_moves)(authority)
    legal = jnp.stack([legal_dict[agent] for agent in environment.agents], axis=1)
    batch = jnp.arange(selected.shape[0], dtype=jnp.int32)
    selected_legal = legal[batch, acting_roster, selected].astype(jnp.bool_)
    return acting_roster, selected_legal


def _environment_actions(
    environment: Any, acting_roster: jax.Array, selected: jax.Array
) -> dict[str, jax.Array]:
    """Place each selected action on its acting roster-player coordinate."""

    noop = jnp.asarray(environment.num_moves - 1, dtype=jnp.int32)
    return {
        agent: jnp.where(acting_roster == player, selected, noop)
        for player, agent in enumerate(environment.agents)
    }


def _disabled_step(
    state: HSMState,
    authority_before: Any,
    authority_after: Any,
    selected: jax.Array,
    selected_legal: jax.Array,
    reset_mask: jax.Array,
) -> HSMUpdate:
    """Return same-shape inert outputs for the HSM-disabled executable."""

    del authority_before, authority_after, selected, reset_mask
    false = jnp.zeros_like(selected_legal)
    return HSMUpdate(state, false, false, false)


def _compile_step(
    machine: HSM,
    enabled: bool,
    state: HSMState,
    authority: Any,
) -> tuple[Callable[..., HSMUpdate], float]:
    """Compile one topology- and batch-width-specific selected executable."""

    operation = machine.step_selected if enabled else _disabled_step
    batch_size = state.hand_card_ids.shape[0]
    selected = jnp.full((batch_size,), machine.topology.noop_action_id, jnp.int32)
    false = jnp.zeros((batch_size,), dtype=jnp.bool_)
    started = perf_counter()
    compiled = (
        jax.jit(operation)
        .lower(state, authority, authority, selected, false, false)
        .compile()
    )
    return compiled, perf_counter() - started


def _game_actions(
    games: list[dict[str, Any]], turn: int, active: jax.Array, noop: int
) -> jax.Array:
    """Build one synchronized selected-action vector from committed histories."""

    return jnp.asarray(
        [
            game["actions"][turn] if bool(active[index]) else noop
            for index, game in enumerate(games)
        ],
        dtype=jnp.int32,
    )


def _validate_corpus(
    document: list[list[int]], num_players: int, num_games: int
) -> list[dict[str, Any]]:
    """Validate and repeat committed seed/history pairs to the batch width."""

    if not isinstance(document, list) or not document:
        raise ValueError(f"{num_players}p profiler corpus is empty or invalid")
    if any(not isinstance(actions, list) or not actions for actions in document):
        raise ValueError(f"{num_players}p profiler corpus has an invalid history")
    return [
        {
            "game_seed": lane % len(document),
            "actions": document[lane % len(document)],
        }
        for lane in range(num_games)
    ]


def _complete_games(
    games: list[dict[str, Any]], authority: Any
) -> tuple[dict[str, Any], ...]:
    """Check terminal score facts and project concise completion rows."""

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


def _run_turns(
    environment: Any,
    compiled: Callable[..., HSMUpdate],
    authority: Any,
    state: HSMState,
    games: list[dict[str, Any]],
    rng: jax.Array,
) -> tuple[Any, HSMState, tuple[dict[str, Any], ...], tuple[int, int, int]]:
    """Step authority outside, then time one compiled HSM call per turn."""

    active = jnp.ones((len(games),), dtype=jnp.bool_)
    timed_turns = []
    totals = [0, 0, 0]
    max_turns = max(len(game["actions"]) for game in games)
    for turn in range(max_turns):
        selected = _game_actions(games, turn, active, environment.num_moves - 1)
        acting_roster, legal = _selected_legality(environment, authority, selected)
        if not bool(jnp.all(~active | legal)):
            raise ValueError(f"corpus action is illegal at synchronized turn {turn}")
        split_keys = jax.vmap(jax.random.split)(rng)
        rng, step_keys = split_keys[:, 0], split_keys[:, 1]
        _, stepped, _, done, _ = jax.vmap(environment.step_env)(
            step_keys,
            authority,
            _environment_actions(environment, acting_roster, selected),
        )
        after = _select_lanes(active, stepped, authority)
        started = perf_counter()
        update = jax.block_until_ready(
            compiled(
                state,
                authority,
                after,
                selected,
                active & legal,
                jnp.zeros_like(active),
            )
        )
        duration = perf_counter() - started
        timed_turns.append({"turn": turn, "duration_seconds": duration})
        totals[0] += int(jnp.sum(update.follows & active))
        totals[1] += int(jnp.sum(update.violations & active))
        totals[2] += int(jnp.sum(update.capacity_overflow & active))
        state = update.next_state
        authority = after
        active &= ~done["__all__"]
    if bool(jnp.any(active)):
        raise ValueError("corpus histories ended before authority termination")
    return authority, state, tuple(timed_turns), tuple(totals)


def time_rollout(config: ProfilerConfig) -> dict[str, object]:
    """Run synchronized selected-action timing over committed corpus games."""

    started = perf_counter()
    document = load_corpus(config.num_players)
    games = _validate_corpus(document, config.num_players, config.num_games)
    topology = Topology.standard(config.num_players)
    environment = jaxmarl.make("hanabi", num_agents=config.num_players)
    seeds = tuple(int(game["game_seed"]) for game in games)
    authority = _reset_games(environment, seeds)
    machine = HSM(topology)
    state = machine.initialize(authority)
    jax.block_until_ready(state)
    initialization = perf_counter() - started
    compiled, compilation = _compile_step(
        machine, not config.disable_hsm, state, authority
    )
    rng = jnp.stack([runtime_key_from_game_seed(seed) for seed in seeds])
    authority, state, timed_turns, totals = _run_turns(
        environment, compiled, authority, state, games, rng
    )
    report = RolloutReport(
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
        hsm_state_bytes_per_game=_state_bytes(state),
        initialization_seconds=initialization,
        compilation_seconds=compilation,
    )
    document = structured_rollout(report)
    document["text"] = render_rollout(report)
    return document
