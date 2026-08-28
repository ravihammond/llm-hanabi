"""Raw-authority replay and one-call Boundary Catalogue Inspection."""

from __future__ import annotations

from time import perf_counter
from typing import Any

import jax
import jax.numpy as jnp
import jaxmarl
import numpy as np

from llm_hanabi.game_seed import key_from_game_seed, runtime_key_from_game_seed
from obl.obl_train.hanabi_render import (
    format_card_identity,
    format_profiler_game_state,
)

from ..machine import HSM
from ..topology import Topology
from ..types import HSMState
from .configuration import ProfilerConfig
from .report import BoundaryReport

_PLAYER_NAMES = ("Alice", "Bob", "Cathy", "Donald", "Emily")
_COLOR_NAMES = ("Red", "Yellow", "Green", "White", "Blue")


def _batch(value: Any) -> Any:
    """Add one game batch axis to an authority state."""

    return jax.tree.map(lambda item: item[None], value)


def _acting_legal(environment: Any, state: Any) -> tuple[int, int, jax.Array]:
    """Return acting seat, acting roster player, and its legal mask."""

    seat = int(jnp.argmax(state.cur_player_idx))
    roster_player = int(state.seat_order[seat])
    legal = environment.get_legal_moves(state)[environment.agents[roster_player]]
    return seat, roster_player, legal.astype(jnp.bool_)


def _environment_actions(
    environment: Any, acting_roster_player: int, action_id: int
) -> dict[str, jax.Array]:
    """Place one selected action on the authority's roster-player axis."""

    return {
        agent: jnp.asarray(
            action_id if player == acting_roster_player else environment.num_moves - 1,
            dtype=jnp.int32,
        )
        for player, agent in enumerate(environment.agents)
    }


def _replay_prefix(
    environment: Any,
    machine: HSM,
    authority_state: Any,
    hsm_state: HSMState,
    actions: tuple[int, ...],
    rng: jax.Array,
) -> tuple[Any, HSMState, jax.Array]:
    """Replay a supplied real prefix through raw authority and selected HSM."""

    for turn, action_id in enumerate(actions):
        _, acting_roster, legal = _acting_legal(environment, authority_state)
        if not 0 <= action_id < environment.num_moves or not bool(legal[action_id]):
            raise ValueError(f"preset action {action_id} is illegal at turn {turn}")
        rng, step_key = jax.random.split(rng)
        _, after, _, done, _ = environment.step_env(
            step_key,
            authority_state,
            _environment_actions(environment, acting_roster, action_id),
        )
        update = machine.step_selected(
            hsm_state,
            _batch(authority_state),
            _batch(after),
            jnp.asarray([action_id], dtype=jnp.int32),
            jnp.ones((1,), dtype=jnp.bool_),
            jnp.zeros((1,), dtype=jnp.bool_),
        )
        hsm_state = jax.block_until_ready(update.next_state)
        authority_state = after
        if bool(done["__all__"]) and turn + 1 != len(actions):
            raise ValueError("preset action prefix continues after terminal")
    return authority_state, hsm_state, rng


def _state_bytes(state: HSMState) -> int:
    """Return physical bytes in one game lane of persistent HSM state."""

    return sum(
        int(leaf[0].size * leaf.dtype.itemsize) for leaf in jax.tree.leaves(state)
    )


def _identity_text(mask: int) -> str:
    """Render a packed Candidate Identity Mask compactly."""

    colors = ("R", "Y", "G", "W", "B")
    identities = [
        f"{colors[index // 5]}{index % 5 + 1}"
        for index in range(25)
        if mask & (1 << index)
    ]
    return ",".join(identities)


def action_description(
    action_id: int,
    *,
    acting_seat: int,
    topology: Topology,
    player_names_by_seat: tuple[str, ...],
) -> str:
    """Translate one environment Action ID into the established reader label."""

    if action_id < topology.hand_size:
        return f"Discard card {action_id}"
    if action_id < 2 * topology.hand_size:
        return f"Play card {action_id - topology.hand_size}"
    color_start = 2 * topology.hand_size
    rank_start = color_start + 5 * (topology.num_players - 1)
    clue_index = action_id - (color_start if action_id < rank_start else rank_start)
    relative_target = clue_index // 5
    clue = (
        _COLOR_NAMES[clue_index % 5]
        if action_id < rank_start
        else str(clue_index % 5 + 1)
    )
    target = (acting_seat + relative_target + 1) % topology.num_players
    return f"Clue {clue} to {player_names_by_seat[target]}"


def _beliefs(
    environment: Any,
    authority_state: Any,
    hsm_state: HSMState,
    acting_seat: int,
) -> tuple[dict[str, Any], ...]:
    """Project acting-player beliefs with a host-only physical overlay."""

    rows = []
    for slot in range(environment.hand_size):
        card_id = int(hsm_state.hand_card_ids[0, acting_seat, slot])
        mask = int(hsm_state.literal_identity_masks[0, acting_seat, card_id])
        rows.append(
            {
                "slot": slot,
                "physical": format_card_identity(
                    environment, authority_state.player_hands[acting_seat, slot]
                ),
                "possibilities": _identity_text(mask),
            }
        )
    return tuple(rows)


def inspect_boundary(config: ProfilerConfig) -> BoundaryReport:
    """Replay one prefix and execute one all-action HSM catalogue call."""

    topology = Topology.standard(config.num_players)
    game_seed = config.seed + config.game_index
    initialization_started = perf_counter()
    environment = jaxmarl.make("hanabi", num_agents=config.num_players)
    _, authority_state = environment.reset(key_from_game_seed(game_seed))
    machine = HSM(topology)
    hsm_state = machine.initialize(_batch(authority_state))
    jax.block_until_ready(hsm_state)
    initialization = perf_counter() - initialization_started
    replay_started = perf_counter()
    authority_state, hsm_state, _ = _replay_prefix(
        environment,
        machine,
        authority_state,
        hsm_state,
        config.preset_actions,
        runtime_key_from_game_seed(game_seed),
    )
    replay = perf_counter() - replay_started
    acting_seat, acting_roster, legal = _acting_legal(environment, authority_state)
    action_ids = jnp.arange(topology.action_count, dtype=jnp.int32)[None, :]
    legal_mask = legal[None, :]
    executable = jax.jit(machine.evaluate_actions)
    compilation_started = perf_counter()
    compiled = executable.lower(
        hsm_state, _batch(authority_state), action_ids, legal_mask
    ).compile()
    compilation = perf_counter() - compilation_started
    call_started = perf_counter()
    result = jax.block_until_ready(
        compiled(hsm_state, _batch(authority_state), action_ids, legal_mask)
    )
    hsm_call = perf_counter() - call_started
    projection_started = perf_counter()
    legal_host = np.asarray(legal, dtype=bool)
    follows = np.asarray(result.follows[0], dtype=bool)
    violations = np.asarray(result.violations[0], dtype=bool)
    overflow = np.asarray(result.capacity_overflow[0], dtype=bool)
    names_by_seat = tuple(
        _PLAYER_NAMES[int(authority_state.seat_order[seat])]
        for seat in range(config.num_players)
    )
    actions = tuple(
        {
            "action_id": action_id,
            "description": action_description(
                action_id,
                acting_seat=acting_seat,
                topology=topology,
                player_names_by_seat=names_by_seat,
            ),
            "follows": bool(follows[action_id]),
            "violations": bool(violations[action_id]),
            "capacity_overflow": bool(overflow[action_id]),
        }
        for action_id in range(topology.action_count)
        if legal_host[action_id]
    )
    rows = format_profiler_game_state(
        environment,
        authority_state,
        turn=config.turn,
        player_names=names_by_seat,
    )
    beliefs = _beliefs(environment, authority_state, hsm_state, acting_seat)
    host_projection = perf_counter() - projection_started
    return BoundaryReport(
        game_seed=game_seed,
        num_players=topology.num_players,
        hand_size=topology.hand_size,
        action_count=topology.action_count,
        turn=config.turn,
        played_actions=config.preset_actions,
        acting_seat=acting_seat,
        acting_roster_player=acting_roster,
        player_names_by_seat=names_by_seat,
        game_state_rows=rows,
        beliefs=beliefs,
        actions=actions,
        hsm_state_bytes=_state_bytes(hsm_state),
        existing_capacity_overflow=bool(hsm_state.capacity_overflow[0]),
        legal_action_count=int(legal_host.sum()),
        hsm_call_count=1,
        timings={
            "initialization": initialization,
            "compilation": compilation,
            "replay": replay,
            "hsm_call": hsm_call,
            "host_projection": host_projection,
            "rendering": 0.0,
        },
    )
