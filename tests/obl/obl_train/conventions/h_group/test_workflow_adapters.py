"""Canonical authority-adapter evidence through the selected-training seam."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import jaxmarl
import pytest

from llm_hanabi.game_seed import keys_from_game_seed_range
from obl.obl_train.conventions.h_group import HGroupRuntime


def _selected_pair(info: dict[str, Any]) -> tuple[bool, bool]:
    """Return the acting player's durable Follow/Violation observation."""

    actor = int(jnp.argmax(info["is_acting_player"]))
    return bool(info["hsm_follow"][actor]), bool(info["hsm_violation"][actor])


def _step(
    environment: Any,
    state: Any,
    key: jnp.ndarray,
    action_id: int,
    *,
    transformed: bool = False,
) -> tuple[Any, dict[str, Any]]:
    """Advance one authority-legal action through the wrapped environment."""

    actor_seat = int(jnp.argmax(state.env_state.cur_player_idx))
    acting_agent = int(state.env_state.seat_order[actor_seat])
    hand_size = 5 if environment.num_agents <= 3 else 4
    noop_action_id = 2 * hand_size + 10 * (environment.num_agents - 1)
    actions = {
        agent: jnp.asarray(
            action_id if index == acting_agent else noop_action_id,
            dtype=jnp.int32,
        )
        for index, agent in enumerate(environment.agents)
    }
    operation = jax.jit(environment.step) if transformed else environment.step
    _, next_state, _, _, info = operation(key, state, actions)
    return next_state, info


@pytest.mark.jax
def test_wrapped_authority_normalization_is_stable_under_jit() -> None:
    """Eager and transformed wrapper calls publish identical classifications."""

    environment = HGroupRuntime().wrap_environment(jaxmarl.make("hanabi", num_agents=2))
    reset_key = keys_from_game_seed_range(34, 1)[0]
    _, eager_state = environment.reset(reset_key)
    _, transformed_state = jax.jit(environment.reset)(reset_key)

    _, eager_info = _step(environment, eager_state, reset_key, 5)
    _, transformed_info = _step(
        environment,
        transformed_state,
        reset_key,
        5,
        transformed=True,
    )

    assert (
        _selected_pair(eager_info)
        == _selected_pair(transformed_info)
        == (
            False,
            True,
        )
    )


@pytest.mark.jax
def test_hand_compaction_preserves_chronology_through_wrapper_observations() -> None:
    """A played card, replacement draw, and shifted hand retain replay meaning."""

    environment = HGroupRuntime().wrap_environment(jaxmarl.make("hanabi", num_agents=2))
    reset_key = keys_from_game_seed_range(33, 1)[0]
    _, state = environment.reset(reset_key)

    state, first = _step(environment, state, reset_key, 5)
    _, second = _step(environment, state, jax.random.fold_in(reset_key, 1), 5)

    assert _selected_pair(first) == (False, True)
    assert _selected_pair(second) == (False, True)
    assert first["hsm_generation_was_reset"].tolist() == [False, False]
    assert second["hsm_generation_was_reset"].tolist() == [False, False]


@pytest.mark.jax
def test_terminal_transition_publishes_completed_replay_identity() -> None:
    """The wrapper reports the completed archive before activating its reset."""

    environment = HGroupRuntime().wrap_environment(jaxmarl.make("hanabi", num_agents=2))
    reset_key = keys_from_game_seed_range(6, 1)[0]
    _, state = environment.reset(reset_key)
    info: dict[str, Any] = {}
    for turn in range(3):
        state, info = _step(
            environment,
            state,
            jax.random.fold_in(reset_key, turn),
            5,
        )

    assert info["hsm_generation_was_reset"].tolist() == [True, True]
    assert info["hsm_completed_transition_count"].tolist() == [3, 3]
    assert info["hsm_completed_terminal"].tolist() == [True, True]
    assert all(value != 0 for value in info["hsm_completed_generation_id"].tolist())
