"""JAXMARL authority integration through the durable H-Group runtime seam."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import jaxmarl
import pytest

from llm_hanabi.game_seed import keys_from_game_seed_range
from obl.obl_train.conventions.h_group import runtime as h_group_runtime


@pytest.mark.jax
def test_jaxmarl_action_normalization_composes_with_jit() -> None:
    """An authority reset and accepted action use canonical runtime ownership."""

    authority = jaxmarl.make("hanabi", num_agents=2)
    reset_key = keys_from_game_seed_range(31, 1)[0]
    _, authority_state = authority.reset(reset_key)
    lane = h_group_runtime.initialize_h_group_lane_from_authority(
        generation_id=h_group_runtime.h_group_generation_id(reset_key),
        authority_state=authority_state,
    )

    advanced = jax.jit(
        lambda current: h_group_runtime.advance_h_group_lane(
            current,
            selected_action_id=jnp.asarray(10, dtype=jnp.int8),
        )
    )(lane)

    assert int(advanced.archive.transition_count) == 1
    assert int(advanced.archive.transition_action_id[0]) == 10
    assert int(advanced.archive.transition_actor[0]) == int(
        lane.archive.current_player[0]
    )


@pytest.mark.jax
@pytest.mark.parametrize("num_players", (2, 3, 4, 5))
def test_authority_legal_actions_use_canonical_geometry(
    num_players: int,
) -> None:
    """Every supported topology projects only authority-legal candidates."""

    authority = jaxmarl.make("hanabi", num_agents=num_players)
    reset_key = keys_from_game_seed_range(100 + num_players, 1)[0]
    _, authority_state = authority.reset(reset_key)
    lane = h_group_runtime.initialize_h_group_lane_from_authority(
        generation_id=h_group_runtime.h_group_generation_id(reset_key),
        authority_state=authority_state,
    )
    actor_seat = jnp.argmax(authority_state.cur_player_idx).astype(jnp.int8)
    acting_agent = authority_state.seat_order[actor_seat].astype(jnp.int8)
    legal_by_agent = jnp.stack(
        [
            authority.get_legal_moves(authority_state)[agent]
            for agent in authority.agents
        ]
    )
    authority_legal = legal_by_agent[acting_agent].astype(jnp.bool_)

    canonical = h_group_runtime.project_h_group_legal_actions(
        lane,
        authority_legal,
    )

    assert canonical.shape == (49,)
    assert jnp.array_equal(canonical[: authority_legal.size], authority_legal)
    assert not bool(jnp.any(canonical[authority_legal.size :]))


@pytest.mark.jax
def test_multiple_authority_lanes_keep_generation_and_chronology_independent() -> None:
    """The stateless canonical owner safely serves interleaved authority lanes."""

    authority = jaxmarl.make("hanabi", num_agents=2)
    keys = keys_from_game_seed_range(211, 2)
    _, first_state = authority.reset(keys[0])
    _, second_state = authority.reset(keys[1])
    first = h_group_runtime.initialize_h_group_lane_from_authority(
        generation_id=h_group_runtime.h_group_generation_id(keys[0]),
        authority_state=first_state,
    )
    second = h_group_runtime.initialize_h_group_lane_from_authority(
        generation_id=h_group_runtime.h_group_generation_id(keys[1]),
        authority_state=second_state,
    )

    first = h_group_runtime.advance_h_group_lane(
        first,
        selected_action_id=jnp.asarray(10, dtype=jnp.int8),
    )
    second = h_group_runtime.advance_h_group_lane(
        second,
        selected_action_id=jnp.asarray(11, dtype=jnp.int8),
    )
    first = h_group_runtime.advance_h_group_lane(
        first,
        selected_action_id=jnp.asarray(10, dtype=jnp.int8),
    )

    assert first.archive.transition_action_id[:2].tolist() == [10, 10]
    assert second.archive.transition_action_id[:1].tolist() == [11]
    assert int(first.archive.generation_id) != int(second.archive.generation_id)
