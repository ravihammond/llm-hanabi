"""Canonical HSM environment boundary for compiled environment rollouts."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
from flax import struct
from jaxmarl.environments.multi_agent_env import MultiAgentEnv
from jaxmarl.wrappers.baselines import JaxMARLWrapper

from .replay.archive import ArchiveReplay
from .replay.lane import (
    HGroupLaneState,
    advance_h_group_lane_with_reset,
    initialize_h_group_lane,
)
from .replay.normalization import boundary_zero_from_jaxmarl_state
from .replay.state import generation_id_from_game_seed_key
from .runtime import (
    evaluate_h_group_selected_action,
    h_group_constraint_info,
)


@struct.dataclass
class HGroupWrapperState:
    """Authority state and one generation-scoped HSM runtime lane."""

    env_state: Any
    hsm_lane: HGroupLaneState


class HGroupWrapper(JaxMARLWrapper):
    """Run canonical HSM classification without changing Hanabi authority.

    The wrapper owns one archive per environment lane. It observes the
    already-authority-legal action selected by the policy, records its accepted
    transition before any auto-reset replacement, and adds only the detached
    selected-action classification to step ``info``.
    """

    def __init__(
        self,
        env: MultiAgentEnv,
        *,
        mcvp_enabled: bool = False,
    ) -> None:
        """Own an HSM engine with static authority topology and MCVP behavior.

        Args:
            env: Hanabi authority wrapped by selected-action HSM training.
            mcvp_enabled: Whether the static Minimum Clue Value Principle is
                enabled.
        """

        super().__init__(env)
        self._replay = ArchiveReplay()
        self._mcvp_enabled = mcvp_enabled

    def reset(self, key: jnp.ndarray, **kwargs: Any) -> tuple[Any, HGroupWrapperState]:
        """Reset authority and initialize exactly one HSM Archive Generation."""

        obs, env_state = self._env.reset(key, **kwargs)
        lane = initialize_h_group_lane(
            self._replay,
            generation_id=generation_id_from_game_seed_key(key),
            boundary_zero_game=boundary_zero_from_jaxmarl_state(env_state),
        )
        return obs, HGroupWrapperState(env_state=env_state, hsm_lane=lane)

    def step(
        self,
        key: jnp.ndarray,
        state: HGroupWrapperState,
        action: dict[str, jnp.ndarray],
        adaptive_constraint_lambda: Any = jnp.asarray(0.0),
    ) -> tuple[
        Any,
        HGroupWrapperState,
        dict[str, jnp.ndarray],
        dict[str, jnp.ndarray],
        dict[str, Any],
    ]:
        """Advance one authority-legal action and classify it without shaping.

        Args:
            key: JAX environment step key.
            state: Authority and HSM lane state.
            action: Per-agent authority actions.
            adaptive_constraint_lambda: Unused caller-owned constraint state.

        Returns:
            Standard JAXMARL step outputs with detached HSM metrics.
        """

        del adaptive_constraint_lambda
        actor_seat = jnp.argmax(state.env_state.cur_player_idx).astype(jnp.int8)
        acting_agent = state.env_state.seat_order[actor_seat].astype(jnp.int8)
        selected_by_agent = jnp.stack([action[agent_id] for agent_id in self.agents])
        selected_action = selected_by_agent[acting_agent].astype(jnp.int8)
        classification = evaluate_h_group_selected_action(
            state.hsm_lane,
            selected_action_id=selected_action,
            num_players=self.num_agents,
            mcvp_enabled=self._mcvp_enabled,
        )

        step_key, reset_key = jax.random.split(key)
        stepped_obs, stepped_env_state, reward, done, authority_info = (
            self._env.step_env(step_key, state.env_state, action)
        )
        next_generation_id = _next_generation_id(state.hsm_lane.archive.generation_id)

        def reset_authority(_: None) -> tuple[Any, Any]:
            """Construct replacement authority state after terminal."""

            reset_obs, reset_env_state = self._env.reset(reset_key)
            return reset_obs, reset_env_state

        def keep_authority(_: None) -> tuple[Any, Any]:
            return stepped_obs, stepped_env_state

        generation_was_reset = done["__all__"]
        obs, next_env_state = jax.lax.cond(
            generation_was_reset,
            reset_authority,
            keep_authority,
            operand=None,
        )
        advance = advance_h_group_lane_with_reset(
            self._replay,
            state.hsm_lane,
            selected_action_id=selected_action,
            reset_requested=generation_was_reset,
            reset_generation_id=next_generation_id,
            reset_boundary_zero_game=boundary_zero_from_jaxmarl_state(next_env_state),
        )
        constraint_info = h_group_constraint_info(
            classification,
            num_agents=self.num_agents,
            acting_agent_index=acting_agent,
        )
        info = _h_group_step_info(
            authority_info=authority_info,
            authority_reward=reward,
            constraint_info=constraint_info,
            generation_was_reset=generation_was_reset,
            completed_lane=advance.completed_lane,
            agents=self.agents,
        )
        return (
            obs,
            HGroupWrapperState(env_state=next_env_state, hsm_lane=advance.active_lane),
            reward,
            done,
            info,
        )


def _next_generation_id(generation_id: jnp.ndarray) -> jnp.ndarray:
    """Return a nonzero lane-local generation identity with wrap handling."""

    candidate = generation_id + jnp.asarray(1, dtype=jnp.uint32)
    return jnp.where(candidate == 0, jnp.asarray(1, dtype=jnp.uint32), candidate)


def _h_group_step_info(
    *,
    authority_info: dict[str, Any],
    authority_reward: dict[str, jnp.ndarray],
    constraint_info: dict[str, jnp.ndarray],
    generation_was_reset: jnp.ndarray,
    completed_lane: HGroupLaneState,
    agents: list[str],
) -> dict[str, Any]:
    """Publish detached canonical HSM observations and authority reward.

    Args:
        authority_info: Per-step Game Authority information copied before HSM
            fields are attached.
        authority_reward: Authority reward keyed by agent name.
        constraint_info: Current selected-action Follow/Violation observations
            with one row per agent.
        generation_was_reset: Scalar sentinel indicating that the just-finished
            Archive Generation was terminal and the active lane was replaced.
        completed_lane: Pre-reset lane retained for completed-generation
            reporting. It is ignored when ``generation_was_reset`` is false.
        agents: Stable agent order used for every published leading axis.

    Returns:
        Authority information extended with environment reward, selected HSM
        observations, and completed-generation sentinels. On reset,
        ``hsm_completed_generation_id``, ``hsm_completed_transition_count``,
        and ``hsm_completed_terminal`` describe the retained terminal archive;
        otherwise their sentinel values are zero, zero, and false. Every added
        field has shape ``[num_agents]`` and is detached from lane mutation.
    """

    num_agents = len(agents)
    env_reward = jnp.asarray([authority_reward[agent] for agent in agents])
    info = dict(authority_info)
    info.update(
        {
            "env_reward": env_reward,
            "is_acting_player": constraint_info["is_acting_player"],
            "hsm_follow": constraint_info["hsm_follow"],
            "hsm_violation": constraint_info["hsm_violation"],
            "hsm_generation_was_reset": jnp.full((num_agents,), generation_was_reset),
            "hsm_completed_generation_id": jnp.full(
                (num_agents,),
                jnp.where(
                    generation_was_reset,
                    completed_lane.archive.generation_id,
                    jnp.uint32(0),
                ),
            ),
            "hsm_completed_transition_count": jnp.full(
                (num_agents,),
                jnp.where(
                    generation_was_reset,
                    completed_lane.archive.transition_count,
                    jnp.int16(0),
                ),
            ),
            "hsm_completed_terminal": jnp.full(
                (num_agents,),
                generation_was_reset
                & completed_lane.archive.terminal[
                    completed_lane.archive.transition_count
                ],
            ),
        }
    )
    return info
