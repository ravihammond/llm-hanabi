"""Canonical HSM environment boundary for compiled environment rollouts."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
from flax import struct
from jaxmarl.environments.multi_agent_env import MultiAgentEnv
from jaxmarl.wrappers.baselines import JaxMARLWrapper

from .projections.selected import FollowViolation, evaluate_selected_action
from .replay import CanonicalReplay, HGroupLaneState

_REPLAY = CanonicalReplay()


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
        self._mcvp_enabled = mcvp_enabled

    def reset(self, key: jnp.ndarray, **kwargs: Any) -> tuple[Any, HGroupWrapperState]:
        """Reset authority and initialize exactly one HSM Archive Generation."""

        obs, env_state = self._env.reset(key, **kwargs)
        lane = _REPLAY.initialize_from_authority(
            generation_id=_REPLAY.generation_id(key),
            authority_state=env_state,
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
        legal_by_agent = jnp.stack(
            [
                self._env.get_legal_moves(state.env_state)[agent_id]
                for agent_id in self.agents
            ]
        )
        authority_legal = legal_by_agent[acting_agent].astype(jnp.bool_)
        canonical_legal = _REPLAY.project_legal_actions(
            state.hsm_lane.archive,
            authority_legal,
        )
        classification = evaluate_selected_action(
            state.hsm_lane,
            selected_action_id=selected_action,
            num_players=self.num_agents,
            mcvp_enabled=self._mcvp_enabled,
            authority_legal_action_mask=canonical_legal,
        )

        step_key, reset_key = jax.random.split(key)
        stepped_obs, stepped_env_state, reward, done, authority_info = (
            self._env.step_env(step_key, state.env_state, action)
        )
        advanced_lane = _REPLAY.advance(
            state.hsm_lane,
            selected_action_id=selected_action,
        )
        next_generation_id = _next_generation_id(state.hsm_lane.archive.generation_id)

        def reset_generation(_: None) -> tuple[Any, Any, HGroupLaneState]:
            """Construct replacement authority and archive state after terminal."""

            reset_obs, reset_env_state = self._env.reset(reset_key)
            reset_lane = _REPLAY.initialize_from_authority(
                generation_id=next_generation_id,
                authority_state=reset_env_state,
            )
            return reset_obs, reset_env_state, reset_lane

        def keep_generation(_: None) -> tuple[Any, Any, HGroupLaneState]:
            return stepped_obs, stepped_env_state, advanced_lane

        generation_was_reset = done["__all__"]
        obs, next_env_state, lane = jax.lax.cond(
            generation_was_reset,
            reset_generation,
            keep_generation,
            operand=None,
        )
        constraint_info = _constraint_info(
            classification,
            num_agents=self.num_agents,
            acting_agent_index=acting_agent,
        )
        info = _h_group_step_info(
            authority_info=authority_info,
            authority_reward=reward,
            constraint_info=constraint_info,
            generation_was_reset=generation_was_reset,
            agents=self.agents,
        )
        return (
            obs,
            HGroupWrapperState(env_state=next_env_state, hsm_lane=lane),
            reward,
            done,
            info,
        )


def _next_generation_id(generation_id: jnp.ndarray) -> jnp.ndarray:
    """Return a nonzero lane-local generation identity with wrap handling."""

    candidate = generation_id + jnp.asarray(1, dtype=jnp.uint32)
    return jnp.where(candidate == 0, jnp.asarray(1, dtype=jnp.uint32), candidate)


def _constraint_info(
    result: FollowViolation,
    *,
    num_agents: int,
    acting_agent_index: jnp.ndarray,
) -> dict[str, jnp.ndarray]:
    """Project the selected result onto its acting-agent rollout fields."""

    if num_agents < 2 or num_agents > 5:
        raise ValueError("HSM constraint projection requires two to five agents")
    if acting_agent_index.shape != () or acting_agent_index.dtype != jnp.dtype(
        jnp.int8
    ):
        raise ValueError("acting agent index violates its fixed scalar schema")
    if not isinstance(acting_agent_index, jax.core.Tracer):
        agent_index = int(acting_agent_index)
        if agent_index < 0 or agent_index >= num_agents:
            raise ValueError("acting agent is outside the environment topology")

    is_acting_player = jnp.arange(num_agents, dtype=jnp.int8) == acting_agent_index
    acting_mask = is_acting_player.astype(jnp.float32)
    return jax.lax.stop_gradient(
        {
            "is_acting_player": is_acting_player,
            "hsm_follow": acting_mask * result.follows.astype(jnp.float32),
            "hsm_violation": acting_mask * result.violates.astype(jnp.float32),
        }
    )


def _h_group_step_info(
    *,
    authority_info: dict[str, Any],
    authority_reward: dict[str, jnp.ndarray],
    constraint_info: dict[str, jnp.ndarray],
    generation_was_reset: jnp.ndarray,
    agents: list[str],
) -> dict[str, Any]:
    """Publish detached canonical HSM observations and authority reward."""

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
        }
    )
    return info
