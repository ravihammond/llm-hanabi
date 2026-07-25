"""Canonical HSM environment boundary for compiled environment rollouts."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
from flax import struct
from jaxmarl.environments.multi_agent_env import MultiAgentEnv
from jaxmarl.wrappers.baselines import JaxMARLWrapper

from .api import HSMImplementation
from .archive import HSMArchiveState
from .config import SemanticProfile
from .contract import ActionTimeClassificationRecord
from .evaluation import evaluation_generation_id
from .runtime import (
    HGroupLaneState,
    evaluate_h_group_lane,
    initialize_h_group_lane,
    h_group_constraint_info,
    step_h_group_lane,
)
from .workflow_adapters import (
    JAXMARLHSMAdapter,
    boundary_zero_from_jaxmarl_state,
)


@struct.dataclass
class HGroupWrapperState:
    """Authority state and one generation-scoped HSM lane cache."""

    env_state: Any
    hsm_lane: HGroupLaneState


class HGroupWrapper(JaxMARLWrapper):
    """Run canonical HSM classification without changing Hanabi authority.

    The wrapper owns one archive/cache per environment lane. It observes the
    unmodified authority legal mask before selection, records the accepted
    transition before any auto-reset replacement, and adds only detached HSM
    diagnostics and the acting-agent binary violation to step ``info``.
    """

    def __init__(
        self,
        env: MultiAgentEnv,
        *,
        implementation: HSMImplementation[HSMArchiveState],
        semantic_profile: SemanticProfile,
    ) -> None:
        super().__init__(env)
        self._implementation = implementation
        self._semantic_profile = semantic_profile
        self._adapter = JAXMARLHSMAdapter(implementation)

    def reset(self, key: jnp.ndarray, **kwargs: Any) -> tuple[Any, HGroupWrapperState]:
        """Reset authority and initialize exactly one HSM Archive Generation."""

        obs, env_state = self._env.reset(key, **kwargs)
        lane = initialize_h_group_lane(
            self._implementation,
            generation_id=evaluation_generation_id(key),
            boundary_zero_game=boundary_zero_from_jaxmarl_state(env_state),
            semantic_profile=self._semantic_profile,
        )
        lane, _ = self._prepare_decision(env_state, lane)
        return obs, HGroupWrapperState(env_state=env_state, hsm_lane=lane)

    def step(
        self,
        key: jnp.ndarray,
        state: HGroupWrapperState,
        action: dict[str, jnp.ndarray],
        adaptive_constraint_lambda: Any = jnp.asarray(0.0),
    ) -> tuple[Any, HGroupWrapperState, dict[str, jnp.ndarray], dict[str, jnp.ndarray], dict[str, Any]]:
        """Classify and record one accepted action without direct shaping."""

        del adaptive_constraint_lambda
        actor_seat = jnp.argmax(state.env_state.cur_player_idx).astype(jnp.int8)
        acting_agent = state.env_state.seat_order[actor_seat].astype(jnp.int8)
        selected_by_agent = jnp.stack([action[agent_id] for agent_id in self.agents])
        selected_action = selected_by_agent[acting_agent].astype(jnp.int8)

        obs, next_env_state, reward, done, authority_info = self._env.step(
            key, state.env_state, action
        )
        hsm_success = state.hsm_lane.cache_valid
        obs = jax.tree.map(
            lambda value: jnp.where(hsm_success, value, jnp.zeros_like(value)),
            obs,
        )
        next_env_state = jax.tree.map(
            lambda advanced, original: jnp.where(
                hsm_success,
                advanced,
                original,
            ),
            next_env_state,
            state.env_state,
        )
        reward = jax.tree.map(
            lambda value: jnp.where(hsm_success, value, jnp.zeros_like(value)),
            reward,
        )
        done = jax.tree.map(
            lambda value: jnp.where(hsm_success, value, jnp.zeros_like(value)),
            done,
        )
        authority_info = jax.tree.map(
            lambda value: jnp.where(hsm_success, value, jnp.zeros_like(value)),
            authority_info,
        )
        next_generation_id = _next_generation_id(
            state.hsm_lane.archive.generation_id
        )
        lane, action_time, generation_was_reset = step_h_group_lane(
            self._implementation,
            state.hsm_lane,
            selected_action_id=selected_action,
            replacement_generation_id=next_generation_id,
            replacement_boundary_zero_game=boundary_zero_from_jaxmarl_state(
                next_env_state
            ),
            semantic_profile=self._semantic_profile,
        )
        lane, _ = self._prepare_decision(next_env_state, lane)
        constraint_info = h_group_constraint_info(
            action_time,
            num_agents=self.num_agents,
            acting_agent_index=acting_agent,
        )
        info = _h_group_step_info(
            authority_info=authority_info,
            authority_reward=reward,
            action_time=action_time,
            constraint_info=constraint_info,
            generation_was_reset=generation_was_reset,
            failure_valid=state.hsm_lane.failure_valid,
            agents=self.agents,
        )
        return (
            obs,
            HGroupWrapperState(env_state=next_env_state, hsm_lane=lane),
            reward,
            done,
            info,
        )

    def _prepare_decision(
        self,
        env_state: Any,
        lane: HGroupLaneState,
    ) -> tuple[HGroupLaneState, jnp.ndarray]:
        """Cache the complete HSM Result before authority can choose an action."""

        authority_legal = self._env.get_legal_moves(env_state)
        actor_seat = jnp.argmax(env_state.cur_player_idx).astype(jnp.int8)
        acting_agent = env_state.seat_order[actor_seat].astype(jnp.int8)
        legal_by_agent = jnp.stack(
            [authority_legal[agent_id] for agent_id in self.agents]
        )
        fixed_legal = self._adapter.project_legal_actions_archive(
            lane.archive,
            legal_by_agent[acting_agent].astype(jnp.bool_),
        )
        perspective = lane.archive.current_player[
            lane.archive.transition_count
        ].astype(jnp.int8)
        prepared, _, cache_hit = evaluate_h_group_lane(
            self._implementation,
            lane,
            perspective_player=perspective,
            legal_action_mask=fixed_legal,
            semantic_profile=self._semantic_profile,
        )
        return prepared, cache_hit


def _next_generation_id(generation_id: jnp.ndarray) -> jnp.ndarray:
    """Return a nonzero lane-local generation identity with wrap handling."""

    candidate = generation_id + jnp.asarray(1, dtype=jnp.uint32)
    return jnp.where(candidate == 0, jnp.asarray(1, dtype=jnp.uint32), candidate)


def _h_group_step_info(
    *,
    authority_info: dict[str, Any],
    authority_reward: dict[str, jnp.ndarray],
    action_time: ActionTimeClassificationRecord,
    constraint_info: dict[str, jnp.ndarray],
    generation_was_reset: jnp.ndarray,
    failure_valid: jnp.ndarray,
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
            "hsm_violation": constraint_info["hsm_violation"],
            "hsm_action_time": jax.tree.map(
                lambda value: jnp.broadcast_to(
                    value, (num_agents,) + value.shape
                ),
                action_time,
            ),
            "hsm_generation_was_reset": jnp.full(
                (num_agents,), generation_was_reset
            ),
            "hsm_failure_valid": jnp.full((num_agents,), failure_valid),
        }
    )
    return info
