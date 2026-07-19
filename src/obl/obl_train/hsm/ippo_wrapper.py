"""Production HSM environment boundary for compiled IPPO rollouts."""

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
from .ippo_runtime import (
    IPPOHSMLaneState,
    evaluate_ippo_hsm_lane,
    initialize_ippo_hsm_lane,
    ippo_hsm_constraint_info,
    step_ippo_hsm_lane,
)
from .workflow_adapters import (
    JAXMARLHSMAdapter,
    boundary_zero_from_jaxmarl_state,
)


@struct.dataclass
class ProductionHSMIPPOState:
    """Authority state and one generation-scoped HSM lane cache."""

    env_state: Any
    hsm_lane: IPPOHSMLaneState


class ProductionHSMIPPOWrapper(JaxMARLWrapper):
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

    def reset(self, key: jnp.ndarray, **kwargs: Any) -> tuple[Any, ProductionHSMIPPOState]:
        """Reset authority and initialize exactly one HSM Archive Generation."""

        obs, env_state = self._env.reset(key, **kwargs)
        lane = initialize_ippo_hsm_lane(
            self._implementation,
            generation_id=evaluation_generation_id(key),
            boundary_zero_game=boundary_zero_from_jaxmarl_state(env_state),
            semantic_profile=self._semantic_profile,
        )
        return obs, ProductionHSMIPPOState(env_state=env_state, hsm_lane=lane)

    def step(
        self,
        key: jnp.ndarray,
        state: ProductionHSMIPPOState,
        action: dict[str, jnp.ndarray],
        adaptive_constraint_lambda: Any = jnp.asarray(0.0),
    ) -> tuple[Any, ProductionHSMIPPOState, dict[str, jnp.ndarray], dict[str, jnp.ndarray], dict[str, Any]]:
        """Classify and record one accepted action without direct shaping."""

        del adaptive_constraint_lambda
        authority_legal = self._env.get_legal_moves(state.env_state)
        actor_seat = jnp.argmax(state.env_state.cur_player_idx).astype(jnp.int8)
        acting_agent = state.env_state.seat_order[actor_seat].astype(jnp.int8)
        legal_by_agent = jnp.stack(
            [authority_legal[agent_id] for agent_id in self.agents]
        )
        selected_by_agent = jnp.stack([action[agent_id] for agent_id in self.agents])
        selected_action = selected_by_agent[acting_agent].astype(jnp.int8)
        fixed_legal = self._adapter.project_legal_actions_archive(
            state.hsm_lane.archive,
            legal_by_agent[acting_agent].astype(jnp.bool_),
        )
        perspective = state.hsm_lane.archive.current_player[
            state.hsm_lane.archive.transition_count
        ].astype(jnp.int8)
        lane, _, _ = evaluate_ippo_hsm_lane(
            self._implementation,
            state.hsm_lane,
            perspective_player=perspective,
            legal_action_mask=fixed_legal,
            semantic_profile=self._semantic_profile,
        )

        obs, next_env_state, reward, done, authority_info = self._env.step(
            key, state.env_state, action
        )
        next_generation_id = _next_generation_id(lane.archive.generation_id)
        lane, action_time, generation_was_reset = step_ippo_hsm_lane(
            self._implementation,
            lane,
            selected_action_id=selected_action,
            replacement_generation_id=next_generation_id,
            replacement_boundary_zero_game=boundary_zero_from_jaxmarl_state(
                next_env_state
            ),
            semantic_profile=self._semantic_profile,
        )
        constraint_info = ippo_hsm_constraint_info(
            action_time,
            num_agents=self.num_agents,
            acting_agent_index=acting_agent,
        )
        info = _production_step_info(
            authority_info=authority_info,
            authority_reward=reward,
            action_time=action_time,
            constraint_info=constraint_info,
            generation_was_reset=generation_was_reset,
            agents=self.agents,
        )
        return (
            obs,
            ProductionHSMIPPOState(env_state=next_env_state, hsm_lane=lane),
            reward,
            done,
            info,
        )


def _next_generation_id(generation_id: jnp.ndarray) -> jnp.ndarray:
    """Return a nonzero lane-local generation identity with wrap handling."""

    candidate = generation_id + jnp.asarray(1, dtype=jnp.uint32)
    return jnp.where(candidate == 0, jnp.asarray(1, dtype=jnp.uint32), candidate)


def _production_step_info(
    *,
    authority_info: dict[str, Any],
    authority_reward: dict[str, jnp.ndarray],
    action_time: ActionTimeClassificationRecord,
    constraint_info: dict[str, jnp.ndarray],
    generation_was_reset: jnp.ndarray,
    agents: list[str],
) -> dict[str, Any]:
    """Publish HSM observations without legacy classifier translations."""

    num_agents = len(agents)
    follow = action_time.final_follow.astype(jnp.bool_)
    violation = action_time.final_violation.astype(jnp.bool_)
    classified = jnp.logical_or(follow, violation)
    zeros = jnp.zeros((num_agents,), dtype=jnp.float32)
    env_reward = jnp.asarray([authority_reward[agent] for agent in agents])
    info = dict(authority_info)
    info.update(
        {
            "env_reward": env_reward,
            "convention_reward": zeros,
            "convention_applies": jnp.full((num_agents,), True),
            "convention_played": jnp.full((num_agents,), follow),
            "convention_broken": jnp.full((num_agents,), violation),
            "convention_action_taken": jnp.full((num_agents,), classified),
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
            "all_info": {
                "convention_applies": jnp.ones(
                    (num_agents, 1), dtype=jnp.bool_
                ),
                "convention_played": jnp.full((num_agents, 1), follow),
                "convention_broken": jnp.full((num_agents, 1), violation),
                "convention_action_taken": jnp.full(
                    (num_agents, 1), classified
                ),
                "convention_reward": jnp.zeros(
                    (num_agents, 1), dtype=jnp.float32
                ),
            },
        }
    )
    return info
