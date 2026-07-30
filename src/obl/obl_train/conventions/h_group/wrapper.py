"""Canonical HSM environment boundary for compiled environment rollouts."""

from __future__ import annotations

from typing import Any, cast

import jax
import jax.numpy as jnp
from flax import struct
from jaxmarl.environments.multi_agent_env import MultiAgentEnv
from jaxmarl.wrappers.baselines import JaxMARLWrapper

from .api import HSMImplementation, HSMProfileImplementation
from .archive import HSMArchiveState
from .config import SemanticProfile
from .contract import ActionTimeClassificationRecord
from .evaluation import evaluation_generation_id
from .runtime import (
    HGroupLaneState,
    complete_h_group_step,
    evaluate_h_group_profiled_selected_action,
    evaluate_h_group_selected_action_with_performance,
    evaluate_h_group_selected_action,
    initialize_h_group_lane,
    h_group_constraint_info,
    skip_h_group_profiled_selected_action,
    skip_h_group_selected_action_with_performance,
    skip_h_group_selected_action,
)
from .workflow_adapters import (
    JAXMARLHSMAdapter,
    boundary_zero_from_jaxmarl_state,
)


@struct.dataclass
class HGroupWrapperState:
    """Authority state and one generation-scoped HSM runtime lane."""

    env_state: Any
    hsm_lane: HGroupLaneState


class HGroupWrapper(JaxMARLWrapper):
    """Run canonical HSM classification without changing Hanabi authority.

    The wrapper owns one archive per environment lane. It observes the
    unmodified authority legal mask before selection, records the accepted
    transition before any auto-reset replacement, and adds only the detached
    selected-action classification to step ``info``.
    """

    def __init__(
        self,
        env: MultiAgentEnv,
        *,
        implementation: HSMImplementation[HSMArchiveState],
        semantic_profile: SemanticProfile,
        profile_hsm_telemetry: bool = False,
        accumulate_hsm_performance: bool = False,
    ) -> None:
        super().__init__(env)
        self._implementation = implementation
        self._profile_implementation = cast(
            HSMProfileImplementation[HSMArchiveState],
            implementation,
        )
        self._semantic_profile = semantic_profile
        self._profile_hsm_telemetry = profile_hsm_telemetry
        self._accumulate_hsm_performance = accumulate_hsm_performance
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
        return obs, HGroupWrapperState(env_state=env_state, hsm_lane=lane)

    def step(
        self,
        key: jnp.ndarray,
        state: HGroupWrapperState,
        action: dict[str, jnp.ndarray],
        adaptive_constraint_lambda: Any = jnp.asarray(0.0),
        *,
        evaluate_hsm: Any = True,
    ) -> tuple[
        Any,
        HGroupWrapperState,
        dict[str, jnp.ndarray],
        dict[str, jnp.ndarray],
        dict[str, Any],
    ]:
        """Advance one action and optionally classify it without direct shaping.

        Args:
            key: JAX environment step key.
            state: Authority and HSM lane state.
            action: Per-agent authority actions.
            adaptive_constraint_lambda: Unused caller-owned constraint state.
            evaluate_hsm: Runtime scalar selecting target HSM evaluation. A
                false value advances physical history without semantic work.

        Returns:
            Standard JAXMARL step outputs with detached HSM metrics.
        """

        del adaptive_constraint_lambda
        static_evaluate_hsm = evaluate_hsm if isinstance(evaluate_hsm, bool) else None
        evaluate_hsm = jnp.asarray(evaluate_hsm)
        if evaluate_hsm.shape != () or evaluate_hsm.dtype != jnp.dtype(jnp.bool_):
            raise ValueError("evaluate_hsm must be a Boolean scalar")
        actor_seat = jnp.argmax(state.env_state.cur_player_idx).astype(jnp.int8)
        acting_agent = state.env_state.seat_order[actor_seat].astype(jnp.int8)
        selected_by_agent = jnp.stack([action[agent_id] for agent_id in self.agents])
        selected_index = selected_by_agent[acting_agent].astype(jnp.int32)
        authority_legal = self._env.get_legal_moves(state.env_state)
        legal_by_agent = jnp.stack(
            [authority_legal[agent_id] for agent_id in self.agents]
        ).astype(jnp.bool_)
        selected_in_range = (selected_index >= 0) & (
            selected_index < legal_by_agent.shape[-1] - 1
        )
        safe_selected_index = jnp.clip(
            selected_index,
            0,
            legal_by_agent.shape[-1] - 1,
        )
        authority_action_legal = (
            selected_in_range & legal_by_agent[acting_agent, safe_selected_index]
        )
        selected_action = jnp.where(
            selected_in_range,
            selected_index,
            jnp.asarray(0, dtype=selected_index.dtype),
        ).astype(jnp.int8)
        fixed_legal = self._adapter.project_legal_actions_archive(
            state.hsm_lane.archive,
            legal_by_agent[acting_agent].astype(jnp.bool_),
        )
        perspective = state.hsm_lane.archive.current_player[
            state.hsm_lane.archive.transition_count
        ].astype(jnp.int8)

        if self._accumulate_hsm_performance:

            def evaluate_branch(_: None):
                return evaluate_h_group_selected_action_with_performance(
                    self._profile_implementation,
                    state.hsm_lane,
                    perspective_player=perspective,
                    legal_action_mask=fixed_legal,
                    selected_action_id=selected_action,
                    semantic_profile=self._semantic_profile,
                )

            def skip_branch(_: None):
                return skip_h_group_selected_action_with_performance(
                    state.hsm_lane,
                    perspective_player=perspective,
                    selected_action_id=selected_action,
                    semantic_profile=self._semantic_profile,
                )

        elif self._profile_hsm_telemetry:

            def evaluate_branch(_: None):
                return evaluate_h_group_profiled_selected_action(
                    self._profile_implementation,
                    state.hsm_lane,
                    perspective_player=perspective,
                    legal_action_mask=fixed_legal,
                    selected_action_id=selected_action,
                    semantic_profile=self._semantic_profile,
                )

            def skip_branch(_: None):
                return skip_h_group_profiled_selected_action(
                    state.hsm_lane,
                    perspective_player=perspective,
                    selected_action_id=selected_action,
                    semantic_profile=self._semantic_profile,
                )

        else:

            def evaluate_branch(_: None):
                return evaluate_h_group_selected_action(
                    self._implementation,
                    state.hsm_lane,
                    perspective_player=perspective,
                    legal_action_mask=fixed_legal,
                    selected_action_id=selected_action,
                    semantic_profile=self._semantic_profile,
                )

            def skip_branch(_: None):
                return skip_h_group_selected_action(
                    state.hsm_lane,
                    perspective_player=perspective,
                    selected_action_id=selected_action,
                    semantic_profile=self._semantic_profile,
                )

        should_evaluate_hsm = evaluate_hsm & authority_action_legal
        if (
            static_evaluate_hsm is True
            and not isinstance(authority_action_legal, jax.core.Tracer)
            and bool(authority_action_legal)
        ):
            selected_result = evaluate_branch(None)
            hsm_was_evaluated = jnp.asarray(True, dtype=jnp.bool_)
        elif static_evaluate_hsm is True and not isinstance(
            authority_action_legal, jax.core.Tracer
        ):
            selected_result = skip_branch(None)
            hsm_was_evaluated = jnp.asarray(False, dtype=jnp.bool_)
        elif static_evaluate_hsm is True:
            selected_result = evaluate_branch(None)
            hsm_was_evaluated = jnp.asarray(True, dtype=jnp.bool_)
        elif static_evaluate_hsm is False:
            selected_result = skip_branch(None)
            hsm_was_evaluated = jnp.asarray(False, dtype=jnp.bool_)
        elif isinstance(should_evaluate_hsm, jax.core.Tracer):
            selected_result = jax.lax.cond(
                should_evaluate_hsm,
                evaluate_branch,
                skip_branch,
                operand=None,
            )
            hsm_was_evaluated = should_evaluate_hsm
        elif bool(should_evaluate_hsm):
            selected_result = evaluate_branch(None)
            hsm_was_evaluated = jnp.asarray(True, dtype=jnp.bool_)
        else:
            selected_result = skip_branch(None)
            hsm_was_evaluated = jnp.asarray(False, dtype=jnp.bool_)
        performance_sidecar = None
        if self._accumulate_hsm_performance:
            evaluated_lane, action_time, hsm_success, performance_sidecar = (
                selected_result
            )
            profile_telemetry = None
        elif self._profile_hsm_telemetry:
            evaluated_lane, action_time, hsm_success, profile_telemetry = (
                selected_result
            )
        else:
            evaluated_lane, action_time, hsm_success = selected_result
            profile_telemetry = None
        step_succeeded = hsm_success & authority_action_legal

        obs, next_env_state, reward, done, authority_info = self._env.step(
            key, state.env_state, action
        )
        obs = jax.tree.map(
            lambda value: jnp.where(step_succeeded, value, jnp.zeros_like(value)),
            obs,
        )
        next_env_state = jax.tree.map(
            lambda advanced, original: jnp.where(
                step_succeeded,
                advanced,
                original,
            ),
            next_env_state,
            state.env_state,
        )
        reward = jax.tree.map(
            lambda value: jnp.where(step_succeeded, value, jnp.zeros_like(value)),
            reward,
        )
        done = jax.tree.map(
            lambda value: jnp.where(step_succeeded, value, jnp.zeros_like(value)),
            done,
        )
        authority_info = jax.tree.map(
            lambda value: jnp.where(step_succeeded, value, jnp.zeros_like(value)),
            authority_info,
        )
        next_generation_id = _next_generation_id(state.hsm_lane.archive.generation_id)
        lane, generation_was_reset = complete_h_group_step(
            self._implementation,
            evaluated_lane,
            selected_action_id=selected_action,
            evaluation_succeeded=step_succeeded,
            replacement_generation_id=next_generation_id,
            replacement_boundary_zero_game=boundary_zero_from_jaxmarl_state(
                next_env_state
            ),
            semantic_profile=self._semantic_profile,
        )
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
            failure_valid=evaluated_lane.failure_valid,
            hsm_evaluated=hsm_was_evaluated,
            authority_action_legal=authority_action_legal,
            agents=self.agents,
            profile_telemetry=profile_telemetry,
            performance_sidecar=performance_sidecar,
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


def _h_group_step_info(
    *,
    authority_info: dict[str, Any],
    authority_reward: dict[str, jnp.ndarray],
    action_time: ActionTimeClassificationRecord,
    constraint_info: dict[str, jnp.ndarray],
    generation_was_reset: jnp.ndarray,
    failure_valid: jnp.ndarray,
    hsm_evaluated: jnp.ndarray,
    authority_action_legal: jnp.ndarray,
    agents: list[str],
    profile_telemetry: Any | None = None,
    performance_sidecar: Any | None = None,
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
            "hsm_action_time": jax.tree.map(
                lambda value: jnp.broadcast_to(value, (num_agents,) + value.shape),
                action_time,
            ),
            "hsm_generation_was_reset": jnp.full((num_agents,), generation_was_reset),
            "hsm_failure_valid": jnp.full((num_agents,), failure_valid),
            "hsm_evaluated": jnp.full((num_agents,), hsm_evaluated),
            "authority_action_legal": jnp.full(
                (num_agents,),
                authority_action_legal,
            ),
        }
    )
    if profile_telemetry is not None:
        info["hsm_profile_telemetry"] = jax.tree.map(
            lambda value: jnp.broadcast_to(
                value,
                (num_agents,) + value.shape,
            ),
            profile_telemetry,
        )
    if performance_sidecar is not None:
        info["hsm_performance_sidecar"] = jax.tree.map(
            lambda value: jnp.broadcast_to(
                value,
                (num_agents,) + value.shape,
            ),
            performance_sidecar,
        )
    return info
