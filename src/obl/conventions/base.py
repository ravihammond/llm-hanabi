"""
conventions/base.py

Defines the single uniform convention interface + reward wrapper.

Design rules
------------
- Every verifier method accepts `convention_index` (scalar int32).
- No alternative method names, no "if it supports indexing then..." branches.
- Any "union of multiple atoms" lives in ConventionLibraryVerifier (library.py),
  not in the individual convention implementations.

JAX/JIT note
------------
Avoid Python branching on traced values. Use JAX structured control flow
(e.g., lax.cond / lax.switch) or data-driven selection. See JAX docs. 
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from functools import partial
from typing import Any, Dict, List, Tuple

import chex
import jax
import jax.numpy as jnp
import jaxmarl
from flax import struct
from jaxmarl.wrappers.baselines import JaxMARLWrapper

# Keep action-space size static for JIT stability.
N_ACTIONS: int = 21


class BaseConventionVerifier(ABC):
    """
    Uniform convention verifier interface.

    A verifier defines a finite convention library indexed by convention_index.

    Required methods
    ----------------
    - check_convention_applies(state, convention_index=...) -> bool scalar
    - get_conv_action_idxs(state, convention_index=...) -> (N_ACTIONS,) bool mask
    """

    # Total number of selectable conventions for this verifier.
    # ConventionLibraryVerifier sets this to len(CONVENTIONS).
    num_conventions: int = 1

    @abstractmethod
    def check_convention_applies(
        self,
        state: jaxmarl.environments.hanabi.hanabi_game.State,
        *,
        convention_index: jnp.ndarray,
        **kwargs: Any,
    ) -> jnp.bool_:
        """Returns True iff convention_index is relevant in this public state."""
        raise NotImplementedError

    @abstractmethod
    def get_conv_action_idxs(
        self,
        state: jaxmarl.environments.hanabi.hanabi_game.State,
        *,
        convention_index: jnp.ndarray,
        **kwargs: Any,
    ) -> jnp.ndarray:
        """Returns (N_ACTIONS,) bool mask of convention actions for convention_index."""
        raise NotImplementedError

    def _current_player_index(
        self,
        state: jaxmarl.environments.hanabi.hanabi_game.State,
    ) -> jnp.ndarray:
        """Converts one-hot state.cur_player_idx into an integer."""
        return jnp.nonzero(state.cur_player_idx, size=1)[0][0]

    def _convention_action_taken(
        self,
        state: jaxmarl.environments.hanabi.hanabi_game.State,
        actions: jnp.ndarray,
        *,
        convention_index: jnp.ndarray,
        **kwargs: Any,
    ) -> jnp.bool_:
        """True iff the acting player chose an action in the convention action set."""
        cur_player = self._current_player_index(state)
        mask_A = self.get_conv_action_idxs(
            state, convention_index=convention_index, **kwargs
        ).astype(jnp.bool_)
        act = actions[cur_player]
        return mask_A[act]

    def verify(
        self,
        state: jaxmarl.environments.hanabi.hanabi_game.State,
        actions: jnp.ndarray,
        *,
        convention_index: jnp.ndarray,
        **kwargs: Any,
    ) -> Tuple[jnp.bool_, jnp.bool_, jnp.bool_, jnp.bool_, Dict[str, Any]]:
        """
        Computes per-step convention signals for the selected convention_index.

        Returns
        -------
        convention_applies:
            True iff convention applies.
        convention_played:
            True iff applies AND convention action taken.
        convention_broken:
            True iff NOT applies AND convention action taken.
        convention_action_taken:
            True iff convention action taken.
        all_info:
            Dict of 1D arrays for logging (shape (1,)).
        """
        applies = self.check_convention_applies(
            state, convention_index=convention_index, **kwargs
        )
        taken = self._convention_action_taken(
            state, actions, convention_index=convention_index, **kwargs
        )

        played = jnp.logical_and(applies, taken)
        broken = jnp.logical_and(jnp.logical_not(applies), taken)

        all_info = {
            "convention_applies": jnp.atleast_1d(applies),
            "convention_played": jnp.atleast_1d(played),
            "convention_broken": jnp.atleast_1d(broken),
            "convention_action_taken": jnp.atleast_1d(taken),
        }
        return applies, played, broken, taken, all_info

    def get_available_actions(
        self,
        agents: List[str],
        state: jaxmarl.environments.hanabi.hanabi_game.State,
        avail_actions: Dict[str, jnp.ndarray],
        mask_type: str,
        *,
        convention_index: jnp.ndarray,
        **kwargs: Any,
    ) -> Dict[str, jnp.ndarray]:

        mask_type = mask_type or ""
        if mask_type == "":
            return avail_actions

        applies = self.check_convention_applies(
            state, convention_index=convention_index, **kwargs
        )
        conv_mask_A = self.get_conv_action_idxs(
            state, convention_index=convention_index, **kwargs
        ).astype(jnp.bool_)

        def remove_conv(av: Dict[str, jnp.ndarray]) -> Dict[str, jnp.ndarray]:
            out: Dict[str, jnp.ndarray] = {}
            for agent in agents:
                legal = av[agent].astype(jnp.bool_)
                out[agent] = jnp.logical_and(legal, jnp.logical_not(conv_mask_A)).astype(jnp.float32)
            return out

        def only_conv(av: Dict[str, jnp.ndarray]) -> Dict[str, jnp.ndarray]:
            """
            Keep ONLY (legal ∩ convention) actions.

            Important: If the intersection is empty (rare but possible),
            fall back to the original legality mask so the policy always has support.
            """
            out: Dict[str, jnp.ndarray] = {}
            for agent in agents:
                legal = av[agent].astype(jnp.bool_)
                legal_conv = jnp.logical_and(legal, conv_mask_A)
                # Fallback if intersection empty
                legal_conv = jax.lax.cond(
                    jnp.any(legal_conv),
                    lambda x: x,
                    lambda _: legal,
                    legal_conv,
                )
                out[agent] = legal_conv.astype(jnp.float32)
            return out

        if "IF" in mask_type:
            avail_actions = jax.lax.cond(
                applies,
                lambda av: av,
                lambda av: remove_conv(av),
                avail_actions,
            )

        if "FI" in mask_type:
            avail_actions = jax.lax.cond(
                applies,
                lambda av: only_conv(av),
                lambda av: av,
                avail_actions,
            )

        return avail_actions

    def get_conv_action_idxs_for_loss(
        self,
        state: jaxmarl.environments.hanabi.hanabi_game.State,
        *,
        convention_index: jnp.ndarray,
        **kwargs: Any,
    ) -> jnp.ndarray:
        """Convention-action mask when applies; all-zeros otherwise."""
        zeros_A = jnp.zeros((N_ACTIONS,), dtype=jnp.bool_)
        applies = self.check_convention_applies(
            state, convention_index=convention_index, **kwargs
        )
        mask_A = self.get_conv_action_idxs(
            state, convention_index=convention_index, **kwargs
        ).astype(jnp.bool_)
        return jax.lax.cond(applies, lambda _: mask_A, lambda _: zeros_A, operand=None)

@struct.dataclass
class BaseConventionEnvState:
    """Env state + per-episode convention index."""
    env_state: jaxmarl.environments.hanabi.hanabi_game.State
    convention_index: jnp.ndarray  # scalar (), or batched if vmapped keys are batched


class BaseConventionRewardWrapper(JaxMARLWrapper):
    """
    Samples a convention_index per episode and shapes rewards based on verifier signals.

    Behaviour:
      - reset(): always samples a fresh convention_index
      - step(): keeps convention_index fixed within an episode
               and resamples ONLY when done["__all__"] is True
    """

    def __init__(
        self,
        env: jaxmarl.environments.hanabi.hanabi.HanabiEnv,
        r_mix: Tuple[float, float, float] = (0.0, 0.0, 0.0),
        verifier: BaseConventionVerifier | None = None,
        num_conventions: int = 1,
        **kwargs: Any,
    ):
        super().__init__(env)
        self.r_mix = tuple(float(x) for x in r_mix)
        self.verifier = verifier
        self.num_conventions = int(num_conventions)

    def _sample_convention_index(self, key: chex.PRNGKey) -> jnp.ndarray:
        # maxval is exclusive => samples {0, ..., num_conventions-1}
        return jax.random.randint(
            key,
            shape=(),
            minval=0,
            maxval=self.num_conventions,
            dtype=jnp.int32,
        )

    def _broadcast_to_agents(self, x: jnp.ndarray) -> jnp.ndarray:
        """
        Makes x have leading agent dimension.
        - if x is scalar (), returns (num_agents,)
        - if x is (B,), returns (num_agents, B)
        - if x is (B, ...), returns (num_agents, B, ...)
        """
        x = jnp.asarray(x)
        return jnp.broadcast_to(x, (self._env.num_agents,) + x.shape)

    @partial(jax.jit, static_argnums=0)
    def reset(self, key: chex.PRNGKey, **kwargs: Any):
        key_env, key_conv = jax.random.split(key)
        obs, env_state = self._env.reset(key_env, **kwargs)

        conv_idx = self._sample_convention_index(key_conv)
        return obs, BaseConventionEnvState(env_state=env_state, convention_index=conv_idx)

    @partial(jax.jit, static_argnums=0)
    def step(
        self,
        key: chex.PRNGKey,
        state: BaseConventionEnvState,
        action: Dict[str, jnp.ndarray],
        **kwargs: Any,
    ):
        key_env, key_conv = jax.random.split(key)

        # Stack actions in agent order for the verifier
        actions_array = jnp.stack([action[agent] for agent in self._env.agents], axis=0)

        if self.verifier is None:
            applies = jnp.asarray(0.0, dtype=jnp.float32)
            played = jnp.asarray(0.0, dtype=jnp.float32)
            broken = jnp.asarray(0.0, dtype=jnp.float32)
            taken  = jnp.asarray(0.0, dtype=jnp.float32)
            all_info = {}
        else:
            applies, played, broken, taken, all_info = self.verifier.verify(
                state.env_state,
                actions_array,
                convention_index=state.convention_index,
                **kwargs,
            )
            # Ensure numeric for mixing
            applies = jnp.asarray(applies, dtype=jnp.float32)
            played  = jnp.asarray(played,  dtype=jnp.float32)
            broken  = jnp.asarray(broken,  dtype=jnp.float32)
            taken   = jnp.asarray(taken,   dtype=jnp.float32)

        convention_reward = (
            self.r_mix[0] * applies
            + self.r_mix[1] * played
            + self.r_mix[2] * broken
        )

        # Step underlying env (forward kwargs in case upstream wrappers use them)
        obs, env_state, reward, done, info = self._env.step(key_env, state.env_state, action, **kwargs)

        # --- resample convention index only on episode end ---
        env_done = jnp.asarray(done["__all__"])
        new_idx = self._sample_convention_index(key_conv)
        next_idx = jnp.where(env_done, new_idx, state.convention_index)

        next_state = state.replace(env_state=env_state, convention_index=next_idx)

        # Build info safely without mutating in-place (works with FrozenDict-like too)
        info = dict(info)

        info.update(
            {
                "env_reward": self._batchify_floats(reward),
                "convention_reward": self._broadcast_to_agents(convention_reward),
                "convention_applies": self._broadcast_to_agents(applies),
                "convention_played": self._broadcast_to_agents(played),
                "convention_broken": self._broadcast_to_agents(broken),
                "convention_action_taken": self._broadcast_to_agents(taken),
                # Index used *for this step’s verifier/shaping*
                "convention_index": self._broadcast_to_agents(state.convention_index),
                # Useful debug signal: what index will be carried into next state
                "next_convention_index": self._broadcast_to_agents(next_idx),
                "convention_resampled": self._broadcast_to_agents(env_done),
                "all_info": {
                    k: self._broadcast_to_agents(v) for k, v in all_info.items()
                },
            }
        )

        shaped_reward = {agent: reward[agent] + convention_reward for agent in self._env.agents}
        shaped_reward["__all__"] = reward["__all__"] + convention_reward

        return obs, next_state, shaped_reward, done, info
