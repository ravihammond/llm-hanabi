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
        """
        Applies action masking for policy injection.

        mask_type:
          - "IF": if applies -> keep mask; else remove convention actions
          - "FI": if applies -> allow only convention actions; else keep mask
        """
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
                out_bool = jnp.logical_and(
                    av[agent].astype(jnp.bool_),
                    jnp.logical_not(conv_mask_A),
                )
                out[agent] = out_bool.astype(jnp.float32)
            return out

        def only_conv(av: Dict[str, jnp.ndarray]) -> Dict[str, jnp.ndarray]:
            out: Dict[str, jnp.ndarray] = {}
            for agent in agents:
                out[agent] = conv_mask_A.astype(jnp.float32)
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
    convention_index: jnp.ndarray


class BaseConventionRewardWrapper(JaxMARLWrapper):
    """
    Samples a convention_index per episode and shapes rewards based on verifier signals.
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
        self.r_mix = tuple(r_mix)
        self.verifier = verifier
        self.num_conventions = int(num_conventions)

    @partial(jax.jit, static_argnums=0)
    def reset(self, key: chex.PRNGKey, **kwargs: Any):
        key_env, key_conv = jax.random.split(key)
        obs, env_state = self._env.reset(key_env)

        conv_idx = jax.random.randint(
            key_conv, shape=(), minval=0, maxval=self.num_conventions, dtype=jnp.int32
        )
        return obs, BaseConventionEnvState(env_state=env_state, convention_index=conv_idx)

    @partial(jax.jit, static_argnums=0)
    def step(
        self,
        key: chex.PRNGKey,
        state: BaseConventionEnvState,
        action: jnp.ndarray,
        **kwargs: Any,
    ):
        key_env, key_conv = jax.random.split(key)

        actions_array = jnp.array([action[agent] for agent in self._env.agents])

        applies, played, broken, taken, all_info = self.verifier.verify(
            state.env_state,
            actions_array,
            convention_index=state.convention_index,
            **kwargs,
        )

        convention_reward = self.r_mix[0] * applies + self.r_mix[1] * played + self.r_mix[2] * broken

        obs, env_state, reward, done, info = self._env.step(key_env, state.env_state, action)

        # Resample convention index only when episode ends.
        env_done = done["__all__"]
        new_idx = jax.random.randint(
            key_conv, shape=(), minval=0, maxval=self.num_conventions, dtype=jnp.int32
        )
        next_idx = jnp.where(env_done, new_idx, state.convention_index)

        n_agents = self._env.num_agents
        info["env_reward"] = self._batchify_floats(reward)
        info["convention_reward"] = jnp.repeat(jnp.asarray(convention_reward), n_agents)
        info["convention_applies"] = jnp.repeat(jnp.asarray(applies), n_agents)
        info["convention_played"] = jnp.repeat(jnp.asarray(played), n_agents)
        info["convention_broken"] = jnp.repeat(jnp.asarray(broken), n_agents)
        info["convention_action_taken"] = jnp.repeat(jnp.asarray(taken), n_agents)
        info["convention_index"] = jnp.repeat(jnp.asarray(state.convention_index), n_agents)
        info["all_info"] = {k: jnp.repeat(v[jnp.newaxis, ...], n_agents, axis=0) for k, v in all_info.items()}

        shaped_reward = {agent: reward[agent] + convention_reward for agent in self._env.agents}
        shaped_reward["__all__"] = reward["__all__"] + convention_reward

        return obs, state.replace(env_state=env_state, convention_index=next_idx), shaped_reward, done, info


# import jax
# import jaxmarl
# import jax.numpy as jnp
# from typing import Any, Dict, List, Tuple
# from abc import ABC, abstractmethod
# from jaxmarl.wrappers.baselines import JaxMARLWrapper
# from functools import partial
# import chex
# from typing import List, Union
# from flax import struct
#
#
# # In JaxMARL Hanabi, the discrete action space is fixed-size.
# # In your codebase you assume 21 actions; keep this constant here for
# # static shapes (important for JIT). If you ever support other variants,
# # consider pulling this from env.action_space(...).n, but keep it static.
# N_ACTIONS: int = 21
#
#
# class BaseConventionVerifier(ABC):
#     """
#     Base class for defining and measuring a *Hanabi convention* in a JAX/JIT-safe way.
#
#     What is a "convention" here?
#     ----------------------------
#     A convention is a *hand-coded rule* that says:
#
#       - In some states, the convention *applies* (i.e. the team would expect the
#         current player to follow the convention).
#       - When it applies, there is a particular action (or set of actions)
#         that counts as "following the convention".
#
#     This verifier is intentionally minimal so an LLM (or a human) can implement
#     new conventions by only filling in two pieces of logic:
#
#       1) check_convention_applies(state, **kwargs) -> bool-like
#       2) get_conv_action_idxs(state, **kwargs) -> bool mask over actions (shape [N_ACTIONS])
#
#     How this plugs into your training pipeline
#     ------------------------------------------
#     Your training loop uses the verifier in *three* distinct ways:
#
#     (A) Logging + reward wrapper info:
#         Your BaseConventionRewardWrapper calls verifier.verify(...) each step and
#         stores fields like:
#           - convention_applies
#           - convention_played
#           - convention_broken  (in your code this means "action taken when convention does NOT apply")
#           - convention_action_taken
#         These are later aggregated in log_convention_metrics(...) and for evaluation plots.
#
#     (B) Policy injection via action masking (during rollouts):
#         In update_agents -> _env_step, you do:
#             avail_actions_EA_ = vmap(env.get_legal_moves)(...)
#             avail_actions_EA_ = vmap(verifier.get_available_actions)(state, avail_actions_EA_)
#         This can *remove* convention actions when they should not be taken ("IF"),
#         or *force* only convention actions when the convention applies ("FI"),
#         depending on config["CONV_PI_INJECTION"].
#
#         Intuition:
#           - "IF": "If convention applies, keep legal moves; else remove the convention actions"
#           - "FI": "If convention applies, allow ONLY the convention actions; else keep legal moves"
#
#         This is a behavioural shaping mechanism: it changes what actions the policy is allowed
#         to sample during environment interaction.
#
#     (C) Convention-action masking loss (during PPO updates):
#         In _loss_fn you compute:
#             prob_conv_action = sum_a softmax(logits)[a] * conv_action_idxs[a]
#         and penalize it when convention does NOT apply.
#         Those conv_action_idxs come from:
#             verifier.get_conv_action_idxs_for_loss(state)
#         which returns the convention action mask *only when* the convention applies,
#         else a zero mask. This matches your objective:
#             "minimize probability of convention action when convention does NOT apply".
#
#         Net effect:
#         - The verifier defines "what counts as the convention action(s)".
#         - The loss discourages taking them outside the states where they are meaningful.
#         - The reward wrapper can additionally add a positive reward mixture when the
#           convention is followed (depending on r_mix / wrapper design).
#
#     JAX/JIT constraints you should assume
#     -------------------------------------
#     - These methods should behave like pure functions of (state, kwargs): no side effects.
#     - Avoid Python control flow depending on array values; use jnp / jax.lax.*.
#     - Return fixed-shape arrays (esp. action masks of shape [N_ACTIONS]) for JIT stability.
#
#     State expectations
#     ------------------
#     state is expected to be:
#         jaxmarl.environments.hanabi.hanabi_game.State
#
#     In JaxMARL Hanabi, cur_player_idx is commonly represented as a one-hot vector
#     over players (so we recover the integer index via jnp.nonzero(...)). If your
#     fork uses an int index instead, adjust _current_player_index accordingly.
#     """
#
#     # ---------------------------------------------------------------------
#     # REQUIRED API (the *only* two methods child classes must implement)
#     # ---------------------------------------------------------------------
#
#     @abstractmethod
#     def check_convention_applies(
#         self,
#         state: jaxmarl.environments.hanabi.hanabi_game.State,
#         **kwargs: Any,
#     ) -> jnp.bool_:
#         """
#         Return True iff the convention is *relevant* in this exact public state.
#
#         Think: "If my teammate saw this public situation, would they expect me to
#         follow the convention right now?"
#
#         Notes:
#         - This should be a JAX boolean scalar (jnp.bool_). A Python bool often
#           works too, but prefer JAX scalars to keep everything JIT-friendly.
#         - You can use **kwargs for convention parameters (e.g., which colour/rank,
#           thresholds, phase-of-game flags, etc.).
#         """
#         raise NotImplementedError
#
#     @abstractmethod
#     def get_conv_action_idxs(
#         self,
#         state: jaxmarl.environments.hanabi.hanabi_game.State,
#         **kwargs: Any,
#     ) -> jnp.ndarray:
#         """
#         Return a boolean mask over the *discrete* action space indicating which
#         actions count as "taking the convention action".
#
#         REQUIRED:
#         - Shape: (N_ACTIONS,)
#         - Dtype: bool (jnp.bool_) is strongly preferred.
#
#         Semantics:
#         - mask[a] == True  means action index `a` is considered "the convention action".
#         - Many conventions will have exactly one True entry, but multiple True entries
#           are allowed (e.g., "either hint colour X to player 2 OR hint rank Y to player 2").
#
#         Important:
#         - This mask should be defined *for the current player’s decision point*.
#           Your pipeline will apply it uniformly across `agents` when masking
#           availability (because the env is turn-based and only the acting player’s
#           action matters).
#         """
#         raise NotImplementedError
#
#     # ---------------------------------------------------------------------
#     # Convenience helpers (child classes usually do NOT override these)
#     # ---------------------------------------------------------------------
#
#     def _current_player_index(
#         self,
#         state: jaxmarl.environments.hanabi.hanabi_game.State,
#     ) -> jnp.ndarray:
#         """
#         Convert state.cur_player_idx to an integer index.
#
#         Many JaxMARL envs represent the current player as one-hot over players.
#         This keeps it JAX-friendly and static-shape.
#
#         Returns
#         -------
#         cur_player : int scalar (jnp.int32/int64)
#         """
#         # If state.cur_player_idx is one-hot: nonzero gives the index.
#         # size=1 ensures static shape.
#         return jnp.nonzero(state.cur_player_idx, size=1)[0][0]
#
#     def _convention_action_taken(
#         self,
#         state: jaxmarl.environments.hanabi.hanabi_game.State,
#         actions: jnp.ndarray,
#         **kwargs: Any,
#     ) -> jnp.bool_:
#         """
#         Did the *acting player* take an action that is labelled as a convention action?
#
#         Parameters
#         ----------
#         actions:
#             Typically shape (num_players,) with integer action indices for each player
#             in the environment instance. Only actions[cur_player] is relevant in turn-based Hanabi.
#
#         Returns
#         -------
#         bool scalar (jnp.bool_)
#         """
#         cur_player = self._current_player_index(state)
#         conv_mask_A = self.get_conv_action_idxs(state, **kwargs)  # (A,)
#         act = actions[cur_player]
#         return conv_mask_A[act]
#
#     def verify(
#         self,
#         state: jaxmarl.environments.hanabi.hanabi_game.State,
#         actions: jnp.ndarray,
#         **kwargs: Any,
#     ) -> Tuple[jnp.bool_, jnp.bool_, jnp.bool_, jnp.bool_, Dict[str, Any]]:
#         """
#         Compute per-step convention signals.
#
#         Returns (in the exact order your training code expects):
#           convention_applies:
#               True iff the convention is relevant right now.
#           convention_played:
#               True iff convention_applies AND the acting player took a convention action.
#           convention_broken:
#               True iff NOT convention_applies AND the acting player still took a convention action.
#               (This is effectively a "false positive" for convention action usage and is aligned
#                with your conv_action_masking_loss, which penalises convention action probability
#                when the convention does NOT apply.)
#           convention_action_taken:
#               True iff the acting player took a convention-labelled action, regardless of applicability.
#           extra_info:
#               Optional dict for any additional metrics (usually left empty).
#         """
#         convention_applies = self.check_convention_applies(state, **kwargs)
#         convention_action_taken = self._convention_action_taken(state, actions, **kwargs)
#
#         convention_played = jnp.logical_and(convention_applies, convention_action_taken)
#
#         # IMPORTANT: In *your current training code*, "broken" is used as:
#         #   "took convention action when it shouldn't apply"
#         # not "failed to follow when it applies".
#         convention_broken = jnp.logical_and(jnp.logical_not(convention_applies), convention_action_taken)
#
#         # Always provide per-verifier signals in a consistent shape.
#         # For single-verifier case, this is shape (1,).
#         all_info = {
#             "convention_applies": jnp.atleast_1d(convention_applies),
#             "convention_played": jnp.atleast_1d(convention_played),
#             "convention_broken": jnp.atleast_1d(convention_broken),
#             "convention_action_taken": jnp.atleast_1d(convention_action_taken),
#         }
#
#         return (
#             convention_applies,
#             convention_played,
#             convention_broken,
#             convention_action_taken,
#             all_info,
#         )
#
#     # ---------------------------------------------------------------------
#     # Action masking for "policy injection" during rollouts
#     # ---------------------------------------------------------------------
#
#     def get_available_actions(
#         self,
#         agents: List[str],
#         state: jaxmarl.environments.hanabi.hanabi_game.State,
#         avail_actions: Dict[str, jnp.ndarray],
#         mask_type: str,
#         **kwargs: Any,
#     ) -> Dict[str, jnp.ndarray]:
#         """
#         Modify the legal-action mask dictionary according to `mask_type`.
#
#         You call this in rollouts as:
#             avail_actions = vmap(env.get_legal_moves)(...)
#             avail_actions = vmap(verifier.get_available_actions)(state, avail_actions)
#
#         Inputs
#         ------
#         avail_actions:
#             Dict[str, mask] where each mask is shape (N_ACTIONS,) and typically float32
#             (1.0 for legal, 0.0 for illegal) in JaxMARL baselines.
#
#         mask_type:
#             String that can contain:
#               - "IF": if convention applies -> keep mask; else -> REMOVE convention actions.
#               - "FI": if convention applies -> ALLOW ONLY convention actions; else -> keep mask.
#             You can combine them like "IFFI" to apply both rules.
#
#         Returns
#         -------
#         Updated avail_actions dict with same keys and shapes.
#
#         Why apply to all agents?
#         ------------------------
#         Hanabi is turn-based: only the current player's action is used by env.step.
#         But your pipeline stores a per-agent action mask anyway, so we apply the same
#         transformation for each agent key for simplicity and static shapes.
#         """
#         mask_type = mask_type or ""
#         if mask_type == "":
#             return avail_actions
#
#         conv_applies = self.check_convention_applies(state, **kwargs)
#         conv_mask_A = self.get_conv_action_idxs(state, **kwargs).astype(jnp.bool_)
#
#         def _remove_conv_actions(av: Dict[str, jnp.ndarray]) -> Dict[str, jnp.ndarray]:
#             # Keep actions that are legal AND not a convention action.
#             out: Dict[str, jnp.ndarray] = {}
#             for agent in agents:
#                 out[agent] = jnp.logical_and(av[agent].astype(jnp.bool_), jnp.logical_not(conv_mask_A)).astype(jnp.float32)
#             return out
#
#         def _only_conv_actions(av: Dict[str, jnp.ndarray]) -> Dict[str, jnp.ndarray]:
#             # Allow only convention actions (ignores base legality mask).
#             # If you want to intersect with legality too, change to:
#             #   conv_mask_A & av[agent]
#             out: Dict[str, jnp.ndarray] = {}
#             for agent in agents:
#                 out[agent] = conv_mask_A.astype(jnp.float32)
#             return out
#
#         # "IF": if applies -> leave as-is; else -> remove convention actions
#         if "IF" in mask_type:
#             avail_actions = jax.lax.cond(
#                 conv_applies,
#                 lambda: avail_actions,
#                 lambda: _remove_conv_actions(avail_actions),
#             )
#
#         # "FI": if applies -> only convention actions; else -> leave as-is
#         if "FI" in mask_type:
#             avail_actions = jax.lax.cond(
#                 conv_applies,
#                 lambda: _only_conv_actions(avail_actions),
#                 lambda: avail_actions,
#             )
#
#         return avail_actions
#
#     # ---------------------------------------------------------------------
#     # Mask used by your PPO loss for conv_action_masking_loss
#     # ---------------------------------------------------------------------
#
#     def get_conv_action_idxs_for_loss(
#         self,
#         state: jaxmarl.environments.hanabi.hanabi_game.State,
#         **kwargs: Any,
#     ) -> jnp.ndarray:
#         """
#         Return a mask (shape [N_ACTIONS]) that is:
#           - convention action mask if convention applies
#           - all zeros otherwise
#
#         This is exactly what your PPO update expects when computing:
#             prob_conv_action = sum_a softmax(logits)[a] * conv_action_idxs[a]
#         and then penalising prob_conv_action when the convention does NOT apply.
#
#         Keeping the output always shape [N_ACTIONS] is crucial for JIT.
#         """
#         zeros_A = jnp.zeros((N_ACTIONS,), dtype=jnp.bool_)
#         conv_applies = self.check_convention_applies(state, **kwargs)
#         conv_mask_A = self.get_conv_action_idxs(state, **kwargs).astype(jnp.bool_)
#
#         return jax.lax.cond(conv_applies, lambda: conv_mask_A, lambda: zeros_A)
#
#
# class UnionConventionVerifier:
#     def __init__(self, verifiers: List[BaseConventionVerifier]):
#         self.verifiers = tuple(verifiers)
#         self.num_verifiers = len(self.verifiers)
#
#     def verify(self, state: jaxmarl.environments.hanabi.hanabi_game.State, actions_array: jnp.ndarray, **kwargs) -> Tuple[bool, bool, bool, bool]:
#         convention_applies = jnp.zeros(self.num_verifiers, dtype=jnp.bool_)
#         convention_played = jnp.zeros(self.num_verifiers, dtype=jnp.bool_)
#         convention_broken = jnp.zeros(self.num_verifiers, dtype=jnp.bool_)
#         convention_action_taken = jnp.zeros(self.num_verifiers, dtype=jnp.bool_)
#         for i, verifier in enumerate(self.verifiers):
#             ca, cp, cb, cat, _all_info_i = verifier.verify(state, actions_array, **kwargs)
#             convention_applies = convention_applies.at[i].set(ca)
#             convention_played = convention_played.at[i].set(cp)
#             convention_broken = convention_broken.at[i].set(cb)
#             convention_action_taken = convention_action_taken.at[i].set(cat)
#         convention_applies_any = jnp.any(convention_applies, axis=0)
#         convention_played_any = jnp.any(convention_played, axis=0)
#         convention_broken_any = jnp.any(convention_broken, axis=0)
#         convention_action_taken_any = jnp.any(convention_action_taken, axis=0)
#         all_info = {
#             "convention_applies": convention_applies,
#             "convention_played": convention_played,
#             "convention_broken": convention_broken,
#             "convention_action_taken": convention_action_taken,
#         }
#         return convention_applies_any, convention_played_any, convention_broken_any, convention_action_taken_any, all_info
#
#     # return the action indexes of conventions that apply
#     def get_conv_action_idxs_for_loss(self, state: jaxmarl.environments.hanabi.hanabi_game.State, **kwargs) -> jnp.ndarray:
#         action_idxs = jnp.zeros(N_ACTIONS, dtype=jnp.bool_)
#         for verifier in self.verifiers:
#             action_idxs = jnp.logical_or(action_idxs, verifier.get_conv_action_idxs_for_loss(state, **kwargs))
#         return action_idxs
#
#     def get_conv_action_idxs(self, state: jaxmarl.environments.hanabi.hanabi_game.State, **kwargs) -> jnp.ndarray:
#         action_idxs = jnp.zeros(N_ACTIONS, dtype=jnp.bool_)
#         for verifier in self.verifiers:
#             action_idxs = jnp.logical_or(action_idxs, verifier.get_conv_action_idxs(state, **kwargs))
#         return action_idxs
#
#     def check_convention_applies(self, state: jaxmarl.environments.hanabi.hanabi_game.State, **kwargs) -> bool:
#         convention_applies_all = jnp.zeros(self.num_verifiers, dtype=jnp.bool_)
#         for i, verifier in enumerate(self.verifiers):
#             convention_applies_i = verifier.check_convention_applies(state, **kwargs)
#             convention_applies_all = convention_applies_all.at[i].set(convention_applies_i)
#         return jnp.any(convention_applies_all, axis=0)
#
#     def check_convention_applies_all(self, state: jaxmarl.environments.hanabi.hanabi_game.State, **kwargs) -> jnp.ndarray:
#         convention_applies_all = jnp.zeros(self.num_verifiers, dtype=jnp.bool_)
#         for i, verifier in enumerate(self.verifiers):
#             convention_applies_i = verifier.check_convention_applies(state, **kwargs)
#             convention_applies_all = convention_applies_all.at[i].set(convention_applies_i)
#         return convention_applies_all
#
#     # not applicable? -- and not used in training
#     def convention_action_taken(self, state: jaxmarl.environments.hanabi.hanabi_game.State, actions: jnp.ndarray, **kwargs) -> jnp.ndarray:
#         convention_action_taken_all = jnp.zeros(self.num_verifiers, dtype=jnp.bool_)
#         for i, verifier in enumerate(self.verifiers):
#             convention_action_taken_i = verifier._convention_action_taken(state, actions, **kwargs)
#             convention_action_taken_all = convention_action_taken_all.at[i].set(convention_action_taken_i)
#         return convention_action_taken_all
#
#     def get_available_actions(self, agents, state: jaxmarl.environments.hanabi.hanabi_game.State, avail_actions: jnp.ndarray, mask_type: str, **kwargs) -> jnp.ndarray:
#         mask_type = mask_type or ""
#         if mask_type == "":
#             return avail_actions
#         if "IF" in mask_type:
#             for verifier in self.verifiers:
#                 avail_actions = verifier.get_available_actions(agents, state, avail_actions, mask_type="IF", **kwargs)
#
#         if "FI" in mask_type:
#             # Preserve the incoming legal mask (possibly already IF-masked)
#             base_avail = avail_actions
#
#             # Build union of FI masks for only the conventions that apply
#             union_mask = {agent: jnp.zeros_like(base_avail[agent], dtype=jnp.bool_) for agent in agents}
#             any_applies = jnp.array(False)
#
#             for verifier in self.verifiers:
#                 applies_i = verifier.check_convention_applies(state, **kwargs)
#                 any_applies = jnp.logical_or(any_applies, applies_i)
#
#                 # This returns either "conv-only" (if applies) or base_avail (if not applies),
#                 # so we MUST gate it by applies_i to avoid accidentally OR-ing in base_avail.
#                 fi_out = verifier.get_available_actions(agents, state, base_avail, mask_type="FI", **kwargs)
#
#                 for agent in agents:
#                     fi_mask_i = fi_out[agent].astype(jnp.bool_)
#                     union_mask[agent] = jnp.logical_or(union_mask[agent], jnp.logical_and(applies_i, fi_mask_i))
#
#             # If none apply: return base_avail unchanged. If any apply: restrict to union_mask (and keep legality).
#             out = {}
#             for agent in agents:
#                 base_bool = base_avail[agent].astype(jnp.bool_)
#                 out_bool = jax.lax.cond(
#                     any_applies,
#                     lambda: jnp.logical_and(base_bool, union_mask[agent]),
#                     lambda: base_bool,
#                 )
#                 out[agent] = out_bool.astype(jnp.float32)
#
#             avail_actions = out
#
#
#         return avail_actions # NOTE: if avail_actions is empty set, what to do??
#
# @struct.dataclass
# class BaseConventionEnvState:
#     env_state: jaxmarl.environments.hanabi.hanabi_game.State
#     convention_index: jnp.ndarray
#
# class BaseConventionRewardWrapper(JaxMARLWrapper):
#     def __init__(
#         self,
#         env: jaxmarl.environments.hanabi.hanabi.HanabiEnv,
#         r_mix: Tuple[float, float, float] = [0.0, 0.0, 0.0],
#         verifier: Union[BaseConventionVerifier, UnionConventionVerifier] = None,
#         num_conventions: int = 1,
#         **kwargs,
#     ):
#         super().__init__(env)
#         self.r_mix = r_mix
#         self.verifier = verifier
#         self.num_conventions = int(num_conventions)
#
#     @partial(jax.jit, static_argnums=0)
#     def reset(self, key: chex.PRNGKey, **kwargs):
#         key_env, key_conv = jax.random.split(key)
#         obs, env_state = self._env.reset(key_env)
#
#         conv_idx = jax.random.randint(
#             key_conv, shape=(), minval=0, maxval=self.num_conventions, dtype=jnp.int32
#         )
#         state = BaseConventionEnvState(env_state=env_state, convention_index=conv_idx)
#         return obs, state
#
#     @partial(jax.jit, static_argnums=0)
#     def step(self, key: chex.PRNGKey, state: BaseConventionEnvState, action: jnp.ndarray, **kwargs):
#         key_env, key_conv = jax.random.split(key)
#
#         actions_array = jnp.array([action[agent] for agent in self._env.agents])
#
#         # IMPORTANT: convention is conditioned on the per-episode convention index
#         convention_applies, convention_played, convention_broken, convention_action_taken, all_info = (
#             self.verifier.verify(
#                 state.env_state,
#                 actions_array,
#                 convention_index=state.convention_index,
#                 **kwargs,
#             )
#         )
#
#         convention_reward = (
#             self.r_mix[0] * convention_applies
#             + self.r_mix[1] * convention_played
#             + self.r_mix[2] * convention_broken
#         ).squeeze()
#
#         obs, env_state, reward, done, info = self._env.step(key_env, state.env_state, action)
#
#         # If episode ended, resample convention index for the *next* episode
#         env_done = done["__all__"]
#         new_conv_idx = jax.random.randint(
#             key_conv, shape=(), minval=0, maxval=self.num_conventions, dtype=jnp.int32
#         )
#         next_conv_idx = jnp.where(env_done, new_conv_idx, state.convention_index)
#
#         # Logging / info
#         info["env_reward"] = self._batchify_floats(reward)
#         info["convention_reward"] = convention_reward.repeat(self._env.num_agents)
#         info["convention_applies"] = convention_applies.repeat(self._env.num_agents)
#         info["convention_played"] = convention_played.repeat(self._env.num_agents)
#         info["convention_broken"] = convention_broken.repeat(self._env.num_agents)
#         info["convention_action_taken"] = convention_action_taken.repeat(self._env.num_agents)
#         info["convention_index"] = state.convention_index.repeat(self._env.num_agents)
#
#         info["all_info"] = {k: v[jnp.newaxis, ...].repeat(self._env.num_agents, axis=0) for k, v in all_info.items()}
#
#         shaped_reward = {agent: reward[agent] + convention_reward for agent in self._env.agents}
#         shaped_reward["__all__"] = reward["__all__"] + convention_reward
#
#         next_state = state.replace(env_state=env_state, convention_index=next_conv_idx)
#         return obs, next_state, shaped_reward, done, info
