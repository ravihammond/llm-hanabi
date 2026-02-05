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
from typing import Any, Dict, List, Tuple

import jax
import jax.numpy as jnp
import jaxmarl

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

