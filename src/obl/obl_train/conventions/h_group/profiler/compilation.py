# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Compile the HSM calls used by profiler runs.

Use compile_selected_step for real actions and compile_catalogue for an
action list. Each function returns a JAX executable built for the given
array sizes; reuse it for later calls with the same shapes and dtypes.
"""

from __future__ import annotations

from collections.abc import Callable
import functools
from typing import Any

import jax
import jax.numpy as jnp

from obl.obl_train.conventions.h_group import game_topology
from obl.obl_train.conventions.h_group import hsm_types
from obl.obl_train.conventions.h_group import profiler_evidence
from obl.obl_train.conventions.h_group import semantic_model


def _disabled_step(
    state: hsm_types.HSMState,
    authority_before: Any,
    authority_after: Any,
    selected: jax.Array,
    selected_legal: jax.Array,
    reset_mask: jax.Array,
) -> hsm_types.HSMUpdate:
    """Keep the state and return false flags when the HSM is disabled.

    Ignore the game states, selected actions, and reset flags. Build three
    false arrays with the legality array's shape and return them with the
    original HSM state, matching the normal selected-step result.

    Args:
        state: HSM state to return unchanged.
        authority_before: Unused game state before the action.
        authority_after: Unused game state after the action.
        selected: Unused selected action IDs.
        selected_legal: Boolean [batch] array that sets the result shape.
        reset_mask: Unused reset flags; disabled stepping also skips resets.

    Returns:
        HSMUpdate with the original state and three false arrays shaped
        [batch].
    """
    # Match the selected-step signature even when advancement is disabled.
    del authority_before, authority_after, selected, reset_mask
    empty_mask = jnp.zeros_like(selected_legal)
    return hsm_types.HSMUpdate(state, empty_mask, empty_mask, empty_mask)


def compile_selected_step(
    machine: semantic_model.HSM,
    state: hsm_types.HSMState,
    authority: Any,
    *,
    enabled: bool = True,
) -> Callable[..., hsm_types.HSMUpdate]:
    """Compile one selected-action HSM call for these array sizes.

    Choose the normal HSM step or the disabled version from enabled. Create
    example action and Boolean arrays for the game batch, then ask JAX to
    compile that operation with the given HSM and game states.

    Args:
        machine: HSM with the required player, hand, and action counts.
        state: Example HSM state with a leading game dimension.
        authority: Matching game-engine state with the same game dimension.
        enabled: Whether to use real HSM stepping. False returns unchanged
            state and false flags on every call.

    Returns:
        A compiled function taking HSM.step_selected's arguments in the same
        order and returning HSMUpdate. Later inputs must have the same
        shapes and dtypes. Compilation does not play an action.
    """
    operation = machine.step_selected if enabled else _disabled_step
    batch_size = state.hand_card_ids.shape[0]
    selected = jnp.full(
        (batch_size,), machine.topology.noop_action_id, dtype=jnp.int32
    )
    empty_mask = jnp.zeros((batch_size,), dtype=jnp.bool_)
    return (
        jax.jit(operation)
        .lower(state, authority, authority, selected, empty_mask, empty_mask)
        .compile()
    )


def compile_catalogue(
    topology: game_topology.Topology,
    state: hsm_types.HSMState,
    authority: Any,
    action_ids: jax.Array,
    legal_mask: jax.Array,
) -> Callable[..., profiler_evidence.ProfiledClassification]:
    """Compile an HSM call that checks a list of actions.

    Attach the given game layout to the shared action evaluator, including
    its profiler facts. Compile it with the example state, action IDs, and
    legal-action mask so later inspections can reuse the executable.

    Args:
        topology: Player, hand, and action counts for every game in the
            batch.
        state: Example HSM state with a leading game dimension.
        authority: Matching game-engine state with that game dimension.
        action_ids: Example action list shaped [batch, actions].
        legal_mask: Boolean legality array with action_ids.shape.

    Returns:
        A compiled function taking (state, authority, action_ids,
        legal_mask) and returning ProfiledClassification. It checks actions
        without changing the game; later inputs must keep the same shapes
        and dtypes.
    """
    operation = functools.partial(
        semantic_model.evaluate_actions_profiled, topology=topology
    )
    return (
        jax.jit(operation)
        .lower(state, authority, action_ids, legal_mask)
        .compile()
    )
