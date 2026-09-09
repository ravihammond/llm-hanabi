"""Shared compilation seam for selected HSM execution."""

from __future__ import annotations

from typing import Any, Callable
from functools import partial

import jax
import jax.numpy as jnp

from ..machine import HSM, _evaluate_actions_profiled
from ..topology import Topology
from ..types import HSMState, HSMUpdate


def _disabled_step(
    state: HSMState,
    authority_before: Any,
    authority_after: Any,
    selected: jax.Array,
    selected_legal: jax.Array,
    reset_mask: jax.Array,
) -> HSMUpdate:
    """Return same-shape inert outputs for an HSM-disabled executable."""

    del authority_before, authority_after, selected, reset_mask
    false = jnp.zeros_like(selected_legal)
    return HSMUpdate(state, false, false, false)


def compile_selected_step(
    machine: HSM,
    state: HSMState,
    authority: Any,
    *,
    enabled: bool = True,
) -> Callable[..., HSMUpdate]:
    """Compile one complete topology- and batch-width-specific selected step."""

    operation = machine.step_selected if enabled else _disabled_step
    batch_size = state.hand_card_ids.shape[0]
    selected = jnp.full((batch_size,), machine.topology.noop_action_id, dtype=jnp.int32)
    false = jnp.zeros((batch_size,), dtype=jnp.bool_)
    return (
        jax.jit(operation)
        .lower(state, authority, authority, selected, false, false)
        .compile()
    )


def compile_catalogue(
    topology: Topology,
    state: HSMState,
    authority: Any,
    action_ids: jax.Array,
    legal_mask: jax.Array,
) -> Callable[..., Any]:
    """Compile the fixed-width profiled catalogue for one topology."""
    operation = partial(_evaluate_actions_profiled, topology=topology)
    return jax.jit(operation).lower(state, authority, action_ids, legal_mask).compile()
