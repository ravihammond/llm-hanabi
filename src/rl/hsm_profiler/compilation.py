# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Compile the HSM calls used by profiler runs.

Use compile_selected_step for real actions and compile_catalogue for the
complete canonical catalogue. Each returns a JAX executable built for the given
array sizes; reuse it for later calls with the same shapes and dtypes.
"""

from __future__ import annotations

from collections.abc import Callable
import functools
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp

from rl.conventions.h_group import game_topology
from rl.conventions.h_group import hsm_types
from rl.conventions.h_group import profiler_evidence
from rl.conventions.h_group import semantic_model
from rl.hsm_profiler import compiler_configuration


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
        HSMUpdate with the original state and four false arrays shaped
        [batch].
    """
    # Match the selected-step signature even when advancement is disabled.
    del authority_before, authority_after, selected, reset_mask
    empty_mask = jnp.zeros_like(selected_legal)
    return hsm_types.HSMUpdate(state, empty_mask, empty_mask, empty_mask, empty_mask)


def compile_initialize(machine, authority):
    """Compile canonical HSM initialization as an explicitly measured operation.

    Args:
        machine: Production HSM with this workload's static game geometry.
        authority: Original batched authority supplying the initialization ABI.

    Returns:
        A reusable executable taking authority and returning fresh HSM state.
    """
    # Both profiler workflows own this same required build. Neither may warm an
    # eager initializer outside its recorded HSM compilation interval.
    return jax.jit(machine.initialize).lower(authority).compile(
        compiler_configuration.hsm_compiler_options()
    )


def lower_selected_step(
    machine: semantic_model.HSM,
    state: hsm_types.HSMState,
    authority: Any,
    *,
    enabled: bool = True,
    profile_work: bool = False,
) -> jax.stages.Lowered:
    """Prepare one selected-action HSM call for backend compilation.

    Choose the normal HSM step or the disabled version from enabled. Create
    example action and Boolean arrays for the game batch, then ask JAX to
    lower that operation with the given HSM and game states.

    Args:
        machine: HSM with the required player, hand, and action counts.
        state: Example HSM state with a leading game dimension.
        authority: Matching game-engine state with the same game dimension.
        enabled: Whether to use real HSM stepping. False returns unchanged
            state and false flags on every call.
        profile_work: Whether enabled stepping also returns actual graph work.

    Returns:
        A lowered selected operation. Work profiling wraps the normal update
        in ProfiledUpdate; preparation does not play an action.
    """

    # Choose the normal HSM step or the disabled version from enabled.
    operation = machine.step_selected if enabled else _disabled_step
    if enabled and profile_work:
        operation = functools.partial(
            profiler_evidence.profile_selected, topology=machine.topology
        )
    batch_size = state.hand_card_ids.shape[0]
    selected = jnp.full(
        (batch_size,), machine.topology.noop_action_id, dtype=jnp.int32
    )
    empty_mask = jnp.zeros((batch_size,), dtype=jnp.bool_)
    return (
        jax.jit(operation)
        .lower(state, authority, authority, selected, empty_mask, empty_mask)
    )


def compile_selected_step(machine, state, authority, *, enabled=True, profile_work=False):
    """Compile the shared selected operation for standalone or lazy use.

    Args:
        machine: HSM with the required topology.
        state: Example batched convention state.
        authority: Matching batched game-engine state.
        enabled: Whether to advance the HSM rather than return disabled flags.
        profile_work: Whether enabled stepping returns its measured graph work.

    Returns:
        Executable accepting the ordinary selected-step arguments.
    """
    # Standalone callers use exactly the same preparation as worker startup.
    lowered = lower_selected_step(
        machine, state, authority, enabled=enabled, profile_work=profile_work
    )
    return lowered.compile(compiler_configuration.hsm_compiler_options())


def lower_catalogue(
    topology: game_topology.Topology,
    state: hsm_types.HSMState,
    authority: Any,
    legal_mask: jax.Array,
) -> jax.stages.Lowered:
    """Prepare the profiler-owned catalogue for backend compilation.

    Keep action IDs inside the compiled operation, so its completeness is
    explicit and later boundaries reuse the same shared classifier and evidence.

    Args:
        topology: Player, hand, and action counts for every game in the
            batch.
        state: Example HSM state with a leading game dimension.
        authority: Matching game-engine state with that game dimension.
        legal_mask: Complete, unfiltered authority legality [batch, actions].

    Returns:
        A lowered operation taking (state, authority, legal_mask) and returning
        ProfiledClassification without changing the game.
    """
    # Inspection owns the rich result while sharing the same local rules and
    # actor context used by the public requested-action classifier.
    operation = functools.partial(profiler_evidence.evaluate_catalogue_profiled, topology=topology)
    return (
        jax.jit(operation)
        .lower(state, authority, legal_mask)
    )


def compile_catalogue(topology, state, authority, legal_mask):
    """Compile the shared canonical catalogue for standalone or lazy use.

    Args:
        topology: Static player and action geometry.
        state: Example batched convention state.
        authority: Matching batched game-engine state.
        legal_mask: Complete authority legality for every canonical action.

    Returns:
        Executable returning classifications and their shared evidence.
    """
    # Keep one catalogue preparation contract across every compilation caller.
    lowered = lower_catalogue(topology, state, authority, legal_mask)
    return lowered.compile(compiler_configuration.hsm_compiler_options())


class BoundaryCompilation(NamedTuple):
    """Keep both completed operations and their individual elapsed durations.

    Attributes:
        selected: Compiled selected-step operation.
        catalogue: Compiled complete-catalogue operation.
        selected_seconds: Selected preparation through backend completion.
        catalogue_seconds: Catalogue preparation through backend completion.
    """

    selected: Callable
    catalogue: Callable
    selected_seconds: float
    catalogue_seconds: float


def compile_boundary(machine, state, authority, legal_mask, *, clock, progress=None,
                     profile_work=False):
    """Finish one boundary build before preparing the next compiler workspace.

    Args:
        machine: HSM with the required topology.
        state: Example batched convention state.
        authority: Matching batched game-engine state.
        legal_mask: Complete authority legality for the catalogue.
        clock: Profiler clock, or its disabled measurement implementation.
        progress: Optional caller-thread running/done callback for each operation.
        profile_work: Whether selected stepping returns actual graph counters.

    Returns:
        Both completed executables and their individual durations. Measure this
        call for total preparation time, including progress and ownership overhead.
    """
    # Keep one compiler's graphs and temporary native workspace live at a time.
    # This startup order does not change the parallel game map inside either call.
    selected_started = clock()
    if progress:
        progress("selected", "running")
    selected = compile_selected_step(machine, state, authority, profile_work=profile_work)
    selected_finished = clock()
    if progress:
        progress("selected", "done")
    catalogue_started = clock()
    if progress:
        progress("catalogue", "running")
    catalogue = compile_catalogue(machine.topology, state, authority, legal_mask)
    catalogue_finished = clock()
    # Readiness still requires both completed executables, including failures.
    if progress:
        progress("catalogue", "done")
    return BoundaryCompilation(
        selected, catalogue, selected_finished - selected_started,
        catalogue_finished - catalogue_started,
    )
