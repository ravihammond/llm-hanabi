# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Compile the HSM calls used by profiler runs.

Use compile_selected_step for real actions and compile_catalogue for the
complete canonical catalogue. Each returns a JAX executable built for the given
array sizes; reuse it for later calls with the same shapes and dtypes.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import functools
import gc
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp

from rl.conventions.h_group import authority as authority_lib
from rl.conventions.h_group import batching
from rl.conventions.h_group import game_topology
from rl.conventions.h_group import hsm_types
from rl.conventions.h_group import profiler_evidence
from rl.conventions.h_group import semantic_model
from rl.hsm_profiler import compiler_configuration


@contextmanager
def _coalesce_compiler_collections() -> Iterator[None]:
    """Collect compiler cycles once before the owning preparation call returns.

    Preserve an already disabled collector, including a surrounding combined
    compilation scope. Reference-count cleanup continues during preparation;
    the owner performs one full cyclic collection before restoring automatic
    collection. Existing preparation timers therefore include final cleanup.

    Yields:
        None while the caller prepares its required compiler operations.
    """
    # A caller that already disabled collection retains ownership of its policy.
    if not gc.isenabled():
        yield
        return

    # Avoid repeatedly scanning the compiler's growing graph while it is live.
    gc.disable()
    try:
        yield
    finally:
        # Cleanup stays inside preparation, even after compilation fails. Restore
        # automatic collection even when the final sweep itself raises an error.
        try:
            gc.collect()
        finally:
            gc.enable()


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


def lower_selected_step(
    machine: semantic_model.HSM,
    state: hsm_types.HSMState,
    authority: Any,
    *,
    enabled: bool = True,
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

    Returns:
        A lowered operation with HSM.step_selected's argument and result
        structure. Preparation does not play an action.
    """

    # Choose the normal HSM step or the disabled version from enabled.
    operation = machine.step_selected if enabled else _disabled_step
    batch_size = state.hand_card_ids.shape[0]
    selected = jnp.full(
        (batch_size,), machine.topology.noop_action_id, dtype=jnp.int32
    )
    empty_mask = jnp.zeros((batch_size,), dtype=jnp.bool_)
    return (
        jax.jit(operation)
        .lower(state, authority, authority, selected, empty_mask, empty_mask)
    )


def compile_selected_step(machine, state, authority, *, enabled=True):
    """Compile the shared selected operation for standalone or lazy use.

    Args:
        machine: HSM with the required topology.
        state: Example batched convention state.
        authority: Matching batched game-engine state.
        enabled: Whether to advance the HSM rather than return disabled flags.

    Returns:
        Executable accepting the ordinary selected-step arguments.
    """
    # Standalone callers use exactly the same preparation as worker startup.
    with _coalesce_compiler_collections():
        lowered = lower_selected_step(machine, state, authority, enabled=enabled)
        return lowered.compile(compiler_configuration.hsm_compiler_options())


def _profile_catalogue(
    state: hsm_types.HSMState,
    authority: Any,
    legal_mask: jax.Array,
    *,
    topology: game_topology.Topology,
) -> profiler_evidence.ProfiledClassification:
    """Own the complete action query at the profiler's compilation boundary.

    Args:
        state: Current batched convention state.
        authority: Matching batched game-engine state.
        legal_mask: Complete, unfiltered authority legality [B, action_count].
        topology: Static player and action geometry.

    Returns:
        Every canonical action's classification and its shared rich evidence.

    Raises:
        ValueError: The legality array does not cover the complete catalogue.
    """
    # Owning the IDs establishes completeness; query width alone never does.
    shape = (state.hand_card_ids.shape[0], topology.action_count)
    if legal_mask.shape != shape:
        raise ValueError("the profiler catalogue requires full authority legality")
    action_ids = jnp.broadcast_to(
        jnp.arange(topology.action_count, dtype=jnp.int32), shape
    )

    def classify(current, engine, actions, legal):
        """Build one game's catalogue and evidence from the same classification.

        Args:
            current: Convention state with its singleton game axis.
            engine: Matching singleton engine boundary.
            actions: Complete canonical action IDs [1, action_count].
            legal: Unfiltered authority legality for those actions.

        Returns:
            Classification and rich evidence with leading singleton game axes.
        """
        # Keep published evidence attached to this game's canonical calculation.
        work = semantic_model._classify_action_matrix(
            current, engine, actions, legal, topology,
            report_actions_available=True, complete_catalogue=True,
            project_observer_finesses=True,
        )
        return profiler_evidence.ProfiledClassification(
            work.result, profiler_evidence.profile_evidence(
                work, authority_lib.literal_clued_slots(engine)
            )
        )

    return batching.map_games(classify, state, authority, action_ids, legal_mask)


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
    # Only this owned catalogue opts out of arbitrary-query alternative scanning.
    operation = functools.partial(_profile_catalogue, topology=topology)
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
    with _coalesce_compiler_collections():
        lowered = lower_catalogue(topology, state, authority, legal_mask)
        return lowered.compile(compiler_configuration.hsm_compiler_options())


class BoundaryCompilation(NamedTuple):
    """Keep both completed operations and their overlapping elapsed durations.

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


def compile_boundary(machine, state, authority, legal_mask, *, clock, progress=None):
    """Finish both boundary operations while overlapping backend compilation.

    Args:
        machine: HSM with the required topology.
        state: Example batched convention state.
        authority: Matching batched game-engine state.
        legal_mask: Complete authority legality for the catalogue.
        clock: Profiler clock, or its disabled measurement implementation.
        progress: Optional caller-thread running/done callback for each operation.

    Returns:
        Both completed executables and individual overlapping durations. Their
        sum is not the combined wall time; measure this call for that duration.
    """
    # One owner collects after both native compilers finish, including failures.
    with _coalesce_compiler_collections():
        # Start the longer selected compilation before preparing the catalogue.
        # Both lowerings stay on the owner; native backend work can overlap.
        selected_started = clock()
        if progress:
            progress("selected", "running")
        selected = lower_selected_step(machine, state, authority)

        def compile_selected_backend():
            """Return the finished selected operation and its completion time.

            Returns:
                Executable and completion timestamp from the supplied clock.
            """
            # No runtime mutation or progress callback crosses into this worker.
            executable = selected.compile(compiler_configuration.hsm_compiler_options())
            return executable, clock()

        with ThreadPoolExecutor(max_workers=1) as executor:
            pending = executor.submit(compile_selected_backend)
            catalogue_started = clock()
            if progress:
                progress("catalogue", "running")
            catalogue = compile_catalogue(machine.topology, state, authority, legal_mask)
            catalogue_finished = clock()
            selected, selected_finished = pending.result()
        # Joining also happens on failure; readiness can never precede either result.
        if progress:
            progress("selected", "done")
            progress("catalogue", "done")
        return BoundaryCompilation(
            selected, catalogue, selected_finished - selected_started,
            catalogue_finished - catalogue_started,
        )
