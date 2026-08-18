"""Own compilation, single invocation, and synchronization of a timing rollout."""

from __future__ import annotations

from typing import Any, Callable

import jax

from .timing_collector import TimedTurnCollector, TimedTurnMeasurement


def execute_compiled_rollout(
    jitted_rollout: Any,
    initial_tree: Any,
    collector: TimedTurnCollector,
    *,
    block_until_ready: Callable[[Any], Any] = jax.block_until_ready,
    effects_barrier: Callable[[], None] = jax.effects_barrier,
) -> tuple[Any, tuple[TimedTurnMeasurement, ...]]:
    """Compile, invoke once, synchronize, and snapshot one finite rollout.

    Args:
        jitted_rollout: JAX-staged callable supporting ``lower(initial_tree)``.
            Its static shapes and pytree structure are determined by
            ``initial_tree``.
        initial_tree: Fixed-shape rollout carry supplied unchanged to lowering
            and to the single compiled executable invocation.
        collector: Worker-local callback collector. Its snapshot is read only
            after device values and ordered effects are synchronized.
        block_until_ready: Complete-result-tree synchronization operation.
            Defaults to ``jax.block_until_ready``.
        effects_barrier: Ordered-effect synchronization operation. Defaults to
            ``jax.effects_barrier`` and runs after result readiness.

    Returns:
        The synchronized final result pytree and the collector's immutable,
        ordered Timed Turn measurements.

    Raises:
        Exception: Propagates lowering, compilation, executable invocation,
            result synchronization, effect-barrier, and collector snapshot
            failures. In particular, an unmatched callback pair cannot produce
            a successful timing tuple.

    Notes:
        Ordering is strict: lower, compile, invoke exactly once, make the whole
        result tree ready, barrier all ordered effects, then snapshot. This
        function performs no result materialization or semantic validation.
    """

    lowered = jitted_rollout.lower(initial_tree)
    executable = lowered.compile()
    final_tree = executable(initial_tree)
    final_tree = block_until_ready(final_tree)
    effects_barrier()
    return final_tree, collector.snapshot()
