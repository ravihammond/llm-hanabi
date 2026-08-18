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
    """Compile first, invoke exactly once, and materialize timing only afterward."""

    lowered = jitted_rollout.lower(initial_tree)
    executable = lowered.compile()
    final_tree = executable(initial_tree)
    final_tree = block_until_ready(final_tree)
    effects_barrier()
    return final_tree, collector.snapshot()
