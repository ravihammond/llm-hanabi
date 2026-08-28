"""Own compilation, single invocation, and synchronization of a timing rollout."""

from __future__ import annotations

from typing import Any, Callable

import jax

from .protocol import BoundaryCataloguePhase
from .timing_collector import TimedTurnCollector, TimedTurnMeasurement
from .timing_failure import (
    SelectedRolloutTimingError,
    TimingDiagnostic,
    TimingFailureCode,
)


def _stage_failure(
    code: TimingFailureCode,
    stage: str,
    error: Exception,
) -> SelectedRolloutTimingError:
    """Hide private exception text while retaining a useful failed stage."""

    if isinstance(error, SelectedRolloutTimingError):
        return error
    return SelectedRolloutTimingError(
        code,
        f"Selected Rollout Timing failed during {stage}.",
        diagnostic=TimingDiagnostic.from_facts(
            fact="execution stage",
            expected="completed",
            observed={"stage": stage, "error_type": type(error).__name__},
        ),
    )


def execute_compiled_rollout(
    jitted_rollout: Any,
    initial_tree: Any,
    collector: TimedTurnCollector,
    *,
    phase_callback: Callable[[BoundaryCataloguePhase], None] = lambda phase: None,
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

    try:
        phase_callback(BoundaryCataloguePhase.LOWERING)
        lowered = jitted_rollout.lower(initial_tree)
        phase_callback(BoundaryCataloguePhase.COMPILATION)
        executable = lowered.compile()
        phase_callback(BoundaryCataloguePhase.EXECUTION)
        final_tree = executable(initial_tree)
    except Exception as error:
        raise _stage_failure(
            TimingFailureCode.ROLLOUT_RUNTIME, "compiled rollout", error
        ) from error
    try:
        final_tree = block_until_ready(final_tree)
        effects_barrier()
    except Exception as error:
        raise _stage_failure(
            TimingFailureCode.SYNCHRONIZATION, "synchronization", error
        ) from error
    try:
        timings = collector.snapshot()
    except Exception as error:
        raise _stage_failure(
            TimingFailureCode.CALLBACK_PROTOCOL, "callback collection", error
        ) from error
    return final_tree, timings
