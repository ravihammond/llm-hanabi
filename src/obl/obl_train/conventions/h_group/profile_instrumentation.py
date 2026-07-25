"""Profiling-only HSM implementation and saturating measurements."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .archive import ArchiveReplaySpine
from .contract import FullDiagnosticMode, HSMFullDiagnosticOutcome
from .manifests import InstrumentationMode

UINT32_MAX = (1 << 32) - 1


@dataclass(frozen=True)
class MeasurementCounter:
    """One saturating profiling-only unsigned work measurement."""

    value: int = 0
    overflowed: bool = False

    def __post_init__(self) -> None:
        if self.value < 0 or self.value > UINT32_MAX:
            raise ValueError("measurement counter must fit unsigned 32-bit storage")

    def add(self, increment: int) -> "MeasurementCounter":
        """Return the saturating sum and preserve prior overflow."""

        if increment < 0:
            raise ValueError("measurement increments must be non-negative")
        total = self.value + increment
        return MeasurementCounter(
            value=min(total, UINT32_MAX),
            overflowed=self.overflowed or total > UINT32_MAX,
        )

    def render(self) -> str:
        """Render an exact value or an overflowed lower bound."""

        prefix = ">= " if self.overflowed else ""
        return f"{prefix}{self.value}"


@dataclass(frozen=True)
class HSMWorkMeasurements:
    """Stable compact work attribution materialized from a complete outcome."""

    evaluation_invocations: MeasurementCounter
    sliced_items: MeasurementCounter | None
    propagation_steps: MeasurementCounter | None
    exact_queries: MeasurementCounter | None
    branches: MeasurementCounter | None
    pruned_branches: MeasurementCounter | None
    merged_diagnoses: MeasurementCounter | None
    diagnoses: MeasurementCounter | None
    mistaken_actions: MeasurementCounter | None
    cache_hits: MeasurementCounter | None
    cache_misses: MeasurementCounter | None
    capacity_pressure: MeasurementCounter | None
    transition_capacity: MeasurementCounter | None
    card_capacity: MeasurementCounter | None
    connection_capacity: MeasurementCounter | None
    obligation_capacity: MeasurementCounter | None

    @property
    def overflowed(self) -> bool:
        """Whether any available counter saturated."""

        return any(
            counter.overflowed
            for counter in self.__dict__.values()
            if isinstance(counter, MeasurementCounter)
        )


def _counter(value: Any) -> MeasurementCounter:
    numeric = int(value)
    if numeric <= UINT32_MAX:
        return MeasurementCounter(numeric)
    return MeasurementCounter(UINT32_MAX, overflowed=True)


class InstrumentedArchiveReplaySpine(ArchiveReplaySpine):
    """Separately selected full-diagnostic implementation for profiling only."""

    def __init__(self, *, detail: bool = False) -> None:
        super().__init__()
        self.instrumentation_mode = (
            InstrumentationMode.DETAILED if detail else InstrumentationMode.COUNTERS
        )
        self._evaluation_invocations = MeasurementCounter()

    def evaluate_hsm(
        self,
        archive,
        request,
        *,
        output_mode,
        selected_action_id,
    ):
        """Evaluate through the canonical semantics while counting this invocation."""

        if not isinstance(output_mode, FullDiagnosticMode):
            raise TypeError("instrumented profiling supports full-diagnostic mode only")
        if selected_action_id is not None:
            raise ValueError("instrumented full diagnostics accept no selected action")
        self._evaluation_invocations = self._evaluation_invocations.add(1)
        return super().evaluate_hsm(
            archive,
            request,
            output_mode=output_mode,
            selected_action_id=selected_action_id,
        )

    def materialize_work(
        self, outcome: HSMFullDiagnosticOutcome
    ) -> HSMWorkMeasurements:
        """Materialize privacy-safe counters after final device synchronization."""

        if not bool(outcome.success_valid):
            return HSMWorkMeasurements(
                evaluation_invocations=self._evaluation_invocations,
                sliced_items=None,
                propagation_steps=None,
                exact_queries=None,
                branches=None,
                pruned_branches=None,
                merged_diagnoses=None,
                diagnoses=None,
                mistaken_actions=None,
                cache_hits=None,
                cache_misses=None,
                capacity_pressure=None,
                transition_capacity=None,
                card_capacity=None,
                connection_capacity=None,
                obligation_capacity=None,
            )

        payload = outcome.success
        result = payload.result
        solver = result.solver_diagnostics
        capacity = result.capacity_diagnostics
        return HSMWorkMeasurements(
            evaluation_invocations=self._evaluation_invocations,
            sliced_items=_counter(capacity.transition_count),
            propagation_steps=_counter(solver.propagation_count),
            exact_queries=_counter(solver.exact_knowledge_query_count),
            branches=_counter(solver.decision_count),
            pruned_branches=None,
            merged_diagnoses=None,
            diagnoses=_counter(payload.diagnoses.count),
            mistaken_actions=_counter(result.relaxed_sources.count),
            cache_hits=None,
            cache_misses=None,
            capacity_pressure=_counter(
                0 if bool(capacity.within_proven_capacity) else 1
            ),
            transition_capacity=_counter(capacity.transition_capacity),
            card_capacity=_counter(capacity.card_capacity),
            connection_capacity=_counter(capacity.connection_capacity),
            obligation_capacity=_counter(capacity.obligation_capacity),
        )


def unavailable_work_measurements(
    *, evaluation_invocations: int
) -> HSMWorkMeasurements:
    """Return a shaped unavailable snapshot for injected implementations."""

    return HSMWorkMeasurements(
        evaluation_invocations=_counter(evaluation_invocations),
        sliced_items=None,
        propagation_steps=None,
        exact_queries=None,
        branches=None,
        pruned_branches=None,
        merged_diagnoses=None,
        diagnoses=None,
        mistaken_actions=None,
        cache_hits=None,
        cache_misses=None,
        capacity_pressure=None,
        transition_capacity=None,
        card_capacity=None,
        connection_capacity=None,
        obligation_capacity=None,
    )
