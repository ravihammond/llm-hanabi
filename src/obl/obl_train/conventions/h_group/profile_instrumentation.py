"""Instrumented canonical HSM adapter and device measurement contract."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, replace
from enum import IntEnum
import gzip
import json
import math
from pathlib import Path
import tempfile
from typing import Any, Callable, Iterator

import jax
import jax.numpy as jnp
from flax import struct

from .archive import ArchiveReplaySpine
from .manifests import InstrumentationMode
from .pipeline import (
    HSMExecutionStage,
    HSMStageEvent,
    HSMStageExecutor,
    HSMStageTiming,
)

UINT32_MAX = (1 << 32) - 1
_EVALUATION_SPAN = "hsm_evaluation"
_PROGRAM_TABLE_NAMES = (
    "decisions",
    "guards",
    "knowledge_frames",
    "identity_restrictions",
    "knowledge_queries",
    "cardinalities",
    "focused_interpretations",
    "play_connections",
    "play_prerequisites",
    "witnesses",
    "obligations",
    "progress",
    "action_licenses",
    "sources",
    "evidence_availability",
    "provenance",
    "output_contributions",
)


HSM_PROFILE_STAGE_ORDER = tuple(HSMExecutionStage)


class HSMProfileCounter(IntEnum):
    """Stable device-counter coordinates for one profiled HSM evaluation."""

    EVALUATION_INVOCATIONS = 0
    COMPILER_ROWS_EMITTED = 1
    COMPILER_ROWS_RETAINED = 2
    SLICE_ROOTS = 3
    BACKWARDS_SLICED_ITEMS = 4
    PROPAGATION_SETTLED_QUERIES = 5
    PROPAGATION_EXECUTED_QUERIES = 6
    EXACT_QUERIES = 7
    WITNESS_RESULTS = 8
    EXHAUSTION_RESULTS = 9
    BRANCHES = 10
    IMPOSSIBLE_CHILDREN = 11
    SEMANTIC_DONT_CARES = 12
    RESIDUAL_MERGES = 13
    DIAGNOSIS_MERGES = 14
    CORRECTNESS_CAPACITY_PRESSURE = 15
    BACKPRESSURE_EVENTS = 16
    CACHE_HITS = 17
    CACHE_MISSES = 18
    CACHE_FALLBACKS = 19
    RETAINED_DIAGNOSES = 20
    MISTAKEN_ACTIONS = 21
    TRANSITION_CAPACITY = 22
    CARD_CAPACITY = 23
    CONNECTION_CAPACITY = 24
    OBLIGATION_CAPACITY = 25


_COUNTER_COUNT = len(HSMProfileCounter)


@dataclass(frozen=True)
class HSMStageMeasurement:
    """One real profile trace span with an optional device duration.

    The compiled profiling path places the named span around the actual stage
    call. JAX does not expose portable per-scope device durations through the
    executable result, so elapsed time remains unavailable unless a backend
    trace reader supplies it. Host time is never substituted.

    Attributes:
        name: Stable machine-readable span name.
        parent: Parent trace span, or ``None`` for the evaluation root.
        elapsed_seconds: Device duration, or ``None`` when unavailable.
    """

    name: str
    parent: str | None
    elapsed_seconds: float | None = None

    def __post_init__(self) -> None:
        if self.elapsed_seconds is not None and self.elapsed_seconds < 0:
            raise ValueError("stage duration must be non-negative")


def unavailable_stage_measurements() -> tuple[HSMStageMeasurement, ...]:
    """Return the real trace topology with honestly unavailable durations."""

    return (
        HSMStageMeasurement(name=_EVALUATION_SPAN, parent=None),
        *(
            HSMStageMeasurement(name=stage.value, parent=_EVALUATION_SPAN)
            for stage in HSM_PROFILE_STAGE_ORDER
        ),
    )


def _trace_event_text(event: dict[str, Any]) -> str:
    """Return searchable trace metadata without publishing it."""

    return " ".join(
        (
            str(event.get("name", "")),
            str(event.get("cat", "")),
            json.dumps(event.get("args", {}), sort_keys=True, default=str),
        )
    )


def _trace_event_interval(
    event: dict[str, Any],
) -> tuple[tuple[Any, Any], float, float] | None:
    """Return one complete Chrome-trace interval in microseconds."""

    if event.get("ph") != "X":
        return None
    try:
        started = float(event["ts"])
        duration = float(event["dur"])
    except (KeyError, TypeError, ValueError):
        return None
    if not math.isfinite(started) or not math.isfinite(duration) or duration < 0:
        return None
    return (
        (event.get("pid"), event.get("tid")),
        started,
        started + duration,
    )


def _trace_documents(directory: Path) -> Iterator[dict[str, Any]]:
    """Yield readable Chrome/Perfetto JSON documents from one private trace."""

    candidates = (
        *directory.rglob("*.json.gz"),
        *directory.rglob("*.trace.json"),
        *directory.rglob("*.json"),
    )
    for path in candidates:
        try:
            if path.suffix == ".gz":
                with gzip.open(path, mode="rt", encoding="utf-8") as stream:
                    document = json.load(stream)
            else:
                with path.open(encoding="utf-8") as stream:
                    document = json.load(stream)
        except (OSError, UnicodeError, json.JSONDecodeError):
            continue
        if isinstance(document, dict):
            yield document


def _interval_union_duration(intervals: list[tuple[float, float]]) -> float:
    """Return the union duration of intervals on one device track."""

    if not intervals:
        return 0.0
    ordered = sorted(intervals)
    started, finished = ordered[0]
    duration = 0.0
    for next_started, next_finished in ordered[1:]:
        if next_started <= finished:
            finished = max(finished, next_finished)
            continue
        duration += finished - started
        started, finished = next_started, next_finished
    return duration + finished - started


def parse_profile_trace(directory: Path) -> tuple[HSMStageMeasurement, ...]:
    """Extract real named-scope interval unions from a Chrome/Perfetto trace.

    Chrome trace timestamps and durations are expressed in microseconds. When a
    backend emits several operations carrying the same JAX named scope, the
    reported duration is their interval union on the track with the greatest
    active duration. Gaps and overlapping device tracks are never counted. If the backend does
    not preserve usable named-scope events, the stable rows remain ``n/a``.
    """

    intervals_by_scope: dict[
        str,
        dict[tuple[Any, Any], list[tuple[float, float]]],
    ] = {
        _EVALUATION_SPAN: {},
        **{stage.value: {} for stage in HSM_PROFILE_STAGE_ORDER},
    }
    for document in _trace_documents(directory):
        events = document.get("traceEvents", ())
        if not isinstance(events, list):
            continue
        for event in events:
            if not isinstance(event, dict):
                continue
            interval = _trace_event_interval(event)
            if interval is None:
                continue
            track, started, finished = interval
            metadata = _trace_event_text(event)
            for scope in intervals_by_scope:
                if scope in metadata:
                    intervals_by_scope[scope].setdefault(track, []).append(
                        (started, finished)
                    )

    durations: dict[str, float | None] = {}
    for scope, tracks in intervals_by_scope.items():
        track_unions = [
            _interval_union_duration(intervals)
            for intervals in tracks.values()
            if intervals
        ]
        durations[scope] = max(track_unions) / 1_000_000 if track_unions else None
    return (
        HSMStageMeasurement(
            name=_EVALUATION_SPAN,
            parent=None,
            elapsed_seconds=durations[_EVALUATION_SPAN],
        ),
        *(
            HSMStageMeasurement(
                name=stage.value,
                parent=_EVALUATION_SPAN,
                elapsed_seconds=durations[stage.value],
            )
            for stage in HSM_PROFILE_STAGE_ORDER
        ),
    )


@dataclass
class ProfileTraceCapture:
    """Best-effort private trace whose outputs populate on context exit.

    Attributes:
        measurements: Parsed stage measurements, or unavailable rows when trace
            collection or parsing fails.
        timeline_path: Final persistent Perfetto artifact, when one was requested
            and successfully materialized.
    """

    measurements: tuple[HSMStageMeasurement, ...]
    timeline_path: Path | None = None


@contextmanager
def collect_profile_trace(
    *,
    output_directory: Path | None = None,
) -> Iterator[ProfileTraceCapture]:
    """Collect one private JAX trace without changing evaluation semantics.

    Args:
        output_directory: Explicit persistent timeline location. When omitted,
            the trace is private temporary measurement storage.

    Yields:
        Mutable capture populated with parsed measurements and the final
        persistent artifact path on context exit.
    """

    capture = ProfileTraceCapture(measurements=unavailable_stage_measurements())
    temporary_directory: tempfile.TemporaryDirectory[str] | None = None
    try:
        if output_directory is None:
            temporary_directory = tempfile.TemporaryDirectory(prefix="hsm-profile-")
            directory = Path(temporary_directory.name)
        else:
            directory = output_directory
            directory.mkdir(parents=True, exist_ok=True)
        directory.chmod(0o700)
        trace_context = jax.profiler.trace(
            str(directory),
            create_perfetto_trace=True,
        )
        trace_context.__enter__()
    except Exception:
        # Filesystem and profiler support are both observational dependencies.
        # If either is unavailable, run the canonical HSM exactly once and keep
        # every backend-derived stage duration honestly unavailable.
        if temporary_directory is not None:
            try:
                temporary_directory.cleanup()
            except Exception:
                pass
        yield capture
        return

    try:
        yield capture
    finally:
        try:
            trace_context.__exit__(None, None, None)
        except Exception:
            # Trace publication is observational and must never replace the
            # canonical HSM outcome with a profiler transport error.
            pass
        try:
            capture.measurements = parse_profile_trace(directory)
        except Exception:
            capture.measurements = unavailable_stage_measurements()
        if output_directory is not None:
            try:
                timeline_paths = tuple(directory.rglob("perfetto_trace.json.gz"))
                if timeline_paths:
                    capture.timeline_path = max(
                        timeline_paths,
                        key=lambda path: path.stat().st_mtime_ns,
                    )
            except OSError:
                # Timeline discovery is observational just like trace parsing.
                capture.timeline_path = None
        if temporary_directory is not None:
            try:
                temporary_directory.cleanup()
            except Exception:
                pass


@dataclass(frozen=True)
class MeasurementCounter:
    """One saturating profiling-only unsigned work measurement."""

    value: int = 0
    overflowed: bool = False
    disabled: bool = False

    def __post_init__(self) -> None:
        if self.value < 0 or self.value > UINT32_MAX:
            raise ValueError("measurement counter must fit unsigned 32-bit storage")
        if self.disabled and (self.value != 0 or self.overflowed):
            raise ValueError("disabled measurements cannot carry a value")

    def add(self, increment: int) -> "MeasurementCounter":
        """Return the saturating sum and preserve prior overflow."""

        if increment < 0:
            raise ValueError("measurement increments must be non-negative")
        if self.disabled:
            raise ValueError("disabled measurements cannot be incremented")
        total = self.value + increment
        return MeasurementCounter(
            value=min(total, UINT32_MAX),
            overflowed=self.overflowed or total > UINT32_MAX,
        )

    def render(self) -> str:
        """Render an exact value or an overflowed lower bound."""

        if self.disabled:
            return "disabled"
        prefix = ">= " if self.overflowed else ""
        return f"{prefix}{self.value}"


@struct.dataclass
class DeviceMeasurementRecorder:
    """Fixed-shape recorder carried only by the profiled executable.

    ``add`` is called by profiling-specialized compiler and solver operations
    at the point where the named work occurs. The ordinary executable never
    constructs this PyTree and therefore cannot retain dormant counter state.

    Attributes:
        values: Saturating unsigned 32-bit values.
        overflowed: Sticky overflow flags.
        available: Whether the corresponding operation site emitted a value.
        disabled: Whether the underlying optional facility was not compiled.
    """

    values: jnp.ndarray
    overflowed: jnp.ndarray
    available: jnp.ndarray
    disabled: jnp.ndarray

    def add(
        self,
        counter: HSMProfileCounter,
        increment: jnp.ndarray | int,
    ) -> "DeviceMeasurementRecorder":
        """Add one non-negative operation-site increment with saturation."""

        index = int(counter)
        current = self.values[index]
        addition = jnp.asarray(increment, dtype=jnp.uint32)
        room = jnp.asarray(UINT32_MAX, dtype=jnp.uint32) - current
        overflow = addition > room
        value = jnp.where(
            overflow,
            jnp.asarray(UINT32_MAX, dtype=jnp.uint32),
            current + addition,
        )
        return self.replace(
            values=self.values.at[index].set(value),
            overflowed=self.overflowed.at[index].set(self.overflowed[index] | overflow),
            available=self.available.at[index].set(True),
            disabled=self.disabled.at[index].set(False),
        )

    def disable(self, counter: HSMProfileCounter) -> "DeviceMeasurementRecorder":
        """Mark one optional facility as absent from this executable."""

        index = int(counter)
        return self.replace(
            values=self.values.at[index].set(jnp.uint32(0)),
            overflowed=self.overflowed.at[index].set(False),
            available=self.available.at[index].set(False),
            disabled=self.disabled.at[index].set(True),
        )


def empty_device_measurement_recorder() -> DeviceMeasurementRecorder:
    """Allocate the profile-only device recorder."""

    return DeviceMeasurementRecorder(
        values=jnp.zeros((_COUNTER_COUNT,), dtype=jnp.uint32),
        overflowed=jnp.zeros((_COUNTER_COUNT,), dtype=jnp.bool_),
        available=jnp.zeros((_COUNTER_COUNT,), dtype=jnp.bool_),
        disabled=jnp.zeros((_COUNTER_COUNT,), dtype=jnp.bool_),
    )


@dataclass(frozen=True)
class HSMWorkMeasurements:
    """Stable profiling-only work attribution for one exact evaluation.

    Attributes:
        evaluation_invocations: Number of canonical HSM evaluations performed.
        compiler_rows_emitted: Compiler rows considered before retention.
        compiler_rows_retained: Compiler rows retained in the semantic program.
        history_roots: Historical roots retained for multi-root evaluation.
        convention_sources: Convention Application Sources retained in the
            semantic program.
        mistaken_action_pass_bound: Static upper bound on Mistaken Action
            fixed-point passes.
        slice_roots: Roots supplied to backwards slicing.
        backwards_sliced_items: Program items retained by backwards slicing.
        propagation_settled_queries: Queries settled during propagation.
        propagation_executed_queries: Query propagations actually executed.
        exact_queries: Exact Knowledge Queries performed.
        solver_decisions: Finite-domain decisions represented by exact solving.
        completed_interpretations: Exact interpretations aggregated.
        distinct_physical_guards: Materialized exact Physical Guard clauses.
        witness_results: Exact queries proved by a witness.
        exhaustion_results: Exact queries proved by exhaustive elimination.
        branches: Exact-search branches created.
        impossible_children: Exact-search children rejected as impossible.
        semantic_dont_cares: Semantic decisions irrelevant to an output.
        residual_merges: Equivalent residual states merged.
        diagnosis_merges: Equivalent HSM Diagnoses merged losslessly.
        correctness_capacity_pressure: Correctness-bearing capacity pressure.
        backpressure_events: Work Arena scheduling backpressure events.
        cache_fallbacks: Full-cache cases that continued with exact recomputation.
        retained_diagnoses: Correlated HSM Diagnoses retained in the result.
        mistaken_actions: Mistaken Actions proven by the fixed point.
        cache_hits: Exact performance-cache hits.
        cache_misses: Exact performance-cache misses.
        knowledge_frame_solve_requests: Complete frame answers requested.
        knowledge_frame_cache_hits: Complete exact frame-key hits.
        knowledge_frame_cache_misses: Complete exact frame-key misses.
        knowledge_frame_cache_fallbacks: Disabled/full frame-cache solves.
        knowledge_query_cache_hits: Complete exact query-key hits.
        knowledge_query_cache_misses: Complete exact query-key misses.
        knowledge_query_cache_fallbacks: Disabled/full query-cache solves.
        cardinality_passes_avoided: Fixed-point passes skipped by reuse.
        cardinality_propagation_passes: Fixed-point passes actually executed.
        matching_requests: Base and edge copy-feasibility answers requested.
        complete_matching_traversals: Complete augmenting traversals executed.
        exact_matching_reused_results: Edge answers from shared reachability.
        supported_identity_edges: Card/identity edges with complete witnesses.
        matching_avoided_duplicate_work: Full edge traversals avoided.
        completed_branches: Residual branches solved completely.
        distinct_guard_reuses: New Physical Guards retained after residual reuse.
        branch_releases: Retired Work Arena branches cleared.
        peak_active_lanes: Maximum simultaneously active Work Arena lanes.
        transition_capacity: Transition capacity allocated for the request.
        card_capacity: Stable Card capacity allocated for the request.
        connection_capacity: Play Connection capacity allocated for the request.
        obligation_capacity: Connection Obligation capacity for the request.
    """

    evaluation_invocations: MeasurementCounter
    compiler_rows_emitted: MeasurementCounter | None
    compiler_rows_retained: MeasurementCounter | None
    history_roots: MeasurementCounter | None
    convention_sources: MeasurementCounter | None
    mistaken_action_pass_bound: MeasurementCounter | None
    slice_roots: MeasurementCounter | None
    backwards_sliced_items: MeasurementCounter | None
    propagation_settled_queries: MeasurementCounter | None
    propagation_executed_queries: MeasurementCounter | None
    exact_queries: MeasurementCounter | None
    solver_decisions: MeasurementCounter | None
    completed_interpretations: MeasurementCounter | None
    distinct_physical_guards: MeasurementCounter | None
    witness_results: MeasurementCounter | None
    exhaustion_results: MeasurementCounter | None
    branches: MeasurementCounter | None
    impossible_children: MeasurementCounter | None
    semantic_dont_cares: MeasurementCounter | None
    residual_merges: MeasurementCounter | None
    diagnosis_merges: MeasurementCounter | None
    correctness_capacity_pressure: MeasurementCounter | None
    backpressure_events: MeasurementCounter | None
    cache_fallbacks: MeasurementCounter | None
    retained_diagnoses: MeasurementCounter | None
    mistaken_actions: MeasurementCounter | None
    cache_hits: MeasurementCounter | None
    cache_misses: MeasurementCounter | None
    knowledge_frame_solve_requests: MeasurementCounter | None
    knowledge_frame_cache_hits: MeasurementCounter | None
    knowledge_frame_cache_misses: MeasurementCounter | None
    knowledge_frame_cache_fallbacks: MeasurementCounter | None
    knowledge_query_cache_hits: MeasurementCounter | None
    knowledge_query_cache_misses: MeasurementCounter | None
    knowledge_query_cache_fallbacks: MeasurementCounter | None
    cardinality_passes_avoided: MeasurementCounter | None
    cardinality_propagation_passes: MeasurementCounter | None
    matching_requests: MeasurementCounter | None
    complete_matching_traversals: MeasurementCounter | None
    exact_matching_reused_results: MeasurementCounter | None
    supported_identity_edges: MeasurementCounter | None
    matching_avoided_duplicate_work: MeasurementCounter | None
    completed_branches: MeasurementCounter | None
    distinct_guard_reuses: MeasurementCounter | None
    branch_releases: MeasurementCounter | None
    peak_active_lanes: MeasurementCounter | None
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


def _materialize_counter(
    recorder: DeviceMeasurementRecorder,
    counter: HSMProfileCounter,
) -> MeasurementCounter | None:
    index = int(counter)
    if bool(recorder.disabled[index]):
        return MeasurementCounter(disabled=True)
    if not bool(recorder.available[index]):
        return None
    return MeasurementCounter(
        value=int(recorder.values[index]),
        overflowed=bool(recorder.overflowed[index]),
    )


def materialize_device_work(
    recorder: DeviceMeasurementRecorder,
) -> HSMWorkMeasurements:
    """Materialize already-synchronized device counters without proxies."""

    def available(counter: HSMProfileCounter) -> MeasurementCounter | None:
        return _materialize_counter(recorder, counter)

    invocation = available(HSMProfileCounter.EVALUATION_INVOCATIONS)
    if invocation is None:
        raise ValueError("profiled executable omitted its invocation counter")
    return HSMWorkMeasurements(
        evaluation_invocations=invocation,
        compiler_rows_emitted=available(HSMProfileCounter.COMPILER_ROWS_EMITTED),
        compiler_rows_retained=available(HSMProfileCounter.COMPILER_ROWS_RETAINED),
        history_roots=None,
        convention_sources=None,
        mistaken_action_pass_bound=None,
        slice_roots=available(HSMProfileCounter.SLICE_ROOTS),
        backwards_sliced_items=available(HSMProfileCounter.BACKWARDS_SLICED_ITEMS),
        propagation_settled_queries=available(
            HSMProfileCounter.PROPAGATION_SETTLED_QUERIES
        ),
        propagation_executed_queries=available(
            HSMProfileCounter.PROPAGATION_EXECUTED_QUERIES
        ),
        exact_queries=available(HSMProfileCounter.EXACT_QUERIES),
        solver_decisions=None,
        completed_interpretations=None,
        distinct_physical_guards=None,
        witness_results=available(HSMProfileCounter.WITNESS_RESULTS),
        exhaustion_results=available(HSMProfileCounter.EXHAUSTION_RESULTS),
        branches=available(HSMProfileCounter.BRANCHES),
        impossible_children=available(HSMProfileCounter.IMPOSSIBLE_CHILDREN),
        semantic_dont_cares=available(HSMProfileCounter.SEMANTIC_DONT_CARES),
        residual_merges=available(HSMProfileCounter.RESIDUAL_MERGES),
        diagnosis_merges=available(HSMProfileCounter.DIAGNOSIS_MERGES),
        correctness_capacity_pressure=available(
            HSMProfileCounter.CORRECTNESS_CAPACITY_PRESSURE
        ),
        backpressure_events=available(HSMProfileCounter.BACKPRESSURE_EVENTS),
        cache_fallbacks=available(HSMProfileCounter.CACHE_FALLBACKS),
        retained_diagnoses=available(HSMProfileCounter.RETAINED_DIAGNOSES),
        mistaken_actions=available(HSMProfileCounter.MISTAKEN_ACTIONS),
        cache_hits=available(HSMProfileCounter.CACHE_HITS),
        cache_misses=available(HSMProfileCounter.CACHE_MISSES),
        knowledge_frame_solve_requests=None,
        knowledge_frame_cache_hits=None,
        knowledge_frame_cache_misses=None,
        knowledge_frame_cache_fallbacks=None,
        knowledge_query_cache_hits=None,
        knowledge_query_cache_misses=None,
        knowledge_query_cache_fallbacks=None,
        cardinality_passes_avoided=None,
        cardinality_propagation_passes=None,
        matching_requests=None,
        complete_matching_traversals=None,
        exact_matching_reused_results=None,
        supported_identity_edges=None,
        matching_avoided_duplicate_work=None,
        completed_branches=None,
        distinct_guard_reuses=None,
        branch_releases=None,
        peak_active_lanes=None,
        transition_capacity=available(HSMProfileCounter.TRANSITION_CAPACITY),
        card_capacity=available(HSMProfileCounter.CARD_CAPACITY),
        connection_capacity=available(HSMProfileCounter.CONNECTION_CAPACITY),
        obligation_capacity=available(HSMProfileCounter.OBLIGATION_CAPACITY),
    )


class InstrumentedArchiveReplaySpine(ArchiveReplaySpine):
    """Canonical replay spine observed at the shared executable lifecycle."""

    def __init__(
        self,
        *,
        detail: bool = False,
        stage_observer: Callable[[HSMStageEvent], None] | None = None,
    ) -> None:
        """Initialize observational instrumentation around the shared executor.

        Args:
            detail: Whether the host report includes detailed measurements.
            stage_observer: Optional observer of shared-stage lifecycle events.
        """

        super().__init__(
            stage_executor=HSMStageExecutor(
                observer=stage_observer,
                result_observer=self._observe_stage_result,
                request_observer=self._reset_stage_observations,
            ),
        )
        self.instrumentation_mode = (
            InstrumentationMode.DETAILED if detail else InstrumentationMode.COUNTERS
        )
        self.detail = detail
        self._compiler_rows_emitted: int | None = None
        self._compiler_rows_retained: int | None = None
        self._history_roots: int | None = None
        self._convention_sources: int | None = None
        self._mistaken_action_pass_bound: int | None = None
        self._outcome: Any | None = None

    def _reset_stage_observations(self) -> None:
        """Release observational state retained from the preceding request."""

        self._compiler_rows_emitted = None
        self._compiler_rows_retained = None
        self._history_roots = None
        self._convention_sources = None
        self._mistaken_action_pass_bound = None
        self._outcome = None

    def _observe_stage_result(
        self,
        stage: HSMExecutionStage,
        output: Any,
    ) -> None:
        """Collect counters from synchronized shared outputs without composing them."""

        if stage is HSMExecutionStage.MULTI_ROOT_SEMANTIC_COMPILATION:
            multi_root, _ = output
            counts = [
                (int(table.count), int(jnp.sum(table.valid, dtype=jnp.uint32)))
                for table in (
                    getattr(multi_root.program, name) for name in _PROGRAM_TABLE_NAMES
                )
            ]
            self._compiler_rows_emitted = sum(emitted for emitted, _ in counts)
            self._compiler_rows_retained = sum(retained for _, retained in counts)
            historical_roots = multi_root.roots.valid & (
                multi_root.roots.accepted_action_id >= 0
            )
            self._history_roots = int(jnp.sum(historical_roots, dtype=jnp.uint32))
            self._convention_sources = int(multi_root.program.sources.count)
            self._mistaken_action_pass_bound = self._history_roots
        elif stage is HSMExecutionStage.EXACT_SOLVING_RESULT_PROJECTION:
            self._outcome = output

    @property
    def stage_timings(self) -> tuple[HSMStageTiming, ...]:
        """Return completed shared-stage lifecycle measurements."""

        return tuple(self._stage_executor.timings)

    @property
    def work_measurements(self) -> HSMWorkMeasurements:
        """Materialize observational work counters from shared stage outputs."""

        work = unavailable_work_measurements(evaluation_invocations=1)
        work = replace(
            work,
            compiler_rows_emitted=(
                None
                if self._compiler_rows_emitted is None
                else _counter(self._compiler_rows_emitted)
            ),
            compiler_rows_retained=(
                None
                if self._compiler_rows_retained is None
                else _counter(self._compiler_rows_retained)
            ),
            history_roots=(
                None
                if self._history_roots is None
                else _counter(self._history_roots)
            ),
            convention_sources=(
                None
                if self._convention_sources is None
                else _counter(self._convention_sources)
            ),
            mistaken_action_pass_bound=(
                None
                if self._mistaken_action_pass_bound is None
                else _counter(self._mistaken_action_pass_bound)
            ),
        )
        outcome = self._outcome
        self._outcome = None
        if outcome is None or not bool(outcome.success_valid):
            return work
        result = outcome.success.result
        capacities = result.capacity_diagnostics
        solver = result.solver_diagnostics
        diagnosis_count = int(outcome.success.diagnoses.count)
        physical_guard_counts = outcome.success.diagnoses.physical_guard.count
        # Rows beyond the retained diagnosis count are fixed-shape padding, so
        # including them would turn storage capacity into reported semantic work.
        distinct_physical_guards = int(
            jnp.sum(physical_guard_counts[:diagnosis_count], dtype=jnp.uint32)
        )
        return replace(
            work,
            retained_diagnoses=_counter(outcome.success.diagnoses.count),
            mistaken_actions=_counter(result.mistaken_actions.count),
            correctness_capacity_pressure=_counter(~capacities.within_proven_capacity),
            branches=_counter(solver.branch_create_count),
            solver_decisions=_counter(solver.decision_count),
            completed_interpretations=_counter(
                solver.retained_interpretation_count
            ),
            distinct_physical_guards=_counter(distinct_physical_guards),
            propagation_executed_queries=_counter(solver.propagation_count),
            exact_queries=_counter(solver.exact_knowledge_query_count),
            residual_merges=_counter(solver.reused_residual_count),
            backpressure_events=_counter(solver.backpressure_count),
            cache_hits=_counter(solver.reused_residual_count),
            cache_misses=_counter(solver.cache_miss_count),
            cache_fallbacks=_counter(solver.cache_fallback_count),
            knowledge_frame_solve_requests=_counter(
                solver.knowledge_frame_solve_request_count
            ),
            knowledge_frame_cache_hits=_counter(
                solver.knowledge_frame_cache_hit_count
            ),
            knowledge_frame_cache_misses=_counter(
                solver.knowledge_frame_cache_miss_count
            ),
            knowledge_frame_cache_fallbacks=_counter(
                solver.knowledge_frame_cache_fallback_count
            ),
            knowledge_query_cache_hits=_counter(
                solver.knowledge_query_cache_hit_count
            ),
            knowledge_query_cache_misses=_counter(
                solver.knowledge_query_cache_miss_count
            ),
            knowledge_query_cache_fallbacks=_counter(
                solver.knowledge_query_cache_fallback_count
            ),
            cardinality_passes_avoided=_counter(
                solver.cardinality_pass_avoided_count
            ),
            cardinality_propagation_passes=_counter(
                solver.cardinality_propagation_pass_count
            ),
            matching_requests=_counter(solver.matching_request_count),
            complete_matching_traversals=_counter(
                solver.complete_matching_traversal_count
            ),
            exact_matching_reused_results=_counter(
                solver.exact_matching_reused_result_count
            ),
            supported_identity_edges=_counter(
                solver.supported_identity_edge_count
            ),
            matching_avoided_duplicate_work=_counter(
                solver.matching_avoided_duplicate_work_count
            ),
            completed_branches=_counter(solver.completed_branch_count),
            distinct_guard_reuses=_counter(solver.distinct_guard_reuse_count),
            branch_releases=_counter(solver.branch_release_count),
            peak_active_lanes=_counter(solver.peak_active_lane_count),
            transition_capacity=_counter(capacities.transition_capacity),
            card_capacity=_counter(capacities.card_capacity),
            connection_capacity=_counter(capacities.connection_capacity),
            obligation_capacity=_counter(capacities.obligation_capacity),
        )


def unavailable_work_measurements(
    *, evaluation_invocations: int
) -> HSMWorkMeasurements:
    """Return a shaped unavailable snapshot for injected implementations."""

    return _unavailable_work_measurements(_counter(evaluation_invocations))


def _unavailable_work_measurements(
    evaluation_invocations: MeasurementCounter,
) -> HSMWorkMeasurements:
    """Build one honestly unavailable work snapshot."""

    return HSMWorkMeasurements(
        evaluation_invocations=evaluation_invocations,
        compiler_rows_emitted=None,
        compiler_rows_retained=None,
        history_roots=None,
        convention_sources=None,
        mistaken_action_pass_bound=None,
        slice_roots=None,
        backwards_sliced_items=None,
        propagation_settled_queries=None,
        propagation_executed_queries=None,
        exact_queries=None,
        solver_decisions=None,
        completed_interpretations=None,
        distinct_physical_guards=None,
        witness_results=None,
        exhaustion_results=None,
        branches=None,
        impossible_children=None,
        semantic_dont_cares=None,
        residual_merges=None,
        diagnosis_merges=None,
        correctness_capacity_pressure=None,
        backpressure_events=None,
        cache_fallbacks=None,
        retained_diagnoses=None,
        mistaken_actions=None,
        cache_hits=None,
        cache_misses=None,
        knowledge_frame_solve_requests=None,
        knowledge_frame_cache_hits=None,
        knowledge_frame_cache_misses=None,
        knowledge_frame_cache_fallbacks=None,
        knowledge_query_cache_hits=None,
        knowledge_query_cache_misses=None,
        knowledge_query_cache_fallbacks=None,
        cardinality_passes_avoided=None,
        cardinality_propagation_passes=None,
        matching_requests=None,
        complete_matching_traversals=None,
        exact_matching_reused_results=None,
        supported_identity_edges=None,
        matching_avoided_duplicate_work=None,
        completed_branches=None,
        distinct_guard_reuses=None,
        branch_releases=None,
        peak_active_lanes=None,
        transition_capacity=None,
        card_capacity=None,
        connection_capacity=None,
        obligation_capacity=None,
    )
