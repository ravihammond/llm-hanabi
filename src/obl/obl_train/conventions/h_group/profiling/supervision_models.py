"""Define bounded supervision state, evidence, and stream capture records."""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from typing import Any, BinaryIO

import psutil

from .protocol import ProfileWorkerFailureKind, ProfileWorkerPhase

DEFAULT_TIMEOUT_SECONDS = 120.0
DEFAULT_HEARTBEAT_INTERVAL_SECONDS = 5.0
DEFAULT_SAMPLE_INTERVAL_SECONDS = 0.25
DEFAULT_TERMINATION_GRACE_SECONDS = 2.0
DEFAULT_STREAM_CAPTURE_LIMIT_BYTES = 256 * 1024
_SUPERVISOR_EVENT_POLL_INTERVAL_SECONDS = 0.01
_OWNERSHIP_TOKEN_ENV = "HSM_PROFILER_OWNERSHIP_TOKEN"


_PHASE_DISPLAY_NAMES = {
    ProfileWorkerPhase.STARTUP: "Starting the game",
    ProfileWorkerPhase.PREPARATION: "Preparing the game state",
    ProfileWorkerPhase.LOWERING: "Preparing executable game logic",
    ProfileWorkerPhase.COMPILATION: "Compiling the game logic",
    ProfileWorkerPhase.BOUNDARY_ADVANCEMENT: "Replaying earlier actions",
    ProfileWorkerPhase.TARGET_DISPATCH: "Starting inspection",
    ProfileWorkerPhase.TARGET_SYNCHRONIZATION: "Inspecting boundary",
    ProfileWorkerPhase.REPORT_MATERIALIZATION: "Building the explanation",
}


def phase_display_name(value: str | ProfileWorkerPhase) -> str:
    """Translate a lifecycle coordinate into its reader-facing step name."""

    try:
        phase = (
            value
            if isinstance(value, ProfileWorkerPhase)
            else ProfileWorkerPhase(value)
        )
    except ValueError:
        return "an unrecognized calculation step"
    return _PHASE_DISPLAY_NAMES[phase]


_PROFILE_TIMING_KEYS = (
    "initialization",
    "startup",
    "preparation",
    "lowering",
    "compilation",
    "boundary_advancement",
    "target_dispatch",
    "target_synchronization",
    "replay",
    "catalogue_dispatch",
    "catalogue_synchronization",
    "host_projection",
    "rendering",
    "materialization",
)
HSM_SEARCH_COUNTER_KEYS = (
    "exact_solver_invocations",
    "decision_choice_attempts",
    "semantic_cells_verified",
)


@dataclass(frozen=True)
class ProfilePhaseObservation:
    """Parent-observed resource measurements for one worker phase.

    Attributes:
        phase: Stable host-observable unified-run lifecycle phase.
        elapsed_seconds: Accumulated duration across every segment of the phase.
        peak_memory_bytes: Highest sampled summed process-tree RSS.
        peak_process_count: Highest sampled process-tree size.
        sample_count: Number of resource samples attributed to the phase.
    """

    phase: ProfileWorkerPhase
    elapsed_seconds: float
    peak_memory_bytes: int
    peak_process_count: int
    sample_count: int


@dataclass(frozen=True)
class ProfileSupervisorEvidence:
    """Bounded parent-owned operational measurements for one run.

    Attributes:
        maximum_sample_lateness_seconds: Greatest delay between a configured
            monotonic sampling deadline and the sample taken for that deadline.
        supervisor_cpu_seconds: CPU time consumed by the parent supervisor.
        cleanup_elapsed_seconds: Wall time spent terminating and reaping the
            owned process tree after the supervision loop.
        stream_capture_limit_bytes: Maximum retained prefix size for each worker
            output stream.
        captured_stdout_bytes: Raw bytes retained from the worker stdout prefix.
        captured_stderr_bytes: Raw bytes retained from the worker stderr prefix.
    """

    maximum_sample_lateness_seconds: float = 0.0
    supervisor_cpu_seconds: float = 0.0
    cleanup_elapsed_seconds: float = 0.0
    stream_capture_limit_bytes: int = DEFAULT_STREAM_CAPTURE_LIMIT_BYTES
    captured_stdout_bytes: int = 0
    captured_stderr_bytes: int = 0


@dataclass(frozen=True)
class SupervisedProfileRun:
    """Terminal state returned to the parent profiler command.

    Attributes:
        success: Whether the worker published a complete successful report.
        report: Privacy-safe terminal report selected by the parent.
        phases: Ordered outer worker phases observed over the protocol.
        worker_exit_code: Reaped worker process exit status.
        failure_kind: Typed failure category, or ``None`` on success.
        worker_stdout: Captured worker standard output, never published directly.
        worker_stderr: Captured worker standard error, never published directly.
        elapsed_seconds: Whole-command elapsed time observed by the parent.
        peak_memory_bytes: Highest sampled summed process-tree RSS.
        peak_process_count: Peak number of processes in the worker tree.
        phase_observations: Resource observations ordered by stable phase enum.
        timings: Worker phase timings used to enrich the report envelope.
        hsm_search_counters: Compact counters used by live supervision.
        structured_result: Versioned command-owned report envelope.
        evidence: Bounded parent-owned operational measurements.
    """

    success: bool
    report: str
    phases: tuple[ProfileWorkerPhase, ...]
    worker_exit_code: int
    failure_kind: ProfileWorkerFailureKind | None = None
    worker_stdout: str = ""
    worker_stderr: str = ""
    elapsed_seconds: float = 0.0
    peak_memory_bytes: int = 0
    peak_process_count: int = 0
    phase_observations: tuple[ProfilePhaseObservation, ...] = ()
    timings: dict[str, float | None] = field(default_factory=dict)
    hsm_search_counters: dict[str, int] = field(default_factory=dict)
    structured_result: dict[str, Any] = field(default_factory=dict)
    evidence: ProfileSupervisorEvidence = field(
        default_factory=ProfileSupervisorEvidence
    )


@dataclass
class ProtocolState:
    """Mutable parent-side reduction of one bounded worker message stream.

    The protocol reader is the sole writer. Supervision and report construction
    may inspect the accumulated lifecycle phases and exactly one terminal
    outcome, but semantic execution never consumes this transport state.

    Attributes:
        phases: Validated worker phases in arrival order.
        report: Complete terminal human report, or ``None`` before termination.
        failure_kind: Typed worker failure, or ``None`` for success/in progress.
        terminal_received: Whether a terminal success or failure frame arrived.
        timings: Validated worker timings from the terminal frame.
        hsm_search_counters: Bounded progress counters from the latest frame.
        structured_result: Complete versioned terminal report envelope.
    """

    phases: list[ProfileWorkerPhase] = field(default_factory=list)
    report: str | None = None
    failure_kind: ProfileWorkerFailureKind | None = None
    terminal_received: bool = False
    timings: dict[str, float | None] = field(default_factory=dict)
    hsm_search_counters: dict[str, int] = field(default_factory=dict)
    structured_result: dict[str, Any] = field(default_factory=dict)


def active_phase(state: ProtocolState) -> str:
    """Render the active host-observable worker phase."""

    phase = state.phases[-1] if state.phases else ProfileWorkerPhase.STARTUP
    return phase.value


def resource_phase(state: ProtocolState) -> ProfileWorkerPhase:
    """Return the current host-observable resource phase."""

    return state.phases[-1] if state.phases else ProfileWorkerPhase.STARTUP


@dataclass(frozen=True)
class TreeSample:
    """One parent-observed snapshot of the owned worker process tree.

    Attributes:
        rss_bytes: Summed resident bytes across the discovered process tree.
        process_count: Number of live processes represented by the sample.
        processes: Concrete processes retained for later ownership cleanup.
    """

    rss_bytes: int
    process_count: int
    processes: tuple[psutil.Process, ...]


@dataclass(frozen=True)
class ProcessCleanup:
    """The typed outcome and display evidence from owned-process cleanup.

    Attributes:
        succeeded: Owned succeeded value; array axes, padding, and validity align with this record's documented fixed-shape contract.
        actions: Owned actions value; array axes, padding, and validity align with this record's documented fixed-shape contract.
    """

    succeeded: bool
    actions: tuple[str, ...]


@dataclass
class BoundedStreamCapture:
    """Drain one worker stream while retaining only a fixed byte prefix.

    Attributes:
        limit_bytes: Owned limit bytes value; array axes, padding, and validity align with this record's documented fixed-shape contract.
        retained: Owned retained value; array axes, padding, and validity align with this record's documented fixed-shape contract.
        total_bytes: Owned total bytes value; array axes, padding, and validity align with this record's documented fixed-shape contract.
        exceeded: Owned exceeded value; array axes, padding, and validity align with this record's documented fixed-shape contract.
    """

    limit_bytes: int = DEFAULT_STREAM_CAPTURE_LIMIT_BYTES
    retained: bytearray = field(default_factory=bytearray)
    total_bytes: int = 0
    exceeded: threading.Event = field(default_factory=threading.Event)

    def append(self, chunk: bytes) -> None:
        """Count all bytes and retain at most the configured prefix."""

        self.total_bytes += len(chunk)
        remaining = self.limit_bytes - len(self.retained)
        if remaining > 0:
            self.retained.extend(chunk[:remaining])
        if self.total_bytes > self.limit_bytes:
            self.exceeded.set()

    def text(self) -> str:
        """Decode the bounded diagnostic prefix without raising."""

        return self.retained.decode("utf-8", errors="replace")


def drain_worker_stream(
    stream: BinaryIO,
    capture: BoundedStreamCapture,
) -> None:
    """Continuously drain a worker pipe into one bounded capture."""

    try:
        while chunk := stream.read(64 * 1024):
            capture.append(chunk)
    except OSError:
        pass


@dataclass
class PhaseObservation:
    """Mutable accumulator for possibly repeated resource-phase segments.

    Attributes:
        started_elapsed_seconds: Start of the currently active segment.
        completed_elapsed_seconds: Sum of all finished phase segments.
        samples: Number of attributed process-tree samples.
        last_elapsed_seconds: Whole-command time of the latest sample.
        peak_memory_bytes: Highest attributed summed process-tree RSS.
        peak_process_count: Highest attributed process-tree size.
    """

    started_elapsed_seconds: float | None = None
    completed_elapsed_seconds: float = 0.0
    samples: int = 0
    last_elapsed_seconds: float = 0.0
    peak_memory_bytes: int = 0
    peak_process_count: int = 0

    def start(self, elapsed_seconds: float) -> None:
        """Record the first parent-observed instant for this phase."""

        if self.started_elapsed_seconds is None:
            self.started_elapsed_seconds = elapsed_seconds

    def finish(self, elapsed_seconds: float) -> None:
        """Record the terminal parent-observed instant for this phase."""

        if self.started_elapsed_seconds is None:
            return
        self.completed_elapsed_seconds += max(
            0.0,
            elapsed_seconds - self.started_elapsed_seconds,
        )
        self.started_elapsed_seconds = None

    def record(self, *, elapsed_seconds: float, sample: TreeSample) -> None:
        """Retain bounded, privacy-safe resource data for one active phase."""

        self.samples += 1
        self.start(elapsed_seconds)
        self.last_elapsed_seconds = elapsed_seconds
        self.peak_memory_bytes = max(self.peak_memory_bytes, sample.rss_bytes)
        self.peak_process_count = max(
            self.peak_process_count,
            sample.process_count,
        )

    def elapsed_seconds(self) -> float:
        """Return the accumulated parent-observed duration."""

        active_elapsed = (
            0.0
            if self.started_elapsed_seconds is None
            else max(
                0.0,
                self.last_elapsed_seconds - self.started_elapsed_seconds,
            )
        )
        return self.completed_elapsed_seconds + active_elapsed


def public_phase_observations(
    observations: dict[ProfileWorkerPhase, PhaseObservation],
) -> tuple[ProfilePhaseObservation, ...]:
    """Materialize stable worker-phase observations for the terminal report."""

    return tuple(
        ProfilePhaseObservation(
            phase=phase,
            elapsed_seconds=observation.elapsed_seconds(),
            peak_memory_bytes=observation.peak_memory_bytes,
            peak_process_count=observation.peak_process_count,
            sample_count=observation.samples,
        )
        for phase in ProfileWorkerPhase
        if (observation := observations.get(phase)) is not None
    )


class ProtocolError(ValueError):
    """A worker message violated the profiler protocol."""
