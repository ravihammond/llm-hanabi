"""Own process-tree resource observations and operational evidence."""

from __future__ import annotations

from dataclasses import dataclass

import psutil

from .protocol import ProfileWorkerPhase

DEFAULT_STREAM_CAPTURE_LIMIT_BYTES = 256 * 1024
SUPERVISOR_EVENT_POLL_INTERVAL_SECONDS = 0.01
OWNERSHIP_TOKEN_ENV = "HSM_PROFILER_OWNERSHIP_TOKEN"


@dataclass(frozen=True)
class ProfilePhaseObservation:
    """Parent-observed timing and process-tree resources for one phase."""

    phase: ProfileWorkerPhase
    elapsed_seconds: float
    peak_memory_bytes: int
    peak_process_count: int
    sample_count: int


@dataclass(frozen=True)
class ProfileSupervisorEvidence:
    """Bounded parent-owned operational measurements for one run."""

    maximum_sample_lateness_seconds: float = 0.0
    supervisor_cpu_seconds: float = 0.0
    cleanup_elapsed_seconds: float = 0.0
    stream_capture_limit_bytes: int = DEFAULT_STREAM_CAPTURE_LIMIT_BYTES
    captured_stdout_bytes: int = 0
    captured_stderr_bytes: int = 0


@dataclass(frozen=True)
class TreeSample:
    """One race-safe sample of the worker and all visible descendants."""

    rss_bytes: int
    process_count: int
    processes: tuple[psutil.Process, ...]


@dataclass(frozen=True)
class ProcessCleanup:
    """Termination and reaping truth for the owned process tree."""

    succeeded: bool
    actions: tuple[str, ...]


@dataclass
class PhaseObservation:
    """Bounded accumulator for repeated samples in one process phase."""

    started_elapsed_seconds: float | None = None
    completed_elapsed_seconds: float = 0.0
    samples: int = 0
    last_elapsed_seconds: float = 0.0
    peak_memory_bytes: int = 0
    peak_process_count: int = 0

    def start(self, elapsed_seconds: float) -> None:
        if self.started_elapsed_seconds is None:
            self.started_elapsed_seconds = elapsed_seconds

    def finish(self, elapsed_seconds: float) -> None:
        if self.started_elapsed_seconds is None:
            return
        self.completed_elapsed_seconds += max(
            0.0, elapsed_seconds - self.started_elapsed_seconds
        )
        self.started_elapsed_seconds = None

    def record(self, *, elapsed_seconds: float, sample: TreeSample) -> None:
        self.samples += 1
        self.start(elapsed_seconds)
        self.last_elapsed_seconds = elapsed_seconds
        self.peak_memory_bytes = max(self.peak_memory_bytes, sample.rss_bytes)
        self.peak_process_count = max(self.peak_process_count, sample.process_count)

    def elapsed_seconds(self) -> float:
        active = (
            0.0
            if self.started_elapsed_seconds is None
            else max(0.0, self.last_elapsed_seconds - self.started_elapsed_seconds)
        )
        return self.completed_elapsed_seconds + active


def process_tree_sample(worker_pid: int) -> TreeSample:
    """Measure summed RSS for the worker and every visible descendant."""

    try:
        root = psutil.Process(worker_pid)
        candidates = (root, *root.children(recursive=True))
    except psutil.Error:
        return TreeSample(rss_bytes=0, process_count=0, processes=())
    processes: list[psutil.Process] = []
    rss_bytes = 0
    seen: set[int] = set()
    for process in candidates:
        if process.pid in seen:
            continue
        try:
            rss_bytes += process.memory_info().rss
        except psutil.Error:
            continue
        seen.add(process.pid)
        processes.append(process)
    return TreeSample(rss_bytes, len(processes), tuple(processes))


def public_phase_observations(
    observations: dict[ProfileWorkerPhase, PhaseObservation],
) -> tuple[ProfilePhaseObservation, ...]:
    """Freeze resource observations in stable lifecycle order."""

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
