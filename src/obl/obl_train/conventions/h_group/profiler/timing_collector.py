"""Collect exact worker-local Selected Rollout Timing callback pairs."""

from __future__ import annotations

from dataclasses import dataclass
from threading import Lock
from time import perf_counter_ns
from typing import Callable, Protocol

import numpy as np


@dataclass(frozen=True)
class TimedTurnMeasurement:
    """One host-observed concurrent selected-action HSM makespan."""

    turn: int
    duration_ns: int
    active_lanes: tuple[int, ...]


class TimedTurnEventSink(Protocol):
    """Receive transport copies outside authoritative callback timing."""

    def timed_turn_start(self, turn: int) -> None:
        """Publish a Timed Turn before its authoritative start timestamp."""

    def timed_turn_complete(self, turn: int, duration_ns: int) -> None:
        """Publish a Timed Turn after its authoritative stop timestamp."""


class TimedTurnCollector:
    """Own the bounded, paired callback timeline for one profiler run."""

    def __init__(
        self,
        *,
        capacity: int,
        clock_ns: Callable[[], int] = perf_counter_ns,
        event_sink: TimedTurnEventSink | None = None,
    ) -> None:
        """Initialize an empty fixed-capacity collector."""

        if type(capacity) is not int or capacity < 1:
            raise ValueError("Timed Turn collector capacity must be positive.")
        self._capacity = capacity
        self._clock_ns = clock_ns
        self._event_sink = event_sink
        self._lock = Lock()
        self._measurements: list[TimedTurnMeasurement] = []
        self._open: tuple[int, int, tuple[int, ...]] | None = None

    def start(self, turn: int, active_mask: np.ndarray) -> None:
        """Open the next contiguous Timed Turn at the authoritative timestamp."""

        mask = np.asarray(active_mask)
        with self._lock:
            if type(turn) is not int or turn != len(self._measurements):
                raise ValueError("Timed Turn start is not zero-based and contiguous.")
            if self._open is not None:
                raise ValueError("Timed Turn start overlaps an open callback pair.")
            if len(self._measurements) >= self._capacity:
                raise ValueError("Timed Turn collector capacity was exceeded.")
            if mask.ndim != 1 or mask.dtype != np.bool_ or not bool(mask.any()):
                raise ValueError("Timed Turn active mask must contain active lanes.")
            active_lanes = tuple(int(index) for index in np.flatnonzero(mask))
            if self._event_sink is not None:
                self._event_sink.timed_turn_start(turn)
            self._open = (turn, int(self._clock_ns()), active_lanes)

    def start_callback(
        self,
        turn: np.ndarray,
        action: np.ndarray,
        active_mask: np.ndarray,
    ) -> np.ndarray:
        """Record an ordered device start event and pass its action through."""

        self.start(int(np.asarray(turn)), np.asarray(active_mask))
        return np.asarray(action)

    def stop(self, turn: int) -> None:
        """Close the matching Timed Turn and retain its exact integer duration."""

        stopped = int(self._clock_ns())
        with self._lock:
            if self._open is None or type(turn) is not int or turn != self._open[0]:
                raise ValueError("Timed Turn stop does not match an open start.")
            open_turn, started, active_lanes = self._open
            if stopped < started:
                raise ValueError("Timed Turn stop precedes its start timestamp.")
            duration_ns = stopped - started
            self._measurements.append(
                TimedTurnMeasurement(open_turn, duration_ns, active_lanes)
            )
            self._open = None
            if self._event_sink is not None:
                self._event_sink.timed_turn_complete(open_turn, duration_ns)

    def stop_callback(
        self,
        turn: np.ndarray,
        action: np.ndarray,
        follows: np.ndarray,
        violates: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Record an ordered device stop event and pass timed values through."""

        self.stop(int(np.asarray(turn)))
        return np.asarray(action), np.asarray(follows), np.asarray(violates)

    def snapshot(self) -> tuple[TimedTurnMeasurement, ...]:
        """Return the complete closed timeline or reject an unmatched start."""

        with self._lock:
            if self._open is not None:
                raise ValueError("Timed Turn collector has an unmatched start.")
            return tuple(self._measurements)
