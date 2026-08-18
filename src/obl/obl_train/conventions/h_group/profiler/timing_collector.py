"""Collect exact worker-local Selected Rollout Timing callback pairs."""

from __future__ import annotations

from dataclasses import dataclass
from threading import Lock
from time import perf_counter_ns
from typing import Callable, Protocol

import numpy as np

from .timing_failure import (
    SelectedRolloutTimingError,
    TimingDiagnostic,
    TimingFailureCode,
)


def _callback_failure(
    code: TimingFailureCode,
    message: str,
    turn: int | None,
    *,
    expected: object,
    observed: object,
) -> SelectedRolloutTimingError:
    """Build one bounded worker-local callback protocol failure."""

    return SelectedRolloutTimingError(
        code,
        message,
        diagnostic=TimingDiagnostic.from_facts(
            timed_turn=turn if type(turn) is int and turn >= 0 else None,
            fact=(
                "callback protocol"
                if code is TimingFailureCode.CALLBACK_PROTOCOL
                else "callback active mask"
            ),
            expected=expected,
            observed=observed,
        ),
    )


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
                raise _callback_failure(
                    TimingFailureCode.CALLBACK_PROTOCOL,
                    "Timed Turn start is not zero-based and contiguous.",
                    turn,
                    expected=len(self._measurements),
                    observed=turn,
                )
            if self._open is not None:
                raise _callback_failure(
                    TimingFailureCode.CALLBACK_PROTOCOL,
                    "Timed Turn start overlaps an open callback pair.",
                    turn,
                    expected="no open Timed Turn",
                    observed=self._open[0],
                )
            if len(self._measurements) >= self._capacity:
                raise _callback_failure(
                    TimingFailureCode.CALLBACK_PROTOCOL,
                    "Timed Turn collector capacity was exceeded.",
                    turn,
                    expected=self._capacity,
                    observed=len(self._measurements) + 1,
                )
            if mask.ndim != 1 or mask.dtype != np.bool_ or not bool(mask.any()):
                raise _callback_failure(
                    TimingFailureCode.CALLBACK_MASK,
                    "Timed Turn active mask must contain active lanes.",
                    turn,
                    expected="one-dimensional Boolean mask with active lanes",
                    observed={
                        "shape": mask.shape,
                        "dtype": str(mask.dtype),
                        "active": bool(mask.any()),
                    },
                )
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
                raise _callback_failure(
                    TimingFailureCode.CALLBACK_PROTOCOL,
                    "Timed Turn stop does not match an open start.",
                    turn,
                    expected=None if self._open is None else self._open[0],
                    observed=turn,
                )
            open_turn, started, active_lanes = self._open
            if stopped < started:
                raise _callback_failure(
                    TimingFailureCode.CALLBACK_PROTOCOL,
                    "Timed Turn stop precedes its start timestamp.",
                    turn,
                    expected={"minimum_stop_ns": started},
                    observed={"stop_ns": stopped},
                )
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
                raise _callback_failure(
                    TimingFailureCode.CALLBACK_PROTOCOL,
                    "Timed Turn collector has an unmatched start.",
                    self._open[0],
                    expected="matching stop callback",
                    observed="open start callback",
                )
            return tuple(self._measurements)
