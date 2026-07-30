"""Bounded offline attribution for selected-action HSM named regions."""

from __future__ import annotations

import gzip
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

from .pipeline import HSMNamedRegion, PROFILE_CATALOGUE_HSM_SCOPE

HSM_PROFILE_REGION_ORDER = tuple(HSMNamedRegion)
MAX_TRACE_DOCUMENT_BYTES = 8 * 1024**2


@dataclass(frozen=True)
class HSMRegionMeasurement:
    """One compiled HSM region with an optional device duration.

    Host time is never substituted for unavailable device attribution.

    Attributes:
        name: Stable JAX named-scope name.
        parent: Enclosing named scope, or ``None`` for the HSM root.
        elapsed_seconds: Device interval-union duration when trace data exists.
    """

    name: str
    parent: str | None
    elapsed_seconds: float | None = None

    def __post_init__(self) -> None:
        if self.elapsed_seconds is not None and self.elapsed_seconds < 0:
            raise ValueError("region duration must be non-negative")


def unavailable_region_measurements() -> tuple[HSMRegionMeasurement, ...]:
    """Return the real region topology with honestly unavailable durations."""

    return (
        HSMRegionMeasurement(name=PROFILE_CATALOGUE_HSM_SCOPE, parent=None),
        *(
            HSMRegionMeasurement(
                name=region.value,
                parent=PROFILE_CATALOGUE_HSM_SCOPE,
            )
            for region in HSM_PROFILE_REGION_ORDER
        ),
    )


def _trace_event_text(event: dict[str, Any]) -> str:
    """Return searchable trace metadata without publishing private values."""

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


def _is_device_event(event: dict[str, Any]) -> bool:
    """Return whether trace metadata identifies compiled device execution."""

    category = str(event.get("cat", "")).lower()
    if any(marker in category for marker in ("xla", "kernel", "gpu", "tpu", "device")):
        return True
    arguments = event.get("args", {})
    return isinstance(arguments, dict) and any(
        "device" in str(key).lower() for key in arguments
    )


def _read_trace_document(path: Path) -> dict[str, Any] | None:
    """Read one trace document without exceeding the attribution memory bound."""

    try:
        if path.suffix == ".gz":
            with gzip.open(path, mode="rb") as stream:
                payload = stream.read(MAX_TRACE_DOCUMENT_BYTES + 1)
        else:
            if path.stat().st_size > MAX_TRACE_DOCUMENT_BYTES:
                return None
            payload = path.read_bytes()
    except OSError:
        return None
    if len(payload) > MAX_TRACE_DOCUMENT_BYTES:
        return None
    try:
        document = json.loads(payload)
    except (UnicodeError, json.JSONDecodeError):
        return None
    return document if isinstance(document, dict) else None


def _trace_documents(directory: Path) -> Iterator[dict[str, Any]]:
    """Yield bounded readable Chrome/Perfetto documents below a directory."""

    candidates = (
        *directory.rglob("*.json.gz"),
        *directory.rglob("*.trace.json"),
        *directory.rglob("*.json"),
    )
    for path in candidates:
        document = _read_trace_document(path)
        if document is not None:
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


def parse_profile_trace(directory: Path) -> tuple[HSMRegionMeasurement, ...]:
    """Extract named HSM interval unions from a Chrome/Perfetto trace.

    Multiple operations may carry the same named scope after XLA lowering. The
    reported value is their interval union on the device track with the
    greatest active duration. Missing backend annotations remain ``None``.
    """

    scope_names = (
        PROFILE_CATALOGUE_HSM_SCOPE,
        *(region.value for region in HSM_PROFILE_REGION_ORDER),
    )
    intervals_by_scope: dict[
        str,
        dict[tuple[Any, Any], list[tuple[float, float]]],
    ] = {scope: {} for scope in scope_names}
    for document in _trace_documents(directory):
        events = document.get("traceEvents", ())
        if not isinstance(events, list):
            continue
        for event in events:
            if not isinstance(event, dict):
                continue
            if not _is_device_event(event):
                continue
            interval = _trace_event_interval(event)
            if interval is None:
                continue
            track, started, finished = interval
            metadata = _trace_event_text(event)
            for scope in scope_names:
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
        HSMRegionMeasurement(
            name=PROFILE_CATALOGUE_HSM_SCOPE,
            parent=None,
            elapsed_seconds=durations[PROFILE_CATALOGUE_HSM_SCOPE],
        ),
        *(
            HSMRegionMeasurement(
                name=region.value,
                parent=PROFILE_CATALOGUE_HSM_SCOPE,
                elapsed_seconds=durations[region.value],
            )
            for region in HSM_PROFILE_REGION_ORDER
        ),
    )
