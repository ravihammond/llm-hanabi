from __future__ import annotations

import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Iterator


@dataclass(frozen=True)
class _SpanRecord:
    name: str
    start_ns: int
    duration_ns: int
    sequence: int
    error: BaseException | None
    parent_name: str | None


@dataclass(frozen=True)
class _MarkRecord:
    name: str
    at_ns: int
    sequence: int


@dataclass(frozen=True)
class _FailureRecord:
    phase: str
    error: BaseException


_LOCK = threading.RLock()
_ENABLED = False
_GENERATION = 0
_ORIGIN_NS = 0
_INITIAL_STATE = "prepared-cold"
_SEQUENCE = 0
_SPANS: list[_SpanRecord] = []
_MARKS: list[_MarkRecord] = []
_FAILURE: _FailureRecord | None = None


def enable(*, initial_state: str = "prepared-cold") -> None:
    """Enable lifecycle timing and begin a fresh recording."""

    global _ENABLED, _GENERATION, _ORIGIN_NS, _INITIAL_STATE, _SEQUENCE, _FAILURE
    with _LOCK:
        _GENERATION += 1
        _ORIGIN_NS = time.perf_counter_ns()
        _INITIAL_STATE = initial_state
        _SEQUENCE = 0
        _SPANS.clear()
        _MARKS.clear()
        _FAILURE = None
        _ENABLED = True


def disable() -> None:
    """Disable lifecycle timing."""

    global _ENABLED, _GENERATION
    with _LOCK:
        _ENABLED = False
        _GENERATION += 1


def fail(phase: str, error: BaseException) -> None:
    """Record a failure not already attributed to a semantic span."""

    with _LOCK:
        if _ENABLED:
            matching_span = next(
                (
                    record
                    for record in reversed(_SPANS)
                    if record.error is not None
                    and _exception_chain_contains(error, record.error)
                ),
                None,
            )
            _record_failure(
                matching_span.name if matching_span is not None else phase,
                error,
            )


def has_failed() -> bool:
    """Return whether the active lifecycle recording contains a failure."""

    with _LOCK:
        return _ENABLED and _FAILURE is not None


@contextmanager
def span(name: str) -> Iterator[None]:
    """Record one named semantic phase while lifecycle timing is enabled."""

    with _LOCK:
        enabled = _ENABLED
        generation = _GENERATION
    if not enabled:
        yield
        return

    started_ns = time.perf_counter_ns()
    failure: BaseException | None = None
    try:
        yield
    except BaseException as exc:
        failure = exc
        raise
    finally:
        finished_ns = time.perf_counter_ns()
        with _LOCK:
            if _ENABLED and _GENERATION == generation:
                _SPANS.append(
                    _SpanRecord(
                        name=name,
                        start_ns=started_ns,
                        duration_ns=finished_ns - started_ns,
                        sequence=_next_sequence(),
                        error=failure,
                        parent_name=None,
                    )
                )


def mark(name: str) -> None:
    """Record one named lifecycle milestone while timing is enabled."""

    with _LOCK:
        if not _ENABLED:
            return
        _MARKS.append(
            _MarkRecord(
                name=name,
                at_ns=time.perf_counter_ns(),
                sequence=_next_sequence(),
            )
        )


def record_span(
    name: str,
    *,
    start_ns: int,
    end_ns: int,
    parent_name: str | None = None,
) -> None:
    """Record a semantic span bounded by an external event stream."""

    with _LOCK:
        if not _ENABLED:
            return
        _SPANS.append(
            _SpanRecord(
                name=name,
                start_ns=start_ns,
                duration_ns=max(0, end_ns - start_ns),
                sequence=_next_sequence(),
                error=None,
                parent_name=parent_name,
            )
        )


def render() -> str:
    """Render the current lifecycle recording as one terminal report."""

    with _LOCK:
        if not _ENABLED:
            return ""
        origin_ns = _ORIGIN_NS
        initial_state = _INITIAL_STATE
        spans = sorted(_SPANS, key=lambda item: (item.start_ns, item.sequence))
        marks = list(_MARKS)
        failure = _FAILURE

    ready_ns = _mark_time(marks, "operational_ready")
    willflame_compose_started_ns = _mark_time(marks, "willflame.compose_started")
    process_exit_ns = _mark_time(marks, "process.exit")
    exit_ns = process_exit_ns
    if exit_ns is None:
        exit_ns = max(
            [origin_ns, *(record.start_ns + record.duration_ns for record in spans)]
        )
    reached_operational_ready = ready_ns is not None
    if ready_ns is None:
        shutdown_starts = [
            record.start_ns for record in spans if record.name.startswith("shutdown.")
        ]
        ready_ns = min(shutdown_starts, default=exit_ns)

    startup_spans = [record for record in spans if record.start_ns < ready_ns]
    teardown_spans = [record for record in spans if record.start_ns >= ready_ns]
    display_marks = [record for record in marks if record.name != "operational_ready"]
    startup_marks = [record for record in display_marks if record.at_ns < ready_ns]
    teardown_marks = [record for record in display_marks if record.at_ns >= ready_ns]
    startup_rows = _format_phase_rows(startup_spans, startup_marks, origin_ns)
    teardown_rows = _format_phase_rows(teardown_spans, teardown_marks, origin_ns)
    startup_seconds = _seconds(ready_ns - origin_ns)
    teardown_seconds = _seconds(exit_ns - ready_ns)
    total_seconds = _seconds(exit_ns - origin_ns)

    lines = [
        "HANABI LIVE LIFECYCLE TIMING",
        f"Result: {'FAILED' if failure is not None else 'OK'}",
    ]
    if failure is not None:
        lines.extend(
            [
                f"Failure phase: {failure.phase}",
                f"Error: {_single_line_error(failure.error)}",
            ]
        )
    lines.extend(
        [
            f"Initial state: {initial_state}",
            "",
            _table_header("STARTUP"),
            *startup_rows,
            "",
            _readiness_line(
                reached_operational_ready=reached_operational_ready,
                startup_seconds=startup_seconds,
                willflame_compose_started=(willflame_compose_started_ns is not None),
            ),
            "",
            _table_header("TEARDOWN"),
            *teardown_rows,
            "",
            _format_total("Startup", startup_seconds),
            _format_total("Teardown", teardown_seconds),
            _format_total("Total", total_seconds),
        ]
    )
    startup_details = [span for span in startup_spans if span.parent_name]
    teardown_phases = [
        span
        for span in teardown_spans
        if span.parent_name is None and span.name.startswith("shutdown.")
    ]
    teardown_details = [span for span in teardown_spans if span.parent_name]
    summaries = [
        summary
        for summary in (
            _slowest_span_summary(
                "startup phase",
                spans=startup_spans,
                total_seconds=startup_seconds,
            ),
            _slowest_span_summary(
                "startup detail",
                spans=startup_details,
                total_seconds=startup_seconds,
            ),
            _slowest_span_summary(
                "teardown phase",
                spans=teardown_phases,
                total_seconds=teardown_seconds,
            ),
            _slowest_span_summary(
                "teardown detail",
                spans=teardown_details,
                total_seconds=teardown_seconds,
            ),
        )
        if summary is not None
    ]
    if summaries:
        lines.extend(["", *summaries])
    return "\n".join(lines)


def _next_sequence() -> int:
    global _SEQUENCE
    sequence = _SEQUENCE
    _SEQUENCE += 1
    return sequence


def _record_failure(phase: str, error: BaseException) -> None:
    global _FAILURE
    if _FAILURE is None:
        _FAILURE = _FailureRecord(phase=phase, error=error)


def _mark_time(marks: list[_MarkRecord], name: str) -> int | None:
    return next((record.at_ns for record in marks if record.name == name), None)


def _seconds(nanoseconds: int) -> float:
    return nanoseconds / 1_000_000_000


def _slowest_span_summary(
    label: str,
    *,
    spans: list[_SpanRecord],
    total_seconds: float,
) -> str | None:
    """Format the slowest span in one lifecycle report category."""

    if not spans:
        return None
    slowest = max(spans, key=lambda item: item.duration_ns)
    duration_seconds = _seconds(slowest.duration_ns)
    percentage = (
        0.0 if total_seconds == 0 else duration_seconds / total_seconds * 100
    )
    return (
        f"Slowest {label}: {slowest.name} "
        f"({duration_seconds:.3f}s, {percentage:.1f}%)"
    )


def _table_header(label: str) -> str:
    return f"{label:<37}{'Start':<10}Duration"


def _format_span(record: _SpanRecord, origin_ns: int) -> str:
    start_seconds = _seconds(record.start_ns - origin_ns)
    duration_seconds = _seconds(record.duration_ns)
    name_column = _name_column(record.name)
    return f"{name_column}{start_seconds:.3f}s{duration_seconds:>11.3f}s"


def _format_mark(record: _MarkRecord, origin_ns: int) -> str:
    start_seconds = _seconds(record.at_ns - origin_ns)
    name_column = _name_column(record.name)
    return f"{name_column}{start_seconds:.3f}s{0.0:>11.3f}s"


def _name_column(name: str) -> str:
    if len(name) >= 37:
        return f"{name} "
    return f"{name:<37}"


def _format_phase_rows(
    spans: list[_SpanRecord], marks: list[_MarkRecord], origin_ns: int
) -> list[str]:
    rows = [
        (record.start_ns, record.sequence, record.name, _format_span(record, origin_ns))
        for record in spans
    ]
    rows.extend(
        (record.at_ns, record.sequence, record.name, _format_mark(record, origin_ns))
        for record in marks
    )

    rendered: list[str] = []
    for _, _, name, row in sorted(rows):
        if name == "process.exit" and rendered:
            rendered.append("")
        rendered.append(row)
    return rendered


def _format_total(label: str, seconds: float) -> str:
    return f"{label:<37}{seconds:.3f}s"


def _readiness_line(
    *,
    reached_operational_ready: bool,
    startup_seconds: float,
    willflame_compose_started: bool,
) -> str:
    if reached_operational_ready:
        value = f"{startup_seconds:.3f}s"
    elif willflame_compose_started:
        value = "NOT OBSERVABLE"
    else:
        value = "NOT REACHED"
    return f"{'OPERATIONALLY READY':<49}{value}"


def _single_line_error(error: BaseException) -> str:
    return " ".join(str(error).split()) or type(error).__name__


def _exception_chain_contains(
    outer_error: BaseException, candidate: BaseException
) -> bool:
    pending = [outer_error]
    seen: set[int] = set()
    while pending:
        error = pending.pop()
        if error is candidate:
            return True
        error_id = id(error)
        if error_id in seen:
            continue
        seen.add(error_id)
        if error.__cause__ is not None:
            pending.append(error.__cause__)
        if error.__context__ is not None:
            pending.append(error.__context__)
    return False
