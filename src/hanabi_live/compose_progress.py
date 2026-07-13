from __future__ import annotations

import json
import subprocess
import time
from collections.abc import Collection
from dataclasses import dataclass
from typing import Callable, Protocol

from hanabi_live import timing


@dataclass(frozen=True)
class ComposeProgressEvent:
    """One Docker Compose JSON progress event observed from the live stream."""

    resource_id: str
    status: str
    text: str
    observed_ns: int


class ComposeRunner(Protocol):
    """Run Docker Compose while emitting its progress events."""

    def __call__(
        self,
        command: list[str],
        *,
        on_event: Callable[[ComposeProgressEvent], None],
    ) -> subprocess.CompletedProcess: ...


SpanNameForWorking = Callable[[ComposeProgressEvent], str | None]


@dataclass(frozen=True)
class _ObservedComposeSpan:
    name: str
    start_ns: int


class ComposeProgressSpanRecorder:
    """Record caller-classified Compose work as external timing spans."""

    def __init__(
        self,
        *,
        parent_name: str,
        span_name_for_working: SpanNameForWorking,
        terminal_statuses: Collection[str] = frozenset({"Done", "Error"}),
    ) -> None:
        self._parent_name = parent_name
        self._span_name_for_working = span_name_for_working
        self._terminal_statuses = frozenset(terminal_statuses)
        self._open_spans: dict[str, _ObservedComposeSpan] = {}

    def observe(self, event: ComposeProgressEvent) -> None:
        """Observe one progress event and record completed supported work."""

        if event.status == "Working":
            span_name = self._span_name_for_working(event)
            if span_name is not None:
                self._open_spans[event.resource_id] = _ObservedComposeSpan(
                    name=span_name,
                    start_ns=event.observed_ns,
                )
            return

        if event.status not in self._terminal_statuses:
            return
        observed = self._open_spans.pop(event.resource_id, None)
        if observed is None:
            return
        timing.record_span(
            observed.name,
            start_ns=observed.start_ns,
            end_ns=event.observed_ns,
            parent_name=self._parent_name,
        )


def is_compose_service_container(resource_id: str, service_name: str) -> bool:
    """Match an indexed Compose container to its service."""

    prefix = "Container "
    if not resource_id.startswith(prefix):
        return False
    container_name = resource_id.removeprefix(prefix)
    name_without_index, separator, index = container_name.rpartition("-")
    return (
        bool(separator)
        and index.isdigit()
        and name_without_index.endswith(f"-{service_name}")
    )


def run_compose_streaming(
    command: list[str],
    *,
    on_event: Callable[[ComposeProgressEvent], None],
) -> subprocess.CompletedProcess:
    """Run Compose while delivering JSON progress events as they arrive."""

    process = subprocess.Popen(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    if process.stdout is None:
        raise RuntimeError("Docker Compose progress stream is unavailable.")

    output_lines: list[str] = []
    for line in process.stdout:
        observed_ns = time.perf_counter_ns()
        output_lines.append(line)
        try:
            payload = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(payload, dict):
            continue
        resource_id = payload.get("id")
        status = payload.get("status")
        text = payload.get("text")
        required_values = (resource_id, status, text)
        if not all(isinstance(value, str) for value in required_values):
            continue
        on_event(
            ComposeProgressEvent(
                resource_id=resource_id,
                status=status,
                text=text,
                observed_ns=observed_ns,
            )
        )

    return subprocess.CompletedProcess(
        command,
        process.wait(),
        stdout="".join(output_lines),
        stderr="",
    )
