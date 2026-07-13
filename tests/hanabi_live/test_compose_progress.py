from __future__ import annotations

import json
import sys

from hanabi_live import compose_progress
from hanabi_live import timing


def test_streaming_compose_progress_emits_valid_events_and_preserves_output() -> None:
    script = (
        "import json; "
        "print('compose warning', flush=True); "
        "print(json.dumps({'id': 'Image node:22-bookworm', "
        "'status': 'Working', 'text': 'Pulling'}), flush=True)"
    )
    observed: list[compose_progress.ComposeProgressEvent] = []

    completed = compose_progress.run_compose_streaming(
        [sys.executable, "-c", script],
        on_event=observed.append,
    )

    assert completed.returncode == 0
    assert completed.stderr == ""
    assert completed.stdout.splitlines() == [
        "compose warning",
        json.dumps(
            {
                "id": "Image node:22-bookworm",
                "status": "Working",
                "text": "Pulling",
            }
        ),
    ]
    assert [(event.resource_id, event.status, event.text) for event in observed] == [
        ("Image node:22-bookworm", "Working", "Pulling")
    ]
    assert observed[0].observed_ns > 0


def test_progress_recorder_records_classified_work_as_a_timing_child(
    monkeypatch,
) -> None:
    clock_values = iter(
        [
            1_000_000_000,
            1_010_000_000,
            1_010_000_000,
        ]
    )
    monkeypatch.setattr(timing.time, "perf_counter_ns", lambda: next(clock_values))
    resource_id = "Container project-willflame-roster-player-1-1"
    recorder = compose_progress.ComposeProgressSpanRecorder(
        parent_name="willflame.compose_up",
        span_name_for_working=lambda event: (
            "willflame.roster_player_1.start"
            if event.resource_id == resource_id and event.text == "Starting"
            else None
        ),
    )

    timing.enable()
    try:
        timing.record_span(
            "willflame.compose_up",
            start_ns=1_001_000_000,
            end_ns=1_008_000_000,
        )
        recorder.observe(
            compose_progress.ComposeProgressEvent(
                resource_id=resource_id,
                status="Working",
                text="Starting",
                observed_ns=1_002_000_000,
            )
        )
        recorder.observe(
            compose_progress.ComposeProgressEvent(
                resource_id=resource_id,
                status="Done",
                text="Started",
                observed_ns=1_006_000_000,
            )
        )
        timing.mark("operational_ready")
        timing.mark("process.exit")
        report = timing.render()
    finally:
        timing.disable()

    detail_row = next(
        line
        for line in report.splitlines()
        if line.startswith("willflame.roster_player_1.start")
    )
    assert detail_row.split() == [
        "willflame.roster_player_1.start",
        "0.002s",
        "0.004s",
    ]
    assert (
        "Slowest startup detail: willflame.roster_player_1.start (0.004s, 40.0%)"
        in report
    )


def test_progress_recorder_closes_active_work_when_compose_reports_error(
    monkeypatch,
) -> None:
    clock_values = iter(
        [
            1_000_000_000,
            1_010_000_000,
            1_010_000_000,
        ]
    )
    monkeypatch.setattr(timing.time, "perf_counter_ns", lambda: next(clock_values))
    resource_id = "Container project-hanabi-live-db-1"
    recorder = compose_progress.ComposeProgressSpanRecorder(
        parent_name="willflame.compose_up",
        span_name_for_working=lambda event: (
            "willflame.compose.db_wait_healthy"
            if event.resource_id == resource_id and event.text == "Waiting"
            else None
        ),
    )

    timing.enable()
    try:
        recorder.observe(
            compose_progress.ComposeProgressEvent(
                resource_id=resource_id,
                status="Working",
                text="Waiting",
                observed_ns=1_002_000_000,
            )
        )
        recorder.observe(
            compose_progress.ComposeProgressEvent(
                resource_id=resource_id,
                status="Error",
                text="dependency failed to start",
                observed_ns=1_005_000_000,
            )
        )
        timing.mark("operational_ready")
        timing.mark("process.exit")
        report = timing.render()
    finally:
        timing.disable()

    detail_row = next(
        line
        for line in report.splitlines()
        if line.startswith("willflame.compose.db_wait_healthy")
    )
    assert detail_row.split() == [
        "willflame.compose.db_wait_healthy",
        "0.002s",
        "0.003s",
    ]


def test_progress_recorder_closes_active_work_on_configured_warning(
    monkeypatch,
) -> None:
    clock_values = iter(
        [
            1_000_000_000,
            1_010_000_000,
            1_010_000_000,
        ]
    )
    monkeypatch.setattr(timing.time, "perf_counter_ns", lambda: next(clock_values))
    resource_id = "Network project_default"
    recorder = compose_progress.ComposeProgressSpanRecorder(
        parent_name="stack.compose_down",
        span_name_for_working=lambda event: (
            "stack.compose.network_remove"
            if event.resource_id == resource_id and event.text == "Removing"
            else None
        ),
        terminal_statuses={"Done", "Warning", "Error"},
    )

    timing.enable()
    try:
        recorder.observe(
            compose_progress.ComposeProgressEvent(
                resource_id=resource_id,
                status="Working",
                text="Removing",
                observed_ns=1_002_000_000,
            )
        )
        recorder.observe(
            compose_progress.ComposeProgressEvent(
                resource_id=resource_id,
                status="Warning",
                text="Resource is still in use",
                observed_ns=1_007_000_000,
            )
        )
        timing.mark("operational_ready")
        timing.mark("process.exit")
        report = timing.render()
    finally:
        timing.disable()

    detail_row = next(
        line
        for line in report.splitlines()
        if line.startswith("stack.compose.network_remove")
    )
    assert detail_row.split() == [
        "stack.compose.network_remove",
        "0.002s",
        "0.005s",
    ]
