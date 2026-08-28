"""Selected Rollout Timing protocol and retained progress behavior."""

from __future__ import annotations

import io
import queue
import re
import sys
import threading
from pathlib import Path

import numpy as np
import pytest

from obl.obl_train.conventions.h_group.profiler.protocol import (
    SELECTED_ROLLOUT_TIMING_PHASES,
    FRAME_HEADER_BYTES,
    BoundaryCataloguePhase,
    ProfilerWorkload,
    ProtocolFrameKind,
    ProtocolWriter,
    decode_header,
    decode_payload,
    encode_frame,
)
from obl.obl_train.conventions.h_group.profiler.progress import (
    LifecycleProgress,
    ProfilerProgress,
    ProgressTermination,
    SelectedRolloutTimingProgressPlan,
    TimedTurnCompleted,
    TimedTurnStarted,
)
from obl.obl_train.conventions.h_group.profiler.timing_collector import (
    TimedTurnCollector,
)
from obl.obl_train.conventions.h_group.profiler.supervision import (
    SupervisedRun,
    supervise_profile_worker,
)
from obl.obl_train.conventions.h_group.profiler.transport import (
    ProtocolError,
    ProtocolState,
    apply_message,
    read_protocol,
)
from tests.obl.obl_train.conventions.h_group.profiler_command_test_support import (
    protocol_worker_source,
)


class _OrderedStream(io.BytesIO):
    """Record complete protocol writes and flushes as observable operations."""

    def __init__(self, operations: list[str]) -> None:
        super().__init__()
        self._operations = operations

    def write(self, value: bytes) -> int:
        self._operations.append("write")
        return super().write(value)

    def flush(self) -> None:
        self._operations.append("flush")
        super().flush()


def test_timed_turn_frames_stay_outside_authoritative_timestamps() -> None:
    """Start writes precede timing while completion writes follow the stop."""

    operations: list[str] = []
    timestamps = iter((100, 145))

    def clock_ns() -> int:
        operations.append("clock")
        return next(timestamps)

    stream = _OrderedStream(operations)
    writer = ProtocolWriter(stream)
    collector = TimedTurnCollector(
        capacity=1,
        clock_ns=clock_ns,
        event_sink=writer,
    )

    collector.start(0, np.asarray([True], dtype=np.bool_))
    collector.stop(0)

    assert operations == ["write", "flush", "clock", "clock", "write", "flush"]
    assert collector.snapshot()[0].duration_ns == 45
    stream.seek(0)
    frames = []
    for _ in range(2):
        kind, size = decode_header(stream.read(FRAME_HEADER_BYTES))
        frames.append((kind, decode_payload(stream.read(size))))
    assert frames == [
        (ProtocolFrameKind.TIMED_TURN, {"event": "start", "turn": 0}),
        (
            ProtocolFrameKind.TIMED_TURN,
            {"event": "complete", "turn": 0, "duration_ns": 45},
        ),
    ]


class _BlockingStream(io.BytesIO):
    """Hold the first frame write so concurrent writer ordering is observable."""

    def __init__(self) -> None:
        super().__init__()
        self.first_write_started = threading.Event()
        self.release_first_write = threading.Event()
        self.operations: list[str] = []

    def write(self, value: bytes) -> int:
        self.operations.append("write")
        if len(self.operations) == 1:
            self.first_write_started.set()
            assert self.release_first_write.wait(timeout=1.0)
        return super().write(value)

    def flush(self) -> None:
        self.operations.append("flush")
        super().flush()


def test_protocol_writer_serializes_encoding_write_and_flush() -> None:
    """A second producer cannot enter the stream before the first flushes."""

    stream = _BlockingStream()
    writer = ProtocolWriter(stream)
    first = threading.Thread(target=writer.timed_turn_start, args=(0,))
    second = threading.Thread(target=writer.timed_turn_complete, args=(0, 7))

    first.start()
    assert stream.first_write_started.wait(timeout=1.0)
    second.start()
    assert stream.operations == ["write"]
    stream.release_first_write.set()
    first.join(timeout=1.0)
    second.join(timeout=1.0)

    assert not first.is_alive() and not second.is_alive()
    assert stream.operations == ["write", "flush", "write", "flush"]


def _selected_state() -> ProtocolState:
    """Return empty transport state for the timing workload."""

    return ProtocolState(workload=ProfilerWorkload.SELECTED_ROLLOUT_TIMING)


def test_transport_accepts_only_contiguous_bounded_timed_turn_pairs() -> None:
    """A timing success requires exact zero-based pairs and no open Turn."""

    state = _selected_state()
    for phase in SELECTED_ROLLOUT_TIMING_PHASES:
        apply_message(ProtocolFrameKind.PHASE, {"phase": phase.value}, state)
    apply_message(
        ProtocolFrameKind.TIMED_TURN,
        {"event": "start", "turn": 0},
        state,
    )
    apply_message(
        ProtocolFrameKind.TIMED_TURN,
        {"event": "complete", "turn": 0, "duration_ns": 17},
        state,
    )
    apply_message(
        ProtocolFrameKind.TERMINAL,
        {"outcome": "success", "host_result": {}},
        state,
    )

    assert state.timed_turns == [(0, 17)]
    assert state.terminal_received is True


@pytest.mark.parametrize(
    ("messages", "match"),
    (
        (({"event": "start", "turn": True},), "non-Boolean"),
        (({"event": "start", "turn": 72},), "0 through 71"),
        (({"event": "complete", "turn": 0, "duration_ns": 1},), "open"),
        (
            (
                {"event": "start", "turn": 0},
                {"event": "start", "turn": 1},
            ),
            "open",
        ),
        (
            (
                {"event": "start", "turn": 0},
                {"event": "complete", "turn": 1, "duration_ns": 1},
            ),
            "match",
        ),
        (
            (
                {"event": "start", "turn": 0},
                {"event": "complete", "turn": 0, "duration_ns": False},
            ),
            "non-Boolean",
        ),
        (
            (
                {"event": "start", "turn": 0},
                {"event": "complete", "turn": 0, "duration_ns": 1},
                {"event": "start", "turn": 2},
            ),
            "contiguous",
        ),
    ),
)
def test_transport_rejects_malformed_timed_turn_sequences(
    messages: tuple[dict[str, object], ...],
    match: str,
) -> None:
    """Malformed, overlapping, unmatched, and skipped Turn facts fail closed."""

    state = _selected_state()
    with pytest.raises(ProtocolError, match=match):
        for message in messages:
            apply_message(ProtocolFrameKind.TIMED_TURN, message, state)


def test_transport_rejects_timed_turns_for_boundary_and_after_terminal() -> None:
    """Workload and terminal ordering remain transport facts without rendering."""

    boundary = ProtocolState(workload=ProfilerWorkload.BOUNDARY_CATALOGUE_INSPECTION)
    with pytest.raises(ProtocolError, match="Boundary Catalogue Inspection"):
        apply_message(
            ProtocolFrameKind.TIMED_TURN,
            {"event": "start", "turn": 0},
            boundary,
        )

    timing = _selected_state()
    apply_message(
        ProtocolFrameKind.TERMINAL,
        {
            "outcome": "failure",
            "failure_type": "run_failure",
            "host_failure": {},
        },
        timing,
    )
    with pytest.raises(ProtocolError, match="after completion"):
        apply_message(
            ProtocolFrameKind.TIMED_TURN,
            {"event": "start", "turn": 0},
            timing,
        )


def test_transport_allows_failure_but_not_success_with_an_open_turn() -> None:
    """An interrupted callback can fail honestly but cannot publish success."""

    state = _selected_state()
    apply_message(
        ProtocolFrameKind.TIMED_TURN,
        {"event": "start", "turn": 0},
        state,
    )
    with pytest.raises(ProtocolError, match="open Timed Turn"):
        apply_message(
            ProtocolFrameKind.TERMINAL,
            {"outcome": "success", "host_result": {}},
            state,
        )

    interrupted = _selected_state()
    apply_message(
        ProtocolFrameKind.TIMED_TURN,
        {"event": "start", "turn": 0},
        interrupted,
    )
    apply_message(
        ProtocolFrameKind.TERMINAL,
        {
            "outcome": "failure",
            "failure_type": "run_failure",
            "host_failure": {},
        },
        interrupted,
    )
    assert interrupted.terminal_received is True


def test_start_receipt_time_is_captured_before_bounded_queue_delay() -> None:
    """The reader timestamps a complete frame before waiting for queue space."""

    stream = io.BytesIO(
        encode_frame(
            ProtocolFrameKind.TIMED_TURN,
            {"event": "start", "turn": 0},
        )
    )
    messages: queue.Queue[tuple[str, object]] = queue.Queue(maxsize=1)
    messages.put(("sentinel", None))
    stop = threading.Event()
    clock_called = threading.Event()

    def clock() -> float:
        clock_called.set()
        return 42.5

    reader = threading.Thread(
        target=read_protocol,
        args=(stream, messages, stop),
        kwargs={"clock": clock},
    )
    reader.start()
    assert clock_called.wait(timeout=1.0)
    assert messages.get(timeout=1.0) == ("sentinel", None)
    event, payload = messages.get(timeout=1.0)
    assert event == "frame"
    assert payload[2] == 42.5  # type: ignore[index]
    assert messages.get(timeout=1.0) == ("eof", None)
    reader.join(timeout=1.0)
    assert not reader.is_alive()


class _Terminal(io.StringIO):
    """Expose deterministic terminal capability without a real descriptor."""

    def isatty(self) -> bool:
        return True


def _selected_progress(stream: io.StringIO) -> ProfilerProgress:
    """Start a two-game timing presenter and complete its fixed phases."""

    progress = ProfilerProgress(
        SelectedRolloutTimingProgressPlan(
            game_seeds=(0, 1),
            hsm_enabled=True,
        ),
        stream,
    )
    progress.start(0.0)
    for index, phase in enumerate(SELECTED_ROLLOUT_TIMING_PHASES):
        progress.observe(LifecycleProgress(phase, float(index)))
    return progress


def _plain(text: str) -> str:
    """Remove ANSI control sequences from deterministic presenter output."""

    return re.sub(r"\x1b\[[0-9;?]*[A-Za-z]", "", text)


def test_interactive_turn_completion_replaces_estimate_and_freezes_row(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Every Turn remains visible and completion replaces supervisor animation."""

    monkeypatch.setenv("TERM", "xterm")
    monkeypatch.delenv("CI", raising=False)
    stream = _Terminal()
    progress = _selected_progress(stream)
    progress.observe(
        TimedTurnStarted(turn=0, received_at_seconds=4.0, observed_at_seconds=4.1)
    )
    progress.tick(4.75)
    progress.observe(TimedTurnCompleted(turn=0, duration_ns=125_000_000))
    progress.observe(
        TimedTurnStarted(turn=1, received_at_seconds=5.0, observed_at_seconds=5.1)
    )
    progress.tick(5.5)

    final_render = _plain(stream.getvalue()).split("Progress")[-1]
    assert "Turn 0" in final_render and "0.125 s" in final_render
    assert "Turn 1" in final_render and "0.500 s" in final_render
    assert final_render.index("Turn 0") < final_render.index("Turn 1")


def test_redirected_progress_has_stable_heartbeats_and_exact_completions() -> None:
    """Non-cursor output rate-limits running rows but never drops completions."""

    stream = io.StringIO()
    progress = _selected_progress(stream)
    progress.observe(
        TimedTurnStarted(turn=0, received_at_seconds=4.0, observed_at_seconds=4.1)
    )
    progress.tick(4.5)
    progress.observe(TimedTurnCompleted(turn=0, duration_ns=125_000_000))
    progress.observe(
        TimedTurnStarted(turn=1, received_at_seconds=5.0, observed_at_seconds=5.1)
    )
    progress.terminate(ProgressTermination(success=False), 5.75)

    lines = stream.getvalue().splitlines()
    assert "\x1b[" not in stream.getvalue()
    assert "Progress — Turn 0 — 0.500 s" in lines
    assert "Progress — Turn 0 — 0.125 s" in lines
    assert "Progress — Turn 1 — failed" in lines
    failed_line = next(line for line in lines if line.endswith("Turn 1 — failed"))
    assert " s" not in failed_line


def _run_timing_worker(worker: Path) -> tuple[SupervisedRun, str]:
    """Supervise one injected timing worker through the installed-process seam."""

    stream = io.StringIO()
    result = supervise_profile_worker(
        command=(sys.executable, str(worker)),
        timeout_seconds=2.0,
        heartbeat_interval_seconds=0.05,
        sample_interval_seconds=0.01,
        termination_grace_seconds=0.05,
        progress_stream=stream,
        progress_plan=SelectedRolloutTimingProgressPlan(
            game_seeds=(0,),
            hsm_enabled=True,
        ),
    )
    return result, stream.getvalue()


@pytest.mark.parametrize(
    "timed_statement",
    (
        "send(3, {'event': 'start', 'turn': True})",
        "send(3, {'event': 'complete', 'turn': 0, 'duration_ns': 1})",
        "send(3, {'event': 'start', 'turn': 1})",
    ),
)
def test_injected_process_rejects_malformed_timed_turn_protocol(
    tmp_path: Path,
    timed_statement: str,
) -> None:
    """Malformed worker timing frames fail even with redirected presentation."""

    worker = tmp_path / "malformed_timing_worker.py"
    worker.write_text(protocol_worker_source(timed_statement), encoding="utf-8")

    result, _output = _run_timing_worker(worker)

    assert result.success is False
    assert result.failure_code == "MALFORMED_PROTOCOL"


def test_injected_process_rejects_post_terminal_timed_turn(tmp_path: Path) -> None:
    """A terminal envelope closes timing transport to every later frame."""

    worker = tmp_path / "post_terminal_worker.py"
    worker.write_text(
        protocol_worker_source(
            (
                "send(2, {'outcome': 'failure', 'failure_type': 'run_failure', "
                "'host_failure': {'code': 'ROLLOUT_RUNTIME', 'message': 'failed'}})"
            ),
            "send(3, {'event': 'start', 'turn': 0})",
            "raise SystemExit(1)",
        ),
        encoding="utf-8",
    )

    result, _output = _run_timing_worker(worker)

    assert result.failure_code == "MALFORMED_PROTOCOL"


def test_injected_process_marks_interrupted_open_turn_failed(tmp_path: Path) -> None:
    """Retain an honest duration-free open row after a genuine worker failure."""

    worker = tmp_path / "interrupted_turn_worker.py"
    worker.write_text(
        protocol_worker_source(
            "import time",
            "send(3, {'event': 'start', 'turn': 0})",
            "time.sleep(0.15)",
            (
                "send(2, {'outcome': 'failure', 'failure_type': 'run_failure', "
                "'host_failure': {'code': 'ROLLOUT_RUNTIME', 'message': 'failed'}})"
            ),
            "raise SystemExit(1)",
        ),
        encoding="utf-8",
    )

    result, output = _run_timing_worker(worker)

    assert result.failure_code == "ROLLOUT_RUNTIME"
    assert "Progress — Turn 0 — failed" in output
    assert "Progress — Turn 0 — 0." not in output


def test_injected_process_preserves_every_exact_completion_line(tmp_path: Path) -> None:
    """Completion lines bypass heartbeat limiting at the supervised process seam."""

    worker = tmp_path / "completed_turns_worker.py"
    worker.write_text(
        protocol_worker_source(
            *(
                f"send(1, {{'phase': '{phase.value}'}})"
                for phase in SELECTED_ROLLOUT_TIMING_PHASES
            ),
            "send(3, {'event': 'start', 'turn': 0})",
            "send(3, {'event': 'complete', 'turn': 0, 'duration_ns': 125000000})",
            "send(3, {'event': 'start', 'turn': 1})",
            "send(3, {'event': 'complete', 'turn': 1, 'duration_ns': 250000000})",
            "send(2, {'outcome': 'success', 'host_result': {}})",
        ),
        encoding="utf-8",
    )

    result, output = _run_timing_worker(worker)

    assert result.success is True
    assert output.count("Progress — Turn 0 — 0.125 s") == 1
    assert output.count("Progress — Turn 1 — 0.250 s") == 1


def test_supervised_redirected_turn_heartbeat_uses_only_turn_vocabulary(
    tmp_path: Path,
) -> None:
    """Supervised timing heartbeats omit boundary-specific resource details."""

    worker = tmp_path / "heartbeat_timing_worker.py"
    worker.write_text(
        protocol_worker_source(
            "import time",
            *(
                f"send(1, {{'phase': '{phase.value}'}})"
                for phase in SELECTED_ROLLOUT_TIMING_PHASES
            ),
            "send(3, {'event': 'start', 'turn': 0})",
            "time.sleep(0.15)",
            "send(3, {'event': 'complete', 'turn': 0, 'duration_ns': 125000000})",
            "send(2, {'outcome': 'success', 'host_result': {}})",
        ),
        encoding="utf-8",
    )

    result, output = _run_timing_worker(worker)

    turn_lines = [line for line in output.splitlines() if " — Turn " in line]
    assert result.success is True
    assert len(turn_lines) >= 2
    assert all(
        re.fullmatch(r"Progress — Turn 0 — \d+\.\d{3} s", line)
        for line in turn_lines
    )
