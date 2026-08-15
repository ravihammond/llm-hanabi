"""Training-equivalent execution and supervision for ``hsm-profiler``."""

from __future__ import annotations

import io
import json
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path
import psutil
import pytest

from obl.obl_train.conventions.h_group.profiling import command as hsm_profile
from obl.obl_train.conventions.h_group.profiling import (
    live_progress as hsm_live_progress,
)
from obl.obl_train.conventions.h_group.profiling import reporting as hsm_reporting
from obl.obl_train.conventions.h_group.profiling import (
    supervision as hsm_profile_supervisor,
)
from obl.obl_train.conventions.h_group.profiling.command import main
from obl.obl_train.conventions.h_group.profiling.configuration import parse_profile_args
from obl.obl_train.conventions.h_group.profiling.execution import run_profile
from obl.obl_train.conventions.h_group.profiling.model import ProfileConfig
from obl.obl_train.conventions.h_group.profiling.protocol import (
    FRAME_MAGIC,
    MAX_DECODED_PAYLOAD_BYTES,
    PROTOCOL_VERSION,
    ProfileWorkerFailureKind,
    ProfileWorkerPhase,
)
from obl.obl_train.conventions.h_group.profiling.supervision import (
    supervise_profile_worker as _production_supervise_profile_worker,
)
from obl.obl_train.conventions.h_group.profiling.worker import (
    decode_profile_config,
    encode_profile_config,
)


class _TtyStringIO(io.StringIO):
    def isatty(self) -> bool:
        return True


class _SizedTtyStringIO(_TtyStringIO):
    def fileno(self) -> int:
        return 1234


_AUTHORITATIVE_TIMINGS = {
    "initialization": 0.079,
    "startup": 0.079,
    "preparation": 1.128,
    "lowering": 8.808,
    "compilation": 14.869,
    "boundary_advancement": 0.021,
    "target_dispatch": 0.013,
    "target_synchronization": 5.044,
    "replay": 0.021,
    "catalogue_dispatch": 0.013,
    "catalogue_synchronization": 5.044,
    "host_projection": 0.011,
    "rendering": 0.005,
    "materialization": 0.016,
}

_AUTHORITATIVE_HSM_COUNTERS = {
    "exact_solver_invocations": 1,
    "decision_choice_attempts": 7,
    "semantic_cells_verified": 4,
}
_FRAME_PACK_FORMAT = "!4sBBI"


def _worker_source(*statements: str) -> str:
    """Return a protocol-speaking worker script with one shared sender."""

    return "\n".join(
        (
            "import json",
            "import os",
            "import struct",
            "import time",
            "fd = int(os.environ['HSM_PROFILER_PROTOCOL_FD'])",
            "stream = os.fdopen(fd, 'wb', buffering=0)",
            "terminal_failure = False",
            "def send(payload):",
            "    global terminal_failure",
            "    kind = payload.pop('kind')",
            "    if kind == 'exit':",
            "        stream.close()",
            "        if terminal_failure: raise SystemExit(1)",
            "        return",
            "    if kind == 'phase':",
            "        frame_kind = 1",
            "    else:",
            "        frame_kind = 2",
            "        if kind == 'result':",
            "            payload = {'outcome': 'success', **payload}",
            "        elif kind == 'failure':",
            "            terminal_failure = True",
            "            payload = {'outcome': 'failure', **payload}",
            "        elif kind == 'exception':",
            "            terminal_failure = True",
            "            message_bytes = len(payload['message'].encode())",
            "            traceback_bytes = len(payload['traceback'].encode())",
            "            payload = {'outcome': 'failure',",
            "                'failure_type': 'unexpected_exception',",
            "                'report': 'HANABI CONVENTION PROFILER\\n\\n'",
            "                    'RUN CONTEXT\\n───────────\\nStatus: could not complete\\n\\n'",
            "                    'WHAT HAPPENED\\n─────────────\\n'",
            "                    'The calculation ended unexpectedly.\\n'",
            "                    'No partial card belief or action result was published.\\n\\n'",
            "                    'TECHNICAL APPENDIX\\n──────────────────\\n'",
            "                    f'Private details captured and withheld: message={message_bytes} bytes, '",
            "                    f'traceback={traceback_bytes} bytes\\n',",
            "                'timings': {}, 'structured_result': {},",
            "                'private_error': {'message_bytes': message_bytes,",
            "                    'traceback_bytes': traceback_bytes}}",
            "        else:",
            "            frame_kind = 255",
            "    encoded = json.dumps(payload, separators=(',', ':')).encode()",
            (
                f"    stream.write(struct.pack({_FRAME_PACK_FORMAT!r}, "
                f"{FRAME_MAGIC!r}, {PROTOCOL_VERSION}, frame_kind, "
                "len(encoded)) + encoded)"
            ),
            *statements,
        )
    )


def supervise_profile_worker(
    command: tuple[str, ...],
    **kwargs,
):
    """Run a test-owned executable without adding production injection."""

    config = ProfileConfig(preset_action_ids=())
    return _production_supervise_profile_worker(config, command=command, **kwargs)


def _run_profile_command_process(
    tmp_path: Path,
    command: tuple[str, ...],
    *profile_args: str,
    timeout: float = 5.0,
) -> subprocess.CompletedProcess[str]:
    """Run the command entry point around one test-owned worker executable."""

    harness = tmp_path / "profile_command_harness.py"
    harness.write_text(
        "\n".join(
            (
                "import json",
                "import sys",
                "from unittest import mock",
                "from obl.obl_train.conventions.h_group.profiling import command as profile",
                "worker_command = tuple(json.loads(sys.argv[1]))",
                (
                    "with mock.patch.object(profile, 'profile_worker_command', "
                    "return_value=worker_command):"
                ),
                "    raise SystemExit(profile.main(tuple(sys.argv[2:])))",
            )
        ),
        encoding="utf-8",
    )
    return subprocess.run(
        (
            sys.executable,
            str(harness),
            json.dumps(command),
            "--preset-actions",
            "",
            *profile_args,
        ),
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )


def test_supervisor_accepts_one_bounded_terminal_envelope(tmp_path) -> None:
    """One success envelope plus an OS success status completes the run."""

    worker = tmp_path / "bounded_success_worker.py"
    worker.write_text(
        _worker_source(
            *(
                f"send({{'kind': 'phase', 'phase': '{phase.value}'}})"
                for phase in ProfileWorkerPhase
            ),
            (
                "send({'kind': 'result', 'report': 'complete report\\n', "
                f"'timings': {_AUTHORITATIVE_TIMINGS!r}, "
                f"'hsm_search_counters': {_AUTHORITATIVE_HSM_COUNTERS!r}, "
                "'structured_result': {}})"
            ),
            "send({'kind': 'exit'})",
        ),
        encoding="utf-8",
    )

    result = supervise_profile_worker((sys.executable, str(worker)))

    assert result.success
    assert result.report == "complete report\n"
    assert result.phases == tuple(ProfileWorkerPhase)
    assert result.worker_exit_code == 0


def test_supervisor_preserves_one_failure_envelope_with_nonzero_exit(
    tmp_path,
) -> None:
    """A bounded failure publishes no unavailable semantic results."""

    worker = tmp_path / "bounded_failure_worker.py"
    worker.write_text(
        _worker_source(
            (
                "send({'kind': 'failure', "
                "'failure_type': 'run_failure', "
                "'report': 'compact failure\\n', 'timings': {}, "
                "'structured_result': {'schema_version': 5, 'outcome': {"
                "'kind': 'failure', 'code': 'ARCHIVE_REPLAY'}}})"
            ),
            "send({'kind': 'exit'})",
        ),
        encoding="utf-8",
    )

    result = supervise_profile_worker((sys.executable, str(worker)))

    assert not result.success
    assert result.failure_kind is ProfileWorkerFailureKind.RUN_FAILURE
    assert result.report == "compact failure\n"
    assert result.worker_exit_code == 1
    assert "beliefs" not in result.structured_result["outcome"]
    assert "classifications" not in result.structured_result["outcome"]


def test_supervisor_rejects_oversized_payload_before_reading_it(tmp_path) -> None:
    """An over-limit declaration fails without materializing its body."""

    worker = tmp_path / "oversized_payload_worker.py"
    worker.write_text(
        "\n".join(
            (
                "import os",
                "import struct",
                "fd = int(os.environ['HSM_PROFILER_PROTOCOL_FD'])",
                (
                    f"os.write(fd, struct.pack({_FRAME_PACK_FORMAT!r}, "
                    f"{FRAME_MAGIC!r}, {PROTOCOL_VERSION}, 2, "
                    f"{MAX_DECODED_PAYLOAD_BYTES + 1}))"
                ),
                "os.close(fd)",
            )
        ),
        encoding="utf-8",
    )

    result = supervise_profile_worker((sys.executable, str(worker)))

    assert not result.success
    assert result.failure_kind is ProfileWorkerFailureKind.MALFORMED_PROTOCOL
    assert "exceeded the protocol's safe size limit" in result.report


def test_supervisor_rejects_semantic_results_in_failure_envelope(tmp_path) -> None:
    """A failed run cannot publish beliefs or classifications."""

    worker = tmp_path / "leaking_failure_worker.py"
    worker.write_text(
        _worker_source(
            (
                "send({'kind': 'failure', "
                "'failure_type': 'run_failure', 'report': 'failure\\n', "
                "'timings': {}, 'structured_result': {'schema_version': 5, "
                "'outcome': {'kind': 'failure', 'beliefs': []}}})"
            ),
            "send({'kind': 'exit'})",
        ),
        encoding="utf-8",
    )

    result = supervise_profile_worker((sys.executable, str(worker)))

    assert not result.success
    assert result.failure_kind is ProfileWorkerFailureKind.MALFORMED_PROTOCOL
    assert "unavailable results" in result.report


def test_supervisor_rejects_unrecognized_framing(tmp_path) -> None:
    """Unknown frame magic fails without publishing the private bytes."""

    worker = tmp_path / "unknown_frame_worker.py"
    worker.write_text(
        "\n".join(
            (
                "import os",
                "import struct",
                "fd = int(os.environ['HSM_PROFILER_PROTOCOL_FD'])",
                (
                    f"os.write(fd, struct.pack({_FRAME_PACK_FORMAT!r}, "
                    f"b'NOPE', {PROTOCOL_VERSION}, 2, 0))"
                ),
                "os.close(fd)",
            )
        ),
        encoding="utf-8",
    )

    result = supervise_profile_worker((sys.executable, str(worker)))

    assert result.failure_kind is ProfileWorkerFailureKind.MALFORMED_PROTOCOL
    assert "framing was not recognized" in result.report
    assert "NOPE" not in result.report


def test_supervisor_rejects_missing_terminal_envelope(tmp_path) -> None:
    """A successful OS exit cannot substitute for a terminal envelope."""

    worker = tmp_path / "missing_terminal_worker.py"
    worker.write_text("pass\n", encoding="utf-8")

    result = supervise_profile_worker((sys.executable, str(worker)))

    assert result.failure_kind is ProfileWorkerFailureKind.MALFORMED_PROTOCOL
    assert "ended without a final progress update" in result.report


def test_supervisor_rejects_duplicate_terminal_envelopes(tmp_path) -> None:
    """A process may publish at most one terminal envelope."""

    terminal = (
        "{'outcome': 'success', 'report': 'complete report\\n', "
        f"'timings': {_AUTHORITATIVE_TIMINGS!r}, "
        f"'hsm_search_counters': {_AUTHORITATIVE_HSM_COUNTERS!r}, "
        "'structured_result': {}}"
    )
    worker = tmp_path / "duplicate_terminal_worker.py"
    worker.write_text(
        _worker_source(
            *(
                f"send({{'kind': 'phase', 'phase': '{phase.value}'}})"
                for phase in ProfileWorkerPhase
            ),
            f"send({{'kind': 'result', **{terminal}}})",
            f"send({{'kind': 'result', **{terminal}}})",
            "send({'kind': 'exit'})",
        ),
        encoding="utf-8",
    )

    result = supervise_profile_worker((sys.executable, str(worker)))

    assert result.failure_kind is ProfileWorkerFailureKind.MALFORMED_PROTOCOL
    assert "more than one final progress update" in result.report


def test_supervisor_rejects_malformed_bounded_payload(tmp_path) -> None:
    """Recognized framing does not make malformed JSON a terminal result."""

    worker = tmp_path / "malformed_payload_worker.py"
    worker.write_text(
        "\n".join(
            (
                "import os",
                "import struct",
                "fd = int(os.environ['HSM_PROFILER_PROTOCOL_FD'])",
                "payload = b'not-json'",
                (
                    f"os.write(fd, struct.pack({_FRAME_PACK_FORMAT!r}, "
                    f"{FRAME_MAGIC!r}, {PROTOCOL_VERSION}, 2, "
                    "len(payload)) + payload)"
                ),
                "os.close(fd)",
            )
        ),
        encoding="utf-8",
    )

    result = supervise_profile_worker((sys.executable, str(worker)))

    assert result.failure_kind is ProfileWorkerFailureKind.MALFORMED_PROTOCOL
    assert "payload could not be decoded" in result.report


def test_supervisor_rejects_excessively_nested_bounded_payload(tmp_path) -> None:
    """A structurally hostile JSON payload fails as malformed protocol."""

    worker = tmp_path / "nested_payload_worker.py"
    worker.write_text(
        "\n".join(
            (
                "import os",
                "import struct",
                "fd = int(os.environ['HSM_PROFILER_PROTOCOL_FD'])",
                "payload = b'[' * 2000 + b']' * 2000",
                (
                    f"os.write(fd, struct.pack({_FRAME_PACK_FORMAT!r}, "
                    f"{FRAME_MAGIC!r}, {PROTOCOL_VERSION}, 2, "
                    "len(payload)) + payload)"
                ),
                "os.close(fd)",
            )
        ),
        encoding="utf-8",
    )

    result = supervise_profile_worker((sys.executable, str(worker)))

    assert result.failure_kind is ProfileWorkerFailureKind.MALFORMED_PROTOCOL
    assert "payload could not be decoded" in result.report


def test_supervisor_accepts_only_the_unified_host_phase_protocol(tmp_path) -> None:
    """A lightweight worker publishes monotonic host-observable phases."""

    worker = tmp_path / "success_worker.py"
    worker.write_text(
        _worker_source(
            *(
                f"send({{'kind': 'phase', 'phase': '{phase.value}'}})"
                for phase in ProfileWorkerPhase
            ),
            (
                "send({'kind': 'result', 'report': 'complete report\\n', "
                f"'timings': {_AUTHORITATIVE_TIMINGS!r}, "
                f"'hsm_search_counters': {_AUTHORITATIVE_HSM_COUNTERS!r}}})"
            ),
            "send({'kind': 'exit'})",
            "stream.close()",
        ),
        encoding="utf-8",
    )

    result = supervise_profile_worker((sys.executable, str(worker)))

    assert result.success
    assert result.report == "complete report\n"
    assert result.phases == tuple(ProfileWorkerPhase)
    assert result.worker_exit_code == 0
    assert not hasattr(result, "stage_events")


def test_supervisor_accepts_success_without_revalidating_report_fields(
    tmp_path,
) -> None:
    """The transport accepts a terminal result without semantic field checks."""

    worker = tmp_path / "missing_timings_worker.py"
    worker.write_text(
        _worker_source(
            *(
                f"send({{'kind': 'phase', 'phase': '{phase.value}'}})"
                for phase in ProfileWorkerPhase
            ),
            "send({'kind': 'result', 'report': 'incomplete report\\n'})",
            "send({'kind': 'exit'})",
            "stream.close()",
        ),
        encoding="utf-8",
    )

    result = supervise_profile_worker((sys.executable, str(worker)))

    assert result.success
    assert result.report == "incomplete report\n"
    assert result.timings == {}
    assert result.hsm_search_counters == {}


def test_supervisor_rejects_success_before_every_unified_phase(tmp_path) -> None:
    """Success requires the complete monotonic host-observable lifecycle."""

    worker = tmp_path / "missing_phases_worker.py"
    worker.write_text(
        _worker_source(
            "send({'kind': 'phase', 'phase': 'startup'})",
            (
                "send({'kind': 'result', 'report': 'incomplete report\\n', "
                f"'timings': {_AUTHORITATIVE_TIMINGS!r}, "
                f"'hsm_search_counters': {_AUTHORITATIVE_HSM_COUNTERS!r}}})"
            ),
            "send({'kind': 'exit'})",
            "stream.close()",
        ),
        encoding="utf-8",
    )

    result = supervise_profile_worker((sys.executable, str(worker)))

    assert not result.success
    assert result.failure_kind is ProfileWorkerFailureKind.MALFORMED_PROTOCOL
    assert "The completed run skipped one or more progress steps." in result.report
    assert "unified" not in result.report.lower()


def test_supervisor_rejects_obsolete_host_stage_messages(tmp_path) -> None:
    """The old four-executable stage lifecycle is no longer wire protocol."""

    worker = tmp_path / "stage_worker.py"
    worker.write_text(
        _worker_source(
            "send({'kind': 'phase', 'phase': 'startup'})",
            (
                "send({'kind': 'stage', "
                "'stage': 'observer_replay_projection', 'phase': 'lowering'})"
            ),
            "stream.close()",
        ),
        encoding="utf-8",
    )

    result = supervise_profile_worker((sys.executable, str(worker)))

    assert not result.success
    assert result.failure_kind is ProfileWorkerFailureKind.MALFORMED_PROTOCOL
    assert "A progress update used an unsupported format." in result.report
    assert "observer_replay_projection" not in result.report


def test_live_pipeline_settles_authoritative_unified_timings(
    tmp_path,
    monkeypatch,
) -> None:
    """Interactive rows reuse Hanabi Live language and aligned timers."""

    worker = tmp_path / "live_worker.py"
    worker.write_text(
        _worker_source(
            *(
                f"send({{'kind': 'phase', 'phase': '{phase.value}'}})"
                for phase in ProfileWorkerPhase
            ),
            (
                "send({'kind': 'result', 'report': 'stable report\\n', "
                f"'timings': {_AUTHORITATIVE_TIMINGS!r}, "
                f"'hsm_search_counters': {_AUTHORITATIVE_HSM_COUNTERS!r}}})"
            ),
            "send({'kind': 'exit'})",
            "stream.close()",
        ),
        encoding="utf-8",
    )
    output = _SizedTtyStringIO()
    monkeypatch.setenv("TERM", "xterm-256color")
    monkeypatch.setattr(
        os,
        "get_terminal_size",
        lambda _fd: os.terminal_size((240, 24)),
    )

    result = supervise_profile_worker(
        (sys.executable, str(worker)),
        progress_stream=output,
        sample_interval_seconds=0.005,
    )

    text = output.getvalue()
    assert result.success
    assert text.startswith("Hanabi Convention Profiler\n\nProgress\n")
    assert "\033[34m" in text
    assert "\033[32mOK\033[0m" in text
    assert "Exact solving / result projection" not in text
    final_render = re.sub(
        r"\x1b\[[0-9;]*[A-Za-z]",
        "",
        text.rsplit("\033[8F", 1)[-1],
    )
    expected = {
        "Starting the game": "0.079 s",
        "Preparing the game state": "1.128 s",
        "Preparing executable game logic": "8.808 s",
        "Compiling the game logic": "14.869 s",
        "Replaying earlier actions": "0.021 s",
        "Starting inspection": "0.013 s",
        "Inspecting boundary": "5.044 s",
        "Building the explanation": "0.016 s",
    }
    timer_columns = []
    for label, duration in expected.items():
        row = next(line for line in final_render.splitlines() if label in line)
        assert row.endswith(duration)
        timer_columns.append(row.index(duration))
    assert len(set(timer_columns)) == 1


def test_live_pipeline_bounds_rows_to_progress_terminal_width(
    tmp_path,
    monkeypatch,
) -> None:
    """Interactive rows stay single-line while preserving phase and timer columns."""

    worker = tmp_path / "narrow_live_worker.py"
    worker.write_text(
        _worker_source(
            *(
                f"send({{'kind': 'phase', 'phase': '{phase.value}'}})"
                for phase in ProfileWorkerPhase
            ),
            (
                "send({'kind': 'result', 'report': 'stable report\\n', "
                f"'timings': {_AUTHORITATIVE_TIMINGS!r}, "
                f"'hsm_search_counters': {_AUTHORITATIVE_HSM_COUNTERS!r}}})"
            ),
            "send({'kind': 'exit'})",
            "stream.close()",
        ),
        encoding="utf-8",
    )
    output = _SizedTtyStringIO()
    monkeypatch.setenv("TERM", "xterm-256color")
    monkeypatch.setattr(
        os,
        "get_terminal_size",
        lambda _fd: os.terminal_size((48, 24)),
    )

    result = supervise_profile_worker(
        (sys.executable, str(worker)),
        progress_stream=output,
        sample_interval_seconds=0.005,
    )

    final_render = re.sub(
        r"\x1b\[[0-9;]*[A-Za-z]",
        "",
        output.getvalue().rsplit("\033[8F", 1)[-1],
    )
    expected_rows = (
        ("Starting the game", "0.079 s"),
        ("Preparing the game state", "1.128 s"),
        ("Preparing executable game logic", "8.808 s"),
        ("Compiling the game logic", "14.869 s"),
        ("Replaying earlier actions", "0.021 s"),
        ("Starting inspection", "0.013 s"),
        ("Inspecting boundary", "5.044 s"),
        ("Building the explanation", "0.016 s"),
    )
    task_rows = [
        next(row for row in final_render.splitlines() if label in row)
        for label, _duration in expected_rows
    ]
    assert result.success
    assert len(task_rows) == len(expected_rows)
    assert all(len(row) <= 47 for row in task_rows)
    assert "Convention calculations" not in final_render
    timer_columns = [
        row.index(duration)
        for row, (_label, duration) in zip(task_rows, expected_rows, strict=True)
    ]
    assert len(set(timer_columns)) == 1


def test_live_pipeline_uses_compact_status_and_timer_when_very_narrow(
    tmp_path,
    monkeypatch,
) -> None:
    """Extremely narrow rows omit unusable phase fragments."""

    worker = tmp_path / "very_narrow_live_worker.py"
    narrow_timings = {key: 0.154 for key in _AUTHORITATIVE_TIMINGS}
    worker.write_text(
        _worker_source(
            *(
                f"send({{'kind': 'phase', 'phase': '{phase.value}'}})"
                for phase in ProfileWorkerPhase
            ),
            (
                "send({'kind': 'result', 'report': 'stable report\\n', "
                f"'timings': {narrow_timings!r}, "
                f"'hsm_search_counters': {_AUTHORITATIVE_HSM_COUNTERS!r}}})"
            ),
            "send({'kind': 'exit'})",
            "stream.close()",
        ),
        encoding="utf-8",
    )
    output = _SizedTtyStringIO()
    monkeypatch.setenv("TERM", "xterm-256color")
    monkeypatch.setattr(
        os,
        "get_terminal_size",
        lambda _fd: os.terminal_size((15, 24)),
    )

    result = supervise_profile_worker(
        (sys.executable, str(worker)),
        progress_stream=output,
        sample_interval_seconds=0.005,
    )

    final_render = re.sub(
        r"\x1b\[[0-9;]*[A-Za-z]",
        "",
        output.getvalue().rsplit("\033[8F", 1)[-1],
    )
    task_rows = [row for row in final_render.splitlines() if row.endswith("0.154 s")]
    assert result.success
    assert len(task_rows) == 8
    assert all(len(row) <= 14 for row in task_rows)
    assert all(row.lstrip().startswith("OK") for row in task_rows)
    assert all("…" not in row for row in task_rows)
    assert len({row.index("0.154 s") for row in task_rows}) == 1


def test_live_pipeline_starts_fresh_block_after_terminal_resize(
    tmp_path,
    monkeypatch,
) -> None:
    """A resized terminal is not rewound using the previous row geometry."""

    worker = tmp_path / "resized_live_worker.py"
    worker.write_text(
        _worker_source(
            "send({'kind': 'phase', 'phase': 'startup'})",
            "send({'kind': 'phase', 'phase': 'preparation'})",
            "time.sleep(60)",
        ),
        encoding="utf-8",
    )
    output = _SizedTtyStringIO()
    terminal_widths = iter((80, 48))
    monkeypatch.setenv("TERM", "xterm-256color")
    monkeypatch.setattr(
        os,
        "get_terminal_size",
        lambda _fd: os.terminal_size((next(terminal_widths, 48), 24)),
    )

    supervise_profile_worker(
        (sys.executable, str(worker)),
        progress_stream=output,
        timeout_seconds=0.42,
        sample_interval_seconds=0.01,
        termination_grace_seconds=0.05,
    )

    pipeline_output = output.getvalue().split("Progress\n", 1)[1]
    after_first_snapshot = pipeline_output.split("\n", 1)[1]
    assert after_first_snapshot.startswith("\033[2K")
    assert "\033[2F" in after_first_snapshot


def test_live_hsm_counters_are_pending_until_device_synchronization(
    tmp_path,
    monkeypatch,
) -> None:
    """Live exact counters become available only from the synchronized result."""

    worker = tmp_path / "live_counter_worker.py"
    worker.write_text(
        _worker_source(
            *(
                f"send({{'kind': 'phase', 'phase': '{phase.value}'}})"
                for phase in tuple(ProfileWorkerPhase)[:-1]
            ),
            "time.sleep(0.05)",
            "send({'kind': 'phase', 'phase': 'report_materialization'})",
            (
                "send({'kind': 'result', 'report': 'stable report\\n', "
                f"'timings': {_AUTHORITATIVE_TIMINGS!r}, "
                f"'hsm_search_counters': {_AUTHORITATIVE_HSM_COUNTERS!r}}})"
            ),
            "send({'kind': 'exit'})",
            "stream.close()",
        ),
        encoding="utf-8",
    )
    output = _SizedTtyStringIO()
    monkeypatch.setenv("TERM", "xterm-256color")
    monkeypatch.setattr(
        os,
        "get_terminal_size",
        lambda _fd: os.terminal_size((240, 24)),
    )

    result = supervise_profile_worker(
        (sys.executable, str(worker)),
        progress_stream=output,
        sample_interval_seconds=0.005,
    )

    text = re.sub(r"\x1b\[[0-9;]*[A-Za-z]", "", output.getvalue())
    assert result.success
    assert "Convention calculations: pending completion" in text
    assert "Convention calculations: available" in text
    assert "complete calculations: 1" in text
    assert "possible values tried: 7" in text
    assert "rule-and-card combinations proved possible: 4" in text


def test_live_pipeline_settles_authoritative_timings_on_failure(
    tmp_path,
    monkeypatch,
) -> None:
    """Completed failure rows use measured values, not heartbeat estimates."""

    worker = tmp_path / "failed_live_worker.py"
    timings = {
        **_AUTHORITATIVE_TIMINGS,
        "lowering": 2.5,
        "compilation": None,
        "boundary_advancement": None,
        "target_dispatch": None,
        "target_synchronization": None,
    }
    worker.write_text(
        _worker_source(
            "send({'kind': 'phase', 'phase': 'startup'})",
            "send({'kind': 'phase', 'phase': 'preparation'})",
            "send({'kind': 'phase', 'phase': 'lowering'})",
            (
                "send({'kind': 'failure', 'failure_type': 'run_failure', "
                "'report': 'failed report\\n', "
                f"'timings': {timings!r}}})"
            ),
            "send({'kind': 'exit'})",
            "stream.close()",
        ),
        encoding="utf-8",
    )
    output = _TtyStringIO()
    monkeypatch.setenv("TERM", "xterm-256color")

    result = supervise_profile_worker(
        (sys.executable, str(worker)),
        progress_stream=output,
        sample_interval_seconds=0.005,
    )

    text = re.sub(r"\x1b\[[0-9;]*[A-Za-z]", "", output.getvalue())
    assert not result.success
    assert any(
        "Starting the game" in row and row.endswith("0.079 s")
        for row in text.splitlines()
    )
    assert any(
        "Preparing the game state" in row and row.endswith("1.128 s")
        for row in text.splitlines()
    )
    assert any(
        "Preparing executable game logic" in row and row.endswith("2.500 s")
        for row in text.splitlines()
    )


def test_ci_disables_interactive_redraw(monkeypatch) -> None:
    """CI output stays line-oriented even when its stream advertises a TTY."""

    monkeypatch.setenv("TERM", "xterm-256color")
    monkeypatch.setenv("CI", "1")

    pipeline = hsm_live_progress.LivePipeline(_TtyStringIO())

    assert not pipeline.enabled


def test_live_pipeline_uses_all_established_spinner_frames(
    tmp_path,
    monkeypatch,
) -> None:
    """The active task retains the established four-frame blue animation."""

    worker = tmp_path / "spinner_worker.py"
    worker.write_text(
        _worker_source(
            "send({'kind': 'phase', 'phase': 'startup'})",
            "send({'kind': 'phase', 'phase': 'preparation'})",
            "send({'kind': 'phase', 'phase': 'lowering'})",
            "time.sleep(0.75)",
        ),
        encoding="utf-8",
    )
    output = _TtyStringIO()
    monkeypatch.setenv("TERM", "xterm-256color")

    supervise_profile_worker(
        (sys.executable, str(worker)),
        progress_stream=output,
        timeout_seconds=0.85,
        sample_interval_seconds=0.01,
        termination_grace_seconds=0.05,
    )

    text = output.getvalue()
    for frame in (": ", "˙˙", " :", ".."):
        assert f"\033[34m{frame}\033[0m Preparing executable game logic" in text


def test_rss_sampling_cadence_is_independent_of_terminal_animation(
    tmp_path,
    monkeypatch,
) -> None:
    """Animation wakeups do not create additional process-tree RSS samples."""

    worker = tmp_path / "sampling_worker.py"
    worker.write_text("import time\ntime.sleep(0.66)\n", encoding="utf-8")
    monkeypatch.delenv("CI", raising=False)
    monkeypatch.setenv("TERM", "xterm-256color")

    interactive = supervise_profile_worker(
        (sys.executable, str(worker)),
        progress_stream=_TtyStringIO(),
        timeout_seconds=2.0,
        sample_interval_seconds=0.2,
    )
    redirected = supervise_profile_worker(
        (sys.executable, str(worker)),
        progress_stream=io.StringIO(),
        timeout_seconds=2.0,
        sample_interval_seconds=0.2,
    )

    interactive_samples = sum(
        observation.sample_count for observation in interactive.phase_observations
    )
    redirected_samples = sum(
        observation.sample_count for observation in redirected.phase_observations
    )
    assert interactive_samples == redirected_samples
    assert 4 <= interactive_samples <= 5


def test_protocol_progress_does_not_wait_for_resource_deadlines(tmp_path) -> None:
    """A completed worker is consumed independently of the RSS cadence."""

    worker = tmp_path / "fast_protocol_worker.py"
    worker.write_text(
        _worker_source(
            *(
                f"send({{'kind': 'phase', 'phase': '{phase.value}'}})"
                for phase in ProfileWorkerPhase
            ),
            (
                "send({'kind': 'result', 'report': 'complete report\\n', "
                f"'timings': {_AUTHORITATIVE_TIMINGS!r}, "
                f"'hsm_search_counters': {_AUTHORITATIVE_HSM_COUNTERS!r}, "
                "'structured_result': {}})"
            ),
        ),
        encoding="utf-8",
    )

    result = supervise_profile_worker(
        (sys.executable, str(worker)),
        timeout_seconds=0.5,
        heartbeat_interval_seconds=5.0,
        sample_interval_seconds=1.0,
        progress_stream=io.StringIO(),
    )

    assert result.success, result.report


def test_redirected_pipeline_is_line_oriented(tmp_path, monkeypatch) -> None:
    """``TERM=dumb`` emits heartbeats without cursor control."""

    worker = tmp_path / "dumb_worker.py"
    worker.write_text("import time\ntime.sleep(60)\n", encoding="utf-8")
    output = _TtyStringIO()
    monkeypatch.setenv("TERM", "dumb")

    supervise_profile_worker(
        (sys.executable, str(worker)),
        progress_stream=output,
        timeout_seconds=0.12,
        heartbeat_interval_seconds=0.03,
        sample_interval_seconds=0.01,
        termination_grace_seconds=0.05,
    )

    text = output.getvalue()
    assert "\033[" not in text
    assert text
    assert all(
        row.startswith("Progress — Starting the game —") for row in text.splitlines()
    )
    assert all(
        "convention calculations not available yet" in row for row in text.splitlines()
    )


def test_supervisor_enforces_wall_time_and_withholds_worker_errors(
    tmp_path,
    capsys,
) -> None:
    """Timeout diagnostics remain complete without publishing private stderr."""

    worker = tmp_path / "timeout_worker.py"
    worker.write_text(
        _worker_source(
            "send({'kind': 'phase', 'phase': 'compilation'})",
            "os.write(2, b'private worker error\\n')",
            "time.sleep(60)",
        ),
        encoding="utf-8",
    )

    result = supervise_profile_worker(
        (sys.executable, str(worker)),
        timeout_seconds=0.2,
        heartbeat_interval_seconds=0.05,
        sample_interval_seconds=0.01,
        termination_grace_seconds=0.05,
    )

    output = capsys.readouterr()
    assert result.failure_kind is ProfileWorkerFailureKind.RESOURCE_LIMIT
    assert "The command exceeded its time limit." in result.report
    assert "Working on: Compiling the game logic" in result.report
    assert "Captured calculation-process messages:" in result.report
    assert "private worker error" not in result.report
    assert "Progress — Compiling the game logic —" in output.out


def test_supervisor_bounds_noisy_worker_streams_during_capture(tmp_path) -> None:
    """The command bounds noisy streams before parent memory can grow unchecked."""

    worker = tmp_path / "noisy_worker.py"
    report_path = tmp_path / "noisy-report.json"
    worker.write_text(
        "\n".join(
            (
                "import os",
                "import time",
                "chunk = b'x' * 65536",
                "for _ in range(64):",
                "    os.write(1, chunk)",
                "    os.write(2, chunk)",
                "time.sleep(60)",
            )
        ),
        encoding="utf-8",
    )

    completed = _run_profile_command_process(
        tmp_path,
        (sys.executable, str(worker)),
        "--timeout-seconds",
        "2",
        "--sample-interval-seconds",
        "0.01",
        "--termination-grace-seconds",
        "0.05",
        "--json-output",
        str(report_path),
        timeout=10.0,
    )

    assert completed.returncode == 1
    assert "output limit" in completed.stderr
    report = json.loads(report_path.read_text(encoding="utf-8"))
    resources = report["outcome"]["resources"]
    assert resources["captured_stdout_bytes"] <= 256 * 1024
    assert resources["captured_stderr_bytes"] <= 256 * 1024


def test_profile_command_process_rejects_malformed_worker_framing(tmp_path) -> None:
    """Malformed framing fails through the command process boundary."""

    worker = tmp_path / "malformed_command_worker.py"
    worker.write_text(
        "\n".join(
            (
                "import os",
                "fd = int(os.environ['HSM_PROFILER_PROTOCOL_FD'])",
                "os.write(fd, b'not-a-profile-frame')",
            )
        ),
        encoding="utf-8",
    )

    completed = _run_profile_command_process(
        tmp_path,
        (sys.executable, str(worker)),
    )

    assert completed.returncode == 1
    assert "framing was not recognized" in completed.stderr


def test_profile_command_process_reports_worker_crash(tmp_path) -> None:
    """A worker crash returns nonzero through the command process boundary."""

    worker = tmp_path / "crashing_command_worker.py"
    worker.write_text("raise SystemExit(7)\n", encoding="utf-8")

    completed = _run_profile_command_process(
        tmp_path,
        (sys.executable, str(worker)),
    )

    assert completed.returncode == 1
    assert "stopped before it finished" in completed.stderr


def test_profile_command_process_times_out_and_reaps_worker(tmp_path) -> None:
    """Timeout failure and worker reap hold at the command process boundary."""

    worker = tmp_path / "timeout_command_worker.py"
    worker_pid_path = tmp_path / "timeout-command-worker.pid"
    worker.write_text(
        "\n".join(
            (
                "import os",
                "from pathlib import Path",
                "import sys",
                "import time",
                "Path(sys.argv[1]).write_text(str(os.getpid()), encoding='utf-8')",
                "time.sleep(60)",
            )
        ),
        encoding="utf-8",
    )

    completed = _run_profile_command_process(
        tmp_path,
        (sys.executable, str(worker), str(worker_pid_path)),
        "--timeout-seconds",
        "0.2",
        "--sample-interval-seconds",
        "0.01",
        "--termination-grace-seconds",
        "0.05",
    )

    worker_pid = int(worker_pid_path.read_text(encoding="utf-8"))
    assert completed.returncode == 1
    assert "exceeded its time limit" in completed.stderr
    assert not psutil.pid_exists(worker_pid)


def test_installed_command_exposes_sampled_rss_without_a_memory_ceiling() -> None:
    """Sampled RSS is an observation, not a claim that spikes are impossible."""

    with pytest.raises(SystemExit):
        parse_profile_args(("--preset-actions", "", "--memory-limit-gib", "1"))

    config = parse_profile_args(("--preset-actions", ""))
    assert not hasattr(config, "memory_limit_bytes")


def test_supervisor_reaps_descendants_after_timeout(tmp_path) -> None:
    """A stopped worker cannot leave its helper process alive."""

    worker = tmp_path / "tree_worker.py"
    child_pid_path = tmp_path / "child.pid"
    child_program = (
        "import signal,time;"
        "signal.signal(signal.SIGTERM, signal.SIG_IGN);"
        "time.sleep(60)"
    )
    worker.write_text(
        "\n".join(
            (
                "import json",
                "import os",
                "import struct",
                "from pathlib import Path",
                "import subprocess",
                "import sys",
                "import time",
                f"child = subprocess.Popen([sys.executable, '-c', {child_program!r}])",
                "Path(sys.argv[1]).write_text(str(child.pid), encoding='utf-8')",
                "fd = int(os.environ['HSM_PROFILER_PROTOCOL_FD'])",
                "stream = os.fdopen(fd, 'wb', buffering=0)",
                (
                    "payload = json.dumps({'phase': 'compilation'}, "
                    "separators=(',', ':')).encode()"
                ),
                (
                    f"stream.write(struct.pack({_FRAME_PACK_FORMAT!r}, "
                    f"{FRAME_MAGIC!r}, {PROTOCOL_VERSION}, 1, "
                    "len(payload)) + payload)"
                ),
                "stream.flush()",
                "time.sleep(60)",
            )
        ),
        encoding="utf-8",
    )

    result = supervise_profile_worker(
        (sys.executable, str(worker), str(child_pid_path)),
        timeout_seconds=0.5,
        sample_interval_seconds=0.01,
        termination_grace_seconds=0.05,
    )

    child_pid = int(child_pid_path.read_text(encoding="utf-8"))
    assert result.failure_kind is ProfileWorkerFailureKind.RESOURCE_LIMIT
    assert "asked all calculation processes to stop" in result.report
    assert "confirmed that no calculation process remained" in result.report
    assert not psutil.pid_exists(child_pid)


def test_profile_command_process_interrupt_reaps_owned_worker(tmp_path) -> None:
    """Interrupting the supervisor cannot leave its owned worker alive."""

    worker = tmp_path / "interrupt_worker.py"
    worker_pid_path = tmp_path / "worker.pid"
    harness = tmp_path / "supervisor_harness.py"
    worker.write_text(
        "\n".join(
            (
                "import os",
                "from pathlib import Path",
                "import sys",
                "import time",
                "Path(sys.argv[1]).write_text(str(os.getpid()), encoding='utf-8')",
                "time.sleep(60)",
            )
        ),
        encoding="utf-8",
    )
    harness.write_text(
        "\n".join(
            (
                "import sys",
                "import signal",
                "from unittest import mock",
                "from obl.obl_train.conventions.h_group.profiling import command as profile",
                "def interrupt(_signum, _frame):",
                "    raise KeyboardInterrupt",
                "signal.signal(signal.SIGTERM, interrupt)",
                ("command = (sys.executable, sys.argv[1], sys.argv[2])"),
                (
                    "with mock.patch.object(profile, 'profile_worker_command', "
                    "return_value=command):"
                ),
                (
                    "    raise SystemExit(profile.main(("
                    "'--preset-actions', '', '--timeout-seconds', '60', "
                    "'--sample-interval-seconds', '0.01', "
                    "'--termination-grace-seconds', '0.05')))"
                ),
            )
        ),
        encoding="utf-8",
    )

    supervisor = subprocess.Popen(
        (sys.executable, str(harness), str(worker), str(worker_pid_path)),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    worker_pid: int | None = None
    try:
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline and not worker_pid_path.exists():
            time.sleep(0.01)
        worker_pid = int(worker_pid_path.read_text(encoding="utf-8"))
        os.kill(supervisor.pid, signal.SIGTERM)
        supervisor.wait(timeout=5)
        deadline = time.monotonic() + 2
        while time.monotonic() < deadline and psutil.pid_exists(worker_pid):
            time.sleep(0.01)
        assert not psutil.pid_exists(worker_pid)
    finally:
        if supervisor.poll() is None:
            supervisor.kill()
            supervisor.wait()
        if worker_pid is not None and psutil.pid_exists(worker_pid):
            try:
                os.killpg(worker_pid, signal.SIGKILL)
            except ProcessLookupError:
                pass


def test_supervisor_owns_worker_before_pending_interrupt_is_delivered(
    tmp_path,
    monkeypatch,
) -> None:
    """An interrupt at process creation cannot precede ownership cleanup."""

    worker = tmp_path / "creation_interrupt_worker.py"
    worker.write_text("import time\ntime.sleep(60)\n", encoding="utf-8")
    created_processes: list[subprocess.Popen[bytes]] = []
    real_popen = subprocess.Popen

    def interrupting_popen(*args, **kwargs):
        process = real_popen(*args, **kwargs)
        created_processes.append(process)
        os.kill(os.getpid(), signal.SIGINT)
        return process

    monkeypatch.setattr(
        hsm_profile_supervisor.subprocess,
        "Popen",
        interrupting_popen,
    )

    try:
        with pytest.raises(KeyboardInterrupt):
            supervise_profile_worker((sys.executable, str(worker)))
        assert created_processes
        created_processes[0].wait(timeout=2)
    finally:
        for process in created_processes:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()


def test_supervisor_discovers_late_descendant_during_cleanup(tmp_path) -> None:
    """A descendant spawned while stopping is found even after leaving the group."""

    worker = tmp_path / "late_child_worker.py"
    child_pid_path = tmp_path / "late_child.pid"
    child_program = (
        "import signal,time;"
        "signal.signal(signal.SIGTERM, signal.SIG_IGN);"
        "time.sleep(60)"
    )
    worker.write_text(
        "\n".join(
            (
                "import os",
                "from pathlib import Path",
                "import signal",
                "import subprocess",
                "import sys",
                "import time",
                "def stop(_signum, _frame):",
                (
                    "    child = subprocess.Popen([sys.executable, '-c', "
                    f"{child_program!r}], start_new_session=True)"
                ),
                (
                    "    Path(sys.argv[1]).write_text(str(child.pid), "
                    "encoding='utf-8')"
                ),
                "    time.sleep(0.1)",
                "    raise SystemExit(0)",
                "signal.signal(signal.SIGTERM, stop)",
                "time.sleep(60)",
            )
        ),
        encoding="utf-8",
    )

    child_pid: int | None = None
    try:
        result = supervise_profile_worker(
            (sys.executable, str(worker), str(child_pid_path)),
            timeout_seconds=0.2,
            sample_interval_seconds=0.01,
            termination_grace_seconds=0.2,
        )
        child_pid = int(child_pid_path.read_text(encoding="utf-8"))
        assert result.failure_kind is ProfileWorkerFailureKind.RESOURCE_LIMIT
        assert not psutil.pid_exists(child_pid)
    finally:
        if child_pid is not None and psutil.pid_exists(child_pid):
            try:
                os.killpg(child_pid, signal.SIGKILL)
            except ProcessLookupError:
                pass


def test_supervisor_reaps_detached_descendant_spawned_at_normal_exit(
    tmp_path,
) -> None:
    """Normal completion owns a child detached immediately before worker exit."""

    worker = tmp_path / "normal_exit_child_worker.py"
    child_pid_path = tmp_path / "normal_exit_child.pid"
    child_program = (
        "import signal,time;"
        "signal.signal(signal.SIGTERM, signal.SIG_IGN);"
        "time.sleep(60)"
    )
    worker.write_text(
        _worker_source(
            *(
                f"send({{'kind': 'phase', 'phase': '{phase.value}'}})"
                for phase in ProfileWorkerPhase
            ),
            (
                "send({'kind': 'result', 'report': 'complete report\\n', "
                f"'timings': {_AUTHORITATIVE_TIMINGS!r}, "
                f"'hsm_search_counters': {_AUTHORITATIVE_HSM_COUNTERS!r}, "
                "'structured_result': {}})"
            ),
            "import subprocess, sys",
            (
                "child = subprocess.Popen([sys.executable, '-c', "
                f"{child_program!r}], start_new_session=True)"
            ),
            (
                "from pathlib import Path; "
                "Path(sys.argv[1]).write_text(str(child.pid), encoding='utf-8')"
            ),
        ),
        encoding="utf-8",
    )

    child_pid: int | None = None
    try:
        completed = _run_profile_command_process(
            tmp_path,
            (sys.executable, str(worker), str(child_pid_path)),
            "--timeout-seconds",
            "2",
            "--heartbeat-interval-seconds",
            "0.01",
            "--sample-interval-seconds",
            "1",
            "--termination-grace-seconds",
            "0.1",
        )
        child_pid = int(child_pid_path.read_text(encoding="utf-8"))
        assert completed.returncode == 0, completed.stderr
        assert not psutil.pid_exists(child_pid)
    finally:
        if child_pid is not None and psutil.pid_exists(child_pid):
            try:
                os.killpg(child_pid, signal.SIGKILL)
            except ProcessLookupError:
                pass


def test_worker_config_round_trip_preserves_preset_run_coordinates() -> None:
    """Cross-process transport carries only the current profiler inputs."""

    config = ProfileConfig(
        run_seed=1300,
        game_index=7,
        replay_boundary=2,
        preset_action_ids=(5, 6),
    )

    decoded = decode_profile_config(encode_profile_config(config))
    command = hsm_profile.profile_worker_command(config)

    assert decoded == config
    assert command[1:3] == (
        "-m",
        "obl.obl_train.conventions.h_group.profiling.worker",
    )
    assert decode_profile_config(command[3]) == config


def test_profile_coordinates_must_resolve_to_an_unsigned_32_bit_game_seed() -> None:
    """Displayed profiler coordinates cannot alias another public Game Seed."""

    with pytest.raises(ValueError, match="unsigned 32-bit"):
        ProfileConfig(
            run_seed=4_294_967_295,
            game_index=1,
            preset_action_ids=(),
        )


@pytest.mark.parametrize(
    ("num_players", "highest_action_id", "maximum_replay_boundary"),
    (
        (2, 19, 89),
        (3, 29, 80),
        (4, 37, 79),
        (5, 47, 72),
    ),
)
def test_command_accepts_every_standard_player_topology(
    num_players: int,
    highest_action_id: int,
    maximum_replay_boundary: int,
) -> None:
    """Player count parameterizes the profiler's complete public geometry."""

    config = parse_profile_args(
        (
            "--seed",
            "9",
            "--game-index",
            "4",
            "--replay-boundary",
            "2",
            "--preset-actions",
            "5,6",
            "--num-players",
            str(num_players),
        )
    )

    assert config.game_seed == 13
    assert config.replay_boundary == 2
    assert config.preset_action_ids == (5, 6)
    assert config.num_players == num_players
    with pytest.raises(SystemExit):
        parse_profile_args(())
    with pytest.raises(SystemExit):
        parse_profile_args(("--replay-boundary", "1", "--preset-actions", "5,6"))
    for unsupported in (1, 6):
        with pytest.raises(SystemExit):
            parse_profile_args(
                (
                    "--num-players",
                    str(unsupported),
                    "--preset-actions",
                    "",
                )
            )
    with pytest.raises(ValueError, match="action range"):
        ProfileConfig(
            replay_boundary=1,
            preset_action_ids=(-1,),
            num_players=num_players,
        )
    with pytest.raises(ValueError, match="action range"):
        ProfileConfig(
            replay_boundary=1,
            preset_action_ids=(highest_action_id + 1,),
            num_players=num_players,
        )
    with pytest.raises(ValueError, match=str(maximum_replay_boundary)):
        ProfileConfig(
            replay_boundary=maximum_replay_boundary + 1,
            preset_action_ids=(5,) * (maximum_replay_boundary + 1),
            num_players=num_players,
        )
    boundary_zero = parse_profile_args(
        (
            "--turn",
            "0",
            "--preset-actions",
            "",
            "--num-players",
            str(num_players),
        )
    )
    assert boundary_zero.preset_action_ids == ()


def test_command_result_does_not_expose_internal_action_scheduling() -> None:
    """The profiler schema reports work without publishing its scheduler."""

    from obl.obl_train.conventions.h_group.projections.profile_result import (
        empty_hsm_profile_telemetry,
    )

    config = ProfileConfig(replay_boundary=0, preset_action_ids=())
    structured = hsm_reporting.profile_structured_result(
        config,
        empty_hsm_profile_telemetry(),
        timings={},
        replay_device_dispatches=1,
        catalogue_device_dispatches=1,
        canonical_transitions=0,
    )

    assert structured["schema_version"] == 5
    assert structured["outcome"]["kind"] == "success"
    assert structured["outcome"]["coordinates"]["replay_boundary"] == 0
    assert "search_choices" not in structured["outcome"]
    serialized = json.dumps(structured, sort_keys=True).lower()
    assert "schedule" not in serialized
    assert "arena" not in serialized
    assert "tile" not in serialized
    assert "parallel_lane" not in serialized
    assert "backpressure" not in serialized


def test_installed_command_has_no_policy_proposal_route(capsys) -> None:
    """The profiler accepts only authority history and read-only inspection."""

    with pytest.raises(SystemExit) as exit_info:
        parse_profile_args(
            (
                "--preset-actions",
                "",
                "--policy-checkpoint",
                "models/policy.safetensors",
            )
        )

    assert exit_info.value.code == 2
    assert "unrecognized arguments: --policy-checkpoint" in capsys.readouterr().err


def test_command_exposes_no_unbounded_internal_timeline_capture() -> None:
    """Named scopes remain external-profiler hooks, not an unsafe trace writer."""

    with pytest.raises(SystemExit):
        parse_profile_args(("--preset-actions", "", "--timeline"))


def test_command_requires_an_explicit_option_for_decision_detail() -> None:
    """The bounded decision ledger is opt-in and has one supported detail kind."""

    default = parse_profile_args(("--preset-actions", ""))
    detailed = parse_profile_args(("--preset-actions", "", "--show-search-choices"))

    assert default.hsm_detail is None
    assert detailed.hsm_detail == "decisions"
    with pytest.raises(SystemExit):
        parse_profile_args(("--preset-actions", "", "--show-search-choices", "events"))


@pytest.mark.parametrize(
    "removed_switch",
    ("--hsm-detail", "--legacy-detail"),
)
def test_installed_command_rejects_removed_search_detail_switches(
    removed_switch: str,
) -> None:
    """Only the command-owned search-choice switch selects detailed output."""

    with pytest.raises(SystemExit):
        main(("--preset-actions", "", removed_switch, "decisions"))


def test_command_help_explains_options_in_plain_english(capsys) -> None:
    """The installed command's help belongs to the same reader-facing design."""

    with pytest.raises(SystemExit) as exit_info:
        main(("--help",))

    output = capsys.readouterr()
    assert exit_info.value.code == 0
    assert "Explain one Hanabi turn" in output.out
    assert "--seed NUMBER" in output.out
    assert "--run-seed" not in output.out
    assert "--policy-checkpoint" not in output.out
    assert "--show-search-choices" in output.out
    assert "Show how uncertain choices were explored" in output.out
    assert "--hsm-detail" not in output.out
    for internal_phrase in (
        "fixed-capacity",
        "selected-action",
        "production",
        "RSS",
        "process-tree",
    ):
        assert internal_phrase not in output.out
    assert output.err == ""


@pytest.mark.jax
def test_same_run_catalogue_retains_focus_for_every_legal_clue() -> None:
    """One candidate solve retains every detail consumed by both reports."""

    run = run_profile(
        ProfileConfig(
            replay_boundary=0,
            preset_action_ids=(),
            hsm_detail="decisions",
        ),
    )

    assert run.success, run.report
    outcome = run.structured_result["outcome"]
    search = outcome["calculation"]["search"]
    assert search["exact_solver_invocations"] == outcome["summary"][
        "legal_action_count"
    ]
    assert search["knowledge_frame_solves"] == (
        search["completed_residuals"]
        - search["completed_state_reuses"]
        + search["semantic_cells_attempted"]
    )
    assert outcome["beliefs"]
    assert {belief["seat"] for belief in outcome["beliefs"]} == {
        outcome["coordinates"]["current_player"]
    }
    assert any(outcome["search_choices"]["valid"])
    lines = run.report.splitlines()
    assert "DETAILED SEARCH CHOICES" in lines
    legal_clue_indices = [
        index for index, line in enumerate(lines) if line.startswith("Clue ")
    ]
    assert legal_clue_indices
    assert all(
        re.fullmatch(
            r"  Focus: Card [0-4] \([RYGWB][1-5]\)",
            lines[index + 1],
        )
        for index in legal_clue_indices
    )


@pytest.mark.jax
def test_installed_command_rejects_illegal_preset_without_publishing_result(
    tmp_path: Path,
) -> None:
    """An authority-illegal history fails at the installed process seam."""

    json_output = tmp_path / "illegal-profile.json"
    completed = subprocess.run(
        (
            "uv",
            "run",
            "hsm-profiler",
            "--turn",
            "2",
            "--preset-actions",
            "0,5",
            "--json-output",
            str(json_output),
            "--timeout-seconds",
            "300",
        ),
        check=False,
        capture_output=True,
        text=True,
        timeout=310,
    )

    assert completed.returncode != 0
    assert "Status: could not complete" in completed.stderr
    assert "Action ID 0 was not legal at that turn." in completed.stderr
    assert "Status: completed successfully" not in (completed.stdout + completed.stderr)
    failure = json.loads(json_output.read_text(encoding="utf-8"))["outcome"]
    assert failure["kind"] == "failure"
    assert failure["code"] == "TRAVERSAL_ILLEGAL_ACTION"
    assert "beliefs" not in failure
    assert "classifications" not in failure


@pytest.mark.jax
def test_installed_command_replays_one_worked_canonical_transition(
    tmp_path: Path,
) -> None:
    """One accepted play reaches its independently worked final boundary."""

    json_output = tmp_path / "boundary-one-profile.json"
    completed = subprocess.run(
        (
            "uv",
            "run",
            "hsm-profiler",
            "--seed",
            "0",
            "--turn",
            "1",
            "--preset-actions",
            "5",
            "--json-output",
            str(json_output),
            "--timeout-seconds",
            "300",
        ),
        check=False,
        capture_output=True,
        text=True,
        timeout=310,
    )

    assert completed.returncode == 0, completed.stderr
    assert "Inspected state: boundary 1" in completed.stdout
    assert "Turn 1" in completed.stdout
    assert "Board: score 0/25, clues 8/8, lives 2/3, deck 39" in completed.stdout
    assert "Discards: W3" in completed.stdout
    structured = json.loads(json_output.read_text(encoding="utf-8"))
    outcome = structured["outcome"]
    assert outcome["coordinates"]["replay_boundary"] == 1
    assert [action["action_id"] for action in outcome["classifications"]] == [
        5,
        6,
        7,
        8,
        9,
        11,
        12,
        13,
        15,
        16,
        17,
        18,
        19,
    ]
    assert {
        key: outcome["classifications"][0][key]
        for key in ("action_id", "follows", "violates")
    } == {
        "action_id": 5,
        "follows": False,
        "violates": True,
    }
    assert outcome["replay"] == {
        "device_dispatches": 1,
        "canonical_transitions": 1,
        "convention_evaluations": 0,
    }
    assert outcome["catalogue"] == {"device_dispatches": 1}


def test_installed_command_routes_supervised_success_to_stdout(
    tmp_path,
    monkeypatch,
    capsys,
) -> None:
    """The installed parent prints one stable result and supervision summary."""

    worker = tmp_path / "installed_worker.py"
    worker.write_text(
        _worker_source(
            *(
                f"send({{'kind': 'phase', 'phase': '{phase.value}'}})"
                for phase in ProfileWorkerPhase
            ),
            (
                "send({'kind': 'result', 'report': 'worker report\\n', "
                f"'timings': {_AUTHORITATIVE_TIMINGS!r}, "
                f"'hsm_search_counters': {_AUTHORITATIVE_HSM_COUNTERS!r}}})"
            ),
            "send({'kind': 'exit'})",
            "stream.close()",
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        hsm_profile,
        "profile_worker_command",
        lambda config: (sys.executable, str(worker)),
    )

    status = main(("--preset-actions", ""))

    output = capsys.readouterr()
    assert status == 0
    assert output.out.startswith("worker report\n")
    assert "\nRESOURCE SAFETY\n" in output.out
    assert "Compiling the game logic" in output.out
    assert output.err == ""


def test_installed_command_writes_compact_failure_envelope(
    tmp_path,
    monkeypatch,
    capsys,
) -> None:
    """A failed installed run publishes only the report fields it has."""

    worker = tmp_path / "failed_report_worker.py"
    worker.write_text(
        _worker_source(
            (
                "send({'kind': 'failure', 'failure_type': 'run_failure', "
                "'report': 'HANABI CONVENTION PROFILER\\n\\n'"
                ", 'timings': {}, 'structured_result': {"
                "'schema_version': 5, 'outcome': {"
                "'kind': 'failure', 'code': 'ARCHIVE_REPLAY', "
                "'message': 'history diverged', 'timings': {}}}})"
            ),
            "send({'kind': 'exit'})",
            "stream.close()",
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        hsm_profile,
        "profile_worker_command",
        lambda config: (sys.executable, str(worker)),
    )
    json_output = tmp_path / "failed-profile.json"

    status = main(("--preset-actions", "", "--json-output", str(json_output)))

    assert status == 1
    output = capsys.readouterr()
    structured = json.loads(json_output.read_text(encoding="utf-8"))
    assert structured["schema_version"] == 5
    assert structured["outcome"]["kind"] == "failure"
    assert structured["outcome"]["code"] == "ARCHIVE_REPLAY"
    assert "beliefs" not in structured["outcome"]
    assert "classifications" not in structured["outcome"]
    assert structured["outcome"]["presentations"]["text"] == output.err


def test_installed_command_adds_parent_resources_to_success_envelope(
    tmp_path,
    monkeypatch,
    capsys,
) -> None:
    """One envelope owns final presentation, resources, and honest timings."""

    worker = tmp_path / "successful_report_worker.py"
    worker_envelope = {
        "schema_version": 5,
        "outcome": {"kind": "success", "timings": _AUTHORITATIVE_TIMINGS},
    }
    worker.write_text(
        _worker_source(
            *(
                f"send({{'kind': 'phase', 'phase': '{phase.value}'}})"
                for phase in ProfileWorkerPhase
            ),
            (
                "send({'kind': 'result', 'report': 'worker report\\n', "
                f"'timings': {_AUTHORITATIVE_TIMINGS!r}, "
                f"'hsm_search_counters': {_AUTHORITATIVE_HSM_COUNTERS!r}, "
                f"'structured_result': {worker_envelope!r}}})"
            ),
            "send({'kind': 'exit'})",
            "stream.close()",
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        hsm_profile,
        "profile_worker_command",
        lambda config: (sys.executable, str(worker)),
    )
    json_output = tmp_path / "successful-profile.json"

    status = main(("--preset-actions", "", "--json-output", str(json_output)))

    assert status == 0
    output = capsys.readouterr()
    outcome = json.loads(json_output.read_text(encoding="utf-8"))["outcome"]
    assert outcome["kind"] == "success"
    assert (
        outcome["timings"]["whole_command"]
        > outcome["resources"]["supervision_elapsed_seconds"]
    )
    assert outcome["timings"]["rendering"] > _AUTHORITATIVE_TIMINGS["rendering"]
    assert outcome["resources"]["sampled_rss_bytes"] >= 0
    assert outcome["resources"]["rss_measurement"] == ("sampled_summed_process_tree")
    assert outcome["resources"]["is_hard_peak_ceiling"] is False
    assert outcome["resources"]["sampled_process_count"] >= 0
    assert outcome["resources"]["sample_interval_seconds"] == 0.25
    assert outcome["resources"]["maximum_sample_lateness_seconds"] >= 0
    assert outcome["resources"]["supervisor_cpu_seconds"] >= 0
    assert outcome["resources"]["cleanup_elapsed_seconds"] >= 0
    assert outcome["resources"]["stream_capture_limit_bytes"] == 256 * 1024
    assert outcome["resources"]["captured_stdout_bytes"] == 0
    assert outcome["resources"]["captured_stderr_bytes"] == 0
    assert outcome["presentations"]["text"] == output.out
    assert output.err == ""


@pytest.mark.parametrize("terminal_columns", (60, 80, 120))
def test_installed_command_styles_the_completed_report_at_terminal_width(
    tmp_path,
    monkeypatch,
    terminal_columns: int,
) -> None:
    """Interactive panels stay bounded at 80 and expand on wider terminals."""

    worker = tmp_path / "styled_worker.py"
    worker.write_text(
        _worker_source(
            *(
                f"send({{'kind': 'phase', 'phase': '{phase.value}'}})"
                for phase in ProfileWorkerPhase
            ),
            (
                "send({'kind': 'result', 'report': "
                "'HANABI CONVENTION PROFILER\\n\\n"
                "RUN CONTEXT\\n───────────\\nObserver: Alice\\n\\n"
                "GAME STATE\\n──────────\\n"
                "Fireworks: R0 Y0 G0 W0 B0\\n"
                "Discards: R1 B4\\n\\n"
                "  0 G4 || XX|RYGWB12345\\n\\n"
                "HSM CARD BELIEFS\\n────────────────\\n"
                "Perspective: Alice\\n\\n"
                "Hand: Alice\\n\\n"
                "Card 0 (G4):\\n"
                "  Belief: R1,R2,R3,R4,R5,Y1,Y2,Y3,Y4,Y5,G1,G2,G3,G4,G5,"
                "W1,W2,W3,W4,W5,B1,B2,B3,B4,B5\\n\\n"
                "ACTIONS\\n───────\\n"
                "Actor: Alice\\n\\n"
                "Play card 0 (5)  ✓ FOLLOWS\\n"
                "  Responses: Play ✓, Prompt ✗, Finesse ✗\\n"
                "Play card 1 (6)  ✗ VIOLATES\\n"
                "  Responses: Play ✗, Prompt ✓, Finesse ✗\\n"
                "Clue Red to Bob (10)\\n"
                "  Focus: Card 0 (Y1)\\n"
                "  Meaning: Play ✗, 5 Save ✗, 2 Save ✗, Critical Save ✗\\n"
                "  Play via: Direct ✗, Prompt ✗, Finesse ✓\\n"
                "  Checks: Good Touch ✓, Save Principle ✗\\n"
                "Clue 1 to Bob (15)  ✓ FOLLOWS\\n\\n"
                "TECHNICAL APPENDIX\\n──────────────────\\n"
                "Exact solver invocations: 1\\n', "
                f"'timings': {_AUTHORITATIVE_TIMINGS!r}, "
                f"'hsm_search_counters': {_AUTHORITATIVE_HSM_COUNTERS!r}}})"
            ),
            "send({'kind': 'exit'})",
            "stream.close()",
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        hsm_profile,
        "profile_worker_command",
        lambda config: (sys.executable, str(worker)),
    )
    monkeypatch.setenv("TERM", "xterm-256color")
    monkeypatch.delenv("CI", raising=False)
    monkeypatch.delenv("NO_COLOR", raising=False)
    monkeypatch.setattr(
        hsm_profile_supervisor.os,
        "get_terminal_size",
        lambda descriptor: os.terminal_size((terminal_columns, 24)),
    )
    output = _SizedTtyStringIO()
    monkeypatch.setattr(sys, "stdout", output)

    status = main(("--preset-actions", ""))

    rendered = output.getvalue()
    plain = re.sub(r"\x1b\[[0-9;]*[A-Za-z]", "", rendered)
    assert status == 0
    assert "\x1b[34m" in rendered
    assert "\x1b[1;37mRUN CONTEXT\x1b[0m" in rendered
    assert "\x1b[32m✓ FOLLOWS\x1b[0m" in rendered
    assert "\x1b[31m✗ VIOLATES\x1b[0m" in rendered
    assert "\x1b[2;37m  Responses: Play \x1b[0m\x1b[32m✓\x1b[0m" in rendered
    assert "\x1b[2;37m  Focus: Card 0 (Y1)\x1b[0m" in rendered
    assert "(\x1b[1;33mY1\x1b[0m)" not in rendered
    assert "Clue \x1b[1;31mRed\x1b[0m to Bob (10)" in rendered
    assert "Clue \x1b[1;97m1\x1b[0m to Bob (15)" in rendered
    assert "(15)" in rendered
    assert "\x1b[1;31mR1\x1b[0m" in rendered
    assert "\x1b[1;33mY2\x1b[0m" in rendered
    assert "\x1b[1;32mG4\x1b[0m" in rendered
    assert "\x1b[1;97mW0\x1b[0m" in rendered
    assert "\x1b[1;34mB4\x1b[0m" in rendered
    assert "\x1b[1;37mHand: Alice\x1b[0m" in rendered
    assert "\x1b[1;37mCard 0 " in rendered
    assert "╭─" in plain
    assert "╰" in plain
    assert all(len(line) <= terminal_columns - 1 for line in plain.splitlines())
    assert max(map(len, plain.splitlines())) == terminal_columns - 1
    assert "Hanabi Convention Profiler" in plain
    assert "Preparing executable game logic" in plain
    if terminal_columns >= 80:
        assert "Convention calculations: available" in plain
    assert "HSM CARD BELIEFS" in plain
    belief_start = next(
        index
        for index, line in enumerate(plain.splitlines())
        if "Belief: R1,R2" in line
    )
    belief_lines = plain.splitlines()[belief_start : belief_start + 2]
    assert all(", " not in line for line in belief_lines)
    if terminal_columns in (60, 80):
        assert belief_lines[0].endswith(",")
        assert re.match(r"│     [RYGWB][1-5]", belief_lines[1])
    if terminal_columns == 60:
        meaning_start = next(
            index
            for index, line in enumerate(plain.splitlines())
            if "Meaning: Play ✗" in line
        )
        assert "Critical Save ✗" in plain.splitlines()[meaning_start]
    assert "\u2502\n\u2570" not in plain
    assert "Discards: R1 B4\n\u2502\n\u2502   0 G4" in plain
    assert "Other rules: not applicable" not in plain
    assert "Final convention result:" not in plain
    assert "Unified Step Lowering" not in plain
    assert "Semantic Cells" not in plain


def test_installed_command_styles_failure_and_keeps_resource_evidence(
    tmp_path,
    monkeypatch,
) -> None:
    """A failed interactive run keeps the same hierarchy and full appendix."""

    worker = tmp_path / "failed_installed_worker.py"
    timings = {
        **_AUTHORITATIVE_TIMINGS,
        "compilation": None,
        "boundary_advancement": None,
        "target_dispatch": None,
        "target_synchronization": None,
    }
    worker.write_text(
        _worker_source(
            "send({'kind': 'phase', 'phase': 'startup'})",
            "send({'kind': 'phase', 'phase': 'preparation'})",
            "send({'kind': 'phase', 'phase': 'lowering'})",
            (
                "send({'kind': 'failure', 'failure_type': 'run_failure', "
                "'report': "
                "'HANABI CONVENTION PROFILER\\n\\n"
                "RUN CONTEXT\\n───────────\\nStatus: could not complete\\n\\n"
                "WHAT HAPPENED\\n─────────────\\n"
                "The convention calculation could not finish.\\n\\n"
                "TECHNICAL APPENDIX\\n──────────────────\\n"
                "Game steps run: 0\\n', "
                f"'timings': {timings!r}}})"
            ),
            "send({'kind': 'exit'})",
            "stream.close()",
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        hsm_profile,
        "profile_worker_command",
        lambda config: (sys.executable, str(worker)),
    )
    monkeypatch.setenv("TERM", "xterm-256color")
    monkeypatch.delenv("CI", raising=False)
    monkeypatch.delenv("NO_COLOR", raising=False)
    monkeypatch.setattr(
        hsm_profile.os,
        "get_terminal_size",
        lambda descriptor: os.terminal_size((80, 24)),
    )
    progress = io.StringIO()
    failure_output = _SizedTtyStringIO()
    monkeypatch.setattr(sys, "stdout", progress)
    monkeypatch.setattr(sys, "stderr", failure_output)

    status = main(("--preset-actions", ""))

    rendered = failure_output.getvalue()
    plain = re.sub(r"\x1b\[[0-9;]*[A-Za-z]", "", rendered)
    assert status == 1
    assert "\x1b[34m" in rendered
    assert "\x1b[1;37mWHAT HAPPENED\x1b[0m" in rendered
    assert "RESOURCE SAFETY" in plain
    assert "RESOURCES BY STEP" in plain
    assert "Preparing executable game logic" in plain
    assert all(len(line) <= 79 for line in plain.splitlines())
    assert "HSM" not in plain


def test_installed_timeout_explains_resource_failure_in_plain_english(
    tmp_path,
    monkeypatch,
    capsys,
) -> None:
    """Parent-originated failures follow the same public report contract."""

    worker = tmp_path / "timed_out_installed_worker.py"
    worker.write_text(
        _worker_source(
            "send({'kind': 'phase', 'phase': 'startup'})",
            "send({'kind': 'phase', 'phase': 'preparation'})",
            "time.sleep(60)",
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        hsm_profile,
        "profile_worker_command",
        lambda config: (sys.executable, str(worker)),
    )

    status = main(
        (
            "--preset-actions",
            "",
            "--timeout-seconds",
            "0.12",
            "--heartbeat-interval-seconds",
            "0.03",
            "--sample-interval-seconds",
            "0.01",
            "--termination-grace-seconds",
            "0.05",
        )
    )

    output = capsys.readouterr()
    combined = output.out + output.err
    assert status == 1
    assert output.err.startswith("HANABI CONVENTION PROFILER\n")
    assert "\nRUN CONTEXT\n" in output.err
    assert "\nWHAT HAPPENED\n" in output.err
    assert "\nTECHNICAL APPENDIX\n" in output.err
    assert "The command exceeded its time limit." in output.err
    assert "Working on: Preparing the game state" in output.err
    assert "RESOURCE SAFETY" in output.err
    assert "Highest sampled summed process-tree RSS:" in output.err
    assert "Progress — Preparing the game state" in output.out
    for internal_term in (
        "HSM",
        "phase=",
        "worker",
        "boundary_advancement",
    ):
        assert internal_term.lower() not in combined.lower()


def test_installed_unexpected_error_withholds_code_details_in_plain_english(
    tmp_path,
    monkeypatch,
    capsys,
) -> None:
    """Unexpected calculation errors never leak code-oriented report language."""

    worker = tmp_path / "unexpected_error_worker.py"
    worker.write_text(
        _worker_source(
            "send({'kind': 'phase', 'phase': 'startup'})",
            (
                "send({'kind': 'exception', "
                "'exception_type': 'SecretImplementationError', "
                "'message': 'private card identity', "
                "'traceback': 'private traceback'})"
            ),
            "send({'kind': 'exit'})",
            "stream.close()",
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        hsm_profile,
        "profile_worker_command",
        lambda config: (sys.executable, str(worker)),
    )

    status = main(("--preset-actions", ""))

    output = capsys.readouterr()
    assert status == 1
    assert output.err.startswith("HANABI CONVENTION PROFILER\n")
    assert "\nWHAT HAPPENED\n" in output.err
    assert "The calculation ended unexpectedly." in output.err
    assert "Private details captured and withheld:" in output.err
    assert "private card identity" not in output.err
    assert "private traceback" not in output.err
    assert "Highest sampled summed process-tree RSS:" in output.err
    for internal_term in (
        "HSM",
        "worker",
        "SecretImplementationError",
        "exception type",
        "observer-legal",
    ):
        assert internal_term.lower() not in output.err.lower()


@pytest.mark.jax
@pytest.mark.parametrize(
    ("num_players", "hand_size"),
    (
        (2, 5),
        (3, 5),
        (4, 4),
        (5, 4),
    ),
)
def test_real_installed_boundary_zero_profile(
    tmp_path: Path,
    num_players: int,
    hand_size: int,
) -> None:
    """Verify that the profiler derives action geometry from topology."""

    json_output = tmp_path / "profile.json"
    completed = subprocess.run(
        (
            "uv",
            "run",
            "hsm-profiler",
            "--num-players",
            str(num_players),
            "--replay-boundary",
            "0",
            "--preset-actions",
            "",
            "--timeout-seconds",
            "300",
            "--json-output",
            str(json_output),
        ),
        check=False,
        capture_output=True,
        text=True,
        timeout=310,
    )

    assert completed.returncode == 0, completed.stderr
    assert "Status: completed successfully" in completed.stdout
    assert "Played actions: none" in completed.stdout
    assert "Inspected state: boundary 0" in completed.stdout
    assert "Compiled action-local plans built: 2" in completed.stdout
    assert "Replay device dispatches: 1" in completed.stdout
    assert "Canonical archive transitions recorded: 0" in completed.stdout
    assert "Game steps run: 0" in completed.stdout
    assert "Boundary environment steps run: 0" in completed.stdout
    assert "Boundary action catalogues analyzed for conventions: 1" in completed.stdout
    assert "Past decision points reconstructed: 0" in completed.stdout
    assert "Passes used to recheck proven past mistakes: 0" in completed.stdout
    assert "\nGAME STATE\n" in completed.stdout
    assert "\nHSM CARD BELIEFS\n" in completed.stdout
    assert "Perspective: Alice" in completed.stdout
    assert "\nACTIONS\n" in completed.stdout
    current_identity = re.search(
        r"^Alice — Player (\d+) seat 0 <- current player$",
        completed.stdout,
        re.MULTILINE,
    )
    assert current_identity is not None
    assert re.search(r"^Actor: Alice$", completed.stdout, re.MULTILINE)
    assert f"Play card 0 ({hand_size})" in completed.stdout
    assert "ILLEGAL" not in completed.stdout
    action_headers = [
        line
        for line in completed.stdout.splitlines()
        if re.fullmatch(
            r"(?:Play card|Discard card|Clue) .+ \(\d+\)(?:  .+)?",
            line,
        )
    ]
    action_id_matches = [re.search(r"\((\d+)\)", line) for line in action_headers]
    assert all(match is not None for match in action_id_matches)
    action_ids = [int(match.group(1)) for match in action_id_matches if match]
    # Canonical actions are discard and play hand-slot blocks, followed by ten
    # clues per peer. NOOP terminates the topology; the fixed-axis tail is padding.
    action_count = 2 * hand_size + 10 * (num_players - 1) + 1
    noop_action_id = action_count - 1
    play_action_ids = {
        action_id
        for line, action_id in zip(action_headers, action_ids, strict=True)
        if line.startswith("Play card")
    }
    assert play_action_ids == set(range(hand_size, 2 * hand_size))
    assert all(0 <= action_id < noop_action_id for action_id in action_ids)
    assert noop_action_id not in action_ids
    if num_players > 2:
        assert any(action_id > 20 for action_id in action_ids)
    assert any(
        line.startswith("Clue ") and " to Bob " in line for line in action_headers
    )
    assert "CHOSEN ACTION" not in completed.stdout
    assert "POLICY WOULD CHOOSE" not in completed.stdout
    assert "Sub-convention checks" not in completed.stdout
    assert "Final convention result:" not in completed.stdout
    lines = completed.stdout.splitlines()
    if num_players == 2:
        assert all(
            f"Play card {slot} ({hand_size + slot})  ✗ VIOLATES" in lines
            for slot in range(hand_size)
        )
        assert "Clue 1 to Bob (15)  ✗ VIOLATES" in lines
        duplicate_clue_index = lines.index("Clue 1 to Bob (15)  ✗ VIOLATES")
        assert lines[duplicate_clue_index + 4] == (
            "  Checks: Good Touch ✗, Save Principle ✗"
        )
    for header in action_headers:
        detail = lines[lines.index(header) + 1]
        if header.startswith("Discard card"):
            assert detail.startswith("  Target: ")
        elif header.startswith("Play card"):
            assert detail.startswith("  Responses: ")
        else:
            assert detail.startswith("  Focus: Card ")
    assert "RESOURCE SAFETY" in completed.stdout
    assert "\nHSM SEARCH\n" in completed.stdout
    assert "\nHSM CARD FEASIBILITY\n" in completed.stdout
    assert "\nHSM REUSE\n" in completed.stdout
    assert "\nJAX/XLA TIMING\n" not in completed.stdout
    structured = json.loads(json_output.read_text(encoding="utf-8"))
    assert structured["schema_version"] == 5
    outcome = structured["outcome"]
    assert outcome["coordinates"]["num_players"] == num_players
    assert outcome["coordinates"]["replay_boundary"] == 0
    assert [action["action_id"] for action in outcome["classifications"]] == action_ids
    if num_players == 2:
        assert action_ids == [5, 6, 7, 8, 9, 10, 12, 13, 14, 15, 17, 18]
        actions_by_id = {
            action["action_id"]: action for action in outcome["classifications"]
        }
        for action_id in range(5, 10):
            assert {
                key: actions_by_id[action_id][key]
                for key in ("action_id", "follows", "violates")
            } == {
                "action_id": action_id,
                "follows": False,
                "violates": True,
            }
        assert {
            key: actions_by_id[15][key] for key in ("action_id", "follows", "violates")
        } == {
            "action_id": 15,
            "follows": False,
            "violates": True,
        }
    assert outcome["replay"]["device_dispatches"] == 1
    assert outcome["catalogue"]["device_dispatches"] == 1
    assert "_mask" not in completed.stdout
