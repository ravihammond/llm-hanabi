"""Training-equivalent execution and supervision for ``hsm-profiler``."""

from __future__ import annotations

import gzip
import io
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import jax.numpy as jnp
import psutil
import pytest

from obl.obl_train.conventions.h_group import profile as hsm_profile
from obl.obl_train.conventions.h_group import (
    profile_instrumentation as hsm_profile_instrumentation,
)
from obl.obl_train.conventions.h_group import (
    profile_supervisor as hsm_profile_supervisor,
)
from obl.obl_train.conventions.h_group.archive import ArchiveReplaySpine
from obl.obl_train.conventions.h_group.contract import (
    HSMSelectedActionOutcome,
    MAX_TRANSITIONS,
    SelectedActionMode,
    empty_hsm_result,
)
from obl.obl_train.conventions.h_group.outcomes import selected_action_outcome
from obl.obl_train.conventions.h_group.pipeline import (
    HSMExecutionStage,
    SELECTED_ACTION_HSM_SCOPE,
)
from obl.obl_train.conventions.h_group.profile import (
    ProfileConfig,
    main,
    parse_profile_args,
    run_profile,
)
from obl.obl_train.conventions.h_group.profile_instrumentation import (
    parse_profile_trace,
)
from obl.obl_train.conventions.h_group.profile_protocol import PROTOCOL_VERSION
from obl.obl_train.conventions.h_group.profile_supervisor import (
    ProfileWorkerFailureKind,
    ProfileWorkerPhase,
    supervise_profile_worker,
)
from obl.obl_train.conventions.h_group.profile_worker import (
    decode_profile_config,
    encode_profile_config,
)
from obl.obl_train.production_step import Transition


class _TtyStringIO(io.StringIO):
    def isatty(self) -> bool:
        return True


class _SizedTtyStringIO(_TtyStringIO):
    def fileno(self) -> int:
        return 1234


_AUTHORITATIVE_TIMINGS = {
    "startup": 0.079,
    "preparation": 1.128,
    "lowering": 8.808,
    "compilation": 14.869,
    "boundary_advancement": 0.021,
    "target_dispatch": 0.013,
    "target_synchronization": 5.044,
    "materialization": 0.016,
}

_AUTHORITATIVE_HSM_COUNTERS = {
    "selected_exact_solver_invocations": 1,
    "decision_choice_attempts": 7,
    "semantic_cells_verified": 4,
}


def _worker_source(*statements: str) -> str:
    """Return a protocol-speaking worker script with one shared sender."""

    return "\n".join(
        (
            "import json",
            "import os",
            "import time",
            "fd = int(os.environ['HSM_PROFILER_PROTOCOL_FD'])",
            "stream = os.fdopen(fd, 'w', encoding='utf-8', buffering=1)",
            "def send(payload):",
            (
                "    stream.write(json.dumps("
                f"{{'version': {PROTOCOL_VERSION}, **payload}}"
                ") + '\\n')"
            ),
            *statements,
        )
    )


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


def test_supervisor_rejects_success_without_authoritative_timings(tmp_path) -> None:
    """A successful report cannot freeze heartbeat approximations as results."""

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

    assert not result.success
    assert result.failure_kind is ProfileWorkerFailureKind.MALFORMED_PROTOCOL
    assert "authoritative timing rows" in result.report


def test_supervisor_rejects_success_without_synchronized_hsm_counters(
    tmp_path,
) -> None:
    """A success result must atomically publish its post-sync counter summary."""

    worker = tmp_path / "missing_counters_worker.py"
    worker.write_text(
        _worker_source(
            *(
                f"send({{'kind': 'phase', 'phase': '{phase.value}'}})"
                for phase in ProfileWorkerPhase
            ),
            (
                "send({'kind': 'result', 'report': 'incomplete report\\n', "
                f"'timings': {_AUTHORITATIVE_TIMINGS!r}}})"
            ),
            "send({'kind': 'exit'})",
            "stream.close()",
        ),
        encoding="utf-8",
    )

    result = supervise_profile_worker((sys.executable, str(worker)))

    assert not result.success
    assert result.failure_kind is ProfileWorkerFailureKind.MALFORMED_PROTOCOL
    assert "authoritative HSM search counters" in result.report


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
    assert "complete unified phase sequence" in result.report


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
    assert "unknown message kind" in result.report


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
    assert text.startswith("HSM Profiler\n\nPipeline\n")
    assert "\033[34m" in text
    assert "\033[32mOK\033[0m" in text
    assert "Exact solving / result projection" not in text
    final_render = re.sub(
        r"\x1b\[[0-9;]*[A-Za-z]",
        "",
        text.rsplit("\033[8F", 1)[-1],
    )
    expected = {
        "Startup": "0.079 s",
        "Preparation": "1.128 s",
        "Unified Step Lowering": "8.808 s",
        "Unified Step Compilation": "14.869 s",
        "Boundary Advancement": "0.021 s",
        "Target Step Dispatch": "0.013 s",
        "Target Completion Wait": "5.044 s",
        "Host Report Materialization": "0.016 s",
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
        ("Startup", "0.079 s"),
        ("Preparation", "1.128 s"),
        ("Unified Step Lowering", "8.808 s"),
        ("Unified Step Compilation", "14.869 s"),
        ("Boundary Advancement", "0.021 s"),
        ("Target Step Dispatch", "0.013 s"),
        ("Target Completion Wait", "5.044 s"),
        ("Host Report Materialization", "0.016 s"),
    )
    task_rows = [
        next(row for row in final_render.splitlines() if label in row)
        for label, _duration in expected_rows
    ]
    assert result.success
    assert len(task_rows) == len(expected_rows)
    assert all(len(row) <= 47 for row in task_rows)
    assert "HSM Search Counters" not in final_render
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
    task_rows = [
        row for row in final_render.splitlines() if row.endswith("0.154 s")
    ]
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

    pipeline_output = output.getvalue().split("Pipeline\n", 1)[1]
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
    assert "HSM Search Counters: pending device synchronization" in text
    assert "HSM Search Counters: available" in text
    assert "Selected Exact Solver Invocations: 1" in text
    assert "Decision Choice Attempts: 7" in text
    assert "Semantic Cells Verified: 4" in text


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
        "Startup" in row and row.endswith("0.079 s") for row in text.splitlines()
    )
    assert any(
        "Preparation" in row and row.endswith("1.128 s") for row in text.splitlines()
    )
    assert any(
        "Unified Step Lowering" in row and row.endswith("2.500 s")
        for row in text.splitlines()
    )


def test_ci_disables_interactive_redraw(monkeypatch) -> None:
    """CI output stays line-oriented even when its stream advertises a TTY."""

    monkeypatch.setenv("TERM", "xterm-256color")
    monkeypatch.setenv("CI", "1")

    pipeline = hsm_profile_supervisor._LivePipeline(_TtyStringIO())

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
        assert f"\033[34m{frame}\033[0m Unified Step Lowering" in text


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
        row.startswith("HSM PROFILER HEARTBEAT phase=startup")
        for row in text.splitlines()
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
    assert "wall-time ceiling exceeded" in result.report
    assert "Active Phase: compilation" in result.report
    assert "Captured Worker Errors:" in result.report
    assert "private worker error" not in result.report
    assert "phase=compilation" in output.out


def test_supervisor_enforces_combined_memory_ceiling(tmp_path) -> None:
    """The worker process tree remains bounded by parent-owned RSS sampling."""

    worker = tmp_path / "memory_worker.py"
    worker.write_text(
        _worker_source(
            "send({'kind': 'phase', 'phase': 'lowering'})",
            "payload = bytearray(8 * 1024 * 1024)",
            "time.sleep(60)",
        ),
        encoding="utf-8",
    )

    result = supervise_profile_worker(
        (sys.executable, str(worker)),
        memory_limit_bytes=1,
        timeout_seconds=2.0,
        sample_interval_seconds=0.01,
        termination_grace_seconds=0.05,
    )

    assert result.failure_kind is ProfileWorkerFailureKind.RESOURCE_LIMIT
    assert "combined-memory ceiling exceeded" in result.report
    assert "Configured Limit: 1 bytes" in result.report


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
                "from pathlib import Path",
                "import subprocess",
                "import sys",
                "import time",
                f"child = subprocess.Popen([sys.executable, '-c', {child_program!r}])",
                "Path(sys.argv[1]).write_text(str(child.pid), encoding='utf-8')",
                "fd = int(os.environ['HSM_PROFILER_PROTOCOL_FD'])",
                "stream = os.fdopen(fd, 'w', encoding='utf-8', buffering=1)",
                (
                    "stream.write(json.dumps("
                    f"{{'version': {PROTOCOL_VERSION}, 'kind': 'phase', "
                    "'phase': 'compilation'}) + '\\n')"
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
    assert "sent SIGTERM to worker process group" in result.report
    assert not psutil.pid_exists(child_pid)


def test_worker_config_round_trip_preserves_preset_run_coordinates() -> None:
    """Cross-process transport carries only the current profiler inputs."""

    config = ProfileConfig(
        run_seed=1300,
        game_index=7,
        replay_boundary=2,
        model_seed=9,
        preset_action_ids=(5, 6),
    )

    decoded = decode_profile_config(encode_profile_config(config))
    command = hsm_profile._profile_worker_command(config)

    assert decoded == config
    assert command[1:3] == (
        "-m",
        "obl.obl_train.conventions.h_group.profile_worker",
    )
    assert decode_profile_config(command[3]) == config


def test_command_accepts_only_two_player_preset_runs() -> None:
    """The CLI keeps Replay Boundary runtime data and fixed two-player shape."""

    config = parse_profile_args(
        (
            "--run-seed",
            "9",
            "--game-index",
            "4",
            "--replay-boundary",
            "2",
            "--model-seed",
            "7",
            "--preset-actions",
            "5,6",
        )
    )

    assert config.game_seed == 13
    assert config.replay_boundary == 2
    assert config.model_seed == 7
    assert config.preset_action_ids == (5, 6)
    assert config.num_players == 2
    with pytest.raises(SystemExit):
        parse_profile_args(())
    with pytest.raises(SystemExit):
        parse_profile_args(("--replay-boundary", "1", "--preset-actions", "5,6"))
    with pytest.raises(SystemExit):
        parse_profile_args(("--num-players", "3", "--preset-actions", ""))
    with pytest.raises(ValueError, match="two-player action range"):
        ProfileConfig(replay_boundary=1, preset_action_ids=(-1,))
    with pytest.raises(ValueError, match="two-player action range"):
        ProfileConfig(replay_boundary=1, preset_action_ids=(261,))
    with pytest.raises(ValueError, match="fixed two-player capacity"):
        ProfileConfig(
            replay_boundary=MAX_TRANSITIONS + 1,
            preset_action_ids=(5,) * (MAX_TRANSITIONS + 1),
        )
    boundary_zero = parse_profile_args(("--turn", "0", "--preset-actions", ""))
    assert boundary_zero.preset_action_ids == ()


def test_command_exposes_no_unbounded_internal_timeline_capture() -> None:
    """Named scopes remain external-profiler hooks, not an unsafe trace writer."""

    with pytest.raises(SystemExit):
        parse_profile_args(("--preset-actions", "", "--timeline"))
    assert not hasattr(hsm_profile_instrumentation, "collect_profile_trace")


def test_command_requires_an_explicit_option_for_decision_detail() -> None:
    """The bounded decision ledger is opt-in and has one supported detail kind."""

    default = parse_profile_args(("--preset-actions", ""))
    detailed = parse_profile_args(("--preset-actions", "", "--hsm-detail", "decisions"))

    assert default.hsm_detail is None
    assert detailed.hsm_detail == "decisions"
    with pytest.raises(SystemExit):
        parse_profile_args(("--preset-actions", "", "--hsm-detail", "events"))


def test_profile_telemetry_sidecar_has_fixed_bounded_storage() -> None:
    """The selected-action sidecar has fixed counter and decision capacities."""

    from obl.obl_train.conventions.h_group.contract import (
        HSM_PROFILE_COUNTER_COUNT,
        MAX_HSM_PROFILE_DECISIONS,
        empty_hsm_profile_telemetry,
    )
    from obl.obl_train.conventions.h_group.manifests import (
        ProgramTable,
        generate_fixed_selected_action_manifest,
    )

    telemetry = empty_hsm_profile_telemetry()

    assert int(telemetry.program.historical_roots) == 0
    assert int(telemetry.program.current_roots) == 0
    assert int(telemetry.search.selected_exact_solver_invocations) == 0
    assert int(telemetry.search.mistaken_action_fixed_point_passes) == 0
    assert int(telemetry.search.historical_multi_root_solver_invocations) == 0
    assert int(telemetry.search.semantic_cells_attempted) == 0
    assert int(telemetry.search.semantic_cells_verified) == 0
    assert telemetry.search.counter_overflow.shape == (HSM_PROFILE_COUNTER_COUNT,)
    assert not bool(jnp.any(telemetry.search.counter_overflow))
    assert telemetry.decisions.valid.shape == (MAX_HSM_PROFILE_DECISIONS,)
    assert MAX_HSM_PROFILE_DECISIONS == max(
        generate_fixed_selected_action_manifest(players).compiler.table_rows[
            ProgramTable.DECISIONS
        ]
        for players in range(2, 6)
    )
    assert telemetry.decisions.choice_attempts.shape == (MAX_HSM_PROFILE_DECISIONS,)
    assert telemetry.decisions.counter_overflow.shape == (
        MAX_HSM_PROFILE_DECISIONS,
        4,
    )
    assert not bool(telemetry.decisions.truncated)
    assert telemetry.card_notes.candidate_identity_mask.shape == (5,)
    assert not bool(telemetry.semantic_result_valid)


class _FastSelectedHSM(ArchiveReplaySpine):
    """Trace-safe selected-action implementation for profiler control tests."""

    def __init__(self, *, succeed: bool = True) -> None:
        self._succeed = succeed

    def _result(self, archive, request, selected_action_id):
        result = empty_hsm_result(
            generation_id=archive.generation_id,
            request=request,
        )
        result = result.replace(
            action_classification=result.action_classification.replace(
                available=jnp.asarray(self._succeed),
                final_follow_mask=(
                    result.action_classification.final_follow_mask.at[
                        selected_action_id
                    ].set(self._succeed)
                ),
            ),
            solver_diagnostics=result.solver_diagnostics.replace(
                retained_interpretation_count=jnp.asarray(
                    1 if self._succeed else 0,
                    dtype=jnp.int32,
                )
            ),
        )
        return result

    def evaluate_hsm(
        self,
        archive,
        request,
        *,
        output_mode,
        selected_action_id,
    ) -> HSMSelectedActionOutcome:
        assert isinstance(output_mode, SelectedActionMode)
        assert selected_action_id is not None
        result = self._result(archive, request, selected_action_id)
        return selected_action_outcome(result, request, selected_action_id)

    def evaluate_hsm_profiled(
        self,
        archive,
        request,
        *,
        selected_action_id,
    ):
        from obl.obl_train.conventions.h_group.contract import (
            HSMProfiledSelectedActionComputation,
            empty_hsm_profile_telemetry,
        )

        result = self._result(archive, request, selected_action_id)
        outcome = selected_action_outcome(result, request, selected_action_id)
        notes = result.card_notes.replace(
            valid=result.card_notes.valid.at[0].set(True),
            stable_card_id=result.card_notes.stable_card_id.at[0].set(3),
            candidate_identity_mask=(
                result.card_notes.candidate_identity_mask.at[0].set((1 << 0) | (1 << 6))
            ),
            play_identity_mask=result.card_notes.play_identity_mask.at[0].set(1 << 0),
            ready_play_identity_mask=(
                result.card_notes.ready_play_identity_mask.at[0].set(1 << 0)
            ),
            waiting_play_identity_mask=(
                result.card_notes.waiting_play_identity_mask.at[0].set(1 << 6)
            ),
            five_save_identity_mask=(
                result.card_notes.five_save_identity_mask.at[0].set(1 << 6)
            ),
            prompt_identity_mask=(
                result.card_notes.prompt_identity_mask.at[0].set(1 << 0)
            ),
            finesse_identity_mask=(
                result.card_notes.finesse_identity_mask.at[0].set(1 << 6)
            ),
        )
        telemetry = empty_hsm_profile_telemetry()
        telemetry = telemetry.replace(
            semantic_result_valid=outcome.success_valid,
            failure_category=outcome.failure.category,
            failure_phase=outcome.failure.phase,
            outer_observer_seat=request.perspective_player,
            independent_outer_perspective_evaluations=jnp.asarray(1, jnp.int8),
            program=telemetry.program.replace(
                current_roots=jnp.asarray(1, jnp.int32),
                rule_candidates=jnp.asarray(3, jnp.int32),
                connections=jnp.asarray(2, jnp.int32),
                obligations=jnp.asarray(1, jnp.int32),
                represented_decisions=jnp.asarray(4, jnp.int32),
                relevant_search_decisions=jnp.asarray(3, jnp.int32),
                pruned_decisions=jnp.asarray(1, jnp.int32),
            ),
            search=telemetry.search.replace(
                selected_exact_solver_invocations=jnp.asarray(1, jnp.int32),
                decision_choice_attempts=jnp.asarray(7, jnp.int32),
                immediately_inconsistent_choices=jnp.asarray(2, jnp.int32),
                completed_residuals=jnp.asarray(3, jnp.int32),
                retained_interpretations=jnp.asarray(4, jnp.int32),
                semantic_cells_attempted=jnp.asarray(5, jnp.int32),
                semantic_cells_verified=jnp.asarray(4, jnp.int32),
                knowledge_frame_solves=jnp.asarray(6, jnp.int32),
                cardinality_passes_executed=jnp.asarray(8, jnp.int32),
                cardinality_passes_avoided=jnp.asarray(1, jnp.int32),
                matching_requests=jnp.asarray(9, jnp.int32),
                matching_traversals=jnp.asarray(10, jnp.int32),
                completed_state_reuses=jnp.asarray(11, jnp.int32),
                cache_misses=jnp.asarray(12, jnp.int32),
                cache_fallbacks=jnp.asarray(13, jnp.int32),
                parallel_lane_forks=jnp.asarray(14, jnp.int32),
                backpressure_descents=jnp.asarray(15, jnp.int32),
                peak_active_lanes=jnp.asarray(16, jnp.int32),
            ),
            decisions=telemetry.decisions.replace(
                valid=telemetry.decisions.valid.at[:2].set(True),
                decision_index=telemetry.decisions.decision_index.at[:2].set(
                    jnp.asarray((0, 1), dtype=jnp.int16)
                ),
                kind=telemetry.decisions.kind.at[:2].set(
                    jnp.asarray((1, 0), dtype=jnp.uint8)
                ),
                card_id=telemetry.decisions.card_id.at[:2].set(
                    jnp.asarray((3, -1), dtype=jnp.int8)
                ),
                source_id=telemetry.decisions.source_id.at[:2].set(
                    jnp.asarray((4, 5), dtype=jnp.int16)
                ),
                root_boundary=telemetry.decisions.root_boundary.at[:2].set(
                    jnp.asarray((0, 1), dtype=jnp.int16)
                ),
                rule_id=telemetry.decisions.rule_id.at[:2].set(
                    jnp.asarray((2, -1), dtype=jnp.int16)
                ),
                domain_width=telemetry.decisions.domain_width.at[:2].set(
                    jnp.asarray((2, 1), dtype=jnp.uint8)
                ),
                relevant=telemetry.decisions.relevant.at[0].set(True),
                choice_attempts=telemetry.decisions.choice_attempts.at[0].set(4),
                feasible_children=telemetry.decisions.feasible_children.at[0].set(3),
                contradictory_children=(
                    telemetry.decisions.contradictory_children.at[0].set(1)
                ),
                completed_residuals=(
                    telemetry.decisions.completed_residuals.at[0].set(2)
                ),
                truncated=jnp.asarray(True),
            ),
            selected_action_id=selected_action_id,
            final_follow=outcome.success.final_follow,
            final_violation=outcome.success.final_violation,
            rule_follow_mask=outcome.success.rule_follow_mask,
            rule_violation_mask=outcome.success.rule_violation_mask,
            mistaken_actions=outcome.success.mistaken_actions,
            card_notes=notes,
            capacity_diagnostics=result.capacity_diagnostics,
        )
        return HSMProfiledSelectedActionComputation(
            outcome=outcome,
            telemetry=telemetry,
        )


@pytest.mark.jax
def test_runner_reuses_one_compiled_step_and_evaluates_only_the_target(
    monkeypatch,
) -> None:
    """Boundary 1 dispatches the same executable twice and solves only once."""

    blocked_values = []
    block_until_ready = hsm_profile.jax.block_until_ready

    def record_blocked_value(value):
        blocked_values.append(value)
        return block_until_ready(value)

    monkeypatch.setattr(
        hsm_profile.jax,
        "block_until_ready",
        record_blocked_value,
    )
    run = run_profile(
        ProfileConfig(replay_boundary=1, preset_action_ids=(5,)),
        implementation=_FastSelectedHSM(),
    )

    assert run.success
    assert "Execution Size: 1 game" in run.report
    assert "Unified Step Executable Compilations: 1" in run.report
    assert "Step Executions: 2" in run.report
    assert "Earlier-Turn HSM Evaluations: 0" in run.report
    assert "Selected-Action HSM Evaluations: 1" in run.report
    assert "Selected Result: follow" in run.report
    assert "Executable Reused Across Turns: yes" in run.report
    assert "SHARED HSM STAGE LIFECYCLE" not in run.report
    assert "Full Diagnostic" not in run.report
    assert blocked_values

    def contains_full_transition(value) -> bool:
        if isinstance(value, Transition):
            return True
        if isinstance(value, dict):
            return any(contains_full_transition(nested) for nested in value.values())
        if isinstance(value, (tuple, list)):
            return any(contains_full_transition(nested) for nested in value)
        return False

    assert not any(contains_full_transition(value) for value in blocked_values)


@pytest.mark.jax
def test_default_report_appends_same_run_hsm_telemetry_and_card_beliefs() -> None:
    """The default report materializes the selected computation's sidecar."""

    run = run_profile(
        ProfileConfig(replay_boundary=0, preset_action_ids=()),
        implementation=_FastSelectedHSM(),
    )

    assert run.success
    assert "\nHSM PERSPECTIVE\n" in run.report
    assert "Outer Observer Seat: 0" in run.report
    assert "Acting Roster Player: 1" in run.report
    assert "Historical Actor Frames: 0" in run.report
    assert "Independent Outer-Perspective Evaluations: 1" in run.report
    assert "\nHSM PROGRAM\n" in run.report
    assert "Current Roots: 1" in run.report
    assert "Represented Decisions: 4" in run.report
    assert "Relevant Search Decisions: 3" in run.report
    assert "Pruned Decisions: 1" in run.report
    assert "\nHSM SEARCH\n" in run.report
    assert "Selected Exact Solver Invocations: 1" in run.report
    assert "Decision Choice Attempts: 7" in run.report
    assert "Immediately Inconsistent Choices: 2" in run.report
    assert "\nPHYSICAL FEASIBILITY\n" in run.report
    assert "Semantic Cells Attempted: 5" in run.report
    assert "Semantic Cells Verified: 4" in run.report
    assert "Matching Traversals: 10" in run.report
    assert "\nSEARCH REUSE AND SCHEDULING\n" in run.report
    assert "Completed-State Reuses: 11" in run.report
    assert "Backpressure Descents: 15" in run.report
    assert "\nHSM RESULT\n" in run.report
    assert "Final Classification: follow" in run.report
    assert "Result Quantifier: universal Follow / existential Violation" in run.report
    assert "\nHSM CARD BELIEFS\n" in run.report
    assert "Perspective: outer observer" in run.report
    assert "Representation: exact candidate sets, not probabilities" in run.report
    assert "Candidate Identities: [R1 Y2]" in run.report
    assert "Play Reasons: [R1]" in run.report
    assert "Ready/Waiting Reasons: ready=[R1]; waiting=[Y2]" in run.report
    assert "Save Reasons: five=[Y2]; two=[]; critical=[]" in run.report
    assert "Prompt Reasons: [R1]" in run.report
    assert "Finesse Reasons: [Y2]" in run.report
    assert "diagnosis correlation" in run.report
    assert "HSM DECISION LEDGER" not in run.report
    assert "Diagnoses:" not in run.report


@pytest.mark.jax
def test_decision_detail_prints_bounded_ledger_only_when_requested() -> None:
    """The opt-in ledger reports coordinates, work, pruning, and truncation."""

    run = run_profile(
        ProfileConfig(
            replay_boundary=0,
            preset_action_ids=(),
            hsm_detail="decisions",
        ),
        implementation=_FastSelectedHSM(),
    )

    assert run.success
    assert "\nHSM DECISION LEDGER\n" in run.report
    assert "Decision Index: 0" in run.report
    assert "Decision Kind: Branch" in run.report
    assert "Card: 3" in run.report
    assert "Source: 4" in run.report
    assert "Root: 0" in run.report
    assert "Rule: 2" in run.report
    assert "Domain Width: 2" in run.report
    assert "Status: relevant" in run.report
    assert "Choice Attempts: 4" in run.report
    assert "Feasible Children: 3" in run.report
    assert "Contradictory Children: 1" in run.report
    assert "Completed Residuals Below Decision: 2" in run.report
    assert "Decision Index: 1" in run.report
    assert "Status: pruned" in run.report
    assert "Decision ledger truncated: yes" in run.report


@pytest.mark.jax
def test_illegal_preset_stops_before_target_hsm_dispatch() -> None:
    """An illegal traversal action is never substituted and starts no HSM."""

    run = run_profile(
        ProfileConfig(replay_boundary=2, preset_action_ids=(0, 5)),
        implementation=_FastSelectedHSM(),
    )

    assert not run.success
    assert run.failure_kind is ProfileWorkerFailureKind.RUN_FAILURE
    assert "Failure: TRAVERSAL_ILLEGAL_ACTION" in run.report
    assert "Canonical Action ID 0 is not authority-legal" in run.report
    assert "Earlier-Turn HSM Evaluations: 0" in run.report
    assert "Selected-Action HSM Evaluations: 0" in run.report
    assert "Step Executions: 1" in run.report
    assert "Target Step Dispatch: n/a" in run.report


@pytest.mark.jax
def test_target_hsm_failure_is_typed_without_partial_semantic_output() -> None:
    """The unified target returns one canonical HSM failure report."""

    run = run_profile(
        ProfileConfig(replay_boundary=0, preset_action_ids=()),
        implementation=_FastSelectedHSM(succeed=False),
    )

    assert not run.success
    assert run.failure_kind is ProfileWorkerFailureKind.HSM_EVALUATION
    assert "Failure: HSM_EVALUATION" in run.report
    assert "Selected-Action HSM Evaluations: 1" in run.report
    assert "\nHSM RESULT\nResult: FAILED" in run.report
    assert "Failure Phase:" in run.report
    assert "Failure Reason: selected-action HSM evaluation failed" in run.report
    assert "\nPARTIAL WORK TELEMETRY\n" in run.report
    assert "Semantic Result Valid: no" in run.report
    assert "Decision Choice Attempts Before Failure: 7" in run.report
    assert "Completed Residuals Before Failure: 3" in run.report
    assert "Counter Overflow: none" in run.report
    assert "HSM CARD BELIEFS" not in run.report
    assert "Final Classification:" not in run.report
    assert "Diagnoses:" not in run.report


def test_success_report_distinguishes_host_timing_from_hsm_regions() -> None:
    """The stable report does not imply sequential internal executables."""

    report = hsm_profile._format_production_success_report(
        ProfileConfig(replay_boundary=1, preset_action_ids=(5,)),
        acting_roster_player=0,
        selected_action_id=7,
        selected_follow=False,
        selected_violation=False,
        timings={
            "startup": 0.1,
            "preparation": 0.2,
            "lowering": 0.3,
            "compilation": 0.4,
            "boundary_advancement": 0.5,
            "target_dispatch": 0.6,
            "target_synchronization": 0.7,
            "materialization": 0.8,
        },
        regions=hsm_profile.unavailable_region_measurements(),
    )

    assert "HOST TIMING" in report
    assert "HSM REGION ATTRIBUTION" in report
    assert "Selected Action HSM: n/a" in report
    assert "compiled regions may overlap, fuse, or be reordered" in report
    assert "SHARED HSM STAGE LIFECYCLE" not in report
    assert "Average Branch Time" not in report


def test_trace_parser_attributes_the_real_selected_action_scope(tmp_path) -> None:
    """Trace regions are nested under the same root used by production JAX."""

    trace = {
        "traceEvents": [
            {
                "name": SELECTED_ACTION_HSM_SCOPE,
                "cat": "XLA Ops",
                "ph": "X",
                "ts": 0,
                "dur": 1000,
                "pid": 1,
                "tid": 2,
            },
            *(
                {
                    "name": stage.value,
                    "cat": "XLA Ops",
                    "ph": "X",
                    "ts": 100 + index * 100,
                    "dur": 50,
                    "pid": 1,
                    "tid": 2,
                }
                for index, stage in enumerate(HSMExecutionStage)
            ),
        ]
    }
    trace_path = tmp_path / "trace.json.gz"
    with gzip.open(trace_path, mode="wt", encoding="utf-8") as stream:
        json.dump(trace, stream)

    measurements = parse_profile_trace(tmp_path)

    assert measurements[0].name == SELECTED_ACTION_HSM_SCOPE
    assert measurements[0].parent is None
    assert measurements[0].elapsed_seconds == 0.001
    assert all(
        measurement.parent == SELECTED_ACTION_HSM_SCOPE
        for measurement in measurements[1:]
    )


def test_trace_parser_skips_oversized_documents_without_loading(
    tmp_path,
    monkeypatch,
) -> None:
    """Trace attribution has a hard in-memory document bound."""

    (tmp_path / "trace.json").write_text(
        '{"traceEvents":[]}' + (" " * 64),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        hsm_profile_instrumentation,
        "MAX_TRACE_DOCUMENT_BYTES",
        16,
    )

    def fail_unbounded_load(*args, **kwargs):
        del args, kwargs
        raise AssertionError("oversized trace was materialized")

    monkeypatch.setattr(hsm_profile_instrumentation.json, "load", fail_unbounded_load)
    monkeypatch.setattr(hsm_profile_instrumentation.json, "loads", fail_unbounded_load)

    measurements = parse_profile_trace(tmp_path)

    assert all(measurement.elapsed_seconds is None for measurement in measurements)


def test_profile_module_contains_no_diagnostic_execution_route() -> None:
    """The command implementation no longer retains the old parallel profiler."""

    source = Path(hsm_profile.__file__).read_text(encoding="utf-8")

    assert "FullDiagnosticMode" not in source
    assert "InstrumentedArchiveReplaySpine" not in source
    assert "stage_callback" not in source
    assert "SHARED HSM STAGE LIFECYCLE" not in source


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
        "_profile_worker_command",
        lambda config: (sys.executable, str(worker)),
    )

    status = main(("--preset-actions", ""))

    output = capsys.readouterr()
    assert status == 0
    assert output.out.startswith("worker report\n")
    assert "\nSUPERVISION\n" in output.out
    assert "Unified Step Compilation" in output.out
    assert output.err == ""


@pytest.mark.jax
def test_real_installed_boundary_zero_profile() -> None:
    """Owner-run smoke coverage exercises the canonical pure-JAX HSM."""

    completed = subprocess.run(
        (
            "uv",
            "run",
            "hsm-profiler",
            "--num-players",
            "2",
            "--replay-boundary",
            "0",
            "--preset-actions",
            "",
            "--timeout-seconds",
            "300",
        ),
        check=False,
        capture_output=True,
        text=True,
        timeout=310,
    )

    assert completed.returncode == 0, completed.stderr
    assert "Result: OK" in completed.stdout
    assert "Unified Step Executable Compilations: 1" in completed.stdout
    assert "Selected-Action HSM Evaluations: 1" in completed.stdout
    assert "Selected Exact Solver Invocations: 1" in completed.stdout
    assert "Historical Roots: 0" in completed.stdout
    assert "Mistaken Action Fixed-Point Passes: 0" in completed.stdout
    assert "HSM CARD BELIEFS" in completed.stdout
    assert "Representation: exact candidate sets, not probabilities" in completed.stdout
