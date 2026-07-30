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
                f"'timings': {_AUTHORITATIVE_TIMINGS!r}}})"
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


def test_supervisor_rejects_success_before_every_unified_phase(tmp_path) -> None:
    """Success requires the complete monotonic host-observable lifecycle."""

    worker = tmp_path / "missing_phases_worker.py"
    worker.write_text(
        _worker_source(
            "send({'kind': 'phase', 'phase': 'startup'})",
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
                f"'timings': {_AUTHORITATIVE_TIMINGS!r}}})"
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


class _FastSelectedHSM(ArchiveReplaySpine):
    """Trace-safe selected-action implementation for profiler control tests."""

    def __init__(self, *, succeed: bool = True) -> None:
        self._succeed = succeed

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
        return selected_action_outcome(result, request, selected_action_id)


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
                f"'timings': {_AUTHORITATIVE_TIMINGS!r}}})"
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
