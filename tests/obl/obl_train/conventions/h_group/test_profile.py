"""Process and runner behavior for the HSM profiler."""

from __future__ import annotations

import gzip
import io
import json
import os
import re
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path

import jax
import jax.numpy as jnp
import psutil
import pytest

from obl.obl_train.conventions.h_group import profile as hsm_profile
from obl.obl_train.conventions.h_group import (
    profile_instrumentation as hsm_profile_instrumentation,
)
from obl.obl_train.conventions.h_group.archive import ArchiveReplaySpine
from obl.obl_train.conventions.h_group.contract import (
    FullDiagnosticMode,
    empty_hsm_result,
)
from obl.obl_train.conventions.h_group.manifests import InstrumentationMode
from obl.obl_train.conventions.h_group.outcomes import (
    empty_full_diagnostic_computation,
    full_diagnostic_outcome,
)
from obl.obl_train.conventions.h_group.profile import (
    UINT32_MAX,
    MeasurementCounter,
    ProfileConfig,
    TraversalSource,
    main,
    parse_profile_args,
    resolve_traversal_source,
    run_profile,
)
from obl.obl_train.conventions.h_group.profile_instrumentation import (
    HSMProfileCounter,
    InstrumentedArchiveReplaySpine,
    collect_profile_trace,
    empty_device_measurement_recorder,
    materialize_device_work,
    parse_profile_trace,
)
from obl.obl_train.conventions.h_group.profile_supervisor import (
    ProfileWorkerFailureKind,
    ProfileWorkerPhase,
    supervise_profile_worker,
)
from obl.obl_train.conventions.h_group.pipeline import (
    HSMExecutionPhase,
    HSMExecutionStage,
    HSMStageEvent,
    HSMStageTiming,
)
from obl.obl_train.conventions.h_group.profile_worker import (
    decode_profile_config,
    encode_profile_config,
)


class _TtyStringIO(io.StringIO):
    def isatty(self) -> bool:
        return True


@pytest.mark.jax
def test_owner_nonzero_short_history_installed_profiler_scenario() -> None:
    """The installed profiler reports bounded work for one nonzero history.

    This owner-run scenario executes the real canonical HSM and is deliberately
    excluded from fast implementation validation.
    """

    completed = subprocess.run(
        ("uv", "run", "hsm-profiler", "--preset-actions", "0"),
        check=False,
        capture_output=True,
        text=True,
        timeout=130,
    )

    assert completed.returncode == 0, completed.stderr
    assert "HSM PROFILER" in completed.stdout
    assert "Historical Roots: 1" in completed.stdout
    assert "Convention Sources:" in completed.stdout
    assert "Mistaken Action Pass Bound: 1" in completed.stdout


def test_supervised_worker_returns_success_after_ordered_protocol(tmp_path) -> None:
    """A real lightweight worker reports phases and completion over one pipe."""

    worker = tmp_path / "success_worker.py"
    worker.write_text(
        "\n".join(
            (
                "import json",
                "import os",
                "fd = int(os.environ['HSM_PROFILER_PROTOCOL_FD'])",
                "stream = os.fdopen(fd, 'w', encoding='utf-8', buffering=1)",
                "def send(payload):",
                "    stream.write(json.dumps({'version': 1, **payload}) + '\\n')",
                "send({'kind': 'phase', 'phase': 'startup'})",
                "send({'kind': 'phase', 'phase': 'preparation'})",
                "send({'kind': 'phase', 'phase': 'traversal'})",
                "send({'kind': 'phase', 'phase': 'lowering'})",
                "send({'kind': 'phase', 'phase': 'compilation'})",
                "send({'kind': 'phase', 'phase': 'evaluation'})",
                *(
                    "send({'kind': 'stage', "
                    f"'stage': '{stage.value}', 'phase': '{phase.value}'"
                    "})"
                    for stage in HSMExecutionStage
                    for phase in HSMExecutionPhase
                ),
                "send({'kind': 'phase', 'phase': 'synchronization'})",
                "send({'kind': 'phase', 'phase': 'report_materialization'})",
                "isolated = os.getsid(0) != os.getsid(os.getppid())",
                "send({'kind': 'result', "
                "'report': f'complete report; isolated={isolated}\\n'})",
                "send({'kind': 'exit'})",
                "stream.close()",
            )
        ),
        encoding="utf-8",
    )

    result = supervise_profile_worker((sys.executable, str(worker)))

    assert result.success
    assert result.report == "complete report; isolated=True\n"
    assert result.phases == tuple(ProfileWorkerPhase)
    assert result.stage_events == tuple(
        HSMStageEvent(stage=stage, phase=phase)
        for stage in HSMExecutionStage
        for phase in HSMExecutionPhase
    )
    assert result.worker_exit_code == 0


def test_supervised_worker_settles_an_authoritatively_timed_live_pipeline(
    tmp_path, monkeypatch
) -> None:
    """An interactive run settles aligned rows above the stable report."""

    worker = tmp_path / "live_pipeline_worker.py"
    worker.write_text(
        "\n".join(
            (
                "import json",
                "import os",
                "fd = int(os.environ['HSM_PROFILER_PROTOCOL_FD'])",
                "stream = os.fdopen(fd, 'w', encoding='utf-8', buffering=1)",
                "def send(payload):",
                "    stream.write(json.dumps({'version': 1, **payload}) + '\\n')",
                "send({'kind': 'phase', 'phase': 'startup'})",
                "send({'kind': 'phase', 'phase': 'preparation'})",
                "send({'kind': 'phase', 'phase': 'traversal'})",
                "send({'kind': 'phase', 'phase': 'evaluation'})",
                *(
                    "send({'kind': 'stage', "
                    f"'stage': '{stage.value}', 'phase': '{phase.value}'"
                    "})"
                    for stage in HSMExecutionStage
                    for phase in HSMExecutionPhase
                ),
                "send({'kind': 'phase', 'phase': 'synchronization'})",
                "send({'kind': 'phase', 'phase': 'report_materialization'})",
                "send({'kind': 'result', 'report': 'stable report\\n', "
                "'timings': {'startup': 0.079, 'preparation': 1.128, "
                "'traversal': 0.0, 'lowering': 8.808, "
                "'compilation': 14.869, 'evaluation': 0.013, "
                "'synchronization': 5.044, 'materialization': 0.016}})",
                "send({'kind': 'exit'})",
                "stream.close()",
            )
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
    assert "Exact solving / result projection" in text
    final_render = re.sub(
        r"\x1b\[[0-9;]*[A-Za-z]",
        "",
        text.rsplit("\033[8F", 1)[-1],
    )
    expected = {
        "Startup": "0.079 s",
        "Preparation": "1.128 s",
        "Traversal": "0.000 s",
        "Lowering": "8.808 s",
        "JAX / XLA Compilation": "14.869 s",
        "Single Evaluation": "0.013 s",
        "Final Synchronization": "5.044 s",
        "Host Report Materialization": "0.016 s",
    }
    timer_columns = []
    for label, duration in expected.items():
        row = next(line for line in final_render.splitlines() if label in line)
        assert row.endswith(duration)
        timer_columns.append(row.index(duration))
    assert len(set(timer_columns)) == 1


def test_supervised_worker_marks_the_active_live_pipeline_row_failed(
    tmp_path, monkeypatch
) -> None:
    """A supervised stop uses a red failure indicator on the active task."""

    worker = tmp_path / "failed_live_pipeline_worker.py"
    worker.write_text(
        "\n".join(
            (
                "import json",
                "import os",
                "import time",
                "fd = int(os.environ['HSM_PROFILER_PROTOCOL_FD'])",
                "stream = os.fdopen(fd, 'w', encoding='utf-8', buffering=1)",
                "def send(payload):",
                "    stream.write(json.dumps({'version': 1, **payload}) + '\\n')",
                "send({'kind': 'phase', 'phase': 'startup'})",
                "send({'kind': 'phase', 'phase': 'preparation'})",
                "send({'kind': 'phase', 'phase': 'traversal'})",
                "send({'kind': 'phase', 'phase': 'evaluation'})",
                "send({'kind': 'stage', "
                "'stage': 'observer_replay_projection', 'phase': 'lowering'})",
                "send({'kind': 'stage', "
                "'stage': 'observer_replay_projection', 'phase': 'compilation'})",
                "time.sleep(60)",
            )
        ),
        encoding="utf-8",
    )
    output = _TtyStringIO()
    monkeypatch.setenv("TERM", "xterm-256color")

    result = supervise_profile_worker(
        (sys.executable, str(worker)),
        progress_stream=output,
        timeout_seconds=0.15,
        sample_interval_seconds=0.01,
        termination_grace_seconds=0.05,
    )

    assert result.failure_kind is ProfileWorkerFailureKind.RESOURCE_LIMIT
    final_render = re.sub(
        r"\x1b\[[0-9;]*[A-Za-z]",
        "",
        output.getvalue().rsplit("\033[7F", 1)[-1],
    )
    assert "  !! JAX / XLA Compilation" in final_render
    assert "\033[31m!!\033[0m JAX / XLA Compilation" in output.getvalue()


def test_supervised_worker_uses_the_hanabi_live_spinner_language(
    tmp_path, monkeypatch
) -> None:
    """Interactive progress cycles through the repository's four blue frames."""

    worker = tmp_path / "animated_live_pipeline_worker.py"
    worker.write_text(
        "\n".join(
            (
                "import json",
                "import os",
                "import time",
                "fd = int(os.environ['HSM_PROFILER_PROTOCOL_FD'])",
                "stream = os.fdopen(fd, 'w', encoding='utf-8', buffering=1)",
                "def send(payload):",
                "    stream.write(json.dumps({'version': 1, **payload}) + '\\n')",
                "send({'kind': 'phase', 'phase': 'startup'})",
                "send({'kind': 'phase', 'phase': 'preparation'})",
                "send({'kind': 'phase', 'phase': 'traversal'})",
                "send({'kind': 'phase', 'phase': 'evaluation'})",
                "send({'kind': 'stage', "
                "'stage': 'observer_replay_projection', 'phase': 'lowering'})",
                "time.sleep(0.75)",
            )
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
        assert f"\033[34m{frame}\033[0m Lowering" in text


def test_supervised_worker_keeps_line_progress_when_ansi_is_unavailable(
    tmp_path, monkeypatch
) -> None:
    """TERM=dumb retains heartbeat rows without cursor-control sequences."""

    worker = tmp_path / "dumb_terminal_worker.py"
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
        line.startswith("HSM PROFILER HEARTBEAT phase=startup")
        for line in text.splitlines()
    )


def test_supervised_worker_attributes_shared_stage_lifecycle_resources(
    tmp_path,
) -> None:
    """Shared stage events populate every executable lifecycle observation."""

    worker = tmp_path / "shared_stage_worker.py"
    worker.write_text(
        "\n".join(
            (
                "import json",
                "import os",
                "import time",
                "fd = int(os.environ['HSM_PROFILER_PROTOCOL_FD'])",
                "stream = os.fdopen(fd, 'w', encoding='utf-8', buffering=1)",
                "def send(payload):",
                "    stream.write(json.dumps({'version': 1, **payload}) + '\\n')",
                "send({'kind': 'phase', 'phase': 'startup'})",
                "send({'kind': 'phase', 'phase': 'preparation'})",
                "send({'kind': 'phase', 'phase': 'evaluation'})",
                *(
                    (
                        "send({'kind': 'stage', "
                        f"'stage': '{stage.value}', 'phase': '{phase.value}'"
                        "}); time.sleep(0.02)"
                    )
                    for stage in HSMExecutionStage
                    for phase in HSMExecutionPhase
                ),
                "send({'kind': 'phase', 'phase': 'synchronization'})",
                "send({'kind': 'phase', 'phase': 'report_materialization'})",
                "send({'kind': 'result', 'report': 'complete report\\n'})",
                "send({'kind': 'exit'})",
                "stream.close()",
            )
        ),
        encoding="utf-8",
    )

    result = supervise_profile_worker(
        (sys.executable, str(worker)),
        sample_interval_seconds=0.005,
    )

    observations = {
        observation.phase: observation for observation in result.phase_observations
    }
    for phase in (
        ProfileWorkerPhase.LOWERING,
        ProfileWorkerPhase.COMPILATION,
        ProfileWorkerPhase.EVALUATION,
        ProfileWorkerPhase.SYNCHRONIZATION,
    ):
        assert observations[phase].elapsed_seconds > 0
        assert observations[phase].sample_count > 0
        assert observations[phase].peak_process_count > 0


def test_supervised_worker_preserves_typed_hsm_evaluation_failure(tmp_path) -> None:
    """A canonical typed failure remains distinct from a worker crash."""

    worker = tmp_path / "hsm_failure_worker.py"
    worker.write_text(
        "\n".join(
            (
                "import json",
                "import os",
                "fd = int(os.environ['HSM_PROFILER_PROTOCOL_FD'])",
                "stream = os.fdopen(fd, 'w', encoding='utf-8', buffering=1)",
                "def send(payload):",
                "    stream.write(json.dumps({'version': 1, **payload}) + '\\n')",
                "send({'kind': 'phase', 'phase': 'startup'})",
                "send({'kind': 'failure', 'failure_type': 'hsm_evaluation', "
                "'report': 'typed failure report\\n'})",
                "send({'kind': 'exit'})",
                "stream.close()",
            )
        ),
        encoding="utf-8",
    )

    result = supervise_profile_worker((sys.executable, str(worker)))

    assert not result.success
    assert result.failure_kind is ProfileWorkerFailureKind.HSM_EVALUATION
    assert result.report.startswith(
        "typed failure report\nSUPERVISION FAILURE EVIDENCE\n"
    )
    assert "Worker Exit State: status 0" in result.report
    assert "Captured Worker Errors: none" in result.report
    assert result.worker_exit_code == 0


def test_supervised_worker_reports_unexpected_process_exit(tmp_path) -> None:
    """A crashing worker cannot choose the installed command's exit status."""

    worker = tmp_path / "crashing_worker.py"
    worker.write_text(
        "import sys\n"
        "sys.stderr.write('worker exploded\\n')\n"
        "raise SystemExit(7)\n",
        encoding="utf-8",
    )

    result = supervise_profile_worker((sys.executable, str(worker)))

    assert not result.success
    assert result.failure_kind is ProfileWorkerFailureKind.UNEXPECTED_EXIT
    assert result.worker_exit_code == 7
    assert result.report.startswith("HSM PROFILER SUPERVISOR\nResult: FAILED\n")
    assert "Failure: unexpected worker exit" in result.report
    assert "Active Phase: startup" in result.report
    assert "Elapsed Time:" in result.report
    assert "Peak Process-Tree Memory:" in result.report
    assert "Peak Process-Tree Size:" in result.report
    assert "Worker Exit State: status 7" in result.report
    assert "Phase Resource Observations:" in result.report
    assert (
        "Captured Worker Errors: 16 bytes captured; content withheld "
        "by Observer-Legal privacy boundary"
    ) in result.report
    assert "worker exploded" not in result.report
    assert result.worker_stderr == "worker exploded\n"


def test_supervised_worker_rejects_malformed_protocol_message(tmp_path) -> None:
    """Malformed worker data becomes a parent-owned command failure."""

    worker = tmp_path / "malformed_worker.py"
    worker.write_text(
        "import os\n"
        "fd = int(os.environ['HSM_PROFILER_PROTOCOL_FD'])\n"
        "with os.fdopen(fd, 'w', encoding='utf-8') as stream:\n"
        "    stream.write('not-json\\n')\n",
        encoding="utf-8",
    )

    result = supervise_profile_worker((sys.executable, str(worker)))

    assert not result.success
    assert result.failure_kind is ProfileWorkerFailureKind.MALFORMED_PROTOCOL
    assert result.worker_exit_code == 0
    assert "malformed JSON" in result.report


def test_supervised_worker_withholds_unexpected_exception_details(tmp_path) -> None:
    """Unexpected failures retain sizes without exposing private content."""

    worker = tmp_path / "exception_worker.py"
    worker.write_text(
        "\n".join(
            (
                "import json",
                "import os",
                "fd = int(os.environ['HSM_PROFILER_PROTOCOL_FD'])",
                "stream = os.fdopen(fd, 'w', encoding='utf-8', buffering=1)",
                "def send(payload):",
                "    stream.write(json.dumps({'version': 1, **payload}) + '\\n')",
                "send({'kind': 'exception', 'exception_type': 'RuntimeError', "
                "'message': 'boom', 'traceback': 'trace details'})",
                "send({'kind': 'exit'})",
                "stream.close()",
            )
        ),
        encoding="utf-8",
    )

    result = supervise_profile_worker((sys.executable, str(worker)))

    assert not result.success
    assert result.failure_kind is ProfileWorkerFailureKind.UNEXPECTED_EXCEPTION
    assert "Exception Type: RuntimeError" in result.report
    assert "message=4 bytes" in result.report
    assert "traceback=13 bytes" in result.report
    assert "Observer-Legal privacy boundary" in result.report
    assert "boom" not in result.report
    assert "trace details" not in result.report


def test_supervised_worker_routes_manual_input_and_output_through_parent(
    tmp_path, capfd
) -> None:
    """Manual prompts and worker output never bypass the parent process."""

    worker = tmp_path / "interactive_worker.py"
    worker.write_text(
        "\n".join(
            (
                "import json",
                "import os",
                "protocol_fd = int(os.environ['HSM_PROFILER_PROTOCOL_FD'])",
                "input_fd = int(os.environ['HSM_PROFILER_INPUT_FD'])",
                "protocol = os.fdopen(protocol_fd, 'w', encoding='utf-8', "
                "buffering=1)",
                "responses = os.fdopen(input_fd, 'r', encoding='utf-8')",
                "print('worker stdout')",
                "os.write(2, b'worker stderr\\n')",
                "protocol.write(json.dumps({'version': 1, "
                "'kind': 'input_request', 'prompt': 'Action: '}) + '\\n')",
                "response = json.loads(responses.readline())['value']",
                "protocol.write(json.dumps({'version': 1, 'kind': 'result', "
                "'report': f'action={response}\\n'}) + '\\n')",
                "protocol.write(json.dumps({'version': 1, 'kind': 'exit'}) + " "'\\n')",
                "protocol.close()",
                "responses.close()",
            )
        ),
        encoding="utf-8",
    )
    prompts = []

    result = supervise_profile_worker(
        (sys.executable, str(worker)),
        input_fn=lambda prompt: prompts.append(prompt) or "7",
    )

    captured = capfd.readouterr()
    assert result.success
    assert result.report == "action=7\n"
    assert result.worker_stdout == "worker stdout\n"
    assert result.worker_stderr == "worker stderr\n"
    assert prompts == ["Action: "]
    assert captured.out == ""
    assert captured.err == ""


def test_supervised_worker_keeps_supervising_while_manual_input_blocks(
    tmp_path, capsys
) -> None:
    """Manual input cannot suspend heartbeats or the whole-command timeout."""

    worker = tmp_path / "blocked_input_worker.py"
    worker.write_text(
        "\n".join(
            (
                "import json",
                "import os",
                "import time",
                "protocol_fd = int(os.environ['HSM_PROFILER_PROTOCOL_FD'])",
                "input_fd = int(os.environ['HSM_PROFILER_INPUT_FD'])",
                "protocol = os.fdopen(protocol_fd, 'w', encoding='utf-8', "
                "buffering=1)",
                "responses = os.fdopen(input_fd, 'r', encoding='utf-8')",
                "protocol.write(json.dumps({'version': 1, "
                "'kind': 'input_request', 'prompt': 'Action: '}) + '\\n')",
                "responses.readline()",
                "time.sleep(60)",
            )
        ),
        encoding="utf-8",
    )
    started = time.monotonic()

    result = supervise_profile_worker(
        (sys.executable, str(worker)),
        input_fn=lambda prompt: time.sleep(1.0) or "7",
        timeout_seconds=0.15,
        heartbeat_interval_seconds=0.03,
        sample_interval_seconds=0.01,
        termination_grace_seconds=0.05,
    )

    elapsed = time.monotonic() - started
    output = capsys.readouterr()
    assert not result.success
    assert result.failure_kind is ProfileWorkerFailureKind.RESOURCE_LIMIT
    assert "wall-time ceiling exceeded" in result.report
    assert "HSM PROFILER HEARTBEAT" in output.out
    assert elapsed < 0.75


def test_supervised_worker_rejects_out_of_order_phases(tmp_path) -> None:
    """Phase transitions are validated without parsing human-readable logs."""

    worker = tmp_path / "out_of_order_worker.py"
    worker.write_text(
        "\n".join(
            (
                "import json",
                "import os",
                "fd = int(os.environ['HSM_PROFILER_PROTOCOL_FD'])",
                "stream = os.fdopen(fd, 'w', encoding='utf-8', buffering=1)",
                "def send(payload):",
                "    stream.write(json.dumps({'version': 1, **payload}) + '\\n')",
                "send({'kind': 'phase', 'phase': 'compilation'})",
                "send({'kind': 'phase', 'phase': 'lowering'})",
                "stream.close()",
            )
        ),
        encoding="utf-8",
    )

    result = supervise_profile_worker((sys.executable, str(worker)))

    assert not result.success
    assert result.failure_kind is ProfileWorkerFailureKind.MALFORMED_PROTOCOL
    assert "out of order" in result.report


def test_supervised_worker_times_out_with_heartbeat_and_complete_diagnostic(
    tmp_path, capsys
) -> None:
    """Whole-command timeout stops a worker without publishing its partial result."""

    worker = tmp_path / "timeout_worker.py"
    worker.write_text(
        "\n".join(
            (
                "import json",
                "import os",
                "import sys",
                "import time",
                "fd = int(os.environ['HSM_PROFILER_PROTOCOL_FD'])",
                "stream = os.fdopen(fd, 'w', encoding='utf-8', buffering=1)",
                "stream.write(json.dumps({'version': 1, 'kind': 'phase', "
                "'phase': 'compilation'}) + '\\n')",
                "sys.stderr.write('worker error\\n')",
                "sys.stderr.flush()",
                "time.sleep(60)",
            )
        ),
        encoding="utf-8",
    )
    command_started = time.monotonic()

    result = supervise_profile_worker(
        (sys.executable, str(worker)),
        timeout_seconds=0.3,
        heartbeat_interval_seconds=0.05,
        sample_interval_seconds=0.01,
        termination_grace_seconds=0.05,
        command_started=command_started,
    )

    output = capsys.readouterr()
    assert not result.success
    assert result.failure_kind is ProfileWorkerFailureKind.RESOURCE_LIMIT
    assert result.report.startswith("HSM PROFILER SUPERVISOR\n")
    assert "Stop Reason: wall-time ceiling exceeded" in result.report
    assert "Active Phase: compilation" in result.report
    assert "Configured Limit: 0.300 s" in result.report
    assert "Elapsed Time:" in result.report
    assert "Current Process-Tree Memory:" in result.report
    assert "Peak Process-Tree Memory:" in result.report
    assert "Process-Tree Size:" in result.report
    assert "Worker Exit State:" in result.report
    assert "Termination Actions:" in result.report
    assert "Phase History: compilation" in result.report
    assert "Per-Phase Observations:" in result.report
    assert "compilation(samples=" in result.report
    assert "Captured Worker Errors: 13 bytes captured" in result.report
    assert "worker error" not in result.report
    assert result.worker_exit_code != 0
    assert "phase=compilation" in output.out
    assert "elapsed=" in output.out
    assert "memory=" in output.out
    assert output.err == ""


def test_supervisor_clears_stage_attribution_after_shared_execution(
    tmp_path, capfd
) -> None:
    """Post-HSM work is not attributed to the last completed shared stage."""

    worker = tmp_path / "post_stage_worker.py"
    worker.write_text(
        "\n".join(
            (
                "import json",
                "import os",
                "import time",
                "fd = int(os.environ['HSM_PROFILER_PROTOCOL_FD'])",
                "stream = os.fdopen(fd, 'w', encoding='utf-8', buffering=1)",
                "def send(payload):",
                "    stream.write(json.dumps({'version': 1, **payload}) + '\\n')",
                "send({'kind': 'phase', 'phase': 'startup'})",
                "send({'kind': 'phase', 'phase': 'evaluation'})",
                *(
                    "send({'kind': 'stage', "
                    f"'stage': '{stage.value}', 'phase': '{phase.value}'"
                    "})"
                    for stage in HSMExecutionStage
                    for phase in HSMExecutionPhase
                ),
                "send({'kind': 'phase', 'phase': 'synchronization'})",
                "send({'kind': 'phase', 'phase': 'report_materialization'})",
                "time.sleep(60)",
            )
        ),
        encoding="utf-8",
    )

    result = supervise_profile_worker(
        (sys.executable, str(worker)),
        timeout_seconds=0.15,
        heartbeat_interval_seconds=0.03,
        sample_interval_seconds=0.01,
        termination_grace_seconds=0.05,
    )

    output = capfd.readouterr()
    report_heartbeat = next(
        line
        for line in output.out.splitlines()
        if "phase=report_materialization" in line
    )
    assert "[" not in report_heartbeat
    assert "Active Phase: report_materialization" in result.report
    assert "[exact_solving_result_projection:synchronization]" not in result.report


def test_supervised_worker_timeout_is_not_delayed_by_sampling_interval(
    tmp_path,
) -> None:
    """The wall-time ceiling remains hard when sampling is less frequent."""

    worker = tmp_path / "slow_sampling_worker.py"
    worker.write_text("import time\ntime.sleep(60)\n", encoding="utf-8")
    started = time.monotonic()

    result = supervise_profile_worker(
        (sys.executable, str(worker)),
        timeout_seconds=0.15,
        heartbeat_interval_seconds=1.0,
        sample_interval_seconds=2.0,
        termination_grace_seconds=0.05,
    )

    elapsed = time.monotonic() - started
    assert result.failure_kind is ProfileWorkerFailureKind.RESOURCE_LIMIT
    assert "wall-time ceiling exceeded" in result.report
    assert elapsed < 0.75


def test_supervised_worker_stops_at_combined_memory_ceiling(tmp_path) -> None:
    """The default-safe boundary treats worker RSS as a hard combined ceiling."""

    worker = tmp_path / "memory_worker.py"
    worker.write_text(
        "\n".join(
            (
                "import json",
                "import os",
                "import time",
                "fd = int(os.environ['HSM_PROFILER_PROTOCOL_FD'])",
                "stream = os.fdopen(fd, 'w', encoding='utf-8', buffering=1)",
                "stream.write(json.dumps({'version': 1, 'kind': 'phase', "
                "'phase': 'lowering'}) + '\\n')",
                "payload = bytearray(8 * 1024 * 1024)",
                "time.sleep(60)",
            )
        ),
        encoding="utf-8",
    )

    result = supervise_profile_worker(
        (sys.executable, str(worker)),
        memory_limit_bytes=1,
        timeout_seconds=2.0,
        heartbeat_interval_seconds=1.0,
        sample_interval_seconds=0.01,
        termination_grace_seconds=0.05,
    )

    assert not result.success
    assert result.failure_kind is ProfileWorkerFailureKind.RESOURCE_LIMIT
    assert "Stop Reason: combined-memory ceiling exceeded" in result.report
    assert "Configured Limit: 1 bytes" in result.report
    assert "Peak Process-Tree Memory:" in result.report
    assert "Result: OK" not in result.report


def test_supervised_worker_aggregates_descendant_memory_at_the_ceiling(
    tmp_path,
) -> None:
    """Worker and child RSS are added before applying the memory ceiling."""

    worker = tmp_path / "aggregate_memory_worker.py"
    root_rss_path = tmp_path / "root-rss"
    child_rss_path = tmp_path / "child-rss"
    memory_limit_bytes = 50 * 1024**2
    child_program = "\n".join(
        (
            "import signal",
            "import sys",
            "import time",
            "from pathlib import Path",
            "import psutil",
            "signal.signal(signal.SIGTERM, signal.SIG_IGN)",
            "payload = []",
            "process = psutil.Process()",
            "while process.memory_info().rss < 44 * 1024**2:",
            "    payload.append(bytearray(1024**2))",
            "    Path(sys.argv[1]).write_text(",
            "        str(process.memory_info().rss), encoding='utf-8'",
            "    )",
            "    time.sleep(0.02)",
            "time.sleep(60)",
        )
    )
    worker.write_text(
        "\n".join(
            (
                "import json",
                "import os",
                "from pathlib import Path",
                "import psutil",
                "import subprocess",
                "import sys",
                "import time",
                "Path(sys.argv[1]).write_text(",
                "    str(psutil.Process().memory_info().rss), encoding='utf-8'",
                ")",
                f"subprocess.Popen([sys.executable, '-c', {child_program!r}, "
                "sys.argv[2]])",
                "fd = int(os.environ['HSM_PROFILER_PROTOCOL_FD'])",
                "stream = os.fdopen(fd, 'w', encoding='utf-8', buffering=1)",
                "stream.write(json.dumps({'version': 1, 'kind': 'phase', "
                "'phase': 'evaluation'}) + '\\n')",
                "time.sleep(60)",
            )
        ),
        encoding="utf-8",
    )

    result = supervise_profile_worker(
        (
            sys.executable,
            str(worker),
            str(root_rss_path),
            str(child_rss_path),
        ),
        memory_limit_bytes=memory_limit_bytes,
        timeout_seconds=3.0,
        sample_interval_seconds=0.01,
        termination_grace_seconds=0.05,
    )

    root_rss = int(root_rss_path.read_text(encoding="utf-8"))
    child_rss = int(child_rss_path.read_text(encoding="utf-8"))
    assert root_rss < memory_limit_bytes
    assert child_rss < memory_limit_bytes
    assert root_rss + child_rss > memory_limit_bytes
    assert result.failure_kind is ProfileWorkerFailureKind.RESOURCE_LIMIT
    assert "combined-memory ceiling exceeded" in result.report
    assert "Process-Tree Size: 2" in result.report


def test_supervised_worker_honors_graceful_process_group_exit(tmp_path) -> None:
    """A cooperative worker exits during the bounded graceful-stop window."""

    worker = tmp_path / "graceful_worker.py"
    worker.write_text(
        "\n".join(
            (
                "import json",
                "import os",
                "import signal",
                "import sys",
                "import time",
                "signal.signal(signal.SIGTERM, lambda signum, frame: sys.exit(0))",
                "fd = int(os.environ['HSM_PROFILER_PROTOCOL_FD'])",
                "stream = os.fdopen(fd, 'w', encoding='utf-8', buffering=1)",
                "stream.write(json.dumps({'version': 1, 'kind': 'phase', "
                "'phase': 'synchronization'}) + '\\n')",
                "time.sleep(60)",
            )
        ),
        encoding="utf-8",
    )

    result = supervise_profile_worker(
        (sys.executable, str(worker)),
        timeout_seconds=0.3,
        heartbeat_interval_seconds=1.0,
        sample_interval_seconds=0.01,
        termination_grace_seconds=0.2,
    )

    assert not result.success
    assert result.worker_exit_code == 0
    assert "sent SIGTERM to worker process group" in result.report
    assert "SIGKILL" not in result.report
    assert "Worker Exit State: status 0" in result.report


def test_supervised_worker_force_stops_and_reaps_descendant_process_tree(
    tmp_path,
) -> None:
    """A descendant cannot escape accounting or a forced supervised stop."""

    worker = tmp_path / "stubborn_tree_worker.py"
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
                "import signal",
                "import subprocess",
                "import sys",
                "import time",
                "signal.signal(signal.SIGTERM, signal.SIG_IGN)",
                f"child = subprocess.Popen([sys.executable, '-c', {child_program!r}])",
                "Path(sys.argv[1]).write_text(str(child.pid), encoding='utf-8')",
                "fd = int(os.environ['HSM_PROFILER_PROTOCOL_FD'])",
                "stream = os.fdopen(fd, 'w', encoding='utf-8', buffering=1)",
                "stream.write(json.dumps({'version': 1, 'kind': 'phase', "
                "'phase': 'evaluation'}) + '\\n')",
                "time.sleep(60)",
            )
        ),
        encoding="utf-8",
    )

    result = supervise_profile_worker(
        (sys.executable, str(worker), str(child_pid_path)),
        timeout_seconds=0.5,
        heartbeat_interval_seconds=1.0,
        sample_interval_seconds=0.01,
        termination_grace_seconds=0.05,
    )

    child_pid = int(child_pid_path.read_text(encoding="utf-8"))
    assert not result.success
    assert "Process-Tree Size: 2" in result.report
    assert "sent SIGTERM to worker process group" in result.report
    assert "sent SIGKILL to surviving worker process group" in result.report
    assert not psutil.pid_exists(child_pid)
    with pytest.raises(ProcessLookupError):
        os.kill(child_pid, 0)


def test_supervised_worker_cleans_up_descendant_after_orderly_result(
    tmp_path,
) -> None:
    """An orderly worker result cannot leave a helper process orphaned."""

    worker = tmp_path / "orderly_orphan_worker.py"
    child_pid_path = tmp_path / "orderly-child.pid"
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
                "stream.write(json.dumps({'version': 1, 'kind': 'phase', "
                "'phase': 'startup'}) + '\\n')",
                "time.sleep(0.15)",
                "stream.write(json.dumps({'version': 1, 'kind': 'result', "
                "'report': 'complete\\n'}) + '\\n')",
                "stream.write(json.dumps({'version': 1, 'kind': 'exit'}) + '\\n')",
                "stream.close()",
            )
        ),
        encoding="utf-8",
    )

    result = supervise_profile_worker(
        (sys.executable, str(worker), str(child_pid_path)),
        timeout_seconds=2.0,
        sample_interval_seconds=0.01,
        termination_grace_seconds=0.05,
    )

    child_pid = int(child_pid_path.read_text(encoding="utf-8"))
    try:
        assert result.success
        assert not psutil.pid_exists(child_pid)
    finally:
        if psutil.pid_exists(child_pid):
            child = psutil.Process(child_pid)
            child.kill()
            child.wait(timeout=1.0)


def test_worker_config_round_trip_preserves_all_public_argument_meaning() -> None:
    """Cross-process transport preserves traversal precedence and coordinates."""

    config = ProfileConfig(
        run_seed=1300,
        game_index=7,
        replay_boundary=2,
        policy_path=Path("/models/policy"),
        config_path=Path("/models/config.yaml"),
        model_seed=9,
        preset_action_ids=(5, 6),
        manual=True,
        detail=True,
        num_players=4,
    )

    decoded = decode_profile_config(encode_profile_config(config))
    command = hsm_profile._profile_worker_command(config)

    assert decoded == config
    assert resolve_traversal_source(decoded) is TraversalSource.POLICY
    assert command[1:3] == (
        "-m",
        "obl.obl_train.conventions.h_group.profile_worker",
    )
    assert decode_profile_config(command[3]) == config


def test_installed_command_routes_supervised_success_to_stdout(
    tmp_path, monkeypatch, capsys
) -> None:
    """The installed parent prints only a completed worker result."""

    worker = tmp_path / "installed_success_worker.py"
    worker.write_text(
        "\n".join(
            (
                "import json",
                "import os",
                "fd = int(os.environ['HSM_PROFILER_PROTOCOL_FD'])",
                "stream = os.fdopen(fd, 'w', encoding='utf-8', buffering=1)",
                "def send(payload):",
                "    stream.write(json.dumps({'version': 1, **payload}) + '\\n')",
                "send({'kind': 'phase', 'phase': 'startup'})",
                "send({'kind': 'result', 'report': 'supervised report\\n'})",
                "send({'kind': 'exit'})",
                "stream.close()",
            )
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        hsm_profile,
        "_profile_worker_command",
        lambda config: (sys.executable, str(worker)),
    )

    exit_status = main(("--preset-actions", ""))

    output = capsys.readouterr()
    assert exit_status == 0
    assert output.out.startswith("supervised report\n")
    assert "\nSUPERVISION\n" in output.out
    assert "Memory Ceiling: 8.000 GiB" in output.out
    assert "Wall-Time Ceiling: 120.000 s" in output.out
    assert "Heartbeat Interval: 5.000 s" in output.out
    assert "Sampling Interval: 0.250 s" in output.out
    assert "Termination Grace: 2.000 s" in output.out
    assert "Whole-Command Elapsed:" in output.out
    assert "Peak Process-Tree Memory:" in output.out
    assert "Peak Process-Tree Size:" in output.out
    assert "PHASE RESOURCE OBSERVATIONS" in output.out
    assert "Phase" in output.out
    assert "Duration" in output.out
    assert "Peak Memory" in output.out
    assert "Peak Processes" in output.out
    assert "Startup" in output.out
    assert "Preparation" in output.out
    assert "Lowering" in output.out
    assert "JAX / XLA Compilation" in output.out
    assert "Evaluation" in output.out
    assert "Synchronization" in output.out
    assert "Report Materialization" in output.out
    assert "Slowest Supervised Phase:" in output.out
    assert output.err == ""


def test_installed_command_settles_live_pipeline_above_the_stable_report(
    tmp_path, monkeypatch
) -> None:
    """The interactive grid is additive to report and supervision output."""

    worker = tmp_path / "installed_live_worker.py"
    worker.write_text(
        "\n".join(
            (
                "import json",
                "import os",
                "fd = int(os.environ['HSM_PROFILER_PROTOCOL_FD'])",
                "stream = os.fdopen(fd, 'w', encoding='utf-8', buffering=1)",
                "def send(payload):",
                "    stream.write(json.dumps({'version': 1, **payload}) + '\\n')",
                "send({'kind': 'phase', 'phase': 'startup'})",
                "send({'kind': 'phase', 'phase': 'preparation'})",
                "send({'kind': 'phase', 'phase': 'traversal'})",
                "send({'kind': 'phase', 'phase': 'report_materialization'})",
                "send({'kind': 'result', 'report': "
                "'HSM PROFILER\\nResult: OK\\n\\nTIMING\\nStartup: 0.079 s\\n', "
                "'timings': {'startup': 0.079, 'preparation': 1.128, "
                "'traversal': 0.0, 'lowering': 8.808, "
                "'compilation': 14.869, 'evaluation': 0.013, "
                "'synchronization': 5.044, 'materialization': 0.016}})",
                "send({'kind': 'exit'})",
                "stream.close()",
            )
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        hsm_profile,
        "_profile_worker_command",
        lambda config: (sys.executable, str(worker)),
    )
    output = _TtyStringIO()
    monkeypatch.setenv("TERM", "xterm-256color")
    monkeypatch.setattr(sys, "stdout", output)

    exit_status = main(("--preset-actions", ""))

    text = output.getvalue()
    assert exit_status == 0
    assert text.index("HSM Profiler\n\nPipeline\n") < text.index("HSM PROFILER\n")
    assert text.index("HSM PROFILER\n") < text.index("\nSUPERVISION\n")
    assert "\033[32mOK\033[0m Startup" in text
    assert "Host Report Materialization" in text


def test_installed_command_routes_supervised_failure_to_stderr(
    tmp_path, monkeypatch, capsys
) -> None:
    """Only the parent chooses failure output and the final process status."""

    worker = tmp_path / "installed_failure_worker.py"
    worker.write_text(
        "\n".join(
            (
                "import json",
                "import os",
                "import sys",
                "fd = int(os.environ['HSM_PROFILER_PROTOCOL_FD'])",
                "stream = os.fdopen(fd, 'w', encoding='utf-8', buffering=1)",
                "sys.stderr.write('private Physical Card Identity\\n')",
                "def send(payload):",
                "    stream.write(json.dumps({'version': 1, **payload}) + '\\n')",
                "send({'kind': 'phase', 'phase': 'startup'})",
                "send({'kind': 'failure', 'failure_type': 'hsm_evaluation', "
                "'report': 'typed failure\\n'})",
                "send({'kind': 'exit'})",
                "stream.close()",
            )
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        hsm_profile,
        "_profile_worker_command",
        lambda config: (sys.executable, str(worker)),
    )

    exit_status = main(("--preset-actions", ""))

    output = capsys.readouterr()
    assert exit_status == 1
    assert output.out == ""
    assert output.err.startswith(
        "typed failure\nSUPERVISION FAILURE EVIDENCE\n"
    )
    assert "Captured Worker Errors: 31 bytes captured" in output.err
    assert "private Physical Card Identity" not in output.err


def test_installed_command_applies_supervisor_arguments(
    tmp_path, monkeypatch, capsys
) -> None:
    """Parsed operational limits control the real installed-command supervisor."""

    worker = tmp_path / "limited_worker.py"
    worker.write_text(
        "\n".join(
            (
                "import json",
                "import os",
                "import sys",
                "import time",
                "fd = int(os.environ['HSM_PROFILER_PROTOCOL_FD'])",
                "stream = os.fdopen(fd, 'w', encoding='utf-8', buffering=1)",
                "sys.stderr.write('hidden Physical Card Identity: red five\\n')",
                "stream.write(json.dumps({'version': 1, 'kind': 'phase', "
                "'phase': 'startup'}) + '\\n')",
                "stream.write(json.dumps({'version': 1, 'kind': 'exception', "
                "'exception_type': 'RuntimeError', "
                "'message': 'hidden Physical Card Identity: red five', "
                "'traceback': 'private traceback: red five'}) + '\\n')",
                "time.sleep(1)",
            )
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        hsm_profile,
        "_profile_worker_command",
        lambda config: (sys.executable, str(worker)),
    )

    exit_status = main(
        (
            "--preset-actions",
            "",
            "--timeout-seconds",
            "0.3",
            "--heartbeat-interval-seconds",
            "0.05",
            "--sample-interval-seconds",
            "0.01",
            "--termination-grace-seconds",
            "0.05",
        )
    )

    output = capsys.readouterr()
    assert exit_status == 1
    assert "HSM PROFILER SUPERVISOR" in output.err
    assert "wall-time ceiling exceeded" in output.err
    assert "Exception Details: RuntimeError; message=" in output.err
    assert "traceback=" in output.err
    assert "Captured Worker Errors:" in output.err
    assert "red five" not in output.err
    assert "Physical Card Identity" not in output.err
    assert output.out
    assert all(
        line.startswith("HSM PROFILER HEARTBEAT") for line in output.out.splitlines()
    )
    assert "Result:" not in output.out


def test_profile_coordinates_are_reproducible_and_require_a_traversal_source() -> None:
    """Run coordinates default to zero and resolve one stable Game Seed."""

    config = ProfileConfig(preset_action_ids=(5,))

    assert config.run_seed == 0
    assert config.game_index == 0
    assert config.replay_boundary == 0
    assert config.game_seed == 0

    assert ProfileConfig(run_seed=1300, game_index=7, manual=True).game_seed == 1307
    with pytest.raises(ValueError, match="non-negative"):
        ProfileConfig(run_seed=-1, manual=True)
    with pytest.raises(ValueError, match="traversal source"):
        ProfileConfig()


def test_traversal_source_precedence_is_policy_then_preset_then_manual() -> None:
    """Supplying fallback sources never changes the selected higher priority."""

    assert (
        resolve_traversal_source(
            ProfileConfig(
                policy_path=Path("/policy"),
                preset_action_ids=(5,),
                manual=True,
            )
        )
        is TraversalSource.POLICY
    )
    assert (
        resolve_traversal_source(ProfileConfig(preset_action_ids=(5,), manual=True))
        is TraversalSource.PRESET
    )
    assert (
        resolve_traversal_source(ProfileConfig(manual=True)) is TraversalSource.MANUAL
    )


class _CountingProfileImplementation(ArchiveReplaySpine):
    """Return a shaped result while recording the public evaluation call."""

    def __init__(self) -> None:
        super().__init__()
        self.archives = []
        self.requests = []
        self.transition_counts = []

    def evaluate_hsm(
        self,
        archive,
        request,
        *,
        output_mode,
        selected_action_id,
    ):
        assert isinstance(output_mode, FullDiagnosticMode)
        assert selected_action_id is None
        self.archives.append(archive)
        self.requests.append(request)
        self.transition_counts.append(int(archive.transition_count))
        result = empty_hsm_result(
            generation_id=archive.generation_id,
            request=request,
        )
        computation = empty_full_diagnostic_computation(result)
        computation = computation.replace(
            result=result.replace(
                solver_diagnostics=result.solver_diagnostics.replace(
                    retained_interpretation_count=jnp.asarray(1, dtype=jnp.int32)
                )
            ),
            diagnoses=computation.diagnoses.replace(
                count=jnp.asarray(1, dtype=jnp.int32),
                valid=computation.diagnoses.valid.at[0].set(True),
            ),
        )
        return full_diagnostic_outcome(computation, request)


@pytest.mark.jax
def test_runner_traverses_then_evaluates_exactly_once_at_requested_boundary() -> None:
    """Traversal records authority-accepted actions without earlier HSM calls."""

    implementation = _CountingProfileImplementation()

    run = run_profile(
        ProfileConfig(replay_boundary=1, preset_action_ids=(5,)),
        implementation=implementation,
    )

    assert run.success
    assert implementation.transition_counts == [1]
    assert len(implementation.requests) == 1
    request = implementation.requests[0]
    assert int(request.target_boundary) == 1
    assert int(request.evidence_boundary) == 1
    assert int(request.perspective_player) == 1
    assert bool(request.legal_action_mask[5])
    assert run.report.startswith("HSM PROFILER\n")
    assert [
        line for line in run.report.splitlines() if line in {"RUN", "TIMING", "WORK"}
    ] == ["RUN", "TIMING", "WORK"]


@pytest.mark.jax
def test_runner_exposes_the_authoritative_timings_rendered_in_its_report() -> None:
    """Live progress can freeze the exact durations later shown in TIMING."""

    clock_values = iter(
        (
            0,
            1_000_000_000,
            3_000_000_000,
            6_000_000_000,
            10_000_000_000,
            15_000_000_000,
            21_000_000_000,
            29_000_000_000,
        )
    )

    run = run_profile(
        ProfileConfig(replay_boundary=0, preset_action_ids=()),
        implementation=_CountingProfileImplementation(),
        clock_ns=lambda: next(clock_values),
    )

    assert run.timings == {
        "startup": 1.0,
        "preparation": 2.0,
        "traversal": 3.0,
        "lowering": None,
        "compilation": None,
        "evaluation": 5.0,
        "synchronization": 6.0,
        "materialization": 8.0,
    }
    for expected_row in (
        "Startup: 1.000 s",
        "Preparation: 2.000 s",
        "Traversal: 3.000 s",
        "Lowering: n/a",
        "JAX / XLA Compilation: n/a",
        "Single Evaluation: 5.000 s",
        "Final Synchronization: 6.000 s",
        "Host Report Materialization: 8.000 s",
    ):
        assert expected_row in run.report


@pytest.mark.jax
def test_runner_evaluates_from_next_actor_seat_and_reports_roster_player() -> None:
    """A shuffled Seat Order never substitutes a Roster Player for a Seat ID."""

    implementation = _CountingProfileImplementation()

    run = run_profile(
        ProfileConfig(run_seed=0, replay_boundary=0, preset_action_ids=()),
        implementation=implementation,
    )

    assert run.success
    assert int(implementation.requests[0].perspective_player) == 0
    assert "Acting Roster Player: 1" in run.report


@pytest.mark.jax
def test_illegal_preset_action_fails_without_substitution_or_hsm_output() -> None:
    """Authority illegality preserves timings and publishes no partial work."""

    implementation = _CountingProfileImplementation()

    run = run_profile(
        ProfileConfig(replay_boundary=1, preset_action_ids=(0,)),
        implementation=implementation,
    )

    assert not run.success
    assert implementation.requests == []
    assert "Result: FAILED" in run.report
    assert "Failure: TRAVERSAL_ILLEGAL_ACTION" in run.report
    assert "Canonical Action ID 0 is not authority-legal" in run.report
    assert "TIMING\n" in run.report
    assert "\nWORK\n" not in run.report
    assert "deck" not in run.report.lower()
    assert "identity" not in run.report.lower()


def test_command_uses_the_prd_interface_and_rejects_invalid_presets() -> None:
    """The installed process contract preserves reproducible policy coordinates."""

    config = parse_profile_args(
        (
            "--run-seed",
            "9",
            "--game-index",
            "4",
            "--turn",
            "2",
            "--policy",
            "/models/run",
            "--config",
            "/models/config.yaml",
            "--model-seed",
            "7",
            "--preset-actions",
            "5,6",
            "--manual-actions",
            "--detail",
        )
    )

    assert config.game_seed == 13
    assert config.replay_boundary == 2
    assert config.policy_path == Path("/models/run")
    assert config.config_path == Path("/models/config.yaml")
    assert config.model_seed == 7
    assert config.preset_action_ids == (5, 6)
    assert config.manual
    assert config.detail
    with pytest.raises(SystemExit):
        parse_profile_args(())
    with pytest.raises(SystemExit):
        parse_profile_args(("--replay-boundary", "1", "--preset-actions", "5,6"))
    boundary_zero = parse_profile_args(("--turn", "0", "--preset-actions", ""))
    assert boundary_zero.replay_boundary == 0
    assert boundary_zero.preset_action_ids == ()
    alias = parse_profile_args(("--replay-boundary", "1", "--manual-actions"))
    assert alias.replay_boundary == 1


def test_command_defaults_every_profiler_run_to_safe_observable_limits(
    capsys,
) -> None:
    """The installed command documents and applies every operational default."""

    config = parse_profile_args(("--preset-actions", ""))

    assert config.memory_limit_bytes == 8 * 1024**3
    assert config.timeout_seconds == 120.0
    assert config.heartbeat_interval_seconds == 5.0
    assert config.sample_interval_seconds == 0.25
    assert config.termination_grace_seconds == 2.0
    assert not config.timeline
    assert config.timeline_directory is None

    with pytest.raises(SystemExit) as exit_info:
        parse_profile_args(("--help",))

    assert exit_info.value.code == 0
    help_output = capsys.readouterr().out
    compact_help = " ".join(help_output.split())
    assert "default: 8 GiB" in compact_help
    assert "default: 120 seconds" in compact_help
    assert "default: 5 seconds" in compact_help
    assert "default: 0.25 seconds" in compact_help
    assert "default: 2 seconds" in compact_help
    assert "disabled by default" in compact_help
    assert "default when enabled: hsm-profiler-timeline" in compact_help

    timeline_config = parse_profile_args(("--preset-actions", "", "--timeline"))
    assert timeline_config.timeline
    assert timeline_config.timeline_directory == Path("hsm-profiler-timeline")


@pytest.mark.parametrize("value", ("nan", "inf", "-inf"))
def test_command_rejects_non_finite_supervision_controls(value) -> None:
    """Operational timing controls must remain finite to preserve supervision."""

    with pytest.raises(SystemExit):
        parse_profile_args(
            (
                "--preset-actions",
                "",
                "--timeout-seconds",
                value,
            )
        )


def test_command_help_uses_hsm_profiler_name(capsys) -> None:
    """The installed command exposes only the current public name."""

    with pytest.raises(SystemExit) as exit_info:
        parse_profile_args(("--help",))

    assert exit_info.value.code == 0
    help_output = capsys.readouterr().out
    assert help_output.startswith("usage: hsm-profiler ")


@pytest.mark.jax
def test_command_initialization_failure_exits_unsuccessfully(tmp_path, capsys) -> None:
    """Policy initialization failure still emits a compact process report."""

    exit_status = main(("--policy", str(tmp_path)))

    output = capsys.readouterr().err
    assert exit_status == 1
    assert output.startswith("HSM PROFILER\n")
    assert "Result: FAILED" in output
    assert "Failure: INITIALIZATION" in output
    assert str(tmp_path) not in output
    assert "\nWORK\n" not in output


@pytest.mark.jax
def test_early_authority_terminal_stops_before_the_requested_boundary() -> None:
    """A terminal game is never reset or extended to manufacture a boundary."""

    implementation = _CountingProfileImplementation()

    run = run_profile(
        ProfileConfig(replay_boundary=4, preset_action_ids=(5, 5, 5, 5)),
        implementation=implementation,
    )

    assert not run.success
    assert implementation.requests == []
    assert "Failure: EARLY_TERMINAL" in run.report
    assert "requested Replay Boundary 4" in run.report
    assert "\nWORK\n" not in run.report


@pytest.mark.jax
def test_manual_traversal_reprompts_until_an_authority_legal_action() -> None:
    """Manual input cannot bypass parsing or the authority legal-action mask."""

    implementation = _CountingProfileImplementation()
    answers = iter(("not-an-action", "0", "5"))
    prompts = []

    run = run_profile(
        ProfileConfig(replay_boundary=1, manual=True),
        implementation=implementation,
        input_fn=lambda prompt: prompts.append(prompt) or next(answers),
    )

    assert run.success
    assert len(prompts) == 3
    assert all("5=P0" in prompt for prompt in prompts)
    assert implementation.transition_counts == [1]
    assert "Traversal Source: manual" in run.report


@pytest.mark.jax
def test_policy_traversal_loads_once_and_preserves_the_selected_action() -> None:
    """A trained-policy source acts through the repository inference boundary."""

    class _Decision:
        action_index = 5
        hidden_state = "advanced"

    class _Policy:
        def __init__(self) -> None:
            self.initialized = 0
            self.calls = []

        def initial_hidden_state(self, *, batch_size):
            assert batch_size == 1
            self.initialized += 1
            return f"hidden-{self.initialized}"

        def greedy_action(self, **kwargs):
            self.calls.append(kwargs)
            return _Decision()

    implementation = _CountingProfileImplementation()
    policy = _Policy()
    loaded_paths = []

    run = run_profile(
        ProfileConfig(
            replay_boundary=1,
            policy_path=Path("/models/reproducible-policy"),
            config_path=Path("/models/eval.yaml"),
            model_seed=3,
            preset_action_ids=(0,),
            manual=True,
        ),
        implementation=implementation,
        policy_loader=lambda path, **options: loaded_paths.append((path, options))
        or policy,
    )

    assert run.success
    assert loaded_paths == [
        (
            Path("/models/reproducible-policy"),
            {
                "config_path": Path("/models/eval.yaml"),
                "model_seed": 3,
            },
        )
    ]
    assert policy.initialized == 2
    assert len(policy.calls) == 1
    assert implementation.transition_counts == [1]
    assert "Traversal Source: policy" in run.report


def test_measurement_counter_saturates_and_renders_an_overflow_lower_bound() -> None:
    """Profiling overflow cannot wrap into a deceptively small work count."""

    counter = MeasurementCounter(UINT32_MAX - 1).add(5)

    assert counter.value == UINT32_MAX
    assert counter.overflowed
    assert counter.render() == f">= {UINT32_MAX}"
    assert counter.add(1).render() == f">= {UINT32_MAX}"


def test_success_report_attributes_professional_stage_and_solver_measurements() -> None:
    """Supplied measurements produce nested, denominator-labelled attribution."""

    work = replace(
        hsm_profile_instrumentation.unavailable_work_measurements(
            evaluation_invocations=1
        ),
        branches=MeasurementCounter(4),
        completed_branches=MeasurementCounter(3),
        impossible_children=MeasurementCounter(1),
        solver_decisions=MeasurementCounter(7),
        completed_interpretations=MeasurementCounter(3),
        distinct_physical_guards=MeasurementCounter(2),
    )
    report = hsm_profile._format_success_report(
        ProfileConfig(
            replay_boundary=0,
            preset_action_ids=(),
            timeline=True,
            timeline_directory=Path("requested-timeline"),
        ),
        acting_roster_player=1,
        timings={
            "startup": 0.1,
            "preparation": 0.2,
            "traversal": 0.3,
            "lowering": 0.4,
            "compilation": 0.5,
            "evaluation": 0.6,
            "synchronization": 0.7,
        },
        report_materialization_seconds=0.8,
        work=work,
        stage_measurements=(),
        shared_stage_timings=(
            HSMStageTiming(
                stage=HSMExecutionStage.EXACT_SOLVING_RESULT_PROJECTION,
                lowering_seconds=0.001,
                compilation_seconds=0.002,
                evaluation_seconds=0.008,
                synchronization_seconds=0.004,
            ),
        ),
        cache_state="not reused",
        timeline_path=Path("requested-timeline/perfetto_trace.json.gz"),
    )

    assert "Timeline: requested-timeline/perfetto_trace.json.gz" in report
    assert "JAX / XLA Compilation: 0.500 s" in report
    assert "SHARED HSM STAGE LIFECYCLE" in report
    assert "PROGRAM CONSTRUCTION" in report
    assert "INVARIANTS & MISTAKEN ACTION FIXED POINT" in report
    assert "BACKWARDS SLICING" in report
    assert "PROPAGATION & CANONICALIZATION" in report
    assert "EXACT SOLVER" in report
    assert "KNOWLEDGE FRAME & CARDINALITY" in report
    assert "COPY-FEASIBILITY MATCHING" in report
    assert "COMPLETED-STATE REUSE" in report
    assert "HSM RESULT PROJECTION" in report
    assert "Relevant Solver Decisions: 7" in report
    assert "Completed Interpretations: 3" in report
    assert "Distinct Physical Guards: 2" in report
    assert (
        "Average Branch Time "
        "(Exact Solver dispatch + synchronization elapsed / 4 Branches): "
        "3.000 ms"
    ) in report


@pytest.mark.jax
def test_device_measurement_counter_saturates_with_sticky_overflow() -> None:
    """The compiled recorder cannot wrap or forget an earlier overflow."""

    def record_work():
        recorder = empty_device_measurement_recorder()
        recorder = recorder.add(HSMProfileCounter.EVALUATION_INVOCATIONS, 1)
        recorder = recorder.add(
            HSMProfileCounter.COMPILER_ROWS_EMITTED,
            UINT32_MAX - 1,
        )
        recorder = recorder.add(HSMProfileCounter.COMPILER_ROWS_EMITTED, 5)
        return recorder.add(HSMProfileCounter.COMPILER_ROWS_EMITTED, 0)

    recorder = jax.jit(record_work)()
    jax.block_until_ready(recorder)
    work = materialize_device_work(recorder)

    assert work.compiler_rows_emitted is not None
    assert work.compiler_rows_emitted.value == UINT32_MAX
    assert work.compiler_rows_emitted.overflowed
    assert work.compiler_rows_emitted.render() == f">= {UINT32_MAX}"


def test_unavailable_profile_stage_topology_is_stable(tmp_path) -> None:
    """Trace scopes stay truthful even when the backend supplies no durations."""

    spans = parse_profile_trace(tmp_path)

    assert tuple((span.name, span.parent) for span in spans) == (
        ("hsm_evaluation", None),
        ("observer_replay_projection", "hsm_evaluation"),
        ("chronological_knowledge_compilation", "hsm_evaluation"),
        ("multi_root_semantic_compilation", "hsm_evaluation"),
        ("exact_solving_result_projection", "hsm_evaluation"),
    )
    assert all(span.elapsed_seconds is None for span in spans)


def test_profile_trace_parser_unions_real_named_scope_intervals(tmp_path) -> None:
    """Repeated stage events exclude both overlap and inactive gaps."""

    trace = {
        "traceEvents": [
            {
                "ph": "X",
                "name": "hsm_evaluation",
                "pid": 1,
                "tid": 2,
                "ts": 100.0,
                "dur": 1_000.0,
            },
            {
                "ph": "X",
                "name": "hsm_evaluation/chronological_knowledge_compilation/row",
                "pid": 1,
                "tid": 2,
                "ts": 200.0,
                "dur": 100.0,
            },
            {
                "ph": "X",
                "name": "hsm_evaluation/chronological_knowledge_compilation/row",
                "pid": 1,
                "tid": 2,
                "ts": 250.0,
                "dur": 100.0,
            },
            {
                "ph": "X",
                "name": "hsm_evaluation/chronological_knowledge_compilation/row",
                "pid": 1,
                "tid": 2,
                "ts": 500.0,
                "dur": 100.0,
            },
            {
                "ph": "X",
                "name": "hsm_evaluation/exact_solving_result_projection/branch",
                "pid": 1,
                "tid": 2,
                "ts": 700.0,
                "dur": 200.0,
            },
        ]
    }
    trace_path = tmp_path / "perfetto_trace.json.gz"
    with gzip.open(trace_path, mode="wt", encoding="utf-8") as stream:
        json.dump(trace, stream)

    spans = {span.name: span for span in parse_profile_trace(tmp_path)}

    assert spans["hsm_evaluation"].elapsed_seconds == 0.001
    assert spans["chronological_knowledge_compilation"].elapsed_seconds == 0.00025
    assert spans["exact_solving_result_projection"].elapsed_seconds == 0.0002
    assert spans["multi_root_semantic_compilation"].elapsed_seconds is None


def test_profile_trace_setup_failure_is_observational(monkeypatch) -> None:
    """Unavailable trace infrastructure cannot prevent the HSM body from running."""

    def fail_to_create_trace_directory(*args, **kwargs):
        del args, kwargs
        raise OSError("trace storage unavailable")

    monkeypatch.setattr(
        hsm_profile_instrumentation.tempfile,
        "TemporaryDirectory",
        fail_to_create_trace_directory,
    )
    body_ran = False

    with collect_profile_trace() as capture:
        body_ran = True

    assert body_ran
    assert all(span.elapsed_seconds is None for span in capture.measurements)


def test_explicit_profile_timeline_persists_at_requested_location(
    tmp_path, monkeypatch
) -> None:
    """Opt-in timeline collection keeps its privacy-restricted output directory."""

    timeline_directory = tmp_path / "requested-timeline"

    class _TraceContext:
        def __enter__(self):
            return None

        def __exit__(self, exc_type, exc_value, traceback):
            del exc_type, exc_value, traceback
            trace = {
                "traceEvents": [
                    {
                        "ph": "X",
                        "name": "hsm_evaluation",
                        "pid": 1,
                        "tid": 1,
                        "ts": 0.0,
                        "dur": 1000.0,
                    }
                ]
            }
            with gzip.open(
                timeline_directory / "perfetto_trace.json.gz",
                mode="wt",
                encoding="utf-8",
            ) as stream:
                json.dump(trace, stream)

    monkeypatch.setattr(
        jax.profiler,
        "trace",
        lambda path, **kwargs: _TraceContext(),
    )

    with collect_profile_trace(output_directory=timeline_directory) as capture:
        pass

    assert timeline_directory.is_dir()
    assert timeline_directory.stat().st_mode & 0o077 == 0
    assert (timeline_directory / "perfetto_trace.json.gz").is_file()
    assert capture.measurements[0].elapsed_seconds == 0.001
    assert capture.timeline_path == timeline_directory / "perfetto_trace.json.gz"


def test_disabled_device_measurement_is_not_rendered_as_zero() -> None:
    """An uncompiled optional cache remains distinct from zero activity."""

    recorder = empty_device_measurement_recorder().add(
        HSMProfileCounter.EVALUATION_INVOCATIONS,
        1,
    )
    recorder = recorder.disable(HSMProfileCounter.CACHE_HITS)

    work = materialize_device_work(recorder)

    assert work.cache_hits is not None
    assert work.cache_hits.render() == "disabled"


def test_instrumentation_is_selected_as_a_separate_hsm_implementation() -> None:
    """Ordinary implementations carry no dormant profiling mode or counters."""

    assert not hasattr(ArchiveReplaySpine(), "instrumentation_mode")
    assert (
        InstrumentedArchiveReplaySpine().instrumentation_mode
        is InstrumentationMode.COUNTERS
    )
    assert (
        InstrumentedArchiveReplaySpine(detail=True).instrumentation_mode
        is InstrumentationMode.DETAILED
    )


def test_instrumented_profiler_uses_public_canonical_hsm_operation() -> None:
    """Profiling instrumentation remains behind the public HSM operation."""

    assert "evaluate_hsm" not in InstrumentedArchiveReplaySpine.__dict__
    assert (
        InstrumentedArchiveReplaySpine.evaluate_hsm is ArchiveReplaySpine.evaluate_hsm
    )


@pytest.mark.jax
def test_default_report_preserves_every_prd_work_distinction_in_order() -> None:
    """The compact report never collapses unlike compiler and solver work."""

    run = run_profile(
        ProfileConfig(replay_boundary=0, preset_action_ids=()),
        implementation=_CountingProfileImplementation(),
    )

    expected_rows = (
        "Compiler Rows Emitted: n/a",
        "Compiler Rows Retained: n/a",
        "Historical Roots: n/a",
        "Convention Sources: n/a",
        "Invariant Handling: n/a",
        "Mistaken Action Pass Bound: n/a",
        "Correctness Capacity Pressure: n/a",
        "Mistaken Actions: n/a",
        "Slice Roots: n/a",
        "Backwards-Sliced Items: n/a",
        "Propagation-Settled Queries: n/a",
        "Propagation-Executed Queries: n/a",
        "Semantic Don't-Cares: n/a",
        "Residual Merges: n/a",
        "Diagnosis Merges: n/a",
        "Relevant Solver Decisions: n/a",
        "Exact Queries: n/a",
        "Witness Results: n/a",
        "Exhaustion Results: n/a",
        "Branches: n/a",
        "Impossible Children: n/a",
        "Backpressure Events: n/a",
        "Cache Hits: n/a",
        "Cache Misses: n/a",
        "Cache Fallbacks: n/a",
        "Knowledge Frame Solve Requests: n/a",
        "Knowledge Frame Cache Hits: n/a",
        "Knowledge Frame Cache Misses: n/a",
        "Knowledge Frame Cache Fallbacks: n/a",
        "Knowledge Query Cache Hits: n/a",
        "Knowledge Query Cache Misses: n/a",
        "Knowledge Query Cache Fallbacks: n/a",
        "Cardinality Passes Avoided: n/a",
        "Cardinality Propagation Passes: n/a",
        "Matching Requests: n/a",
        "Complete Matching Traversals: n/a",
        "Exact Matching Reused Results: n/a",
        "Supported Identity Edges: n/a",
        "Matching Avoided Duplicate Work: n/a",
        "Completed-State Reuse: n/a",
        "Completed Branches: n/a",
        "Distinct Guards Added After Reuse: n/a",
        "Branch Releases: n/a",
        "Peak Active Lanes: n/a",
        "Completed Interpretations: n/a",
        "Distinct Physical Guards: n/a",
        "Retained Diagnoses: n/a",
    )
    report_rows = run.report.splitlines()
    positions = [report_rows.index(row) for row in expected_rows]
    assert positions == sorted(positions)


@pytest.mark.jax
def test_explicit_ordinary_stages_match_the_public_full_diagnostic() -> None:
    """Compiled boundaries preserve the complete eager outcome tree."""

    capture = _CountingProfileImplementation()
    run_profile(
        ProfileConfig(replay_boundary=0, preset_action_ids=()),
        implementation=capture,
    )
    archive = capture.archives[0]
    request = capture.requests[0]

    class _EagerStageExecutor:
        def execute(self, stage, operation, *arguments, capacity_manifest):
            del stage
            return operation(*arguments, capacity_manifest=capacity_manifest)

    eager_outcome = ArchiveReplaySpine(
        stage_executor=_EagerStageExecutor()
    ).evaluate_hsm(
        archive,
        request,
        output_mode=FullDiagnosticMode(),
        selected_action_id=None,
    )
    compiled_outcome = ArchiveReplaySpine().evaluate_hsm(
        archive,
        request,
        output_mode=FullDiagnosticMode(),
        selected_action_id=None,
    )
    assert bool(compiled_outcome.success_valid)
    assert int(compiled_outcome.success.diagnoses.count) >= 1
    assert int(compiled_outcome.success.diagnoses.physical_guard.count[0]) >= 1
    public_leaves = jax.tree_util.tree_leaves(compiled_outcome)
    staged_leaves = jax.tree_util.tree_leaves(eager_outcome)
    assert len(public_leaves) == len(staged_leaves)
    assert all(
        bool(jnp.array_equal(public, staged))
        for public, staged in zip(public_leaves, staged_leaves, strict=True)
    )


@pytest.mark.jax
def test_full_diagnostic_cannot_be_rewrapped_as_one_monolithic_executable() -> None:
    """The public four-stage lifecycle rejects one outer JAX compilation."""

    capture = _CountingProfileImplementation()
    run_profile(
        ProfileConfig(replay_boundary=0, preset_action_ids=()),
        implementation=capture,
    )
    archive = capture.archives[0]
    request = capture.requests[0]

    ordinary_implementation = ArchiveReplaySpine()
    ordinary_operation = jax.jit(
        lambda current_archive, current_request: (
            ordinary_implementation.evaluate_hsm(
                current_archive,
                current_request,
                output_mode=FullDiagnosticMode(),
                selected_action_id=None,
            )
        )
    )
    with pytest.raises(TypeError, match="four host-orchestrated stage executables"):
        ordinary_operation.lower(archive, request)


@pytest.mark.jax
def test_typed_hsm_failure_reports_provenance_without_partial_diagnoses() -> None:
    """A failed full diagnostic publishes no semantic success payload."""

    class _FailingImplementation(_CountingProfileImplementation):
        def evaluate_hsm(
            self,
            archive,
            request,
            *,
            output_mode,
            selected_action_id,
        ):
            self.requests.append(request)
            self.transition_counts.append(int(archive.transition_count))
            result = empty_hsm_result(
                generation_id=archive.generation_id,
                request=request,
            )
            result = result.replace(
                solver_diagnostics=result.solver_diagnostics.replace(
                    retained_interpretation_count=jnp.asarray(0, dtype=jnp.int32)
                )
            )
            return full_diagnostic_outcome(
                empty_full_diagnostic_computation(result),
                request,
            )

    implementation = _FailingImplementation()

    run = run_profile(
        ProfileConfig(replay_boundary=0, preset_action_ids=(), detail=True),
        implementation=implementation,
    )

    assert not run.success
    assert implementation.transition_counts == [0]
    assert "Failure: HSM_EVALUATION_FAILURE" in run.report
    assert "Category:" in run.report
    assert "Phase:" in run.report
    assert "Topology Players: 2" in run.report
    assert "Semantic Profile ID: 1" in run.report
    assert "Unsatisfiable Core Entries: 1" in run.report
    assert "Core Row 1:" in run.report
    assert "\nWORK\n" in run.report
    assert "Propagation-Executed Queries: n/a" in run.report
    assert "Diagnoses:" not in run.report
    assert "identity" not in run.report.lower()


@pytest.mark.jax
def test_detail_mode_expands_existing_sections_without_changing_evaluation() -> None:
    """Detail adds attribution rows but no fourth top-level report section."""

    implementation = _CountingProfileImplementation()

    run = run_profile(
        ProfileConfig(replay_boundary=0, preset_action_ids=(), detail=True),
        implementation=implementation,
    )

    assert run.success
    assert implementation.transition_counts == [0]
    assert "Instrumentation Mode: detailed" in run.report
    assert "Evaluation Invocations: 1" in run.report
    assert "Transition Capacity:" in run.report
    assert "Child Span Observer Replay Projection:" in run.report
    assert [
        line for line in run.report.splitlines() if line in {"RUN", "TIMING", "WORK"}
    ] == ["RUN", "TIMING", "WORK"]


def test_success_report_has_stable_golden_text_and_row_order() -> None:
    """Supplied measurements make the report byte-for-byte stable."""

    report = hsm_profile._format_success_report(
        ProfileConfig(replay_boundary=0, preset_action_ids=()),
        acting_roster_player=1,
        timings={
            "startup": 0.001,
            "preparation": 0.001,
            "traversal": 0.001,
            "lowering": -1.0,
            "compilation": -1.0,
            "evaluation": 0.001,
            "synchronization": 0.001,
        },
        report_materialization_seconds=0.001,
        work=hsm_profile_instrumentation.unavailable_work_measurements(
            evaluation_invocations=1
        ),
        stage_measurements=(),
        shared_stage_timings=(),
        cache_state="unknown",
    )

    assert report == """HSM PROFILER
Result: OK
Measurements: COMPLETE

RUN
Run Seed: 0
Game Index: 0
Game Seed: 0
Replay Boundary: 0
Acting Roster Player: 1
Traversal Source: preset
Instrumentation Mode: counters
Timeline: disabled

TIMING
Startup: 0.001 s
Preparation: 0.001 s
Traversal: 0.001 s
Lowering: n/a
JAX / XLA Compilation: n/a
JAX / XLA Compilation Cache: unknown
Single Evaluation: 0.001 s
Final Synchronization: 0.001 s
Host Report Materialization: 0.001 s
Additive Total: 0.006 s
Slowest Run Phase: Startup (0.001 s)
HSM attribution may overlap and does not sum to elapsed time.
Observer Replay Projection: n/a
Chronological Knowledge Compilation: n/a
Multi-Root Semantic Compilation: n/a
Exact Solving / Result Projection: n/a
Slowest HSM Stage: n/a

SHARED HSM STAGE LIFECYCLE
Stage                                               Lower     Compile    Dispatch        Sync       Total
n/a

WORK
  PROGRAM CONSTRUCTION
Compiler Rows Emitted: n/a
Compiler Rows Retained: n/a
Historical Roots: n/a
Convention Sources: n/a

  INVARIANTS & MISTAKEN ACTION FIXED POINT
Invariant Handling: n/a
Mistaken Action Pass Bound: n/a
Correctness Capacity Pressure: n/a
Mistaken Actions: n/a

  BACKWARDS SLICING
Slice Roots: n/a
Backwards-Sliced Items: n/a

  PROPAGATION & CANONICALIZATION
Propagation-Settled Queries: n/a
Propagation-Executed Queries: n/a
Semantic Don't-Cares: n/a
Residual Merges: n/a
Diagnosis Merges: n/a

  EXACT SOLVER
Relevant Solver Decisions: n/a
Exact Queries: n/a
Witness Results: n/a
Exhaustion Results: n/a
Branches: n/a
Impossible Children: n/a
Backpressure Events: n/a
Average Branch Time (Exact Solver dispatch + synchronization elapsed / Branches): n/a

  CACHE BEHAVIOR
Cache Hits: n/a
Cache Misses: n/a
Cache Fallbacks: n/a

  KNOWLEDGE FRAME & CARDINALITY
Knowledge Frame Solve Requests: n/a
Knowledge Frame Cache Hits: n/a
Knowledge Frame Cache Misses: n/a
Knowledge Frame Cache Fallbacks: n/a
Knowledge Query Cache Hits: n/a
Knowledge Query Cache Misses: n/a
Knowledge Query Cache Fallbacks: n/a
Cardinality Passes Avoided: n/a
Cardinality Propagation Passes: n/a

  COPY-FEASIBILITY MATCHING
Matching Requests: n/a
Complete Matching Traversals: n/a
Exact Matching Reused Results: n/a
Supported Identity Edges: n/a
Matching Avoided Duplicate Work: n/a

  COMPLETED-STATE REUSE
Completed-State Reuse: n/a
Completed Branches: n/a
Distinct Guards Added After Reuse: n/a
Branch Releases: n/a
Peak Active Lanes: n/a

  HSM RESULT PROJECTION
Completed Interpretations: n/a
Distinct Physical Guards: n/a
Retained Diagnoses: n/a
"""
