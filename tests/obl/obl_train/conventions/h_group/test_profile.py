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

import jax
import jax.numpy as jnp
import jaxmarl
from flax.traverse_util import flatten_dict
import psutil
import pytest
from safetensors.flax import save_file

from obl.obl_train.networks import ActorCritic
from obl.obl_train.conventions.h_group import profile as hsm_profile
from obl.obl_train.conventions.h_group import (
    profile_instrumentation as hsm_profile_instrumentation,
)
from obl.obl_train.conventions.h_group import (
    profile_supervisor as hsm_profile_supervisor,
)
from obl.obl_train.conventions.h_group.archive import ArchiveReplaySpine
from obl.obl_train.conventions.h_group.contract import (
    Classifier,
    EvidenceFlag,
    FocusedMeaning,
    HSMProfileCounter,
    HSMSelectedActionOutcome,
    SelectedActionMode,
    empty_hsm_result,
)
from obl.obl_train.conventions.h_group.outcomes import selected_action_outcome
from obl.obl_train.conventions.h_group.pipeline import (
    HSMExecutionStage,
    PROFILE_CATALOGUE_HSM_SCOPE,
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
    "exact_solver_invocations": 1,
    "decision_choice_attempts": 7,
    "semantic_cells_verified": 4,
}


def _write_policy_checkpoint(path: Path, *, action_id: int) -> None:
    """Write a fixed profiler policy that proposes one known legal action."""

    environment = jaxmarl.make("hanabi", num_agents=2)
    observations, authority_state = environment.reset(jax.random.PRNGKey(0))
    actor_observations = jnp.stack(
        [observations[agent_id] for agent_id in environment.agents]
    )
    available_actions = jnp.stack(
        [
            environment.get_legal_moves(authority_state)[agent_id]
            for agent_id in environment.agents
        ]
    )
    flattened_hands = authority_state.player_hands.reshape((2, -1))
    config = {
        **hsm_profile._profile_step_config(2),
        "ACTOR_CRITIC_FOLDER": True,
    }
    policy = ActorCritic(
        environment.action_space(environment.agents[0]).n,
        config=config,
    )
    hidden = ActorCritic.initialize_hidden_state(
        config["RNN"],
        config["NUM_RNN_LAYERS"],
        2,
        config["LAYER_WIDTH"],
    )
    variables = policy.init(
        jax.random.PRNGKey(1),
        hidden,
        (
            actor_observations[None],
            flattened_hands[None],
            jnp.ones((1, 2), dtype=jnp.bool_),
            available_actions[None],
        ),
    )
    flattened = {
        key: jnp.zeros_like(value)
        for key, value in flatten_dict(variables, sep=",").items()
    }
    action_bias_keys = [
        key
        for key, value in flattened.items()
        if key.endswith(",bias") and value.shape == (available_actions.shape[-1],)
    ]
    assert len(action_bias_keys) == 1
    action_bias = jnp.full(
        (available_actions.shape[-1],),
        -1_000_000.0,
        dtype=jnp.float32,
    ).at[action_id].set(1_000_000.0)
    flattened[action_bias_keys[0]] = action_bias
    save_file(flattened, path)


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
    assert "The completed run was missing timing measurements." in result.report
    assert "HSM" not in result.report
    assert "worker" not in result.report.lower()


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
    assert "The completed run was missing calculation totals." in result.report
    assert "HSM" not in result.report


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
        assert f"\033[34m{frame}\033[0m Preparing executable game logic" in text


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
        row.startswith("Progress — Starting the game —")
        for row in text.splitlines()
    )
    assert all(
        "convention calculations not available yet" in row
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
    assert "The command exceeded its time limit." in result.report
    assert "Working on: Compiling the game logic" in result.report
    assert "Captured calculation-process messages:" in result.report
    assert "private worker error" not in result.report
    assert "Progress — Compiling the game logic —" in output.out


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
    assert "The command exceeded its memory limit." in result.report
    assert "Memory limit: 1 bytes" in result.report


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
    assert "asked all calculation processes to stop" in result.report
    assert "confirmed that no calculation process remained" in result.report
    assert not psutil.pid_exists(child_pid)


def test_worker_config_round_trip_preserves_preset_run_coordinates() -> None:
    """Cross-process transport carries only the current profiler inputs."""

    config = ProfileConfig(
        run_seed=1300,
        game_index=7,
        replay_boundary=2,
        model_seed=9,
        policy_checkpoint="/models/policy.safetensors",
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
            "--model-seed",
            "7",
            "--preset-actions",
            "5,6",
            "--num-players",
            str(num_players),
        )
    )

    assert config.game_seed == 13
    assert config.replay_boundary == 2
    assert config.model_seed == 7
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


def test_command_defaults_to_no_policy_and_accepts_an_explicit_checkpoint() -> None:
    """A policy exists only when its checkpoint is supplied explicitly."""

    default = parse_profile_args(("--preset-actions", ""))
    supplied = parse_profile_args(
        (
            "--preset-actions",
            "",
            "--policy-checkpoint",
            "models/policy.safetensors",
        )
    )

    assert default.policy_checkpoint is None
    assert supplied.policy_checkpoint == "models/policy.safetensors"


def test_command_exposes_no_unbounded_internal_timeline_capture() -> None:
    """Named scopes remain external-profiler hooks, not an unsafe trace writer."""

    with pytest.raises(SystemExit):
        parse_profile_args(("--preset-actions", "", "--timeline"))
    assert not hasattr(hsm_profile_instrumentation, "collect_profile_trace")


def test_command_requires_an_explicit_option_for_decision_detail() -> None:
    """The bounded decision ledger is opt-in and has one supported detail kind."""

    default = parse_profile_args(("--preset-actions", ""))
    detailed = parse_profile_args(
        ("--preset-actions", "", "--show-search-choices")
    )

    assert default.hsm_detail is None
    assert detailed.hsm_detail == "decisions"
    with pytest.raises(SystemExit):
        parse_profile_args(("--preset-actions", "", "--show-search-choices", "events"))


def test_command_help_explains_options_in_plain_english(capsys) -> None:
    """The installed command's help belongs to the same reader-facing design."""

    with pytest.raises(SystemExit) as exit_info:
        main(("--help",))

    output = capsys.readouterr()
    assert exit_info.value.code == 0
    assert "Explain one Hanabi turn" in output.out
    assert "--seed NUMBER" in output.out
    assert "--run-seed" not in output.out
    assert "--policy-checkpoint" in output.out
    assert "the proposal is not played" in output.out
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


def test_profile_telemetry_sidecar_has_fixed_bounded_storage() -> None:
    """The all-action sidecar remains fixed, bounded, and diagnosis-free."""

    from obl.obl_train.conventions.h_group.contract import (
        HSM_PROFILE_COUNTER_COUNT,
        MAX_ACTIONS,
        MAX_HSM_PROFILE_DECISIONS,
        empty_hsm_profile_telemetry,
    )
    from obl.obl_train.conventions.h_group.manifests import (
        ProgramTable,
        generate_fixed_profile_catalogue_manifest,
        generate_fixed_selected_action_manifest,
    )

    telemetry = empty_hsm_profile_telemetry()

    assert int(telemetry.program.historical_roots) == 0
    assert int(telemetry.program.current_roots) == 0
    assert int(telemetry.search.exact_solver_invocations) == 0
    assert not hasattr(telemetry.search, "selected_exact_solver_invocations")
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
    assert telemetry.modeled_self_beliefs.player_valid.shape == (5,)
    assert telemetry.modeled_self_beliefs.card_notes.valid.shape == (5, 5)
    assert telemetry.modeled_self_beliefs.card_notes.candidate_identity_mask.shape == (
        5,
        5,
    )
    assert not bool(jnp.any(telemetry.modeled_self_beliefs.player_valid))
    assert telemetry.legal_action_mask.shape == (MAX_ACTIONS,)
    assert telemetry.action_classification.final_follow_mask.shape == (
        MAX_ACTIONS,
    )
    assert telemetry.action_classification.final_violation_mask.shape == (
        MAX_ACTIONS,
    )
    assert telemetry.action_classification.clue_focus_slot.shape == (MAX_ACTIONS,)
    assert bool(jnp.all(telemetry.action_classification.clue_focus_slot == -1))
    assert telemetry.rule_candidate_mask.shape[1] == MAX_ACTIONS
    assert telemetry.game_state.fireworks.shape == (5,)
    assert telemetry.game_state.discard_counts.shape == (25,)
    assert not bool(telemetry.policy_action_valid)
    assert int(telemetry.policy_action_id) == -1
    assert not hasattr(telemetry, "selected_action_id")
    profile_manifest = generate_fixed_profile_catalogue_manifest(2)
    selected_manifest = generate_fixed_selected_action_manifest(2)
    assert (
        profile_manifest.compiler.table_rows[ProgramTable.ACTION_LICENSES]
        > selected_manifest.compiler.table_rows[ProgramTable.ACTION_LICENSES]
    )
    assert profile_manifest.output_mode is selected_manifest.output_mode
    assert not bool(telemetry.semantic_result_valid)


class _FastSelectedHSM(ArchiveReplaySpine):
    """Trace-safe selected-action implementation for profiler control tests."""

    def __init__(
        self,
        *,
        succeed: bool = True,
        overflow_counter: HSMProfileCounter | None = None,
        mcvp_enabled: bool = False,
    ) -> None:
        self._succeed = succeed
        self._overflow_counter = overflow_counter
        self._mcvp_enabled = mcvp_enabled

    def _result(self, archive, request, selected_action_id):
        result = empty_hsm_result(
            generation_id=archive.generation_id,
            request=request,
        )
        violation_action_id = jnp.where(selected_action_id == 5, 6, 5)
        classification = result.action_classification
        result = result.replace(
            action_classification=classification.replace(
                available=jnp.asarray(self._succeed),
                final_follow_mask=(
                    classification.final_follow_mask.at[selected_action_id].set(
                        self._succeed
                    )
                ),
                final_violation_mask=(
                    classification.final_violation_mask.at[
                        violation_action_id
                    ].set(self._succeed)
                ),
                rule_follow_mask=(
                    classification.rule_follow_mask.at[
                        int(Classifier.PLAY_RESPONSE),
                        selected_action_id,
                    ]
                    .set(self._succeed)
                ),
                rule_violation_mask=(
                    classification.rule_violation_mask.at[
                        int(Classifier.PLAY_RESPONSE),
                        violation_action_id,
                    ].set(self._succeed)
                ),
                semantic_evidence_mask=(
                    classification.semantic_evidence_mask.at[
                        selected_action_id,
                        int(EvidenceFlag.PLAY_READY),
                    ]
                    .set(self._succeed)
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

    def evaluate_hsm_profiled_catalogue(
        self,
        archive,
        request,
    ):
        from obl.obl_train.conventions.h_group.contract import (
            HSMProfiledCatalogueComputation,
            empty_hsm_profile_telemetry,
        )

        selected_action_id = jnp.asarray(5, dtype=jnp.int8)
        result = self._result(archive, request, selected_action_id)
        outcome = selected_action_outcome(result, request, selected_action_id)
        action_axis = jnp.arange(result.action_classification.action_valid.size)
        classification = result.action_classification
        catalogue_classification = classification.replace(
            final_follow_mask=(
                classification.final_follow_mask.at[0]
                .set(self._succeed)
                .at[15]
                .set(self._succeed)
            ),
            rule_follow_mask=(
                classification.rule_follow_mask.at[
                    int(Classifier.TRASH_BEFORE_CHOP), 0
                ]
                .set(self._succeed)
                .at[int(Classifier.EARLY_GAME), 0]
                .set(self._succeed)
                .at[int(Classifier.GOOD_TOUCH), 15]
                .set(self._succeed)
                .at[int(Classifier.MCVP), 15]
                .set(self._succeed and self._mcvp_enabled)
            ),
            focused_meaning_mask=(
                classification.focused_meaning_mask.at[
                    15, int(FocusedMeaning.PLAY)
                ].set(self._succeed)
            ),
            semantic_evidence_mask=(
                classification.semantic_evidence_mask.at[
                    0, int(EvidenceFlag.KNOWN_TRASH_DISCARD)
                ]
                .set(self._succeed)
                .at[15, int(EvidenceFlag.PLAY_FINESSE)]
                .set(self._succeed)
            ),
            clue_focus_slot=jnp.where(
                request.legal_action_mask & (action_axis >= 8),
                jnp.asarray(0, dtype=jnp.int8),
                classification.clue_focus_slot,
            ),
        )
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
        violation_action_id = jnp.where(selected_action_id == 5, 6, 5)
        boundary = request.target_boundary
        rule_candidate_mask = (
            telemetry.rule_candidate_mask.at[
                int(Classifier.PLAY_RESPONSE),
                selected_action_id,
            ]
            .set(self._succeed)
            .at[
                int(Classifier.PLAY_RESPONSE),
                violation_action_id,
            ]
            .set(self._succeed)
            .at[int(Classifier.MCVP), 15]
            .set(self._succeed and self._mcvp_enabled)
        )
        counter_overflow = telemetry.search.counter_overflow
        if self._overflow_counter is not None:
            counter_overflow = counter_overflow.at[
                int(self._overflow_counter)
            ].set(True)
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
                exact_solver_invocations=jnp.asarray(1, jnp.int32),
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
                counter_overflow=counter_overflow,
            ),
            game_state=telemetry.game_state.replace(
                first_player=archive.current_player[0],
                current_player=archive.current_player[boundary],
                information_tokens=archive.information_tokens[boundary],
                life_tokens=archive.life_tokens[boundary],
                fireworks=archive.fireworks[boundary],
                discard_counts=archive.discard_counts[boundary],
                cards_remaining=(
                    jnp.asarray(50, dtype=jnp.int16)
                    - archive.card_count.astype(jnp.int16)
                ).astype(jnp.int8),
                final_turns_remaining=archive.final_turns_remaining[boundary],
                terminal=archive.terminal[boundary],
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
            legal_action_mask=request.legal_action_mask,
            action_classification=catalogue_classification,
            rule_candidate_mask=rule_candidate_mask,
            mistaken_actions=outcome.success.mistaken_actions,
            card_notes=notes,
            modeled_self_beliefs=telemetry.modeled_self_beliefs.replace(
                player_valid=(
                    telemetry.modeled_self_beliefs.player_valid.at[:2].set(True)
                ),
                card_notes=jax.tree.map(
                    lambda padded, acting: (
                        padded.at[0].set(acting).at[1].set(acting)
                    ),
                    telemetry.modeled_self_beliefs.card_notes,
                    notes,
                ),
            ),
            capacity_diagnostics=result.capacity_diagnostics,
        )
        return HSMProfiledCatalogueComputation(
            success_valid=outcome.success_valid,
            failure_valid=outcome.failure_valid,
            failure=outcome.failure,
            telemetry=telemetry,
        )


@pytest.mark.jax
def test_runner_inspects_the_boundary_without_playing_or_selecting_an_action() -> None:
    """Preset history is complete and the default boundary remains read-only."""

    run = run_profile(
        ProfileConfig(
            replay_boundary=1,
            model_seed=37,
            preset_action_ids=(5,),
        ),
        implementation=_FastSelectedHSM(),
    )

    assert run.success
    assert "Played actions: 5" in run.report
    assert "Inspected state: boundary 1" in run.report
    assert "Game steps run: 1" in run.report
    assert "No policy supplied." in run.report
    assert "CHOSEN ACTION" not in run.report
    assert "POLICY WOULD CHOOSE" not in run.report


@pytest.mark.jax
def test_profiler_game_seed_zero_uses_the_canonical_five_player_layout() -> None:
    """The profiler displays the same physical Game Seed 0 as Hanabi.live."""

    run = run_profile(
        ProfileConfig(
            run_seed=0,
            game_index=0,
            replay_boundary=0,
            preset_action_ids=(),
            num_players=5,
        ),
        implementation=_FastSelectedHSM(),
    )

    assert run.success, run.report
    expected_hands = {
        "Alice": ("W3", "G5", "G4", "G1"),
        "Bob": ("Y2", "R3", "B1", "G1"),
        "Cathy": ("R4", "W4", "W3", "W2"),
        "Donald": ("Y1", "B2", "Y3", "B3"),
        "Emily": ("Y4", "R4", "G3", "B3"),
    }
    for player_name, cards in expected_hands.items():
        hand = run.report.split(f"{player_name} — Player ", 1)[1].split("\n", 5)
        assert tuple(line.split()[1] for line in hand[1:5]) == cards


@pytest.mark.jax
def test_explicit_policy_proposes_an_action_without_playing_it(tmp_path: Path) -> None:
    """A supplied checkpoint annotates the unchanged boundary exactly once."""

    checkpoint = tmp_path / "policy.safetensors"
    _write_policy_checkpoint(checkpoint, action_id=5)

    run = run_profile(
        ProfileConfig(
            replay_boundary=0,
            preset_action_ids=(),
            policy_checkpoint=str(checkpoint),
        ),
        implementation=_FastSelectedHSM(),
    )

    assert run.success
    assert "Game steps run: 0" in run.report
    assert "Boundary environment steps run: 0" in run.report
    assert "Acting now: Alice" in run.report
    assert "Board: score 0/25, clues 8/8, lives 3/3, deck 40" in run.report
    assert "Play card 0 (5)  ✓ FOLLOWS  POLICY WOULD CHOOSE" in run.report
    assert run.report.count("POLICY WOULD CHOOSE") == 1
    assert "No policy supplied." not in run.report
    assert "CHOSEN ACTION" not in run.report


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
    assert "Games profiled: 1" in run.report
    assert "Compiled step programs built: 1" in run.report
    assert "Game steps run: 1" in run.report
    assert "Boundary environment steps run: 0" in run.report
    assert "Earlier turns analyzed for conventions: 0" in run.report
    assert "Boundary action catalogues analyzed for conventions: 1" in run.report
    assert "No policy supplied." in run.report
    assert "Same compiled step reused across turns: yes" in run.report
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
def test_report_names_players_and_orders_legal_actions_for_the_actor() -> None:
    """The report presents legal actions in human reading order."""

    run = run_profile(
        ProfileConfig(replay_boundary=0, preset_action_ids=()),
        implementation=_FastSelectedHSM(),
    )

    assert run.success
    actions = run.report[
        run.report.index("ACTIONS") : run.report.index("TECHNICAL APPENDIX")
    ]
    assert "Actor: Alice" in actions
    assert "Actor: Alice\n\nPlay card 0 (5)" in actions
    assert "Observer:" not in actions
    assert "Acting now:" not in actions
    assert "Turn order:" not in actions
    assert "seat" not in actions
    assert "Player 1" not in actions
    action_lines = [
        re.sub(
            r"  (?:(?:✓ FOLLOWS|✗ VIOLATES)"
            r"(?:  POLICY WOULD CHOOSE)?|POLICY WOULD CHOOSE)$",
            "",
            line.strip(),
        )
        for line in actions.splitlines()
        if re.match(r"^(?:Discard card|Play card|Clue )", line)
    ]
    assert action_lines == [
        "Play card 0 (5)",
        "Play card 1 (6)",
        "Play card 2 (7)",
        "Play card 3 (8)",
        "Play card 4 (9)",
        "Clue Yellow to Bob (11)",
        "Clue White to Bob (13)",
        "Clue 1 to Bob (15)",
        "Clue 2 to Bob (16)",
        "Clue 3 to Bob (17)",
        "Clue 4 to Bob (18)",
    ]


@pytest.mark.jax
def test_action_catalogue_omits_illegal_actions() -> None:
    """The report includes only actions the actor can legally take."""

    run = run_profile(
        ProfileConfig(replay_boundary=0, preset_action_ids=()),
        implementation=_FastSelectedHSM(),
    )

    assert run.success
    actions = run.report[
        run.report.index("ACTIONS") : run.report.index("TECHNICAL APPENDIX")
    ]
    lines = actions.splitlines()
    assert "ILLEGAL" not in actions
    assert "Discard card 0 (0)" not in actions
    assert all("CHOSEN ACTION" not in line for line in lines)
    assert all("POLICY WOULD CHOOSE" not in line for line in lines)
    assert any("✓ FOLLOWS" in line for line in lines)
    assert any("✗ VIOLATES" in line for line in lines)
    assert any(
        re.fullmatch(r"Play card [0-4] \([5-9]\)", line)
        for line in lines
    )


@pytest.mark.jax
def test_legal_plays_show_only_response_booleans() -> None:
    """A legal play exposes its three response meanings without a funnel."""

    run = run_profile(
        ProfileConfig(replay_boundary=0, preset_action_ids=()),
        implementation=_FastSelectedHSM(),
    )

    assert run.success
    lines = run.report.splitlines()
    followed_index = next(
        index for index, line in enumerate(lines) if line.startswith(
            "Play card 0 (5)"
        )
    )
    next_entry = next(
        (
            index
            for index in range(followed_index + 1, len(lines))
            if re.match(r"^(?:Discard card|Play card|Clue )", lines[index])
        ),
        len(lines),
    )
    followed_calculation = "\n".join(lines[followed_index:next_entry])
    assert followed_calculation == (
        "Play card 0 (5)  ✓ FOLLOWS\n"
        "  Responses: Play ✓, Prompt ✗, Finesse ✗"
    )
    assert "Sub-convention checks" not in followed_calculation
    assert "Final convention result:" not in followed_calculation
    assert "rule_follow_mask" not in run.report
    assert "PLAY_RESPONSE" not in run.report
    neutral_index = lines.index("Play card 3 (8)")
    assert lines[neutral_index + 1] == (
        "  Responses: Play ✗, Prompt ✗, Finesse ✗"
    )


@pytest.mark.jax
def test_legal_discards_show_target_and_check_booleans() -> None:
    """A legal discard exposes target evidence and discard checks only."""

    run = run_profile(
        ProfileConfig(replay_boundary=1, preset_action_ids=(15,)),
        implementation=_FastSelectedHSM(),
    )

    assert run.success
    lines = run.report.splitlines()
    discard_index = lines.index("Discard card 0 (0)  ✓ FOLLOWS")
    assert lines[discard_index : discard_index + 3] == [
        "Discard card 0 (0)  ✓ FOLLOWS",
        "  Target: Known trash ✓, Chop ✗",
        "  Checks: Trash before chop ✓, Early Game ✓",
    ]
    neutral_index = lines.index("Discard card 1 (1)")
    assert lines[neutral_index + 1 : neutral_index + 3] == [
        "  Target: Known trash ✗, Chop ✗",
        "  Checks: Trash before chop ✗, Early Game ✗",
    ]


@pytest.mark.jax
def test_legal_clues_separate_focus_meanings_play_connection_and_checks() -> None:
    """A legal clue explains its focus, meaning, connection, and checks."""

    run = run_profile(
        ProfileConfig(replay_boundary=0, preset_action_ids=()),
        implementation=_FastSelectedHSM(),
    )

    assert run.success, run.report
    lines = run.report.splitlines()
    clue_index = lines.index("Clue 1 to Bob (15)  ✓ FOLLOWS")
    assert lines[clue_index : clue_index + 5] == [
        "Clue 1 to Bob (15)  ✓ FOLLOWS",
        "  Focus: Card 0 (W3)",
        "  Meaning: Play ✓, 5 Save ✗, 2 Save ✗, Critical Save ✗",
        "  Play via: Direct ✗, Prompt ✗, Finesse ✓",
        "  Checks: Good Touch ✓, Save Principle ✗",
    ]
    assert "MCVP" not in "\n".join(lines[clue_index : clue_index + 5])
    neutral_index = lines.index("Clue Yellow to Bob (11)")
    assert lines[neutral_index + 1 : neutral_index + 5] == [
        "  Focus: Card 0 (W3)",
        "  Meaning: Play ✗, 5 Save ✗, 2 Save ✗, Critical Save ✗",
        "  Play via: Direct ✗, Prompt ✗, Finesse ✗",
        "  Checks: Good Touch ✗, Save Principle ✗",
    ]


@pytest.mark.jax
def test_legal_clue_appends_active_mcvp_to_its_checks_row() -> None:
    """An enabled applicable MCVP check shares the Checks row."""

    run = run_profile(
        ProfileConfig(replay_boundary=0, preset_action_ids=()),
        implementation=_FastSelectedHSM(mcvp_enabled=True),
    )

    assert run.success, run.report
    lines = run.report.splitlines()
    clue_index = lines.index("Clue 1 to Bob (15)  ✓ FOLLOWS")
    assert lines[clue_index + 4] == (
        "  Checks: Good Touch ✓, Save Principle ✗, MCVP ✓"
    )


@pytest.mark.jax
def test_same_run_catalogue_retains_focus_for_every_legal_clue() -> None:
    """The real compiler carries each selected clue focus into its report."""

    run = run_profile(
        ProfileConfig(replay_boundary=0, preset_action_ids=()),
    )

    assert run.success, run.report
    lines = run.report.splitlines()
    legal_clue_indices = [
        index
        for index, line in enumerate(lines)
        if line.startswith("Clue ")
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
def test_success_report_separates_authority_state_from_hsm_beliefs() -> None:
    """Five precise sections distinguish physical truth from HSM meaning."""

    run = run_profile(
        ProfileConfig(replay_boundary=0, preset_action_ids=()),
        implementation=_FastSelectedHSM(),
    )

    assert run.success
    headings = (
        "RUN CONTEXT",
        "GAME STATE",
        "HSM CARD BELIEFS",
        "ACTIONS",
        "TECHNICAL APPENDIX",
    )
    positions = [run.report.index(heading) for heading in headings]
    assert positions == sorted(positions)
    run_context = run.report[positions[0] : positions[1]]
    game_state = run.report[positions[1] : positions[2]]
    actions = run.report[positions[3] : positions[4]]
    assert "Observer: Alice — seat 0 — Player 1" in run_context
    assert "Acting now: Alice — seat 0 — Player 1" in run_context
    current_name = re.search(
        r"^(\w+) — Player \d+ seat \d+ <- current player$",
        game_state,
        re.MULTILINE,
    )
    run_actor_name = re.search(
        r"^Acting now: (\w+) — seat \d+ — Player \d+$",
        run_context,
        re.MULTILINE,
    )
    actions_actor_name = re.search(r"^Actor: (\w+)$", actions, re.MULTILINE)
    assert current_name is not None
    assert run_actor_name is not None
    assert actions_actor_name is not None
    assert (
        current_name.group(1)
        == run_actor_name.group(1)
        == actions_actor_name.group(1)
    )
    assert "Turn 0\n" in run.report[positions[1] : positions[2]]
    assert "Perspective: Alice" in run.report[positions[2] : positions[3]]
    assert "Belief: R1,Y2" in run.report
    assert "Exact solver invocations: 1" in run.report[positions[4] :]
    assert "Possible rule checks prepared: 3" in run.report[positions[4] :]
    assert "Possible explanations retained: 4" in run.report[positions[4] :]
    assert "Compiling the game logic: " in run.report[positions[4] :]
    for technical_heading in (
        "HSM SEARCH",
        "HSM CARD FEASIBILITY",
        "HSM REUSE AND SCHEDULING",
        "JAX/XLA TIMING",
    ):
        assert technical_heading in run.report[positions[4] :]


@pytest.mark.jax
def test_profile_publishes_json_ready_counts_rates_capacity_and_timings() -> None:
    """Structured results compare runs without parsing presentation text."""

    run = run_profile(
        ProfileConfig(replay_boundary=0, preset_action_ids=()),
        implementation=_FastSelectedHSM(),
    )

    result = json.loads(run.json_result)

    assert result["schema_version"] == 1
    assert result["coordinates"]["game_seed_contract_version"] == 1
    assert result["coordinates"]["replay_boundary"] == 0
    assert result["hsm"]["program"]["represented_decisions"] == 4
    assert result["hsm"]["search"]["exact_solver_invocations"] == 1
    assert result["hsm"]["rates"]["pruning"] == {
        "numerator": 1,
        "denominator": 4,
        "value": 0.25,
    }
    assert result["hsm"]["rates"]["contradiction"]["numerator"] == 2
    assert result["hsm"]["rates"]["semantic_cell_survival"]["value"] == 0.8
    assert result["hsm"]["rates"]["cache_reuse"]["denominator"] == 23
    assert result["hsm"]["search"]["backpressure_descents"] == 15
    assert "transition_capacity" in result["hsm"]["capacity"]
    assert set(result["timings"]) == {"host", "jax_xla_regions"}
    assert result["policy"] is None
    assert "Pruning rate: 25.0% (1/4)" in run.report
    assert "Contradiction rate: 28.6% (2/7)" in run.report
    assert "Semantic-cell survival rate: 80.0% (4/5)" in run.report
    assert "Cache reuse rate: 47.8% (11/23)" in run.report
    assert "Backpressure count: 15" in run.report


@pytest.mark.jax
def test_storage_limit_names_are_translated_without_enum_vocabulary() -> None:
    """Even rare overflow evidence uses the same plain-English measurement name."""

    run = run_profile(
        ProfileConfig(replay_boundary=0, preset_action_ids=()),
        implementation=_FastSelectedHSM(
            overflow_counter=HSMProfileCounter.SEMANTIC_CELLS_VERIFIED
        ),
    )

    assert run.success
    assert (
        "Counts that reached their storage limit: "
        "rule-and-card combinations proved possible"
    ) in run.report
    assert "semantic cells verified" not in run.report.lower()


@pytest.mark.jax
def test_game_state_renders_synchronized_authority_truth_before_hsm_beliefs() -> None:
    """The profiler physical snapshot keeps only its selected debug fields."""

    run = run_profile(
        ProfileConfig(replay_boundary=0, preset_action_ids=()),
        implementation=_FastSelectedHSM(),
    )

    assert run.success
    game_panel = run.report[
        run.report.index("GAME STATE") :
        run.report.index("HSM CARD BELIEFS")
    ]
    assert "Turn 0\n" in game_panel
    assert "Board: score 0/25, clues 8/8, lives 3/3, deck 40" in game_panel
    assert "Fireworks: R0 Y0 G0 W0 B0" in game_panel
    assert "Discards: none" in game_panel
    assert "Authority game state" not in game_panel
    assert "Replay Boundary" not in game_panel
    assert "actions completed" not in game_panel
    assert "Final round:" not in game_panel
    assert "Hand format:" not in game_panel
    assert "Alice — Player 1 seat 0 <- current player" in game_panel
    assert "Bob — Player 0 seat 1" in game_panel
    assert " || XX|RYGWB12345" in game_panel
    assert "Deck order" not in game_panel
    assert "(ID " not in game_panel


@pytest.mark.jax
def test_failed_report_is_plain_english_and_withholds_semantic_results() -> None:
    """Failure output explains partial work without publishing partial beliefs."""

    run = run_profile(
        ProfileConfig(replay_boundary=0, preset_action_ids=()),
        implementation=_FastSelectedHSM(succeed=False),
    )

    assert not run.success
    assert "RUN CONTEXT" in run.report
    assert "WHAT HAPPENED" in run.report
    assert "TECHNICAL APPENDIX" in run.report
    assert "Convention calculation failed" in run.report
    assert "The calculation stopped while:" in run.report
    assert "Possible values tried before the failure: 7" in run.report
    assert "Completed search paths before the failure: 3" in run.report
    assert "GAME STATE AND CARD BELIEFS" not in run.report
    assert "ACTIONS EXPLAINED" not in run.report
    assert "HSM" not in run.report
    assert "HSM_EVALUATION" not in run.report
    assert "final classification" not in run.report.lower()


@pytest.mark.jax
def test_default_report_appends_same_run_hsm_telemetry_and_card_beliefs() -> None:
    """The report groups compact modeled self-beliefs under one perspective."""

    run = run_profile(
        ProfileConfig(replay_boundary=0, preset_action_ids=()),
        implementation=_FastSelectedHSM(),
    )

    assert run.success
    beliefs = run.report[
        run.report.index("HSM CARD BELIEFS") : run.report.index("ACTIONS")
    ]
    assert "Perspective: Alice" in beliefs
    assert "Hand: Alice\n\nCard 0 (G2):\n  Belief: R1,Y2" in beliefs
    assert "Hand: Bob\n\nCard 0 (W3):\n  Belief: R1,Y2" in beliefs
    assert "Ready to play: R1" in beliefs
    assert "Waiting for earlier plays: Y2" in run.report
    assert "Could be saved because it may be a 5: Y2" in run.report
    assert "Could be prompted to play: R1" in run.report
    assert "Could be indirectly prompted to play: Y2" in run.report
    assert "Could be intended to play:" not in beliefs
    assert "none" not in beliefs
    assert "Hand shown:" not in beliefs
    assert "Other players' physical hands" not in beliefs
    assert "exact possibilities" not in beliefs
    assert "tracked throughout" not in beliefs
    assert "Past actor viewpoints reconstructed: 0" in run.report
    assert "Independent calculations from the observer's viewpoint: 1" in run.report
    assert "Past decision points reconstructed: 0" in run.report
    assert "Current decision points reconstructed: 1" in run.report
    assert "Possible rule checks prepared: 3" in run.report
    assert "Planned play sequences represented: 2" in run.report
    assert "Expected responses represented: 1" in run.report
    assert "Uncertain choices represented: 4" in run.report
    assert "Uncertain choices explored: 3" in run.report
    assert "Choices proved irrelevant: 1" in run.report
    assert "Exact solver invocations: 1" in run.report
    assert "Passes used to recheck proven past mistakes: 0" in run.report
    assert "Grouped past-turn calculations: 0" in run.report
    assert "Past decision points checked: 0" in run.report
    assert "Possible values tried: 7" in run.report
    assert "Values rejected immediately as contradictory: 2" in run.report
    assert "Completed remaining search paths: 3" in run.report
    assert "Possible explanations retained: 4" in run.report
    assert "Rule-and-card combinations tried: 5" in run.report
    assert "Rule-and-card combinations proved possible: 4" in run.report
    assert "Observer-belief calculations: 6" in run.report
    assert "Card-count constraint passes run: 8" in run.report
    assert "Card-count constraint passes avoided: 1" in run.report
    assert "Card-matching questions asked: 9" in run.report
    assert "Complete card-matching traversals: 10" in run.report
    assert "Completed calculations reused: 11" in run.report
    assert "Reusable-result lookups missed: 12" in run.report
    assert "Full recalculations after storage filled: 13" in run.report
    assert "Parallel work branches started: 14" in run.report
    assert "Backpressure count: 15" in run.report
    assert "Most simultaneous work branches: 16" in run.report
    assert "Counts that reached their storage limit: none" in run.report
    assert "Past actions proven mistaken: none" in run.report
    assert "How results are established:" in run.report
    assert "DETAILED SEARCH CHOICES" not in run.report
    assert "PLAY_RESPONSE" not in run.report
    assert "candidate_identity_mask" not in run.report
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
    assert "\nDETAILED SEARCH CHOICES\n" in run.report
    assert "Search choice 1" in run.report
    assert "What it chooses: which convention explanation applies" in run.report
    assert "Related card: card tracked throughout this game as 4" in run.report
    assert "Supporting explanation: stored explanation 5" in run.report
    assert "Turn being reconsidered: after 0 actions" in run.report
    assert "Convention check: stored check 3" in run.report
    assert "Possible values: 2" in run.report
    assert "Needed for this calculation: yes" in run.report
    assert "Values tried: 4" in run.report
    assert "Possible continuations: 3" in run.report
    assert "Contradictory continuations: 1" in run.report
    assert "Completed remaining paths: 2" in run.report
    assert "Search choice 2" in run.report
    assert "Needed for this calculation: no" in run.report
    assert (
        "Some search choices omitted because the display limit was reached: yes"
        in run.report
    )


@pytest.mark.jax
def test_illegal_preset_stops_before_target_hsm_dispatch() -> None:
    """An illegal traversal action is never substituted and starts no HSM."""

    run = run_profile(
        ProfileConfig(replay_boundary=2, preset_action_ids=(0, 5)),
        implementation=_FastSelectedHSM(),
    )

    assert not run.success
    assert run.failure_kind is ProfileWorkerFailureKind.RUN_FAILURE
    assert "An earlier action was not legal" in run.report
    assert "Explanation: Action ID 0 was not legal at that turn." in run.report
    assert "Earlier turns analyzed for conventions: 0" in run.report
    assert "Boundary action catalogues analyzed for conventions: 0" in run.report
    assert "Game steps run: 1" in run.report
    assert "Starting boundary inspection: n/a" in run.report
    assert "TRAVERSAL_ILLEGAL_ACTION" not in run.report
    assert "HSM" not in run.report


@pytest.mark.jax
def test_target_hsm_failure_is_typed_without_partial_semantic_output() -> None:
    """The unified target returns one canonical HSM failure report."""

    run = run_profile(
        ProfileConfig(replay_boundary=0, preset_action_ids=()),
        implementation=_FastSelectedHSM(succeed=False),
    )

    assert not run.success
    assert run.failure_kind is ProfileWorkerFailureKind.HSM_EVALUATION
    assert "Convention calculation failed" in run.report
    assert "Boundary action catalogues analyzed for conventions: 1" in run.report
    assert "\nPARTIAL CALCULATION WORK\n" in run.report
    assert "Card beliefs and action results published: no" in run.report
    assert "Possible values tried before the failure: 7" in run.report
    assert "Completed search paths before the failure: 3" in run.report
    assert "Counts that reached their storage limit: none" in run.report
    assert "GAME STATE AND CARD BELIEFS" not in run.report
    assert "ACTIONS EXPLAINED" not in run.report
    assert "HSM" not in run.report
    assert "Final convention result:" not in run.report
    assert "Diagnoses:" not in run.report


def test_success_report_distinguishes_host_timing_from_hsm_regions() -> None:
    """The stable report does not imply sequential internal executables."""

    report = hsm_profile._format_production_success_report(
        ProfileConfig(replay_boundary=1, preset_action_ids=(5,)),
        identity_context=hsm_profile._IdentityContext(
            names_by_seat=("Alice", "Bob"),
            roster_player_by_seat=(0, 1),
            observer_seat=0,
            acting_seat=0,
        ),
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

    assert "TIME MEASURED BY THIS COMPUTER" in report
    assert "JAX/XLA TIMING" in report
    assert "Complete convention analysis: n/a" in report
    assert "Compiled operations can overlap or be rearranged" in report
    assert "SHARED HSM STAGE LIFECYCLE" not in report
    assert "Average Branch Time" not in report


def test_trace_parser_attributes_the_real_profile_catalogue_scope(tmp_path) -> None:
    """Trace regions are nested under the read-only catalogue root."""

    trace = {
        "traceEvents": [
            {
                "name": PROFILE_CATALOGUE_HSM_SCOPE,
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

    assert measurements[0].name == PROFILE_CATALOGUE_HSM_SCOPE
    assert measurements[0].parent is None
    assert measurements[0].elapsed_seconds == 0.001
    assert all(
        measurement.parent == PROFILE_CATALOGUE_HSM_SCOPE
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
    assert "\nRESOURCE SAFETY\n" in output.out
    assert "Compiling the game logic" in output.out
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
                "Play card 0 (5)  ✓ FOLLOWS  POLICY WOULD CHOOSE\\n"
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
        "_profile_worker_command",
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

    status = main(
        (
            "--preset-actions",
            "",
            "--policy-checkpoint",
            "models/policy.safetensors",
        )
    )

    rendered = output.getvalue()
    plain = re.sub(r"\x1b\[[0-9;]*[A-Za-z]", "", rendered)
    assert status == 0
    assert "\x1b[34m" in rendered
    assert "\x1b[1;37mRUN CONTEXT\x1b[0m" in rendered
    assert "\x1b[32m✓ FOLLOWS\x1b[0m" in rendered
    assert "\x1b[31m✗ VIOLATES\x1b[0m" in rendered
    assert (
        "\x1b[2;37m  Responses: Play \x1b[0m\x1b[32m✓\x1b[0m"
        in rendered
    )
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
    assert all(
        len(line) <= terminal_columns - 1 for line in plain.splitlines()
    )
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
        "_profile_worker_command",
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
        "_profile_worker_command",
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
    assert "Progress — Preparing the game state" in output.out
    for internal_term in (
        "HSM",
        "phase=",
        "process-tree",
        "RSS",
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
        "_profile_worker_command",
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
    for internal_term in (
        "HSM",
        "worker",
        "SecretImplementationError",
        "exception type",
        "observer-legal",
        "process-tree",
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
    assert "Compiled step programs built: 1" in completed.stdout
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
        line.startswith("Clue ") and " to Bob " in line
        for line in action_headers
    )
    assert (
        f"Exact solver invocations: {len(action_headers)}"
        in completed.stdout
    )
    assert "No policy supplied." in completed.stdout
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
    assert "\nHSM REUSE AND SCHEDULING\n" in completed.stdout
    assert "\nJAX/XLA TIMING\n" in completed.stdout
    structured = json.loads(json_output.read_text(encoding="utf-8"))
    assert structured["schema_version"] == 1
    assert structured["coordinates"]["num_players"] == num_players
    assert structured["coordinates"]["replay_boundary"] == 0
    assert (
        structured["hsm"]["search"]["exact_solver_invocations"]
        == len(action_headers)
    )
    assert "_mask" not in completed.stdout
