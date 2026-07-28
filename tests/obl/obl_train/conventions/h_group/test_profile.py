"""Process and runner behavior for the HSM profiler."""

from __future__ import annotations

import gzip
import inspect
import json
import sys
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import pytest

from obl.obl_train.conventions.h_group import archive as hsm_archive
from obl.obl_train.conventions.h_group import api as hsm_api
from obl.obl_train.conventions.h_group import compiler as hsm_compiler
from obl.obl_train.conventions.h_group import profile as hsm_profile
from obl.obl_train.conventions.h_group import (
    profile_instrumentation as hsm_profile_instrumentation,
)
from obl.obl_train.conventions.h_group.archive import ArchiveReplaySpine
from obl.obl_train.conventions.h_group.config import semantic_profile_from_config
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
    unavailable_stage_measurements,
)
from obl.obl_train.conventions.h_group.profile_supervisor import (
    ProfileWorkerFailureKind,
    ProfileWorkerPhase,
    supervise_profile_worker,
)
from obl.obl_train.conventions.h_group.profile_worker import (
    decode_profile_config,
    encode_profile_config,
)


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
                "send({'kind': 'phase', 'phase': 'lowering'})",
                "send({'kind': 'phase', 'phase': 'compilation'})",
                "send({'kind': 'phase', 'phase': 'evaluation'})",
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
    assert result.worker_exit_code == 0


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
    assert result.report == "typed failure report\n"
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
    assert "status 7" in result.report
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


def test_supervised_worker_preserves_unexpected_exception_details(tmp_path) -> None:
    """An orderly worker can return an unexpected exception with traceback."""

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
    assert "RuntimeError: boom" in result.report
    assert "trace details" in result.report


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
    assert output.out == "supervised report\n"
    assert output.err == ""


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
                "fd = int(os.environ['HSM_PROFILER_PROTOCOL_FD'])",
                "stream = os.fdopen(fd, 'w', encoding='utf-8', buffering=1)",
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
    assert output.err == "typed failure\n"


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
        ("request_archive_projection", "hsm_evaluation"),
        ("semantic_compilation", "hsm_evaluation"),
        ("backwards_slicing", "hsm_evaluation"),
        ("propagation_canonicalization", "hsm_evaluation"),
        ("exact_solving", "hsm_evaluation"),
        ("result_projection", "hsm_evaluation"),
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
                "name": "hsm_evaluation/semantic_compilation/row",
                "pid": 1,
                "tid": 2,
                "ts": 200.0,
                "dur": 100.0,
            },
            {
                "ph": "X",
                "name": "hsm_evaluation/semantic_compilation/row",
                "pid": 1,
                "tid": 2,
                "ts": 250.0,
                "dur": 100.0,
            },
            {
                "ph": "X",
                "name": "hsm_evaluation/semantic_compilation/row",
                "pid": 1,
                "tid": 2,
                "ts": 500.0,
                "dur": 100.0,
            },
            {
                "ph": "X",
                "name": "hsm_evaluation/exact_solving/branch",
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
    assert spans["semantic_compilation"].elapsed_seconds == 0.00025
    assert spans["exact_solving"].elapsed_seconds == 0.0002
    assert spans["backwards_slicing"].elapsed_seconds is None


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


def test_profile_dispatch_lowers_compiles_dispatches_and_synchronizes_once() -> None:
    """The profiling runner owns exactly one executable call and one final wait."""

    events = []
    phases = []
    device_result = object()

    class _Executable:
        def __call__(self, archive, legal_action_mask):
            events.append(("dispatch", archive, legal_action_mask))
            return device_result

    class _Lowered:
        def compile(self):
            events.append(("compile",))
            return _Executable()

    class _Operation:
        def lower(self, archive, legal_action_mask):
            events.append(("lower", archive, legal_action_mask))
            return _Lowered()

    now = iter(range(0, 6_000_000, 1_000_000))
    trace_capture = SimpleNamespace(measurements=unavailable_stage_measurements())
    dispatched = hsm_profile._compile_dispatch_and_synchronize_profiled(
        _Operation(),
        "archive",
        "legal",
        clock_ns=lambda: next(now),
        synchronize=lambda result: events.append(("synchronize", result)),
        trace_collector=lambda: nullcontext(trace_capture),
        phase_callback=phases.append,
    )

    assert events == [
        ("lower", "archive", "legal"),
        ("compile",),
        ("dispatch", "archive", "legal"),
        ("synchronize", device_result),
    ]
    assert dispatched.device_result is device_result
    assert dispatched.lowering_seconds == 0.001
    assert dispatched.compilation_seconds == 0.001
    assert dispatched.evaluation_seconds == 0.001
    assert dispatched.synchronization_seconds == 0.001
    assert dispatched.stage_measurements == trace_capture.measurements
    assert phases == [
        ProfileWorkerPhase.LOWERING,
        ProfileWorkerPhase.COMPILATION,
        ProfileWorkerPhase.EVALUATION,
        ProfileWorkerPhase.SYNCHRONIZATION,
    ]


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

    profiled_result = object()

    class _ProfileStageAdapter:
        def evaluate(self, archive, request, recorder, *, detail):
            del archive, request, recorder, detail
            return profiled_result

    implementation = InstrumentedArchiveReplaySpine(
        stage_adapter=_ProfileStageAdapter()
    )

    result = hsm_api.evaluate_hsm(
        implementation,
        archive=object(),
        target_boundary=jnp.asarray(0, dtype=jnp.int16),
        evidence_boundary=jnp.asarray(0, dtype=jnp.int16),
        perspective_player=jnp.asarray(0, dtype=jnp.int8),
        action_count=jnp.asarray(20, dtype=jnp.int8),
        noop_action_id=jnp.asarray(19, dtype=jnp.int8),
        legal_action_mask=jnp.ones((20,), dtype=jnp.bool_),
        semantic_profile=semantic_profile_from_config({}),
        output_mode=FullDiagnosticMode(),
    )

    assert result is profiled_result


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
        "Slice Roots: n/a",
        "Backwards-Sliced Items: n/a",
        "Propagation-Settled Queries: n/a",
        "Propagation-Executed Queries: n/a",
        "Exact Queries: n/a",
        "Witness Results: n/a",
        "Exhaustion Results: n/a",
        "Branches: n/a",
        "Impossible Children: n/a",
        "Semantic Don't-Cares: n/a",
        "Residual Merges: n/a",
        "Diagnosis Merges: n/a",
        "Correctness Capacity Pressure: n/a",
        "Backpressure Events: n/a",
        "Cache Hits: n/a",
        "Cache Misses: n/a",
        "Cache Fallbacks: n/a",
        "Retained Diagnoses: n/a",
        "Mistaken Actions: n/a",
    )
    report_rows = run.report.splitlines()
    positions = [report_rows.index(row) for row in expected_rows]
    assert positions == sorted(positions)


@pytest.mark.jax
def test_explicit_ordinary_stages_match_the_public_full_diagnostic() -> None:
    """Reusable semantic stages preserve the ordinary backend byte-for-byte."""

    class _StageParityImplementation(ArchiveReplaySpine):
        public_outcome = None
        staged_outcome = None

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
            self.public_outcome = super().evaluate_hsm(
                archive,
                request,
                output_mode=output_mode,
                selected_action_id=selected_action_id,
            )
            projection = hsm_archive.project_observer_replay(archive, request)
            compilation = hsm_compiler.compile_chronological_knowledge(
                projection, request
            )
            result = hsm_compiler.project_compiled_knowledge(
                projection, request, compilation
            )
            self.staged_outcome = full_diagnostic_outcome(result, request)
            return self.public_outcome

    implementation = _StageParityImplementation()

    run_profile(
        ProfileConfig(replay_boundary=0, preset_action_ids=()),
        implementation=implementation,
    )

    public_leaves = jax.tree_util.tree_leaves(implementation.public_outcome)
    staged_leaves = jax.tree_util.tree_leaves(implementation.staged_outcome)
    assert len(public_leaves) == len(staged_leaves)
    assert all(
        bool(jnp.array_equal(public, staged))
        for public, staged in zip(public_leaves, staged_leaves, strict=True)
    )


@pytest.mark.jax
def test_ordinary_lowered_hlo_has_no_profile_recorder() -> None:
    """Ordinary full diagnostics contain no dormant profiling state or branches."""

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
    ordinary_hlo = ordinary_operation.lower(archive, request).as_text()

    ordinary_parameters = inspect.signature(ArchiveReplaySpine.evaluate_hsm).parameters
    assert "instrumentation_mode" not in ordinary_parameters
    assert "profile_instrumentation" not in ordinary_hlo
    assert "device_measurement_recorder" not in ordinary_hlo.lower()
    assert "tensor<26xui32>" not in ordinary_hlo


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
    assert "Child Span Stable Projection:" in run.report
    assert [
        line for line in run.report.splitlines() if line in {"RUN", "TIMING", "WORK"}
    ] == ["RUN", "TIMING", "WORK"]


@pytest.mark.jax
def test_success_report_has_stable_golden_text_and_row_order() -> None:
    """A fake monotonic clock makes the process report byte-for-byte stable."""

    class _Clock:
        def __init__(self) -> None:
            self.now = -1_000_000

        def __call__(self) -> int:
            self.now += 1_000_000
            return self.now

    run = run_profile(
        ProfileConfig(replay_boundary=0, preset_action_ids=()),
        implementation=_CountingProfileImplementation(),
        clock_ns=_Clock(),
    )

    assert run.report == (
        "HSM PROFILER\n"
        "Result: OK\n"
        "Measurements: COMPLETE\n"
        "\n"
        "RUN\n"
        "Run Seed: 0\n"
        "Game Index: 0\n"
        "Game Seed: 0\n"
        "Replay Boundary: 0\n"
        "Acting Roster Player: 1\n"
        "Traversal Source: preset\n"
        "Instrumentation Mode: counters\n"
        "\n"
        "TIMING\n"
        "Startup: 0.001 s\n"
        "Preparation: 0.001 s\n"
        "Traversal: 0.001 s\n"
        "Lowering: n/a\n"
        "Compilation: n/a\n"
        "Compilation Cache: unknown\n"
        "Single Evaluation: 0.001 s\n"
        "Final Synchronization: 0.001 s\n"
        "Host Report Materialization: 0.001 s\n"
        "Additive Total: 0.006 s\n"
        "Slowest Run Phase: Startup (0.001 s)\n"
        "HSM attribution may overlap and does not sum to elapsed time.\n"
        "Stable Projection: n/a\n"
        "Compilation: n/a\n"
        "Backwards Slicing: n/a\n"
        "Propagation/Canonicalization: n/a\n"
        "Exact Solving: n/a\n"
        "Result Projection: n/a\n"
        "Slowest HSM Stage: n/a\n"
        "\n"
        "WORK\n"
        "Compiler Rows Emitted: n/a\n"
        "Compiler Rows Retained: n/a\n"
        "Slice Roots: n/a\n"
        "Backwards-Sliced Items: n/a\n"
        "Propagation-Settled Queries: n/a\n"
        "Propagation-Executed Queries: n/a\n"
        "Exact Queries: n/a\n"
        "Witness Results: n/a\n"
        "Exhaustion Results: n/a\n"
        "Branches: n/a\n"
        "Impossible Children: n/a\n"
        "Semantic Don't-Cares: n/a\n"
        "Residual Merges: n/a\n"
        "Diagnosis Merges: n/a\n"
        "Correctness Capacity Pressure: n/a\n"
        "Backpressure Events: n/a\n"
        "Cache Hits: n/a\n"
        "Cache Misses: n/a\n"
        "Cache Fallbacks: n/a\n"
        "Retained Diagnoses: n/a\n"
        "Mistaken Actions: n/a\n"
    )
