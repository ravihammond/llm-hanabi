"""Failure-atomic Selected Rollout Timing behavior."""

import json
import io
import sys
from pathlib import Path
from unittest import mock

import pytest
import numpy as np

from obl.obl_train.conventions.h_group.profiler.rollout_execution import (
    execute_compiled_rollout,
)
from obl.obl_train.conventions.h_group.profiler.timing_collector import (
    TimedTurnCollector,
)

from obl.obl_train.conventions.h_group.profiler.timing_failure import (
    TimingDiagnostic,
    TimingFailureCode,
    TimingFailureGroup,
    SelectedRolloutTimingError,
)
from obl.obl_train.conventions.h_group.profiler.timing_report import (
    SelectedRolloutTimingReport,
    SelectedRolloutTimingSuccess,
    build_selected_rollout_failure,
    build_selected_rollout_failure_from_supervised,
)
from obl.obl_train.conventions.h_group.profiler.timing_text import (
    render_selected_rollout_timing_text,
)
from obl.obl_train.conventions.h_group.profiler.timing_structured import (
    selected_rollout_timing_structured_result,
)
from obl.obl_train.conventions.h_group.profiler.progress import (
    SelectedRolloutTimingProgressPlan,
)
from obl.obl_train.conventions.h_group.profiler.protocol import (
    BoundaryCataloguePhase,
    SELECTED_ROLLOUT_TIMING_PHASES,
)
from obl.obl_train.conventions.h_group.profiler.resources import ProcessCleanup
from obl.obl_train.conventions.h_group.profiler.supervision import (
    supervise_profile_worker,
)
from tests.obl.obl_train.conventions.h_group.profiler_command_test_support import (
    protocol_worker_source,
)


def test_timing_failure_groups_own_bounded_coordinate_diagnostics() -> None:
    """Timing failures retain known coordinates without partial result facts."""

    diagnostic = TimingDiagnostic.from_facts(
        game_index=2,
        game_seed=2,
        timed_turn=7,
        action=19,
        fact="authority chronology",
        expected={"actor": 3},
        observed={"actor": 4, "private": "x" * 2_000},
    )
    report = build_selected_rollout_failure(
        TimingFailureCode.HISTORY_DIVERGENCE,
        "Raw authority and CanonicalReplay diverged.",
        diagnostic=diagnostic,
    )

    structured = selected_rollout_timing_structured_result(report)
    outcome = structured["outcome"]
    assert outcome["kind"] == "failure"
    assert outcome["group"] == TimingFailureGroup.EXECUTION_INTEGRITY.value
    assert outcome["code"] == TimingFailureCode.HISTORY_DIVERGENCE.value
    diagnostic_outcome = outcome["diagnostic"]
    observed = diagnostic_outcome["observed"]
    assert {
        key: value for key, value in diagnostic_outcome.items() if key != "observed"
    } == {
        "game_index": 2,
        "game_seed": 2,
        "timed_turn": 7,
        "action": 19,
        "fact": "authority chronology",
        "expected": '{"actor":3}',
    }
    assert observed.startswith('{"actor":4,"private":"')
    assert observed.endswith("…")
    assert len(observed) == 256
    encoded = json.dumps(structured).lower()
    assert len(encoded) < 1_024
    for forbidden in (
        "timed_turns",
        "duration_ns",
        "total_duration",
        "arithmetic_mean",
        '"games"',
    ):
        assert forbidden not in encoded


def test_stable_codes_cover_all_three_timing_owned_failure_groups() -> None:
    """Execution, runtime, and supervision defects have stable categories."""

    assert (
        TimingFailureCode.ILLEGAL_ACTION.group
        is TimingFailureGroup.EXECUTION_INTEGRITY
    )
    assert "CORPUS_INVALID" not in TimingFailureCode.__members__
    assert "HISTORY_INVALID" not in TimingFailureCode.__members__
    assert "CORPUS_HISTORY" not in TimingFailureGroup.__members__
    assert (
        TimingFailureCode.CALLBACK_PROTOCOL.group is TimingFailureGroup.ROLLOUT_RUNTIME
    )
    assert (
        TimingFailureCode.CLEANUP_FAILURE.group is TimingFailureGroup.SHARED_SUPERVISION
    )


@pytest.mark.parametrize(
    ("defect", "expected_code"),
    (
        ("runtime", TimingFailureCode.ROLLOUT_RUNTIME),
        ("synchronization", TimingFailureCode.SYNCHRONIZATION),
        ("callback_snapshot", TimingFailureCode.CALLBACK_PROTOCOL),
    ),
)
def test_compiled_execution_defects_are_fatal_without_partial_snapshot(
    defect: str,
    expected_code: TimingFailureCode,
) -> None:
    """Runtime, synchronization, and callback defects abort the one invocation."""

    events = []

    class Executable:
        def __call__(self, value):
            events.append("invoke")
            if defect == "runtime":
                raise RuntimeError("private runtime detail")
            return value

    class Lowered:
        def compile(self):
            return Executable()

    class Jitted:
        def lower(self, _value):
            return Lowered()

    class Collector:
        def snapshot(self):
            events.append("snapshot")
            if defect == "callback_snapshot":
                raise ValueError("unmatched callback")
            return ()

    def synchronize(value):
        events.append("synchronize")
        if defect == "synchronization":
            raise RuntimeError("private synchronization detail")
        return value

    with pytest.raises(SelectedRolloutTimingError) as failure:
        execute_compiled_rollout(
            Jitted(),
            "initial",
            Collector(),
            block_until_ready=synchronize,
            effects_barrier=lambda: events.append("barrier"),
        )

    assert failure.value.code is expected_code
    assert failure.value.group is TimingFailureGroup.ROLLOUT_RUNTIME
    if defect == "synchronization":
        assert "snapshot" not in events


@pytest.mark.parametrize(
    ("defect", "expected_code"),
    (
        ("pair_order", TimingFailureCode.CALLBACK_PROTOCOL),
        ("mask", TimingFailureCode.CALLBACK_MASK),
    ),
)
def test_callback_protocol_and_mask_defects_have_distinct_fatal_codes(
    defect: str,
    expected_code: TimingFailureCode,
) -> None:
    """Collector rejection identifies ordering separately from active masks."""

    collector = TimedTurnCollector(capacity=2)
    with pytest.raises(SelectedRolloutTimingError) as failure:
        if defect == "pair_order":
            collector.start(1, np.asarray([True], dtype=np.bool_))
        else:
            collector.start(0, np.asarray([False], dtype=np.bool_))

    assert failure.value.code is expected_code
    assert failure.value.diagnostic is not None
    assert failure.value.diagnostic.timed_turn == (1 if defect == "pair_order" else 0)


def _supervise_timing_worker(worker: Path):
    """Run one test-owned timing worker through shared process supervision."""

    return supervise_profile_worker(
        command=(sys.executable, str(worker)),
        timeout_seconds=2.0,
        heartbeat_interval_seconds=0.05,
        sample_interval_seconds=0.01,
        termination_grace_seconds=0.05,
        progress_stream=io.StringIO(),
        progress_plan=SelectedRolloutTimingProgressPlan(
            game_seeds=(0,),
            hsm_enabled=True,
        ),
    )


@pytest.mark.parametrize(
    ("scenario", "statements", "expected_code"),
    (
        (
            "paired_turn",
            (
                "send(3, {'event': 'start', 'turn': 0})",
                "send(3, {'event': 'complete', 'turn': 1, 'duration_ns': 7})",
                "raise SystemExit(1)",
            ),
            TimingFailureCode.MALFORMED_PROTOCOL,
        ),
        (
            "post_terminal",
            (
                "send(2, {'outcome': 'failure', 'failure_type': 'run_failure', "
                "'host_failure': {'code': 'ROLLOUT_RUNTIME', 'message': 'failed'}})",
                "send(3, {'event': 'start', 'turn': 0})",
                "raise SystemExit(1)",
            ),
            TimingFailureCode.MALFORMED_PROTOCOL,
        ),
        (
            "callback_mask",
            (
                "send(3, {'event': 'start', 'turn': 0})",
                "send(3, {'event': 'complete', 'turn': 0, 'duration_ns': 7})",
                "send(2, {'outcome': 'failure', 'failure_type': 'run_failure', "
                "'host_failure': {'code': 'CALLBACK_MASK', 'message': 'mask diverged', "
                "'diagnostic': {'timed_turn': 0, 'fact': 'callback active mask', "
                "'expected': '[0]', 'observed': '[1]'}}})",
                "raise SystemExit(1)",
            ),
            TimingFailureCode.CALLBACK_MASK,
        ),
        (
            "runtime",
            (
                "send(2, {'outcome': 'failure', 'failure_type': 'run_failure', "
                "'host_failure': {'code': 'ROLLOUT_RUNTIME', 'message': 'runtime failed'}})",
                "raise SystemExit(1)",
            ),
            TimingFailureCode.ROLLOUT_RUNTIME,
        ),
        (
            "hsm",
            (
                "send(2, {'outcome': 'failure', 'failure_type': 'hsm_evaluation', "
                "'host_failure': {'code': 'HSM_RUNTIME', 'message': 'HSM failed'}})",
                "raise SystemExit(1)",
            ),
            TimingFailureCode.HSM_RUNTIME,
        ),
        (
            "synchronization",
            (
                "send(2, {'outcome': 'failure', 'failure_type': 'run_failure', "
                "'host_failure': {'code': 'SYNCHRONIZATION', 'message': 'sync failed'}})",
                "raise SystemExit(1)",
            ),
            TimingFailureCode.SYNCHRONIZATION,
        ),
        (
            "unexpected_exit",
            ("raise SystemExit(7)",),
            TimingFailureCode.UNEXPECTED_EXIT,
        ),
        (
            "crash",
            (
                "import signal",
                "os.kill(os.getpid(), signal.SIGKILL)",
            ),
            TimingFailureCode.WORKER_CRASH,
        ),
    ),
)
def test_injected_worker_faults_publish_only_one_atomic_failure(
    tmp_path: Path,
    scenario: str,
    statements: tuple[str, ...],
    expected_code: TimingFailureCode,
) -> None:
    """Worker and transport faults discard every observed partial completion."""

    del scenario
    worker = tmp_path / "timing_failure_worker.py"
    worker.write_text(protocol_worker_source(*statements), encoding="utf-8")

    supervised = _supervise_timing_worker(worker)
    report = build_selected_rollout_failure_from_supervised(supervised)
    structured = selected_rollout_timing_structured_result(report)

    assert supervised.success is False
    assert supervised.worker_exit_code != 0
    assert structured["outcome"]["code"] == expected_code.value
    encoded = json.dumps(structured).lower()
    for forbidden in ("timed_turns", "duration_ns", "total", "mean", '"games"'):
        assert forbidden not in encoded


def test_cleanup_failure_overrides_injected_worker_success(tmp_path: Path) -> None:
    """A complete worker result cannot survive failed process-tree cleanup."""

    worker = tmp_path / "cleanup_failure_worker.py"
    worker.write_text(
        protocol_worker_source(
            *(
                f"send(1, {{'phase': '{phase.value}'}})"
                for phase in SELECTED_ROLLOUT_TIMING_PHASES
            ),
            "send(2, {'outcome': 'success', 'host_result': {'partial': 'forbidden'}})",
        ),
        encoding="utf-8",
    )
    failed_cleanup = ProcessCleanup(False, ("cleanup failed",))

    with mock.patch(
        "obl.obl_train.conventions.h_group.profiler.supervision.terminate_process_group",
        return_value=failed_cleanup,
    ):
        supervised = _supervise_timing_worker(worker)
    structured = selected_rollout_timing_structured_result(
        build_selected_rollout_failure_from_supervised(supervised)
    )

    assert structured["outcome"]["code"] == TimingFailureCode.CLEANUP_FAILURE.value
    assert "partial" not in json.dumps(structured)


def test_normal_terminal_causes_remain_independent_and_may_coincide() -> None:
    """Life, fireworks, and deck exhaustion are completion facts, not failures."""

    common = {
        "action_count": 1,
        "raw_jaxmarl_score": 0,
        "physical_fireworks_score": 0,
        "life_tokens": 0,
        "information_tokens": 0,
        "remaining_deck_count": 0,
    }
    report = SelectedRolloutTimingReport(
        SelectedRolloutTimingSuccess(
            context={},
            timed_turns=({"turn": 0, "duration_ns": 1},),
            summary={
                "timed_turn_count": 1,
                "total_duration_ns": 1,
                "arithmetic_mean_duration_ns": 1.0,
            },
            games=(
                {
                    **common,
                    "game_seed": 0,
                    "life_exhausted": True,
                    "fireworks_complete": False,
                    "deck_exhausted": False,
                },
                {
                    **common,
                    "game_seed": 1,
                    "life_exhausted": True,
                    "fireworks_complete": True,
                    "deck_exhausted": True,
                },
            ),
        )
    )

    rendered = render_selected_rollout_timing_text(report)
    assert "terminal: life exhausted\n" in rendered
    assert "terminal: life exhausted + fireworks complete + deck exhausted" in rendered
    assert report.success is True


def test_cli_misuse_fails_before_worker_launch(monkeypatch) -> None:
    """Argument errors remain parser-owned usage failures outside supervision."""

    from obl.obl_train.conventions.h_group.profiler import command

    launch = mock.Mock()
    monkeypatch.setattr(command, "profile_worker_command", launch)

    with pytest.raises(SystemExit) as failure:
        command.main(("--timeout-seconds", "0"))

    assert failure.value.code == 2
    launch.assert_not_called()
