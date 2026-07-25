"""Process and runner behavior for one-boundary HSM profiling."""

from __future__ import annotations

from pathlib import Path

import jax.numpy as jnp
import pytest

from obl.obl_train.conventions.h_group.archive import ArchiveReplaySpine
from obl.obl_train.conventions.h_group.contract import (
    ExactStatus,
    FullDiagnosticMode,
    empty_hsm_result,
)
from obl.obl_train.conventions.h_group.outcomes import full_diagnostic_outcome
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
    InstrumentedArchiveReplaySpine,
)
from obl.obl_train.conventions.h_group.manifests import InstrumentationMode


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
        self.requests.append(request)
        self.transition_counts.append(int(archive.transition_count))
        result = empty_hsm_result(
            generation_id=archive.generation_id,
            request=request,
            exact_status=ExactStatus.EXACT_TRUSTED,
        )
        return full_diagnostic_outcome(result, request)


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
    assert int(request.perspective_player) == 0
    assert bool(request.legal_action_mask[5])
    assert run.report.startswith("HSM ONE-BOUNDARY PROFILE\n")
    assert [
        line for line in run.report.splitlines() if line in {"RUN", "TIMING", "WORK"}
    ] == ["RUN", "TIMING", "WORK"]


@pytest.mark.jax
def test_runner_evaluates_from_next_roster_player_not_actor_seat() -> None:
    """A shuffled Seat Order selects the Roster Player as HSM perspective."""

    implementation = _CountingProfileImplementation()

    run = run_profile(
        ProfileConfig(run_seed=0, replay_boundary=0, preset_action_ids=()),
        implementation=implementation,
    )

    assert run.success
    assert int(implementation.requests[0].perspective_player) == 1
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
        parse_profile_args(("--turn", "1", "--preset-actions", "5,6"))
    with pytest.raises(SystemExit):
        parse_profile_args(("--turn", "0", "--preset-actions", ""))


@pytest.mark.jax
def test_command_initialization_failure_exits_unsuccessfully(tmp_path, capsys) -> None:
    """Policy initialization failure still emits a compact process report."""

    exit_status = main(("--policy", str(tmp_path)))

    output = capsys.readouterr().out
    assert exit_status == 1
    assert output.startswith("HSM ONE-BOUNDARY PROFILE\n")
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
                exact_status=ExactStatus.EXACT_TRUSTED,
            )
            result = result.replace(
                solver_diagnostics=result.solver_diagnostics.replace(
                    retained_interpretation_count=jnp.asarray(0, dtype=jnp.int32)
                )
            )
            return full_diagnostic_outcome(result, request)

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
    assert "Propagation Steps: n/a" in run.report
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
        "HSM ONE-BOUNDARY PROFILE\n"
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
        "Sliced Items: n/a\n"
        "Propagation Steps: n/a\n"
        "Exact Queries: n/a\n"
        "Branches: n/a\n"
        "Pruned Branches: n/a\n"
        "Merged Diagnoses: n/a\n"
        "Diagnoses: n/a\n"
        "Mistaken Actions: n/a\n"
        "Cache Hits: n/a\n"
        "Cache Misses: n/a\n"
        "Capacity Pressure: n/a\n"
    )
