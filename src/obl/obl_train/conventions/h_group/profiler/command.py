"""Compose the installed hsm-profiler command."""

from __future__ import annotations

import json
from pathlib import Path
from time import monotonic

from .configuration import ProfilerCommandConfig, parse_profile_args
from .boundary_catalogue import BoundaryCatalogueInspectionConfig
from .progress import (
    BoundaryCatalogueProgressPlan,
    SelectedRolloutTimingProgressPlan,
)
from .report import (
    build_boundary_catalogue_report,
    with_boundary_catalogue_projection_timings,
)
from .structured import boundary_catalogue_structured_result
from .supervision import supervise_profile_worker
from .terminal import present
from .text import render_boundary_catalogue_text
from .timing_configuration import SelectedRolloutTimingConfig
from .timing_failure import TimingFailureCode
from .timing_report import (
    build_selected_rollout_failure,
    build_selected_rollout_failure_from_supervised,
)
from .timing_structured import (
    selected_rollout_timing_structured_result,
    timing_success_from_worker,
)
from .timing_text import render_selected_rollout_timing_text
from .worker import worker_command as profile_worker_command


def _write_structured(path: str | None, structured: dict[str, object]) -> None:
    """Write one selected workload document when requested."""

    if path is not None:
        Path(path).expanduser().write_text(
            json.dumps(structured, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )


def _run_boundary(config: ProfilerCommandConfig, command_started: float) -> int:
    """Compose the unchanged Boundary Catalogue Inspection workload."""

    assert isinstance(config.workload, BoundaryCatalogueInspectionConfig)
    workload = config.workload
    shared = config.shared
    supervised = supervise_profile_worker(
        command=profile_worker_command(workload),
        timeout_seconds=shared.timeout_seconds,
        heartbeat_interval_seconds=shared.heartbeat_interval_seconds,
        sample_interval_seconds=shared.sample_interval_seconds,
        termination_grace_seconds=shared.termination_grace_seconds,
        command_started=command_started,
        progress_plan=BoundaryCatalogueProgressPlan(),
    )
    report = build_boundary_catalogue_report(workload, shared, supervised)
    rendering_started = monotonic()
    render_boundary_catalogue_text(report)
    boundary_catalogue_structured_result(report)
    report = with_boundary_catalogue_projection_timings(
        report,
        rendering_seconds=monotonic() - rendering_started,
        whole_command_seconds=monotonic() - command_started,
    )
    text_report = render_boundary_catalogue_text(report)
    structured = boundary_catalogue_structured_result(report)
    _write_structured(shared.json_output, structured)
    present(
        text_report,
        success=report.success,
        worker_stdout=supervised.worker_stdout,
    )
    return 0 if report.success else 1


def _run_timing(config: ProfilerCommandConfig, command_started: float) -> int:
    """Compose Selected Rollout Timing through its private result union."""

    assert isinstance(config.workload, SelectedRolloutTimingConfig)
    workload = config.workload
    shared = config.shared
    plan = SelectedRolloutTimingProgressPlan(
        game_seeds=tuple(range(workload.num_games)),
        hsm_enabled=workload.hsm_enabled,
    )
    supervised = supervise_profile_worker(
        command=profile_worker_command(workload),
        timeout_seconds=shared.timeout_seconds,
        heartbeat_interval_seconds=shared.heartbeat_interval_seconds,
        sample_interval_seconds=shared.sample_interval_seconds,
        termination_grace_seconds=shared.termination_grace_seconds,
        command_started=command_started,
        progress_plan=plan,
    )
    if supervised.success:
        try:
            report = timing_success_from_worker(supervised.host_result, workload)
        except ValueError:
            report = build_selected_rollout_failure(
                TimingFailureCode.MALFORMED_PROTOCOL,
                "The timing worker success result was malformed.",
            )
    else:
        report = build_selected_rollout_failure_from_supervised(supervised)
    structured = selected_rollout_timing_structured_result(report)
    _write_structured(shared.json_output, structured)
    text_report = (
        render_selected_rollout_timing_text(report)
        if report.success
        else f"SELECTED ROLLOUT TIMING FAILED\n{report.outcome.message}\n"
    )
    present(text_report, success=report.success, worker_stdout=supervised.worker_stdout)
    return 0 if report.success else 1


def main(argv: tuple[str, ...] | list[str] | None = None) -> int:
    """Run the installed command's closed workload union."""

    command_started = monotonic()
    config = parse_profile_args(argv)
    if isinstance(config.workload, SelectedRolloutTimingConfig):
        return _run_timing(config, command_started)
    return _run_boundary(config, command_started)
