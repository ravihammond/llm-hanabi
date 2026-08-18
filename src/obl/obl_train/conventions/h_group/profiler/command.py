"""Compose the installed hsm-profiler command."""

from __future__ import annotations

import json
from pathlib import Path
from time import monotonic

from .configuration import parse_profile_args
from .progress import BoundaryCatalogueProgressPlan
from .report import (
    build_boundary_catalogue_report,
    with_boundary_catalogue_projection_timings,
)
from .structured import boundary_catalogue_structured_result
from .supervision import supervise_profile_worker
from .terminal import present
from .text import render_boundary_catalogue_text
from .worker import worker_command as profile_worker_command


def main(argv: tuple[str, ...] | list[str] | None = None) -> int:
    """Run the sole supported profiler process seam."""

    command_started = monotonic()
    config = parse_profile_args(argv)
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
    if shared.json_output is not None:
        Path(shared.json_output).expanduser().write_text(
            json.dumps(structured, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    present(
        text_report,
        success=report.success,
        worker_stdout=supervised.worker_stdout,
    )
    return 0 if report.success else 1
