"""Compose the installed hsm-profiler command."""

from __future__ import annotations

import json
from pathlib import Path
from time import monotonic

from .configuration import parse_profile_args
from .report import build_report, with_projection_timings
from .structured import structured_result
from .supervision import supervise_profile_worker
from .terminal import present
from .text import render_text
from .worker import worker_command as profile_worker_command


def main(argv: tuple[str, ...] | list[str] | None = None) -> int:
    """Run the sole supported profiler process seam."""

    command_started = monotonic()
    config = parse_profile_args(argv)
    supervised = supervise_profile_worker(
        command=profile_worker_command(config),
        timeout_seconds=config.timeout_seconds,
        heartbeat_interval_seconds=config.heartbeat_interval_seconds,
        sample_interval_seconds=config.sample_interval_seconds,
        termination_grace_seconds=config.termination_grace_seconds,
        command_started=command_started,
    )
    report = build_report(config, supervised)
    rendering_started = monotonic()
    render_text(report)
    structured_result(report)
    report = with_projection_timings(
        report,
        rendering_seconds=monotonic() - rendering_started,
        whole_command_seconds=monotonic() - command_started,
    )
    text_report = render_text(report)
    structured = structured_result(report)
    if config.json_output is not None:
        Path(config.json_output).expanduser().write_text(
            json.dumps(structured, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    present(
        text_report,
        success=report.success,
        worker_stdout=supervised.worker_stdout,
    )
    return 0 if report.success else 1
