"""Installed command for the standalone forward-HSM profiler."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from time import perf_counter

from .configuration import parse_args
from .inspection import inspect_boundary
from .report import structured_boundary
from .rollout import time_rollout
from .terminal import present
from .text import render_boundary


def _write_json(destination: str | None, document: dict[str, object]) -> None:
    """Write the selected replacement schema when requested."""

    if destination is not None:
        Path(destination).expanduser().write_text(
            json.dumps(document, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )


def main(argv: list[str] | tuple[str, ...] | None = None) -> int:
    """Run Boundary Catalogue Inspection or Selected Rollout Timing."""

    config = parse_args(argv)
    if not config.inspect_boundary:
        result = time_rollout(config)
        _write_json(config.json_output, result)
        present(result["text"], success=True)
        return 0
    report = inspect_boundary(config)
    rendering_started = perf_counter()
    text = render_boundary(report)
    rendering = perf_counter() - rendering_started
    timings = {**report.timings, "rendering": rendering}
    report = replace(report, timings=timings)
    text = render_boundary(report)
    _write_json(config.json_output, structured_boundary(report))
    present(text, success=True)
    return 0
