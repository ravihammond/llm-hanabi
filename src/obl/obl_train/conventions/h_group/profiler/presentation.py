"""Shared completed host results for standalone and socket execution."""

from dataclasses import replace
from time import perf_counter
from typing import Any

from .report import BoundaryReport, structured_boundary
from .text import render_boundary


def boundary_result(report: BoundaryReport) -> dict[str, Any]:
    """Render one snapshot and retain the measured rendering cost in its output."""
    started = perf_counter()
    render_boundary(report)
    report = replace(
        report, timings={**report.timings, "rendering": perf_counter() - started}
    )
    return {"text": render_boundary(report), "document": structured_boundary(report)}
