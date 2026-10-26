# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Turn a completed boundary report into text and JSON data.

Use boundary_result after runtime inspection has finished. It measures text
formatting, puts that time on a copied report, and returns the two formats
used by standalone and session commands.
"""

import dataclasses
import time
from typing import Any

from rl.hsm_profiler import report as report_lib
from rl.hsm_profiler import report_text


def boundary_result(report: report_lib.BoundaryReport) -> dict[str, Any]:
    """Format the report and add its text-formatting time.

    Format the report once while timing that work. Copy the report with the
    measured duration, then format that copy and build its JSON data so both
    outputs carry the same timing values.

    Args:
        report: Completed Python report from one boundary inspection.

    Returns:
        A dictionary with text containing the rendered report and document
        containing the versioned boundary schema. Rendering timing is added
        to a fresh snapshot; the input report and its timing dictionary are
        not mutated.
    """
    started = time.perf_counter()
    # Measure the same rendering path before displaying the measured duration.
    report_text.render_boundary(report)
    report = dataclasses.replace(
        report,
        timings={**report.timings, "rendering": time.perf_counter() - started},
    )
    result = {
        "text": report_text.render_boundary(report),
        "document": report_lib.structured_boundary(report),
    }
    # Session clients receive diagnostics beside the unchanged canonical document.
    if report.performance is not None:
        result["performance"] = report.performance
    return result


def rollout_result(report: report_lib.RolloutReport) -> dict[str, Any]:
    """Present synchronized rollout timings beside their operational evidence.

    Args:
        report: Completed rollout with its original per-turn measurements.

    Returns:
        Text, the canonical saved document, and optional performance diagnostics.
    """
    # Operational sizes and cache observations remain outside saved semantic data.
    result = {
        "text": report_text.render_rollout(report),
        "document": report_lib.structured_rollout(report),
    }
    if report.performance is not None:
        result["performance"] = report.performance
    return result
