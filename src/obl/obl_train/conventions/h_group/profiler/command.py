# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Run the HSM profiler calculation requested by the command.

Run the calculation selected by the installed hsm-profiler command after it
parses its settings. Choose explicit capture, single game inspection, or a
timed rollout, then send the result to the shared output code.
"""

from obl.obl_train.hsm_profiler import command
from obl.obl_train.hsm_profiler import output
from obl.obl_train.conventions.h_group.profiler import boundary_inspection
from obl.obl_train.conventions.h_group.profiler import configuration
from obl.obl_train.conventions.h_group.profiler import presentation
from obl.obl_train.conventions.h_group.profiler import rollout_timing

# Preserve the existing import surface for callers.
main = command.main

__all__ = ["main", "run"]


def run(config: configuration.ProfilerConfig) -> int:
    """Run the requested profiler task and publish its report.

    Use the same capture dispatcher for direct callers and the installed CLI.
    For inspection, build and format a boundary report; otherwise time the
    saved games and publish their report.

    Args:
        config: Workload selection, player count, action prefix or corpus
            batch width, and optional JSON output path.

    Returns:
        The output publisher's integer process exit status.

    Raises:
        ValueError: The topology, action prefix, or corpus cannot be used
            for the requested workload.
        OSError: A corpus resource or configured output file cannot be
            accessed.
    """
    # Direct callers share the CLI's capture path and its output protections.
    if config.capture_game:
        return command.run_capture(config)
    if config.inspect_boundary:
        return output.publish(
            presentation.boundary_result(boundary_inspection.inspect_boundary(config)),
            config.json_output,
        )
    result = rollout_timing.time_rollout(config)
    return output.publish(
        {"text": result["text"], "document": result}, config.json_output
    )
