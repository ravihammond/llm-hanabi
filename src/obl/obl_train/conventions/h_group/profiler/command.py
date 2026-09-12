# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Run the HSM profiler calculation requested by the command.

Run the calculation selected by the installed hsm-profiler command after it
parses its settings. Choose either a single game inspection or a timed
rollout, then send the resulting report to the shared output code.
"""

from llm_hanabi.hsm_profiler import command
from llm_hanabi.hsm_profiler import output
from obl.obl_train.conventions.h_group.profiler import boundary_inspection
from obl.obl_train.conventions.h_group.profiler import configuration
from obl.obl_train.conventions.h_group.profiler import presentation
from obl.obl_train.conventions.h_group.profiler import rollout_timing

# Preserve the existing import surface for callers.
main = command.main

__all__ = ["main", "run"]


def run(config: configuration.ProfilerConfig) -> int:
    """Run the requested profiler task and publish its report.

    Read inspect_boundary to choose the task. For an inspection, build and
    format a boundary report; otherwise time the saved games. Pass the text
    and JSON data to the output helper, which also writes the requested JSON
    file.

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
    if config.inspect_boundary:
        return output.publish(
            presentation.boundary_result(
                boundary_inspection.inspect_boundary(config)
            ),
            config.json_output,
        )
    result = rollout_timing.time_rollout(config)
    return output.publish(
        {"text": result["text"], "document": result}, config.json_output
    )
