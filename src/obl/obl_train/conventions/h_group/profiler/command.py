"""Computation owner behind the lightweight installed profiler command."""

from llm_hanabi.hsm_profiler.command import main
from llm_hanabi.hsm_profiler.output import publish

from .configuration import ProfilerConfig
from .inspection import inspect_boundary
from .presentation import boundary_result
from .rollout import time_rollout

__all__ = ["main", "run"]


def run(config: ProfilerConfig) -> int:
    """Compute and present the requested standalone profiling workload."""
    if config.inspect_boundary:
        return publish(boundary_result(inspect_boundary(config)), config.json_output)
    result = time_rollout(config)
    return publish({"text": result["text"], "document": result}, config.json_output)
