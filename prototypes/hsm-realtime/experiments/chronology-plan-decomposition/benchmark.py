"""Separate literal-plan construction from direct chronological solving."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import statistics
import time
from pathlib import Path

import jax
import jax.numpy as jnp
from jax import lax

from obl.obl_train.conventions.h_group.solver.plan_compilation import (
    compile_action_local_plan,
)

_HERE = Path(__file__).resolve().parent
_PROTOTYPE = _HERE.parents[1]
_DIRECT_PATH = _PROTOTYPE / "candidates" / "chronology-direct"
_INTEGRATED_PATH = _PROTOTYPE / "candidates" / "integrated-dense-engine"


def _load(path: Path, name: str):
    """Load one isolated prototype module without installing a package."""

    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


direct = _load(_DIRECT_PATH / "chronology_direct.py", "plan_decomp_direct")
integrated = _load(_INTEGRATED_PATH / "selected_path.py", "plan_decomp_integrated")
helpers = _load(
    _INTEGRATED_PATH / "benchmark_selected_path.py", "plan_decomp_helpers"
)


def _request_and_boundary(lane):
    """Prepare the exact current selected-action replay coordinates."""

    boundary_index = lane.archive.transition_count.astype(jnp.int16)
    request = integrated._REPLAY.selected_evaluation_request(
        lane.archive,
        boundary=boundary_index,
        perspective_player=lane.archive.current_player[boundary_index].astype(
            jnp.int8
        ),
        mcvp_enabled=False,
    )
    return request, integrated._REPLAY.prepare(lane.archive, request)


def build_literal_plan(lane):
    """Return the complete protected literal plan without solving frames."""

    request, boundary = _request_and_boundary(lane)
    return compile_action_local_plan(boundary.replay, request, integrated._SHAPE)


def solve_actor_projections(lane):
    """Return every exact actor projection without constructing the plan."""

    request, boundary = _request_and_boundary(lane)
    roots = jnp.arange(integrated._SHAPE.history.target_bound + 1, dtype=jnp.int16)
    represented = roots <= request.target_boundary

    def solve_one(coordinate):
        root, valid = coordinate
        return direct._solve_actor_projection(boundary, root, valid)

    return lax.map(solve_one, (roots, represented))


def build_and_solve(lane):
    """Return the existing exact direct chronological result."""

    request, boundary = _request_and_boundary(lane)
    return direct.compile_chronological_knowledge_direct(
        boundary, request, integrated._SHAPE
    )


_FUNCTIONS = {
    "literal_plan": jax.jit(build_literal_plan),
    "actor_projections": jax.jit(solve_actor_projections),
    "build_and_solve": jax.jit(build_and_solve),
}


def _percentile(samples: list[float], quantile: float) -> float:
    """Return a linearly interpolated empirical percentile."""

    ordered = sorted(samples)
    position = (len(ordered) - 1) * quantile
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return ordered[lower] * (1 - fraction) + ordered[upper] * fraction


def _measure(executable, lane, warmups: int, repetitions: int) -> dict:
    """Synchronize every invocation and report honest latency statistics."""

    started = time.perf_counter()
    first = executable(lane)
    jax.block_until_ready(first)
    first_seconds = time.perf_counter() - started
    for _ in range(warmups):
        jax.block_until_ready(executable(lane))
    samples = []
    for _ in range(repetitions):
        started = time.perf_counter()
        jax.block_until_ready(executable(lane))
        samples.append(time.perf_counter() - started)
    return {
        "first_execution_seconds": first_seconds,
        "samples_seconds": samples,
        "p50_seconds": _percentile(samples, 0.50),
        "p95_seconds": _percentile(samples, 0.95),
        "p99_seconds": _percentile(samples, 0.99),
        "maximum_seconds": max(samples),
        "variance_seconds_squared": statistics.pvariance(samples),
        "deadline_exceedances": sum(sample >= 1.0 for sample in samples),
    }


def _memory(executable) -> dict:
    """Return JSON-safe XLA executable memory analysis."""

    analysis = executable.memory_analysis()
    names = (
        "argument_size_in_bytes",
        "output_size_in_bytes",
        "alias_size_in_bytes",
        "temp_size_in_bytes",
        "generated_code_size_in_bytes",
    )
    return {name: getattr(analysis, name) for name in names}


def _source_hashes() -> dict[str, str]:
    """Hash the measured source and its decisive dependencies."""

    paths = (
        Path(__file__),
        _DIRECT_PATH / "chronology_direct.py",
        _INTEGRATED_PATH / "selected_path.py",
    )
    return {
        str(path.relative_to(_PROTOTYPE)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in paths
    }


def main() -> None:
    """Compile each decomposition once and save synchronized raw samples."""

    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--boundaries", default="18,33,51")
    parser.add_argument("--warmups", type=int, default=2)
    parser.add_argument("--repetitions", type=int, default=7)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    boundaries = [int(value) for value in args.boundaries.split(",")]
    inputs = helpers._inputs(args.seed, boundaries)
    source_hashes = _source_hashes()
    stages = {}
    for name, function in _FUNCTIONS.items():
        started = time.perf_counter()
        lowered = function.lower(inputs[0][1])
        lowering_seconds = time.perf_counter() - started
        started = time.perf_counter()
        executable = lowered.compile()
        compilation_seconds = time.perf_counter() - started
        stages[name] = {
            "lowering_seconds": lowering_seconds,
            "compilation_seconds": compilation_seconds,
            "compiled_memory_analysis": _memory(executable),
            "states": [
                {
                    "boundary": boundary,
                    **_measure(executable, lane, args.warmups, args.repetitions),
                }
                for boundary, lane, _ in inputs
            ],
        }
    payload = {
        "status": "MEASURED_DIAGNOSTIC_NOT_QUALIFYING",
        "question": "Does literal-plan construction dominate direct chronology?",
        "semantic_boundary": "isolated sub-stages, not a selected-action turn",
        "seed": args.seed,
        "boundaries": boundaries,
        "warmups": args.warmups,
        "repetitions": args.repetitions,
        "environment": helpers._environment(),
        "source_hashes": source_hashes,
        "source_hashes_match_after": source_hashes == _source_hashes(),
        "stages": stages,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
