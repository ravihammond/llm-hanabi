"""Synchronized complete-path benchmark for the integrated dense candidate."""

from __future__ import annotations

import argparse
import contextlib
import importlib.util
import io
import json
import os
import platform
import statistics
import time
from pathlib import Path

import jax
import jax.numpy as jnp

from llm_hanabi.game_seed import key_from_game_seed
from obl.obl_train.conventions.h_group.profiler.trusted_preset_games import (
    load_trusted_preset_games,
)
from obl.obl_train.conventions.h_group.replay import CanonicalReplay

_ROOT = Path(__file__).parent
_SPEC = importlib.util.spec_from_file_location(
    "integrated_selected_path", _ROOT / "selected_path.py"
)
if _SPEC is None or _SPEC.loader is None:
    raise ImportError("cannot load selected_path.py")
selected_path = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(selected_path)


def _percentile(samples: list[float], quantile: float) -> float:
    """Return a linearly interpolated empirical percentile."""

    ordered = sorted(samples)
    position = (len(ordered) - 1) * quantile
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return ordered[lower] * (1 - fraction) + ordered[upper] * fraction


def _inputs(seed: int, boundaries: list[int]):
    """Build fixed-shape lane snapshots and recorded legal selected actions."""

    with contextlib.redirect_stdout(io.StringIO()):
        import jaxmarl

    actions = load_trusted_preset_games(seed + 1)[seed].canonical_action_ids
    if not boundaries or min(boundaries) < 0 or max(boundaries) >= len(actions):
        raise ValueError("every boundary must own a recorded next action")
    environment = jaxmarl.make("hanabi", num_agents=5)
    key = key_from_game_seed(seed)
    _, authority = environment.reset(key)
    replay = CanonicalReplay()
    lane = replay.initialize_from_authority(
        generation_id=replay.generation_id(key), authority_state=authority
    )
    requested = set(boundaries)
    snapshots = {}
    for boundary, action in enumerate(actions):
        if boundary in requested:
            snapshots[boundary] = (
                lane,
                jnp.asarray(action, dtype=jnp.int8),
            )
        if boundary >= max(boundaries):
            break
        lane = replay.advance(
            lane, selected_action_id=jnp.asarray(action, dtype=jnp.int8)
        )
    return [(boundary, *snapshots[boundary]) for boundary in boundaries]


def _memory(executable) -> dict:
    """Return JSON-safe XLA memory analysis."""

    analysis = executable.memory_analysis()
    names = (
        "argument_size_in_bytes",
        "output_size_in_bytes",
        "alias_size_in_bytes",
        "temp_size_in_bytes",
        "generated_code_size_in_bytes",
    )
    return {name: getattr(analysis, name) for name in names}


def _measure_state(executable, boundary, lane, action, warmups, repetitions):
    """Synchronously time one runtime value with the precompiled executable."""

    started = time.perf_counter()
    first = executable(lane, action)
    jax.block_until_ready(first)
    first_seconds = time.perf_counter() - started
    for _ in range(warmups):
        jax.block_until_ready(executable(lane, action))
    samples = []
    output = first
    for _ in range(repetitions):
        started = time.perf_counter()
        output = executable(lane, action)
        jax.block_until_ready(output)
        samples.append(time.perf_counter() - started)
    host = jax.device_get(output)
    return {
        "boundary": boundary,
        "selected_action_id": int(action),
        "first_execution_seconds": first_seconds,
        "warmups": warmups,
        "repetitions": repetitions,
        "samples_seconds": samples,
        "p50_seconds": _percentile(samples, 0.50),
        "p95_seconds": _percentile(samples, 0.95),
        "p99_seconds": _percentile(samples, 0.99),
        "maximum_seconds": max(samples),
        "variance_seconds_squared": statistics.pvariance(samples),
        "deadline_exceedances": sum(value >= 1.0 for value in samples),
        "result": {
            "follows": bool(host.follows),
            "violates": bool(host.violates),
            "valid_input": bool(host.valid_input),
        },
    }


def _environment() -> dict:
    """Capture the execution environment relevant to JAX timing."""

    flag_names = (
        "XLA_FLAGS",
        "OMP_NUM_THREADS",
        "TF_NUM_INTRAOP_THREADS",
        "TF_NUM_INTEROP_THREADS",
    )
    return {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "python": platform.python_version(),
        "jax": jax.__version__,
        "jaxlib": jax.lib.__version__,
        "backend": jax.default_backend(),
        "device_count": jax.device_count(),
        "devices": [str(device) for device in jax.devices()],
        "x64_enabled": bool(jax.config.x64_enabled),
        "default_matmul_precision": str(jax.config.jax_default_matmul_precision),
        "environment_flags": {name: os.environ.get(name) for name in flag_names},
    }


def main() -> None:
    """Compile once and save complete-path timings for requested boundaries."""

    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--boundaries", default="0,3,6,9")
    parser.add_argument("--warmups", type=int, default=3)
    parser.add_argument("--repetitions", type=int, default=10)
    parser.add_argument(
        "--output", type=Path, default=_ROOT / "results" / "selected-path.json"
    )
    args = parser.parse_args()
    boundaries = [int(value) for value in args.boundaries.split(",")]
    inputs = _inputs(args.seed, boundaries)
    started = time.perf_counter()
    lowered = selected_path.evaluate_selected_action_dense_jit.lower(
        inputs[0][1], inputs[0][2]
    )
    lowering_seconds = time.perf_counter() - started
    started = time.perf_counter()
    executable = lowered.compile()
    compilation_seconds = time.perf_counter() - started
    states = [
        _measure_state(
            executable, boundary, lane, action, args.warmups, args.repetitions
        )
        for boundary, lane, action in inputs
    ]
    payload = {
        "status": "MEASURED_EARLY_INTEGRATION_NOT_QUALIFYING",
        "boundary": "complete isolated five-player selected-action candidate path",
        "included": [
            "observer replay preparation",
            "chronological Knowledge compilation",
            "accepted-history interpretation",
            "dense Mistaken Action resolution",
            "current preparation and compilation",
            "selected compaction",
            "dense exact classifier and Follow/Violation fold",
        ],
        "excluded": ["process startup", "JAX lowering", "JAX compilation"],
        "seed": args.seed,
        "requested_boundaries": boundaries,
        "lowering_seconds": lowering_seconds,
        "compilation_seconds": compilation_seconds,
        "compiled_memory_analysis": _memory(executable),
        "environment": _environment(),
        "states": states,
        "summary": {
            "all_valid_input": all(row["result"]["valid_input"] for row in states),
            "maximum_seconds": max(row["maximum_seconds"] for row in states),
            "deadline_exceedances": sum(row["deadline_exceedances"] for row in states),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
