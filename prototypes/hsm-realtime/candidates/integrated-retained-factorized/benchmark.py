"""Fresh-process benchmark for the atomic integrated candidate.

This harness times only the complete selected-action candidate call.  Archive
advance is synchronized and reported separately because it belongs outside the
AUDIT selected-action boundary.  Protected-oracle work is intentionally absent
from the timed process.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import platform
import resource
import statistics
import sys
import time

import jax
import jax.numpy as jnp


_PROCESS_START = time.perf_counter()
_HERE = Path(__file__).resolve().parent
_CANDIDATES = _HERE.parent


def _load(path: Path, name: str):
    """Load a prototype module once without altering repository packages."""

    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


integrated = _load(_HERE / "integrated.py", "bench_atomic_integrated")
fixture = _load(
    _CANDIDATES / "integrated-dense-engine" / "trusted_fixture.py",
    "bench_atomic_fixture",
)


def _sync(value):
    """Synchronize every array leaf and return the original pytree."""

    jax.tree.map(lambda leaf: leaf.block_until_ready(), value)
    return value


def _percentile(samples: list[float], percentile: float) -> float:
    """Return a linear-interpolated percentile for a nonempty sample list."""

    ordered = sorted(samples)
    position = (len(ordered) - 1) * percentile
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return ordered[lower] * (1 - fraction) + ordered[upper] * fraction


def _stats(samples: list[float]) -> dict[str, object]:
    """Summarize synchronized wall-clock samples without hiding maxima."""

    return {
        "samples_seconds": samples,
        "p50_seconds": _percentile(samples, 0.50),
        "p95_seconds": _percentile(samples, 0.95),
        "p99_seconds": _percentile(samples, 0.99),
        "maximum_seconds": max(samples),
        "variance_seconds_squared": statistics.pvariance(samples),
        "deadline_exceedances": sum(sample >= 1.0 for sample in samples),
    }


def _timed_call(executable, lane, action, state):
    """Time one synchronized invocation of the already compiled candidate."""

    started = time.perf_counter()
    result = _sync(executable(lane, action, state))
    return result, time.perf_counter() - started


def _memory_analysis(executable) -> dict[str, int] | None:
    """Return compiler-reported memory fields when the backend exposes them."""

    analysis = executable.memory_analysis()
    if analysis is None:
        return None
    return {
        name: int(getattr(analysis, name))
        for name in (
            "argument_size_in_bytes",
            "output_size_in_bytes",
            "alias_size_in_bytes",
            "temp_size_in_bytes",
            "generated_code_size_in_bytes",
        )
    }


def _sha256(path: Path) -> str:
    """Hash one transitive prototype source file."""

    return hashlib.sha256(path.read_bytes()).hexdigest()


def _environment() -> dict[str, object]:
    """Capture the declared local JAX execution environment."""

    return {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "python": platform.python_version(),
        "jax": jax.__version__,
        "jaxlib": jax.lib.__version__,
        "backend": jax.default_backend(),
        "device_count": jax.device_count(),
        "devices": [str(device) for device in jax.devices()],
        "x64_enabled": bool(jax.config.jax_enable_x64),
        "default_matmul_precision": str(jax.config.jax_default_matmul_precision),
        "environment_flags": {
            name: os.environ.get(name)
            for name in (
                "XLA_FLAGS",
                "OMP_NUM_THREADS",
                "TF_NUM_INTRAOP_THREADS",
                "TF_NUM_INTEROP_THREADS",
            )
        },
    }


def _benchmark_game(seed: int, repetitions: int, turn_limit: int | None):
    """Measure every selected turn in one trusted complete game prefix."""

    replay, lane = fixture.lane_at_boundary(0, seed=seed)
    actions = list(
        fixture.load_trusted_preset_games(seed + 1)[seed].canonical_action_ids
    )
    if turn_limit is not None:
        actions = actions[:turn_limit]
    state = integrated.initialize_state(lane)
    first_action = jnp.asarray(actions[0], dtype=jnp.int8)
    lower_started = time.perf_counter()
    lowered = integrated.evaluate_selected_action_jit.lower(
        lane, first_action, state, mcvp_enabled=False
    )
    lowering_seconds = time.perf_counter() - lower_started
    compile_started = time.perf_counter()
    executable = lowered.compile()
    compilation_seconds = time.perf_counter() - compile_started
    first, first_seconds = _timed_call(
        executable, lane, first_action, state
    )
    records = []
    advance_samples = []
    for boundary, action_id in enumerate(actions):
        action = jnp.asarray(action_id, dtype=jnp.int8)
        _timed_call(executable, lane, action, state)
        samples = []
        result = first if boundary == 0 else None
        for _ in range(repetitions):
            result, elapsed = _timed_call(executable, lane, action, state)
            samples.append(elapsed)
        assert result is not None
        records.append(
            {
                "boundary": boundary,
                "selected_action_id": action_id,
                "valid_input": bool(result.valid_input),
                "follows": bool(result.follows),
                "violates": bool(result.violates),
                "protocol_valid": bool(result.protocol_valid),
                "chronology_exact": bool(result.chronology_exact),
                "accepted_complete": bool(result.accepted_complete),
                "historical_valid": bool(result.historical_valid),
                "current_complete": bool(result.current_complete),
                "compact_complete": bool(result.compact_complete),
                "used_full_rebuild": bool(result.used_full_rebuild),
                "solved_root_count": int(result.solved_root_count),
                "historical_pass_count": int(result.historical_pass_count),
                **_stats(samples),
            }
        )
        state = result.state
        advance_started = time.perf_counter()
        lane = _sync(
            replay.advance(lane, selected_action_id=action)
        )
        advance_samples.append(time.perf_counter() - advance_started)
    all_samples = [
        sample
        for record in records
        for sample in record["samples_seconds"]
    ]
    return {
        "seed": seed,
        "turn_count": len(records),
        "lowering_seconds": lowering_seconds,
        "compilation_seconds": compilation_seconds,
        "first_post_compilation_seconds": first_seconds,
        "compiler_memory": _memory_analysis(executable),
        "turns": records,
        "all_turns": _stats(all_samples),
        "archive_advance": _stats(advance_samples),
        "all_valid": all(record["valid_input"] for record in records),
    }


def main() -> None:
    """Run one fresh-process diagnostic and write compact machine evidence."""

    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--turn-limit", type=int)
    parser.add_argument(
        "--output", type=Path, default=_HERE / "raw-diagnostic.json"
    )
    args = parser.parse_args()
    input_ready_seconds = time.perf_counter() - _PROCESS_START
    game = _benchmark_game(args.seed, args.repetitions, args.turn_limit)
    usage = resource.getrusage(resource.RUSAGE_SELF)
    result = {
        "status": "MEASURED_DIAGNOSTIC_NOT_QUALIFYING",
        "timed_boundary": "complete candidate selected-action call",
        "archive_advance_timed_separately": True,
        "warmups_per_turn": 1,
        "repetitions_per_turn": args.repetitions,
        "input_construction_and_startup_seconds": input_ready_seconds,
        "environment": _environment(),
        "source_hashes": {
            path.name: _sha256(path)
            for path in (
                _HERE / "integrated.py",
                _HERE / "benchmark.py",
            )
        },
        "process_max_rss_raw": int(usage.ru_maxrss),
        "process_max_rss_units": (
            "bytes on macOS; KiB on Linux per getrusage semantics"
        ),
        "game": game,
    }
    args.output.write_text(json.dumps(result, sort_keys=True) + "\n")
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
