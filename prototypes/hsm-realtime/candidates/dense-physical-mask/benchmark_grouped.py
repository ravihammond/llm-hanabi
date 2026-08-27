"""Like-for-like grouped rectangle compiler benchmark with raw samples."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import platform
import resource
import statistics
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

_PROCESS_STARTED = time.perf_counter()
_ROOT = Path(__file__).parent
_SPEC = importlib.util.spec_from_file_location("dense_mask", _ROOT / "dense_mask.py")
if _SPEC is None or _SPEC.loader is None:
    raise ImportError("cannot load dense_mask.py")
dense_mask = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(dense_mask)


def _percentile(samples: list[float], quantile: float) -> float:
    """Return a linearly interpolated empirical percentile."""

    ordered = sorted(samples)
    position = (len(ordered) - 1) * quantile
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return ordered[lower] * (1 - fraction) + ordered[upper] * fraction


def _measure(name, executable, inputs, warmups: int, repetitions: int) -> dict:
    """Synchronously time one already compiled resident-input executable."""

    started = time.perf_counter()
    first = executable(*inputs)
    jax.block_until_ready(first)
    first_seconds = time.perf_counter() - started
    for _ in range(warmups):
        jax.block_until_ready(executable(*inputs))
    samples = []
    failures = []
    for repetition in range(repetitions):
        try:
            started = time.perf_counter()
            jax.block_until_ready(executable(*inputs))
            samples.append(time.perf_counter() - started)
        except Exception as error:  # pragma: no cover - evidence path
            failures.append({"repetition": repetition, "error": repr(error)})
    memory = executable.memory_analysis()
    return {
        "name": name,
        "first_post_compilation_seconds": first_seconds,
        "warmups": warmups,
        "repetitions": repetitions,
        "samples_seconds": samples,
        "p50_seconds": _percentile(samples, 0.50),
        "p95_seconds": _percentile(samples, 0.95),
        "p99_seconds": _percentile(samples, 0.99),
        "maximum_seconds": max(samples),
        "variance_seconds_squared": statistics.pvariance(samples),
        "deadline_exceedances": sum(value >= 1.0 for value in samples),
        "failures": failures,
        "memory_analysis": {
            key: getattr(memory, key)
            for key in (
                "argument_size_in_bytes",
                "output_size_in_bytes",
                "alias_size_in_bytes",
                "temp_size_in_bytes",
                "generated_code_size_in_bytes",
            )
        },
    }


def _compile(function, inputs) -> tuple[object, float, float]:
    """Return executable plus separate lowering and compilation durations."""

    started = time.perf_counter()
    lowered = function.lower(*inputs)
    lowering = time.perf_counter() - started
    started = time.perf_counter()
    executable = lowered.compile()
    return executable, lowering, time.perf_counter() - started


def _case(count: int, warmups: int, repetitions: int) -> dict:
    """Measure identical six-group inputs through both exact algorithms."""

    rng = np.random.default_rng(20260826 + count)
    masks = np.zeros((count, 4), dtype=np.uint32)
    for row in range(count):
        for axis in range(4):
            width = int(rng.integers(1, 26))
            identities = rng.choice(25, size=width, replace=False)
            masks[row, axis] = np.uint32(sum(1 << int(value) for value in identities))
    valid = np.ones((count,), dtype=np.bool_)
    groups = np.arange(count, dtype=np.int32) % 6
    started = time.perf_counter()
    inputs = tuple(jax.device_put(value) for value in (valid, groups, masks))
    jax.block_until_ready(inputs)
    transfer = time.perf_counter() - started
    row_function = lambda v, g, m: dense_mask.compile_rectangle_groups(
        v, g, m, group_count=6
    )
    pair_function = lambda v, g, m: dense_mask.compile_rectangle_groups_matmul(
        v, g, m, group_count=6
    )[0]
    row_jit, pair_jit = jax.jit(row_function), jax.jit(pair_function)
    row_executable, row_lower, row_compile = _compile(row_jit, inputs)
    pair_executable, pair_lower, pair_compile = _compile(pair_jit, inputs)
    row_output = row_executable(*inputs)
    pair_output = pair_executable(*inputs)
    jax.block_until_ready((row_output, pair_output))
    exact_equal = bool(jnp.array_equal(row_output, pair_output))
    if not exact_equal:
        raise AssertionError("grouped pair join differs from row loop")
    outputs = []
    for name, executable, lowering, compilation in (
        ("row_loop_six_groups", row_executable, row_lower, row_compile),
        ("pair_join_six_groups", pair_executable, pair_lower, pair_compile),
    ):
        result = _measure(name, executable, inputs, warmups, repetitions)
        result.update(
            lowering_seconds=lowering,
            compilation_seconds=compilation,
        )
        outputs.append(result)
    return {
        "rectangle_count": count,
        "group_count": 6,
        "host_to_device_seconds": transfer,
        "outputs_exactly_equal": exact_equal,
        "algorithms": outputs,
    }


def main() -> None:
    """Run the fixed component experiment and save all synchronized samples."""

    parser = argparse.ArgumentParser()
    parser.add_argument("--counts", default="32,181,905")
    parser.add_argument("--warmups", type=int, default=5)
    parser.add_argument("--repetitions", type=int, default=30)
    parser.add_argument(
        "--output",
        type=Path,
        default=_ROOT / "results" / "m3-cpu-grouped-pair-join-2026-08-26.json",
    )
    args = parser.parse_args()
    source_bytes = (_ROOT / "dense_mask.py").read_bytes()
    payload = {
        "status": "MEASURED_COMPONENT_ONLY_NOT_END_TO_END",
        "boundary": "six exact grouped rectangle unions over one 25^4 universe",
        "input_policy": "identical fixed-seed arrays transferred before timing",
        "timeout_policy": "no external timeout; every failure is recorded",
        "environment": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "python": platform.python_version(),
            "jax": jax.__version__,
            "jaxlib": jax.lib.__version__,
            "backend": jax.default_backend(),
            "devices": [str(device) for device in jax.devices()],
            "x64_enabled": bool(jax.config.x64_enabled),
            "matmul_precision": str(jax.config.jax_default_matmul_precision),
            "environment_flags": {
                name: os.environ.get(name)
                for name in (
                    "JAX_PLATFORM_NAME",
                    "JAX_ENABLE_X64",
                    "XLA_FLAGS",
                    "OMP_NUM_THREADS",
                    "TF_NUM_INTRAOP_THREADS",
                    "TF_NUM_INTEROP_THREADS",
                )
            },
            "prototype_sha256": hashlib.sha256(source_bytes).hexdigest(),
        },
        "cases": [
            _case(count, args.warmups, args.repetitions)
            for count in (int(value) for value in args.counts.split(","))
        ],
        "process": {
            "elapsed_seconds": time.perf_counter() - _PROCESS_STARTED,
            "peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            "peak_rss_semantics": "bytes on macOS; process-wide high-water mark",
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
