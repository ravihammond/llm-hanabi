"""Synchronized microbenchmark for the dense physical-mask component."""

from __future__ import annotations

import importlib.util
import json
import os
import platform
from pathlib import Path
import statistics
import time

import jax
import jax.numpy as jnp
import numpy as np

_MODULE_PATH = Path(__file__).with_name("dense_mask.py")
_SPEC = importlib.util.spec_from_file_location("dense_mask", _MODULE_PATH)
assert _SPEC is not None and _SPEC.loader is not None
dense_mask = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(dense_mask)


def _percentile(samples: list[float], percentile: float) -> float:
    """Return a linearly interpolated percentile in seconds."""

    return float(np.percentile(np.asarray(samples), percentile))


def _stats(samples: list[float]) -> dict[str, float]:
    """Summarize synchronized samples without hiding the maximum."""

    return {
        "p50_seconds": _percentile(samples, 50),
        "p95_seconds": _percentile(samples, 95),
        "p99_seconds": _percentile(samples, 99),
        "max_seconds": max(samples),
        "mean_seconds": statistics.fmean(samples),
        "variance_seconds2": statistics.pvariance(samples),
    }


def _timed(callable_, arguments: tuple, repetitions: int) -> list[float]:
    """Synchronize and time repeated calls."""

    samples: list[float] = []
    for _ in range(repetitions):
        started = time.perf_counter()
        result = callable_(*arguments)
        jax.block_until_ready(result)
        samples.append(time.perf_counter() - started)
    return samples


def _base_inputs(batch: int) -> tuple[jax.Array, ...]:
    """Construct deterministic high-ambiguity standard-copy inputs."""

    domains = jnp.full(
        (batch, 4), jnp.uint32(dense_mask.FULL_IDENTITY_MASK), dtype=jnp.uint32
    )
    valid = jnp.ones((batch, 4), dtype=jnp.bool_)
    residual = jnp.tile(
        jnp.asarray(([3, 2, 2, 2, 1] * 5), dtype=jnp.int8), (batch, 1)
    )
    feasible = jnp.ones((batch,), dtype=jnp.bool_)
    return valid, domains, residual, feasible


def _bench_base(batch: int, repetitions: int) -> dict[str, object]:
    """Benchmark one static vmap width, including first compiled execution."""

    function = jax.jit(jax.vmap(dense_mask.build_physical_base))
    arguments = _base_inputs(batch)
    lowered_start = time.perf_counter()
    lowered = function.lower(*arguments)
    lowering = time.perf_counter() - lowered_start
    compile_start = time.perf_counter()
    executable = lowered.compile()
    compilation = time.perf_counter() - compile_start
    first = _timed(executable, arguments, 1)[0]
    _timed(executable, arguments, 3)
    samples = _timed(executable, arguments, repetitions)
    output_bytes = batch * dense_mask.WORD_COUNT * 4
    return {
        "batch_width": batch,
        "lowering_seconds": lowering,
        "compilation_seconds": compilation,
        "first_execution_seconds": first,
        "warmups": 3,
        "repetitions": repetitions,
        "whole_batch": _stats(samples),
        "throughput_batches_per_second": 1.0 / statistics.fmean(samples),
        "throughput_games_per_second": batch / statistics.fmean(samples),
        "output_bytes": output_bytes,
        "failures": 0,
        "timeouts": 0,
    }


def main() -> None:
    """Print one machine-readable fresh-process benchmark record."""

    batches = [1, 2, 4, 8, 16, 32]
    record = {
        "schema_version": 1,
        "candidate": "dense-physical-mask",
        "scope": "physical-base kernel only; not selected-action latency",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "environment": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "python": platform.python_version(),
            "jax": jax.__version__,
            "jaxlib": jax.lib.__version__,
            "backend": jax.default_backend(),
            "devices": [str(device) for device in jax.devices()],
            "device_count": jax.device_count(),
            "jax_enable_x64": bool(jax.config.jax_enable_x64),
            "xla_flags": os.environ.get("XLA_FLAGS", ""),
        },
        "universe": {
            "identities": dense_mask.NUM_IDENTITIES,
            "frontier": dense_mask.MAX_FRONTIER,
            "assignments": dense_mask.ASSIGNMENT_COUNT,
            "uint32_words": dense_mask.WORD_COUNT,
        },
        "results": [_bench_base(batch, 30) for batch in batches],
    }
    print(json.dumps(record, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
