"""Fresh-process benchmark for the historical factorization component."""

from __future__ import annotations

import json
import math
import os
import platform
import resource
import statistics
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np

import factorized


WARMUPS = 5
REPETITIONS = 30
BATCH_WIDTHS = (1, 2, 4)


def _percentile(samples: list[float], percentile: float) -> float:
    """Return one linearly interpolated percentile without extra dependencies."""

    ordered = sorted(samples)
    position = (len(ordered) - 1) * percentile / 100.0
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    return ordered[lower] * (upper - position) + ordered[upper] * (position - lower)


def _summary(samples: list[float]) -> dict[str, float | list[float]]:
    """Preserve raw seconds and report the required synchronized statistics."""

    return {
        "samples_seconds": samples,
        "p50_seconds": _percentile(samples, 50),
        "p95_seconds": _percentile(samples, 95),
        "p99_seconds": _percentile(samples, 99),
        "maximum_seconds": max(samples),
        "mean_seconds": statistics.fmean(samples),
        "variance_seconds2": statistics.pvariance(samples),
    }


def _adversarial_value() -> factorized.FactorizedHistory:
    """Build the all-padded H=72, S=72, K=2 primitive-work envelope."""

    rng = np.random.default_rng(20260826)
    masks = np.zeros((72, 42, 4), np.uint32)
    for root in range(72):
        for slot in range(42):
            for axis in range(4):
                chosen = rng.choice(25, size=int(rng.integers(1, 13)), replace=False)
                masks[root, slot, axis] = np.bitwise_or.reduce(
                    np.left_shift(np.uint32(1), chosen.astype(np.uint32))
                )
    domains = jnp.full((4,), factorized.FULL_IDENTITY_MASK, dtype=jnp.uint32)
    residual = jnp.tile(jnp.asarray((3, 2, 2, 2, 1), dtype=jnp.int8), 5)
    base = factorized.dense_mask.build_physical_base(
        jnp.ones((4,), dtype=jnp.bool_), domains, residual, jnp.asarray(True)
    )
    disabled = np.zeros((2, 72), bool)
    disabled[1, ::2] = True
    scalar = np.zeros((72, 9), bool)
    scalar[:, [1, 6, 7, 8]] = rng.integers(0, 2, size=(72, 4)).astype(bool)
    return factorized.FactorizedHistory(
        base,
        jnp.ones((72, 42), dtype=jnp.bool_),
        jnp.asarray(masks),
        jnp.asarray(scalar),
        jnp.arange(72, dtype=jnp.int32),
        jnp.ones((72,), dtype=jnp.bool_),
        jnp.zeros((72,), dtype=jnp.bool_),
        jnp.arange(72, dtype=jnp.int16),
        jnp.arange(1, 73, dtype=jnp.int16),
        jnp.arange(72, dtype=jnp.int32) % 50,
        jnp.ones((72,), dtype=jnp.bool_),
        jnp.zeros((72,), dtype=jnp.bool_),
        jnp.arange(72, dtype=jnp.int16),
        jnp.full((72,), -1, dtype=jnp.int32),
        jnp.ones((72,), dtype=jnp.bool_),
        jnp.asarray(disabled),
        jnp.asarray(True),
        jnp.asarray(True),
        jnp.asarray(True),
        jnp.asarray(True),
    )


def _time_executable(executable, value, repetitions: int):
    """Synchronize every invocation and retain all elapsed samples."""

    samples = []
    failures = 0
    for _ in range(repetitions):
        started = time.perf_counter()
        try:
            jax.block_until_ready(executable(value))
        except Exception:
            failures += 1
            continue
        samples.append(time.perf_counter() - started)
    return samples, failures


def _compile_and_time(function, value) -> dict[str, object]:
    """Separate lowering, compilation, first call, warmups, and warmed calls."""

    started = time.perf_counter()
    lowered = function.lower(value)
    lowering = time.perf_counter() - started
    started = time.perf_counter()
    executable = lowered.compile()
    compilation = time.perf_counter() - started
    started = time.perf_counter()
    first_result = executable(value)
    jax.block_until_ready(first_result)
    first = [time.perf_counter() - started]
    if not bool(jnp.all(first_result.valid_input)):
        raise ValueError("benchmark workload failed the specialization validator")
    first_failures = 0
    warmup, warmup_failures = _time_executable(executable, value, WARMUPS)
    samples, failures = _time_executable(executable, value, REPETITIONS)
    return {
        "lowering_seconds": lowering,
        "compilation_seconds": compilation,
        "first_call_seconds": first[0] if first else None,
        "warmup_samples_seconds": warmup,
        "warmed": _summary(samples) if samples else None,
        "failures": first_failures + warmup_failures + failures,
        "executable_cost_analysis": executable.cost_analysis(),
        "executable_memory_analysis": str(executable.memory_analysis()),
    }


def _batch_value(value, width: int):
    """Broadcast one worst-case history over a simultaneous-game axis."""

    return jax.tree.map(
        lambda leaf: jnp.broadcast_to(leaf, (width,) + leaf.shape), value
    )


def _environment() -> dict[str, object]:
    """Capture backend, versions, devices, host, flags, and process memory."""

    flags = {
        key: value
        for key, value in os.environ.items()
        if key.startswith(("JAX_", "XLA_", "OMP_", "TF_"))
    }
    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    rss = {"max_rss_bytes": usage} if sys.platform == "darwin" else {"max_rss_kib": usage}
    return {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "platform": platform.platform(),
        "processor": platform.processor(),
        "python": platform.python_version(),
        "jax": jax.__version__,
        "jaxlib": jax.lib.__version__,
        "backend": jax.default_backend(),
        "devices": [str(device) for device in jax.devices()],
        "device_count": jax.device_count(),
        "environment_flags": flags,
        "precision": "default JAX precision; exact uint32/int8-to-int32 operations",
        **rss,
    }


def main() -> None:
    """Print one machine-readable component benchmark document."""

    value = _adversarial_value()
    result = {
        "schema_version": 1,
        "candidate": "historical-factorized",
        "scope": "component-only shared primitive compile plus two Source cuts",
        "workload": {
            "H": 72,
            "S": 72,
            "K": 2,
            "primitive_rank_per_transition": 42,
            "assignments": factorized.ASSIGNMENT_COUNT,
            "packed_words": factorized.WORD_COUNT,
            "warmups": WARMUPS,
            "repetitions": REPETITIONS,
            "batch_widths": list(BATCH_WIDTHS),
        },
        "environment": _environment(),
        "width_1": _compile_and_time(factorized.evaluate_factorized_history, value),
        "batches": {},
    }
    for width in BATCH_WIDTHS:
        batch = _batch_value(value, width)
        function = jax.jit(jax.vmap(factorized.evaluate_factorized_history))
        timing = _compile_and_time(function, batch)
        warmed = timing.get("warmed")
        timing["whole_batch_latency_reported"] = True
        timing["throughput_games_per_second"] = (
            width / warmed["mean_seconds"] if warmed else None
        )
        result["batches"][str(width)] = timing
    result["environment_after"] = _environment()
    print(json.dumps(result, indent=2, sort_keys=True, default=str))


if __name__ == "__main__":
    main()
