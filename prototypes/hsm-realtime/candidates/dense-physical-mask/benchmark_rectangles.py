"""Synchronized rectangle-compiler stress benchmark."""

from __future__ import annotations

import importlib.util
import json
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


def _stats(samples: list[float]) -> dict[str, float]:
    """Return synchronized distribution statistics."""

    values = np.asarray(samples)
    return {
        "p50_seconds": float(np.percentile(values, 50)),
        "p95_seconds": float(np.percentile(values, 95)),
        "p99_seconds": float(np.percentile(values, 99)),
        "max_seconds": max(samples),
        "mean_seconds": statistics.fmean(samples),
        "variance_seconds2": statistics.pvariance(samples),
    }


def _inputs(rectangles: int) -> tuple[jax.Array, ...]:
    """Create deterministic nonempty arbitrary-subset rectangles."""

    rng = np.random.default_rng(20260826 + rectangles)
    masks = rng.integers(
        1, dense_mask.FULL_IDENTITY_MASK + 1, size=(rectangles, 4), dtype=np.uint32
    )
    valid = np.ones((rectangles,), dtype=np.bool_)
    groups = np.arange(rectangles, dtype=np.int32) % 6
    return jnp.asarray(valid), jnp.asarray(groups), jnp.asarray(masks)


def _measure(rectangles: int) -> dict[str, object]:
    """Compile and time one fixed rectangle capacity."""

    function = jax.jit(
        lambda valid, groups, masks: dense_mask.compile_rectangle_groups(
            valid, groups, masks, group_count=6
        )
    )
    arguments = _inputs(rectangles)
    lower_start = time.perf_counter()
    lowered = function.lower(*arguments)
    lowering = time.perf_counter() - lower_start
    compile_start = time.perf_counter()
    executable = lowered.compile()
    compilation = time.perf_counter() - compile_start

    def run_once() -> float:
        started = time.perf_counter()
        jax.block_until_ready(executable(*arguments))
        return time.perf_counter() - started

    first = run_once()
    for _ in range(2):
        run_once()
    samples = [run_once() for _ in range(12)]
    return {
        "rectangles": rectangles,
        "groups": 6,
        "lowering_seconds": lowering,
        "compilation_seconds": compilation,
        "first_execution_seconds": first,
        "warmups": 2,
        "repetitions": 12,
        "whole_kernel": _stats(samples),
        "logical_output_bytes": 6 * dense_mask.WORD_COUNT * 4,
        "failures": 0,
        "timeouts": 0,
    }


def main() -> None:
    """Print one fresh-process stress record as JSON."""

    record = {
        "schema_version": 1,
        "candidate": "dense-physical-mask",
        "scope": "normalized rectangle compiler only; not a complete HSM turn",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "environment": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "python": platform.python_version(),
            "jax": jax.__version__,
            "jaxlib": jax.lib.__version__,
            "backend": jax.default_backend(),
            "devices": [str(device) for device in jax.devices()],
        },
        "results": [_measure(count) for count in (32, 181, 905)],
    }
    print(json.dumps(record, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
