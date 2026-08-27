"""Synchronized benchmark for three exact grouped rectangle backends."""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import platform
import resource
import statistics
import sys
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

_ROOT = Path(__file__).parent
GROUP_COUNT = 18
ROOT_CAPACITY = 72


def _load(name: str):
    """Load one isolated prototype module."""

    spec = importlib.util.spec_from_file_location(name, _ROOT / f"{name}.py")
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {_ROOT / f'{name}.py'}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


backend = _load("backend")
current_pair = _load("current_pair")


def _percentile(samples: list[float], quantile: float) -> float:
    """Return one linearly interpolated empirical percentile."""

    ordered = sorted(samples)
    position = (len(ordered) - 1) * quantile
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return ordered[lower] * (1 - fraction) + ordered[upper] * fraction


def _typical_masks(rng: np.random.Generator, capacity: int) -> np.ndarray:
    """Generate boxes with mostly full axes and small constrained subsets."""

    masks = np.full((capacity, 4), backend.FULL_IDENTITY_MASK, dtype=np.uint32)
    for row in range(capacity):
        for axis in range(4):
            if rng.random() < 0.65:
                continue
            identities = rng.choice(25, size=int(rng.integers(1, 5)), replace=False)
            masks[row, axis] = np.bitwise_or.reduce(
                np.left_shift(np.uint32(1), identities.astype(np.uint32))
            )
    return masks


def _case(
    capacity: int,
    rank: int,
    seed: int,
    *,
    dense: bool,
    balanced: bool = False,
):
    """Build one canonical fixed-capacity historical-root workload."""

    rng = np.random.default_rng(seed)
    valid = np.arange(capacity) < rank
    groups = rng.integers(0, GROUP_COUNT, size=capacity, dtype=np.int32)
    if dense and balanced:
        raise ValueError("dense and balanced mask patterns are exclusive")
    if balanced:
        masks = np.empty((capacity, 4), dtype=np.uint32)
        for row in range(capacity):
            for axis in range(4):
                identities = rng.choice(25, size=12, replace=False)
                masks[row, axis] = np.bitwise_or.reduce(
                    np.left_shift(np.uint32(1), identities.astype(np.uint32))
                )
    elif dense:
        masks = np.empty((capacity, 4), dtype=np.uint32)
        for row in range(capacity):
            for axis in range(4):
                missing = (11 * row + 7 * axis + seed) % 25
                masks[row, axis] = backend.FULL_IDENTITY_MASK ^ (1 << missing)
    else:
        masks = _typical_masks(rng, capacity)
    groups[~valid] = 0
    masks[~valid] = 0
    return jnp.asarray(valid), jnp.asarray(groups), jnp.asarray(masks)


def _batch_case(capacity, rank, seed, dense, balanced, root_count):
    """Build one B=1 batch of heterogeneous but equal-rank roots."""

    cases = [
        _case(
            capacity,
            rank,
            seed + 104729 * root,
            dense=dense,
            balanced=balanced,
        )
        for root in range(root_count)
    ]
    return tuple(jnp.stack([case[field] for case in cases]) for field in range(3))


def _environment() -> dict:
    """Return hardware, JAX, precision, and thread settings."""

    flags = (
        "XLA_FLAGS",
        "OMP_NUM_THREADS",
        "TF_NUM_INTRAOP_THREADS",
        "TF_NUM_INTEROP_THREADS",
    )
    return {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "python": platform.python_version(),
        "jax": jax.__version__,
        "jaxlib": jax.lib.__version__,
        "backend": jax.default_backend(),
        "devices": [str(device) for device in jax.devices()],
        "device_count": jax.device_count(),
        "x64_enabled": bool(jax.config.x64_enabled),
        "default_matmul_precision": str(jax.config.jax_default_matmul_precision),
        "environment_flags": {name: os.environ.get(name) for name in flags},
    }


def _memory(executable) -> dict:
    """Return JSON-safe XLA compiled-memory analysis."""

    analysis = executable.memory_analysis()
    fields = (
        "argument_size_in_bytes",
        "output_size_in_bytes",
        "alias_size_in_bytes",
        "temp_size_in_bytes",
        "generated_code_size_in_bytes",
    )
    return {name: int(getattr(analysis, name)) for name in fields}


def _peak_rss() -> dict:
    """Normalize getrusage's platform-dependent peak-RSS unit."""

    raw = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    multiplier = 1 if sys.platform == "darwin" else 1024
    return {
        "raw_platform_units": raw,
        "bytes": raw * multiplier,
        "unit_interpretation": "bytes" if multiplier == 1 else "kibibytes",
    }


def _scalar(compiler):
    """Bind the audited historical group count."""

    return lambda valid, groups, masks: compiler(
        valid, groups, masks, group_count=GROUP_COUNT
    )


def _mode_function(compiler, mode: str):
    """Build one scalar, serial-root, or vectorized-root transform."""

    scalar = _scalar(compiler)
    if mode == "single_root":
        return jax.jit(scalar)
    if mode == "root_batch_lax_map":
        return jax.jit(
            lambda valid, groups, masks: jax.lax.map(
                lambda values: scalar(*values), (valid, groups, masks)
            )
        )
    if mode == "root_batch_vmap":
        return jax.jit(jax.vmap(scalar))
    raise ValueError(f"unknown mode {mode}")


def _compile(compiler, mode, sample):
    """Lower and compile one fixed topology, reporting both phases."""

    function = _mode_function(compiler, mode)
    started = time.perf_counter()
    lowered = function.lower(*sample)
    lowering = time.perf_counter() - started
    started = time.perf_counter()
    executable = lowered.compile()
    compilation = time.perf_counter() - started
    return executable, lowering, compilation


def _checksum(host) -> dict:
    """Return compact output facts without storing the 63 MiB root tensor."""

    words = np.asarray(host.words, dtype=np.uint32)
    valid = np.asarray(host.valid_input)
    counts = np.asarray(host.rectangle_count)
    return {
        "xor_uint32": int(np.bitwise_xor.reduce(words.reshape(-1), initial=np.uint32(0))),
        "nonzero_words": int(np.count_nonzero(words)),
        "all_valid_input": bool(np.all(valid)),
        "rectangle_count_min": int(np.min(counts)),
        "rectangle_count_max": int(np.max(counts)),
    }


def _measure(executable, inputs, warmups, repetitions):
    """Synchronously time one already-compiled fixed-shape executable."""

    started = time.perf_counter()
    output = executable(*inputs)
    jax.block_until_ready(output)
    first = time.perf_counter() - started
    for _ in range(warmups):
        jax.block_until_ready(executable(*inputs))
    samples = []
    for _ in range(repetitions):
        started = time.perf_counter()
        output = executable(*inputs)
        jax.block_until_ready(output)
        samples.append(time.perf_counter() - started)
    started = time.perf_counter()
    host = jax.device_get(output)
    host_materialization = time.perf_counter() - started
    return {
        "first_execution_seconds": first,
        "warmups": warmups,
        "repetitions": repetitions,
        "samples_seconds": samples,
        "p50_seconds": _percentile(samples, 0.50),
        "p95_seconds": _percentile(samples, 0.95),
        "p99_seconds": _percentile(samples, 0.99),
        "maximum_seconds": max(samples),
        "variance_seconds_squared": statistics.pvariance(samples),
        "post_timing_host_materialization_seconds": host_materialization,
        "checksum": _checksum(host),
        "host_words": np.asarray(host.words, dtype=np.uint32),
    }


def _workloads(seed: int):
    """Describe sparse, observed-bucket, and adversarial rank cases."""

    return (
        {"name": "empty_r16", "capacity": 16, "rank": 0, "dense": False, "balanced": False, "seed": seed},
        {"name": "typical_r2_of_16", "capacity": 16, "rank": 2, "dense": False, "balanced": False, "seed": seed + 1},
        {"name": "max_r42_typical_masks", "capacity": 42, "rank": 42, "dense": False, "balanced": False, "seed": seed + 2},
        {"name": "max_r42_dense24_masks", "capacity": 42, "rank": 42, "dense": True, "balanced": False, "seed": seed + 3},
        {"name": "max_r42_balanced12_masks", "capacity": 42, "rank": 42, "dense": False, "balanced": True, "seed": seed + 4},
    )


def _inputs(workload, mode, root_count):
    """Materialize one workload at its fixed scalar or root-batch shape."""

    args = (
        workload["capacity"], workload["rank"], workload["seed"]
    )
    if mode == "single_root":
        return _case(
            *args,
            dense=workload["dense"],
            balanced=workload["balanced"],
        )
    return _batch_case(
        *args,
        workload["dense"],
        workload["balanced"],
        root_count,
    )


def _run_backend(name, compiler, mode, workloads, args):
    """Compile per capacity and measure every matching workload."""

    records = []
    repetitions = (
        args.single_repetitions if mode == "single_root" else args.root_repetitions
    )
    warmups = args.single_warmups if mode == "single_root" else args.root_warmups
    for capacity in (16, 42):
        selected = [row for row in workloads if row["capacity"] == capacity]
        sample = _inputs(selected[0], mode, args.root_count)
        executable, lowering, compilation = _compile(compiler, mode, sample)
        compiled_memory = _memory(executable)
        for workload in selected:
            measured = _measure(
                executable,
                _inputs(workload, mode, args.root_count),
                warmups,
                repetitions,
            )
            host_words = measured.pop("host_words")
            records.append(
                {
                    "backend": name,
                    "mode": mode,
                    "root_count": 1 if mode == "single_root" else args.root_count,
                    "workload": workload,
                    "lowering_seconds": lowering,
                    "compilation_seconds": compilation,
                    "compiled_memory": compiled_memory,
                    "measurement": measured,
                    "_host_words": host_words,
                }
            )
    return records


def _mark_differentials(records):
    """Compare every alternative with pair matmul on identical root inputs."""

    indexed = {
        (row["backend"], row["mode"], row["workload"]["name"]): row
        for row in records
    }
    for row in records:
        if row["backend"] == "current_pair":
            reference = None
        else:
            reference_mode = (
                "root_batch_lax_map"
                if row["mode"] == "root_batch_vmap"
                else row["mode"]
            )
            key = ("current_pair", reference_mode, row["workload"]["name"])
            reference = indexed.get(key)
        row["reference_backend"] = None if reference is None else reference["backend"]
        row["reference_mode"] = None if reference is None else reference["mode"]
        row["exact_match"] = (
            None
            if reference is None
            else bool(np.array_equal(row["_host_words"], reference["_host_words"]))
        )
    for row in records:
        del row["_host_words"]


def _parse_args():
    """Parse a bounded reproducible benchmark configuration."""

    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=20260826)
    parser.add_argument("--root-count", type=int, default=ROOT_CAPACITY)
    parser.add_argument("--single-warmups", type=int, default=2)
    parser.add_argument("--single-repetitions", type=int, default=20)
    parser.add_argument("--root-warmups", type=int, default=1)
    parser.add_argument("--root-repetitions", type=int, default=5)
    parser.add_argument("--skip-vmap", action="store_true")
    parser.add_argument(
        "--output", type=Path, default=_ROOT / "results" / "benchmark.json"
    )
    return parser.parse_args()


def _console_summary(payload: dict) -> dict:
    """Return a compact console view while raw samples remain in the JSON."""

    rows = []
    for record in payload["records"]:
        measurement = record["measurement"]
        rows.append(
            {
                "backend": record["backend"],
                "mode": record["mode"],
                "workload": record["workload"]["name"],
                "p50_seconds": measurement["p50_seconds"],
                "p99_seconds": measurement["p99_seconds"],
                "maximum_seconds": measurement["maximum_seconds"],
                "exact_match": record["exact_match"],
            }
        )
    return {
        "status": payload["status"],
        "output": payload["configuration"]["output"],
        "record_count": len(rows),
        "records": rows,
    }


def main() -> None:
    """Run synchronized scalar and B=1/H-root comparisons and save raw JSON."""

    args = _parse_args()
    if not 1 <= args.root_count <= ROOT_CAPACITY:
        raise ValueError("root-count must be in [1,72]")
    started = time.perf_counter()
    repeated_geometry = backend.make_geometry()
    jax.block_until_ready(repeated_geometry)
    geometry_preprocessing = time.perf_counter() - started
    workloads = _workloads(args.seed)
    compilers = {
        "current_pair": current_pair.compile_current_pair,
        "axis_bitset_stream": backend.compile_axis_bitset_stream,
        "tiled_assignment_stream": backend.compile_tiled_assignment_stream,
    }
    records = []
    for name, compiler in compilers.items():
        for mode in ("single_root", "root_batch_lax_map"):
            records.extend(_run_backend(name, compiler, mode, workloads, args))
    if not args.skip_vmap:
        for name in ("axis_bitset_stream", "tiled_assignment_stream"):
            records.extend(
                _run_backend(name, compilers[name], "root_batch_vmap", workloads, args)
            )
    _mark_differentials(records)
    payload = {
        "status": "MEASURED_ISOLATED_COMPONENT_NOT_QUALIFYING",
        "date": "2026-08-26",
        "question": "exact sparse rectangle-to-packed-mask backend at live rank <=42",
        "environment": _environment(),
        "configuration": vars(args) | {"output": str(args.output)},
        "preprocessing": {
            "repeat_geometry_construction_seconds": geometry_preprocessing,
            "timed_per_execution": False,
            "justification": "shape-only constants can be built before gameplay",
        },
        "constants": {
            "assignment_count": backend.ASSIGNMENT_COUNT,
            "word_count": backend.WORD_COUNT,
            "group_count": GROUP_COUNT,
            "root_capacity": ROOT_CAPACITY,
            "output_bytes_per_root": GROUP_COUNT * backend.WORD_COUNT * 4,
            "axis_bitset_constant_bytes": 4 * 25 * backend.WORD_COUNT * 4,
            "pair_vmap_h72_join_int32_envelope_bytes": 72 * 18 * 625 * 625 * 4,
        },
        "records": records,
        "peak_process_rss": _peak_rss(),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, separators=(",", ":")) + "\n")
    print(json.dumps(_console_summary(payload), indent=2))


if __name__ == "__main__":
    main()
