"""Fresh-process synchronized benchmark for historical derived streaming."""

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
import numpy as np


_HERE = Path(__file__).resolve().parent
_FROZEN = _HERE.parent / "historical-factorized"


def _load(name: str, path: Path):
    """Load one isolated prototype module by file path."""

    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


factorized = _load("factorized", _FROZEN / "factorized.py")
capture = _load("capture", _FROZEN / "capture.py")
streaming = _load("historical_derived_streaming", _HERE / "streaming.py")


def _parse_csv(text: str) -> tuple[int, ...]:
    """Parse a non-empty comma-separated integer list."""

    values = tuple(int(item) for item in text.split(",") if item.strip())
    if not values:
        raise argparse.ArgumentTypeError("list must not be empty")
    return values


def _sha256(path: Path) -> str:
    """Hash one benchmark input or implementation file."""

    return hashlib.sha256(path.read_bytes()).hexdigest()


def _tree_digest(tree) -> str:
    """Hash shapes, dtypes, and bytes of one JAX input tree."""

    digest = hashlib.sha256()
    for leaf in jax.tree.leaves(tree):
        array = np.asarray(leaf)
        digest.update(str(array.shape).encode())
        digest.update(str(array.dtype).encode())
        digest.update(array.tobytes())
    return digest.hexdigest()


def _candidate_one(value):
    """Return retained candidate state including its fused stage-zero result."""

    return streaming.compile_streaming_history(value)


def _candidate_pair_one(value):
    """Return the identical stream forced through its pair-only A/B backend."""

    return streaming.compile_streaming_history_pair(value)


def _frozen_one(value):
    """Return frozen retained families and the required empty-cut stage zero."""

    compiled = factorized.compile_factorized_history_bucketed(value)
    cut = jnp.zeros((1, factorized.SOURCE_CAPACITY), dtype=jnp.bool_)
    return compiled, factorized.query_compiled_history(compiled, cut)


def _batched_function(one, width: int):
    """Select scalar width one or a static vmap for simultaneous games."""

    return jax.jit(one if width == 1 else jax.vmap(one))


def _batch(values: tuple[object, ...], width: int):
    """Cycle captured heterogeneous values into one fixed-width input."""

    lanes = tuple(values[index % len(values)] for index in range(width))
    if width == 1:
        return lanes[0]
    return jax.tree.map(lambda *parts: jnp.stack(parts), *lanes)


def _lane(tree, index: int, width: int):
    """Return one scalar lane from scalar or vmapped benchmark output."""

    if width == 1:
        return tree
    return jax.tree.map(lambda value: value[index], tree)


def _verify(candidate, frozen, width: int) -> None:
    """Check every retained derived row and stage-zero observable before timing."""

    for lane in range(width):
        actual = _lane(candidate, lane, width)
        expected_compiled, expected_pass = _lane(frozen, lane, width)
        families = expected_compiled.family_words
        expected = (
            families[:, 0] & ~(families[:, 1] | families[:, 2]),
            families[:, 3],
            families[:, 2] | families[:, 4],
        )
        observed = (
            actual.effective_focus_words,
            actual.good_touch_words,
            actual.source_words_by_transition,
        )
        if not all(np.array_equal(x, y) for x, y in zip(observed, expected)):
            raise RuntimeError(f"derived relation mismatch in lane {lane}")
        fields = (
            (actual.stage0_satisfiable, expected_pass.satisfiable),
            (actual.stage0_universal_final[None], expected_pass.universal_final_violation),
            (actual.stage0_universal_rule[None], expected_pass.universal_rule_violation),
            (actual.within_capacity, expected_pass.within_capacity),
            (actual.valid_input, expected_pass.valid_input),
        )
        if not all(np.array_equal(x, y) for x, y in fields):
            raise RuntimeError(f"stage-zero mismatch in lane {lane}")


def _memory(executable) -> dict[str, int | None]:
    """Normalize available XLA compiler memory statistics."""

    stats = executable.memory_analysis()
    names = (
        "argument_size_in_bytes",
        "output_size_in_bytes",
        "alias_size_in_bytes",
        "temp_size_in_bytes",
        "host_argument_size_in_bytes",
        "host_output_size_in_bytes",
        "host_alias_size_in_bytes",
        "host_temp_size_in_bytes",
        "generated_code_size_in_bytes",
    )
    result = {}
    for name in names:
        value = getattr(stats, name, None)
        result[name] = None if value is None else int(value)
    return result


def _statistics(samples: list[float], deadline: float) -> dict[str, float | int]:
    """Summarize synchronized seconds without hiding maximum latency."""

    values = np.asarray(samples, dtype=np.float64)
    return {
        "p50_seconds": float(np.percentile(values, 50)),
        "p95_seconds": float(np.percentile(values, 95)),
        "p99_seconds": float(np.percentile(values, 99)),
        "maximum_seconds": float(np.max(values)),
        "minimum_seconds": float(np.min(values)),
        "mean_seconds": float(np.mean(values)),
        "variance_seconds2": float(statistics.pvariance(samples)),
        "deadline_seconds": deadline,
        "deadline_exceedance_count": int(np.sum(values >= deadline)),
    }


def _measure(function, value, repetitions: int, warmups: int, deadline: float):
    """Lower, compile, and synchronously measure one static benchmark shape."""

    lower_start = time.perf_counter()
    lowered = function.lower(value)
    lowering = time.perf_counter() - lower_start
    compile_start = time.perf_counter()
    executable = lowered.compile()
    compilation = time.perf_counter() - compile_start
    first_start = time.perf_counter()
    first_output = executable(value)
    jax.block_until_ready(first_output)
    first = time.perf_counter() - first_start
    for _ in range(warmups):
        jax.block_until_ready(executable(value))
    samples = []
    last_output = first_output
    for _ in range(repetitions):
        start = time.perf_counter()
        last_output = executable(value)
        jax.block_until_ready(last_output)
        samples.append(time.perf_counter() - start)
    return last_output, {
        "lowering_seconds": lowering,
        "compilation_seconds": compilation,
        "first_execution_seconds": first,
        "warmups": warmups,
        "repetitions": repetitions,
        "failure_count": 0,
        "first_deadline_exceeded": first >= deadline,
        "samples_seconds": samples,
        "summary": _statistics(samples, deadline),
        "compiler_memory": _memory(executable),
    }


def _environment() -> dict[str, object]:
    """Capture runtime, device, precision, and thread configuration."""

    keys = (
        "JAX_PLATFORMS",
        "JAX_PLATFORM_NAME",
        "JAX_ENABLE_X64",
        "XLA_FLAGS",
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
    )
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "jax": jax.__version__,
        "jaxlib": getattr(jax.lib, "__version__", "unknown"),
        "backend": jax.default_backend(),
        "devices": [str(device) for device in jax.devices()],
        "device_count": jax.device_count(),
        "x64_enabled": bool(jax.config.x64_enabled),
        "environment_flags": {key: os.environ.get(key) for key in keys},
    }


def _arguments() -> argparse.Namespace:
    """Parse one fresh-process benchmark request."""

    parser = argparse.ArgumentParser()
    parser.add_argument("--boundaries", type=_parse_csv, default=(0, 3, 18, 51, 71))
    parser.add_argument("--widths", type=_parse_csv, default=(1, 2, 4, 8))
    parser.add_argument("--repetitions", type=int, default=20)
    parser.add_argument("--warmups", type=int, default=3)
    parser.add_argument("--deadline-seconds", type=float, default=1.0)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if any(boundary not in (0, 3, 18, 51, 71) for boundary in args.boundaries):
        parser.error("boundaries must come from 0,3,18,51,71")
    if any(width not in (1, 2, 4, 8) for width in args.widths):
        parser.error("widths must come from 1,2,4,8")
    if args.repetitions <= 0 or args.warmups < 0 or args.deadline_seconds <= 0:
        parser.error("repetitions must be positive and warmups nonnegative")
    return args


def _run_width(args, captured, width: int) -> dict[str, object]:
    """Measure one scalar or vmapped width under the safe comparison boundary."""

    lane_values = tuple(captured[index % len(captured)] for index in range(width))
    value = _batch(captured, width)
    candidate, candidate_metrics = _measure(
        _batched_function(_candidate_one, width),
        value,
        args.repetitions,
        args.warmups,
        args.deadline_seconds,
    )
    if width == 1:
        pair, pair_metrics = _measure(
            _batched_function(_candidate_pair_one, width),
            value,
            args.repetitions,
            args.warmups,
            args.deadline_seconds,
        )
        frozen, frozen_metrics = _measure(
            _batched_function(_frozen_one, width),
            value,
            args.repetitions,
            args.warmups,
            args.deadline_seconds,
        )
        _verify(candidate, frozen, width)
        _verify(pair, frozen, width)
        reference_seconds = 0.0
    else:
        pair_metrics, frozen_metrics = None, None
        reference_start = time.perf_counter()
        reference_fn = jax.jit(_frozen_one)
        for lane, lane_value in enumerate(lane_values):
            frozen = reference_fn(lane_value)
            jax.block_until_ready(frozen)
            _verify(_lane(candidate, lane, width), frozen, 1)
        reference_seconds = time.perf_counter() - reference_start
    axis_counts = [
        int(
            np.sum(
                np.asarray(
                    _lane(candidate, index, width).axis_backend_selected
                    & _lane(candidate, index, width).root_evaluable
                )
            )
        )
        for index in range(width)
    ]
    return {
        "width": width,
        "mode": "scalar" if width == 1 else "vmap",
        "lane_boundaries": [
            args.boundaries[index % len(args.boundaries)] for index in range(width)
        ],
        "axis_backend_roots_by_lane": axis_counts,
        "input_sha256": _tree_digest(value),
        "candidate": candidate_metrics,
        "candidate_pair_only": pair_metrics,
        "frozen_factorized": frozen_metrics,
        "correctness_reference": {
            "mode": "timed scalar frozen A/B"
            if width == 1
            else "untimed sequential scalar frozen oracle",
            "seconds": reference_seconds,
            "failure_count": 0,
        },
        "candidate_batch_throughput_per_second": (
            width / candidate_metrics["summary"]["mean_seconds"]
        ),
        "frozen_batch_throughput_per_second": None
        if frozen_metrics is None
        else width / frozen_metrics["summary"]["mean_seconds"],
        "candidate_pair_batch_throughput_per_second": None
        if pair_metrics is None
        else width / pair_metrics["summary"]["mean_seconds"],
    }


def main() -> None:
    """Run candidate and frozen stage-zero components on identical captures."""

    args = _arguments()
    preprocessing_start = time.perf_counter()
    captured = tuple(capture.capture_case(boundary).value for boundary in args.boundaries)
    preprocessing_seconds = time.perf_counter() - preprocessing_start
    records = [_run_width(args, captured, width) for width in args.widths]
    payload = {
        "schema": "hsm-historical-derived-streaming-component-v1",
        "benchmark_boundary": (
            "trusted FactorizedHistory -> retained cut-independent relations plus "
            "complete empty-cut historical universal result"
        ),
        "claim_boundary": "isolated component diagnostic; not selected-action latency",
        "environment": _environment(),
        "inputs": {
            "boundaries": list(args.boundaries),
            "widths": list(args.widths),
            "repetitions": args.repetitions,
            "warmups": args.warmups,
            "deadline_seconds": args.deadline_seconds,
            "capture_preprocessing_seconds": preprocessing_seconds,
        },
        "fixed_geometry_preprocessing": {
            "construction_seconds": streaming.AXIS_GEOMETRY_BUILD_SECONDS,
            "bytes": streaming.AXIS_GEOMETRY_BYTES,
            "reuse_scope": "one immutable executable-wide geometry, not per lane",
        },
        "process_startup": "not measured by this in-process component harness",
        "timed_host_device_transfers": (
            "none explicit; inputs are device-resident and outputs are synchronized"
        ),
        "source_hashes": {
            "streaming.py": _sha256(_HERE / "streaming.py"),
            "benchmark_streaming.py": _sha256(Path(__file__)),
            "factorized.py": _sha256(_FROZEN / "factorized.py"),
        },
        "records": records,
        "process_peak_rss": {
            "value": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            "unit": "bytes" if platform.system() == "Darwin" else "KiB",
        },
        "total_recorded_failure_count": 0,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, separators=(",", ":"), sort_keys=True) + "\n"
    )


if __name__ == "__main__":
    main()
