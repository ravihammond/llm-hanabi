"""Synchronized benchmark harness for the complete physical DP component."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import platform
import resource
import statistics
import subprocess
import sys
import time
from typing import Any, Callable

import jax
import jax.numpy as jnp
import jaxlib
import numpy as np

from frontier_dp import (
    MAX_CARDS,
    NUM_IDENTITIES,
    STANDARD_COPY_COUNTS,
    solve_frame_4_batch,
    solve_frame_8_batch,
)

DEFAULT_WIDTHS = (1, 2, 4, 8, 16, 32, 64, 128)
RELEVANT_ENV = (
    "JAX_ENABLE_X64",
    "JAX_PLATFORM_NAME",
    "XLA_FLAGS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "TF_NUM_INTRAOP_THREADS",
    "TF_NUM_INTEROP_THREADS",
)


def _sync(tree: Any) -> Any:
    """Synchronize every array leaf and return the original pytree."""

    for leaf in jax.tree_util.tree_leaves(tree):
        if hasattr(leaf, "block_until_ready"):
            leaf.block_until_ready()
    return tree


def _time_call(function: Callable[[], Any]) -> tuple[float, Any]:
    """Time one synchronized call."""

    started = time.perf_counter_ns()
    result = _sync(function())
    return (time.perf_counter_ns() - started) / 1e9, result


def _summary(samples: list[float], batch_width: int, deadline: float) -> dict[str, Any]:
    """Summarize whole-batch makespan without inventing per-lane latency."""

    values = np.asarray(samples, dtype=np.float64)
    throughput = batch_width / values
    return {
        "samples_seconds": samples,
        "warm_repetitions": len(samples),
        "warm_batch_p50_seconds": float(np.percentile(values, 50)),
        "warm_batch_p95_seconds": float(np.percentile(values, 95)),
        "warm_batch_p99_seconds": float(np.percentile(values, 99)),
        "warm_batch_max_seconds": float(np.max(values)),
        "warm_batch_variance_seconds_squared": float(statistics.pvariance(samples)),
        "throughput_lanes_per_second_p50": float(np.percentile(throughput, 50)),
        "throughput_lanes_per_second_min": float(np.min(throughput)),
        "deadline_seconds": deadline,
        "deadline_exceedances": int(np.sum(values >= deadline)),
        "timed_failures": 0,
    }


def _late_frame(width: int, variant: int) -> tuple[np.ndarray, np.ndarray]:
    """Build one max-frontier or sparse source-shaped physical frame."""

    identity_pool = (0, 1, 2, 5, 6, 7, 10, 11)[:width]
    if variant % 4 == 2:
        domains = np.full(
            MAX_CARDS, (1 << NUM_IDENTITIES) - 1, dtype=np.uint32
        )
        valid = np.zeros(MAX_CARDS, dtype=np.bool_)
        domains[:12] = np.left_shift(
            np.uint32(1), np.arange(12, 24, dtype=np.uint32)
        )
        valid[:12] = True
        frontier_count = max(1, width // 2)
        frontier_cards = np.linspace(
            16, MAX_CARDS - 1, frontier_count, dtype=np.int32
        )
        domains[frontier_cards] = sum(1 << identity for identity in identity_pool)
        valid[frontier_cards] = True
        return domains, valid

    fixed = np.asarray(STANDARD_COPY_COUNTS, dtype=np.int32)
    for identity in identity_pool:
        fixed[identity] -= 1
    rows: list[int] = []
    for identity, count in enumerate(fixed):
        rows.extend([1 << identity] * int(count))
    all_mask = sum(1 << identity for identity in identity_pool)
    for card in range(width):
        if variant % 4 == 0:
            domain = all_mask
        elif variant % 4 == 1:
            domain = (1 << identity_pool[card]) | (
                1 << identity_pool[(card + 1) % width]
            )
        else:
            domain = sum(1 << identity for identity in identity_pool[:-1])
        rows.append(domain)
    assert len(rows) == MAX_CARDS
    domains = np.asarray(rows, dtype=np.uint32)
    valid = np.ones(MAX_CARDS, dtype=np.bool_)
    return domains, valid


def _batch_inputs(
    width: int, batch_width: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Stack deterministic heterogeneous legal physical-kernel inputs."""

    frames = [_late_frame(width, lane) for lane in range(batch_width)]
    return (
        np.stack([frame[0] for frame in frames]),
        np.stack([frame[1] for frame in frames]),
        np.asarray([lane % 4 != 3 for lane in range(batch_width)], dtype=np.bool_),
    )


def _memory_analysis(compiled: Any) -> dict[str, int | None]:
    """Extract XLA executable memory fields when this backend exposes them."""

    analysis = compiled.memory_analysis()
    fields = (
        "argument_size_in_bytes",
        "output_size_in_bytes",
        "alias_size_in_bytes",
        "temp_size_in_bytes",
        "generated_code_size_in_bytes",
    )
    return {
        field: int(getattr(analysis, field)) if getattr(analysis, field, None) is not None else None
        for field in fields
    }


def _analytic_memory(width: int, batch_width: int) -> dict[str, int]:
    """Give a conservative logical-array estimate, distinct from device peak."""

    states = 2**width
    pairs = 3**width
    per_lane = (
        2 * 26 * states
        + 25 * states
        + pairs * (2 + 4)
        + MAX_CARDS * (4 + 1 + 4)
    )
    shared_topology = pairs * 3 * 4 + states * 2 * 4 + width * 4
    return {
        "estimated_per_lane_logical_bytes": per_lane,
        "estimated_shared_topology_bytes": shared_topology,
        "estimated_batch_logical_bytes": per_lane * batch_width + shared_topology,
    }


def _run_case(
    width: int,
    batch_width: int,
    warmups: int,
    repetitions: int,
    deadline: float,
) -> dict[str, Any]:
    """Lower, compile, validate, and repeatedly time one fixed batch shape."""

    solver = solve_frame_4_batch if width == 4 else solve_frame_8_batch
    host_domains, host_valid, expected_satisfiable = _batch_inputs(
        width, batch_width
    )
    transfer_seconds, device_inputs = _time_call(
        lambda: jax.device_put((host_domains, host_valid))
    )
    lower_started = time.perf_counter_ns()
    lowered = solver.lower(*device_inputs)
    lowering_seconds = (time.perf_counter_ns() - lower_started) / 1e9
    compile_started = time.perf_counter_ns()
    compiled = lowered.compile()
    compilation_seconds = (time.perf_counter_ns() - compile_started) / 1e9
    first_seconds, result = _time_call(lambda: compiled(*device_inputs))
    host_started = time.perf_counter_ns()
    host_result = jax.device_get(result)
    output_transfer_seconds = (time.perf_counter_ns() - host_started) / 1e9
    if not np.asarray(host_result.valid_input).all():
        raise AssertionError("benchmark generated an invalid input")
    if not np.asarray(host_result.frontier_within_bound).all():
        raise AssertionError("benchmark exceeded its declared frontier")
    np.testing.assert_array_equal(
        np.asarray(host_result.satisfiable), expected_satisfiable
    )
    for _ in range(warmups):
        _sync(compiled(*device_inputs))
    samples = [_time_call(lambda: compiled(*device_inputs))[0] for _ in range(repetitions)]
    case = {
        "frontier_width": width,
        "batch_width": batch_width,
        "workload": "max_frontier_and_sparse_source_padded_frame_pattern",
        "expected_satisfiable_lanes": int(np.sum(expected_satisfiable)),
        "expected_hall_failure_lanes": int(np.sum(~expected_satisfiable)),
        "input_rows_per_lane": MAX_CARDS,
        "preprocessing_inside_compiled_boundary": True,
        "host_to_device_transfer_seconds": transfer_seconds,
        "lowering_seconds": lowering_seconds,
        "compilation_seconds": compilation_seconds,
        "first_post_compilation_batch_seconds": first_seconds,
        "output_to_host_transfer_seconds": output_transfer_seconds,
        "warmups": warmups,
        "xla_memory_analysis": _memory_analysis(compiled),
        "logical_memory_estimate": _analytic_memory(width, batch_width),
    }
    case.update(_summary(samples, batch_width, deadline))
    return case


def _peak_rss() -> dict[str, int | str]:
    """Return process high-water RSS with its platform-dependent source unit."""

    raw = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    if platform.system() == "Darwin":
        return {"ru_maxrss_raw": raw, "source_unit": "bytes", "bytes": raw}
    return {"ru_maxrss_raw": raw, "source_unit": "KiB", "bytes": raw * 1024}


def _sysctl(name: str) -> str | None:
    """Read one Darwin hardware field, returning none on other systems."""

    if platform.system() != "Darwin":
        return None
    completed = subprocess.run(
        ["sysctl", "-n", name], capture_output=True, check=False, text=True
    )
    return completed.stdout.strip() or None


def _environment() -> dict[str, Any]:
    """Capture the reproducibility-critical software and hardware envelope."""

    devices = jax.devices()
    return {
        "python": sys.version,
        "jax": jax.__version__,
        "jaxlib": jaxlib.__version__,
        "backend": jax.default_backend(),
        "devices": [str(device) for device in devices],
        "device_kinds": [getattr(device, "device_kind", "unknown") for device in devices],
        "device_count": len(devices),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "platform": platform.platform(),
        "cpu_brand": _sysctl("machdep.cpu.brand_string"),
        "hardware_model": _sysctl("hw.model"),
        "physical_memory_bytes": (
            int(value) if (value := _sysctl("hw.memsize")) is not None else None
        ),
        "logical_cpu_count": os.cpu_count(),
        "jax_enable_x64": bool(jax.config.jax_enable_x64),
        "jax_default_matmul_precision": str(jax.config.jax_default_matmul_precision),
        "relevant_environment": {name: os.environ.get(name) for name in RELEVANT_ENV},
    }


def _startup_probe() -> float:
    """Measure a fresh Python process through JAX/candidate import readiness."""

    started = time.perf_counter_ns()
    completed = subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), "--probe-only"],
        check=True,
        capture_output=True,
        text=True,
    )
    payload = json.loads(completed.stdout)
    if payload != {"ready": True}:
        raise RuntimeError(f"unexpected startup probe: {payload}")
    return (time.perf_counter_ns() - started) / 1e9


def _write_json(
    path: Path, payload: dict[str, Any], *, compact: bool = False
) -> None:
    """Write deterministic, human-readable machine evidence."""

    path.parent.mkdir(parents=True, exist_ok=True)
    rendered = json.dumps(
        payload,
        indent=None if compact else 2,
        separators=(",", ":") if compact else None,
        sort_keys=True,
    )
    path.write_text(rendered + "\n", encoding="utf-8")


def _parse_args() -> argparse.Namespace:
    """Parse benchmark controls without introducing dynamic timed shapes."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("raw-results.json"))
    parser.add_argument("--environment", type=Path, default=Path(__file__).with_name("environment.json"))
    parser.add_argument("--batch-widths", default=",".join(str(value) for value in DEFAULT_WIDTHS))
    parser.add_argument("--warmups", type=int, default=5)
    parser.add_argument("--repetitions", type=int, default=30)
    parser.add_argument("--deadline-seconds", type=float, default=1.0)
    parser.add_argument("--probe-only", action="store_true")
    return parser.parse_args()


def main() -> int:
    """Run both static frontier kernels across every declared batch width."""

    args = _parse_args()
    if args.probe_only:
        print(json.dumps({"ready": True}))
        return 0
    widths = tuple(int(value) for value in args.batch_widths.split(","))
    environment = _environment()
    environment["fresh_process_import_probe_seconds"] = _startup_probe()
    _write_json(args.environment, environment)
    cases: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    for frontier_width in (4, 8):
        for batch_width in widths:
            try:
                cases.append(
                    _run_case(
                        frontier_width,
                        batch_width,
                        args.warmups,
                        args.repetitions,
                        args.deadline_seconds,
                    )
                )
            except Exception as error:  # Preserve negative benchmark evidence.
                failures.append(
                    {
                        "frontier_width": frontier_width,
                        "batch_width": batch_width,
                        "type": type(error).__name__,
                        "message": str(error),
                    }
                )
    payload = {
        "schema_version": 1,
        "candidate": "frontier-subset-dp-P1",
        "component_only": True,
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "benchmark_boundary": "device-resident 50-row preprocessing + DP + exact support reconstruction",
        "excluded": [
            "HSM replay and plan construction",
            "semantic Decisions, Sources, Guards, and classifiers",
            "caller synchronization beyond returned component arrays",
        ],
        "cache_construction_seconds": 0.0,
        "cache_invalidation_seconds": 0.0,
        "semantic_result_cache": False,
        "environment_file": args.environment.name,
        "environment": environment,
        "process_peak_rss_after_all_cases": _peak_rss(),
        "cases": cases,
        "failures": failures,
        "total_timeout_or_deadline_exceedances": sum(
            case["deadline_exceedances"] for case in cases
        ),
    }
    _write_json(args.output, payload, compact=True)
    print(json.dumps({"output": str(args.output), "cases": len(cases), "failures": failures}))
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
