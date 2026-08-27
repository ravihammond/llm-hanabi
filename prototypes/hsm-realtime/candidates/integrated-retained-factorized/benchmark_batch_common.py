"""Import-light supervision and provenance for the batch benchmark."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import resource
import signal
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any


def _percentile(samples: list[float], quantile: float) -> float:
    """Return a linearly interpolated empirical percentile."""

    ordered = sorted(samples)
    position = (len(ordered) - 1) * quantile
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return ordered[lower] * (1 - fraction) + ordered[upper] * fraction


def sample_summary(samples: list[float], width: int, deadline: float) -> dict:
    """Summarize warmed whole-batch latency and separate throughput."""

    throughput = [width / sample for sample in samples]
    return {
        "warmed_sample_count": len(samples),
        "warmed_whole_batch_samples_seconds": samples,
        "warmed_whole_batch_p50_seconds": _percentile(samples, 0.50),
        "warmed_whole_batch_p95_seconds": _percentile(samples, 0.95),
        "warmed_whole_batch_p99_seconds": _percentile(samples, 0.99),
        "warmed_whole_batch_maximum_seconds": max(samples),
        "warmed_whole_batch_mean_seconds": statistics.fmean(samples),
        "warmed_whole_batch_variance_seconds_squared": statistics.pvariance(samples),
        "percentile_method": "linear interpolation at (n-1)*q",
        "whole_batch_latency_never_divided_by_width": True,
        "throughput_lanes_per_second_samples": throughput,
        "throughput_lanes_per_second_p50": _percentile(throughput, 0.50),
        "throughput_lanes_per_second_minimum": min(throughput),
        "deadline_seconds": deadline,
        "measured_deadline_exceedance_count": sum(
            sample >= deadline for sample in samples
        ),
    }


def _timed(function, sync) -> tuple[float, Any, dict | None]:
    """Synchronously time one call and retain its Python failure."""

    started = time.perf_counter_ns()
    try:
        value = sync(function())
    except Exception as error:
        return (
            (time.perf_counter_ns() - started) / 1e9,
            None,
            {
                "type": type(error).__name__,
                "message": str(error),
            },
        )
    return (time.perf_counter_ns() - started) / 1e9, value, None


def _discarded_call(executable, inputs, sync):
    """Time one synchronized call and release its output immediately."""

    elapsed, output, error = _timed(lambda: executable(*inputs), sync)
    del output
    return elapsed, error


def _validation_call(executable, inputs, sync, jax):
    """Run one excluded synchronized call and transfer its output to host."""

    elapsed, output, error = _timed(lambda: executable(*inputs), sync)
    if error is not None:
        return elapsed, None, None, error
    started = time.perf_counter_ns()
    host = jax.device_get(output)
    transfer = (time.perf_counter_ns() - started) / 1e9
    del output
    return elapsed, transfer, host, None


def _validate_repeats(
    executable, inputs, measurement, failures, sync, jax, np, projector
):
    """Run two excluded calls and retain full/projection stability evidence."""

    validations = []
    hosts = []
    for index in range(2):
        elapsed, transfer, host, error = _validation_call(executable, inputs, sync, jax)
        validations.append(
            {"execution_seconds": elapsed, "device_to_host_seconds": transfer}
        )
        measurement["excluded_validation_repeats"] = validations
        if error is not None:
            failures.append(
                {
                    "phase": "excluded_validation",
                    "index": index,
                    "elapsed_seconds": elapsed,
                    **error,
                }
            )
            return None, measurement, failures
        hosts.append(host)
    first_full = full_output_digest(hosts[0], jax, np)
    second_full = full_output_digest(hosts[1], jax, np)
    first_projection = projector(hosts[0])
    second_projection = projector(hosts[1])
    stable = first_full == second_full
    measurement.update(
        {
            "excluded_validation_repeats": validations,
            "first_post_timing_validation_projection": first_projection,
            "post_timing_validation_output_projection": second_projection,
            "post_timing_validation_output_sha256": second_projection["sha256"],
            "first_post_timing_validation_full_output_sha256": first_full,
            "second_post_timing_validation_full_output_sha256": second_full,
            "outputs_stable_across_excluded_validation_repeats": stable,
        }
    )
    if not stable:
        failures.append({"phase": "repeat_output_stability"})
    return hosts[1], measurement, failures


def measure_executable(
    executable, inputs, args, sync, jax, np, projector
) -> tuple[Any, dict, list]:
    """Measure without retaining outputs, then validate in excluded repeats."""

    failures = []
    first, error = _discarded_call(executable, inputs, sync)
    if error is not None:
        failures.append(
            {"phase": "first_postcompile", "elapsed_seconds": first, **error}
        )
        return (
            None,
            {
                "first_postcompile_seconds": first,
                "first_postcompile_completed": False,
                "first_postcompile_attempt_deadline_exceeded": (
                    first >= args.deadline_seconds
                ),
                "first_postcompile_deadline_exceeded": None,
                "warmup_whole_batch_samples_seconds": [],
                "warmup_deadline_exceedance_count": 0,
                "pre_turn_carry_reused_for_all_calls": True,
                "timed_outputs_released_before_next_call": True,
                "per_call_hard_timeout_implemented": False,
                "total_completed_call_deadline_exceedance_count": 0,
            },
            failures,
        )
    warmups = []
    for index in range(args.warmups):
        elapsed, error = _discarded_call(executable, inputs, sync)
        if error is not None:
            failures.append(
                {"phase": "warmup", "index": index, "elapsed_seconds": elapsed, **error}
            )
            break
        warmups.append(elapsed)
    samples = []
    if not failures:
        for index in range(args.repetitions):
            elapsed, error = _discarded_call(executable, inputs, sync)
            if error is not None:
                failures.append(
                    {
                        "phase": "measurement",
                        "index": index,
                        "elapsed_seconds": elapsed,
                        **error,
                    }
                )
                break
            samples.append(elapsed)
    warm_excess = sum(sample >= args.deadline_seconds for sample in warmups)
    measurement = {
        "first_postcompile_seconds": first,
        "first_postcompile_completed": True,
        "first_postcompile_attempt_deadline_exceeded": (first >= args.deadline_seconds),
        "first_postcompile_deadline_exceeded": first >= args.deadline_seconds,
        "warmup_whole_batch_samples_seconds": warmups,
        "warmup_deadline_exceedance_count": warm_excess,
        "pre_turn_carry_reused_for_all_calls": True,
        "timed_outputs_released_before_next_call": True,
        "per_call_hard_timeout_implemented": False,
        "total_completed_call_deadline_exceedance_count": int(
            first >= args.deadline_seconds
        )
        + warm_excess
        + sum(sample >= args.deadline_seconds for sample in samples),
    }
    if failures:
        measurement["partial_warmed_whole_batch_samples_seconds"] = samples
        return None, measurement, failures
    measurement.update(sample_summary(samples, args.width, args.deadline_seconds))
    return _validate_repeats(
        executable, inputs, measurement, failures, sync, jax, np, projector
    )


def semantic_projection(result: Any, state: Any, fields, jax: Any, np: Any) -> dict:
    """Hash named common fields and every resulting retained-state leaf."""

    named = [(name, getattr(result, name)) for name in fields]
    named.extend(
        (f"retained_state{jax.tree_util.keystr(path)}", leaf)
        for path, leaf in jax.tree_util.tree_flatten_with_path(state)[0]
    )
    digest = hashlib.sha256()
    leaves = []
    for name, leaf in named:
        value = np.ascontiguousarray(np.asarray(leaf))
        record = {
            "name": name,
            "dtype": value.dtype.str,
            "shape": list(value.shape),
            "byte_length": value.nbytes,
            "sha256": hashlib.sha256(value.tobytes()).hexdigest(),
        }
        digest.update(
            json.dumps(record, sort_keys=True, separators=(",", ":")).encode()
        )
        leaves.append(record)
    return {"sha256": digest.hexdigest(), "leaves": leaves}


def full_output_digest(tree: Any, jax: Any, np: Any) -> str:
    """Hash every named batch-output leaf for repeat-stability evidence."""

    digest = hashlib.sha256()
    for path, leaf in jax.tree_util.tree_flatten_with_path(tree)[0]:
        value = np.ascontiguousarray(np.asarray(leaf))
        digest.update(jax.tree_util.keystr(path).encode())
        digest.update(value.dtype.str.encode() + json.dumps(value.shape).encode())
        digest.update(value.tobytes())
    return digest.hexdigest()


def trees_array_equal(left: Any, right: Any, jax: Any, np: Any) -> bool:
    """Compare equal-structure pytrees leaf-for-leaf without digest trust."""

    left_leaves, left_tree = jax.tree_util.tree_flatten(left)
    right_leaves, right_tree = jax.tree_util.tree_flatten(right)
    return left_tree == right_tree and all(
        np.array_equal(np.asarray(a), np.asarray(b))
        for a, b in zip(left_leaves, right_leaves, strict=True)
    )


def memory_analysis(executable: Any) -> dict:
    """Return JSON-safe XLA buffer-assignment fields when available."""

    try:
        analysis = executable.memory_analysis()
    except Exception as error:
        return {"available": False, "error": str(error)}
    if analysis is None:
        return {"available": False, "error": "backend returned no analysis"}
    names = (
        "argument_size_in_bytes",
        "output_size_in_bytes",
        "alias_size_in_bytes",
        "temp_size_in_bytes",
        "generated_code_size_in_bytes",
    )
    return {
        "available": True,
        "kind": "compiler_buffer_assignment_not_observed_peak",
        **{
            name: (
                int(getattr(analysis, name))
                if getattr(analysis, name, None) is not None
                else None
            )
            for name in names
        },
    }


def rss(kind: int) -> dict:
    """Return a normalized lifetime high-water RSS observation."""

    raw = int(resource.getrusage(kind).ru_maxrss)
    multiplier = 1 if platform.system() == "Darwin" else 1024
    return {
        "ru_maxrss_raw": raw,
        "source_unit": "bytes" if multiplier == 1 else "KiB",
        "lifetime_high_water_bytes": raw * multiplier,
        "not_a_phase_delta": True,
    }


def device_memory(jax: Any) -> dict:
    """Capture backend allocator lifetime counters when exposed."""

    rows = []
    try:
        devices = jax.devices()
    except Exception as error:
        return {
            "metric_kind": "backend_allocator_lifetime_statistics_not_device_rss",
            "available": False,
            "error": str(error),
        }
    for index, device in enumerate(devices):
        try:
            stats = device.memory_stats()
        except Exception as error:
            rows.append({"device": index, "available": False, "error": str(error)})
            continue
        if not stats:
            rows.append({"device": index, "available": False})
            continue
        selected = {
            key: value
            for key, value in stats.items()
            if any(word in key.lower() for word in ("peak", "bytes", "alloc"))
            and isinstance(value, (int, float, str, bool))
        }
        rows.append({"device": index, "available": True, "statistics": selected})
    return {
        "metric_kind": "backend_allocator_lifetime_statistics_not_device_rss",
        "devices": rows,
    }


def environment(jax: Any, jaxlib: Any) -> dict:
    """Capture software, hardware, allocator, and compilation-cache flags."""

    names = (
        "JAX_ENABLE_X64",
        "JAX_PLATFORM_NAME",
        "XLA_FLAGS",
        "OMP_NUM_THREADS",
        "TF_NUM_INTRAOP_THREADS",
        "TF_NUM_INTEROP_THREADS",
        "JAX_ENABLE_COMPILATION_CACHE",
        "JAX_COMPILATION_CACHE_DIR",
        "XLA_PYTHON_CLIENT_PREALLOCATE",
        "XLA_PYTHON_CLIENT_MEM_FRACTION",
        "XLA_PYTHON_CLIENT_ALLOCATOR",
    )
    return {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "python": sys.version,
        "jax": jax.__version__,
        "jaxlib": jaxlib.__version__,
        "backend": jax.default_backend(),
        "devices": [str(device) for device in jax.devices()],
        "device_count": jax.device_count(),
        "logical_cpu_count": os.cpu_count(),
        "x64_enabled": bool(jax.config.x64_enabled),
        "environment_flags": {name: os.environ.get(name) for name in names},
    }


def _git(repo: Path, *arguments: str) -> str | None:
    """Read one Git provenance value without changing repository state."""

    completed = subprocess.run(
        ["git", *arguments], cwd=repo, capture_output=True, text=True, check=False
    )
    return completed.stdout.strip() if completed.returncode == 0 else None


def provenance_paths(repo: Path, here: Path) -> tuple[Path, ...]:
    """Enumerate the declared executable and authority source graph."""

    paths = list(here.glob("*.py"))
    for name in (
        "chronology-retained",
        "chronology-direct",
        "frontier-subset-dp",
        "historical-factorized",
        "integrated-dense-engine",
        "sparse-rectangle-backend",
        "dense-physical-mask",
        "final-streaming-classifier",
    ):
        paths.extend((here.parent / name).rglob("*.py"))
    protected = repo / "src/obl/obl_train/conventions/h_group"
    paths.extend(protected.rglob("*.py"))
    paths.extend(protected.rglob("*.json"))
    paths.extend(
        (
            repo / "AGENTS.md",
            repo / "CONTEXT.md",
            repo / "src/llm_hanabi/game_seed.py",
            repo / "docs/reference/hsm-runtime-complexity-audit.md",
            repo
            / "docs/adr/0024-h-group-supports-three-workflows-through-two-semantic-operations.md",
            repo / "pyproject.toml",
            repo / "uv.lock",
            here.parent.parent / "validation/max-history-corpus/corpus.json",
            here.parent.parent / "evidence/design/integrated-batch-architecture.md",
            here.parent.parent
            / "evidence/reviews/integrated-retained-factorized-semantic-review.md",
        )
    )
    return tuple(sorted({path.resolve() for path in paths if path.exists()}))


def provenance(repo: Path, here: Path) -> dict:
    """Hash every declared input and form one deterministic manifest digest."""

    hashes = {
        str(path.relative_to(repo)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in provenance_paths(repo, here)
    }
    digest = hashlib.sha256()
    for name, value in sorted(hashes.items()):
        digest.update(name.encode() + b"\0" + value.encode() + b"\n")
    return {
        "git_commit": _git(repo, "rev-parse", "HEAD"),
        "git_dirty_snapshot": _git(
            repo, "status", "--porcelain=v1", "--untracked-files=all"
        ),
        "manifest_sha256": digest.hexdigest(),
        "sha256": hashes,
    }


def write(path: Path, payload: dict) -> None:
    """Atomically write one compact JSON object on one physical line."""

    path.parent.mkdir(parents=True, exist_ok=True)
    rendered = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(rendered + "\n", encoding="utf-8")
    os.replace(temporary, path)


def _tail(value: str | bytes | None) -> str:
    """Return a bounded subprocess diagnostic tail."""

    if value is None:
        return ""
    text = value.decode(errors="replace") if isinstance(value, bytes) else value
    return text[-8000:]


def successful_status(status: str) -> bool:
    """Recognize every successful hidden-worker evidence status."""

    return isinstance(status, str) and (
        status.startswith("MEASURED")
        or status
        in ("FIXTURE_READY", "PARITY_CONFIRMED", "BASELINE_MEASURED_DIAGNOSTIC")
    )


def summarize_workers(results: list[dict], fixture: dict) -> dict:
    """Count timing, parity, timeout, deadline, and worker failures exactly."""

    timing_failures = sum(not row["status"].startswith("MEASURED") for row in results)
    parity = [
        row["post_timing_scalar_parity"]
        for row in results
        if "post_timing_scalar_parity" in row
    ]
    baselines = [
        row["full_vmap_scalar_baseline"]
        for row in results
        if "full_vmap_scalar_baseline" in row
    ]
    baseline_failures = sum(
        row["status"] != "BASELINE_MEASURED_DIAGNOSTIC" for row in baselines
    )
    supervised = [fixture, *results, *baselines, *parity]
    timing_success = len(results) - timing_failures
    parity_success = sum(row["status"] == "PARITY_CONFIRMED" for row in parity)
    parity_failures = len(parity) - parity_success
    fixture_failures = int(fixture["status"] != "FIXTURE_READY")
    return {
        "worker_or_child_failure_count": (
            fixture_failures + timing_failures + baseline_failures + parity_failures
        ),
        "fixture_failure_count": fixture_failures,
        "timing_success_count": timing_success,
        "timing_failure_count": timing_failures,
        "parity_attempt_count": len(parity),
        "parity_success_count": parity_success,
        "parity_failure_count": parity_failures,
        "full_vmap_baseline_attempt_count": len(baselines),
        "full_vmap_baseline_success_count": sum(
            row["status"] == "BASELINE_MEASURED_DIAGNOSTIC" for row in baselines
        ),
        "full_vmap_baseline_failure_count": baseline_failures,
        "worker_timeout_count": sum(
            bool(row.get("launcher", {}).get("timed_out")) for row in supervised
        ),
        "candidate_completed_call_deadline_exceedance_count": sum(
            row.get("measurement", {}).get(
                "total_completed_call_deadline_exceedance_count", 0
            )
            for row in results
        ),
        "baseline_completed_call_deadline_exceedance_count": sum(
            row.get("measurement", {}).get(
                "total_completed_call_deadline_exceedance_count", 0
            )
            for row in baselines
        ),
    }


def _failure(identity: dict, kind: str, message: str) -> dict:
    """Build one launcher-owned worker failure payload."""

    return {
        "schema_version": 1,
        "status": "FAILED_DIAGNOSTIC",
        "worker_role": identity["phase"],
        "candidate": "integrated-retained-factorized-direct-batch",
        **identity,
        "failure": {"type": kind, "message": message},
    }


def _is_sha256(value: Any) -> bool:
    """Return whether a value is one lowercase hexadecimal SHA-256."""

    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def _validate_payload(payload: dict, identity: dict) -> list[str]:
    """Validate child schema and coordinate identity before trusting JSON."""

    errors = []
    if payload.get("schema_version") != 1:
        errors.append("schema_version")
    if payload.get("worker_role") != identity["phase"]:
        errors.append("worker_role")
    for name in (
        "width",
        "scenario",
        "fixture_sha256",
        "mcvp_enabled_static_profile",
    ):
        if name in identity and payload.get(name) != identity[name]:
            errors.append(name)
    if payload.get("candidate") != "integrated-retained-factorized-direct-batch":
        errors.append("candidate")
    role = identity["phase"]
    statuses = {
        "fixture": {"FIXTURE_READY", "FAILED_DIAGNOSTIC"},
        "timing": {
            "MEASURED_DIAGNOSTIC_PENDING_INDEPENDENT_REVIEW",
            "FAILED_DIAGNOSTIC",
        },
        "parity": {"PARITY_CONFIRMED", "FAILED_DIAGNOSTIC"},
        "baseline": {"BASELINE_MEASURED_DIAGNOSTIC", "FAILED_DIAGNOSTIC"},
    }
    status = payload.get("status")
    if not isinstance(status, str) or status not in statuses[role]:
        errors.append("status")
        return errors
    if status == "FAILED_DIAGNOSTIC":
        failures = payload.get("failures")
        if not isinstance(payload.get("failure"), dict) and not (
            isinstance(failures, list) and failures
        ):
            errors.append("failure")
        return errors
    if successful_status(status):
        required = {
            "fixture": ("fixture_sha256",),
            "timing": ("fixture_sha256", "measurement"),
            "parity": (
                "fixture_sha256",
                "timing_worker_validation_output_sha256",
                "parity_validation_output_sha256",
                "scalar_output_parity",
            ),
            "baseline": (
                "fixture_sha256",
                "measurement",
                "candidate_validation_output_sha256",
                "baseline_validation_output_sha256",
            ),
        }[role]
        errors.extend(name for name in required if name not in payload)
        for name in (
            "fixture_sha256",
            "source_manifest_sha256_before",
            "source_manifest_sha256_after",
        ):
            if not _is_sha256(payload.get(name)):
                errors.append(name)
        if role == "fixture" and not _is_sha256(payload.get("corpus_sha256")):
            errors.append("corpus_sha256")
        if payload.get("source_provenance_unchanged") is not True:
            errors.append("source_provenance_unchanged")
        if role in ("timing", "baseline"):
            measurement = payload.get("measurement")
            if not isinstance(measurement, dict) or not _is_sha256(
                measurement.get("post_timing_validation_output_sha256")
            ):
                errors.append("measurement.post_timing_validation_output_sha256")
        if role == "parity":
            scalar = payload.get("scalar_output_parity")
            if not isinstance(scalar, dict) or scalar.get("matches") is not True:
                errors.append("scalar_output_parity.matches")
            for name in (
                "timing_worker_validation_output_sha256",
                "parity_validation_output_sha256",
            ):
                if not _is_sha256(payload.get(name)):
                    errors.append(name)
            if payload.get("timing_worker_validation_output_matches") is not True:
                errors.append("timing_worker_validation_output_matches")
        if role == "baseline":
            for name in (
                "candidate_validation_output_sha256",
                "baseline_validation_output_sha256",
            ):
                if not _is_sha256(payload.get(name)):
                    errors.append(name)
            if payload.get("candidate_validation_output_matches") is not True:
                errors.append("candidate_validation_output_matches")
    return errors


def supervise(
    command: list[str],
    output: Path,
    timeout: float,
    identity: dict,
    launch_epoch_env: str,
    repo: Path,
) -> dict:
    """Run one fresh process group with a hard timeout and retain failures."""

    environment = os.environ.copy()
    environment[launch_epoch_env] = str(time.time_ns())
    environment["PYTHONDONTWRITEBYTECODE"] = "1"
    environment["PYTHONHASHSEED"] = "0"
    environment["JAX_ENABLE_COMPILATION_CACHE"] = "false"
    cache = output.parent / f"xla-cache-{output.stem}"
    cache.mkdir()
    environment["JAX_COMPILATION_CACHE_DIR"] = str(cache)
    started = time.perf_counter_ns()
    try:
        process = subprocess.Popen(
            command,
            cwd=repo,
            env=environment,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=True,
        )
    except OSError as error:
        payload = _failure(identity, "WorkerLaunchFailure", str(error))
        payload["launcher"] = {
            "hard_process_group_timeout_enforced": True,
            "timed_out": False,
            "worker_not_started": True,
            "argv": command,
            "cwd": str(repo),
            "sequence_index": identity["sequence_index"],
            "persistent_compilation_cache_disabled": True,
        }
        return payload
    try:
        stdout, stderr = process.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        stdout, stderr = process.communicate()
        payload = _failure(
            identity, "WorkerTimeout", f"worker exceeded {timeout} seconds"
        )
        payload["launcher"] = {
            "hard_process_group_timeout_enforced": True,
            "timed_out": True,
            "worker_timeout_seconds": timeout,
            "worker_wall_seconds": (time.perf_counter_ns() - started) / 1e9,
            "argv": command,
            "cwd": str(repo),
            "sequence_index": identity["sequence_index"],
            "persistent_compilation_cache_disabled": True,
            "stdout_tail": _tail(stdout),
            "stderr_tail": _tail(stderr),
        }
        return payload
    elapsed = (time.perf_counter_ns() - started) / 1e9
    try:
        payload = json.loads(output.read_text(encoding="utf-8"))
    except Exception as error:
        payload = _failure(identity, "WorkerOutputFailure", str(error))
    validation = (
        _validate_payload(payload, identity)
        if isinstance(payload, dict)
        else ["root_object"]
    )
    if validation:
        payload = _failure(identity, "WorkerSchemaFailure", ",".join(validation))
    payload["launcher"] = {
        "hard_process_group_timeout_enforced": True,
        "timed_out": False,
        "worker_timeout_seconds": timeout,
        "worker_wall_seconds": elapsed,
        "worker_returncode": process.returncode,
        "argv": command,
        "cwd": str(repo),
        "sequence_index": identity["sequence_index"],
        "persistent_compilation_cache_disabled": True,
        "stdout_tail": _tail(stdout),
        "stderr_tail": _tail(stderr),
    }
    if process.returncode != 0 and successful_status(payload.get("status", "")):
        payload.update(_failure(identity, "WorkerExitFailure", str(process.returncode)))
    return payload
