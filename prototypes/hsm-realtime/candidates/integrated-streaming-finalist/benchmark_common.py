"""Import-light measurement, provenance, and worker supervision helpers."""

from __future__ import annotations

import hashlib
import importlib.util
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
from typing import Any, Callable


def percentile(samples: list[float], quantile: float) -> float:
    """Return a linearly interpolated empirical percentile."""

    ordered = sorted(samples)
    position = (len(ordered) - 1) * quantile
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return ordered[lower] * (1 - fraction) + ordered[upper] * fraction


def sample_summary(samples: list[float], width: int, deadline: float) -> dict:
    """Summarize warmed whole-call latency and separate throughput."""

    throughput = [width / sample for sample in samples]
    return {
        "warmed_sample_count": len(samples),
        "warmed_whole_call_samples_seconds": samples,
        "warmed_whole_call_p50_seconds": percentile(samples, 0.50),
        "warmed_whole_call_p95_seconds": percentile(samples, 0.95),
        "warmed_whole_call_p99_seconds": percentile(samples, 0.99),
        "warmed_whole_call_maximum_seconds": max(samples),
        "warmed_whole_call_mean_seconds": statistics.fmean(samples),
        "warmed_whole_call_variance_seconds_squared": statistics.pvariance(samples),
        "percentile_method": "linear interpolation at (n-1)*q",
        "descriptive_tail_only": True,
        "whole_call_latency_never_divided_by_width": True,
        "throughput_semantic_lanes_per_second_samples": throughput,
        "throughput_semantic_lanes_per_second_p50": percentile(throughput, 0.50),
        "throughput_semantic_lanes_per_second_minimum": min(throughput),
        "deadline_seconds": deadline,
        "measured_deadline_exceedance_count": sum(
            sample >= deadline for sample in samples
        ),
    }


def _timed(function: Callable[[], Any], sync) -> tuple[float, Any, dict | None]:
    """Synchronously time one call while retaining its Python failure."""

    started = time.perf_counter_ns()
    try:
        value = sync(function())
    except Exception as error:
        return (
            (time.perf_counter_ns() - started) / 1e9,
            None,
            {"type": type(error).__name__, "message": str(error)},
        )
    return (time.perf_counter_ns() - started) / 1e9, value, None


def _discarded_call(executable, inputs, sync):
    """Time one synchronized call and release its output immediately."""

    elapsed, output, error = _timed(lambda: executable(*inputs), sync)
    del output
    return elapsed, error


def _validation_call(executable, inputs, sync, jax):
    """Run one excluded call and transfer its complete output to host."""

    elapsed, output, error = _timed(lambda: executable(*inputs), sync)
    if error is not None:
        return elapsed, None, None, error
    started = time.perf_counter_ns()
    host = jax.device_get(output)
    transfer = (time.perf_counter_ns() - started) / 1e9
    del output
    return elapsed, transfer, host, None


def _repeat_validation(executable, inputs, measurement, failures, sync, jax, np):
    """Run two excluded calls and require equal complete-output digests."""

    records, hosts = [], []
    for index in range(2):
        elapsed, transfer, host, error = _validation_call(executable, inputs, sync, jax)
        records.append({"execution_seconds": elapsed, "transfer_seconds": transfer})
        measurement["excluded_post_timing_validation_calls"] = records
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
    digests = [tree_digest(value, jax, np) for value in hosts]
    measurement.update(
        {
            "first_validation_full_output_sha256": digests[0],
            "second_validation_full_output_sha256": digests[1],
            "post_timing_validation_output_sha256": digests[1],
            "outputs_stable_across_excluded_validation_calls": digests[0]
            == digests[1],
        }
    )
    if digests[0] != digests[1]:
        failures.append({"phase": "repeat_output_stability"})
    return hosts[1], measurement, failures


def measure_executable(executable, inputs, args, sync, jax, np):
    """Measure without live outputs, then return excluded validation output."""

    failures = []
    first, error = _discarded_call(executable, inputs, sync)
    measurement = {
        "first_postcompile_seconds": first,
        "first_postcompile_attempt_count": 1,
        "first_postcompile_success_count": int(error is None),
        "first_postcompile_failure_count": int(error is not None),
        "first_postcompile_completed": error is None,
        "first_postcompile_attempt_deadline_exceeded": first >= args.deadline_seconds,
        "first_postcompile_deadline_exceeded": (
            None if error else first >= args.deadline_seconds
        ),
        "warmup_whole_call_samples_seconds": [],
        "warmup_deadline_exceedance_count": 0,
        "pre_turn_inputs_reused_for_all_calls": True,
        "timed_outputs_released_before_next_call": True,
        "per_call_hard_timeout_implemented": False,
    }
    if error is not None:
        failures.append(
            {"phase": "first_postcompile", "elapsed_seconds": first, **error}
        )
        measurement["total_completed_call_deadline_exceedance_count"] = 0
        measurement["total_candidate_call_attempt_count"] = 1
        measurement["total_candidate_call_success_count"] = 0
        measurement["total_candidate_call_failure_count"] = 1
        return None, measurement, failures
    warmups, warmup_attempts = [], 0
    for index in range(args.warmups):
        warmup_attempts += 1
        elapsed, error = _discarded_call(executable, inputs, sync)
        if error is not None:
            failures.append(
                {
                    "phase": "warmup",
                    "index": index,
                    "elapsed_seconds": elapsed,
                    **error,
                }
            )
            break
        warmups.append(elapsed)
    samples, measurement_attempts = [], 0
    if not failures:
        for index in range(args.repetitions):
            measurement_attempts += 1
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
    warm_excess = sum(value >= args.deadline_seconds for value in warmups)
    measurement.update(
        {
            "warmup_whole_call_samples_seconds": warmups,
            "warmup_attempt_count": warmup_attempts,
            "warmup_success_count": len(warmups),
            "warmup_failure_count": warmup_attempts - len(warmups),
            "measurement_attempt_count": measurement_attempts,
            "measurement_success_count": len(samples),
            "measurement_failure_count": measurement_attempts - len(samples),
            "warmup_deadline_exceedance_count": warm_excess,
            "total_candidate_call_attempt_count": 1
            + warmup_attempts
            + measurement_attempts,
            "total_candidate_call_success_count": 1 + len(warmups) + len(samples),
            "total_candidate_call_failure_count": (
                warmup_attempts - len(warmups)
            )
            + (measurement_attempts - len(samples)),
            "total_completed_call_deadline_exceedance_count": int(
                first >= args.deadline_seconds
            )
            + warm_excess
            + sum(value >= args.deadline_seconds for value in samples),
        }
    )
    if failures:
        measurement["partial_warmed_whole_call_samples_seconds"] = samples
        return None, measurement, failures
    measurement.update(sample_summary(samples, args.width, args.deadline_seconds))
    return _repeat_validation(executable, inputs, measurement, failures, sync, jax, np)


def tree_digest(tree: Any, jax: Any, np: Any) -> str:
    """Hash every pytree leaf with path, dtype, shape, and exact bytes."""

    digest = hashlib.sha256()
    for path, leaf in jax.tree_util.tree_flatten_with_path(tree)[0]:
        value = np.ascontiguousarray(np.asarray(leaf))
        digest.update(jax.tree_util.keystr(path).encode() + b"\0")
        digest.update(value.dtype.str.encode() + b"\0")
        digest.update(json.dumps(value.shape).encode() + b"\0")
        digest.update(value.tobytes())
    return digest.hexdigest()


def tree_nbytes(tree: Any, jax: Any, np: Any) -> int:
    """Return the exact logical byte volume of every pytree array leaf."""

    return sum(
        int(np.asarray(leaf).nbytes) for leaf in jax.tree_util.tree_leaves(tree)
    )


def named_projection(value: Any, fields, state: Any, jax: Any, np: Any) -> dict:
    """Return lossless leaf metadata for all named fields and retained state."""

    named = [(name, getattr(value, name)) for name in fields]
    if state is not None:
        named.extend(
            (f"state{jax.tree_util.keystr(path)}", leaf)
            for path, leaf in jax.tree_util.tree_flatten_with_path(state)[0]
        )
    records, digest = [], hashlib.sha256()
    for name, leaf in named:
        array = np.ascontiguousarray(np.asarray(leaf))
        row = {
            "name": name,
            "dtype": array.dtype.str,
            "shape": list(array.shape),
            "byte_length": array.nbytes,
            "sha256": hashlib.sha256(array.tobytes()).hexdigest(),
        }
        digest.update(json.dumps(row, sort_keys=True, separators=(",", ":")).encode())
        records.append(row)
    return {"sha256": digest.hexdigest(), "leaves": records}


def trees_equal(left: Any, right: Any, jax: Any, np: Any) -> bool:
    """Compare two equal-structure pytrees leaf-for-leaf."""

    left_leaves, left_tree = jax.tree_util.tree_flatten(left)
    right_leaves, right_tree = jax.tree_util.tree_flatten(right)
    return left_tree == right_tree and all(
        np.array_equal(np.asarray(a), np.asarray(b))
        for a, b in zip(left_leaves, right_leaves, strict=True)
    )


def memory_analysis(executable: Any) -> dict:
    """Return XLA buffer-assignment fields, explicitly not an observed peak."""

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
                None
                if getattr(analysis, name, None) is None
                else int(getattr(analysis, name))
            )
            for name in names
        },
    }


def rss(kind: int) -> dict:
    """Return a normalized process-lifetime high-water RSS observation."""

    raw = int(resource.getrusage(kind).ru_maxrss)
    multiplier = 1 if platform.system() == "Darwin" else 1024
    return {
        "ru_maxrss_raw": raw,
        "source_unit": "bytes" if multiplier == 1 else "KiB",
        "lifetime_high_water_bytes": raw * multiplier,
        "not_a_phase_delta": True,
    }


def device_memory(jax: Any) -> dict:
    """Capture allocator counters while refusing to call them device RSS."""

    rows = []
    for index, device in enumerate(jax.devices()):
        try:
            stats = device.memory_stats()
        except Exception as error:
            rows.append({"device": index, "available": False, "error": str(error)})
            continue
        selected = {} if not stats else {
            key: value
            for key, value in stats.items()
            if any(word in key.lower() for word in ("peak", "bytes", "alloc"))
            and isinstance(value, (int, float, str, bool))
        }
        rows.append({"device": index, "available": bool(stats), "statistics": selected})
    return {
        "metric_kind": "backend_allocator_lifetime_statistics_not_device_rss",
        "devices": rows,
    }


def runtime_environment(jax: Any, jaxlib: Any) -> dict:
    """Capture software, device, allocator, and compilation-cache coordinates."""

    flags = (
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
        "environment_flags": {name: os.environ.get(name) for name in flags},
    }


def _git(repo: Path, *arguments: str) -> str | None:
    """Read one Git coordinate without changing repository state."""

    completed = subprocess.run(
        ["git", *arguments], cwd=repo, capture_output=True, text=True, check=False
    )
    return completed.stdout.rstrip("\n") if completed.returncode == 0 else None


def _jaxmarl_paths() -> list[Path]:
    """Conservatively locate all installed JAXMARL Python authority source."""

    spec = importlib.util.find_spec("jaxmarl")
    if spec is None or spec.origin is None:
        return []
    root = Path(spec.origin).resolve().parent
    return sorted(root.rglob("*.py"))


def provenance_paths(repo: Path, here: Path) -> tuple[Path, ...]:
    """Enumerate a conservative executable, authority, corpus, and contract graph."""

    # Every sibling Python helper is executable or fixture authority for this
    # frozen candidate, including validation_fixtures.py and repair_fixtures.py.
    paths = list(here.glob("*.py"))
    paths.extend(
        path
        for path in (here / "README.md", here / "BENCHMARK.md")
        if path.exists()
    )
    for name in (
        "chronology-retained",
        "chronology-direct",
        "frontier-subset-dp",
        "historical-factorized",
        "historical-derived-streaming",
        "integrated-dense-engine",
        "integrated-retained-factorized",
        "dense-physical-mask",
        "sparse-rectangle-backend",
        "final-streaming-classifier",
    ):
        paths.extend((here.parent / name).rglob("*.py"))
    protected = repo / "src/obl/obl_train/conventions/h_group"
    paths.extend(protected.rglob("*.py"))
    paths.extend(protected.rglob("*.json"))
    prototype = here.parents[1]
    paths.extend(
        (
            repo / "AGENTS.md",
            repo / "CONTEXT.md",
            repo / "pyproject.toml",
            repo / "uv.lock",
            repo / "src/llm_hanabi/game_seed.py",
            repo / "src/llm_hanabi/game_seed_contract.py",
            repo / "docs/reference/hsm-runtime-complexity-audit.md",
            repo / "docs/adr"
            / (
                "0024-h-group-supports-three-workflows-through-"
                "two-semantic-operations.md"
            ),
            prototype / "validation/max-history-corpus/corpus.json",
            prototype / "evidence/design/integrated-batch-architecture.md",
            prototype / "evidence/validation/integrated-adversarial-plan.md",
            prototype
            / "evidence/reviews/integrated-streaming-finalist-validation-gap-review.md",
            prototype
            / "evidence/reviews/integrated-batch-benchmark-contract-review.md",
        )
    )
    paths.extend(_jaxmarl_paths())
    return tuple(sorted({path.resolve() for path in paths if path.exists()}))


def _label(repo: Path, path: Path) -> str:
    """Return stable repository-relative or explicit external path provenance."""

    try:
        return str(path.relative_to(repo))
    except ValueError:
        return f"external:{path}"


def provenance(repo: Path, here: Path, argv: list[str]) -> dict:
    """Hash the declared graph and record Git, invocation, and environment."""

    paths = provenance_paths(repo, here)
    hashes = {
        _label(repo, path): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in paths
    }
    digest = hashlib.sha256()
    for name, value in sorted(hashes.items()):
        digest.update(name.encode() + b"\0" + value.encode() + b"\n")
    flags = (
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
    jaxmarl = _jaxmarl_paths()
    jaxmarl_labels = [_label(repo, path.resolve()) for path in jaxmarl]
    jaxmarl_spec = importlib.util.find_spec("jaxmarl")
    jaxmarl_origin = (
        None
        if jaxmarl_spec is None or jaxmarl_spec.origin is None
        else Path(jaxmarl_spec.origin).resolve()
    )
    return {
        "git_commit": _git(repo, "rev-parse", "HEAD"),
        "git_branch": _git(repo, "branch", "--show-current"),
        "git_dirty_snapshot": (
            _git(repo, "status", "--porcelain=v1", "--untracked-files=all") or ""
        ).splitlines(),
        "manifest_sha256": digest.hexdigest(),
        "sha256": hashes,
        "candidate_sibling_python_glob": str(here / "*.py"),
        "candidate_sibling_python_file_count": len(list(here.glob("*.py"))),
        "jaxmarl_python_source_root": (
            None if jaxmarl_origin is None else str(jaxmarl_origin.parent)
        ),
        "jaxmarl_module_origin": (
            None if jaxmarl_origin is None else str(jaxmarl_origin)
        ),
        "jaxmarl_module_origin_manifested": (
            False
            if jaxmarl_origin is None
            else _label(repo, jaxmarl_origin) in hashes
        ),
        "jaxmarl_python_file_count": len(jaxmarl),
        "jaxmarl_manifest_labels": jaxmarl_labels,
        "all_jaxmarl_python_files_manifested": bool(jaxmarl)
        and all(label in hashes for label in jaxmarl_labels),
        "argv": argv,
        "cwd": str(repo),
        "python_executable": sys.executable,
        "environment_flags": {name: os.environ.get(name) for name in flags},
    }


def atomic_write(path: Path, payload: dict) -> None:
    """Flush, fsync, and atomically replace one compact JSON artifact."""

    path.parent.mkdir(parents=True, exist_ok=True)
    rendered = (
        json.dumps(
            payload,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
        + "\n"
    )
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with temporary.open("w", encoding="utf-8") as stream:
            stream.write(rendered)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def atomic_write_new(path: Path, payload: dict) -> None:
    """Atomically publish one new JSON artifact without replacing a target."""

    path.parent.mkdir(parents=True, exist_ok=True)
    rendered = (
        json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
        + "\n"
    )
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with temporary.open("x", encoding="utf-8") as stream:
            stream.write(rendered)
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _tail(value: str | bytes | None) -> str:
    """Return a bounded subprocess diagnostic tail."""

    if value is None:
        return ""
    text = value.decode(errors="replace") if isinstance(value, bytes) else value
    return text[-8000:]


def _launcher_failure(identity: dict, kind: str, message: str) -> dict:
    """Build one supervisor-owned typed failure envelope."""

    return {
        "schema_version": identity["schema_version"],
        "candidate": identity["candidate"],
        "status": "FAILED_DIAGNOSTIC",
        "worker_role": identity["worker_role"],
        "identity": identity,
        "failure": {"type": kind, "message": message},
    }


def _valid_sha(value: Any) -> bool:
    """Return whether a value is one lowercase hexadecimal SHA-256."""

    return isinstance(value, str) and len(value) == 64 and all(
        character in "0123456789abcdef" for character in value
    )


def _validate_source_payload(payload: dict) -> list[str]:
    """Validate exact before/after source maps and imported JAXMARL binding."""

    errors = []
    for name in ("source_manifest_sha256_before", "source_manifest_sha256_after"):
        if not _valid_sha(payload.get(name)):
            errors.append(name)
    if payload.get("source_provenance_unchanged") is not True:
        errors.append("source_provenance_unchanged")
    before = payload.get("source_provenance_before")
    after = payload.get("source_provenance_after")
    if not isinstance(before, dict) or before != after:
        return [*errors, "source_provenance_maps"]
    if before.get("manifest_sha256") != payload.get(
        "source_manifest_sha256_before"
    ):
        errors.append("source_provenance_before.manifest_sha256")
    if after.get("manifest_sha256") != payload.get(
        "source_manifest_sha256_after"
    ):
        errors.append("source_provenance_after.manifest_sha256")
    if before.get("all_jaxmarl_python_files_manifested") is not True:
        errors.append("source_provenance.jaxmarl_closure")
    if before.get("jaxmarl_module_origin_manifested") is not True:
        errors.append("source_provenance.jaxmarl_origin")
    environment = payload.get("environment")
    environment = environment if isinstance(environment, dict) else {}
    runtime_jaxmarl = environment.get("jaxmarl", {})
    runtime_jaxmarl = (
        runtime_jaxmarl if isinstance(runtime_jaxmarl, dict) else {}
    )
    if runtime_jaxmarl.get("module_path") != before.get("jaxmarl_module_origin"):
        errors.append("environment.jaxmarl.module_path")
    if before.get("candidate_sibling_python_file_count", 0) < 1:
        errors.append("source_provenance.candidate_sibling_python_file_count")
    return errors


def _validate_fixture_identity(payload, identity, errors):
    """Validate fixture identity and independently serialized prefix digests."""

    if not _valid_sha(payload.get("fixture_sha256")):
        errors.append("fixture_sha256")
    if payload.get("profile") != identity["profile"]:
        errors.append("profile")
    if payload.get("fixture_contract_sha256") != identity["fixture_contract_sha256"]:
        errors.append("fixture_contract_sha256")
    evidence = payload.get("selected_role_evidence")
    evidence = evidence if isinstance(evidence, dict) else {}
    for role, row in evidence.items():
        if not isinstance(row, dict):
            errors.append(f"selected_role_evidence.{role}")
            continue
        try:
            encoded = json.dumps(
                row.get("accepted_prefix", []), separators=(",", ":"), allow_nan=False
            ).encode()
        except (TypeError, ValueError):
            encoded = b""
        if hashlib.sha256(encoded).hexdigest() != row.get("accepted_prefix_sha256"):
            errors.append(f"selected_role_evidence.{role}.accepted_prefix_sha256")


def _validate_coordinate_identity(payload, identity, errors):
    """Validate coordinate, profile, and fixture identity fields."""

    coordinate = payload.get("coordinate")
    encoded = (
        json.dumps(
            coordinate, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
        if isinstance(coordinate, dict) else b""
    )
    if hashlib.sha256(encoded).hexdigest() != identity["coordinate_sha256"]:
        errors.append("coordinate")
    if payload.get("profile") != identity["profile"]:
        errors.append("profile")
    if payload.get("fixture_sha256") != identity["fixture_sha256"]:
        errors.append("fixture_sha256")


def _validate_timing_identity(payload, errors):
    """Validate timing output projection and complete-output digest shape."""

    measurement = payload.get("measurement")
    if not isinstance(measurement, dict):
        errors.append("measurement")
        measurement = {}
    elif not _valid_sha(measurement.get("post_timing_validation_output_sha256")):
        errors.append("measurement")
    validation = payload.get("post_timing_validation")
    validation = validation if isinstance(validation, dict) else {}
    if validation.get("matches") is not True:
        errors.append("post_timing_validation.matches")
    projection = measurement.get("post_timing_validation_projection", {})
    projection = projection if isinstance(projection, dict) else {}
    coordinate = payload.get("coordinate")
    coordinate = coordinate if isinstance(coordinate, dict) else {}
    projection_shape = (
        isinstance(projection.get("leaves"), list)
        if coordinate.get("interface") in ("scalar", "batch")
        else projection.get("complete_private_output_tree") is True
    )
    if not _valid_sha(projection.get("sha256")) or not projection_shape:
        errors.append("measurement.post_timing_validation_projection")
    if measurement.get("post_timing_validation_output_logical_bytes", 0) <= 0:
        errors.append("measurement.post_timing_validation_output_logical_bytes")


def _validate_comparator_identity(payload, identity, errors):
    """Validate comparator summary and timing-output digest bindings."""

    parity = payload.get("parity")
    parity = parity if isinstance(parity, dict) else {}
    if parity.get("matches") is not True:
        errors.append("parity.matches")
    if payload.get("timing_worker_output_matches") is not True:
        errors.append("timing_worker_output_matches")
    for name in (
        "timing_worker_validation_output_sha256",
        "comparator_candidate_output_sha256",
    ):
        if not _valid_sha(payload.get(name)):
            errors.append(name)
    expected = identity.get("expected_output_sha256")
    if payload.get("timing_worker_validation_output_sha256") != expected:
        errors.append("timing_worker_validation_output_sha256.identity")
    if payload.get("comparator_candidate_output_sha256") != expected:
        errors.append("comparator_candidate_output_sha256.identity")


def _validate_worker_payload(
    payload: dict, identity: dict, contract, schema, schema_context
) -> list[str]:
    """Validate role, coordinate, status, provenance, and success subtrees."""

    errors = []
    for name in ("schema_version", "candidate", "worker_role"):
        if payload.get(name) != identity.get(name):
            errors.append(name)
    if payload.get("identity") != identity:
        errors.append("identity")
    status = payload.get("status")
    if status not in contract.expected_statuses(identity["worker_role"]):
        return [*errors, "status"]
    if status == contract.FAILED:
        if not isinstance(payload.get("failure"), dict) and not payload.get("failures"):
            errors.append("failure")
        return errors
    errors.extend(_validate_source_payload(payload))
    role = identity["worker_role"]
    if role == "fixture":
        _validate_fixture_identity(payload, identity, errors)
    else:
        _validate_coordinate_identity(payload, identity, errors)
    if role == "timing":
        _validate_timing_identity(payload, errors)
    elif role in ("parity", "protected"):
        _validate_comparator_identity(payload, identity, errors)
    try:
        errors.extend(contract.validate_success_payload(payload))
    except Exception as error:
        errors.append(f"legacy_schema_validator_exception.{type(error).__name__}")
    errors.extend(schema.validate_success_payload(
        payload, identity, contract, schema_context
    ))
    return errors


def validate_worker_payload(
    payload: Any, identity: dict, contract, schema, schema_context
) -> list[str]:
    """Return worker schema errors for arbitrary JSON without raising."""

    try:
        if not isinstance(payload, dict):
            return ["root_object"]
        return _validate_worker_payload(
            payload, identity, contract, schema, schema_context
        )
    except Exception as error:
        return [f"worker_schema_validator_exception.{type(error).__name__}"]


def _communicate(process, timeout):
    """Collect one child, killing its process group on timeout/interruption."""

    try:
        stdout, stderr = process.communicate(timeout=timeout)
        return stdout, stderr, False
    except subprocess.TimeoutExpired:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        stdout, stderr = process.communicate()
        return stdout, stderr, True
    except BaseException:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.communicate()
        raise


def _schema_checked_payload(
    payload, identity, launcher_manifest, repo, contract, schema, security
):
    """Convert every malformed positive into one nested typed failure."""

    context = {
        "repo": str(repo),
        "launcher_manifest": launcher_manifest,
        "fixture_observation": (
            security.fixture_observation(identity)
            if identity.get("worker_role") == "fixture" else None
        ),
    }
    try:
        validation = validate_worker_payload(
            payload, identity, contract, schema, context
        )
        schema_exception = None
    except Exception as error:
        validation = [f"worker_schema_boundary_exception.{type(error).__name__}"]
        schema_exception = {"type": type(error).__name__, "message": str(error)}
    if isinstance(payload, dict) and payload.get("status") != contract.FAILED:
        launched_sha = launcher_manifest.get("manifest_sha256")
        if payload.get("source_manifest_sha256_before") != launched_sha:
            validation.append("launcher_source_manifest_before")
        if payload.get("source_manifest_sha256_after") != launched_sha:
            validation.append("launcher_source_manifest_after")
    if not validation:
        return payload
    rejected = payload
    payload = _launcher_failure(
        identity, "WorkerSchemaFailure", ",".join(validation)
    )
    payload["rejected_worker_payload"] = rejected
    payload["worker_schema_errors"] = validation
    if schema_exception is not None:
        payload["worker_schema_exception"] = schema_exception
    return payload


def supervise(
    command,
    output,
    timeout,
    identity,
    launcher_manifest,
    repo,
    contract,
    schema,
    security,
    cache,
    capability,
):
    """Run one fresh process group with timeout and complete failure evidence."""

    if output.exists():
        return _launcher_failure(identity, "StaleWorkerOutput", str(output))
    environment = os.environ.copy()
    environment["HSM_FINALIST_BENCH_LAUNCH_NS"] = str(time.time_ns())
    environment["PYTHONDONTWRITEBYTECODE"] = "1"
    environment["PYTHONHASHSEED"] = "0"
    environment["JAX_ENABLE_COMPILATION_CACHE"] = "false"
    environment[security.CAPABILITY_ENV] = capability
    cache.mkdir(mode=0o700)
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
        payload = _launcher_failure(identity, "WorkerLaunchFailure", str(error))
        payload["launcher"] = {
            "argv": command,
            "launcher_source_provenance": launcher_manifest,
        }
        return payload
    stdout, stderr, timed_out = _communicate(process, timeout)
    elapsed = (time.perf_counter_ns() - started) / 1e9
    if timed_out:
        payload = _launcher_failure(
            identity, "WorkerTimeout", f"exceeded {timeout} seconds"
        )
        if output.exists():
            try:
                payload["partial_worker_output"] = json.loads(
                    output.read_text(encoding="utf-8")
                )
            except Exception as error:
                payload["partial_worker_output_error"] = str(error)
    else:
        try:
            payload = json.loads(output.read_text(encoding="utf-8"))
        except Exception as error:
            payload = _launcher_failure(identity, "WorkerOutputFailure", str(error))
    payload = _schema_checked_payload(
        payload, identity, launcher_manifest, repo, contract, schema, security
    )
    if process.returncode != 0 and payload.get("status") != contract.FAILED:
        rejected = payload
        payload = _launcher_failure(
            identity, "WorkerExitFailure", str(process.returncode)
        )
        payload["rejected_worker_payload"] = rejected
    payload["launcher"] = {
        "hard_process_group_timeout_enforced": True,
        "timed_out": timed_out,
        "worker_timeout_seconds": timeout,
        "worker_wall_seconds": elapsed,
        "worker_returncode": process.returncode,
        "argv": command,
        "cwd": str(repo),
        "sequence_index": identity["sequence_index"],
        "persistent_compilation_cache_disabled": True,
        "launcher_source_provenance": launcher_manifest,
        "stdout_tail": _tail(stdout),
        "stderr_tail": _tail(stderr),
    }
    return payload
