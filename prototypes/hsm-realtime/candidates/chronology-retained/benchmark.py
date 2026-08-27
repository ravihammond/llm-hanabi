"""Worker for fresh-process retained selected-path measurements.

Invoke this module through ``run_benchmark.py`` so startup and a real
whole-worker timeout are measured outside the JAX-importing process.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import importlib.util
import io
import json
import os
import platform
import resource
import statistics
import subprocess
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Callable

import jax
import jax.numpy as jnp
import jaxlib
import numpy as np

from llm_hanabi.game_seed import key_from_game_seed
from obl.obl_train.conventions.h_group.projections.selected import (
    evaluate_selected_action,
)
from obl.obl_train.conventions.h_group.replay import (
    CanonicalReplay,
    GroundedRepair,
    HGroupLaneState,
)

_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parents[3]
_CORPUS = _HERE.parents[1] / "validation" / "max-history-corpus" / "corpus.json"
_LAUNCH_EPOCH_NS = os.environ.get("CHRONOLOGY_RETAINED_LAUNCH_EPOCH_NS")


def _load(path: Path, name: str):
    """Load one isolated candidate module."""

    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


candidate = _load(_HERE / "selected_path_retained.py", "bench_retained_selected")
_MODULE_READY_EPOCH_NS = time.time_ns()


def _sync(tree: Any) -> Any:
    """Synchronize every array leaf and return the original pytree."""

    for leaf in jax.tree_util.tree_leaves(tree):
        if hasattr(leaf, "block_until_ready"):
            leaf.block_until_ready()
    return tree


def _timed(function: Callable[[], Any]) -> tuple[float, Any, dict | None]:
    """Run and synchronize one callable while preserving failures."""

    started = time.perf_counter_ns()
    try:
        value = _sync(function())
    except Exception as error:  # Benchmark failures are retained as evidence.
        elapsed = (time.perf_counter_ns() - started) / 1e9
        return elapsed, None, {
            "type": type(error).__name__,
            "message": str(error),
        }
    return (time.perf_counter_ns() - started) / 1e9, value, None


def _percentile(samples: list[float], quantile: float) -> float:
    """Return a linearly interpolated empirical percentile."""

    ordered = sorted(samples)
    position = (len(ordered) - 1) * quantile
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return ordered[lower] * (1 - fraction) + ordered[upper] * fraction


def _sample_summary(samples: list[float], batch_size: int, deadline: float) -> dict:
    """Summarize synchronized whole-batch latency and derived throughput."""

    throughput = [batch_size / value for value in samples]
    return {
        "batch_whole_step_samples_seconds": samples,
        "p50_seconds": _percentile(samples, 0.50),
        "p95_seconds": _percentile(samples, 0.95),
        "p99_seconds": _percentile(samples, 0.99),
        "maximum_seconds": max(samples),
        "mean_seconds": statistics.fmean(samples),
        "variance_seconds_squared": statistics.pvariance(samples),
        "throughput_lanes_per_second_samples": throughput,
        "throughput_lanes_per_second_p50": _percentile(throughput, 0.50),
        "throughput_lanes_per_second_minimum": min(throughput),
        "deadline_seconds": deadline,
        "deadline_exceedances": sum(value >= deadline for value in samples),
    }


def _tree_digest(tree: Any) -> str:
    """Hash a host pytree for reproducible output-stability evidence."""

    digest = hashlib.sha256()
    for leaf in jax.tree_util.tree_leaves(tree):
        value = np.asarray(leaf)
        digest.update(value.dtype.str.encode())
        digest.update(json.dumps(value.shape).encode())
        digest.update(np.ascontiguousarray(value).tobytes())
    return digest.hexdigest()


def _stack(value: Any, batch_size: int) -> Any:
    """Repeat one scalar pytree over the explicit physical lane axis."""

    return jax.tree.map(lambda leaf: jnp.stack([leaf] * batch_size), value)


def _build_host_inputs(seed: int, batch_size: int):
    """Construct and synchronize a canonical boundary-zero lane and state."""

    with contextlib.redirect_stdout(io.StringIO()):
        import jaxmarl

    environment = jaxmarl.make("hanabi", num_agents=5)
    key = key_from_game_seed(seed)
    _, authority = environment.reset(key)
    replay = CanonicalReplay()
    lane = replay.initialize_from_authority(
        generation_id=replay.generation_id(key), authority_state=authority
    )
    state = candidate.initialize_selected_state(lane)
    device_values = _sync((_stack(lane, batch_size), _stack(state, batch_size)))
    lanes, states = jax.device_get(device_values)
    return replay, lanes, states


def _corpus_actions(seed: int, corpus_path: Path) -> tuple[int, ...]:
    """Load one authority-validated 72-action maximum-history sequence."""

    payload = json.loads(corpus_path.read_text(encoding="utf-8"))
    expected = payload.get("expected_action_count")
    topology = payload.get("topology", {})
    if payload.get("status") != "AUTHORITY_VALIDATED_MAX_HISTORY_CORPUS":
        raise ValueError("corpus status is not authority validated")
    if topology != {"num_players": 5, "hand_size": 4} or expected != 72:
        raise ValueError("corpus topology or maximum-history count changed")
    for game in payload["games"]:
        if game["game_seed"] == seed:
            actions = tuple(game["canonical_action_ids"])
            if len(actions) != expected or game["last_selected_boundary"] != 71:
                raise ValueError("corpus game does not span boundaries 0..71")
            return actions
    raise ValueError(f"corpus does not contain seed {seed}")


def _memory_analysis(executable: Any) -> dict:
    """Return JSON-safe XLA buffer-assignment fields."""

    try:
        analysis = executable.memory_analysis()
    except Exception as error:  # Backend support is explicitly reported.
        return {"available": False, "error": str(error)}
    names = (
        "argument_size_in_bytes",
        "output_size_in_bytes",
        "alias_size_in_bytes",
        "temp_size_in_bytes",
        "generated_code_size_in_bytes",
    )
    return {
        "available": True,
        **{
            name: (
                int(getattr(analysis, name))
                if getattr(analysis, name, None) is not None
                else None
            )
            for name in names
        },
    }


def _compile(function: Any, *inputs: Any) -> tuple[Any, dict]:
    """Lower and compile one fixed-shape executable with separate phases."""

    started = time.perf_counter_ns()
    lowered = function.lower(*inputs)
    lowering = (time.perf_counter_ns() - started) / 1e9
    started = time.perf_counter_ns()
    executable = lowered.compile()
    compilation = (time.perf_counter_ns() - started) / 1e9
    return executable, {
        "lowering_seconds": lowering,
        "compilation_seconds": compilation,
        "xla_memory_analysis": _memory_analysis(executable),
    }


def _candidate_executable(lanes: Any, actions: Any, states: Any, mcvp: bool):
    """Compile the complete retained batch selected operation."""

    function = jax.jit(
        lambda lane_batch, action_batch, state_batch: (
            candidate.evaluate_selected_action_retained_batch(
                lane_batch,
                action_batch,
                state_batch,
                mcvp_enabled=mcvp,
            )
        )
    )
    return _compile(function, lanes, actions, states)


def _canonical_executable(lanes: Any, actions: Any, mcvp: bool):
    """Compile the protected selected operation used only for output parity."""

    function = jax.jit(
        jax.vmap(
            lambda lane, action: evaluate_selected_action(
                lane,
                selected_action_id=action,
                num_players=5,
                mcvp_enabled=mcvp,
            )
        )
    )
    return _compile(function, lanes, actions)


def _measure_candidate(executable: Any, lanes: Any, actions: Any, state: Any, args):
    """Measure one coordinate while reusing exactly one pre-turn state."""

    first_seconds, first, first_error = _timed(
        lambda: executable(lanes, actions, state)
    )
    failures = [] if first_error is None else [{"phase": "first", **first_error}]
    if first is None:
        return None, None, {"first_execution_seconds": first_seconds}, failures
    started = time.perf_counter_ns()
    first_host = jax.device_get(first)
    first_transfer = (time.perf_counter_ns() - started) / 1e9
    warmup_samples = []
    for index in range(args.warmups):
        elapsed, _, error = _timed(lambda: executable(lanes, actions, state))
        warmup_samples.append(elapsed)
        if error is not None:
            failures.append({"phase": "warmup", "index": index, **error})
            break
    samples = []
    adopted = None
    if not failures:
        for index in range(args.repetitions):
            elapsed, value, error = _timed(
                lambda: executable(lanes, actions, state)
            )
            if error is not None:
                failures.append({"phase": "warmed", "index": index, **error})
                break
            samples.append(elapsed)
            adopted = value
    if adopted is None:
        return None, first_host, {
            "first_execution_seconds": first_seconds,
            "first_output_to_host_seconds": first_transfer,
            "warmup_samples_seconds": warmup_samples,
        }, failures
    started = time.perf_counter_ns()
    adopted_host = jax.device_get(adopted)
    adopted_transfer = (time.perf_counter_ns() - started) / 1e9
    measurement = {
        "first_execution_seconds": first_seconds,
        "first_output_to_host_seconds": first_transfer,
        "warmup_samples_seconds": warmup_samples,
        "adopted_output_to_host_seconds": adopted_transfer,
        "pre_turn_state_reused_for_every_invocation": True,
        "first_output_sha256": _tree_digest(first_host),
        "adopted_output_sha256": _tree_digest(adopted_host),
        "outputs_stable_across_repetitions": _tree_digest(first_host)
        == _tree_digest(adopted_host),
        "timed_failures": len(failures),
        "timed_timeouts": 0,
        "per_call_timeout_implemented": False,
        **_sample_summary(samples, args.batch_size, args.deadline_seconds),
    }
    return adopted.state, adopted_host, measurement, failures


def _output_parity(executable: Any, lanes: Any, actions: Any, actual: Any) -> dict:
    """Compare every lane's complete Follow/Violation with protected output."""

    elapsed, expected, error = _timed(lambda: executable(lanes, actions))
    if error is not None:
        return {
            "matches": False,
            "canonical_execution_seconds_excluded": elapsed,
            "failure": error,
        }
    started = time.perf_counter_ns()
    expected_host = jax.device_get(expected)
    transfer = (time.perf_counter_ns() - started) / 1e9
    actual_follows = np.asarray(actual.follows)
    actual_violates = np.asarray(actual.violates)
    expected_follows = np.asarray(expected_host.follows)
    expected_violates = np.asarray(expected_host.violates)
    valid = np.asarray(actual.valid_input)
    mismatched = ~(actual_follows == expected_follows)
    mismatched |= ~(actual_violates == expected_violates)
    mismatched |= ~valid
    indexes = np.flatnonzero(mismatched)
    return {
        "matches": not bool(indexes.size),
        "mismatch_count": int(indexes.size),
        "first_mismatch_lane_indexes": indexes[:16].tolist(),
        "all_candidate_valid_input": bool(np.all(valid)),
        "candidate_semantic_sha256": _tree_digest(
            (actual_follows, actual_violates)
        ),
        "canonical_semantic_sha256": _tree_digest(expected_host),
        "canonical_execution_seconds_excluded": elapsed,
        "canonical_output_to_host_seconds_excluded": transfer,
    }


def _repair_lane(replay: CanonicalReplay, lane: Any, available_from: int):
    """Admit one exact Grounded Repair for Stable Card zero."""

    card_id = jnp.asarray(0, dtype=jnp.int8)
    identity = lane.archive.card_identity[card_id]
    archive = replay.admit_grounded_repair(
        lane.archive,
        GroundedRepair(
            generation_id=lane.archive.generation_id,
            available_from_boundary=jnp.asarray(available_from, dtype=jnp.int16),
            card_id=card_id,
            allowed_identity_mask=jnp.left_shift(jnp.uint32(1), identity),
            excluded_identity_mask=jnp.uint32(0),
        ),
    )
    return HGroupLaneState(archive=archive)


def _repair_batch(replay: CanonicalReplay, lanes: Any, available_from: int, count: int):
    """Repair exactly a prefix of an otherwise ordinary homogeneous batch."""

    first = jax.tree.map(lambda leaf: leaf[0], lanes)
    repaired = _stack(
        _repair_lane(replay, first, available_from),
        lanes.archive.generation_id.shape[0],
    )
    selected = jnp.arange(lanes.archive.generation_id.shape[0]) < count

    def choose(repaired_leaf, original_leaf):
        mask = selected.reshape(selected.shape + (1,) * (original_leaf.ndim - 1))
        return jnp.where(mask, repaired_leaf, original_leaf)

    return _sync(jax.tree.map(choose, repaired, lanes))


def _work_evidence(host: Any, batch_size: int) -> dict:
    """Report installed rows separately from physically scheduled DP slots."""

    full = np.asarray(host.used_full_rebuild)
    solved = np.asarray(host.solved_root_count)
    full_lanes = int(np.sum(full))
    return {
        "full_rebuild_lane_count": full_lanes,
        "ordinary_width8_root_slots": batch_size * 5,
        "additional_full_width8_root_slots": full_lanes * 73,
        "total_width8_root_slots": batch_size * 5 + full_lanes * 73,
        "maximum_installed_root_count": int(np.max(solved)),
        "installed_root_counts": solved.tolist(),
        "any_adaptive_fallback": bool(np.any(host.used_adaptive_fallback)),
    }


def _coordinate(kind, boundary, action, executable, canonical, lanes, state, args):
    """Measure, validate, and describe one ordinary or repair coordinate."""

    host_action = np.full((args.batch_size,), action, dtype=np.int8)
    transfer, action_batch, transfer_error = _timed(lambda: jax.device_put(host_action))
    failures = []
    if transfer_error is not None:
        failures.append({"phase": "action_host_to_device", **transfer_error})
        return None, None, failures
    next_state, host, measured, timed_failures = _measure_candidate(
        executable, lanes, action_batch, state, args
    )
    failures.extend(timed_failures)
    row = {
        "kind": kind,
        "boundary": boundary,
        "selected_action_id": int(action),
        "action_host_to_device_seconds_excluded": transfer,
        **measured,
    }
    if host is None:
        return next_state, row, failures
    parity = _output_parity(canonical, lanes, action_batch, host)
    row["protected_output_parity"] = parity
    row["work"] = _work_evidence(host, args.batch_size)
    expected_full = args.repair_lanes if kind == "grounded_repair" else 0
    row["schedule_matches_workload"] = (
        row["work"]["full_rebuild_lane_count"] == expected_full
        and not row["work"]["any_adaptive_fallback"]
    )
    if not parity["matches"]:
        failures.append({"phase": "protected_output_parity", "boundary": boundary})
    if not row["schedule_matches_workload"]:
        failures.append({"phase": "schedule_contract", "boundary": boundary})
    if not measured.get("outputs_stable_across_repetitions", False):
        failures.append({"phase": "repeat_output_stability", "boundary": boundary})
    return next_state, row, failures


def _run_turns(executable, canonical, replay, lanes, state, actions, args):
    """Measure every selected boundary, then advance outside the timed seam."""

    rows = []
    excluded_advances = []
    failures = []
    for boundary, action in enumerate(actions[: args.turns]):
        state, row, coordinate_failures = _coordinate(
            "ordinary", boundary, action, executable, canonical, lanes, state, args
        )
        if row is not None:
            rows.append(row)
        failures.extend(coordinate_failures)
        if failures:
            break
        if boundary == args.repair_at:
            started = time.perf_counter_ns()
            lanes = _repair_batch(
                replay, lanes, args.repair_available_from, args.repair_lanes
            )
            repair_admission = (time.perf_counter_ns() - started) / 1e9
            state, row, coordinate_failures = _coordinate(
                "grounded_repair",
                boundary,
                action,
                executable,
                canonical,
                lanes,
                state,
                args,
            )
            if row is not None:
                row["repair_admission_seconds_excluded"] = repair_admission
                rows.append(row)
            failures.extend(coordinate_failures)
            if failures:
                break
        action_batch = jnp.full((args.batch_size,), action, dtype=jnp.int8)
        started = time.perf_counter_ns()
        lanes = _sync(
            jax.vmap(
                lambda lane, selected: replay.advance(
                    lane, selected_action_id=selected
                )
            )(lanes, action_batch)
        )
        excluded_advances.append((time.perf_counter_ns() - started) / 1e9)
    return rows, excluded_advances, failures


def _rss(kind: int) -> dict:
    """Return an observed process high-water RSS with normalized bytes."""

    raw = int(resource.getrusage(kind).ru_maxrss)
    multiplier = 1 if platform.system() == "Darwin" else 1024
    return {
        "ru_maxrss_raw": raw,
        "source_unit": "bytes" if multiplier == 1 else "KiB",
        "bytes": raw * multiplier,
    }


def _device_memory() -> list[dict]:
    """Capture backend-reported device peaks when available."""

    results = []
    for index, device in enumerate(jax.devices()):
        try:
            stats = device.memory_stats()
        except Exception as error:
            results.append({"device": index, "available": False, "error": str(error)})
            continue
        if not stats:
            results.append({"device": index, "available": False})
            continue
        selected = {
            key: value
            for key, value in stats.items()
            if any(word in key.lower() for word in ("peak", "bytes", "alloc"))
            and isinstance(value, (int, float, str, bool))
        }
        results.append({"device": index, "available": True, "statistics": selected})
    return results


def _git(*arguments: str) -> str | None:
    """Read one repository provenance field without mutating Git state."""

    completed = subprocess.run(
        ["git", *arguments], cwd=_REPO, capture_output=True, text=True, check=False
    )
    return completed.stdout.strip() if completed.returncode == 0 else None


def _provenance_paths() -> tuple[Path, ...]:
    """Enumerate local, transitive prototype, protected, and authority inputs."""

    paths = list(_HERE.glob("*.py")) + [_HERE / "README.md"]
    for directory in (
        _HERE.parent / "chronology-direct",
        _HERE.parent / "frontier-subset-dp",
        _HERE.parent / "integrated-dense-engine",
        _REPO / "src/obl/obl_train/conventions/h_group",
    ):
        paths.extend(directory.rglob("*.py"))
    paths.extend(
        (
            _CORPUS,
            _HERE.parent.parent
            / "experiments/chronology-plan-decomposition/raw-results.json",
            _REPO / "docs/reference/hsm-runtime-complexity-audit.md",
            _REPO
            / (
                "docs/adr/"
                "0024-h-group-supports-three-workflows-through-two-"
                "semantic-operations.md"
            ),
            _REPO / "CONTEXT.md",
            _REPO / "pyproject.toml",
            _REPO / "uv.lock",
        )
    )
    return tuple(sorted({path.resolve() for path in paths if path.exists()}))


def _provenance() -> dict:
    """Freeze commit, dirty snapshot, and every declared source input hash."""

    hashes = {
        str(path.relative_to(_REPO)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in _provenance_paths()
    }
    return {
        "git_commit": _git("rev-parse", "HEAD"),
        "git_dirty_snapshot": _git(
            "status", "--porcelain=v1", "--untracked-files=all"
        ),
        "sha256": hashes,
    }


def _environment() -> dict:
    """Capture the software, hardware, and static semantic profile."""

    names = (
        "JAX_ENABLE_X64",
        "JAX_PLATFORM_NAME",
        "XLA_FLAGS",
        "OMP_NUM_THREADS",
        "TF_NUM_INTRAOP_THREADS",
        "TF_NUM_INTEROP_THREADS",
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


def _parse_args() -> argparse.Namespace:
    """Parse only fixed-shape or workload controls for one worker process."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--corpus", type=Path, default=_CORPUS)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--turns", type=int, default=72)
    parser.add_argument("--warmups", type=int, default=2)
    parser.add_argument("--repetitions", type=int, default=7)
    parser.add_argument("--deadline-seconds", type=float, default=1.0)
    parser.add_argument("--repair-at", type=int, default=-1)
    parser.add_argument("--repair-available-from", type=int, default=0)
    parser.add_argument("--repair-lanes", type=int, default=1)
    parser.add_argument("--mcvp-enabled", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def _validate_args(args: argparse.Namespace, actions: tuple[int, ...]) -> None:
    """Reject nonsensical controls before any lowering or compilation."""

    if args.batch_size < 1 or args.warmups < 0 or args.repetitions < 1:
        raise ValueError("batch, warmups, and repetitions must be nonnegative")
    if args.deadline_seconds <= 0:
        raise ValueError("deadline-seconds must be positive")
    if not 1 <= args.turns <= len(actions):
        raise ValueError("turns must fit the selected corpus game")
    if not 0 <= args.repair_lanes <= args.batch_size:
        raise ValueError("repair-lanes must fit the physical batch")
    if args.repair_at >= args.turns or args.repair_at < -1:
        raise ValueError("repair-at must be -1 or a measured boundary")
    if not 0 <= args.repair_available_from <= 72:
        raise ValueError("repair available-from is outside retained capacity")


def _write(path: Path, payload: dict) -> None:
    """Write one deterministic compact line below the file-size guardrail."""

    path.parent.mkdir(parents=True, exist_ok=True)
    rendered = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    path.write_text(rendered + "\n", encoding="utf-8")


def _global_summary(rows: list[dict], failures: list[dict], args) -> dict:
    """Aggregate raw warm samples without relabeling lane quotients latency."""

    samples = [
        sample
        for row in rows
        for sample in row.get("batch_whole_step_samples_seconds", [])
    ]
    summary = {
        "measured_coordinates": len(rows),
        "expected_coordinates": args.turns + int(args.repair_at >= 0),
        "failure_count": len(failures),
        "all_protected_output_parity": all(
            row.get("protected_output_parity", {}).get("matches", False)
            for row in rows
        ),
        "all_schedule_contracts": all(
            row.get("schedule_matches_workload", False) for row in rows
        ),
        "cross_width_saturation_assessment": (
            "requires separate fresh-process width sweep"
        ),
    }
    if samples:
        summary.update(_sample_summary(samples, args.batch_size, args.deadline_seconds))
    return summary


def _run(args: argparse.Namespace) -> dict:
    """Execute one isolated corpus/profile/width coordinate sweep."""
    provenance_before = _provenance()
    actions = _corpus_actions(args.seed, args.corpus)
    _validate_args(args, actions)
    started = time.perf_counter_ns()
    replay, host_lanes, host_states = _build_host_inputs(args.seed, args.batch_size)
    input_construction = (time.perf_counter_ns() - started) / 1e9
    transfer, device_inputs, transfer_error = _timed(
        lambda: jax.device_put((host_lanes, host_states))
    )
    if transfer_error is not None:
        raise RuntimeError(f"initial host-to-device transfer failed: {transfer_error}")
    lanes, state = device_inputs
    initial_action = jax.device_put(
        np.full((args.batch_size,), actions[0], dtype=np.int8)
    )
    executable, candidate_compile = _candidate_executable(
        lanes, initial_action, state, args.mcvp_enabled
    )
    canonical, canonical_compile = _canonical_executable(
        lanes, initial_action, args.mcvp_enabled
    )
    rows, advances, failures = _run_turns(
        executable, canonical, replay, lanes, state, actions, args
    )
    provenance_after = _provenance()
    if provenance_before != provenance_after:
        failures.append({"phase": "source_provenance_changed"})
    startup = (
        (_MODULE_READY_EPOCH_NS - int(_LAUNCH_EPOCH_NS)) / 1e9
        if _LAUNCH_EPOCH_NS is not None
        else None
    )
    summary = _global_summary(rows, failures, args)
    completed = (
        not failures
        and summary["measured_coordinates"] == summary["expected_coordinates"]
    )
    return {
        "schema_version": 2,
        "status": (
            "MEASURED_DIAGNOSTIC_PENDING_INDEPENDENT_REVIEW"
            if completed
            else "FAILED_DIAGNOSTIC"
        ),
        "candidate": "chronology-retained",
        "funnel_status": "CONCEPTUAL",
        "timed_boundary": (
            "complete retained selected batch evaluation including "
            "cache validation/update"
        ),
        "excluded_from_timed_boundary": [
            "worker startup and imports",
            "corpus/input construction",
            "host-device transfers",
            "lowering and compilation",
            "protected parity execution",
            "Grounded Repair admission",
            "archive advance",
        ],
        "startup_import_seconds_from_launcher": startup,
        "input_construction_seconds": input_construction,
        "initial_host_to_device_seconds": transfer,
        "first_post_compilation_execution_seconds": (
            rows[0].get("first_execution_seconds") if rows else None
        ),
        "candidate_compilation": candidate_compile,
        "protected_parity_compilation": canonical_compile,
        "workload": {
            "corpus": str(args.corpus),
            "seed": args.seed,
            "batch_size": args.batch_size,
            "turns": args.turns,
            "warmups": args.warmups,
            "repetitions": args.repetitions,
            "mcvp_enabled_static_profile": args.mcvp_enabled,
            "repair_at": args.repair_at,
            "repair_available_from": args.repair_available_from,
            "repair_lanes": args.repair_lanes,
        },
        "timeout_contract": {
            "whole_worker_timeout_expected_from_launcher": _LAUNCH_EPOCH_NS is not None,
            "per_call_timeout_implemented": False,
            "timed_timeout_count": 0,
            "deadline_exceedances_are_not_timeouts": True,
        },
        "environment": _environment(),
        "observed_process_peak_rss": _rss(resource.RUSAGE_SELF),
        "observed_child_peak_rss": _rss(resource.RUSAGE_CHILDREN),
        "simultaneous_process_tree_peak_available": False,
        "observed_device_memory": _device_memory(),
        "source_provenance_before": provenance_before,
        "source_provenance_after": provenance_after,
        "source_provenance_unchanged": provenance_before == provenance_after,
        "excluded_archive_advance_samples_seconds": advances,
        "turn_measurements": rows,
        "failures": failures,
        "summary": summary,
    }


def main() -> int:
    """Write compact success or failure evidence for the outer launcher."""

    args = _parse_args()
    try:
        payload = _run(args)
    except Exception as error:  # Always retain worker-side negative evidence.
        payload = {
            "schema_version": 2,
            "status": "FAILED_DIAGNOSTIC",
            "candidate": "chronology-retained",
            "funnel_status": "CONCEPTUAL",
            "failure": {
                "type": type(error).__name__,
                "message": str(error),
                "traceback": traceback.format_exc(),
            },
            "observed_process_peak_rss": _rss(resource.RUSAGE_SELF),
            "observed_device_memory": _device_memory(),
        }
    _write(args.output, payload)
    print(
        json.dumps(
            {
                "output": str(args.output),
                "status": payload["status"],
                "failure_count": len(payload.get("failures", [])),
            },
            sort_keys=True,
        )
    )
    return 0 if payload["status"].startswith("MEASURED") else 1


if __name__ == "__main__":
    raise SystemExit(main())
