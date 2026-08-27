"""Private fresh-process worker for the parallel-v2 tiny triage.

PROTOTYPE QUESTION: do authentic MCVP-off B0 calls at G1/N1 and G10/N16
produce an early component-latency signal worth investigating?  This worker
does not compare semantic authorities and cannot establish qualification.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import resource
import sys
import time
from typing import Any

import parallel_v2_tiny_triage_contract as contract


_RESULT_FIELDS = (
    "follows",
    "violates",
    "valid_input",
    "failure_bits",
    "execution_active",
    "request_action_valid",
    "semantic_scheduled",
    "downstream_slot_count",
    "protocol_valid",
    "chronology_exact",
    "direct_context_valid",
    "accepted_complete",
    "historical_valid",
    "historical_complete",
    "current_complete",
    "compact_complete",
    "plan_complete",
    "final_complete",
    "used_full_rebuild",
    "solved_root_count",
    "historical_pass_count",
    "current_rectangle_count",
    "current_scan_cost",
    "current_backend_id",
    "schedule_config",
    "schedule_counts",
)
_ACTIVE_TRUE_FIELDS = (
    "valid_input",
    "execution_active",
    "request_action_valid",
    "semantic_scheduled",
    "protocol_valid",
    "chronology_exact",
    "direct_context_valid",
    "accepted_complete",
    "historical_valid",
    "historical_complete",
    "current_complete",
    "compact_complete",
    "plan_complete",
    "final_complete",
)


def _parse_arguments(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the private immutable worker protocol."""

    parser = argparse.ArgumentParser(
        description="private tiny-triage worker", allow_abbrev=False
    )
    parser.add_argument(
        "--coordinate",
        required=True,
        choices=[row["coordinate_id"] for row in contract.COORDINATES],
    )
    parser.add_argument("--result", required=True, type=Path)
    parser.add_argument("--progress", required=True, type=Path)
    parser.add_argument("--source-manifest-sha256", required=True)
    return parser.parse_args(argv)


def _open_progress(path: Path) -> int:
    """Create the private append-only phase transcript without overwrite."""

    if not path.is_absolute() or path.exists() or path.is_symlink():
        raise ValueError("progress path must be absolute and new")
    return os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_APPEND, 0o600)


def _append_progress(descriptor: int, started_ns: int, sequence: int, phase: str) -> None:
    """Append and flush one canonical phase record outside measured brackets."""

    expected = contract.PROGRESS_PHASES[sequence]
    if phase != expected:
        raise ValueError(f"phase {phase} is not expected phase {expected}")
    row = {
        "sequence": sequence,
        "phase": phase,
        "elapsed_ns": time.perf_counter_ns() - started_ns,
    }
    payload = contract.canonical_bytes(row) + b"\n"
    offset = 0
    while offset < len(payload):
        offset += os.write(descriptor, payload[offset:])
    os.fsync(descriptor)


def _read_progress(path: Path) -> list[dict[str, Any]]:
    """Read the worker-owned phase transcript after closing its descriptor."""

    if not path.exists():
        return []
    rows = []
    for line in path.read_bytes().splitlines():
        rows.append(json.loads(line))
    return rows


def _sync_tree(jax: Any, value: Any) -> Any:
    """Synchronize every result leaf before ending a latency bracket."""

    leaves = jax.tree.leaves(value)
    if not leaves:
        raise ValueError("candidate returned an empty result tree")
    for leaf in leaves:
        jax.block_until_ready(leaf)
    return value


def _tree_digest(jax: Any, np: Any, value: Any) -> str:
    """Digest tree structure, exact host shape/dtype, and every result byte."""

    leaves, definition = jax.tree.flatten(jax.device_get(value))
    digest = hashlib.sha256()
    digest.update(str(definition).encode("utf-8"))
    for index, leaf in enumerate(leaves):
        array = np.asarray(leaf)
        header = contract.canonical_bytes(
            {"index": index, "dtype": str(array.dtype), "shape": list(array.shape)}
        )
        digest.update(len(header).to_bytes(8, "big"))
        digest.update(header)
        digest.update(array.tobytes(order="C"))
    return digest.hexdigest()


def _stack(jax: Any, jnp: Any, values: list[Any]) -> Any:
    """Stack equal authentic lanes over the candidate outer axis."""

    return jax.tree.map(lambda *leaves: jnp.stack(leaves), *values)


def _authority_certificate(
    jax: Any,
    jnp: Any,
    np: Any,
    environment: Any,
    authority: Any,
    lane: Any,
    action: int,
    game: Any,
    acting_legal_actions: Any,
    validate_transition: Any,
) -> dict[str, Any]:
    """Prove that one raw five-player authority owns its preset B0 action."""

    selected = jnp.asarray(action, dtype=jnp.int32)
    validation = _sync_tree(
        jax, validate_transition(environment, authority, lane, selected)
    )
    actor, mask = acting_legal_actions(environment, authority)
    _sync_tree(jax, (actor, mask))
    raw_mask = np.asarray(jax.device_get(mask), dtype=bool)
    flags = {
        "physical_actor_valid": bool(validation.physical_actor_valid),
        "roster_mapping_valid": bool(validation.roster_mapping_valid),
        "action_in_range": bool(validation.action_in_range),
        "authority_action_legal": bool(validation.authority_action_legal),
        "chronology_valid": bool(validation.chronology_valid),
    }
    required = (
        all(flags.values())
        and int(validation.pre_transition_count) == 0
        and int(lane.archive.transition_count) == 0
        and raw_mask.shape == (49,)
        and bool(raw_mask[action])
        and not bool(raw_mask[48])
        and int(actor) == int(validation.acting_roster_player)
    )
    if not required:
        raise ValueError(f"raw authority rejected preset action for seed {game.game_seed}")
    raw_list = raw_mask.astype(int).tolist()
    return {
        "case_id": game.case_id,
        "game_index": game.game_index,
        "game_seed": game.game_seed,
        "boundary": 0,
        "selected_action_id": action,
        "acting_roster_player": int(actor),
        "raw_authority_legal_ids": np.flatnonzero(raw_mask[:48]).astype(int).tolist(),
        "raw_authority_mask_sha256": contract.canonical_sha256(raw_list),
        "raw_authority_noop_48_false": not bool(raw_mask[48]),
        "validation": flags,
        "prevalidation_passed": True,
    }


def _authentic_fixture(coordinate: dict[str, Any]) -> dict[str, Any]:
    """Build fixed authentic B0 lanes and inactive structural padding."""

    import jax
    import jax.numpy as jnp
    import numpy as np

    from llm_hanabi.game_seed import key_from_game_seed
    from obl.obl_train.conventions.h_group.profiler.preset import (
        acting_legal_actions,
    )
    from obl.obl_train.conventions.h_group.profiler.transition import (
        validate_transition,
    )
    from obl.obl_train.conventions.h_group.profiler.trusted_preset_games import (
        load_trusted_preset_games,
    )
    from obl.obl_train.conventions.h_group.replay import CanonicalReplay

    with contextlib.redirect_stdout(io.StringIO()):
        import jaxmarl
    import parallel_batch_v2 as parallel

    games = load_trusted_preset_games(coordinate["logical_games"])
    lanes, actions, certificates = [], [], []
    for expected_seed, game in zip(coordinate["game_seeds"], games, strict=True):
        if game.game_index != expected_seed or game.game_seed != expected_seed:
            raise ValueError("preset game identity differs from fixed coordinate")
        action = int(game.canonical_action_ids[0])
        if action != contract.B0_ACTIONS[expected_seed]:
            raise ValueError("preset B0 action differs from fixed contract")
        environment = jaxmarl.make("hanabi", num_agents=5)
        key = key_from_game_seed(game.game_seed)
        _, authority = environment.reset(key)
        replay = CanonicalReplay()
        lane = replay.initialize_from_authority(
            generation_id=replay.generation_id(key), authority_state=authority
        )
        certificate = _authority_certificate(
            jax,
            jnp,
            np,
            environment,
            authority,
            lane,
            action,
            game,
            acting_legal_actions,
            validate_transition,
        )
        lanes.append(lane)
        actions.append(action)
        certificates.append(certificate)
    width = coordinate["outer_width"]
    padding = width - len(lanes)
    padded_lanes = lanes + [lanes[0]] * padding
    padded_actions = actions + [actions[0]] * padding
    active = jnp.asarray([True] * len(lanes) + [False] * padding, dtype=jnp.bool_)
    stacked_lanes = _stack(jax, jnp, padded_lanes)
    carry = parallel.initialize_batch_carry(stacked_lanes)
    selected = jnp.asarray(padded_actions, dtype=jnp.int8)
    input_digest = _tree_digest(jax, np, (carry, selected, active))
    evidence = {
        "kind": "authentic_raw_authority_b0",
        "boundary": 0,
        "logical_games": coordinate["logical_games"],
        "outer_width": width,
        "active_mask": [True] * len(lanes) + [False] * padding,
        "authority_certificates": certificates,
        "input_digest_sha256": input_digest,
        "every_action_raw_authority_legal": True,
    }
    return {
        "jax": jax,
        "jnp": jnp,
        "np": np,
        "parallel": parallel,
        "carry": carry,
        "actions": selected,
        "active": active,
        "evidence": evidence,
    }


def _host_array(jax: Any, np: Any, value: Any) -> Any:
    """Move one synchronized result field to a NumPy array."""

    return np.asarray(jax.device_get(value))


def _assert_candidate_self_consistency(fixture: dict[str, Any], result: Any) -> None:
    """Check candidate validity/completeness without claiming semantic parity."""

    jax, np = fixture["jax"], fixture["np"]
    active = _host_array(jax, np, fixture["active"]).astype(bool)
    for name in _ACTIVE_TRUE_FIELDS:
        observed = _host_array(jax, np, getattr(result, name)).astype(bool)
        if not np.array_equal(observed, active):
            raise ValueError(f"candidate self-consistency failed for {name}")
    failure_bits = _host_array(jax, np, result.failure_bits)
    if np.any(failure_bits != 0):
        raise ValueError("candidate reported failure bits at authentic B0")
    incoming = jax.tree.leaves(jax.device_get(fixture["carry"].retained))
    outgoing = jax.tree.leaves(jax.device_get(result.next_carry.retained))
    if len(incoming) != len(outgoing):
        raise ValueError("candidate retained-state structure changed")
    for old, new in zip(incoming, outgoing, strict=True):
        if not np.array_equal(np.asarray(old)[~active], np.asarray(new)[~active]):
            raise ValueError("inactive retained state changed")
    lanes_before = _tree_digest(jax, np, fixture["carry"].lanes)
    lanes_after = _tree_digest(jax, np, result.next_carry.lanes)
    if lanes_before != lanes_after:
        raise ValueError("candidate changed archive inputs during classification")


def _output_tree(result: Any) -> dict[str, Any]:
    """Select deterministic component outputs while excluding next retained state."""

    return {name: getattr(result, name) for name in _RESULT_FIELDS}


def _capture_call(fixture: dict[str, Any], result: Any) -> dict[str, str]:
    """Validate and digest one synchronized candidate call outside timing."""

    jax, np = fixture["jax"], fixture["np"]
    _assert_candidate_self_consistency(fixture, result)
    output_digest = _tree_digest(jax, np, _output_tree(result))
    state_digest = _tree_digest(jax, np, result.next_carry.retained)
    projection_digest = contract.canonical_sha256(
        {
            "compact_output": _compact_output(fixture, result),
            "schedule_config": _named_scalars(jax, result.schedule_config),
            "route_counts": _named_scalars(jax, result.schedule_counts),
        }
    )
    combined = contract.canonical_sha256(
        {
            "output_digest_sha256": output_digest,
            "state_digest_sha256": state_digest,
            "projection_digest_sha256": projection_digest,
        }
    )
    return {
        "output": output_digest,
        "state": state_digest,
        "projection": projection_digest,
        "combined": combined,
    }


def _timed_call(fixture: dict[str, Any], compiled: Any) -> tuple[Any, int]:
    """Time only invoke-through-synchronization for every returned result leaf."""

    started = time.perf_counter_ns()
    result = compiled(fixture["carry"], fixture["actions"], fixture["active"])
    _sync_tree(fixture["jax"], result)
    return result, time.perf_counter_ns() - started


def _named_scalars(jax: Any, value: Any) -> dict[str, int]:
    """Convert one named tuple of scalar schedule evidence to exact integers."""

    rows = {}
    for name, leaf in value._asdict().items():
        host = jax.device_get(leaf)
        rows[name] = int(host)
    return rows


def _compact_output(fixture: dict[str, Any], result: Any) -> dict[str, Any]:
    """Project classification and route identity without retaining large trees."""

    jax, np = fixture["jax"], fixture["np"]
    logical = fixture["evidence"]["logical_games"]
    lane_fields = (
        "follows",
        "violates",
        "valid_input",
        "failure_bits",
        "used_full_rebuild",
        "solved_root_count",
        "historical_pass_count",
        "current_rectangle_count",
        "current_scan_cost",
        "current_backend_id",
    )
    output = {}
    for name in lane_fields:
        values = _host_array(jax, np, getattr(result, name))[:logical]
        output[name] = values.tolist()
    output["candidate_self_consistency_passed"] = True
    output["semantic_parity_checked"] = False
    return output


def _consistency(captures: list[dict[str, str]]) -> dict[str, Any]:
    """Reduce exactly four per-call output/state digest triples."""

    if len(captures) != 4:
        raise ValueError("the fixed call sequence requires exactly four captures")
    outputs = [row["output"] for row in captures]
    states = [row["state"] for row in captures]
    projections = [row["projection"] for row in captures]
    combined = [row["combined"] for row in captures]
    groups = (outputs, states, projections, combined)
    if any(len(set(values)) != 1 for values in groups):
        raise ValueError("candidate output or retained state changed across calls")
    return {
        "call_output_digests": outputs,
        "call_state_digests": states,
        "call_projection_digests": projections,
        "call_combined_digests": combined,
        "output_digest_sha256": outputs[0],
        "state_digest_sha256": states[0],
        "projection_digest_sha256": projections[0],
        "combined_digest_sha256": combined[0],
        "all_four_calls_identical": True,
    }


def _resource_fact() -> dict[str, Any]:
    """Label unsynchronized process-lifetime ru_maxrss without peak claims."""

    raw = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        units = "bytes_on_darwin"
    elif sys.platform.startswith("linux"):
        units = "kibibytes_on_linux"
    else:
        units = "platform_defined_ru_maxrss_units"
    return {
        "ru_maxrss_raw": int(raw),
        "ru_maxrss_units": units,
        "scope": "whole_worker_process_lifetime",
        "latency_rss_polling_performed": False,
        "not_synchronized_candidate_memory_peak_evidence": True,
    }


def _run_coordinate(
    coordinate: dict[str, Any],
    manifest_sha256: str,
    progress_fd: int,
    progress_path: Path,
    started_ns: int,
) -> dict[str, Any]:
    """Run one immutable coordinate through compile plus four synchronized calls."""

    observed = contract.require_exact_pins()
    manifest = contract.source_manifest()
    if manifest["manifest_sha256"] != manifest_sha256:
        raise ValueError("worker source manifest differs from launcher")
    _append_progress(progress_fd, started_ns, 1, "pins_verified")
    fixture = _authentic_fixture(coordinate)
    _append_progress(progress_fd, started_ns, 2, "fixture_ready")
    parallel = fixture["parallel"]
    program = parallel.make_parallel_batch_program(
        outer_width=coordinate["outer_width"], mcvp_enabled=False
    )
    lower_started = time.perf_counter_ns()
    lowered = program.lower(fixture["carry"], fixture["actions"], fixture["active"])
    lower_wall_ns = time.perf_counter_ns() - lower_started
    _append_progress(progress_fd, started_ns, 3, "lower_complete")
    compile_started = time.perf_counter_ns()
    compiled = lowered.compile()
    compile_wall_ns = time.perf_counter_ns() - compile_started
    _append_progress(progress_fd, started_ns, 4, "compile_complete")
    captures, durations = [], []
    for index, _ in enumerate(contract.CALL_SEQUENCE):
        result, duration = _timed_call(fixture, compiled)
        durations.append(duration)
        progress_phase = contract.PROGRESS_PHASES[index + 5]
        _append_progress(progress_fd, started_ns, index + 5, progress_phase)
        captures.append(_capture_call(fixture, result))
    timing = {
        "lower_wall_ns": lower_wall_ns,
        "compile_wall_ns": compile_wall_ns,
        "first_postcompile_ns": durations[0],
        "discarded_synchronized_warmup_ns": durations[1],
        "measured_sample_ns": durations[2:],
        "measured_max_ns": max(durations[2:]),
        "deadline_ns": contract.DEADLINE_NS,
        "deadline_missed": max(durations[2:]) > contract.DEADLINE_NS,
    }
    final_result = result
    payload = {
        "coordinate": coordinate,
        "status": "COMPLETE",
        "provenance": {
            "source_manifest_sha256": manifest_sha256,
            "pins": observed,
            "runtime": contract.runtime_facts(),
        },
        "fixture": fixture["evidence"],
        "timing": timing,
        "consistency": _consistency(captures),
        "compact_output": _compact_output(fixture, final_result),
        "schedule_config": _named_scalars(
            fixture["jax"], final_result.schedule_config
        ),
        "route_counts": _named_scalars(
            fixture["jax"], final_result.schedule_counts
        ),
        "process_lifetime_resource_fact": _resource_fact(),
        "claims": dict(contract.CLAIMS),
    }
    _append_progress(progress_fd, started_ns, 9, "worker_complete")
    rows = _read_progress(progress_path)
    payload["progress"] = rows
    payload["progress_sha256"] = contract.canonical_sha256(rows)
    return payload


def _failure_payload(
    coordinate: dict[str, Any], error: BaseException, progress_path: Path
) -> dict[str, Any]:
    """Capture worker-local failure evidence for supervisor normalization."""

    rows = _read_progress(progress_path)
    return {
        "coordinate_id": coordinate["coordinate_id"],
        "status": "FAILED",
        "failure_kind": type(error).__name__,
        "failure_message": str(error),
        "progress": rows,
        "progress_sha256": contract.canonical_sha256(rows),
    }


def main(argv: list[str] | None = None) -> int:
    """Execute one private coordinate and publish atomic worker evidence."""

    arguments = _parse_arguments(argv)
    coordinate = contract.coordinate(arguments.coordinate)
    result_path = contract.validate_new_output_path(arguments.result)
    progress_fd = -1
    started_ns = time.perf_counter_ns()
    try:
        progress_fd = _open_progress(arguments.progress)
        _append_progress(progress_fd, started_ns, 0, "worker_started")
        result = _run_coordinate(
            coordinate,
            arguments.source_manifest_sha256,
            progress_fd,
            arguments.progress,
            started_ns,
        )
        os.close(progress_fd)
        progress_fd = -1
        contract.atomic_publish_json(result_path, result)
        return 0
    except BaseException as error:
        if progress_fd >= 0:
            os.close(progress_fd)
        try:
            contract.atomic_publish_json(
                result_path, _failure_payload(coordinate, error, arguments.progress)
            )
        except BaseException:
            pass
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
