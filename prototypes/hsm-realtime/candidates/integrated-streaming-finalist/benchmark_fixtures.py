"""SHA-bound private fixture bundles and coordinate input assembly."""

from __future__ import annotations

import hashlib
import json
import os
import pickle
from pathlib import Path
from typing import Any, Sequence


def file_sha256(path: Path) -> str:
    """Hash one exact fixture or corpus file."""

    return hashlib.sha256(path.read_bytes()).hexdigest()


def _atomic_pickle(path: Path, value: Any) -> None:
    """Flush and atomically publish one new private pickle without overwrite."""

    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with temporary.open("xb") as stream:
            pickle.dump(value, stream, protocol=pickle.HIGHEST_PROTOCOL)
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _preset_path(trusted: Any) -> Path:
    """Resolve the exact packaged Preset Game Corpus consumed by the worker."""

    return (
        Path(trusted.__file__).resolve().parent
        / "data"
        / trusted.PRESET_GAME_CORPUS_RESOURCE
    )


def _selected_evidence(selected: dict[str, dict]) -> dict[str, dict]:
    """Project retained coordinate certificates into durable JSON evidence."""

    result = {}
    for role, row in selected.items():
        prefix = list(row["accepted_prefix"])
        evidence = {
            "coordinate_evidence": row["coordinate_evidence"],
            "authority_certificate": row["authority_certificate"],
            "workload_contract": row["workload_contract"],
            "selected_action_id": int(row["action"]),
            "accepted_prefix": prefix,
            "accepted_prefix_sha256": hashlib.sha256(
                json.dumps(prefix, separators=(",", ":")).encode()
            ).hexdigest(),
        }
        if "repair_certificate" in row:
            evidence["repair_certificate"] = row["repair_certificate"]
        result[role] = evidence
    return result


def write_bundle(
    path: Path,
    profile: str,
    selection: dict[str, list[str]],
    max_corpus: Path,
    modules: dict[str, Any],
    contract: Any,
    common: Any,
    authority_tools: Any,
    envelope_tools: Any,
    sync,
) -> dict[str, Any]:
    """Build all authority and backend coordinates in a disposable process."""

    selected, authority = authority_tools.build_selected(
        profile,
        max_corpus,
        selection["selected_roles"],
        modules,
        contract,
        common,
        sync,
    )
    current = envelope_tools.build_current(
        selected, profile, selection["current_envelopes"], modules, sync
    )
    historical = envelope_tools.build_historical(
        selection["historical_envelopes"], modules, sync
    )
    preset = _preset_path(modules["trusted"])
    payload = {
        "schema_version": contract.SCHEMA_VERSION,
        "candidate": contract.CANDIDATE_ID,
        "profile": profile,
        "fixture_contract": selection,
        "private_pickle_trusted_launcher_only": True,
        "selected": selected,
        "current_envelopes": current,
        "historical_envelopes": historical,
        "authority_evidence": authority,
        "corpora": {
            "preset": {
                "path": str(preset),
                "sha256": file_sha256(preset),
                "consumed": "preset_seed_0" in authority,
                "corpus_id": modules["trusted"].PRESET_GAME_CORPUS_ID,
                "corpus_version": modules["trusted"].PRESET_GAME_CORPUS_VERSION,
            },
            "max": {
                "path": str(max_corpus),
                "sha256": file_sha256(max_corpus),
                "consumed": "max_seed_0" in authority,
            },
        },
    }
    _atomic_pickle(path, modules["jax"].device_get(payload))
    return {
        "fixture_sha256": file_sha256(path),
        "fixture_byte_length": path.stat().st_size,
        "corpora": payload["corpora"],
        "selected_role_count": len(selected),
        "current_envelope_count": len(current),
        "historical_envelope_count": len(historical),
        "authority_game_evidence": authority,
        "selected_role_evidence": _selected_evidence(selected),
    }


def read_bundle(
    path: Path,
    expected_digest: str,
    expected_byte_length: int,
    profile: str,
    selection: dict[str, list[str]],
    contract: Any,
) -> dict:
    """Load the private bundle only after exact digest and identity checks."""

    if path.stat().st_size != expected_byte_length:
        raise ValueError("fixture byte length changed before private load")
    actual = file_sha256(path)
    if actual != expected_digest:
        raise ValueError(
            f"fixture digest changed: expected {expected_digest}, got {actual}"
        )
    with path.open("rb") as stream:
        payload = pickle.load(stream)
    expected = (contract.SCHEMA_VERSION, contract.CANDIDATE_ID, profile, True)
    observed = (
        payload.get("schema_version"),
        payload.get("candidate"),
        payload.get("profile"),
        payload.get("private_pickle_trusted_launcher_only"),
    )
    if observed != expected:
        raise ValueError("fixture schema/candidate/profile/trust identity changed")
    if payload.get("fixture_contract") != selection:
        raise ValueError("fixture coordinate contract changed")
    return payload


def stack_host(values: Sequence[Any], jax: Any, np: Any) -> Any:
    """Stack equal host pytrees without allocating backend buffers."""

    return jax.tree.map(lambda *leaves: np.stack(leaves), *values)


def _observed_role(role: str, row: dict[str, Any]) -> dict[str, Any]:
    """Recompute role work facts from the retained typed result."""

    value = row["expected_scalar_result"]
    repair = row.get("repair_certificate", {})
    return {
        "corpus_kind": "max" if role == "b71" else "preset",
        "seed": 0,
        "boundary": int(row["coordinate_evidence"]["boundary"]),
        "historical_pass_count": int(value.historical_pass_count),
        "used_full_rebuild": bool(value.used_full_rebuild),
        "solved_root_count": int(value.solved_root_count),
        "current_work": {
            "rectangle_count": int(value.current_rectangle_count),
            "scan_cost": int(value.current_scan_cost),
            "backend_id": int(value.current_backend_id),
        },
        "repair_available_from_boundary": repair.get("available_from_boundary"),
    }


def _role_validations(roles, coordinate, contract):
    """Revalidate every literal role contract and exact batch scatter order."""

    names = list(coordinate["lane_roles"])
    validations = []
    for name, row in zip(names, roles, strict=True):
        if row.get("role") != name:
            raise ValueError("selected role identity changed in private fixture")
        validation = contract.validate_role_observation(
            name, _observed_role(name, row)
        )
        stored = row.get("workload_contract")
        if not validation["matches"] or stored != validation:
            raise ValueError(f"selected role workload changed for {name}")
        validations.append(validation)
    scatter = coordinate.get("scatter_contract")
    scatter_exact = coordinate["interface"] != "batch" or (
        isinstance(scatter, dict)
        and scatter.get("expected_lane_roles") == names
    )
    if not scatter_exact:
        raise ValueError("batch scatter contract does not match lane order")
    return validations, scatter_exact


def _selected_input(bundle, coordinate, modules):
    """Build scalar or serial-batch selected inputs and exact metadata."""

    roles = [bundle["selected"][name] for name in coordinate["lane_roles"]]
    validations, scatter_exact = _role_validations(
        roles, coordinate, modules["contract"]
    )
    lanes = [row["lane"] for row in roles]
    actions = [row["action"] for row in roles]
    states = [row["incoming_state"] for row in roles]
    if coordinate["interface"] == "scalar":
        inputs = (lanes[0], actions[0], states[0])
    else:
        batch, jax, np = modules["batch"], modules["jax"], modules["np"]
        carry = batch.BatchSelectedCarry(
            stack_host(lanes, jax, np), stack_host(states, jax, np)
        )
        inputs = (
            carry,
            np.stack(actions),
            np.ones((coordinate["width"],), dtype=np.bool_),
        )
    metadata = {
        "lane_roles": coordinate["lane_roles"],
        "expected_role_contracts": [row["expected"] for row in validations],
        "observed_role_facts": [row["observed"] for row in validations],
        "per_lane_role_validation": validations,
        "workload_validation": {
            "matches": all(row["matches"] for row in validations)
            and scatter_exact,
            "lane_count": len(validations),
            "exact_scatter_order": scatter_exact,
            "expected_facts_are_literal_not_candidate_generated": True,
        },
        "scatter_contract": coordinate.get("scatter_contract"),
        "boundaries": [row["coordinate_evidence"]["boundary"] for row in roles],
        "historical_pass_counts": [
            row["coordinate_evidence"]["historical_pass_count"] for row in roles
        ],
        "solved_root_counts": [
            row["coordinate_evidence"]["solved_root_count"] for row in roles
        ],
        "used_full_rebuild": [
            bool(row["expected_scalar_result"].used_full_rebuild) for row in roles
        ],
        "current_rectangle_counts": [
            row["coordinate_evidence"]["current_rectangle_count"] for row in roles
        ],
        "current_scan_costs": [
            row["coordinate_evidence"]["current_scan_cost"] for row in roles
        ],
        "current_backend_ids": [
            row["coordinate_evidence"]["current_backend_id"] for row in roles
        ],
        "all_execution_active": True,
        "fixture_built_in_disposable_authority_worker": True,
        "timing_worker_compiled_no_fixture_candidate": True,
    }
    return inputs, metadata, roles


def coordinate_input(bundle, coordinate, modules):
    """Return host inputs, workload metadata, and typed expected values."""

    interface, name = coordinate["interface"], coordinate["scenario"]
    if interface in ("scalar", "batch"):
        return _selected_input(bundle, coordinate, modules)
    if interface == "current_envelope":
        row = bundle["current_envelopes"][name]
        inputs = (
            row["plan"],
            row["context"],
            row["frame_id"],
            row["action"],
            row["plan_complete"],
        )
        return inputs, row["workload"], row
    if interface == "historical_envelope":
        row = bundle["historical_envelopes"][name]
        return (row["history"],), row["workload"], row
    raise ValueError(f"unsupported coordinate interface {interface}")


def bundle_summary(bundle: dict[str, Any]) -> dict[str, Any]:
    """Return compact corpus and role facts without duplicating typed fixtures."""

    games = bundle["authority_evidence"]
    return {
        "profile": bundle["profile"],
        "corpora": bundle["corpora"],
        "selected_roles": sorted(bundle["selected"]),
        "current_envelopes": sorted(bundle["current_envelopes"]),
        "historical_envelopes": sorted(bundle["historical_envelopes"]),
        "authority_games": {
            name: {
                "kind": value["kind"],
                "seed": value["seed"],
                "action_count": value["action_count"],
                "actions_sha256": value["actions_sha256"],
                "final": value["final"],
                "accepted_transition_count": len(value["accepted_transitions"]),
            }
            for name, value in games.items()
        },
    }


def coordinate_digest(coordinate: dict[str, Any]) -> str:
    """Hash one JSON-safe coordinate identity for supervisor binding."""

    encoded = json.dumps(coordinate, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()
