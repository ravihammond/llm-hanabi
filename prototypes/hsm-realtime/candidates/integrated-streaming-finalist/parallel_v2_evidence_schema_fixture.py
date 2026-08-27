"""Import-light deep validation for authority-owned fixture evidence."""

from __future__ import annotations

import hashlib
from typing import Any

import parallel_v2_evidence_contract as contract
import parallel_v2_evidence_schema_common as common
import parallel_v2_evidence_statistics as statistics


CERTIFICATE_KEYS = {
    "boundary",
    "action_id",
    "actor",
    "raw_legal_count",
    "raw_authority_mask_0_48_sha256",
    "raw_authority_legal_ids_numeric_order",
    "raw_authority_noop_48_false",
    "prevalidation_passed",
}
TURN_KEYS = {
    "rollout_position",
    "active_count",
    "active_lane_ids",
    "active_mask",
    "selected_action_ids",
    "coordinates",
    "lane_leaf_count",
    "state_leaf_count",
    "prefix",
}


def _integer(value: Any, *, positive: bool = False) -> bool:
    """Recognize an exact JSON integer and reject Booleans."""

    return common.exact_integer(value, positive=positive)


def _sha(value: Any) -> bool:
    """Recognize one lowercase SHA-256 digest."""

    return common.sha256_digest(value)


def _exact(value: Any, keys: set[str], errors: list[str], path: str) -> dict:
    """Require an exact mapping without normalizing malformed values."""

    if not isinstance(value, dict) or set(value) != keys:
        errors.append(f"{path}.exact_mapping")
        return value if isinstance(value, dict) else {}
    return value


def _certificate(value: Any, errors: list[str], path: str) -> str | None:
    """Reconstruct one complete raw authority mask and validate its types."""

    row = _exact(value, CERTIFICATE_KEYS, errors, path)
    ids = row.get("raw_authority_legal_ids_numeric_order")
    valid_ids = (
        isinstance(ids, list)
        and bool(ids)
        and all(_integer(item) and 0 <= item < 48 for item in ids)
        and common.json_exact(ids, sorted(set(ids)))
    )
    boundary = row.get("boundary")
    action = row.get("action_id")
    actor = row.get("actor")
    mask = [int(index in ids) for index in range(48)] + [0] if valid_ids else []
    valid = (
        _integer(boundary)
        and 0 <= boundary <= 71
        and _integer(action)
        and 0 <= action < 48
        and _integer(actor)
        and 0 <= actor < 5
        and valid_ids
        and _integer(row.get("raw_legal_count"), positive=True)
        and row.get("raw_legal_count") == len(ids)
        and action in ids
        and row.get("raw_authority_noop_48_false") is True
        and row.get("prevalidation_passed") is True
        and row.get("raw_authority_mask_0_48_sha256")
        == contract.canonical_sha256(mask)
    )
    if not valid:
        errors.append(f"{path}.authority_mask")
        return None
    return contract.canonical_sha256(row)


def _expected_coordinate(case: dict, lane: int, position: int) -> dict[str, Any]:
    """Derive immutable corpus identity for one active fixed lane."""

    if case["corpus"] == "repair":
        return {
            "corpus": "preset",
            "seed": 0,
            "boundary": 51,
            "repair_role": case["repair_roles"][lane],
            "lane_index": lane,
        }
    boundary = case["boundaries"][lane] if case["kind"] == "snapshot" else position
    return {
        "corpus": case["corpus"],
        "seed": case["seeds"][lane],
        "boundary": boundary,
        "lane_index": lane,
    }


def _coordinate(
    value: Any,
    case: dict,
    lane: int,
    position: int,
    action: int,
    certificates: set[str],
    errors: list[str],
    path: str,
) -> None:
    """Bind one turn coordinate to its certificate and immutable case lane."""

    expected = _expected_coordinate(case, lane, position)
    keys = set(expected) | {"authority_certificate"}
    row = _exact(value, keys, errors, path)
    certificate = row.get("authority_certificate")
    digest = _certificate(certificate, errors, f"{path}.certificate")
    observed = {name: row.get(name) for name in expected}
    valid = (
        common.json_exact(observed, expected)
        and digest in certificates
        and isinstance(certificate, dict)
        and certificate.get("boundary") == expected["boundary"]
        and certificate.get("action_id") == action
    )
    if not valid:
        errors.append(f"{path}.case_binding")


def _turn(
    value: Any,
    case: dict,
    case_index: int,
    position: int,
    width: int,
    certificates: set[str],
    errors: list[str],
) -> set[str]:
    """Validate exact activity, actions, coordinates, and numeric-array keys."""

    path = f"fixture.manifest.case.{case_index}.turn.{position}"
    row = _exact(value, TURN_KEYS, errors, path)
    active_ids = statistics.active_lane_ids(case, position)
    mask = [index in active_ids for index in range(width)]
    actions = row.get("selected_action_ids")
    coordinates = row.get("coordinates")
    valid = (
        _integer(row.get("rollout_position"))
        and row.get("rollout_position") == position
        and _integer(row.get("active_count"), positive=True)
        and row.get("active_count") == len(active_ids)
        and common.json_exact(row.get("active_lane_ids"), active_ids)
        and common.json_exact(row.get("active_mask"), mask)
        and isinstance(actions, list)
        and len(actions) == width
        and all(_integer(action) and 0 <= action < 48 for action in actions)
        and isinstance(coordinates, list)
        and len(coordinates) == len(active_ids)
        and _integer(row.get("lane_leaf_count"), positive=True)
        and _integer(row.get("state_leaf_count"))
        and row.get("state_leaf_count") >= 0
        and row.get("prefix") == f"c{case_index}.t{position}"
    )
    if case["kind"] == "snapshot":
        valid = valid and row.get("state_leaf_count") > 0
    else:
        valid = valid and row.get("state_leaf_count") == 0
    if valid:
        representative = actions[active_ids[0]]
        valid = all(mask[index] or actions[index] == representative for index in range(width))
    if not valid:
        errors.append(f"{path}.turn_contract")
        return set()
    for coordinate_index, lane in enumerate(active_ids):
        _coordinate(
            coordinates[coordinate_index],
            case,
            lane,
            position,
            actions[lane],
            certificates,
            errors,
            f"{path}.coordinate.{coordinate_index}",
        )
    prefix = row["prefix"]
    names = {f"{prefix}.lanes.{index}" for index in range(row["lane_leaf_count"])}
    names.update(
        f"{prefix}.states.{index}" for index in range(row["state_leaf_count"])
    )
    return names | {f"{prefix}.actions", f"{prefix}.active"}


def _array_contract(value: Any, expected: set[str], width: int, errors: list[str]) -> None:
    """Validate every numeric leaf projection and exact manifest key closure."""

    if not isinstance(value, dict) or set(value) != expected:
        errors.append("fixture.manifest.array_contract.keys")
        return
    for name, item in value.items():
        row = _exact(
            item,
            {"dtype", "shape", "sha256"},
            errors,
            f"fixture.manifest.array_contract.{name}",
        )
        shape = row.get("shape")
        valid = (
            isinstance(row.get("dtype"), str)
            and isinstance(shape, list)
            and bool(shape)
            and all(_integer(dimension) and dimension >= 0 for dimension in shape)
            and shape[0] == width
            and _sha(row.get("sha256"))
        )
        if name.endswith(".actions"):
            valid = valid and row.get("dtype") == "int8" and common.json_exact(
                shape, [width]
            )
        if name.endswith(".active"):
            valid = valid and row.get("dtype") == "bool" and common.json_exact(
                shape, [width]
            )
        if not valid:
            errors.append(f"fixture.manifest.array_contract.{name}.value")


def _trace_summaries(value: Any, case_rows: list, errors: list[str]) -> None:
    """Validate the exact unique corpus/seed trace summary set."""

    needed = {
        ("preset", 0) if case["corpus"] == "repair" else (case["corpus"], seed)
        for case in case_rows
        for seed in (case["seeds"] or [0])
    }
    if not isinstance(value, list) or len(value) != len(needed):
        errors.append("fixture.manifest.authority_traces.count")
        return
    observed = set()
    keys = {
        "corpus",
        "seed",
        "action_count",
        "actions_sha256",
        "every_prevalidation_passed",
        "terminal_selected_action_was_active",
        "terminal_acceptance_passed",
    }
    for index, item in enumerate(value):
        row = _exact(item, keys, errors, f"fixture.trace.{index}")
        typed_identity = isinstance(row.get("corpus"), str) and _integer(
            row.get("seed")
        )
        key = (row.get("corpus"), row.get("seed")) if typed_identity else (None, None)
        expected_count = (
            contract.PRESET_LENGTHS[row["seed"]]
            if key in needed and row.get("corpus") == "preset"
            else 72
        )
        valid = (
            typed_identity
            and key in needed
            and _integer(row.get("action_count"), positive=True)
            and row.get("action_count") == expected_count
            and _sha(row.get("actions_sha256"))
            and row.get("every_prevalidation_passed") is True
            and row.get("terminal_selected_action_was_active") is True
            and row.get("terminal_acceptance_passed") is True
        )
        if not valid:
            errors.append(f"fixture.trace.{index}.contract")
        observed.add(key)
    if observed != needed:
        errors.append("fixture.manifest.authority_traces.identity")


def _manifest(value: Any, worker_plan: dict, errors: list[str]) -> None:
    """Validate the embedded complete case/turn/array authority manifest."""

    keys = {
        "schema_version", "candidate", "campaign", "worker_plan", "cases",
        "selected_call_coordinate_count", "authority_traces", "array_contract",
        "dynamic_module_objects_serialized", "numeric_npz_allow_pickle_required",
        "active_masks_owned_by_authority_corpus", "authority_certificate_table",
        "authority_certificate_table_sha256",
    }
    row = _exact(value, keys, errors, "fixture.manifest")
    case_rows = worker_plan["cases"]
    cases = row.get("cases")
    valid_header = (
        _integer(row.get("schema_version"))
        and row.get("schema_version") == contract.SCHEMA_VERSION
        and row.get("candidate") == contract.CANDIDATE_ID
        and row.get("campaign") == worker_plan["campaign"]
        and common.json_exact(row.get("worker_plan"), worker_plan)
        and isinstance(cases, list)
        and len(cases) == len(case_rows)
        and _integer(row.get("selected_call_coordinate_count"), positive=True)
        and row.get("selected_call_coordinate_count")
        == worker_plan["selected_call_coordinate_count"]
        and row.get("dynamic_module_objects_serialized") is False
        and row.get("numeric_npz_allow_pickle_required") is False
        and row.get("active_masks_owned_by_authority_corpus") is True
    )
    if not valid_header:
        errors.append("fixture.manifest.header")
        return
    table = row.get("authority_certificate_table")
    if not isinstance(table, list) or not table:
        errors.append("fixture.manifest.certificate_table.sequence")
        return
    certificate_digests = set()
    for index, certificate in enumerate(table):
        digest = _certificate(certificate, errors, f"fixture.certificate.{index}")
        if digest is not None:
            certificate_digests.add(digest)
    if (
        len(certificate_digests) != len(table)
        or not common.json_exact(
            [contract.canonical_sha256(item) for item in table],
            sorted(certificate_digests),
        )
        or row.get("authority_certificate_table_sha256")
        != contract.canonical_sha256(table)
    ):
        errors.append("fixture.manifest.certificate_table.binding")
    expected_arrays = set()
    width = worker_plan["coordinate"]["outer_width"]
    for case_index, (planned, item) in enumerate(zip(case_rows, cases, strict=True)):
        case_row = _exact(
            item, {"case", "turns"}, errors, f"fixture.manifest.case.{case_index}"
        )
        turns = case_row.get("turns")
        if not common.json_exact(
            case_row.get("case"), planned
        ) or not isinstance(turns, list):
            errors.append(f"fixture.manifest.case.{case_index}.binding")
            continue
        if len(turns) != planned["selected_call_count"]:
            errors.append(f"fixture.manifest.case.{case_index}.turn_count")
            continue
        for position, turn in enumerate(turns):
            expected_arrays.update(
                _turn(
                    turn, planned, case_index, position, width,
                    certificate_digests, errors,
                )
            )
    _array_contract(row.get("array_contract"), expected_arrays, width, errors)
    _trace_summaries(row.get("authority_traces"), case_rows, errors)


def validate_fixture_result(result: Any, identity: dict) -> list[str]:
    """Return deep fixture errors without importing NumPy, JAX, or candidate code."""

    errors: list[str] = []
    keys = {
        "fixture_sha256", "fixture_byte_length", "fixture_manifest_sha256",
        "fixture_manifest", "fixture_array_count", "selected_call_coordinate_count",
        "authority_trace_summaries", "authority_certificate_table",
        "authority_certificate_table_sha256", "dynamic_module_objects_serialized",
        "numeric_npz_allow_pickle_required", "status", "worker_role", "failures",
        "scalar_prefix_construction_isolated_from_timing",
    }
    row = _exact(result, keys, errors, "fixture.result")
    manifest = row.get("fixture_manifest")
    manifest_bytes = contract.canonical_bytes(manifest) if isinstance(manifest, dict) else b""
    valid = (
        row.get("status") == contract.WORKER_COMPLETE
        and row.get("worker_role") == "fixture"
        and common.json_exact(row.get("failures"), [])
        and _sha(row.get("fixture_sha256"))
        and _integer(row.get("fixture_byte_length"), positive=True)
        and row.get("fixture_manifest_sha256") == hashlib.sha256(manifest_bytes).hexdigest()
        and _integer(row.get("selected_call_coordinate_count"), positive=True)
        and row.get("selected_call_coordinate_count")
        == identity["worker_plan"]["selected_call_coordinate_count"]
        and row.get("dynamic_module_objects_serialized") is False
        and row.get("numeric_npz_allow_pickle_required") is False
        and row.get("scalar_prefix_construction_isolated_from_timing") is True
    )
    if not valid:
        errors.append("fixture.result.binding")
    if isinstance(manifest, dict):
        _manifest(manifest, identity["worker_plan"], errors)
        if (
            not _integer(row.get("fixture_array_count"), positive=True)
            or row.get("fixture_array_count")
            != len(manifest.get("array_contract", {}))
        ):
            errors.append("fixture.result.array_count")
        if not common.json_exact(
            row.get("authority_trace_summaries"), manifest.get("authority_traces")
        ):
            errors.append("fixture.result.trace_binding")
        if not common.json_exact(
            row.get("authority_certificate_table"),
            manifest.get("authority_certificate_table"),
        ):
            errors.append("fixture.result.certificate_binding")
        if (
            row.get("authority_certificate_table_sha256")
            != manifest.get("authority_certificate_table_sha256")
            or row.get("authority_certificate_table_sha256")
            != contract.canonical_sha256(row.get("authority_certificate_table"))
        ):
            errors.append("fixture.result.certificate_digest_binding")
    return errors
