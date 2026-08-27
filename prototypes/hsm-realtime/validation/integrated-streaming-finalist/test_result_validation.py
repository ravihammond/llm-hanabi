"""Pure adversarial tests for worker-result and progress self-validation."""

from __future__ import annotations

import copy
import importlib.util
from pathlib import Path
import sys

import pytest


HERE = Path(__file__).resolve().parent


def _load(filename: str, name: str):
    """Load one pure scanner helper by exact file path."""

    module_spec = importlib.util.spec_from_file_location(name, HERE / filename)
    if module_spec is None or module_spec.loader is None:
        raise ImportError(filename)
    module = importlib.util.module_from_spec(module_spec)
    sys.modules[name] = module
    module_spec.loader.exec_module(module)
    return module


contract = _load("scanner_contract.py", "result_streaming_scanner_contract")
validation = _load("scanner_validation.py", "result_streaming_scanner_validation")
supervisor = _load("scanner_supervisor.py", "result_streaming_scanner_supervisor")


def _row() -> dict[str, object]:
    """Build one complete valid scalar selected-action row."""

    row = {
        "selected_action_id": 0,
        "valid_input": True,
        "follows": True,
        "violates": False,
        "public_rectangle_count": 0,
        "public_scan_cost": 0,
        "backend": contract.BACKEND_SCALAR,
        "backend_name": "scalar",
        "request_target_boundary": 0,
        "request_evidence_boundary": 0,
        "request_perspective_player": 0,
        "prepared_boundary_active": True,
        "state_sha256": "1" * 64,
        "state_tree": {
            "tree_structure": "State[*]",
            "leaves": [{"path": "[0]", "dtype": "int32", "shape": [1]}],
        },
        "used_full_rebuild": False,
        "solved_root_count": 0,
        "fold_satisfiable": True,
        "fold_universal_rule_violation": [False, False, False],
        "fold_universal_final_violation": False,
    }
    row.update({field: 1 for field in contract.WORK_FIELDS})
    row.update({"rectangle_count": 0, "scan_cost": 0})
    row.update({field: True for field in contract.STAGE_FLAGS})
    return row


def _authority_records() -> tuple[dict, dict]:
    """Build exact one-turn authority certificate and acceptance records."""

    raw, accepted = [0] * 49, [0] * 48
    raw[0] = accepted[0] = 1
    certificate = {
        "certificate_valid": True, "raw_authority_mask": raw,
        "validator_accepted_mask_0_47": accepted, "archive_actor": 0,
        "action_order": "numeric_action_id_order",
        "authority_turn": 0, "archive_transition_count": 0,
        "acting_noop_false": True, "action_set_matches_validator": True,
        "active_selected_boundary": True, "topology_valid": True,
        "num_players": 5, "hand_size": 4, "action_count": 49,
        "seat_order": [0, 1, 2, 3, 4], "seat_order_is_permutation": True,
        "physical_actor_valid": True, "physical_actor": 0,
        "physical_actor_equals_archive_actor": True,
        "roster_mapping_valid": True, "acting_roster_player": 0,
        "validator_roster_player": 0, "chronology_valid": True,
        "authority_terminal": False, "archive_terminal": False,
        "archive_generation_id": 1,
    }
    acceptance = {
        "accepted": True, "archive_consistent": True,
        "pre_authority_turn": 0, "post_authority_turn": 1,
        "pre_transition_count": 0, "post_transition_count": 1,
        "archived_action_id": 0, "returned_episode": True,
        "terminal_state_matches": True, "authority_advanced_once": True,
        "archive_advanced_once": True, "same_action_archived": True,
        "physical_actor_valid": True, "physical_actor": 0, "archive_actor": 0,
        "roster_mapping_valid": True, "acting_roster_player": 0,
        "action_in_range": True,
        "authority_action_legal": True, "chronology_valid": True,
        "post_physical_actor": 1, "post_archive_actor": 1,
        "post_actor_valid": True,
    }
    return certificate, acceptance


def _owner_fixture() -> tuple[dict, dict, dict]:
    """Build one self-consistent synthetic manifested Hanabi module owner."""

    module = "jaxmarl.environments.hanabi.hanabi"
    path = "/authority/jaxmarl/environments/hanabi/hanabi.py"
    record = {
        "path": path, "label": contract.path_label(Path(path)), "sha256": "d" * 64,
    }
    owner_map = {"modules": {module: record}, "sha256": validation._json_digest({module: record})}
    file_record = {
        "sha256": record["sha256"], "size_bytes": 1,
        "categories": ["jaxmarl_authority"],
    }
    finder = contract.manifest_stability.finder_coordinate(
        sys.modules["_frozen_importlib"].BuiltinImporter,
        contract.path_label,
        contract.sha256_file,
    )
    resolution = {
        "sys_path": [], "meta_path": [finder], "site_roots": [],
        "site_enable_user_site": False, "python_no_user_site_flag": 1,
        "customization_modules": {}, "resolution_files": [],
    }
    coordinate = {
        "executable_files": {record["label"]: file_record},
        "git": {},
        "host": {"distribution_versions": {
            "jax": "synthetic", "jaxlib": "synthetic",
        }},
        "jaxmarl": {}, "python_resolution": resolution,
        "expected_module_owners": {module: record["label"]},
        "corpus_labels": [contract.path_label(Path("/authority/preset.json"))],
    }
    manifest = {
        **coordinate, "files": {record["label"]: file_record},
        "narrative_files": {},
        "coordinate_sha256": validation._json_digest(coordinate),
        "role": "worker_pre_import", "invocation": ["synthetic"],
        "observed_unix_ns": 1,
    }
    environment = {"module": module, "class": "HanabiEnv", **record}
    return owner_map, manifest, environment


def _post_manifest(manifest: dict) -> dict:
    """Project a synthetic normalized post-runtime manifest observation."""

    return {
        **copy.deepcopy(manifest), "role": "worker_post_scan",
        "post_import_resolution_observation": {
            "meta_path": copy.deepcopy(manifest["python_resolution"]["meta_path"]),
            "unnormalized_coordinate_sha256": manifest["coordinate_sha256"],
        },
    }


def _valid_fixture() -> tuple[dict, dict, dict, str]:
    """Return a one-turn internally complete signed worker/result fixture."""
    spec_digest, corpus_digest = "b" * 64, "c" * 64
    corpus_label = contract.path_label(Path("/authority/preset.json"))
    spec = {
        "attempt_id": "attempt",
        "preset_seeds": [0],
        "max_seeds": [],
        "preset_corpus": "/authority/preset.json",
        "max_corpus": "/unused/max.json",
        "corpus_inputs": {
            "preset": {
                "path": "/authority/preset.json", "label": corpus_label,
                "sha256": corpus_digest, "size_bytes": 1,
            }
        },
        "requested_games": [{"kind": "preset", "seed": 0}],
        "inspect_boundaries": [0],
        "mcvp_enabled": False,
        "worker_protocol": {
            "supervisor_pid": 1, "capability_sha256": "e" * 64,
            "temporary_root": "/tmp/hsm-legal-envelope-test",
            "spec_path": "/tmp/hsm-legal-envelope-test/spec.json",
            "child_result": "/tmp/hsm-legal-envelope-test/child.json",
            "progress": "/tmp/hsm-legal-envelope-test/progress.json",
        },
    }
    row = _row()
    certificate, acceptance = _authority_records()
    corpus = {
        "path": corpus_label, "file_sha256": corpus_digest,
        "action_count": 1, "canonical_action_ids": [0],
        "actions_sha256": validation._actions_digest([0]),
        "game_index": 0, "game_seed": 0,
        "consumed_resource_matches_protected": True,
    }
    turn = {
        "boundary": 0, "accepted_action_id": 0, "legal_action_count": 1,
        "authority_certificate": certificate,
        "selected_coordinate": {
            "request_target_boundary": 0, "request_evidence_boundary": 0,
            "request_perspective_player": 0, "prepared_boundary_active": True,
            "selected_coordinate_valid": True,
        },
        "accepted_prefix": [], "counterfactual_inputs_unchanged": True,
        "alternative_states_exactly_equal": True, "alternatives": [row],
        "archive_sha256_before": "6" * 64, "archive_sha256_after": "6" * 64,
        "state_sha256_before": "7" * 64, "state_sha256_after": "7" * 64,
    }
    game = {
        "kind": "preset", "seed": 0, "rng_contract": "runtime_key_from_game_seed",
        "corpus_game": corpus,
        "inspection": {
            "requested_boundaries": [0], "observed_boundaries": [0],
            "missing_boundaries": [],
        },
        "completion": {
            "declared_complete_corpus": True, "all_actions_executed": True,
            "authority_terminal": True, "archive_terminal": True,
            "terminal_matches": True, "final_transition_returned_episode": True,
            "complete": True,
        },
        "accepted_transitions": [
            {"boundary": 0, "selected_evaluation": copy.deepcopy(row),
             "acceptance": acceptance}
        ],
        "final": {
            "transition_count": 1, "archive_sha256": "2" * 64,
            "retained_state_sha256": "3" * 64, "authority_sha256": "4" * 64,
            "rng_sha256": "5" * 64,
        },
        "turns": [turn],
    }
    owner_map, manifest, game["environment_owner"] = _owner_fixture()
    result = {
        "schema": contract.SCHEMA, "status": contract.SUCCESS_STATUS,
        "attempt_id": "attempt", "scope": "untimed finite-corpus candidate diagnostic",
        "mcvp_enabled": False,
        "signed_spec": spec, "spec_sha256": spec_digest,
        "requested_inspected_boundaries": [0],
        "runtime_environment": {
            "jax": "synthetic", "jaxlib": "synthetic", "backend": "cpu",
            "devices": ["synthetic-cpu"], "device_count": 1,
            "x64_enabled": False,
        },
        "worker_manifest_pre_import": manifest,
        "worker_manifest_post_scan": _post_manifest(manifest),
        "module_owners_pre_scan": owner_map,
        "module_owners_post_scan": copy.deepcopy(owner_map),
        "executable_manifest_unchanged": True,
        "narrative_manifest_unchanged": True,
        "summary": contract.summarize_games([game]),
        "corpora": [corpus], "games": [game],
    }
    return spec, result, copy.deepcopy(manifest), spec_digest


def _mutate(name: str, spec: dict, result: dict) -> None:
    """Apply one independently falsifying relation mutation."""

    game = result["games"][0]
    turn, transition = game["turns"][0], game["accepted_transitions"][0]
    row = turn["alternatives"][0]
    if name == "duplicate_legal_id":
        turn["alternatives"].append(copy.deepcopy(row))
    elif name == "wrong_raw_bit":
        turn["authority_certificate"]["raw_authority_mask"][1] = 1
    elif name == "wrong_accepted_id":
        turn["accepted_action_id"] = 1
    elif name == "coordinate_mismatch":
        row["request_target_boundary"] = 1
    elif name == "unknown_backend":
        row.update({"backend": 3, "backend_name": "unknown"})
    elif name == "backend_name_mismatch":
        row["backend_name"] = "pair"
    elif name == "missing_transition":
        game["accepted_transitions"] = []
    elif name == "noncontiguous_transition":
        transition["boundary"] = 1
    elif name == "false_terminal":
        transition["acceptance"]["returned_episode"] = False
    elif name == "wrong_corpus_digest":
        game["corpus_game"]["actions_sha256"] = "0" * 64
    elif name == "wrong_attempt":
        result["attempt_id"] = "stale"
    elif name == "stale_summary":
        result["summary"]["valid_action_count"] = 99
    elif name == "wrong_public_state":
        row["result_state_matches_private_adoption"] = False
    elif name == "wrong_state_tree":
        row["result_state_tree_structure_matches_private"] = False
    elif name == "manifest_field_tamper":
        result["worker_manifest_pre_import"]["host"] = {"tampered": True}
    elif name == "narrative_flag_tamper":
        result["narrative_manifest_unchanged"] = False
    elif name == "owner_path_tamper":
        module = "jaxmarl.environments.hanabi.hanabi"
        result["module_owners_post_scan"]["modules"][module]["path"] = "/shadow.py"
    elif name == "owner_class_tamper":
        game["environment_owner"]["class"] = "ShadowHanabiEnv"
    elif name == "spec_corpus_path_tamper":
        spec["preset_corpus"] = "/authority/shadow.json"
        result["signed_spec"] = spec
    elif name == "state_tree_metadata_tamper":
        row["state_tree"]["leaves"][0]["dtype"] = "int8"
    else:
        raise AssertionError(name)


def test_complete_synthetic_worker_result_passes_strict_validator() -> None:
    """Provide one positive fixture before exercising negative mutations."""

    spec, result, manifest, spec_digest = _valid_fixture()
    summary = validation.validate_worker_result(
        contract, spec, result, manifest, spec_digest
    )
    assert summary["positive_evidence_gate_passed"]


@pytest.mark.parametrize(
    "mutation",
    (
        "duplicate_legal_id", "wrong_raw_bit", "wrong_accepted_id",
        "coordinate_mismatch", "unknown_backend", "backend_name_mismatch",
        "missing_transition",
        "noncontiguous_transition", "false_terminal", "wrong_corpus_digest",
        "wrong_attempt", "stale_summary", "wrong_public_state", "wrong_state_tree",
        "manifest_field_tamper", "narrative_flag_tamper", "owner_path_tamper",
        "owner_class_tamper",
        "spec_corpus_path_tamper", "state_tree_metadata_tamper",
    ),
)
def test_strict_validator_rejects_every_relational_mutation(mutation: str) -> None:
    """Reject mask/ID/count/coordinate/backend/transition/spec/summary drift."""

    spec, result, manifest, spec_digest = _valid_fixture()
    _mutate(mutation, spec, result)
    with pytest.raises(ValueError):
        validation.validate_worker_result(
            contract, spec, result, manifest, spec_digest
        )


def test_false_scalar_gate_and_invalid_fold_cannot_be_positive() -> None:
    """Name the actual scalar-gate failure and require invalid program/backend."""

    spec, result, manifest, spec_digest = _valid_fixture()
    turn = result["games"][0]["turns"][0]
    row = _row()
    row.update({
        "selected_action_id": 1, "valid_input": False,
        "backend": contract.BACKEND_UNSUPPORTED, "backend_name": "unsupported",
        "license_semantic_gate_valid": False, "program_valid": False,
        "follows": False, "fold_satisfiable": False,
        "public_rectangle_count": -1, "public_scan_cost": -1,
    })
    turn["authority_certificate"]["raw_authority_mask"][1] = 1
    turn["authority_certificate"]["validator_accepted_mask_0_47"][1] = 1
    turn["legal_action_count"] = 2
    turn["alternatives"].append(row)
    turn["state_sha256_before"] = row["state_sha256"]
    turn["state_sha256_after"] = row["state_sha256"]
    result["summary"] = contract.summarize_games(result["games"])
    result["status"] = contract.FAILURE_STATUS
    validation.validate_worker_result(contract, spec, result, manifest, spec_digest)
    assert row["backend_name"] == "unsupported" and not row["program_valid"]
    assert result["summary"]["stage_failure_counts"][
        "license_semantic_gate_valid"
    ] == 1
    assert not result["summary"]["positive_evidence_gate_passed"]


def test_invalid_alternative_can_return_previous_state_but_cannot_be_positive() -> None:
    """Fail closed even when an invalid alternative adopts the exact previous tree."""

    spec, result, manifest, spec_digest = _valid_fixture()
    turn = result["games"][0]["turns"][0]
    invalid = _row()
    invalid.update(
        {
            "selected_action_id": 1, "valid_input": False,
            "backend": contract.BACKEND_UNSUPPORTED,
            "backend_name": "unsupported", "program_valid": False,
            "follows": False, "fold_satisfiable": False,
            "public_rectangle_count": -1, "public_scan_cost": -1,
        }
    )
    turn["authority_certificate"]["raw_authority_mask"][1] = 1
    turn["authority_certificate"]["validator_accepted_mask_0_47"][1] = 1
    turn["legal_action_count"] = 2
    turn["state_sha256_before"] = invalid["state_sha256"]
    turn["state_sha256_after"] = invalid["state_sha256"]
    turn["alternatives"].append(invalid)
    result["summary"] = contract.summarize_games(result["games"])
    result["status"] = contract.FAILURE_STATUS
    validation.validate_worker_result(contract, spec, result, manifest, spec_digest)
    assert invalid["state_sha256"] == turn["state_sha256_before"]
    assert not result["summary"]["positive_evidence_gate_passed"]


def test_identically_wrong_public_state_fails_flag_summary_and_validator() -> None:
    """Reject an agreed but privately wrong outgoing retained-state tree."""

    spec, result, manifest, spec_digest = _valid_fixture()
    row = result["games"][0]["turns"][0]["alternatives"][0]
    row["result_state_matches_private_adoption"] = False
    result["summary"] = contract.summarize_games(result["games"])
    result["status"] = contract.FAILURE_STATUS
    assert result["games"][0]["turns"][0]["alternative_states_exactly_equal"]
    assert not result["summary"]["positive_evidence_gate_passed"]
    with pytest.raises(ValueError, match="adopted state"):
        validation.validate_worker_result(
            contract, spec, result, manifest, spec_digest
        )


def _progress() -> dict[str, object]:
    """Build one semantically complete in-progress B0 row checkpoint."""

    _, result, manifest, _ = _valid_fixture()
    turn = result["games"][0]["turns"][0]
    coordinate = {
        "kind": "preset", "seed": 0, "boundary": 0, "selected_action_id": 0,
    }
    return {
        "schema": contract.PROGRESS_SCHEMA, "status": "running", "sequence": 1,
        "attempt_id": "attempt",
        "manifest_sha256": manifest["coordinate_sha256"],
        "completed_legal_alternatives": 1,
        "completed_boundaries": 0, "pending_game_count": 1,
        "event": "legal_alternative_complete", "coordinate": coordinate,
        "completed_legal_alternative_coordinates": [coordinate],
        "completed_boundary_coordinates": [],
        "partial": {
            "prior_inspected_turns": [], "completed_inspected_turn_count": 0,
            "accepted_transitions": [],
            "current_turn": {
                "accepted_action_id": 0,
                "authority_certificate": copy.deepcopy(
                    turn["authority_certificate"]
                ),
                "completed_legal_alternatives": 1,
                "pending_legal_alternatives": 0,
                "legal_action_count": 1,
                "rows": copy.deepcopy(turn["alternatives"]),
            },
        },
    }


def _boundary_progress() -> dict[str, object]:
    """Build one semantically complete accepted-B0 checkpoint."""

    _, result, manifest, _ = _valid_fixture()
    game = result["games"][0]
    alternative = {
        "kind": "preset", "seed": 0, "boundary": 0,
        "selected_action_id": 0,
    }
    boundary = {"kind": "preset", "seed": 0, "boundary": 0}
    return {
        "schema": contract.PROGRESS_SCHEMA, "status": "running", "sequence": 2,
        "attempt_id": "attempt",
        "manifest_sha256": manifest["coordinate_sha256"],
        "completed_legal_alternatives": 1, "completed_boundaries": 1,
        "pending_game_count": 1, "event": "boundary_accepted",
        "coordinate": boundary,
        "completed_legal_alternative_coordinates": [alternative],
        "completed_boundary_coordinates": [boundary],
        "partial": {
            "executed_action_count": 1, "corpus_action_count": 1,
            "pending_action_count": 0,
            "prior_inspected_turns": copy.deepcopy(game["turns"]),
            "completed_inspected_turn_count": 1,
            "accepted_transitions": copy.deepcopy(game["accepted_transitions"]),
        },
    }


def _two_game_relay_fixture() -> tuple[dict, dict, dict]:
    """Build active-second-game and post-scan checkpoints for one signed request."""

    spec, result, _, _ = _valid_fixture()
    spec["preset_seeds"] = [0, 1]
    spec["requested_games"] = [
        {"kind": "preset", "seed": 0},
        {"kind": "preset", "seed": 1},
    ]
    first = copy.deepcopy(result["games"][0])
    second = copy.deepcopy(first)
    second["seed"] = 1
    second["corpus_game"]["game_index"] = 1
    alternatives = [
        {"kind": "preset", "seed": seed, "boundary": 0,
         "selected_action_id": 0}
        for seed in (0, 1)
    ]
    boundaries = [
        {"kind": "preset", "seed": seed, "boundary": 0}
        for seed in (0, 1)
    ]
    active = _progress()
    active.update(
        {
            "sequence": 3, "completed_legal_alternatives": 2,
            "completed_boundaries": 1, "coordinate": alternatives[1],
            "completed_legal_alternative_coordinates": alternatives,
            "completed_boundary_coordinates": boundaries[:1],
            "completed_game_results": [first],
        }
    )
    post_scan = _boundary_progress()
    post_scan.update(
        {
            "sequence": 4, "completed_legal_alternatives": 2,
            "completed_boundaries": 2, "pending_game_count": 0,
            "coordinate": boundaries[1],
            "completed_legal_alternative_coordinates": alternatives,
            "completed_boundary_coordinates": boundaries,
            "completed_game_results": [first, second],
        }
    )
    return spec, active, post_scan


def _mutate_relay(mutation: str, active: dict, post_scan: dict) -> dict:
    """Falsify exactly one completed-game or current-partial relay relation."""

    if mutation == "opaque_completed_game":
        active["completed_game_results"][0] = {"opaque": True}
        return active
    if mutation == "completed_game_id":
        active["completed_game_results"][0]["seed"] = 1
        return active
    if mutation in {"completed_roster", "completed_terminal"}:
        acceptance = active["completed_game_results"][0][
            "accepted_transitions"
        ][0]["acceptance"]
        field = "acting_roster_player" if mutation == "completed_roster" else "returned_episode"
        acceptance[field] = 1 if mutation == "completed_roster" else False
        return active
    if mutation == "pending_completed_partition":
        active["pending_game_count"] = 0
        return active
    if mutation == "active_game_order":
        active["coordinate"]["seed"] = 7
        active["completed_legal_alternative_coordinates"][-1]["seed"] = 7
        return active
    if mutation == "post_scan_missing_game":
        post_scan["completed_game_results"].pop()
        return post_scan
    if mutation == "completed_game_order":
        post_scan["completed_game_results"].reverse()
        return post_scan
    if mutation == "global_alternative_projection":
        post_scan["completed_legal_alternative_coordinates"].reverse()
        return post_scan
    if mutation == "global_boundary_projection":
        active["completed_boundary_coordinates"][0]["kind"] = "max"
        return active
    if mutation == "post_scan_partial_copy":
        turn = post_scan["partial"]["prior_inspected_turns"][0]
        turn["alternatives"][0]["follows"] = False
        post_scan["partial"]["accepted_transitions"][0][
            "selected_evaluation"
        ]["follows"] = False
        return post_scan
    acceptance = post_scan["partial"]["accepted_transitions"][0]["acceptance"]
    if mutation == "partial_roster":
        acceptance["acting_roster_player"] = 1
    elif mutation == "partial_terminal":
        acceptance["returned_episode"] = False
    else:
        raise AssertionError(mutation)
    return post_scan


def test_relayed_multi_game_and_post_scan_checkpoints_are_exact() -> None:
    """Accept signed active-game and exact retained post-scan projections."""

    spec, active, post_scan = _two_game_relay_fixture()
    validation.validate_relayed_progress(contract, spec, active)
    validation.validate_relayed_progress(contract, spec, post_scan)


@pytest.mark.parametrize(
    "mutation",
    (
        "opaque_completed_game", "completed_game_id", "completed_roster",
        "completed_terminal", "pending_completed_partition", "active_game_order",
        "post_scan_missing_game", "completed_game_order",
        "global_alternative_projection", "global_boundary_projection",
        "post_scan_partial_copy", "partial_roster", "partial_terminal",
    ),
)
def test_relayed_checkpoint_rejects_each_deep_relation(mutation: str) -> None:
    """Reject opaque games and signed-order/counter/projection drift independently."""

    spec, active, post_scan = _two_game_relay_fixture()
    broken = _mutate_relay(mutation, active, post_scan)
    with pytest.raises(ValueError):
        validation.validate_relayed_progress(contract, spec, broken)


def test_progress_first_later_boundary_failure_and_completion_relationships() -> None:
    """Validate semantic current/boundary/failure/completion checkpoints."""

    first = _progress()
    validation.validate_progress(contract, first)
    boundary = _boundary_progress()
    validation.validate_progress(contract, boundary)
    complete = copy.deepcopy(boundary)
    _, result, _, _ = _valid_fixture()
    complete.update(
        {
            "status": "worker_complete", "sequence": 3,
            "pending_game_count": 0,
            "completed_game_results": copy.deepcopy(result["games"]),
        }
    )
    validation.validate_progress(contract, complete)
    failed = copy.deepcopy(boundary)
    failure = {
        "schema": contract.FAILURE_SCHEMA, "status": contract.FAILURE_STATUS,
        "attempt_id": "attempt", "phase": "synthetic",
        "error_type": "RuntimeError", "error": "synthetic failure",
        "partial_progress": copy.deepcopy(boundary),
        "positive_evidence": None,
        "valid_row_maxima": None,
        "summary": None, "games": None,
    }
    failed.update({"status": "failed", "failure": failure})
    validation.validate_progress(contract, failed)
    broken = copy.deepcopy(first)
    broken["completed_legal_alternatives"] = 2
    with pytest.raises(ValueError, match="count/list"):
        validation.validate_progress(contract, broken)


@pytest.mark.parametrize("mutation", ("empty_turn", "empty_transition", "self_reference"))
def test_progress_rejects_opaque_or_recursive_partial_semantics(mutation: str) -> None:
    """Reject copied partial bytes that are not semantic JSON certificates."""

    progress = _boundary_progress() if mutation != "self_reference" else _progress()
    if mutation == "empty_turn":
        progress["partial"]["prior_inspected_turns"] = [{}]
    elif mutation == "empty_transition":
        progress["partial"]["accepted_transitions"] = [{}]
    else:
        progress["partial"]["current_turn"]["authority_certificate"][
            "recursive"
        ] = progress["partial"]
    with pytest.raises(ValueError):
        validation.validate_progress(contract, progress)


def test_failure_validator_rejects_positive_or_unknown_process_fields() -> None:
    """Keep worker/controller failures aligned and incapable of positive evidence."""

    failure = {
        "schema": contract.FAILURE_SCHEMA, "status": contract.FAILURE_STATUS,
        "attempt_id": "attempt", "phase": "worker",
        "error_type": "RuntimeError", "error": "boom",
        "positive_evidence": None, "valid_row_maxima": None,
        "summary": None, "games": None,
    }
    validation.validate_failure(contract, failure)
    positive = copy.deepcopy(failure)
    positive["positive_evidence"] = {}
    with pytest.raises(ValueError, match="positive_evidence"):
        validation.validate_failure(contract, positive)
    unknown = copy.deepcopy(failure)
    unknown["stale_supported_maximum"] = 1
    with pytest.raises(ValueError, match="unknown"):
        validation.validate_failure(contract, unknown)


def _failure_handoff() -> tuple[dict, dict, dict]:
    """Build one complete worker failure, failed checkpoint, and controller failure."""

    partial = _progress()
    _, worker_manifest, _ = _owner_fixture()
    controller_manifest = {
        **copy.deepcopy(worker_manifest), "role": "controller_pre_spawn",
    }
    partial["manifest_sha256"] = controller_manifest["coordinate_sha256"]
    worker = {
        "schema": contract.FAILURE_SCHEMA, "status": contract.FAILURE_STATUS,
        "attempt_id": "attempt", "phase": "pre_import_manifest",
        "error_type": "ValueError", "error": "manifest mismatch",
        "worker_manifest": worker_manifest,
        "partial_progress": partial,
        "positive_evidence": None, "valid_row_maxima": None,
        "summary": None, "games": None,
    }
    failed = {**copy.deepcopy(partial), "status": "failed", "failure": worker}
    controller = {
        "schema": contract.FAILURE_SCHEMA, "status": contract.FAILURE_STATUS,
        "attempt_id": "attempt", "phase": "worker_execution",
        "error_type": "RuntimeError", "error": "worker failed",
        "controller_manifest_pre_spawn": controller_manifest,
        "worker_command": ["worker"], "worker": {
            "pid": 1, "returncode": 1, "signal": None, "timed_out": False,
            "timeout_seconds": 10, "stdout_tail": "", "stderr_tail": "boom",
        },
        "worker_failure": worker, "progress": failed,
        "progress_record": {"path": "/tmp/progress.json", "exists": False},
        "progress_relayed": False, "quarantined_previous_outputs": [],
        "positive_evidence": None, "valid_row_maxima": None,
        "summary": None, "games": None,
    }
    return worker, failed, controller


@pytest.mark.parametrize(
    "mutation",
    (
        "nested_positive", "wrong_attempt", "failure_copy", "manifest", "partial",
        "worker_manifest_shape", "worker_manifest_coordinate",
        "controller_manifest_shape", "controller_manifest_coordinate",
        "controller_manifest_role",
    ),
)
def test_controller_failure_rejects_malformed_nested_handoff(mutation: str) -> None:
    """Revalidate complete nested worker-failure and failed-progress payloads."""

    worker, failed, controller = _failure_handoff()
    validation.validate_failure(contract, controller)
    if mutation == "nested_positive":
        worker["positive_evidence"] = {}
    elif mutation == "wrong_attempt":
        failed["attempt_id"] = "stale"
    elif mutation == "failure_copy":
        failed["failure"] = {**worker, "error": "different"}
    elif mutation == "manifest":
        failed["manifest_sha256"] = "b" * 64
    elif mutation == "partial":
        failed["pending_game_count"] = 0
    elif mutation == "worker_manifest_shape":
        worker["worker_manifest"] = {"coordinate_sha256": "f" * 64}
    elif mutation == "worker_manifest_coordinate":
        worker["worker_manifest"]["coordinate_sha256"] = "f" * 64
    elif mutation == "controller_manifest_shape":
        controller["controller_manifest_pre_spawn"] = {
            "coordinate_sha256": "a" * 64
        }
    elif mutation == "controller_manifest_coordinate":
        controller["controller_manifest_pre_spawn"]["coordinate_sha256"] = "f" * 64
    elif mutation == "controller_manifest_role":
        controller["controller_manifest_pre_spawn"]["role"] = "worker_pre_import"
    with pytest.raises(ValueError):
        validation.validate_failure(contract, controller)


def test_malformed_worker_handoff_uses_a_strict_separate_diagnostic() -> None:
    """Permit only bounded error metadata when child payload validation fails."""

    _, _, controller = _failure_handoff()
    controller.update({"worker_failure": None, "progress": None})
    controller["worker"]["worker_handoff_diagnostic"] = {
        "error_type": "ValueError", "error": "malformed child",
    }
    validation.validate_failure(contract, controller)
    controller["worker"]["worker_handoff_diagnostic"]["raw_child"] = {"bad": True}
    with pytest.raises(ValueError, match="diagnostic"):
        validation.validate_failure(contract, controller)


@pytest.mark.parametrize(
    ("error", "returncode", "signal", "timed_out"),
    (
        (TimeoutError("deadline"), -9, 9, True),
        (RuntimeError("signal"), -15, 15, False),
        (RuntimeError("malformed handoff"), 1, None, False),
    ),
)
def test_controller_relays_valid_private_checkpoint_before_temp_cleanup(
    tmp_path: Path, error, returncode: int, signal: int | None, timed_out: bool,
) -> None:
    """Retain a validated non-positive checkpoint for every abrupt worker end."""

    partial = _progress()
    spec, _, _, _ = _valid_fixture()
    _, manifest, _ = _owner_fixture()
    manifest = {**manifest, "role": "controller_pre_spawn"}
    partial["manifest_sha256"] = manifest["coordinate_sha256"]
    private = tmp_path / "private-progress.json"
    public = tmp_path / "public-progress.json"
    contract.atomic_create_json(private, partial)
    process = {
        "pid": 1, "returncode": returncode, "signal": signal,
        "timed_out": timed_out, "timeout_seconds": 10,
        "stdout_tail": "", "stderr_tail": "",
    }
    state = {
        "manifest": manifest, "command": ["worker"], "process": process,
        "public_progress": public, "worker_failure": None,
        "checkpoint_failure": None, "failed_progress": None,
        "failed_progress_relayed": False, "quarantined": [],
    }
    supervisor._relay_private_checkpoint(
        contract, validation, spec, "worker_execution",
        error, private, state,
    )
    retained = supervisor._read_json_object(public, "retained checkpoint")
    validation.validate_progress(contract, retained)
    assert retained["status"] == "failed"
    assert retained["failure"]["partial_progress"] == partial
    assert state["failed_progress_relayed"]
    outer = supervisor._failure_payload(
        contract, "attempt", "worker_execution", error, state
    )
    validation.validate_failure(contract, outer)


def test_completed_progress_is_exact_projection_of_worker_result() -> None:
    """Recompute every final progress coordinate and completed game payload."""

    _, result, _, _ = _valid_fixture()
    progress = _boundary_progress()
    progress.update({
        "status": "worker_complete", "sequence": 3,
        "pending_game_count": 0,
        "completed_game_results": copy.deepcopy(result["games"]),
    })
    validation.validate_completed_progress(contract, progress, result)
    progress["completed_boundary_coordinates"] = []
    with pytest.raises(ValueError):
        validation.validate_completed_progress(contract, progress, result)
