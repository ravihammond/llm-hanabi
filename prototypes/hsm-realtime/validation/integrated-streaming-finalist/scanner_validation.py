"""Pure relational validator for scanner progress and worker evidence."""

from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
import sys
from typing import Mapping, Sequence


_FAILURE_VALIDATION_PATH = Path(__file__).resolve().with_name(
    "scanner_failure_validation.py"
)
_FAILURE_VALIDATION_NAME = "streaming_scanner_failure_validation"
_failure_validation = sys.modules.get(_FAILURE_VALIDATION_NAME)
if _failure_validation is None:
    _failure_spec = importlib.util.spec_from_file_location(
        _FAILURE_VALIDATION_NAME, _FAILURE_VALIDATION_PATH
    )
    if _failure_spec is None or _failure_spec.loader is None:
        raise ImportError(_FAILURE_VALIDATION_PATH)
    _failure_validation = importlib.util.module_from_spec(_failure_spec)
    sys.modules[_FAILURE_VALIDATION_NAME] = _failure_validation
    _failure_spec.loader.exec_module(_failure_validation)


def _require(condition: object, message: str) -> None:
    """Raise a stable schema error when one relationship is false."""

    if not condition:
        raise ValueError(message)


def _keys(value: object, required: Sequence[str], label: str) -> Mapping:
    """Require one mapping and its complete minimum key set."""

    _require(isinstance(value, dict), f"{label} must be an object")
    missing = set(required) - set(value)
    _require(not missing, f"{label} is missing fields: {sorted(missing)}")
    return value


def _boolean_vector(value: object, length: int, label: str) -> list[bool]:
    """Decode a strict fixed-length zero/one vector."""

    _require(isinstance(value, list) and len(value) == length, f"{label} length")
    _require(
        all(type(item) in (int, bool) and item in (0, 1) for item in value),
        f"{label} bits",
    )
    return [bool(item) for item in value]


def _actions_digest(actions: Sequence[int]) -> str:
    """Recompute the scanner's canonical action-list digest."""

    rendered = json.dumps(list(actions), separators=(",", ":")).encode()
    return hashlib.sha256(rendered).hexdigest()


def _json_digest(value: object) -> str:
    """Digest canonical compact JSON without a trailing newline."""

    rendered = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(rendered).hexdigest()


def _is_sha256(value: object) -> bool:
    """Return whether a value is one lowercase hexadecimal SHA-256 digest."""

    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def _validate_backend(contract, row: Mapping, *, valid: bool) -> None:
    """Require the exact backend ID/name domain for one serialized row."""

    backend = row.get("backend")
    _require(type(backend) is int, "row backend ID is not an integer")
    expected = (
        backend in contract.SUPPORTED_BACKENDS
        if valid
        else backend == contract.BACKEND_UNSUPPORTED
    )
    _require(expected, "row backend is incompatible with validity")
    _require(
        row.get("backend_name") == contract.BACKEND_NAMES.get(backend),
        "row backend name does not match backend ID",
    )


def _validate_auxiliary_row_evidence(row: Mapping) -> None:
    """Validate non-stage retained-history and universal-fold diagnostics."""

    _keys(
        row,
        (
            "used_full_rebuild", "solved_root_count", "fold_satisfiable",
            "fold_universal_rule_violation", "fold_universal_final_violation",
        ),
        "selected-action auxiliary evidence",
    )
    _require(type(row["used_full_rebuild"]) is bool, "full-rebuild flag")
    _require(
        type(row["solved_root_count"]) is int and row["solved_root_count"] >= 0,
        "solved-root count",
    )
    _require(type(row["fold_satisfiable"]) is bool, "fold satisfiability flag")
    rules = row["fold_universal_rule_violation"]
    _require(
        isinstance(rules, list) and rules
        and all(type(value) is bool for value in rules),
        "universal rule-Violation vector",
    )
    _require(
        type(row["fold_universal_final_violation"]) is bool,
        "universal final-Violation flag",
    )


def _validate_row(contract, row: Mapping, boundary: int, actor: int) -> None:
    """Validate a complete selected-action row and its observer coordinate."""

    required = (
        "selected_action_id", "valid_input", "backend", "backend_name",
        "follows", "violates",
        "public_rectangle_count", "public_scan_cost",
        "request_target_boundary", "request_evidence_boundary",
        "request_perspective_player", "prepared_boundary_active",
        "state_sha256", "state_tree", *contract.WORK_FIELDS,
        *contract.STAGE_FLAGS,
    )
    _keys(row, required, "selected-action row")
    _validate_auxiliary_row_evidence(row)
    action = row["selected_action_id"]
    _require(type(action) is int and 0 <= action < 48, "row action ID is invalid")
    _require(type(row["valid_input"]) is bool, "row validity is not boolean")
    _require(type(row["follows"]) is bool and type(row["violates"]) is bool, "row result bits")
    _require(
        all(type(row[field]) is bool for field in contract.STAGE_FLAGS),
        "row stage flags are not boolean",
    )
    _require(
        all(type(row[field]) is int and row[field] >= 0 for field in contract.WORK_FIELDS),
        "row work counters are invalid",
    )
    _require(
        type(row["public_rectangle_count"]) is int
        and type(row["public_scan_cost"]) is int,
        "public work counters are not integers",
    )
    valid = row["valid_input"] is True
    _validate_backend(contract, row, valid=valid)
    if valid:
        _require(
            row["public_rectangle_count"] == row["rectangle_count"]
            and row["public_scan_cost"] == row["scan_cost"],
            "valid public/program work counts differ",
        )
        scalar = row["backend"] == contract.BACKEND_SCALAR
        _require((row["rectangle_count"] == 0) == scalar, "backend/rectangle route mismatch")
    else:
        _require(
            row["public_rectangle_count"] == -1 and row["public_scan_cost"] == -1,
            "invalid public work counts are not fail-closed",
        )
        _require(
            not row["follows"]
            and not row["violates"]
            and not row["fold_satisfiable"]
            and not any(row["fold_universal_rule_violation"])
            and not row["fold_universal_final_violation"],
            "invalid Follow/Violation fold is not fail-closed",
        )
    if row["license_semantic_gate_valid"] is False:
        _require(
            row["program_valid"] is False and not valid,
            "false scalar semantic gate did not invalidate the program/row",
        )
    if row["program_valid"] is False:
        _require(not valid, "invalid compiled program produced a valid row")
    _require(row["request_target_boundary"] == boundary, "row target boundary mismatch")
    _require(row["request_evidence_boundary"] == boundary, "row evidence boundary mismatch")
    _require(row["request_perspective_player"] == actor, "row perspective mismatch")
    _require(
        all(
            type(row[field]) is int
            for field in (
                "request_target_boundary", "request_evidence_boundary",
                "request_perspective_player",
            )
        ),
        "row request coordinates are not integers",
    )
    _require(row["prepared_boundary_active"] is True, "row boundary is not active")
    _require(_is_sha256(row["state_sha256"]), "row retained-state digest is malformed")
    tree = _keys(row["state_tree"], ("tree_structure", "leaves"), "row state tree")
    _require(isinstance(tree["tree_structure"], str), "state tree structure")
    _require(isinstance(tree["leaves"], list) and tree["leaves"], "state tree leaves")
    for leaf in tree["leaves"]:
        _keys(leaf, ("path", "dtype", "shape"), "state tree leaf")
        _require(
            isinstance(leaf["path"], str)
            and isinstance(leaf["dtype"], str)
            and isinstance(leaf["shape"], list)
            and all(type(size) is int and size >= 0 for size in leaf["shape"]),
            "state tree leaf metadata",
        )
    _require(row["same_call_projection_matches"] is True, "private projection mismatch")
    _require(
        row["result_state_tree_structure_matches_private"] is True,
        "private/public state tree mismatch",
    )
    _require(
        row["result_state_matches_private_adoption"] is True,
        "private/public adopted state mismatch",
    )


def _validate_certificate(certificate: Mapping, boundary: int) -> tuple[list[int], int]:
    """Recompute the legal ID set from both authority certificate masks."""

    _keys(
        certificate,
        (
            "certificate_valid", "raw_authority_mask",
            "validator_accepted_mask_0_47", "archive_actor", "authority_turn",
            "archive_transition_count", "acting_noop_false",
            "action_set_matches_validator", "action_order",
            "active_selected_boundary",
            "topology_valid", "num_players", "hand_size", "action_count",
            "seat_order", "seat_order_is_permutation", "physical_actor_valid",
            "physical_actor", "physical_actor_equals_archive_actor",
            "roster_mapping_valid", "acting_roster_player",
            "validator_roster_player", "chronology_valid",
            "authority_terminal", "archive_terminal", "archive_generation_id",
        ),
        "authority certificate",
    )
    raw = _boolean_vector(certificate["raw_authority_mask"], 49, "authority mask")
    accepted = _boolean_vector(
        certificate["validator_accepted_mask_0_47"], 48, "validator mask"
    )
    raw_ids = [index for index, enabled in enumerate(raw[:48]) if enabled]
    accepted_ids = [index for index, enabled in enumerate(accepted) if enabled]
    boolean_fields = (
        "certificate_valid", "acting_noop_false", "action_set_matches_validator",
        "active_selected_boundary", "topology_valid", "seat_order_is_permutation",
        "physical_actor_valid", "physical_actor_equals_archive_actor",
        "roster_mapping_valid", "chronology_valid", "authority_terminal",
        "archive_terminal",
    )
    _require(
        all(type(certificate[field]) is bool for field in boolean_fields),
        "authority certificate flags are not boolean",
    )
    integer_fields = (
        "num_players", "hand_size", "action_count", "archive_actor",
        "physical_actor", "acting_roster_player", "validator_roster_player",
        "authority_turn", "archive_transition_count", "archive_generation_id",
    )
    _require(
        all(type(certificate[field]) is int for field in integer_fields),
        "authority certificate counters are not integers",
    )
    _require(raw_ids == accepted_ids, "authority and validator legal sets differ")
    _require(certificate["action_order"] == "numeric_action_id_order", "action order")
    _require(bool(raw_ids), "active authority exposes no legal non-NOOP action")
    _require(
        certificate["topology_valid"]
        and certificate["num_players"] == 5
        and certificate["hand_size"] == 4
        and certificate["action_count"] == 49,
        "authority topology mismatch",
    )
    _require(
        certificate["seat_order_is_permutation"]
        and sorted(certificate["seat_order"]) == list(range(5)),
        "seat order mismatch",
    )
    _require(
        certificate["physical_actor_valid"]
        and certificate["physical_actor_equals_archive_actor"]
        and certificate["physical_actor"] == certificate["archive_actor"],
        "physical/archive actor mismatch",
    )
    _require(
        certificate["roster_mapping_valid"]
        and certificate["acting_roster_player"] == certificate["validator_roster_player"],
        "roster mapping mismatch",
    )
    _require(
        0 <= certificate["acting_roster_player"] < 5,
        "acting roster player is outside five-player topology",
    )
    _require(certificate["chronology_valid"], "certificate chronology invalid")
    _require(
        not certificate["authority_terminal"] and not certificate["archive_terminal"],
        "selected certificate is terminal",
    )
    _require(
        type(certificate["archive_generation_id"]) is int
        and certificate["archive_generation_id"] >= 0,
        "generation ID",
    )
    _require(not raw[48] and certificate["acting_noop_false"], "NOOP is enabled")
    _require(certificate["action_set_matches_validator"], "set certificate is false")
    _require(certificate["certificate_valid"], "authority certificate is false")
    _require(certificate["active_selected_boundary"], "certificate is terminal")
    _require(certificate["authority_turn"] == boundary, "authority turn mismatch")
    _require(
        certificate["archive_transition_count"] == boundary,
        "certificate archive boundary mismatch",
    )
    actor = certificate["archive_actor"]
    _require(type(actor) is int and 0 <= actor < 5, "archive actor ID")
    return raw_ids, actor


def _validate_turn(contract, turn: Mapping, actions: Sequence[int]) -> None:
    """Recompute legal rows, accepted row, prefix, and coordinate for one turn."""

    _keys(
        turn,
        (
            "boundary", "accepted_action_id", "legal_action_count",
            "authority_certificate", "selected_coordinate", "accepted_prefix",
            "counterfactual_inputs_unchanged", "alternative_states_exactly_equal",
            "archive_sha256_before", "archive_sha256_after",
            "state_sha256_before", "state_sha256_after", "alternatives",
        ),
        "turn",
    )
    boundary = turn["boundary"]
    _require(type(boundary) is int and 0 <= boundary < len(actions), "turn boundary")
    legal_ids, actor = _validate_certificate(turn["authority_certificate"], boundary)
    rows = turn["alternatives"]
    _require(isinstance(rows, list), "turn alternatives must be a list")
    row_ids = [row.get("selected_action_id") for row in rows if isinstance(row, dict)]
    _require(row_ids == legal_ids, "rows do not exactly enumerate the legal ID set")
    _require(len(row_ids) == len(set(row_ids)), "duplicate legal action row")
    _require(turn["legal_action_count"] == len(legal_ids), "legal action count mismatch")
    _require(type(turn["legal_action_count"]) is int, "legal action count is not integer")
    accepted = turn["accepted_action_id"]
    _require(accepted == actions[boundary], "accepted turn action differs from corpus")
    _require(row_ids.count(accepted) == 1, "accepted action row is not unique")
    _require(turn["accepted_prefix"] == list(actions[:boundary]), "prefix mismatch")
    expected_coordinate = {
        "request_target_boundary": boundary,
        "request_evidence_boundary": boundary,
        "request_perspective_player": actor,
        "prepared_boundary_active": True,
        "selected_coordinate_valid": True,
    }
    _require(turn["selected_coordinate"] == expected_coordinate, "turn coordinate mismatch")
    _require(turn["counterfactual_inputs_unchanged"] is True, "inputs changed")
    _require(turn["alternative_states_exactly_equal"] is True, "states diverged")
    for prefix in ("archive", "state"):
        before, after = turn[f"{prefix}_sha256_before"], turn[f"{prefix}_sha256_after"]
        _require(_is_sha256(before) and before == after, f"{prefix} input digest changed")
    for row in rows:
        _validate_row(contract, row, boundary, actor)
        if row["valid_input"] is False:
            _require(
                row["state_sha256"] == turn["state_sha256_before"],
                "invalid row did not preserve the previous retained state",
            )
    _require(
        len({row["state_sha256"] for row in rows}) == 1,
        "alternative state digests disagree",
    )
    _require(
        all(row["state_tree"] == rows[0]["state_tree"] for row in rows),
        "alternative state tree metadata disagree",
    )


def _validate_transition(contract, transition: Mapping, boundary: int, action: int) -> None:
    """Validate one chronological selected evaluation and protected acceptance."""

    _keys(transition, ("boundary", "selected_evaluation", "acceptance"), "transition")
    _require(transition["boundary"] == boundary, "transition boundary is not contiguous")
    acceptance = _keys(
        transition["acceptance"],
        contract.ACCEPTANCE_FIELDS,
        "transition acceptance",
    )
    _require(set(acceptance) == set(contract.ACCEPTANCE_FIELDS), "transition fields differ")
    required_true = (
        "accepted", "archive_consistent", "terminal_state_matches",
        "authority_advanced_once", "archive_advanced_once", "same_action_archived",
        "physical_actor_valid", "roster_mapping_valid", "action_in_range",
        "authority_action_legal", "chronology_valid", "post_actor_valid",
    )
    _require(all(acceptance[field] is True for field in required_true), "acceptance failed")
    _require(type(acceptance["returned_episode"]) is bool, "terminal flag is not boolean")
    integer_fields = (
        "pre_authority_turn", "post_authority_turn", "pre_transition_count",
        "post_transition_count", "archived_action_id", "physical_actor",
        "archive_actor", "acting_roster_player", "post_physical_actor",
        "post_archive_actor",
    )
    _require(
        all(type(acceptance[field]) is int for field in integer_fields),
        "acceptance counters/actors are not integers",
    )
    _require(
        all(0 <= acceptance[field] < 5 for field in (
            "physical_actor", "archive_actor", "acting_roster_player",
            "post_physical_actor", "post_archive_actor",
        )),
        "acceptance actor is outside five-player topology",
    )
    _require(acceptance["pre_authority_turn"] == boundary, "pre authority turn mismatch")
    _require(acceptance["pre_transition_count"] == boundary, "pre archive turn mismatch")
    _require(acceptance["post_authority_turn"] == boundary + 1, "post authority turn mismatch")
    _require(acceptance["post_transition_count"] == boundary + 1, "post archive turn mismatch")
    _require(acceptance["archived_action_id"] == action, "archived action mismatch")
    _require(acceptance["physical_actor"] == acceptance["archive_actor"], "pre actor mismatch")
    _require(
        acceptance["post_physical_actor"] == acceptance["post_archive_actor"],
        "post actor mismatch",
    )
    row = transition["selected_evaluation"]
    _require(row.get("selected_action_id") == action, "selected evaluation action mismatch")
    _require(row.get("valid_input") is True, "accepted selected evaluation is invalid")
    _validate_row(contract, row, boundary, int(acceptance["archive_actor"]))


def _validate_corpus(contract, game: Mapping, spec_input: Mapping) -> list[int]:
    """Bind one decoded corpus record to its signed file and canonical actions."""

    corpus = _keys(
        game["corpus_game"],
        ("path", "file_sha256", "action_count", "actions_sha256", "canonical_action_ids"),
        "corpus game",
    )
    actions = corpus["canonical_action_ids"]
    _require(isinstance(actions, list) and actions, "canonical action list is empty")
    _require(all(type(value) is int and 0 <= value < 48 for value in actions), "bad action")
    _require(corpus["action_count"] == len(actions), "corpus action count mismatch")
    _require(type(corpus["action_count"]) is int, "corpus action count is not integer")
    _require(corpus["actions_sha256"] == _actions_digest(actions), "action digest mismatch")
    _require(corpus["path"] == spec_input["label"], "corpus path label mismatch")
    _require(_is_sha256(spec_input.get("sha256")), "signed corpus hash malformed")
    _require(corpus["file_sha256"] == spec_input["sha256"], "corpus file hash mismatch")
    _require(
        type(corpus.get("game_seed")) is int and corpus["game_seed"] >= 0,
        "corpus game seed is malformed",
    )
    if game["kind"] == "preset":
        _require(corpus.get("game_index") == game["seed"], "preset index mismatch")
        _require(corpus.get("consumed_resource_matches_protected") is True, "preset trust")
    else:
        _require(corpus.get("game_seed") == game["seed"], "maximum seed mismatch")
        _require(len(actions) == 72, "maximum-history action count is not H=72")
    return actions


def _validate_game(contract, game: Mapping, expected: Mapping, spec: Mapping) -> None:
    """Validate every selected boundary, transition, and terminal relation in a game."""

    _keys(
        game,
        (
            "kind", "seed", "corpus_game", "inspection", "completion",
            "accepted_transitions", "final", "turns", "rng_contract",
            "environment_owner",
        ),
        "game",
    )
    _require((game["kind"], game["seed"]) == (expected["kind"], expected["seed"]), "game ID")
    expected_rng = (
        "runtime_key_from_game_seed"
        if game["kind"] == "preset"
        else "max_generator_reset_key"
    )
    _require(game["rng_contract"] == expected_rng, "game RNG contract mismatch")
    spec_input = spec["corpus_inputs"][game["kind"]]
    actions = _validate_corpus(contract, game, spec_input)
    transitions = game["accepted_transitions"]
    _require(len(transitions) == len(actions), "transition count differs from corpus")
    for boundary, (transition, action) in enumerate(zip(transitions, actions, strict=True)):
        _validate_transition(contract, transition, boundary, action)
        terminal = transition["acceptance"]["returned_episode"] is True
        _require(terminal == (boundary == len(actions) - 1), "terminal transition position")
    requested = list(range(len(actions))) if spec["inspect_boundaries"] is None else spec["inspect_boundaries"]
    inspection = game["inspection"]
    observed = [turn.get("boundary") for turn in game["turns"]]
    _require(inspection["requested_boundaries"] == requested, "requested boundaries mismatch")
    _require(inspection["observed_boundaries"] == requested, "observed boundaries mismatch")
    _require(inspection["missing_boundaries"] == [], "requested boundary is missing")
    _require(observed == requested and len(observed) == len(set(observed)), "turn list mismatch")
    for turn in game["turns"]:
        _validate_turn(contract, turn, actions)
        selected = next(
            row for row in turn["alternatives"]
            if row["selected_action_id"] == turn["accepted_action_id"]
        )
        _require(
            transitions[turn["boundary"]]["selected_evaluation"] == selected,
            "accepted turn row differs from transition evaluation",
        )
        _require(
            transitions[turn["boundary"]]["acceptance"]["acting_roster_player"]
            == turn["authority_certificate"]["acting_roster_player"],
            "accepted transition roster player differs from certificate",
        )
    completion = game["completion"]
    required_completion = (
        "declared_complete_corpus", "all_actions_executed", "authority_terminal",
        "archive_terminal", "terminal_matches", "final_transition_returned_episode",
        "complete",
    )
    _require(all(completion.get(field) is True for field in required_completion), "completion false")
    final = game["final"]
    _require(type(final["transition_count"]) is int, "final count is not integer")
    _require(final["transition_count"] == len(actions), "final count mismatch")
    for field in ("archive_sha256", "retained_state_sha256", "authority_sha256", "rng_sha256"):
        _require(_is_sha256(final.get(field)), f"bad {field}")


def validate_signed_spec(contract, spec: Mapping) -> None:
    """Validate the signed game/profile request before trusting its projection."""

    _keys(
        spec,
        (
            "attempt_id", "preset_seeds", "max_seeds", "preset_corpus",
            "max_corpus", "corpus_inputs",
            "requested_games", "inspect_boundaries", "mcvp_enabled",
            "worker_protocol",
        ),
        "signed specification",
    )
    _require(
        set(spec) == {
            "attempt_id", "preset_seeds", "max_seeds", "preset_corpus",
            "max_corpus", "corpus_inputs", "requested_games",
            "inspect_boundaries", "mcvp_enabled", "worker_protocol",
        },
        "signed specification has unknown fields",
    )
    _require(isinstance(spec["attempt_id"], str) and spec["attempt_id"], "attempt ID")
    _require(type(spec["mcvp_enabled"]) is bool, "MCVP profile must be boolean")
    for field in ("preset_seeds", "max_seeds"):
        values = spec[field]
        _require(
            isinstance(values, list)
            and all(type(value) is int and value >= 0 for value in values)
            and len(values) == len(set(values)),
            f"invalid {field}",
        )
    expected = [
        {"kind": kind, "seed": seed}
        for kind, values in (
            ("preset", spec["preset_seeds"]), ("max", spec["max_seeds"])
        )
        for seed in values
    ]
    _require(spec["requested_games"] == expected and bool(expected), "game request mismatch")
    requested_kinds = {game["kind"] for game in expected}
    _require(set(spec["corpus_inputs"]) == requested_kinds, "corpus input set mismatch")
    for kind, record in spec["corpus_inputs"].items():
        _require(
            set(record) == {"path", "label", "sha256", "size_bytes"}
            and isinstance(record["path"], str)
            and isinstance(record["label"], str)
            and _is_sha256(record["sha256"])
            and type(record["size_bytes"]) is int
            and record["size_bytes"] >= 0,
            f"malformed signed {kind} corpus input",
        )
        _require(
            spec[f"{kind}_corpus"] == record["path"]
            and contract.path_label(Path(record["path"])) == record["label"],
            f"signed {kind} corpus path/label mismatch",
        )
    protocol = spec["worker_protocol"]
    _require(
        set(protocol) == {
            "supervisor_pid", "capability_sha256", "temporary_root",
            "spec_path", "child_result", "progress",
        }
        and type(protocol["supervisor_pid"]) is int
        and protocol["supervisor_pid"] > 0
        and _is_sha256(protocol["capability_sha256"])
        and all(isinstance(protocol[field], str) and protocol[field]
                for field in ("temporary_root", "spec_path", "child_result", "progress")),
        "signed worker protocol is malformed",
    )
    boundaries = spec["inspect_boundaries"]
    _require(
        boundaries is None
        or (
            isinstance(boundaries, list)
            and boundaries == sorted(boundaries)
            and len(boundaries) == len(set(boundaries))
            and all(type(value) is int and value >= 0 for value in boundaries)
        ),
        "inspected boundary request is not canonical",
    )


def _manifest_coordinate(manifest: Mapping) -> dict[str, object]:
    """Reconstruct exactly the fields hashed by ``build_manifest``."""

    fields = (
        "executable_files", "git", "host", "jaxmarl", "python_resolution",
        "expected_module_owners", "corpus_labels",
    )
    coordinate = {field: manifest[field] for field in fields}
    _require(
        manifest.get("coordinate_sha256") == _json_digest(coordinate),
        "serialized manifest coordinate digest mismatch",
    )
    return coordinate


def _validate_serialized_manifest(manifest: Mapping, role: str) -> None:
    """Recompute full-file partitions around the hashed executable coordinate."""

    required = (
        "files", "executable_files", "narrative_files", "role", "invocation",
        "observed_unix_ns", "coordinate_sha256",
    )
    value = _keys(manifest, required, "serialized manifest")
    coordinate_fields = {
        "executable_files", "git", "host", "jaxmarl", "python_resolution",
        "expected_module_owners", "corpus_labels",
    }
    post_fields = (
        {"post_import_resolution_observation"}
        if role == "worker_post_scan"
        else set()
    )
    _require(
        set(value) == set(required) | coordinate_fields | post_fields,
        "serialized manifest fields differ",
    )
    _require(value["role"] == role, "serialized manifest role mismatch")
    _require(
        isinstance(value["invocation"], list)
        and all(isinstance(item, str) for item in value["invocation"]),
        "manifest invocation is malformed",
    )
    _require(
        type(value["observed_unix_ns"]) is int and value["observed_unix_ns"] > 0,
        "manifest timestamp is malformed",
    )
    files = value["files"]
    _require(isinstance(files, dict) and files, "manifest files are absent")
    for label, record in files.items():
        _require(isinstance(label, str) and label, "manifest file label is malformed")
        _require(
            isinstance(record, dict)
            and set(record) == {"sha256", "size_bytes", "categories"}
            and _is_sha256(record["sha256"])
            and type(record["size_bytes"]) is int
            and record["size_bytes"] >= 0
            and isinstance(record["categories"], list)
            and record["categories"] == sorted(set(record["categories"]))
            and all(isinstance(category, str) and category
                    for category in record["categories"]),
            "manifest file record is malformed",
        )
    executable = {
        label: record for label, record in files.items()
        if not label.endswith(".md") or "consumed_corpus" in record["categories"]
    }
    narrative = {
        label: record for label, record in files.items()
        if label.endswith(".md") and "consumed_corpus" not in record["categories"]
    }
    _require(value["executable_files"] == executable, "executable file partition mismatch")
    _require(value["narrative_files"] == narrative, "narrative file partition mismatch")


def _validate_manifest_corpora(spec: Mapping, manifest: Mapping) -> None:
    """Bind the manifest's ordered corpus labels to the signed game request."""

    kinds = list(dict.fromkeys(game["kind"] for game in spec["requested_games"]))
    expected = [spec["corpus_inputs"][kind]["label"] for kind in kinds]
    _require(manifest["corpus_labels"] == expected, "manifest corpus labels differ")


def _validate_runtime(runtime: object, manifest: Mapping) -> None:
    """Validate the measured JAX device/version coordinate shape."""

    value = _keys(
        runtime,
        ("jax", "jaxlib", "backend", "devices", "device_count", "x64_enabled"),
        "runtime environment",
    )
    _require(
        all(isinstance(value[field], str) and value[field]
            for field in ("jax", "jaxlib", "backend")),
        "runtime version/backend field is malformed",
    )
    _require(
        isinstance(value["devices"], list)
        and all(isinstance(device, str) and device for device in value["devices"])
        and type(value["device_count"]) is int
        and value["device_count"] == len(value["devices"])
        and value["device_count"] > 0
        and type(value["x64_enabled"]) is bool,
        "runtime device topology mismatch",
    )
    versions = manifest["host"]["distribution_versions"]
    _require(
        value["jax"] == versions["jax"]
        and value["jaxlib"] == versions["jaxlib"],
        "runtime JAX versions differ from pre-import manifest",
    )
    _require(value["backend"] in {"cpu", "gpu", "tpu"}, "unknown JAX backend")


def _validate_owner_map(contract, owners: object, manifest: Mapping) -> None:
    """Validate one imported-module map against exact manifested files."""

    value = _keys(owners, ("modules", "sha256"), "module owners")
    _require(set(value) == {"modules", "sha256"}, "owner map has unknown fields")
    _require(isinstance(value["modules"], dict), "owner modules are not an object")
    _require(
        _is_sha256(value["sha256"])
        and value["sha256"] == _json_digest(value["modules"]),
        "owner digest mismatch",
    )
    executable = manifest["executable_files"]
    for name, record in value["modules"].items():
        _require(isinstance(name, str) and name, "owned module name is malformed")
        _require(
            isinstance(record, dict)
            and set(record) == {"path", "label", "sha256"},
            "owned module record is malformed",
        )
        label = record["label"]
        _require(label in executable, "owned module is outside executable manifest")
        _require(record["sha256"] == executable[label]["sha256"], "owner hash mismatch")
        _require(contract.path_label(Path(record["path"])) == label, "owner path mismatch")
    for name, label in manifest["expected_module_owners"].items():
        _require(value["modules"].get(name, {}).get("label") == label, "owner map mismatch")


def validate_worker_result(
    contract,
    spec: Mapping,
    result: Mapping,
    expected_manifest: Mapping,
    expected_spec_sha256: str,
) -> dict[str, object]:
    """Recompute the complete positive worker-result contract without JAX."""

    required = (
        "schema", "status", "attempt_id", "scope", "mcvp_enabled", "signed_spec",
        "spec_sha256", "requested_inspected_boundaries", "runtime_environment",
        "worker_manifest_pre_import", "worker_manifest_post_scan",
        "module_owners_pre_scan", "module_owners_post_scan",
        "executable_manifest_unchanged", "narrative_manifest_unchanged",
        "summary", "corpora", "games",
    )
    _keys(result, required, "worker result")
    _require(set(result) == set(required), "worker result has unknown fields")
    validate_signed_spec(contract, spec)
    expected_coordinate = _manifest_coordinate(expected_manifest)
    expected_manifest_sha256 = expected_manifest["coordinate_sha256"]
    _validate_manifest_corpora(spec, expected_manifest)
    _require(
        _is_sha256(expected_manifest_sha256) and _is_sha256(expected_spec_sha256),
        "expected provenance digest is malformed",
    )
    _require(result["schema"] == contract.SCHEMA, "result schema mismatch")
    _require(result["signed_spec"] == spec, "result signed specification mismatch")
    _require(result["spec_sha256"] == expected_spec_sha256, "result spec digest mismatch")
    _require(result["attempt_id"] == spec["attempt_id"], "attempt ID mismatch")
    _require(result["mcvp_enabled"] is spec["mcvp_enabled"], "MCVP profile mismatch")
    _require(
        result["scope"] == "untimed finite-corpus candidate diagnostic",
        "result scope is not the exact diagnostic boundary",
    )
    _require(result["executable_manifest_unchanged"] is True, "executable drift flag")
    _require(type(result["narrative_manifest_unchanged"]) is bool, "narrative drift flag")
    _require(result["requested_inspected_boundaries"] == spec["inspect_boundaries"], "boundary request mismatch")
    _validate_runtime(result["runtime_environment"], expected_manifest)
    for key in ("worker_manifest_pre_import", "worker_manifest_post_scan"):
        expected_role = (
            "worker_pre_import" if key.endswith("pre_import") else "worker_post_scan"
        )
        _validate_serialized_manifest(result[key], expected_role)
        _require(result[key]["coordinate_sha256"] == expected_manifest_sha256, "manifest mismatch")
        _require(
            _manifest_coordinate(result[key]) == expected_coordinate,
            "worker manifest coordinate fields differ from supervisor",
        )
    contract.manifest_stability.validate_post_runtime_pair(
        result["worker_manifest_pre_import"], result["worker_manifest_post_scan"],
        contract.path_label, contract.sha256_file,
    )
    for key in ("module_owners_pre_scan", "module_owners_post_scan"):
        _validate_owner_map(contract, result[key], result["worker_manifest_pre_import"])
    pre_modules = result["module_owners_pre_scan"]["modules"]
    post_modules = result["module_owners_post_scan"]["modules"]
    _require(
        all(post_modules.get(name) == record for name, record in pre_modules.items()),
        "imported module ownership changed during scan",
    )
    _require(
        result["narrative_manifest_unchanged"]
        is (
            result["worker_manifest_pre_import"]["narrative_files"]
            == result["worker_manifest_post_scan"]["narrative_files"]
        ),
        "narrative manifest flag mismatch",
    )
    expected_games = spec["requested_games"]
    games = result["games"]
    _require(len(games) == len(expected_games), "game count mismatch")
    for game, expected in zip(games, expected_games, strict=True):
        _validate_game(contract, game, expected, spec)
        environment_owner = game["environment_owner"]
        module_name = "jaxmarl.environments.hanabi.hanabi"
        _require(environment_owner.get("module") == module_name, "environment owner module")
        _require(environment_owner.get("class") == "HanabiEnv", "environment owner class")
        owner_record = post_modules.get(module_name)
        _require(owner_record is not None, "environment owner absent from module map")
        _require(
            all(environment_owner.get(field) == owner_record[field]
                for field in ("path", "label", "sha256")),
            "environment class/module ownership mismatch",
        )
    _require(result["corpora"] == [game["corpus_game"] for game in games], "corpora projection mismatch")
    summary = contract.summarize_games(games)
    _require(result["summary"] == summary, "summary is stale or inconsistent")
    expected_status = contract.SUCCESS_STATUS if summary["positive_evidence_gate_passed"] else contract.FAILURE_STATUS
    _require(result["status"] == expected_status, "status does not follow summary")
    return summary


def validate_progress(contract, progress: Mapping) -> None:
    """Validate progress counters and list/count naming before each write."""

    required = (
        "schema", "status", "sequence", "attempt_id", "completed_legal_alternatives",
        "completed_boundaries", "pending_game_count", "manifest_sha256",
        "completed_legal_alternative_coordinates", "completed_boundary_coordinates",
    )
    _keys(progress, required, "progress")
    allowed = set(required) | {
        "event", "coordinate", "partial", "completed_game_results", "failure",
    }
    _require(set(progress) <= allowed, "progress has unknown fields")
    _require(progress["schema"] == contract.PROGRESS_SCHEMA, "progress schema mismatch")
    _require(_is_sha256(progress["manifest_sha256"]), "progress manifest digest")
    _require(isinstance(progress["attempt_id"], str) and progress["attempt_id"], "progress attempt")
    for field in ("sequence", "completed_legal_alternatives", "completed_boundaries", "pending_game_count"):
        _require(type(progress[field]) is int and progress[field] >= 0, f"bad progress {field}")
    status = progress["status"]
    valid_status = status in {"started", "running", "worker_complete", "failed"}
    _require(valid_status and ((status == "failed") == ("failure" in progress)), "progress status/failure fields differ")
    partial = progress.get("partial")
    alternatives = progress["completed_legal_alternative_coordinates"]
    boundaries = progress["completed_boundary_coordinates"]
    _require(isinstance(alternatives, list) and isinstance(boundaries, list), "progress coordinates")
    _require(len(alternatives) == progress["completed_legal_alternatives"], "alternative count/list mismatch")
    _require(len(boundaries) == progress["completed_boundaries"], "boundary count/list mismatch")
    alt_keys = [
        (item.get("kind"), item.get("seed"), item.get("boundary"), item.get("selected_action_id"))
        for item in alternatives if isinstance(item, dict)
    ]
    boundary_keys = [
        (item.get("kind"), item.get("seed"), item.get("boundary"))
        for item in boundaries if isinstance(item, dict)
    ]
    _require(len(alt_keys) == len(alternatives) == len(set(alt_keys)), "alternative coordinates")
    _require(len(boundary_keys) == len(boundaries) == len(set(boundary_keys)), "boundary coordinates")
    completed_events = len(alternatives) + len(boundaries)
    expected_sequence = completed_events + (1 if status == "worker_complete" else 0)
    _require(progress["sequence"] == expected_sequence, "progress sequence mismatch")
    if progress.get("event") == "legal_alternative_complete":
        _require(bool(alternatives) and progress.get("coordinate") == alternatives[-1], "last alternative coordinate mismatch")
    elif progress.get("event") == "boundary_accepted":
        _require(bool(boundaries) and progress.get("coordinate") == boundaries[-1], "last boundary coordinate mismatch")
    if partial and "prior_inspected_turns" in partial:
        turns = partial["prior_inspected_turns"]
        _require(isinstance(turns, list), "prior inspected turns must be a list")
        _require(partial.get("completed_inspected_turn_count") == len(turns), "turn count mismatch")
        if progress.get("event") == "legal_alternative_complete":
            current = partial.get("current_turn", {})
            rows = current.get("rows", [])
            _require(current.get("completed_legal_alternatives") == len(rows), "current row count mismatch")
            _require(
                current.get("completed_legal_alternatives", 0)
                + current.get("pending_legal_alternatives", 0)
                == current.get("legal_action_count"),
                "current legal progress partition mismatch",
            )
    _failure_validation.validate_checkpoint_semantics(
        contract,
        progress,
        (_validate_certificate, _validate_row, _validate_turn, _validate_transition),
    )
    if status == "worker_complete":
        _require(progress["pending_game_count"] == 0, "complete progress has pending games")
        _require(isinstance(progress.get("completed_game_results"), list), "games absent")
    if status == "failed":
        failure = progress.get("failure")
        validate_failure(contract, failure)
        _require(failure["attempt_id"] == progress["attempt_id"], "failure attempt mismatch")
        prior = failure.get("partial_progress")
        _require(isinstance(prior, dict), "failed progress lacks its exact partial")
        projected = {key: value for key, value in progress.items() if key != "failure"}
        projected.update({"status": prior.get("status"), "sequence": prior.get("sequence")})
        _require(projected == prior, "failed progress is not the exact partial projection")
        expected_sequence = prior["sequence"] - (prior["status"] == "worker_complete")
        _require(progress["sequence"] == expected_sequence, "failed progress sequence mismatch")


def validate_relayed_progress(contract, spec: Mapping, progress: Mapping) -> None:
    """Validate a private/public relay against its complete signed game request."""

    validate_signed_spec(contract, spec)
    validate_progress(contract, progress)
    _failure_validation.validate_relayed_checkpoint(
        contract, spec, progress, _validate_game
    )


def validate_completed_progress(contract, progress: Mapping, result: Mapping) -> None:
    """Cross-check final progress against the exact persisted result projection."""

    validate_progress(contract, progress)
    _require(progress["status"] == "worker_complete", "progress is not complete")
    _require(progress["attempt_id"] == result["attempt_id"], "progress attempt mismatch")
    _require(
        progress["manifest_sha256"]
        == result["worker_manifest_pre_import"]["coordinate_sha256"],
        "progress manifest mismatch",
    )
    alternatives = [
        {
            "kind": game["kind"], "seed": game["seed"],
            "boundary": turn["boundary"],
            "selected_action_id": row["selected_action_id"],
        }
        for game in result["games"]
        for turn in game["turns"]
        for row in turn["alternatives"]
    ]
    boundaries = [
        {"kind": game["kind"], "seed": game["seed"], "boundary": boundary}
        for game in result["games"]
        for boundary in range(game["corpus_game"]["action_count"])
    ]
    _require(
        progress["completed_legal_alternative_coordinates"] == alternatives,
        "completed alternative coordinates differ from result",
    )
    _require(
        progress["completed_boundary_coordinates"] == boundaries,
        "completed boundary coordinates differ from result",
    )
    _require(progress["completed_game_results"] == result["games"], "progress games differ")


def validate_failure(contract, failure: Mapping) -> None:
    """Validate the common strict worker/controller failure envelope."""

    _failure_validation.validate_failure(
        contract,
        failure,
        require=_require,
        keys=_keys,
        is_sha256=_is_sha256,
        validate_progress=lambda value: validate_progress(contract, value),
        validate_manifest=_validate_serialized_manifest,
        manifest_coordinate=_manifest_coordinate,
        recurse=lambda value: validate_failure(contract, value),
    )
