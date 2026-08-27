"""Total, import-light schemas for finalist benchmark evidence.

The worker is never an authority for its own contract.  Every successful
payload is checked against the supervisor-owned identity, literal catalogue,
source manifest, and (for fixture workers) an independent file observation.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import statistics
from typing import Any


AUTHORITY_FIELDS = (
    "boundary", "topology_valid", "num_players", "hand_size", "action_count",
    "physical_actor_valid", "physical_actor", "archive_actor",
    "roster_mapping_valid", "acting_roster_player", "validator_roster_player",
    "authority_turn", "archive_transition_count", "chronology_valid", "authority_terminal",
    "archive_terminal", "raw_authority_mask_0_48", "validator_accepted_mask_0_47",
    "legal_action_ids_numeric_order", "action_set_matches_validator", "certificate_valid",
)
ACCEPTANCE_FIELDS = (
    "accepted", "physical_actor_valid", "physical_actor", "archive_actor",
    "roster_mapping_valid", "acting_roster_player", "action_in_range",
    "authority_action_legal", "chronology_valid", "pre_authority_turn", "post_authority_turn",
    "pre_transition_count", "post_transition_count", "post_physical_actor",
    "post_archive_actor", "post_actor_valid", "authority_advanced_once",
    "archive_advanced_once", "same_action_archived", "archived_action_id",
    "returned_episode", "terminal_state_matches", "archive_consistent",
)
GAME_FIELDS = (
    "kind", "seed", "action_count", "actions_sha256", "accepted_transitions",
    "corpus_action_count", "traversal_complete_through_boundary",
    "corpus_fully_traversed", "final",
)
REPAIR_TABLES = (
    "grounded_repair_valid", "grounded_allowed_identity_mask",
    "grounded_excluded_identity_mask",
)
REPAIR_FIELDS = (
    "role", "available_from_boundary", "target_boundary", "selected_action_id",
    "card_id", "card_birth_boundary", "identity", "identity_bit",
    "target_boundary_exact", "card_born_by_repair_cut", "same_generation",
    "unrepaired_generation_id", "repaired_generation_id", "unrepaired_raw_authority_mask_0_48",
    "raw_authority_mask_matches_unrepaired", "selected_action_remains_authority_legal",
    "repair_tables", "repaired_authority_certificate", "certificate_valid",
    "unrepaired_state_reused",
)
REPAIR_TABLE_FIELDS = (
    "certificate_valid", "non_repair_archive_leaves_exact",
    "repair_table_full_equality", "repair_table_prefix_equality",
    "actual_changed_repair_tables", "permitted_repair_tables", "exact_singleton_dense_suffix",
)
PRESET_RELATIVE = Path("src/obl/obl_train/conventions/h_group/profiler/data/"
                       "preset_game_corpus_v1.json")
MAX_RELATIVE = Path("prototypes/hsm-realtime/validation/max-history-corpus/corpus.json")


def canonical_digest(value: Any) -> str:
    """Hash one JSON value with the benchmark's canonical encoding."""
    encoded = json.dumps(
        value, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()
    return hashlib.sha256(encoded).hexdigest()

def _mapping(value: Any) -> dict[str, Any]:
    """Return a mapping or an empty sentinel without raising."""
    return value if isinstance(value, dict) else {}

def _sequence(value: Any) -> list[Any]:
    """Return a list or an empty sentinel without raising."""
    return value if isinstance(value, list) else []

def _sha(value: Any) -> bool:
    """Return whether value is one canonical lowercase SHA-256."""
    return isinstance(value, str) and len(value) == 64 and all(
        character in "0123456789abcdef" for character in value
    )

def _number(value: Any, *, positive: bool = False) -> bool:
    """Return whether value is a finite real with an optional positive bound."""
    valid = type(value) in (int, float) and math.isfinite(value)
    return valid and (not positive or value > 0)

def _integer(value: Any, expected: int | None = None) -> bool:
    """Return whether value is an exact integer and optional expected value."""
    return type(value) is int and (expected is None or value == expected)

def _exact_keys(errors: list[str], path: str, value: Any, expected) -> dict:
    """Require one mapping with an exact field set and return a safe mapping."""
    row = _mapping(value)
    if not isinstance(value, dict) or set(row) != set(expected):
        errors.append(path + ".field_set")
    return row

def _all_true(errors: list[str], path: str, value: Any, names) -> dict:
    """Require exact named booleans and return a safe mapping."""
    row = _mapping(value)
    for name in names:
        if row.get(name) is not True:
            errors.append(f"{path}.{name}")
    return row

def _manifest_label(repo: Path, path: Path) -> str:
    """Project a source path into the manifest's stable label domain."""
    try:
        return str(path.relative_to(repo))
    except ValueError:
        return f"external:{path}"

def _source_actions(payload, context, corpus_name, errors) -> list[int]:
    """Read only the supervisor-owned manifested corpus and return seed zero."""
    repo = Path(context["repo"]).resolve()
    relative = PRESET_RELATIVE if corpus_name == "preset" else MAX_RELATIVE
    expected_path = (repo / relative).resolve()
    row = _mapping(_mapping(payload.get("corpora")).get(corpus_name))
    prefix = f"corpora.{corpus_name}"
    try:
        observed_path = Path(row.get("path", "")).resolve()
    except (OSError, TypeError, ValueError):
        observed_path = Path("/__invalid_fixture_corpus_path__")
    if observed_path != expected_path:
        errors.append(prefix + ".path")
        return []
    hashes = _mapping(
        _mapping(payload.get("source_provenance_before")).get("sha256")
    )
    manifested = hashes.get(_manifest_label(repo, expected_path))
    if manifested != row.get("sha256") or not _sha(manifested):
        errors.append(prefix + ".source_manifest_sha256")
        return []
    try:
        raw = expected_path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != manifested:
            errors.append(prefix + ".file_sha256")
            return []
        source = json.loads(raw)
        if corpus_name == "preset":
            actions = source[0]
        else:
            game = next(row for row in source["games"] if row["game_seed"] == 0)
            if (
                source.get("status") != "AUTHORITY_VALIDATED_MAX_HISTORY_CORPUS"
                or source.get("topology") != {"num_players": 5, "hand_size": 4}
                or source.get("expected_action_count") != 72
                or game.get("action_count") != 72
                or game.get("last_selected_boundary") != 71
                or game.get("final_transition_count") != 72
                or game.get("terminal") is not True
            ):
                errors.append(prefix + ".identity")
            actions = game["canonical_action_ids"]
        if not isinstance(actions, list) or not all(type(item) is int for item in actions):
            raise ValueError("actions are not an integer list")
        return actions
    except (OSError, ValueError, KeyError, TypeError, StopIteration, json.JSONDecodeError):
        errors.append(prefix + ".source_schema")
        return []

def _validate_corpora(payload, contract_value, context, errors) -> dict[str, list[int]]:
    """Bind exact corpus identities, bytes, consumption, and source actions."""
    corpora = _exact_keys(errors, "corpora", payload.get("corpora"), ("preset", "max"))
    selected = _sequence(contract_value.get("selected_roles"))
    current = _sequence(contract_value.get("current_envelopes"))
    needs = {
        "preset": any(role != "b71" for role in selected) or bool(current),
        "max": "b71" in selected,
    }
    actions = {}
    for name in ("preset", "max"):
        expected_fields = (
            ("path", "sha256", "consumed", "corpus_id", "corpus_version")
            if name == "preset" else ("path", "sha256", "consumed")
        )
        row = _exact_keys(errors, f"corpora.{name}", corpora.get(name), expected_fields)
        if row.get("consumed") is not needs[name]:
            errors.append(f"corpora.{name}.consumed")
        if not _sha(row.get("sha256")):
            errors.append(f"corpora.{name}.sha256")
        if name == "preset" and (
            row.get("corpus_id") != "willflame_hgroup_level1_5p_v1"
            or not _integer(row.get("corpus_version"), 1)
        ):
            errors.append("corpora.preset.identity")
        actions[name] = _source_actions(payload, context, name, errors)
    return actions

def _validate_authority_certificate(value, boundary, path, errors) -> dict:
    """Recompute every serialized raw-authority certificate equation."""
    row = _exact_keys(errors, path, value, AUTHORITY_FIELDS)
    raw = _sequence(row.get("raw_authority_mask_0_48"))
    accepted = _sequence(row.get("validator_accepted_mask_0_47"))
    legal = _sequence(row.get("legal_action_ids_numeric_order"))
    masks = (
        len(raw) == 49 and len(accepted) == 48
        and all(type(bit) is int and bit in (0, 1) for bit in raw + accepted)
        and raw[-1:] == [0]
    )
    expected_legal = [index for index, bit in enumerate(raw[:48]) if bit] if masks else []
    actor = (
        _integer(row.get("physical_actor")) and _integer(row.get("archive_actor"))
        and row.get("physical_actor") == row.get("archive_actor")
        and 0 <= row["physical_actor"] < 5
    )
    roster = (
        _integer(row.get("acting_roster_player"))
        and _integer(row.get("validator_roster_player"))
        and row.get("acting_roster_player") == row.get("validator_roster_player")
        and 0 <= row["acting_roster_player"] < 5
    )
    equations = {
        "boundary": _integer(row.get("boundary"), boundary),
        "topology_valid": row.get("topology_valid") is True,
        "topology": _integer(row.get("num_players"), 5)
        and _integer(row.get("hand_size"), 4),
        "action_count": _integer(row.get("action_count"), 49),
        "physical_actor_valid": row.get("physical_actor_valid") is True and actor,
        "roster_mapping_valid": row.get("roster_mapping_valid") is True and roster,
        "turn": _integer(row.get("authority_turn"), boundary),
        "archive_count": _integer(row.get("archive_transition_count"), boundary),
        "chronology_valid": row.get("chronology_valid") is True,
        "preterminal": row.get("authority_terminal") is False
        and row.get("archive_terminal") is False,
        "mask_shape": masks,
        "legal_ids": legal == expected_legal,
        "accepted_mask": accepted == raw[:48] if masks else False,
        "action_set_matches_validator": row.get("action_set_matches_validator") is True,
    }
    for name, valid in equations.items():
        if not valid:
            errors.append(f"{path}.{name}")
    if row.get("certificate_valid") is not all(equations.values()):
        errors.append(path + ".certificate_valid")
    return row

def _validate_acceptance(value, certificate, action, boundary, terminal, path, errors):
    """Recompute every accepted-transition pre/post and action equation."""
    row = _exact_keys(errors, path, value, ACCEPTANCE_FIELDS)
    truths = (
        "accepted", "physical_actor_valid", "roster_mapping_valid",
        "action_in_range", "authority_action_legal", "chronology_valid",
        "post_actor_valid", "authority_advanced_once", "archive_advanced_once",
        "same_action_archived", "terminal_state_matches", "archive_consistent",
    )
    _all_true(errors, path, row, truths)
    equations = {
        "physical_actor": _integer(row.get("physical_actor"), certificate.get("physical_actor")),
        "archive_actor": _integer(row.get("archive_actor"), certificate.get("archive_actor")),
        "acting_roster_player": _integer(
            row.get("acting_roster_player"), certificate.get("acting_roster_player")
        ),
        "pre_authority_turn": _integer(row.get("pre_authority_turn"), boundary),
        "post_authority_turn": _integer(row.get("post_authority_turn"), boundary + 1),
        "pre_transition_count": _integer(row.get("pre_transition_count"), boundary),
        "post_transition_count": _integer(row.get("post_transition_count"), boundary + 1),
        "post_actor": _integer(row.get("post_physical_actor"))
        and _integer(row.get("post_archive_actor"))
        and row.get("post_physical_actor") == row.get("post_archive_actor")
        and 0 <= row["post_physical_actor"] < 5
        and 0 <= row["post_archive_actor"] < 5,
        "archived_action_id": _integer(row.get("archived_action_id"), action),
        "returned_episode": row.get("returned_episode") is terminal,
    }
    for name, valid in equations.items():
        if not valid:
            errors.append(f"{path}.{name}")

def _expected_game_counts(contract_value, contract) -> dict[str, int]:
    """Derive exact consumed counts from the supervisor-owned role contract."""
    selected = _sequence(contract_value.get("selected_roles"))
    current = _sequence(contract_value.get("current_envelopes"))
    preset_boundaries = [
        contract.selected_role_contract(role)["boundary"]
        for role in selected if role != "b71"
    ]
    if current:
        preset_boundaries.append(3)
    result = {}
    if preset_boundaries:
        result["preset_seed_0"] = max(preset_boundaries) + 1
    if "b71" in selected:
        result["max_seed_0"] = 72
    return result

def _validate_game(name, value, expected_count, source_actions, errors):
    """Validate one exact corpus prefix and its authority transition chain."""
    path = f"authority_game_evidence.{name}"
    row = _exact_keys(errors, path, value, GAME_FIELDS)
    kind = "preset" if name == "preset_seed_0" else "max"
    transitions = _sequence(row.get("accepted_transitions"))
    count = row.get("action_count")
    full = expected_count == len(source_actions)
    equations = {
        "kind": row.get("kind") == kind,
        "seed": _integer(row.get("seed"), 0),
        "action_count": _integer(count, expected_count) and count == len(transitions),
        "corpus_action_count": _integer(
            row.get("corpus_action_count"), len(source_actions)
        ),
        "actions_sha256": row.get("actions_sha256")
        == canonical_digest(source_actions),
        "traversal_complete": _integer(
            row.get("traversal_complete_through_boundary"), expected_count - 1
        ),
        "corpus_fully_traversed": row.get("corpus_fully_traversed") is full,
    }
    for field, valid in equations.items():
        if not valid:
            errors.append(f"{path}.{field}")
    final = _exact_keys(
        errors, path + ".final", row.get("final"),
        ("authority_terminal", "archive_terminal", "transition_count", "terminal_matches"),
    )
    terminal = full
    if not (
        final.get("authority_terminal") is terminal
        and final.get("archive_terminal") is terminal
        and final.get("terminal_matches") is True
        and _integer(final.get("transition_count"), expected_count)
    ):
        errors.append(path + ".final.equations")
    for boundary, transition in enumerate(transitions):
        item_path = f"{path}.accepted_transitions[{boundary}]"
        item = _exact_keys(
            errors, item_path, transition,
            ("boundary", "action_id", "authority_certificate", "acceptance_evidence"),
        )
        action = source_actions[boundary] if boundary < len(source_actions) else None
        certificate = _validate_authority_certificate(
            item.get("authority_certificate"), boundary,
            item_path + ".authority_certificate", errors,
        )
        if not _integer(item.get("boundary"), boundary) or not _integer(
            item.get("action_id"), action
        ):
            errors.append(item_path + ".boundary_or_action")
        if action not in _sequence(certificate.get("legal_action_ids_numeric_order")):
            errors.append(item_path + ".action_legality")
        ended = terminal and boundary == expected_count - 1
        _validate_acceptance(
            item.get("acceptance_evidence"), certificate, action, boundary, ended,
            item_path + ".acceptance_evidence", errors,
        )
    return row

def _validate_coordinate_evidence(role, row, literal, path, errors):
    """Bind selected workload facts to the retained coordinate certificate."""
    coordinate = _mapping(row.get("coordinate_evidence"))
    required_true = (
        "archive_unchanged", "incremental_matches_full_rebuild_semantics_and_state",
        "full_rebuild_semantic_fields_exact", "full_rebuild_retained_state_exact",
    )
    _all_true(errors, path + ".coordinate_evidence", coordinate, required_true)
    sha_names = (
        "archive_sha256_before", "archive_sha256_after", "incoming_state_sha256",
        "incremental_state_sha256", "full_rebuild_state_sha256",
        "incremental_semantic_state_projection_sha256",
        "full_rebuild_semantic_state_projection_sha256",
    )
    if not all(_sha(coordinate.get(name)) for name in sha_names):
        errors.append(path + ".coordinate_evidence.sha256")
    if coordinate.get("archive_sha256_before") != coordinate.get("archive_sha256_after"):
        errors.append(path + ".coordinate_evidence.archive_digest")
    if coordinate.get("incremental_state_sha256") != coordinate.get(
        "full_rebuild_state_sha256"
    ):
        errors.append(path + ".coordinate_evidence.state_digest")
    if coordinate.get("incremental_semantic_state_projection_sha256") != coordinate.get(
        "full_rebuild_semantic_state_projection_sha256"
    ):
        errors.append(path + ".coordinate_evidence.projection_digest")
    facts = {
        "boundary": literal["boundary"],
        "incremental_used_full_rebuild": literal["used_full_rebuild"],
        "full_rebuild_used": literal["used_full_rebuild"],
        "historical_pass_count": literal["historical_pass_count"],
        "solved_root_count": literal["solved_root_count"],
    }
    for name, expected in facts.items():
        observed = coordinate.get(name)
        if type(observed) is not type(expected) or observed != expected:
            errors.append(path + f".coordinate_evidence.{name}")

def _validate_repair(role, value, transition, contract, path, errors):
    """Recompute every represented repaired-lane numeric and list equation."""
    row = _exact_keys(errors, path, value, REPAIR_FIELDS)
    cut = contract.REPAIR_CUTS[role]
    authority = _validate_authority_certificate(
        row.get("repaired_authority_certificate"), 51,
        path + ".repaired_authority_certificate", errors,
    )
    identity = row.get("identity")
    bit = (1 << identity) if type(identity) is int and 0 <= identity < 25 else None
    numeric = {
        "role": row.get("role") == role,
        "available_from_boundary": _integer(row.get("available_from_boundary"), cut),
        "target_boundary": _integer(row.get("target_boundary"), 51),
        "selected_action_id": _integer(
            row.get("selected_action_id"), transition.get("action_id")
        ),
        "card_id": type(row.get("card_id")) is int
        and 0 <= row.get("card_id") < 60,
        "card_birth_boundary": type(row.get("card_birth_boundary")) is int
        and 0 <= row.get("card_birth_boundary") <= cut,
        "identity": bit is not None,
        "identity_bit": _integer(row.get("identity_bit"), bit),
        "generation": _integer(row.get("unrepaired_generation_id"))
        and _integer(row.get("repaired_generation_id"))
        and row.get("unrepaired_generation_id") == row.get("repaired_generation_id"),
        "raw_mask": row.get("unrepaired_raw_authority_mask_0_48")
        == authority.get("raw_authority_mask_0_48")
        == _mapping(transition.get("authority_certificate")).get(
            "raw_authority_mask_0_48"
        ),
        "legal": row.get("selected_action_id") in _sequence(
            authority.get("legal_action_ids_numeric_order")
        ),
    }
    for name, valid in numeric.items():
        if not valid:
            errors.append(path + f".{name}")
    derived_true = {
        "target_boundary_exact": numeric["target_boundary"],
        "card_born_by_repair_cut": numeric["card_birth_boundary"],
        "same_generation": numeric["generation"],
        "raw_authority_mask_matches_unrepaired": numeric["raw_mask"],
        "selected_action_remains_authority_legal": numeric["legal"],
        "unrepaired_state_reused": True,
    }
    for name, expected in derived_true.items():
        if row.get(name) is not expected:
            errors.append(path + f".{name}")
    tables = _exact_keys(
        errors, path + ".repair_tables", row.get("repair_tables"),
        REPAIR_TABLE_FIELDS,
    )
    for field in ("repair_table_full_equality", "repair_table_prefix_equality"):
        values = _mapping(tables.get(field))
        if set(values) != set(REPAIR_TABLES) or not all(
            values.get(name) is True for name in REPAIR_TABLES
        ):
            errors.append(path + f".repair_tables.{field}")
    permitted = _sequence(tables.get("permitted_repair_tables"))
    changed = _sequence(tables.get("actual_changed_repair_tables"))
    table_valid = (
        permitted == list(REPAIR_TABLES)
        and changed == list(REPAIR_TABLES[:2])
        and tables.get("non_repair_archive_leaves_exact") is True
        and tables.get("exact_singleton_dense_suffix") is True
    )
    if not table_valid or tables.get("certificate_valid") is not table_valid:
        errors.append(path + ".repair_tables.certificate")
    expected_certificate = all(numeric.values()) and table_valid and all(
        row.get(name) is value for name, value in derived_true.items()
    ) and authority.get("certificate_valid") is True
    if row.get("certificate_valid") is not expected_certificate:
        errors.append(path + ".certificate_valid")

def _validate_selected(payload, contract_value, games, contract, errors):
    """Bind every selected role to literal work, authority, and accepted prefix."""
    selected = _sequence(contract_value.get("selected_roles"))
    evidence = _exact_keys(
        errors, "selected_role_evidence", payload.get("selected_role_evidence"), selected
    )
    for role in selected:
        path = f"selected_role_evidence.{role}"
        selected_fields = (
            "coordinate_evidence", "authority_certificate", "workload_contract",
            "selected_action_id", "accepted_prefix", "accepted_prefix_sha256",
        ) + (("repair_certificate",) if role in contract.REPAIR_CUTS else ())
        row = _exact_keys(errors, path, evidence.get(role), selected_fields)
        literal = contract.selected_role_contract(role)
        game_name = "max_seed_0" if literal["corpus_kind"] == "max" else "preset_seed_0"
        transitions = _sequence(_mapping(games.get(game_name)).get("accepted_transitions"))
        boundary = literal["boundary"]
        transition = transitions[boundary] if boundary < len(transitions) else {}
        if not _integer(row.get("selected_action_id"), _mapping(transition).get("action_id")):
            errors.append(path + ".selected_action_id")
        raw_prefix = row.get("accepted_prefix")
        prefix = _sequence(raw_prefix)
        expected_prefix = [
            _mapping(item).get("action_id") for item in transitions[:boundary]
        ]
        if not isinstance(raw_prefix, list) or not all(
            type(action) is int for action in raw_prefix
        ) or prefix != expected_prefix or row.get(
            "accepted_prefix_sha256"
        ) != canonical_digest(expected_prefix):
            errors.append(path + ".accepted_prefix")
        authority = _mapping(row.get("authority_certificate"))
        if role not in contract.REPAIR_CUTS and authority != _mapping(
            _mapping(transition).get("authority_certificate")
        ):
            errors.append(path + ".authority_certificate")
        work = _mapping(row.get("workload_contract"))
        if (
            canonical_digest(work.get("expected")) != canonical_digest(literal)
            or work.get("matches") is not True
            or work.get("mismatches") != []
            or work.get("expected_facts_are_literal_not_candidate_generated") is not True
        ):
            errors.append(path + ".workload_contract")
        observed = _mapping(work.get("observed"))
        for name, expected in literal.items():
            if name == "role":
                continue
            if name == "current_work" and expected is None:
                continue
            if canonical_digest(observed.get(name)) != canonical_digest(expected):
                errors.append(path + f".workload_contract.observed.{name}")
        _validate_coordinate_evidence(role, row, literal, path, errors)
        if role in contract.REPAIR_CUTS:
            if authority != _mapping(
                _mapping(row.get("repair_certificate")).get(
                    "repaired_authority_certificate"
                )
            ):
                errors.append(path + ".repaired_authority_certificate")
            _validate_repair(
                role, row.get("repair_certificate"), _mapping(transition),
                contract, path + ".repair_certificate", errors,
            )

def _validate_fixture(payload, identity, contract, context) -> list[str]:
    """Validate a fixture success against supervisor-owned bytes and contract."""
    errors = []
    expected = _mapping(identity.get("fixture_contract"))
    actual = payload.get("fixture_contract")
    campaign = identity.get("campaign")
    try:
        canonical = contract.fixture_contract(campaign)
    except (KeyError, TypeError, ValueError):
        canonical = None
        errors.append("identity.campaign")
    digest = canonical_digest(actual) if isinstance(actual, dict) else None
    expected_digest = canonical_digest(expected)
    if actual != expected or expected != canonical:
        errors.append("fixture_contract")
    if digest != identity.get("fixture_contract_sha256") or digest != expected_digest:
        errors.append("fixture_contract_sha256")
    for name in ("selected_roles", "current_envelopes", "historical_envelopes"):
        if not isinstance(expected.get(name), list):
            errors.append(f"fixture_contract.{name}")
    counts = {
        "selected_role_count": len(_sequence(expected.get("selected_roles"))),
        "current_envelope_count": len(_sequence(expected.get("current_envelopes"))),
        "historical_envelope_count": len(_sequence(expected.get("historical_envelopes"))),
    }
    for name, value in counts.items():
        if not _integer(payload.get(name), value):
            errors.append(name)
    observation = _mapping(context.get("fixture_observation"))
    if (
        observation.get("sha256") != payload.get("fixture_sha256")
        or observation.get("byte_length") != payload.get("fixture_byte_length")
        or type(payload.get("fixture_byte_length")) is not int
        or observation.get("path") != identity.get("fixture_output_path")
        or not _sha(observation.get("sha256"))
        or type(observation.get("byte_length")) is not int
        or observation.get("byte_length", 0) <= 0
    ):
        errors.append("fixture_file_observation")
    source_actions = _validate_corpora(payload, expected, context, errors)
    expected_counts = _expected_game_counts(expected, contract)
    games = _exact_keys(
        errors, "authority_game_evidence", payload.get("authority_game_evidence"),
        expected_counts,
    )
    for name, count in expected_counts.items():
        kind = "preset" if name.startswith("preset") else "max"
        _validate_game(name, games.get(name), count, source_actions[kind], errors)
    _validate_selected(payload, expected, games, contract, errors)
    return errors

def _field_claims(payload, contract) -> list[str]:
    """Recompute detailed result equality maps and every summary conjunction."""
    errors = []
    coordinate = _mapping(payload.get("coordinate"))
    prefix = "post_timing_validation" if payload.get("worker_role") == "timing" else "parity"
    value = _mapping(payload.get(prefix))
    interface = coordinate.get("interface")
    if interface in ("scalar", "batch"):
        expected = list(contract.SCALAR_FIELDS) if interface == "scalar" else [
            name for name in contract.BATCH_FIELDS if name != "downstream_slot_count"
        ]
        fields = _mapping(value.get("field_equality"))
        fields_exact = set(fields) == set(expected) and all(
            fields.get(name) is True for name in expected
        )
        if not fields_exact:
            errors.append(prefix + ".field_equality")
        truths = ["retained_state_exact"]
        if interface == "batch":
            truths.extend((
                "downstream_slot_count_exact", "archive_lanes_exactly_unchanged",
                "per_lane_role_order_exact", "scatter_contract_exact",
            ))
            roles = _sequence(coordinate.get("lane_roles"))
            if value.get("observed_lane_roles") != roles or value.get(
                "expected_lane_roles"
            ) != roles:
                errors.append(prefix + ".lane_roles")
        summary = fields_exact and all(value.get(name) is True for name in truths)
        if value.get("all_named_fields_exact") is not fields_exact:
            errors.append(prefix + ".all_named_fields_exact")
        if value.get("matches") is not summary or not summary:
            errors.append(prefix + ".matches")
    elif interface == "current_envelope":
        invalid = coordinate.get("scenario") == "current_rank_181_invalid"
        names = ["complete_fold_tree_exact"]
        if invalid:
            names.append("literal_invalid_fold_exact")
        elif payload.get("worker_role") == "parity":
            names.append("dense_semantic_fields_exact")
        if not all(value.get(name) is True for name in names):
            errors.append(prefix + ".current_truth")
        if invalid:
            literal = {
                "valid_input": False, "satisfiable": False,
                "universal_rule_violation_all_false": True, "final_follow": False,
                "final_violation": False, "universal_final_violation": False,
                "rectangle_count": -1, "scan_cost": -1, "backend_id": -1,
            }
            if value.get("literal_invalid_fold_expected") != literal or value.get(
                "literal_invalid_fold_observed"
            ) != literal or value.get("literal_expectation_not_candidate_generated") is not True:
                errors.append(prefix + ".literal_invalid_fold")
        if value.get("matches") is not True:
            errors.append(prefix + ".matches")
    elif interface == "historical_envelope":
        names = ["complete_compilation_tree_exact"]
        if payload.get("worker_role") == "parity":
            names.append("derived_relations_exact")
            fields = _mapping(value.get("stage_zero_field_equality"))
            exact = set(fields) == set(contract.STAGE_ZERO_FIELDS) and all(
                fields.get(name) is True for name in contract.STAGE_ZERO_FIELDS
            )
            if not exact:
                errors.append(prefix + ".stage_zero_field_equality")
            if value.get("stage_zero_exact") is not exact:
                errors.append(prefix + ".stage_zero_exact")
            names.append("stage_zero_exact")
        if value.get("matches") is not True or not all(
            value.get(name) is True for name in names
        ):
            errors.append(prefix + ".historical_truth")
    else:
        errors.append("coordinate.interface")
    return errors

def _percentile(samples: list[float], quantile: float) -> float:
    """Independently recompute the declared linear empirical percentile."""
    ordered = sorted(samples)
    position = (len(ordered) - 1) * quantile
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return ordered[lower] * (1 - fraction) + ordered[upper] * fraction

def _validate_timing_statistics(payload, identity, errors):
    """Recompute samples, statistics, deadline counts, and call equations."""
    measurement = _mapping(payload.get("measurement"))
    warmups = identity.get("requested_warmups")
    repetitions = identity.get("requested_repetitions")
    deadline = identity.get("requested_deadline_seconds")
    width = _mapping(payload.get("coordinate")).get("width")
    if type(warmups) is not int or warmups < 0:
        errors.append("identity.requested_warmups")
        warmups = -1
    if type(repetitions) is not int or repetitions < 2:
        errors.append("identity.requested_repetitions")
        repetitions = -1
    if not _number(deadline, positive=True):
        errors.append("identity.requested_deadline_seconds")
        deadline = math.inf
    observed_controls = [payload.get(name) for name in (
        "requested_warmups", "requested_repetitions", "requested_deadline_seconds",
    )]
    if canonical_digest(observed_controls) != canonical_digest(
        [warmups, repetitions, deadline]
    ):
        errors.append("requested_timing_controls")
    first = measurement.get("first_postcompile_seconds")
    raw_warm = measurement.get("warmup_whole_call_samples_seconds")
    raw_samples = measurement.get("warmed_whole_call_samples_seconds")
    warm, samples = _sequence(raw_warm), _sequence(raw_samples)
    if not _number(first, positive=True):
        errors.append("measurement.first_postcompile_seconds")
    if not isinstance(raw_warm, list) or len(warm) != warmups or not all(
        _number(value, positive=True) for value in warm
    ):
        errors.append("measurement.warmup_whole_call_samples_seconds")
    if not isinstance(raw_samples, list) or len(samples) != repetitions or not all(
        _number(value, positive=True) for value in samples
    ):
        errors.append("measurement.warmed_whole_call_samples_seconds")
        return
    equations = {
        "first_postcompile_attempt_count": 1,
        "first_postcompile_success_count": 1,
        "first_postcompile_failure_count": 0,
        "first_postcompile_completed": True,
        "first_postcompile_attempt_deadline_exceeded": first >= deadline,
        "first_postcompile_deadline_exceeded": first >= deadline,
        "warmup_attempt_count": warmups, "warmup_success_count": warmups,
        "warmup_failure_count": 0, "measurement_attempt_count": repetitions,
        "measurement_success_count": repetitions, "measurement_failure_count": 0,
        "warmed_sample_count": repetitions,
        "warmup_deadline_exceedance_count": sum(value >= deadline for value in warm),
        "measured_deadline_exceedance_count": sum(value >= deadline for value in samples),
        "total_candidate_call_attempt_count": 1 + warmups + repetitions,
        "total_candidate_call_success_count": 1 + warmups + repetitions,
        "total_candidate_call_failure_count": 0,
        "total_completed_call_deadline_exceedance_count": int(first >= deadline)
        + sum(value >= deadline for value in warm + samples),
    }
    throughput = [width / value for value in samples]
    equations.update({
        "warmed_whole_call_p50_seconds": _percentile(samples, 0.50),
        "warmed_whole_call_p95_seconds": _percentile(samples, 0.95),
        "warmed_whole_call_p99_seconds": _percentile(samples, 0.99),
        "warmed_whole_call_maximum_seconds": max(samples),
        "warmed_whole_call_mean_seconds": statistics.fmean(samples),
        "warmed_whole_call_variance_seconds_squared": statistics.pvariance(samples),
        "throughput_semantic_lanes_per_second_samples": throughput,
        "throughput_semantic_lanes_per_second_p50": _percentile(throughput, 0.50),
        "throughput_semantic_lanes_per_second_minimum": min(throughput),
        "deadline_seconds": deadline,
    })
    for name, expected in equations.items():
        if canonical_digest(measurement.get(name)) != canonical_digest(expected):
            errors.append(f"measurement.{name}")
    literals = {
        "percentile_method": "linear interpolation at (n-1)*q",
        "descriptive_tail_only": True,
        "whole_call_latency_never_divided_by_width": True,
        "pre_turn_inputs_reused_for_all_calls": True,
        "timed_outputs_released_before_next_call": True,
        "per_call_hard_timeout_implemented": False,
    }
    for name, expected in literals.items():
        observed = measurement.get(name)
        if type(observed) is not type(expected) or observed != expected:
            errors.append(f"measurement.{name}")

def _validate_timing(payload, identity, contract) -> list[str]:
    """Validate one complete successful timing result."""
    errors = _field_claims(payload, contract)
    _validate_timing_statistics(payload, identity, errors)
    measurement = _mapping(payload.get("measurement"))
    records = _sequence(measurement.get("excluded_post_timing_validation_calls"))
    if len(records) != 2 or not all(
        isinstance(row, dict)
        and _number(row.get("execution_seconds"), positive=True)
        and _number(row.get("transfer_seconds"))
        and row.get("transfer_seconds") >= 0
        for row in records
    ):
        errors.append("measurement.excluded_post_timing_validation_calls")
    digests = [measurement.get(name) for name in (
        "first_validation_full_output_sha256", "second_validation_full_output_sha256",
        "post_timing_validation_output_sha256",
    )]
    if not all(_sha(value) for value in digests) or len(set(digests)) != 1:
        errors.append("measurement.repeat_output_digests")
    if measurement.get("outputs_stable_across_excluded_validation_calls") is not True:
        errors.append("measurement.outputs_stable_across_excluded_validation_calls")
    coordinate = _mapping(payload.get("coordinate"))
    if payload.get("parallel_execution_claim") is not False or payload.get(
        "parallel_width"
    ) is not None or not _integer(coordinate.get("width")) or not _integer(
        payload.get("semantic_width"), coordinate.get("width")
    ):
        errors.append("serial_width_claim")
    interface = coordinate.get("interface")
    if interface in ("scalar", "batch"):
        workload = _mapping(_mapping(payload.get("workload_contract")).get("workload_validation"))
        _all_true(errors, "workload_contract.workload_validation", workload, (
            "matches", "exact_scatter_order",
            "expected_facts_are_literal_not_candidate_generated",
        ))
    elif interface in ("current_envelope", "historical_envelope"):
        try:
            expected = contract.envelope_workload_contract(
                interface, coordinate.get("scenario")
            )
        except (KeyError, TypeError, ValueError):
            errors.append("workload_contract.coordinate")
        else:
            workload = _exact_keys(
                errors, "workload_contract", payload.get("workload_contract"), expected
            )
            for name, value in expected.items():
                if type(workload.get(name)) is not type(value) or workload.get(name) != value:
                    errors.append(f"workload_contract.{name}")
    return errors

def _validate_comparator(payload, contract) -> list[str]:
    """Validate parity/protected ordering, digest, and nested truth claims."""

    errors = _field_claims(payload, contract) if payload.get("worker_role") == "parity" else []
    role = payload.get("worker_role")
    order_field = (
        "candidate_executed_before_comparator_in_this_worker"
        if role == "parity"
        else "candidate_executed_before_protected_comparator_in_this_worker"
    )
    if payload.get(order_field) is not True:
        errors.append(order_field)
    if payload.get("timing_worker_output_matches") is not True:
        errors.append("timing_worker_output_matches")
    if role == "protected":
        parity = _mapping(payload.get("parity"))
        truths = (
            "matches", "public_follow_violation_exact", "timing_worker_output_matches",
            "protected_timing_is_not_candidate_performance_evidence",
        )
        _all_true(errors, "parity", parity, truths)
        if not _integer(
            parity.get("lane_count"), _mapping(payload.get("coordinate")).get("width")
        ):
            errors.append("parity.lane_count")
        if parity.get("timing_worker_validation_output_sha256") != payload.get(
            "timing_worker_validation_output_sha256"
        ) or parity.get("protected_worker_candidate_output_sha256") != payload.get(
            "comparator_candidate_output_sha256"
        ):
            errors.append("parity.digest_relationship")
    return errors


def _validate_success(payload, identity, contract, context) -> list[str]:
    """Dispatch one already-common-validated successful payload."""
    if payload.get("failures") != []:
        return ["failures"]
    role = identity.get("worker_role")
    if role == "fixture":
        return _validate_fixture(payload, identity, contract, context)
    if role == "timing":
        return _validate_timing(payload, identity, contract)
    if role in ("parity", "protected"):
        return _validate_comparator(payload, contract)
    return ["worker_role"]


def validate_success_payload(payload, identity, contract, context) -> list[str]:
    """Return errors for arbitrary JSON without ever raising."""
    try:
        if not isinstance(payload, dict) or not isinstance(identity, dict):
            return ["root_object"]
        return _validate_success(payload, identity, contract, _mapping(context))
    except Exception as error:  # Totality is part of the evidence contract.
        return [f"schema_validator_exception.{type(error).__name__}"]


def _measurement_summary(timing, contract) -> dict[str, Any]:
    """Independently recompute the aggregate's raw-timing projection."""
    measured = [
        _mapping(row.get("measurement")) for row in timing
        if _mapping(row).get("status") == contract.TIMING_MEASURED
    ]
    maxima = [
        row.get("warmed_whole_call_maximum_seconds") for row in measured
        if _number(row.get("warmed_whole_call_maximum_seconds"), positive=True)
    ]
    return {
        "successful_timing_coordinate_count": len(measured),
        "first_postcompile_deadline_exceedance_count": sum(
            row.get("first_postcompile_deadline_exceeded") is True for row in measured
        ),
        "warmup_deadline_exceedance_count": sum(
            row.get("warmup_deadline_exceedance_count", 0) for row in measured
            if type(row.get("warmup_deadline_exceedance_count", 0)) is int
        ),
        "measured_deadline_exceedance_count": sum(
            row.get("measured_deadline_exceedance_count", 0) for row in measured
            if type(row.get("measured_deadline_exceedance_count", 0)) is int
        ),
        "observed_maximum_warmed_whole_call_seconds": max(maxima, default=None),
        "serial_reference_only": True,
        "parallel_execution_evidence": False,
    }


def _validate_aggregate_workers(payload, contract, controls, errors):
    """Revalidate retained worker controls, claims, and attached coordinates."""

    progress = _mapping(payload.get("worker_progress"))
    expected_contract = payload.get("fixture_contract")
    expected_digest = payload.get("fixture_contract_sha256")
    for role in contract.WORKER_ROLES:
        for index, value in enumerate(_sequence(progress.get(role))):
            row = _mapping(value)
            identity = _mapping(row.get("identity"))
            prefix = f"worker_progress.{role}[{index}]"
            if (
                identity.get("campaign") != payload.get("campaign")
                or identity.get("fixture_contract") != expected_contract
                or identity.get("fixture_contract_sha256") != expected_digest
            ):
                errors.append(prefix + ".fixture_plan_identity")
            if role == "timing":
                for name, expected in controls.items():
                    if identity.get(name) != expected or row.get(name) != expected:
                        errors.append(prefix + f".{name}")
                errors.extend(
                    prefix + "." + name
                    for name in _validate_timing(row, identity, contract)
                )
            elif role in ("parity", "protected"):
                errors.extend(
                    prefix + "." + name
                    for name in _validate_comparator(row, contract)
                )
    timing = _sequence(progress.get("timing"))
    parity = {
        _mapping(_mapping(row).get("identity")).get("coordinate_id"): row
        for row in _sequence(progress.get("parity"))
    }
    protected = {
        _mapping(_mapping(row).get("identity")).get("coordinate_id"): row
        for row in _sequence(progress.get("protected"))
    }
    expected_coordinates = [
        {
            "identity": _mapping(row).get("identity"),
            "timing": row,
            "post_timing_parity": parity.get(
                _mapping(_mapping(row).get("identity")).get("coordinate_id")
            ),
            "post_parity_protected_public": protected.get(
                _mapping(_mapping(row).get("identity")).get("coordinate_id")
            ),
        }
        for row in timing
    ]
    if payload.get("coordinates") != expected_coordinates:
        errors.append("coordinates")


def _validate_aggregate(payload, contract) -> list[str]:
    """Reject vacuous plans and recompute aggregate timing/control projections."""

    errors = []
    profiles = payload.get("profiles")
    coordinates = payload.get("requested_coordinates")
    if not isinstance(profiles, list) or not profiles:
        errors.append("profiles.nonempty")
    if not isinstance(coordinates, list) or not coordinates:
        errors.append("requested_coordinates.nonempty")
    controls = {
        "requested_warmups": payload.get("warmups"),
        "requested_repetitions": payload.get("repetitions"),
        "requested_deadline_seconds": payload.get("deadline_seconds"),
    }
    if type(controls["requested_warmups"]) is not int or controls[
        "requested_warmups"
    ] < 0:
        errors.append("warmups")
    if type(controls["requested_repetitions"]) is not int or controls[
        "requested_repetitions"
    ] < 2:
        errors.append("repetitions")
    if not _number(controls["requested_deadline_seconds"], positive=True):
        errors.append("deadline_seconds")
    progress = _mapping(payload.get("worker_progress"))
    timing = _sequence(progress.get("timing"))
    _validate_aggregate_workers(payload, contract, controls, errors)
    if canonical_digest(payload.get("measurement_summary")) != canonical_digest(
        _measurement_summary(timing, contract)
    ):
        errors.append("measurement_summary")
    fixture_contract = payload.get("fixture_contract")
    if not isinstance(fixture_contract, dict) or payload.get(
        "fixture_contract_sha256"
    ) != canonical_digest(fixture_contract):
        errors.append("fixture_contract_sha256")
    if payload.get("fixture_workers") != _sequence(progress.get("fixture")):
        errors.append("fixture_workers")
    summaries = _mapping(payload.get("role_completion"))
    for role in ("fixture", "timing", "parity"):
        row = _mapping(summaries.get(role))
        if row.get("planned", 0) <= 0 or row.get("complete") is not True:
            errors.append(f"role_completion.{role}.nonvacuous")
    return errors


def validate_aggregate_payload(payload, contract) -> list[str]:
    """Return deep aggregate errors for arbitrary JSON without raising."""

    try:
        if not isinstance(payload, dict):
            return ["root_object"]
        return _validate_aggregate(payload, contract)
    except Exception as error:  # Totality is part of the evidence contract.
        return [f"aggregate_schema_validator_exception.{type(error).__name__}"]
