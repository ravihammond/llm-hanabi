"""Import-light benchmark catalogue and evidence contract.

This module contains no JAX imports.  The launcher, workers, fixture builder,
and independent reviewers share these exact coordinate and field definitions.
"""

from __future__ import annotations

from typing import Any


CANDIDATE_ID = "integrated-streaming-finalist"
SCHEMA_VERSION = 5
SUPPORTED_WIDTHS = (1, 2, 4, 8)
PROFILES = ("off", "on")
WORKER_ROLES = ("fixture", "timing", "parity", "protected")

FIXTURE_READY = "FIXTURE_READY"
TIMING_MEASURED = "MEASURED_NONQUALIFYING_SERIAL_REFERENCE"
PARITY_CONFIRMED = "SCALAR_OR_COMPONENT_PARITY_CONFIRMED"
PROTECTED_CONFIRMED = "PROTECTED_PUBLIC_PARITY_CONFIRMED"
FAILED = "FAILED_DIAGNOSTIC"
RUNNING = "RUNNING_INCOMPLETE"
AGGREGATE_MEASURED = (
    "MEASURED_NONQUALIFYING_SERIAL_REFERENCE_PENDING_INDEPENDENT_REVIEW"
)

SCALAR_FIELDS = (
    "follows", "violates", "valid_input", "action_valid", "protocol_valid",
    "chronology_exact", "direct_context_valid", "accepted_complete",
    "historical_valid", "historical_complete", "current_complete",
    "compact_complete", "plan_complete", "used_full_rebuild",
    "solved_root_count", "historical_pass_count", "current_rectangle_count",
    "current_scan_cost", "current_backend_id",
)

BATCH_FIELDS = (
    "follows", "violates", "valid_input", "failure_bits", "execution_active",
    "request_action_valid", "semantic_scheduled", "downstream_slot_count",
    "protocol_valid", "chronology_exact", "direct_context_valid",
    "accepted_complete", "historical_valid", "historical_complete",
    "current_complete", "compact_complete", "plan_complete", "final_complete",
    "used_full_rebuild", "solved_root_count", "historical_pass_count",
    "current_rectangle_count", "current_scan_cost", "current_backend_id",
)

STAGE_ZERO_FIELDS = (
    "satisfiable", "universal_final_violation", "universal_rule_violation",
    "within_capacity", "valid_input",
)

SELECTED_ROLES = (
    "b0", "b1", "b3", "b18", "b51", "b71",
    "repair_q0", "repair_qmid", "repair_q46",
)

REPAIR_CUTS = {"repair_q0": 0, "repair_qmid": 25, "repair_q46": 46}
REPAIR_SOLVED_ROOTS = {"repair_q0": 52, "repair_qmid": 27, "repair_q46": 6}

SELECTED_ROLE_CONTRACTS = {
    "b0": ("preset", 0, 0, 0, False, 1),
    "b1": ("preset", 0, 1, 1, False, 2),
    "b3": ("preset", 0, 3, 2, False, 4),
    "b18": ("preset", 0, 18, 2, False, 5),
    "b51": ("preset", 0, 51, 2, False, 5),
    "b71": ("max", 0, 71, 2, False, 5),
    "repair_q0": ("preset", 0, 51, 2, True, 52),
    "repair_qmid": ("preset", 0, 51, 2, True, 27),
    "repair_q46": ("preset", 0, 51, 2, True, 6),
}

CURRENT_ENVELOPES = (
    "current_scalar_empty", "current_scan_319", "current_scan_320",
    "current_scan_321", "current_pair_balanced", "current_rank_180",
    "current_rank_181_invalid",
)

HISTORICAL_ENVELOPES = tuple(
    f"historical_pair_rank_{rank}" for rank in (1, 2, 3, 8, 9, 16, 17, 41, 42)
) + (
    "historical_scan_511",
    "historical_scan_512",
    "historical_scan_513",
)

CURRENT_WORKLOAD_CASES = {
    "current_scalar_empty": (0, 0, True, 0),
    "current_scan_319": (7, 319, True, 1),
    "current_scan_320": (7, 320, True, 1),
    "current_scan_321": (7, 321, True, 2),
    "current_pair_balanced": (10, 480, True, 2),
    "current_rank_180": (180, 8_640, True, 2),
    "current_rank_181_invalid": (181, 8_688, False, -1),
}
HISTORICAL_WORKLOAD_CASES = {
    **{f"historical_pair_rank_{rank}": (rank, rank * 48, False)
       for rank in (1, 2, 3, 8, 9, 16, 17, 41, 42)},
    **{f"historical_scan_{cost}": (42, cost, cost <= 512)
       for cost in (511, 512, 513)},
}


def envelope_workload_contract(interface: str, scenario: str) -> dict[str, Any]:
    """Return supervisor-owned private-envelope workload facts."""
    common = {"synthetic": True, "reachable_selected_turn_claim": False}
    if interface == "current_envelope":
        rank, scan, valid, backend = CURRENT_WORKLOAD_CASES[scenario]
        return {
            **common, "rank": rank, "requested_scan_cost": scan,
            "expected_valid": valid, "expected_backend_id": backend,
        }
    if interface == "historical_envelope":
        rank, scan, axis = HISTORICAL_WORKLOAD_CASES[scenario]
        return {
            **common, "rank": rank, "requested_scan_cost": scan,
            "axis_backend_expected": axis,
        }
    raise ValueError(f"interface {interface} has no envelope workload contract")

def _coordinate(
    interface: str,
    scenario: str,
    width: int,
    roles: tuple[str, ...],
    *,
    category: str,
    permutation_family: str | None = None,
    rotation: int | None = None,
) -> dict[str, Any]:
    """Build one immutable JSON-safe coordinate description."""

    if width not in SUPPORTED_WIDTHS and interface in ("scalar", "batch"):
        raise ValueError(f"unsupported selected width {width}")
    if len(roles) != width:
        raise ValueError("role count must equal semantic width")
    topology = {
        "scalar": "scalar_selected_action_reference",
        "batch": "serial_compacted_lax_map_reference",
        "current_envelope": "private_current_backend_scalar",
        "historical_envelope": "private_historical_backend_scalar",
    }[interface]
    result = {
        "interface": interface,
        "scenario": scenario,
        "category": category,
        "width": width,
        "semantic_width": width,
        "parallel_width": None,
        "lane_roles": list(roles),
        "execution_topology": topology,
        "parallel_execution_claim": False,
    }
    if interface == "batch":
        result["scatter_contract"] = {
            "expected_lane_roles": list(roles),
            "permutation_family": permutation_family,
            "rotation": rotation,
        }
    return result

def _selected_coordinates() -> list[dict[str, Any]]:
    """Return scalar, homogeneous, divergent, and repair coordinates."""

    rows = [
        _coordinate("scalar", role, 1, (role,), category="selected_reference")
        for role in SELECTED_ROLES
    ]
    for role in ("b0", "b71"):
        rows.extend(
            _coordinate(
                "batch",
                f"homogeneous_{role}",
                width,
                (role,) * width,
                category="homogeneous_serial_batch",
            )
            for width in SUPPORTED_WIDTHS
        )
    for role in ("b51", *REPAIR_CUTS):
        rows.append(
            _coordinate(
                "batch",
                f"homogeneous_{role}",
                1,
                (role,),
                category="width_one_scalar_batch_parity",
            )
        )
    divergent = SELECTED_ROLES
    for width in (2, 4, 8):
        roles = tuple(divergent[index] for index in range(width))
        rows.append(
            _coordinate(
                "batch",
                "divergent_roles",
                width,
                roles,
                category="heterogeneous_serial_batch",
            )
        )
        alternating = tuple(("b0", "b51")[index % 2] for index in range(width))
        rows.append(
            _coordinate(
                "batch",
                "alternating_history",
                width,
                alternating,
                category="heterogeneous_serial_batch",
            )
        )
        repair = tuple(
            ("repair_q0", "repair_qmid", "repair_q46", "b51")[index % 4]
            for index in range(width)
        )
        rows.append(
            _coordinate(
                "batch",
                "repair_mix",
                width,
                repair,
                category="heterogeneous_serial_batch",
            )
        )
    adversarial = (
        "b0",
        "b3",
        "b18",
        "b51",
        "b71",
        "repair_q0",
        "repair_qmid",
        "repair_q46",
    )
    for rotation in range(len(adversarial)):
        roles = adversarial[rotation:] + adversarial[:rotation]
        rows.append(
            _coordinate(
                "batch",
                f"adversarial_cycle_{rotation}",
                8,
                roles,
                category="cyclic_scatter_probe",
                permutation_family="selected_adversarial_eight",
                rotation=rotation,
            )
        )
    return rows

def _envelope_coordinates() -> list[dict[str, Any]]:
    """Return current and historical private-backend hard envelopes."""

    current = [
        _coordinate(
            "current_envelope", name, 1, (name,), category="synthetic_backend"
        )
        for name in CURRENT_ENVELOPES
    ]
    historical = [
        _coordinate(
            "historical_envelope", name, 1, (name,), category="synthetic_backend"
        )
        for name in HISTORICAL_ENVELOPES
    ]
    return [*current, *historical]

def coordinates(campaign: str) -> list[dict[str, Any]]:
    """Return the exact ordered coordinate set for one named campaign."""

    selected = _selected_coordinates()
    if campaign == "smoke":
        return [selected[0], selected[9]]
    if campaign == "selected":
        return selected
    if campaign == "canonical":
        return [*selected, *_envelope_coordinates()]
    raise ValueError(f"unknown campaign {campaign}")

def coordinate_id(profile: str, row: dict[str, Any]) -> str:
    """Return a stable filename-safe identity for one profile coordinate."""

    if profile not in PROFILES:
        raise ValueError(f"unsupported profile {profile}")
    return f"{profile}-{row['interface']}-{row['scenario']}-w{row['width']}"

def selected_role_contract(role: str) -> dict[str, Any]:
    """Return literal authority and work facts owned by one selected role."""

    kind, seed, boundary, passes, rebuilt, roots = SELECTED_ROLE_CONTRACTS[role]
    expected = {
        "role": role,
        "corpus_kind": kind,
        "seed": seed,
        "boundary": boundary,
        "historical_pass_count": passes,
        "used_full_rebuild": rebuilt,
        "solved_root_count": roots,
    }
    if role == "b0":
        expected["current_work"] = {
            "rectangle_count": 0,
            "scan_cost": 0,
            "backend_id": 0,
        }
    if role in REPAIR_CUTS:
        expected["repair_available_from_boundary"] = REPAIR_CUTS[role]
    return expected

def validate_role_observation(role: str, observed: dict[str, Any]) -> dict[str, Any]:
    """Compare candidate observations with literal role-owned work facts."""

    expected = selected_role_contract(role)
    fields = (
        "corpus_kind",
        "seed",
        "boundary",
        "historical_pass_count",
        "used_full_rebuild",
        "solved_root_count",
    )
    mismatches = [name for name in fields if observed.get(name) != expected[name]]
    current = expected.get("current_work")
    if current is not None and observed.get("current_work") != current:
        mismatches.append("current_work")
    cut = expected.get("repair_available_from_boundary")
    if cut is not None and observed.get("repair_available_from_boundary") != cut:
        mismatches.append("repair_available_from_boundary")
    return {
        "expected": expected,
        "observed": observed,
        "matches": not mismatches,
        "mismatches": mismatches,
        "expected_facts_are_literal_not_candidate_generated": True,
    }

def _sha(value: Any) -> bool:
    """Return whether a value is one canonical SHA-256 string."""
    return isinstance(value, str) and len(value) == 64 and all(
        character in "0123456789abcdef" for character in value
    )

def _true_fields(errors: list[str], prefix: str, value: Any, names) -> None:
    """Append paths for every absent or non-true mapping field."""
    row = value if isinstance(value, dict) else {}
    if not isinstance(value, dict):
        errors.append(prefix)
    for name in names:
        if row.get(name) is not True:
            errors.append(f"{prefix}.{name}")

def _validate_authority_games(payload: dict[str, Any]) -> list[str]:
    """Validate every accepted transition and authority certificate."""
    errors = []
    games = payload.get("authority_game_evidence")
    if not isinstance(games, dict):
        return ["authority_game_evidence"]
    for game_name, game in games.items():
        transitions = game.get("accepted_transitions", [])
        if game.get("action_count") != len(transitions):
            errors.append(f"authority_game_evidence.{game_name}.action_count")
        if not _sha(game.get("actions_sha256")):
            errors.append(f"authority_game_evidence.{game_name}.actions_sha256")
        if [row.get("boundary") for row in transitions] != list(
            range(len(transitions))
        ):
            errors.append(f"authority_game_evidence.{game_name}.boundaries")
        for index, row in enumerate(transitions):
            prefix = f"authority_game_evidence.{game_name}.transition[{index}]"
            certificate = row.get("authority_certificate", {})
            _true_fields(errors, prefix + ".authority_certificate", certificate,
                         ("certificate_valid", "action_set_matches_validator"))
            raw = certificate.get("raw_authority_mask_0_48", [])
            accepted = certificate.get("validator_accepted_mask_0_47", [])
            legal = certificate.get("legal_action_ids_numeric_order", [])
            expected_legal = [number for number, bit in enumerate(raw[:48]) if bit]
            if len(raw) != 49 or raw[48] != 0 or len(accepted) != 48:
                errors.append(prefix + ".authority_certificate.mask_shape")
            if legal != expected_legal:
                errors.append(prefix + ".authority_certificate.legal_ids")
            _true_fields(errors, prefix + ".acceptance_evidence", row.get(
                "acceptance_evidence"
            ), ("accepted", "archive_consistent"))
        _true_fields(
            errors,
            f"authority_game_evidence.{game_name}.final",
            game.get("final"),
            ("terminal_matches",),
        )
    return errors

def _validate_repair_evidence(role: str, row: dict, prefix: str) -> list[str]:
    """Validate one authority-derived repaired-lane certificate."""
    errors = []
    repair = row.get("repair_certificate")
    repair_map = repair if isinstance(repair, dict) else {}
    _true_fields(
        errors,
        prefix + ".repair_certificate",
        repair,
        (
            "certificate_valid", "target_boundary_exact",
            "card_born_by_repair_cut", "same_generation",
            "raw_authority_mask_matches_unrepaired",
            "selected_action_remains_authority_legal", "unrepaired_state_reused",
        ),
    )
    tables = repair_map.get("repair_tables", {})
    tables = tables if isinstance(tables, dict) else {}
    table_names = {
        "grounded_repair_valid", "grounded_allowed_identity_mask",
        "grounded_excluded_identity_mask",
    }
    for field in ("repair_table_full_equality", "repair_table_prefix_equality"):
        facts = tables.get(field, {}) if isinstance(tables, dict) else {}
        if set(facts) != table_names or not all(facts.values()):
            errors.append(prefix + f".repair_certificate.repair_tables.{field}")
    if set(tables.get("permitted_repair_tables", [])) != table_names or not set(
        tables.get("actual_changed_repair_tables", [])
    ).issubset(table_names):
        errors.append(prefix + ".repair_certificate.repair_tables.changed_tables")
    _true_fields(
        errors, prefix + ".repair_certificate.repair_tables", tables,
        ("certificate_valid", "non_repair_archive_leaves_exact",
         "exact_singleton_dense_suffix"),
    )
    authority = repair_map.get("repaired_authority_certificate", {})
    authority = authority if isinstance(authority, dict) else {}
    _true_fields(
        errors, prefix + ".repair_certificate.repaired_authority_certificate",
        authority, ("certificate_valid", "action_set_matches_validator"),
    )
    if repair_map.get("unrepaired_raw_authority_mask_0_48") != authority.get(
        "raw_authority_mask_0_48"
    ):
        errors.append(prefix + ".repair_certificate.raw_authority_mask")
    if repair_map.get("selected_action_id") not in authority.get(
        "legal_action_ids_numeric_order", []
    ):
        errors.append(prefix + ".repair_certificate.selected_action_id")
    if repair_map.get("unrepaired_generation_id") != repair_map.get(
        "repaired_generation_id"
    ):
        errors.append(prefix + ".repair_certificate.generation_id")
    if not isinstance(repair, dict) or (
        repair_map.get("available_from_boundary") != REPAIR_CUTS[role]
        or repair_map.get("target_boundary") != 51
    ):
        errors.append(prefix + ".repair_certificate.coordinate")
    return errors

def _validate_selected_evidence(payload: dict[str, Any]) -> list[str]:
    """Validate selected authority, work, prefix, and repair certificates."""
    errors = []
    fixture = payload.get("fixture_contract") or {}
    selection = fixture.get("selected_roles", [])
    evidence = payload.get("selected_role_evidence")
    if not isinstance(evidence, dict) or set(evidence) != set(selection):
        return ["selected_role_evidence.role_set"]
    for role in selection:
        row = evidence[role]
        prefix = f"selected_role_evidence.{role}"
        _true_fields(
            errors,
            prefix + ".authority_certificate",
            row.get("authority_certificate"),
            ("certificate_valid", "action_set_matches_validator"),
        )
        work = row.get("workload_contract")
        _true_fields(
            errors,
            prefix + ".workload_contract",
            work,
            ("matches", "expected_facts_are_literal_not_candidate_generated"),
        )
        literal = selected_role_contract(role)
        if not isinstance(work, dict) or work.get("expected") != literal:
            errors.append(prefix + ".workload_contract.expected")
        observed = work.get("observed", {}) if isinstance(work, dict) else {}
        for name, value in literal.items():
            if name in ("role", "current_work", "repair_available_from_boundary"):
                continue
            if observed.get(name) != value:
                errors.append(prefix + f".workload_contract.observed.{name}")
        if literal.get("current_work") is not None and (
            observed.get("current_work") != literal["current_work"]
        ):
            errors.append(prefix + ".workload_contract.observed.current_work")
        if (work or {}).get("mismatches") != []:
            errors.append(prefix + ".workload_contract.mismatches")
        accepted_prefix = row.get("accepted_prefix")
        if not _sha(row.get("accepted_prefix_sha256")):
            errors.append(prefix + ".accepted_prefix_sha256")
        if not isinstance(accepted_prefix, list) or not all(
            type(action) is int for action in accepted_prefix
        ) or len(accepted_prefix) != literal["boundary"]:
            errors.append(prefix + ".accepted_prefix_length")
        if role in REPAIR_CUTS:
            errors.extend(_validate_repair_evidence(role, row, prefix))
    return errors

def _validate_fixture_success(payload: dict[str, Any]) -> list[str]:
    """Validate the complete successful disposable-fixture payload."""
    errors = []
    fixture_contract = payload.get("fixture_contract")
    if not isinstance(fixture_contract, dict):
        return ["fixture_contract"]
    selected = fixture_contract.get("selected_roles", [])
    current = fixture_contract.get("current_envelopes", [])
    historical = fixture_contract.get("historical_envelopes", [])
    counts = (
        ("selected_role_count", len(selected)),
        ("current_envelope_count", len(current)),
        ("historical_envelope_count", len(historical)),
    )
    for name, expected in counts:
        if payload.get(name) != expected:
            errors.append(name)
    if not isinstance(payload.get("fixture_byte_length"), int) or (
        payload.get("fixture_byte_length", 0) <= 0
    ):
        errors.append("fixture_byte_length")
    corpora = payload.get("corpora") or {}
    for name in ("preset", "max"):
        row = corpora.get(name, {}) if isinstance(corpora, dict) else {}
        if not _sha(row.get("sha256")):
            errors.append(f"corpora.{name}.sha256")
    preset_needed = any(role != "b71" for role in selected) or bool(current)
    max_needed = "b71" in selected
    if corpora.get("preset", {}).get("consumed") is not preset_needed:
        errors.append("corpora.preset.consumed")
    if corpora.get("max", {}).get("consumed") is not max_needed:
        errors.append("corpora.max.consumed")
    expected_games = set()
    if preset_needed:
        expected_games.add("preset_seed_0")
    if max_needed:
        expected_games.add("max_seed_0")
    games = payload.get("authority_game_evidence", {})
    if not isinstance(games, dict) or set(games) != expected_games:
        errors.append("authority_game_evidence.game_set")
    errors.extend(_validate_authority_games(payload))
    errors.extend(_validate_selected_evidence(payload))
    return errors

def _validate_result_claims(payload: dict[str, Any]) -> list[str]:
    """Validate interface-specific exact result/state/workload subclaims."""
    errors = []
    coordinate = payload.get("coordinate") or {}
    interface = coordinate.get("interface")
    value = payload.get("post_timing_validation") or payload.get("parity")
    prefix = (
        "post_timing_validation"
        if payload.get("worker_role") == "timing"
        else "parity"
    )
    if interface == "scalar":
        _true_fields(errors, prefix, value, (
            "matches", "all_named_fields_exact", "retained_state_exact"
        ))
    elif interface == "batch":
        _true_fields(errors, prefix, value, (
            "matches", "all_named_fields_exact", "downstream_slot_count_exact",
            "retained_state_exact", "archive_lanes_exactly_unchanged",
            "per_lane_role_order_exact", "scatter_contract_exact",
        ))
    elif interface == "current_envelope":
        names = ["matches", "complete_fold_tree_exact"]
        scenario = coordinate.get("scenario")
        if scenario == "current_rank_181_invalid":
            names.append("literal_invalid_fold_exact")
        elif payload.get("worker_role") == "parity":
            names.append("dense_semantic_fields_exact")
        _true_fields(errors, prefix, value, names)
    elif interface == "historical_envelope":
        names = ["matches", "complete_compilation_tree_exact"]
        if payload.get("worker_role") == "parity":
            names.extend(("derived_relations_exact", "stage_zero_exact"))
            fields = value.get("stage_zero_field_equality", {})
            if not isinstance(fields, dict) or set(fields) != set(
                STAGE_ZERO_FIELDS
            ) or not all(fields.get(name) is True for name in STAGE_ZERO_FIELDS):
                errors.append(prefix + ".stage_zero_field_equality")
        _true_fields(errors, prefix, value, names)
    else:
        errors.append("coordinate.interface")
    return errors


def _validate_timing_success(payload: dict[str, Any]) -> list[str]:
    """Validate timing counts, repeats, serial labels, and exact output parity."""
    errors = _validate_result_claims(payload)
    measurement = payload.get("measurement") or {}
    records = measurement.get("excluded_post_timing_validation_calls", [])
    warm_samples = measurement.get("warmup_whole_call_samples_seconds")
    samples = measurement.get("warmed_whole_call_samples_seconds", [])
    warmups, repetitions = (payload.get("requested_warmups"),
                            payload.get("requested_repetitions"))
    if not isinstance(warmups, int) or warmups < 0:
        errors.append("requested_warmups")
        warmups = 0
    if not isinstance(repetitions, int) or repetitions < 2:
        errors.append("requested_repetitions")
        repetitions = -1
    if not isinstance(records, list) or len(records) != 2 or not all(
        isinstance(row, dict)
        and isinstance(row.get("execution_seconds"), (int, float))
        and isinstance(row.get("transfer_seconds"), (int, float))
        for row in records
    ):
        errors.append("measurement.excluded_post_timing_validation_calls")
    if not isinstance(warm_samples, list) or len(warm_samples) != warmups:
        errors.append("measurement.warmup_whole_call_samples_seconds")
    if not isinstance(samples, list) or len(samples) != repetitions:
        errors.append("measurement.warmed_whole_call_samples_seconds")
        samples = []
    total = 1 + warmups + repetitions
    equations = {
        "first_postcompile_attempt_count": 1, "first_postcompile_success_count": 1,
        "first_postcompile_failure_count": 0, "warmup_attempt_count": warmups,
        "warmup_success_count": warmups, "warmup_failure_count": 0,
        "measurement_attempt_count": repetitions,
        "measurement_success_count": repetitions, "measurement_failure_count": 0,
        "warmed_sample_count": repetitions, "total_candidate_call_attempt_count": total,
        "total_candidate_call_success_count": total,
        "total_candidate_call_failure_count": 0,
    }
    for name, expected in equations.items():
        if measurement.get(name) != expected:
            errors.append(f"measurement.{name}")
    digests = [measurement.get(name) for name in (
        "first_validation_full_output_sha256",
        "second_validation_full_output_sha256",
        "post_timing_validation_output_sha256",
    )]
    if not all(_sha(value) for value in digests) or len(set(digests)) != 1:
        errors.append("measurement.repeat_output_digests")
    if measurement.get("outputs_stable_across_excluded_validation_calls") is not True:
        errors.append("measurement.outputs_stable_across_excluded_validation_calls")
    if payload.get("parallel_execution_claim") is not False:
        errors.append("parallel_execution_claim")
    if payload.get("parallel_width") is not None:
        errors.append("parallel_width")
    if payload.get("semantic_width") != (payload.get("coordinate") or {}).get("width"):
        errors.append("semantic_width")
    coordinate = payload.get("coordinate") or {}
    if coordinate.get("interface") in ("scalar", "batch"):
        _true_fields(
            errors,
            "workload_contract.workload_validation",
            (payload.get("workload_contract") or {}).get("workload_validation"),
            ("matches", "exact_scatter_order",
             "expected_facts_are_literal_not_candidate_generated"),
        )
    elif coordinate.get("interface") in ("current_envelope", "historical_envelope"):
        try:
            expected_work = envelope_workload_contract(coordinate["interface"],
                                                       coordinate["scenario"])
        except (KeyError, TypeError, ValueError):
            errors.append("workload_contract.coordinate")
        else:
            errors.extend(["workload_contract"] if payload.get("workload_contract") != expected_work else [])
    if not isinstance(payload.get("host_to_device_logical_input_bytes"), int) or (
        payload.get("host_to_device_logical_input_bytes", 0) <= 0
    ):
        errors.append("host_to_device_logical_input_bytes")
    phases = payload.get("process_lifetime_high_water_rss_by_phase")
    expected_phases = (
        "after_import", "after_host_input", "after_device_input",
        "after_compilation", "final",
    )
    if not isinstance(phases, dict) or not all(
        isinstance(phases.get(name), dict)
        and phases[name].get("not_a_phase_delta") is True
        for name in expected_phases
    ):
        errors.append("process_lifetime_high_water_rss_by_phase")
    allocator = payload.get("backend_allocator_statistics_by_phase")
    if not isinstance(allocator, dict) or not all(
        allocator.get(name, {}).get("metric_kind")
        == "backend_allocator_lifetime_statistics_not_device_rss"
        for name in ("after_device_input", "after_compilation", "final")
    ):
        errors.append("backend_allocator_statistics_by_phase")
    if payload.get("simultaneous_process_and_device_peak_available") is not False:
        errors.append("simultaneous_process_and_device_peak_available")
    if "available" not in (payload.get("compilation", {}).get("xla_memory_analysis") or {}):
        errors.append("compilation.xla_memory_analysis")
    return errors


def _validate_comparator_success(payload: dict[str, Any]) -> list[str]:
    """Validate candidate-first parity or protected-comparator evidence."""
    errors = []
    role = payload.get("worker_role")
    if role == "parity":
        field = "candidate_executed_before_comparator_in_this_worker"
        if payload.get(field) is not True:
            errors.append(field)
        errors.extend(_validate_result_claims(payload))
    else:
        if payload.get(
            "candidate_executed_before_protected_comparator_in_this_worker"
        ) is not True:
            errors.append(
                "candidate_executed_before_protected_comparator_in_this_worker"
            )
        parity = payload.get("parity") or {}
        _true_fields(errors, "parity", parity, (
            "matches", "public_follow_violation_exact",
            "timing_worker_output_matches",
            "protected_timing_is_not_candidate_performance_evidence",
        ))
        if parity.get("lane_count") != (payload.get("coordinate") or {}).get("width"):
            errors.append("parity.lane_count")
    return errors


def validate_success_payload(payload: dict[str, Any]) -> list[str]:
    """Return deep benchmark-specific errors for one successful worker."""
    if payload.get("failures") != []:
        return ["failures"]
    role = payload.get("worker_role")
    if role == "fixture":
        return _validate_fixture_success(payload)
    if role == "timing":
        return _validate_timing_success(payload)
    if role in ("parity", "protected"):
        return _validate_comparator_success(payload)
    return ["worker_role"]


def _aggregate_role_plan(payload: dict[str, Any]) -> dict[str, list[Any]]:
    """Return exact ordered worker identities required by an aggregate plan."""
    profiles = payload.get("profiles", [])
    rows = payload.get("requested_coordinates", [])
    timing = [coordinate_id(profile, row) for profile in profiles for row in rows]
    protected = [
        coordinate_id(profile, row)
        for profile in profiles
        for row in rows
        if payload.get("protected_comparator_requested") and requires_protected(row)
    ]
    return {
        "fixture": list(profiles),
        "timing": timing,
        "parity": timing,
        "protected": protected,
    }


def _aggregate_actual_ids(progress: dict[str, Any]) -> dict[str, list[Any]]:
    """Project exact ordered identities from supervisor-returned rows."""
    result = {}
    for role in WORKER_ROLES:
        rows = progress.get(role, []) if isinstance(progress, dict) else []
        key = "profile" if role == "fixture" else "coordinate_id"
        result[role] = [row.get("identity", {}).get(key) for row in rows]
    return result


def _aggregate_summary(role, planned, rows, applicable) -> dict[str, Any]:
    """Recompute one exact supervisor-owned completion summary."""

    success = {
        "fixture": FIXTURE_READY,
        "timing": TIMING_MEASURED,
        "parity": PARITY_CONFIRMED,
        "protected": PROTECTED_CONFIRMED,
    }[role]
    return {
        "planned": planned,
        "attempted": len(rows),
        "successful": sum(row.get("status") == success for row in rows),
        "failed": sum(row.get("status") == FAILED for row in rows),
        "hard_timeouts": sum(
            row.get("launcher", {}).get("timed_out") is True for row in rows
        ),
        "applicable": applicable,
        "complete": (
            planned > 0 and len(rows) == planned
            and all(row.get("status") == success for row in rows)
            if applicable else None
        ),
    }


def _validate_aggregate_plan(payload: dict[str, Any]) -> list[str]:
    """Validate coordinate plan, exact worker order, and unique sequences."""

    errors = []
    try:
        canonical_rows = coordinates(payload.get("campaign"))
    except (KeyError, ValueError, TypeError):
        return ["campaign"]
    if payload.get("requested_coordinates") != canonical_rows:
        errors.append("requested_coordinates")
    profiles = payload.get("profiles")
    if not isinstance(profiles, list) or not profiles or profiles != [
        name for name in PROFILES if name in profiles
    ]:
        errors.append("profiles")
    expected = _aggregate_role_plan(payload)
    progress = payload.get("worker_progress")
    actual = _aggregate_actual_ids(progress)
    for role in WORKER_ROLES:
        if actual[role] != expected[role]:
            errors.append(f"worker_progress.{role}.identity_order")
        if len(actual[role]) != len(set(actual[role])):
            errors.append(f"worker_progress.{role}.duplicate_identity")
    all_rows = [
        row
        for role in WORKER_ROLES
        for row in (progress.get(role, []) if isinstance(progress, dict) else [])
    ]
    sequences = [row.get("identity", {}).get("sequence_index") for row in all_rows]
    if sequences != list(range(len(sequences))):
        errors.append("worker_progress.sequence_indices")
    return errors


def _validate_aggregate_counts(payload: dict[str, Any]) -> list[str]:
    """Validate summaries, counts, protected scope, and completion booleans."""

    errors = []
    progress = payload.get("worker_progress", {})
    plan = _aggregate_role_plan(payload)
    protected_requested = payload.get("protected_comparator_requested") is True
    summaries = {
        role: _aggregate_summary(
            role, len(plan[role]), progress.get(role, []),
            role != "protected" or protected_requested,
        )
        for role in WORKER_ROLES
    }
    if payload.get("role_completion") != summaries:
        errors.append("role_completion")
    failed = sum(row["failed"] for row in summaries.values())
    timeouts = sum(row["hard_timeouts"] for row in summaries.values())
    unattempted = sum(row["planned"] - row["attempted"] for row in summaries.values())
    unchanged = payload.get("source_provenance_unchanged") is True
    drift = int(not unchanged)
    equations = {
        "worker_failure_count": failed,
        "worker_hard_timeout_count": timeouts,
        "planned_but_unattempted_role_count": unattempted,
        "launcher_source_drift_failure_count": drift,
        "total_failure_or_incompletion_count": failed + unattempted + drift,
    }
    for name, expected in equations.items():
        if payload.get(name) != expected:
            errors.append(name)
    protected_complete = summaries["protected"]["complete"]
    expected_status = (
        "NOT_REQUESTED"
        if not protected_requested
        else "COMPLETE" if protected_complete else "INCOMPLETE"
    )
    expected_complete = protected_complete if protected_requested else None
    if payload.get("protected_scope_status") != expected_status:
        errors.append("protected_scope_status")
    if payload.get("protected_scope_complete") is not expected_complete:
        errors.append("protected_scope_complete")
    return errors


def _validate_aggregate_completion(payload: dict[str, Any]) -> list[str]:
    """Validate measured, canonical, source, and comparator-order gates."""

    errors = []
    progress = payload.get("worker_progress", {})
    summaries = payload.get("role_completion", {})
    requested = payload.get("protected_comparator_requested") is True
    complete = all(
        summaries.get(role, {}).get("complete") is True
        for role in ("fixture", "timing", "parity")
    ) and (not requested or summaries.get("protected", {}).get("complete") is True)
    complete = complete and payload.get("source_provenance_unchanged") is True
    if payload.get("campaign_execution_complete") is not complete:
        errors.append("campaign_execution_complete")
    if not complete:
        errors.append("measured_campaign_incomplete")
    canonical_set = payload.get("campaign") == "canonical" and (
        payload.get("requested_coordinates") == coordinates("canonical")
    )
    both_profiles = payload.get("profiles") == list(PROFILES) and complete
    canonical_complete = canonical_set and both_profiles
    expected = {
        "canonical_campaign_requested": payload.get("campaign") == "canonical",
        "canonical_coordinate_set_complete": canonical_set,
        "both_static_profiles_complete": both_profiles,
        "canonical_both_profiles_complete": canonical_complete,
        "canonical_campaign_complete": canonical_complete,
        "candidate_timing_completed_before_any_comparator": summaries.get(
            "timing", {}
        ).get("complete") is True,
    }
    for name, value in expected.items():
        if payload.get(name) is not value:
            errors.append(name)
    for name in ("semantic_qualification_complete", "hard_subsecond_gate_met",
                 "parallel_execution_gate_met"):
        if payload.get(name) is not False:
            errors.append(name)
    before = payload.get("source_provenance_before")
    after = payload.get("source_provenance_after")
    if not isinstance(before, dict) or before != after:
        errors.append("source_provenance_maps")
    timing = progress.get("timing", [])
    parity = progress.get("parity", [])
    protected = progress.get("protected", [])
    if timing and parity and max(
        row["identity"]["sequence_index"] for row in timing
    ) >= min(row["identity"]["sequence_index"] for row in parity):
        errors.append("timing_before_parity")
    if parity and protected and max(
        row["identity"]["sequence_index"] for row in parity
    ) >= min(row["identity"]["sequence_index"] for row in protected):
        errors.append("parity_before_protected")
    return errors


def validate_measured_aggregate(payload: dict[str, Any]) -> list[str]:
    """Return every contradiction that forbids a measured aggregate status."""
    try:
        errors = _validate_aggregate_plan(payload)
        errors.extend(_validate_aggregate_counts(payload))
        errors.extend(_validate_aggregate_completion(payload))
        return errors
    except Exception as error:
        return [f"aggregate_validator_exception.{type(error).__name__}"]


def fixture_contract(campaign: str) -> dict[str, list[str]]:
    """Return the smallest complete fixture payload for one campaign."""

    rows = coordinates(campaign)
    selected = {
        role
        for row in rows
        if row["interface"] in ("scalar", "batch")
        for role in row["lane_roles"]
    }
    current = {
        row["scenario"] for row in rows if row["interface"] == "current_envelope"
    }
    historical = {
        row["scenario"]
        for row in rows
        if row["interface"] == "historical_envelope"
    }
    if current:
        selected.add("b3")
    return {
        "selected_roles": [name for name in SELECTED_ROLES if name in selected],
        "current_envelopes": [name for name in CURRENT_ENVELOPES if name in current],
        "historical_envelopes": [
            name for name in HISTORICAL_ENVELOPES if name in historical
        ],
    }


def expected_statuses(role: str) -> set[str]:
    """Return the only accepted worker statuses for one process role."""

    values = {
        "fixture": {FIXTURE_READY, FAILED},
        "timing": {TIMING_MEASURED, FAILED},
        "parity": {PARITY_CONFIRMED, FAILED},
        "protected": {PROTECTED_CONFIRMED, FAILED},
    }
    return values[role]


def requires_protected(row: dict[str, Any]) -> bool:
    """Return whether the protected public comparator applies to a coordinate."""

    return row["interface"] in ("scalar", "batch")


def canonical_contract() -> dict[str, Any]:
    """Describe interpretation limits shared by every aggregate result."""

    return {
        "candidate": CANDIDATE_ID,
        "schema_version": SCHEMA_VERSION,
        "supported_static_widths": list(SUPPORTED_WIDTHS),
        "static_profiles": list(PROFILES),
        "candidate_timing_precedes_all_comparators": True,
        "fixture_compilation_is_disposable_and_never_in_timing_worker": True,
        "whole_batch_latency_is_never_divided_by_width": True,
        "current_batch_is_serial_reference_not_parallel_evidence": True,
        "compacted_heavy_downstream_uses_lax_map_not_outer_vmap": True,
        "lax_map_avoids_naive_outer_vmap_heavy_branch_predication": True,
        "lax_map_serializes_compacted_slots_and_is_not_parallel_execution": True,
        "parallel_width_is_always_null_for_this_source": True,
        "protected_comparator_is_semantic_only_and_never_candidate_timing": True,
        "synthetic_backend_rows_are_component_envelopes_not_reachable_turns": True,
        "measured_status_is_not_qualifying_or_finalist_approval": True,
    }
