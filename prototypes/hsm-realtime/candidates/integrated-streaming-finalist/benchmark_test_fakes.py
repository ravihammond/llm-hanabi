"""Import-light positive payloads for benchmark contract mutation tests."""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace


SHA = "a" * 64


def _write(path: Path, value) -> str:
    """Write one compact JSON source and return its byte digest."""

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, separators=(",", ":")), encoding="utf-8")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def authority_certificate(boundary: int = 0, action: int = 0) -> dict:
    """Return one internally consistent five-player authority certificate."""

    raw = [0] * 49
    raw[action] = 1
    return {
        "boundary": boundary,
        "topology_valid": True,
        "num_players": 5,
        "hand_size": 4,
        "action_count": 49,
        "physical_actor_valid": True,
        "physical_actor": 0,
        "archive_actor": 0,
        "roster_mapping_valid": True,
        "acting_roster_player": 0,
        "validator_roster_player": 0,
        "authority_turn": boundary,
        "archive_transition_count": boundary,
        "chronology_valid": True,
        "authority_terminal": False,
        "archive_terminal": False,
        "raw_authority_mask_0_48": raw,
        "validator_accepted_mask_0_47": raw[:48],
        "legal_action_ids_numeric_order": [action],
        "action_set_matches_validator": True,
        "certificate_valid": True,
    }


def acceptance(certificate: dict, action: int = 0, terminal: bool = False) -> dict:
    """Return one internally consistent accepted-transition record."""

    boundary = certificate["boundary"]
    return {
        "accepted": True,
        "physical_actor_valid": True,
        "physical_actor": certificate["physical_actor"],
        "archive_actor": certificate["archive_actor"],
        "roster_mapping_valid": True,
        "acting_roster_player": certificate["acting_roster_player"],
        "action_in_range": True,
        "authority_action_legal": True,
        "chronology_valid": True,
        "pre_authority_turn": boundary,
        "post_authority_turn": boundary + 1,
        "pre_transition_count": boundary,
        "post_transition_count": boundary + 1,
        "post_physical_actor": 1,
        "post_archive_actor": 1,
        "post_actor_valid": True,
        "authority_advanced_once": True,
        "archive_advanced_once": True,
        "same_action_archived": True,
        "archived_action_id": action,
        "returned_episode": terminal,
        "terminal_state_matches": True,
        "archive_consistent": True,
    }


def source_fixture(tmp_path: Path) -> tuple[dict, dict]:
    """Create tiny supervisor-owned corpus files and provenance context."""

    preset = tmp_path / (
        "src/obl/obl_train/conventions/h_group/profiler/data/"
        "preset_game_corpus_v1.json"
    )
    maximum = tmp_path / (
        "prototypes/hsm-realtime/validation/max-history-corpus/corpus.json"
    )
    preset_sha = _write(preset, [[0, 1]])
    maximum_sha = _write(
        maximum,
        {
            "status": "AUTHORITY_VALIDATED_MAX_HISTORY_CORPUS",
            "topology": {"num_players": 5, "hand_size": 4},
            "expected_action_count": 72,
            "games": [{
                "game_seed": 0, "canonical_action_ids": [0] * 72,
                "action_count": 72, "last_selected_boundary": 71,
                "final_transition_count": 72, "terminal": True,
            }],
        },
    )
    hashes = {
        str(preset.relative_to(tmp_path)): preset_sha,
        str(maximum.relative_to(tmp_path)): maximum_sha,
    }
    payload = {
        "corpora": {
            "preset": {
                "path": str(preset),
                "sha256": preset_sha,
                "consumed": True,
                "corpus_id": "willflame_hgroup_level1_5p_v1",
                "corpus_version": 1,
            },
            "max": {
                "path": str(maximum),
                "sha256": maximum_sha,
                "consumed": False,
            },
        },
        "source_provenance_before": {"sha256": hashes},
    }
    return payload, {"repo": str(tmp_path)}


def fixture_success(tmp_path: Path, contract, schema):
    """Return a complete valid smoke/B0 fixture payload and supervisor identity."""
    selection = contract.fixture_contract("smoke")
    fixture = tmp_path / "fixture.pkl"
    fixture.write_bytes(b"private-fixture")
    file_sha = hashlib.sha256(fixture.read_bytes()).hexdigest()
    certificate = authority_certificate()
    transition = {
        "boundary": 0,
        "action_id": 0,
        "authority_certificate": certificate,
        "acceptance_evidence": acceptance(certificate),
    }
    literal = contract.selected_role_contract("b0")
    observed = {
        **{name: value for name, value in literal.items() if name != "role"},
        "repair_available_from_boundary": None,
    }
    coordinate = {
        "boundary": 0,
        "archive_sha256_before": SHA,
        "archive_sha256_after": SHA,
        "archive_unchanged": True,
        "incremental_matches_full_rebuild_semantics_and_state": True,
        "full_rebuild_semantic_fields_exact": True,
        "full_rebuild_retained_state_exact": True,
        "incoming_state_sha256": SHA,
        "incremental_state_sha256": SHA,
        "full_rebuild_state_sha256": SHA,
        "incremental_semantic_state_projection_sha256": SHA,
        "full_rebuild_semantic_state_projection_sha256": SHA,
        "incremental_used_full_rebuild": False,
        "full_rebuild_used": False,
        "incremental_solved_root_count": 1,
        "full_rebuild_solved_root_count": 1,
        "historical_pass_count": 0,
        "solved_root_count": 1,
        "current_rectangle_count": 0,
        "current_scan_cost": 0,
        "current_backend_id": 0,
    }
    game = {
        "kind": "preset",
        "seed": 0,
        "action_count": 1,
        "actions_sha256": schema.canonical_digest([0, 1]),
        "accepted_transitions": [transition],
        "corpus_action_count": 2,
        "traversal_complete_through_boundary": 0,
        "corpus_fully_traversed": False,
        "final": {
            "authority_terminal": False,
            "archive_terminal": False,
            "transition_count": 1,
            "terminal_matches": True,
        },
    }
    source, context = source_fixture(tmp_path)
    digest = schema.canonical_digest(selection)
    identity = {
        "worker_role": "fixture",
        "campaign": "smoke",
        "fixture_contract": selection,
        "fixture_contract_sha256": digest,
        "fixture_output_path": str(fixture),
    }
    payload = {
        **source,
        "failures": [],
        "fixture_contract": copy.deepcopy(selection),
        "fixture_contract_sha256": digest,
        "fixture_sha256": file_sha,
        "fixture_byte_length": fixture.stat().st_size,
        "selected_role_count": 1,
        "current_envelope_count": 0,
        "historical_envelope_count": 0,
        "authority_game_evidence": {"preset_seed_0": game},
        "selected_role_evidence": {
            "b0": {
                "coordinate_evidence": coordinate,
                "authority_certificate": certificate,
                "workload_contract": {
                    "expected": literal,
                    "observed": observed,
                    "matches": True,
                    "mismatches": [],
                    "expected_facts_are_literal_not_candidate_generated": True,
                },
                "selected_action_id": 0,
                "accepted_prefix": [],
                "accepted_prefix_sha256": schema.canonical_digest([]),
            }
        },
    }
    context["fixture_observation"] = {
        "path": str(fixture),
        "sha256": file_sha,
        "byte_length": fixture.stat().st_size,
    }
    return payload, identity, context


def timing_success(contract):
    """Return one complete two-sample scalar timing payload and identity."""

    coordinate = contract.coordinates("smoke")[0]
    deadline = 0.4
    samples = [0.25, 0.5]
    warm = [0.5]
    fields = {name: True for name in contract.SCALAR_FIELDS}
    measurement = {
        "first_postcompile_seconds": 0.25,
        "first_postcompile_attempt_count": 1,
        "first_postcompile_success_count": 1,
        "first_postcompile_failure_count": 0,
        "first_postcompile_completed": True,
        "first_postcompile_attempt_deadline_exceeded": False,
        "first_postcompile_deadline_exceeded": False,
        "warmup_whole_call_samples_seconds": warm,
        "warmup_attempt_count": 1,
        "warmup_success_count": 1,
        "warmup_failure_count": 0,
        "measurement_attempt_count": 2,
        "measurement_success_count": 2,
        "measurement_failure_count": 0,
        "warmed_sample_count": 2,
        "warmup_deadline_exceedance_count": 1,
        "measured_deadline_exceedance_count": 1,
        "total_candidate_call_attempt_count": 4,
        "total_candidate_call_success_count": 4,
        "total_candidate_call_failure_count": 0,
        "total_completed_call_deadline_exceedance_count": 2,
        "warmed_whole_call_samples_seconds": samples,
        "warmed_whole_call_p50_seconds": 0.375,
        "warmed_whole_call_p95_seconds": 0.4875,
        "warmed_whole_call_p99_seconds": 0.4975,
        "warmed_whole_call_maximum_seconds": 0.5,
        "warmed_whole_call_mean_seconds": 0.375,
        "warmed_whole_call_variance_seconds_squared": 0.015625,
        "percentile_method": "linear interpolation at (n-1)*q",
        "descriptive_tail_only": True,
        "whole_call_latency_never_divided_by_width": True,
        "throughput_semantic_lanes_per_second_samples": [4.0, 2.0],
        "throughput_semantic_lanes_per_second_p50": 3.0,
        "throughput_semantic_lanes_per_second_minimum": 2.0,
        "deadline_seconds": deadline,
        "pre_turn_inputs_reused_for_all_calls": True,
        "timed_outputs_released_before_next_call": True,
        "per_call_hard_timeout_implemented": False,
        "excluded_post_timing_validation_calls": [
            {"execution_seconds": 0.2, "transfer_seconds": 0.01},
            {"execution_seconds": 0.2, "transfer_seconds": 0.01},
        ],
        "first_validation_full_output_sha256": SHA,
        "second_validation_full_output_sha256": SHA,
        "post_timing_validation_output_sha256": SHA,
        "outputs_stable_across_excluded_validation_calls": True,
    }
    identity = {
        "worker_role": "timing",
        "requested_warmups": 1,
        "requested_repetitions": 2,
        "requested_deadline_seconds": deadline,
    }
    payload = {
        "worker_role": "timing",
        "failures": [],
        "coordinate": coordinate,
        "requested_warmups": 1,
        "requested_repetitions": 2,
        "requested_deadline_seconds": deadline,
        "parallel_execution_claim": False,
        "parallel_width": None,
        "semantic_width": 1,
        "measurement": measurement,
        "post_timing_validation": {
            "matches": True,
            "all_named_fields_exact": True,
            "field_equality": fields,
            "retained_state_exact": True,
        },
        "workload_contract": {
            "workload_validation": {
                "matches": True,
                "exact_scatter_order": True,
                "expected_facts_are_literal_not_candidate_generated": True,
            }
        },
    }
    return payload, identity


def repair_certificate(contract) -> tuple[dict, dict]:
    """Return one internally consistent q0 repair certificate and transition."""

    authority = authority_certificate(51, 0)
    transition = {
        "boundary": 51,
        "action_id": 0,
        "authority_certificate": copy.deepcopy(authority),
    }
    tables = {
        "certificate_valid": True,
        "non_repair_archive_leaves_exact": True,
        "repair_table_full_equality": {
            name: True for name in (
                "grounded_repair_valid", "grounded_allowed_identity_mask",
                "grounded_excluded_identity_mask",
            )
        },
        "repair_table_prefix_equality": {
            name: True for name in (
                "grounded_repair_valid", "grounded_allowed_identity_mask",
                "grounded_excluded_identity_mask",
            )
        },
        "actual_changed_repair_tables": [
            "grounded_repair_valid", "grounded_allowed_identity_mask"
        ],
        "permitted_repair_tables": [
            "grounded_repair_valid", "grounded_allowed_identity_mask",
            "grounded_excluded_identity_mask",
        ],
        "exact_singleton_dense_suffix": True,
    }
    row = {
        "role": "repair_q0",
        "available_from_boundary": contract.REPAIR_CUTS["repair_q0"],
        "target_boundary": 51,
        "selected_action_id": 0,
        "card_id": 0,
        "card_birth_boundary": 0,
        "identity": 3,
        "identity_bit": 8,
        "target_boundary_exact": True,
        "card_born_by_repair_cut": True,
        "same_generation": True,
        "unrepaired_generation_id": 9,
        "repaired_generation_id": 9,
        "unrepaired_raw_authority_mask_0_48": authority[
            "raw_authority_mask_0_48"
        ],
        "raw_authority_mask_matches_unrepaired": True,
        "selected_action_remains_authority_legal": True,
        "repair_tables": tables,
        "repaired_authority_certificate": authority,
        "certificate_valid": True,
        "unrepaired_state_reused": True,
    }
    return row, transition


def launcher_args(path: Path, contract) -> SimpleNamespace:
    """Return the smallest checkpoint-capable launcher namespace."""

    return SimpleNamespace(
        output=path,
        progress={role: [] for role in contract.WORKER_ROLES},
        attempt_id="attempt",
        campaign="smoke",
        profiles=["off"],
        coordinates=contract.coordinates("smoke"),
        fixture_contract=contract.fixture_contract("smoke"),
        fixture_contract_sha256=SHA,
        protected_comparator=False,
        warmups=0,
        repetitions=2,
        deadline_seconds=1.0,
        timeout_seconds=10.0,
        artifact_directory=path.parent,
        launcher_provenance={},
    )
