"""Pure/import-light mutation tests for the finalist benchmark contract."""

from __future__ import annotations

import copy
import importlib.util
import math
from pathlib import Path
from types import SimpleNamespace
import sys

import pytest


HERE = Path(__file__).resolve().parent


def _load(path: Path, name: str):
    """Load one sibling module without package or JAX imports."""

    existing = sys.modules.get(name)
    if existing is not None:
        return existing
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


contract = _load(HERE / "benchmark_contract.py", "finalist_benchmark_contract")
schema = _load(HERE / "benchmark_schema.py", "finalist_benchmark_schema")
common = _load(HERE / "benchmark_common.py", "finalist_benchmark_common")
fakes = _load(HERE / "benchmark_test_fakes.py", "finalist_benchmark_test_fakes")
benchmark = _load(HERE / "benchmark.py", "finalist_benchmark_launcher")


def _set_path(value, path, replacement):
    """Mutate one nested dictionary/list path in place."""

    cursor = value
    for item in path[:-1]:
        cursor = cursor[item]
    cursor[path[-1]] = replacement


def _zero_warmup_success():
    """Return a valid scalar timing row with the proposed zero warmups."""

    payload, identity = fakes.timing_success(contract)
    identity["requested_warmups"] = 0
    payload["requested_warmups"] = 0
    measurement = payload["measurement"]
    measurement["warmup_whole_call_samples_seconds"] = []
    measurement["warmup_attempt_count"] = 0
    measurement["warmup_success_count"] = 0
    measurement["warmup_deadline_exceedance_count"] = 0
    measurement["total_candidate_call_attempt_count"] = 3
    measurement["total_candidate_call_success_count"] = 3
    measurement["total_completed_call_deadline_exceedance_count"] = 1
    return payload, identity


def _envelope_timing(interface, scenario):
    """Return a valid timing row at one private-envelope coordinate."""

    payload, identity = fakes.timing_success(contract)
    coordinate = next(
        row for row in contract.coordinates("canonical")
        if row["interface"] == interface and row["scenario"] == scenario
    )
    payload["coordinate"] = coordinate
    payload["workload_contract"] = contract.envelope_workload_contract(
        interface, scenario
    )
    payload["post_timing_validation"] = {
        "matches": True,
        (
            "complete_fold_tree_exact"
            if interface == "current_envelope"
            else "complete_compilation_tree_exact"
        ): True,
    }
    return payload, identity


def test_repair_catalogue_uses_q0_qmid_q46_and_exact_root_counts():
    assert contract.REPAIR_CUTS == {
        "repair_q0": 0, "repair_qmid": 25, "repair_q46": 46
    }
    assert contract.REPAIR_SOLVED_ROOTS == {
        "repair_q0": 52, "repair_qmid": 27, "repair_q46": 6
    }
    assert {
        role: contract.selected_role_contract(role)["solved_root_count"]
        for role in contract.REPAIR_CUTS
    } == contract.REPAIR_SOLVED_ROOTS


def test_selected_catalogue_has_exact_roles_profiles_widths_and_permutations():
    rows = contract.coordinates("selected")
    assert contract.PROFILES == ("off", "on")
    assert set(contract.SELECTED_ROLES) == {
        "b0", "b1", "b3", "b18", "b51", "b71",
        "repair_q0", "repair_qmid", "repair_q46",
    }
    assert {row["width"] for row in rows} == {1, 2, 4, 8}
    cycles = [row for row in rows if row["category"] == "cyclic_scatter_probe"]
    assert [row["scatter_contract"]["rotation"] for row in cycles] == list(range(8))
    assert len({tuple(row["lane_roles"]) for row in cycles}) == 8


def test_width_one_includes_b0_b51_repair_and_b71_scalar_batch_parity():
    rows = contract.coordinates("selected")
    scalar = {row["scenario"] for row in rows if row["interface"] == "scalar"}
    batch_one = {
        row["lane_roles"][0]
        for row in rows if row["interface"] == "batch" and row["width"] == 1
    }
    assert {"b0", "b51", "b71", *contract.REPAIR_CUTS}.issubset(scalar)
    assert {"b0", "b51", "b71", *contract.REPAIR_CUTS}.issubset(batch_one)


def test_canonical_complete_requires_both_profiles():
    summaries = {role: {"complete": True} for role in contract.WORKER_ROLES}
    both = SimpleNamespace(
        campaign="canonical", coordinates=contract.coordinates("canonical"),
        profiles=list(contract.PROFILES), protected_comparator=False,
    )
    off = SimpleNamespace(**{**vars(both), "profiles": ["off"]})
    assert benchmark._completion_fields(both, summaries, True)[
        "canonical_campaign_complete"
    ] is True
    assert benchmark._completion_fields(off, summaries, True)[
        "canonical_campaign_complete"
    ] is False


def test_protected_not_requested_is_not_protected_complete():
    summaries = {role: {"complete": True} for role in contract.WORKER_ROLES}
    args = SimpleNamespace(
        campaign="smoke", coordinates=contract.coordinates("smoke"),
        profiles=["off"], protected_comparator=False,
    )
    result = benchmark._completion_fields(args, summaries, True)
    assert result["protected_scope_status"] == "NOT_REQUESTED"
    assert result["protected_scope_complete"] is None


def test_manifest_contains_every_local_loaded_module_and_both_fixture_helpers():
    paths = set(common.provenance_paths(benchmark._REPO, HERE))
    expected = {
        HERE / "benchmark.py", HERE / "benchmark_contract.py",
        HERE / "benchmark_common.py", HERE / "benchmark_schema.py",
        HERE / "benchmark_security.py", HERE / "benchmark_workers.py",
        HERE / "benchmark_authority.py", HERE / "benchmark_fixtures.py",
        HERE / "validation_fixtures.py", HERE / "repair_fixtures.py",
    }
    assert {path.resolve() for path in expected}.issubset(paths)


def test_untracked_helper_content_drift_changes_manifest(tmp_path, monkeypatch):
    repo, here = tmp_path / "repo", tmp_path / "repo/candidate"
    here.mkdir(parents=True)
    helper = here / "helper.py"
    helper.write_text("VALUE = 1\n", encoding="utf-8")
    monkeypatch.setattr(common, "_jaxmarl_paths", lambda: [])
    monkeypatch.setattr(common, "_git", lambda *args: "")
    before = common.provenance(repo, here, ["before"])["manifest_sha256"]
    helper.write_text("VALUE = 2\n", encoding="utf-8")
    after = common.provenance(repo, here, ["before"])["manifest_sha256"]
    assert before != after


@pytest.mark.parametrize(
    "field",
    ["matches", "all_named_fields_exact", "retained_state_exact"],
)
def test_success_schema_rejects_each_missing_or_false_required_field(field):
    payload, identity = fakes.timing_success(contract)
    payload["post_timing_validation"][field] = False
    assert schema.validate_success_payload(payload, identity, contract, {})


def test_schema_rejects_duplicate_extra_or_wrong_order_coordinate_identity():
    base = {
        "campaign": "smoke",
        "profiles": ["off"],
        "requested_coordinates": contract.coordinates("smoke"),
        "protected_comparator_requested": False,
        "worker_progress": {role: [] for role in contract.WORKER_ROLES},
    }
    duplicate = copy.deepcopy(base)
    duplicate["worker_progress"]["timing"] = [
        {"identity": {"coordinate_id": "same"}},
        {"identity": {"coordinate_id": "same"}},
    ]
    assert "worker_progress.timing.duplicate_identity" in (
        contract._validate_aggregate_plan(duplicate)
    )
    wrong = copy.deepcopy(base)
    wrong["requested_coordinates"] = list(reversed(wrong["requested_coordinates"]))
    assert "requested_coordinates" in contract._validate_aggregate_plan(wrong)


def test_stale_aggregate_output_is_rejected_without_overwrite(tmp_path):
    output = tmp_path / "existing.json"
    output.write_text("sentinel", encoding="utf-8")
    with pytest.raises(ValueError, match="already exists"):
        benchmark._launcher_parser(["--output", str(output)])
    assert output.read_text(encoding="utf-8") == "sentinel"


def test_running_checkpoint_cannot_be_interpreted_as_measured_success(tmp_path):
    args = fakes.launcher_args(tmp_path / "aggregate.json", contract)
    benchmark._checkpoint(args, "test")
    value = __import__("json").loads(args.output.read_text(encoding="utf-8"))
    assert value["status"] == contract.RUNNING
    assert value["running_checkpoint_is_not_measurement_evidence"] is True


def test_rank_181_literal_fold_is_fully_fail_closed():
    coordinate = next(
        row for row in contract.coordinates("canonical")
        if row["scenario"] == "current_rank_181_invalid"
    )
    literal = {
        "valid_input": False, "satisfiable": False,
        "universal_rule_violation_all_false": True, "final_follow": False,
        "final_violation": False, "universal_final_violation": False,
        "rectangle_count": -1, "scan_cost": -1, "backend_id": -1,
    }
    payload = {
        "worker_role": "parity", "coordinate": coordinate,
        "parity": {
            "matches": True, "complete_fold_tree_exact": True,
            "literal_invalid_fold_exact": True,
            "literal_invalid_fold_expected": literal,
            "literal_invalid_fold_observed": literal,
            "literal_expectation_not_candidate_generated": True,
        },
    }
    assert schema._field_claims(payload, contract) == []
    payload["parity"]["literal_invalid_fold_observed"]["backend_id"] = 0
    assert schema._field_claims(payload, contract)


def test_fixture_contract_bytes_are_rehashed_against_supervisor_plan(tmp_path):
    payload, identity, context = fakes.fixture_success(tmp_path, contract, schema)
    assert schema.validate_success_payload(payload, identity, contract, context) == []
    payload["fixture_contract"] = {**payload["fixture_contract"], "extra": []}
    assert "fixture_contract" in schema.validate_success_payload(
        payload, identity, contract, context
    )


def test_fixture_schema_accepts_source_shaped_b0_without_rebuild_route(tmp_path):
    payload, identity, context = fakes.fixture_success(tmp_path, contract, schema)
    coordinate = payload["selected_role_evidence"]["b0"]["coordinate_evidence"]
    coordinate["full_rebuild_used"] = False
    assert coordinate["incremental_used_full_rebuild"] is False
    assert coordinate["full_rebuild_used"] is contract.selected_role_contract(
        "b0"
    )["used_full_rebuild"]
    assert schema.validate_success_payload(payload, identity, contract, context) == []
    literal = contract.selected_role_contract("repair_q0")
    coordinate.update({
        "boundary": literal["boundary"],
        "incremental_used_full_rebuild": True,
        "full_rebuild_used": True,
        "historical_pass_count": literal["historical_pass_count"],
        "solved_root_count": literal["solved_root_count"],
    })
    row = {"coordinate_evidence": coordinate}
    errors = []
    schema._validate_coordinate_evidence(
        "repair_q0", row, literal, "selected_role_evidence.repair_q0", errors
    )
    assert errors == []
    coordinate["full_rebuild_used"] = False
    schema._validate_coordinate_evidence(
        "repair_q0", row, literal, "selected_role_evidence.repair_q0", errors := []
    )
    assert errors == [
        "selected_role_evidence.repair_q0.coordinate_evidence.full_rebuild_used"
    ]


@pytest.mark.parametrize(
    "path,replacement",
    [
        (("kind",), "max"), (("seed",), 1), (("action_count",), 2),
        (("action_count",), True),
        (("final", "authority_terminal"), True),
        (("final", "transition_count"), 2),
    ],
)
def test_fixture_schema_rejects_wrong_game_seed_kind_count_and_terminal_claim(
    tmp_path, path, replacement
):
    payload, identity, context = fakes.fixture_success(tmp_path, contract, schema)
    game = payload["authority_game_evidence"]["preset_seed_0"]
    _set_path(game, path, replacement)
    assert schema.validate_success_payload(payload, identity, contract, context)


def test_fixture_schema_rejects_action_outside_certified_legal_set(tmp_path):
    payload, identity, context = fakes.fixture_success(tmp_path, contract, schema)
    transition = payload["authority_game_evidence"]["preset_seed_0"][
        "accepted_transitions"
    ][0]
    transition["action_id"] = 1
    assert schema.validate_success_payload(payload, identity, contract, context)


def test_fixture_schema_rejects_accepted_prefix_not_equal_to_transition_prefix(
    tmp_path
):
    payload, identity, context = fakes.fixture_success(tmp_path, contract, schema)
    payload["selected_role_evidence"]["b0"]["accepted_prefix"] = [0]
    assert schema.validate_success_payload(payload, identity, contract, context)


@pytest.mark.parametrize("replacement", [{}, None, "[]", ()])
def test_fixture_schema_rejects_nonlist_empty_b0_prefix(tmp_path, replacement):
    payload, identity, context = fakes.fixture_success(tmp_path, contract, schema)
    payload["selected_role_evidence"]["b0"]["accepted_prefix"] = replacement
    assert "selected_role_evidence.b0.accepted_prefix" in (
        schema.validate_success_payload(payload, identity, contract, context)
    )


@pytest.mark.parametrize("replacement", [(0,), [False]])
def test_selected_schema_requires_integer_list_at_nonempty_boundary(
    tmp_path, replacement
):
    payload, _, _ = fakes.fixture_success(tmp_path, contract, schema)
    row = payload["selected_role_evidence"].pop("b0")
    first = payload["authority_game_evidence"]["preset_seed_0"][
        "accepted_transitions"
    ][0]
    certificate = fakes.authority_certificate(1, 1)
    second = {"boundary": 1, "action_id": 1,
              "authority_certificate": certificate}
    literal = contract.selected_role_contract("b1")
    row["authority_certificate"] = certificate
    row["selected_action_id"] = 1
    row["accepted_prefix"] = [0]
    row["accepted_prefix_sha256"] = schema.canonical_digest([0])
    row["workload_contract"] = {
        "expected": literal,
        "observed": {name: value for name, value in literal.items() if name != "role"},
        "matches": True,
        "mismatches": [],
        "expected_facts_are_literal_not_candidate_generated": True,
    }
    row["coordinate_evidence"].update({
        "boundary": 1, "historical_pass_count": 1, "solved_root_count": 2,
    })
    payload["selected_role_evidence"] = {"b1": row}
    games = {"preset_seed_0": {"accepted_transitions": [first, second]}}
    errors = []
    schema._validate_selected(
        payload, {"selected_roles": ["b1"]}, games, contract, errors
    )
    assert errors == []
    row["accepted_prefix"] = replacement
    errors = []
    schema._validate_selected(
        payload, {"selected_roles": ["b1"]}, games, contract, errors
    )
    assert "selected_role_evidence.b1.accepted_prefix" in errors


@pytest.mark.parametrize(
    "owner_name,field",
    [("authority_certificate", field) for field in schema.AUTHORITY_FIELDS]
    + [("acceptance_evidence", field) for field in schema.ACCEPTANCE_FIELDS],
)
def test_fixture_schema_rejects_each_missing_or_inconsistent_transition_field(
    tmp_path, owner_name, field
):
    payload, identity, context = fakes.fixture_success(tmp_path, contract, schema)
    transition = payload["authority_game_evidence"]["preset_seed_0"][
        "accepted_transitions"
    ][0]
    transition[owner_name].pop(field)
    assert schema.validate_success_payload(payload, identity, contract, context)


@pytest.mark.parametrize(
    "physical,archive",
    [(-1, -1), (5, 5), (99, 99), (1, 2), (True, True), (1.0, 1.0)],
)
def test_fixture_schema_rejects_invalid_post_transition_actor(
    tmp_path, physical, archive
):
    payload, identity, context = fakes.fixture_success(tmp_path, contract, schema)
    acceptance = payload["authority_game_evidence"]["preset_seed_0"][
        "accepted_transitions"
    ][0]["acceptance_evidence"]
    acceptance["post_physical_actor"] = physical
    acceptance["post_archive_actor"] = archive
    errors = schema.validate_success_payload(payload, identity, contract, context)
    assert any(error.endswith(".post_actor") for error in errors)


@pytest.mark.parametrize(
    "path,replacement",
    [
        (("available_from_boundary",), 1), (("target_boundary",), 50),
        (("available_from_boundary",), False),
        (("selected_action_id",), 1), (("card_birth_boundary",), 1),
        (("identity_bit",), 4), (("repaired_generation_id",), 10),
        (("unrepaired_raw_authority_mask_0_48",), [0] * 49),
        (("repair_tables", "permitted_repair_tables"), []),
        (("repair_tables", "actual_changed_repair_tables"), []),
        (("repair_tables", "actual_changed_repair_tables"), ["not_permitted"]),
    ],
)
def test_fixture_schema_recomputes_every_repair_numeric_equation(path, replacement):
    repair, transition = fakes.repair_certificate(contract)
    errors = []
    schema._validate_repair(
        "repair_q0", repair, transition, contract, "repair", errors
    )
    assert errors == []
    _set_path(repair, path, replacement)
    errors = []
    schema._validate_repair(
        "repair_q0", repair, transition, contract, "repair", errors
    )
    assert errors


@pytest.mark.parametrize("field", ["sha256", "byte_length", "path"])
def test_supervisor_hashes_fixture_file_and_checks_exact_byte_length(tmp_path, field):
    payload, identity, context = fakes.fixture_success(tmp_path, contract, schema)
    context["fixture_observation"][field] = None
    errors = schema.validate_success_payload(payload, identity, contract, context)
    assert "fixture_file_observation" in errors


@pytest.mark.parametrize(
    "field",
    [
        "warmed_whole_call_p50_seconds", "warmed_whole_call_p95_seconds",
        "warmed_whole_call_p99_seconds", "warmed_whole_call_maximum_seconds",
        "warmed_whole_call_mean_seconds", "warmed_whole_call_variance_seconds_squared",
        "throughput_semantic_lanes_per_second_samples",
        "throughput_semantic_lanes_per_second_p50",
        "throughput_semantic_lanes_per_second_minimum",
        "warmup_deadline_exceedance_count", "measured_deadline_exceedance_count",
        "total_completed_call_deadline_exceedance_count",
    ],
)
def test_timing_schema_recomputes_statistics_and_deadline_counts(field):
    payload, identity = fakes.timing_success(contract)
    payload["measurement"][field] = None
    assert f"measurement.{field}" in schema.validate_success_payload(
        payload, identity, contract, {}
    )


@pytest.mark.parametrize("value", [0.0, -1.0, math.inf, math.nan])
def test_timing_schema_rejects_nonpositive_or_nonfinite_samples(value):
    payload, identity = fakes.timing_success(contract)
    payload["measurement"]["warmed_whole_call_samples_seconds"][0] = value
    assert schema.validate_success_payload(payload, identity, contract, {})


@pytest.mark.parametrize("replacement", [{}, None, "[]", 0, [0.0]])
def test_zero_warmup_schema_rejects_nonlist_or_wrong_element_samples(replacement):
    payload, identity = _zero_warmup_success()
    assert schema.validate_success_payload(payload, identity, contract, {}) == []
    payload["measurement"]["warmup_whole_call_samples_seconds"] = replacement
    errors = schema.validate_success_payload(payload, identity, contract, {})
    assert "measurement.warmup_whole_call_samples_seconds" in errors


@pytest.mark.parametrize("mutation", ["false", "missing", "extra"])
def test_result_schema_rejects_false_or_missing_named_field_detail(mutation):
    payload, identity = fakes.timing_success(contract)
    fields = payload["post_timing_validation"]["field_equality"]
    name = contract.SCALAR_FIELDS[0]
    if mutation == "false":
        fields[name] = False
    elif mutation == "missing":
        fields.pop(name)
    else:
        fields["not_a_result_field"] = True
    assert schema.validate_success_payload(payload, identity, contract, {})


@pytest.mark.parametrize("mutation", ["false", "missing", "extra", "subset", "summary"])
def test_historical_stage_zero_requires_exact_five_field_conjunction(mutation):
    coordinate = next(
        row for row in contract.coordinates("canonical")
        if row["scenario"] == "historical_scan_512"
    )
    fields = {name: True for name in contract.STAGE_ZERO_FIELDS}
    value = {
        "matches": True, "complete_compilation_tree_exact": True,
        "derived_relations_exact": True, "stage_zero_exact": True,
        "stage_zero_field_equality": fields,
    }
    payload = {"worker_role": "parity", "coordinate": coordinate, "parity": value}
    assert schema._field_claims(payload, contract) == []
    if mutation == "false":
        fields[contract.STAGE_ZERO_FIELDS[0]] = False
    elif mutation == "missing":
        fields.pop(contract.STAGE_ZERO_FIELDS[0])
    elif mutation == "extra":
        fields["unrelated"] = True
    elif mutation == "subset":
        value["stage_zero_field_equality"] = {contract.STAGE_ZERO_FIELDS[0]: True}
    else:
        value["stage_zero_exact"] = False
    assert schema._field_claims(payload, contract)


def test_envelope_workload_catalogue_pins_both_route_thresholds():
    assert [
        contract.envelope_workload_contract("current_envelope", f"current_scan_{cost}")[
            "expected_backend_id"
        ]
        for cost in (319, 320, 321)
    ] == [1, 1, 2]
    assert [
        contract.envelope_workload_contract(
            "historical_envelope", f"historical_scan_{cost}"
        )["axis_backend_expected"]
        for cost in (511, 512, 513)
    ] == [True, True, False]


@pytest.mark.parametrize(
    "interface,scenario,field,replacement",
    [
        ("current_envelope", "current_scan_320", "synthetic", False),
        ("current_envelope", "current_scan_320", "reachable_selected_turn_claim", True),
        ("current_envelope", "current_scan_320", "rank", 8),
        ("current_envelope", "current_scan_320", "requested_scan_cost", 321),
        ("current_envelope", "current_scan_320", "expected_valid", False),
        ("current_envelope", "current_scan_320", "expected_backend_id", 2),
        ("historical_envelope", "historical_scan_512", "synthetic", False),
        ("historical_envelope", "historical_scan_512", "reachable_selected_turn_claim", True),
        ("historical_envelope", "historical_scan_512", "rank", 41),
        ("historical_envelope", "historical_scan_512", "requested_scan_cost", 513),
        ("historical_envelope", "historical_scan_512", "axis_backend_expected", False),
    ],
)
def test_envelope_timing_schema_rejects_each_self_reported_workload_mutation(
    interface, scenario, field, replacement
):
    payload, identity = _envelope_timing(interface, scenario)
    assert schema.validate_success_payload(payload, identity, contract, {}) == []
    payload["workload_contract"][field] = replacement
    assert f"workload_contract.{field}" in schema.validate_success_payload(
        payload, identity, contract, {}
    )


@pytest.mark.parametrize("interface,scenario,mutation", [
    ("current_envelope", "current_scan_320", "missing"),
    ("current_envelope", "current_scan_320", "extra"),
    ("historical_envelope", "historical_scan_512", "missing"),
    ("historical_envelope", "historical_scan_512", "extra"),
])
def test_envelope_workload_schema_requires_exact_field_set(
    interface, scenario, mutation
):
    payload, identity = _envelope_timing(interface, scenario)
    if mutation == "missing":
        payload["workload_contract"].pop("synthetic")
    else:
        payload["workload_contract"]["unrelated"] = True
    errors = schema.validate_success_payload(payload, identity, contract, {})
    assert "workload_contract.field_set" in errors


def test_aggregate_schema_rejects_empty_profiles_and_vacuous_completion():
    payload = {
        "profiles": [], "requested_coordinates": contract.coordinates("smoke"),
        "warmups": 0, "repetitions": 2, "deadline_seconds": 1.0,
        "worker_progress": {role: [] for role in contract.WORKER_ROLES},
        "measurement_summary": schema._measurement_summary([], contract),
        "fixture_contract": contract.fixture_contract("smoke"),
        "fixture_contract_sha256": schema.canonical_digest(
            contract.fixture_contract("smoke")
        ),
        "fixture_workers": [],
        "role_completion": {
            role: {"planned": 0, "complete": True} for role in contract.WORKER_ROLES
        },
    }
    errors = schema.validate_aggregate_payload(payload, contract)
    assert "profiles.nonempty" in errors
    assert any(name.endswith(".nonvacuous") for name in errors)
    aggregate = {
        "campaign": "smoke", "profiles": [],
        "requested_coordinates": contract.coordinates("smoke"),
        "protected_comparator_requested": False,
        "worker_progress": {role: [] for role in contract.WORKER_ROLES},
    }
    assert "profiles" in contract._validate_aggregate_plan(aggregate)


@pytest.mark.parametrize(
    "path",
    [
        ("authority_game_evidence",),
        ("authority_game_evidence", "preset_seed_0"),
        ("authority_game_evidence", "preset_seed_0", "accepted_transitions"),
        ("authority_game_evidence", "preset_seed_0", "final"),
        ("authority_game_evidence", "preset_seed_0", "accepted_transitions", 0),
        ("authority_game_evidence", "preset_seed_0", "accepted_transitions", 0,
         "authority_certificate"),
        ("authority_game_evidence", "preset_seed_0", "accepted_transitions", 0,
         "authority_certificate", "raw_authority_mask_0_48"),
        ("authority_game_evidence", "preset_seed_0", "accepted_transitions", 0,
         "acceptance_evidence"),
        ("selected_role_evidence",),
        ("selected_role_evidence", "b0"),
        ("selected_role_evidence", "b0", "coordinate_evidence"),
        ("selected_role_evidence", "b0", "authority_certificate"),
        ("selected_role_evidence", "b0", "workload_contract"),
        ("selected_role_evidence", "b0", "workload_contract", "observed"),
        ("selected_role_evidence", "b0", "accepted_prefix"),
        ("corpora",), ("corpora", "preset"), ("corpora", "max"),
    ],
)
def test_schema_validation_is_total_over_wrong_nested_json_types(tmp_path, path):
    payload, identity, context = fakes.fixture_success(tmp_path, contract, schema)
    _set_path(payload, path, ["wrong nested type"])
    result = schema.validate_success_payload(payload, identity, contract, context)
    assert isinstance(result, list) and result


@pytest.mark.parametrize(
    "path",
    [
        ("coordinate",), ("measurement",),
        ("measurement", "warmup_whole_call_samples_seconds"),
        ("measurement", "warmed_whole_call_samples_seconds"),
        ("measurement", "throughput_semantic_lanes_per_second_samples"),
        ("measurement", "excluded_post_timing_validation_calls"),
        ("measurement", "excluded_post_timing_validation_calls", 0),
        ("post_timing_validation",),
        ("post_timing_validation", "field_equality"),
        ("workload_contract",),
        ("workload_contract", "workload_validation"),
    ],
)
def test_timing_schema_is_total_over_wrong_nested_json_types(path):
    payload, identity = fakes.timing_success(contract)
    _set_path(payload, path, ["wrong nested type"])
    result = schema.validate_success_payload(payload, identity, contract, {})
    assert isinstance(result, list) and result


def test_all_success_statuses_have_empty_failures_and_exact_count_equations(tmp_path):
    fixture, fixture_identity, context = fakes.fixture_success(
        tmp_path, contract, schema
    )
    timing, timing_identity = fakes.timing_success(contract)
    parity = {
        "worker_role": "parity", "failures": [],
        "coordinate": timing["coordinate"],
        "parity": copy.deepcopy(timing["post_timing_validation"]),
        "candidate_executed_before_comparator_in_this_worker": True,
        "timing_worker_output_matches": True,
    }
    protected = {
        "worker_role": "protected", "failures": [],
        "coordinate": timing["coordinate"],
        "candidate_executed_before_protected_comparator_in_this_worker": True,
        "timing_worker_output_matches": True,
        "timing_worker_validation_output_sha256": fakes.SHA,
        "comparator_candidate_output_sha256": fakes.SHA,
        "parity": {
            "matches": True, "public_follow_violation_exact": True,
            "timing_worker_output_matches": True, "lane_count": 1,
            "timing_worker_validation_output_sha256": fakes.SHA,
            "protected_worker_candidate_output_sha256": fakes.SHA,
            "protected_timing_is_not_candidate_performance_evidence": True,
        },
    }
    assert schema.validate_success_payload(
        fixture, fixture_identity, contract, context
    ) == []
    assert schema.validate_success_payload(timing, timing_identity, contract, {}) == []
    assert schema.validate_success_payload(
        parity, {"worker_role": "parity"}, contract, {}
    ) == []
    assert schema.validate_success_payload(
        protected, {"worker_role": "protected"}, contract, {}
    ) == []
    success = {
        "fixture": contract.FIXTURE_READY, "timing": contract.TIMING_MEASURED,
        "parity": contract.PARITY_CONFIRMED, "protected": contract.PROTECTED_CONFIRMED,
    }
    assert all(
        {contract.FAILED, success[role]} == contract.expected_statuses(role)
        for role in contract.WORKER_ROLES
    )
