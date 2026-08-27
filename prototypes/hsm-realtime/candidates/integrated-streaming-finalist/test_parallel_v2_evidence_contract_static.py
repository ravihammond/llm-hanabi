"""Import-light contract and mutation tests for parallel-v2 evidence."""

from __future__ import annotations

import copy

import parallel_v2_evidence_contract as contract
import parallel_v2_evidence_provenance as provenance
import parallel_v2_evidence_schema as schema
import parallel_v2_evidence_schema_binding as binding_schema
import parallel_v2_evidence_schema_common as common
import parallel_v2_evidence_schema_environment as environment_schema
import parallel_v2_evidence_schema_fixture as fixture_schema
import parallel_v2_evidence_schema_identity as identity_schema
import parallel_v2_evidence_schema_runtime as runtime_schema
import parallel_v2_evidence_test_fakes as fakes


def _workers_by_profile_and_games(plan: dict) -> dict[tuple[str, int], dict]:
    """Index an immutable plan without weakening its exact-order checks."""

    return {
        (
            worker["coordinate"]["profile"],
            worker["coordinate"]["logical_games"],
        ): worker
        for worker in plan["workers"]
    }


def test_screen_catalogue_is_exact_and_permanently_nonqualifying() -> None:
    """Pin B42, seven families, counts, controls, widths, and scope labels."""

    plan = contract.campaign_plan("screen")
    assert plan["game_width_mapping"] == [[1, 1], [2, 2], [4, 4], [8, 8], [10, 16]]
    assert len(plan["workers"]) == 10
    assert plan["selected_call_coordinate_count"] == 70
    assert plan["warmup_call_count"] == 140
    assert plan["measured_call_count"] == 350
    assert plan["paired_probe_coordinate_count"] == 70
    assert plan["paired_probe_pair_count"] == 350
    assert plan["controls"]["warmups"] == 2
    assert plan["controls"]["repetitions"] == 5
    assert plan["controls"]["probe_pairs"] == 5
    for worker in plan["workers"]:
        assert worker["selected_call_coordinate_count"] == 7
        assert [case["case_id"] for case in worker["cases"]] == [
            "preset-b0",
            "preset-b18",
            "preset-b42-axis",
            "preset-b46",
            "preset-b51-two-pass",
            "max-history-b71",
            "repair-mix-r0",
        ]
    assert plan["compiled_common_caller_qualified"] is False
    assert plan["project_selected_rollout_timing_qualified"] is False
    assert plan["component_whole_call_scope_only"] is True
    assert contract.SCREEN_COMPLETE == "SCREEN_COMPLETE_NONQUALIFYING"


def test_qualification_catalogue_pins_all_derived_counts_and_stress_rows() -> None:
    """Pin 430 coordinates/profile and explicitly synthetic late-history peers."""

    plan = contract.campaign_plan("qualification")
    indexed = _workers_by_profile_and_games(plan)
    expected_by_games = {1: 128, 2: 53, 4: 133, 8: 57, 10: 59}
    for profile in contract.PROFILES:
        assert {
            games: indexed[(profile, games)]["selected_call_coordinate_count"]
            for games in expected_by_games
        } == expected_by_games
    assert plan["selected_call_coordinate_count"] == 860
    assert plan["warmup_call_count"] == 1720
    assert plan["measured_call_count"] == 7740
    assert plan["paired_probe_coordinate_count"] == 136
    assert plan["paired_probe_pair_count"] == 952
    assert plan["controls"]["repetitions"] == 9
    assert plan["controls"]["probe_pairs"] == 7
    for profile in contract.PROFILES:
        for games, peer_count in ((8, 4), (10, 6)):
            cases = indexed[(profile, games)]["cases"]
            stress = [case for case in cases if case["synthetic_peer_stress"]]
            assert len(stress) == 1
            assert stress[0]["active_lanes"] == games
            assert len(set(stress[0]["seeds"])) == 4
            assert games - len(set(stress[0]["seeds"])) == peer_count
    assert plan["experimental_outer_widths"] == [32, 64]
    assert plan["experimental_outer_widths_qualified"] is False
    assert plan["qualification_outer_widths_above_16_supported"] is False


def test_fixture_schema_recomputes_certificates_manifest_and_top_digests() -> None:
    """Reject authority or manifest mutations even when adjacent flags stay true."""

    result = fakes.fixture_result()
    identity = fakes.identity("fixture")
    assert fixture_schema.validate_fixture_result(result, identity) == []

    changed_mask = copy.deepcopy(result)
    changed_mask["authority_certificate_table"][0][
        "raw_authority_mask_0_48_sha256"
    ] = fakes.OTHER_SHA
    assert fixture_schema.validate_fixture_result(changed_mask, identity)

    changed_table_digest = copy.deepcopy(result)
    changed_table_digest["authority_certificate_table_sha256"] = fakes.OTHER_SHA
    assert fixture_schema.validate_fixture_result(changed_table_digest, identity)

    changed_manifest_digest = copy.deepcopy(result)
    changed_manifest_digest["fixture_manifest_sha256"] = fakes.OTHER_SHA
    assert fixture_schema.validate_fixture_result(changed_manifest_digest, identity)

    changed_integer = copy.deepcopy(result)
    changed_integer["authority_certificate_table"][0]["raw_legal_count"] = True
    assert fixture_schema.validate_fixture_result(changed_integer, identity)
    changed_activity = copy.deepcopy(result)
    changed_activity["fixture_manifest"]["cases"][0]["turns"][0][
        "active_count"
    ] = True
    assert fixture_schema.validate_fixture_result(changed_activity, identity)


def test_runtime_schema_recomputes_field_and_state_digest_pairs() -> None:
    """Reject unequal digest pairs while all emitted equality Booleans remain true."""

    identity = fakes.identity("audit")
    result = fakes.audit_result()
    assert runtime_schema.validate_role_result(result, identity) == []

    changed_field = copy.deepcopy(result)
    changed_field["parity_rows"][0]["scalar"][
        "all_scalar_field_digest_pairs"
    ]["0"]["request_action_valid"][1] = fakes.OTHER_SHA
    assert changed_field["parity_rows"][0]["scalar"]["matches"] is True
    assert runtime_schema.validate_role_result(changed_field, identity)

    changed_state = copy.deepcopy(result)
    changed_state["parity_rows"][0]["scalar"][
        "all_retained_state_digest_pairs"
    ]["1"][1] = fakes.OTHER_SHA
    assert changed_state["parity_rows"][0]["scalar"][
        "all_retained_state_leaves"
    ] == [True, True]
    assert runtime_schema.validate_role_result(changed_state, identity)


def test_aggregate_joins_exact_fixture_coordinates_actions_and_identity() -> None:
    """Reject same-length swaps and fixture SHA/size identity substitutions."""

    progress = fakes.binding_progress()
    errors: list[str] = []
    binding_schema.bind_fixture_coordinates(progress, errors)
    assert errors == []

    swapped = copy.deepcopy(progress)
    measurement = swapped["timing"][0]["payload"]["result"]["measurements"][0]
    measurement["authority_coordinates"].reverse()
    measurement["selected_action_ids"].reverse()
    errors = []
    binding_schema.bind_fixture_coordinates(swapped, errors)
    assert "aggregate.fixture_coordinate_binding.0.0" in errors

    changed_identity = copy.deepcopy(progress)
    changed_identity["memory"][0]["identity"]["fixture_sha256"] = fakes.OTHER_SHA
    changed_identity["audit"][0]["identity"]["fixture_byte_length"] = 101
    changed_identity["timing"][0]["identity"][
        "fixture_manifest_sha256"
    ] = fakes.OTHER_SHA
    errors = []
    binding_schema.bind_fixture_coordinates(changed_identity, errors)
    assert "aggregate.fixture_identity_binding.memory.0" in errors
    assert "aggregate.fixture_identity_binding.audit.0" in errors
    assert "aggregate.fixture_identity_binding.timing.0" in errors


def test_aggregate_joins_timing_validation_to_later_audit_digest() -> None:
    """Reject a later audit digest that does not match excluded timing output."""

    progress = fakes.binding_progress()
    errors: list[str] = []
    binding_schema.bind_timing_audit_digests(progress, errors)
    assert errors == []
    progress["audit"][0]["payload"]["result"]["parity_rows"][0][
        "audit_candidate_output_sha256"
    ] = fakes.OTHER_SHA
    binding_schema.bind_timing_audit_digests(progress, errors)
    assert "aggregate.digest_binding.0.0" in errors


def test_memory_compilation_and_wrapper_ru_maxrss_are_independently_bound() -> None:
    """Reject invalid memory analysis and a wrapper/result RSS mismatch."""

    payload, identity = fakes.worker_payload("memory")
    assert schema.validate_worker_payload(payload, identity) == []

    changed_analysis = copy.deepcopy(payload)
    changed_analysis["result"]["memory_only_candidate_compilation"][
        "memory_analysis"
    ]["temp_size_in_bytes"] = -1
    assert schema.validate_worker_payload(changed_analysis, identity)

    changed_rss = copy.deepcopy(payload)
    changed_rss["worker_lifetime_ru_maxrss_native_units"] = 101
    assert "memory.ru_maxrss_binding" in schema.validate_worker_payload(
        changed_rss, identity
    )


def test_worker_source_manifest_rejects_a_same_path_size_mutation() -> None:
    """Reject source drift even when the manifested path set stays unchanged."""

    payload, identity = fakes.worker_payload("memory")
    changed = copy.deepcopy(payload)
    changed["source_provenance_after"] = copy.deepcopy(
        changed["source_provenance_after"]
    )
    changed["source_provenance_after"]["source_manifest"]["files"]["fake.py"][
        "byte_length"
    ] = 2
    errors = schema.validate_worker_payload(changed, identity)
    assert any("manifest_sha256" in error or "provenance_exact" in error for error in errors)


def test_source_manifest_declares_integrated_dynamic_dependency_closure() -> None:
    """Pin every path dynamically loaded by the frozen integrated candidate."""

    expected = {
        "chronology-retained/chronology_retained.py",
        "historical-factorized/factorized.py",
        "historical-factorized/adapter.py",
        "integrated-retained-factorized/direct_current_context.py",
        "historical-derived-streaming/streaming.py",
        "integrated-dense-engine/current_action.py",
        "final-streaming-classifier/streaming_classifier.py",
        "frontier-subset-dp/frontier_dp.py",
        "dense-physical-mask/dense_mask.py",
        "integrated-dense-engine/historical_dense.py",
        "chronology-direct/chronology_direct.py",
        "integrated-dense-engine/accepted_history.py",
        "integrated-dense-engine/normalizer.py",
        "integrated-dense-engine/selected_classifier.py",
        "integrated-dense-engine/frame_solver.py",
        "integrated-dense-engine/historical_classifier.py",
        "final-streaming-classifier/certificates.py",
        "sparse-rectangle-backend/backend.py",
    }
    observed = {
        str(path.relative_to(provenance.CANDIDATES))
        for path in provenance.CANDIDATE_DEPENDENCIES
    }
    assert observed == expected
    assert len(provenance.CANDIDATE_DEPENDENCIES) == 18
    local = {
        path.name for path in provenance.source_paths()
        if path.parent == provenance.HERE
    }
    assert {
        "parallel_v2_evidence_schema_common.py",
        "parallel_v2_evidence_schema_identity.py",
        "parallel_v2_evidence_schema_environment.py",
        "parallel_v2_evidence_schema_binding.py",
        "parallel_v2_evidence.py",
        "test_parallel_v2_evidence_contract_static.py",
        "test_parallel_v2_evidence_supervision_static.py",
    }.issubset(local)


def test_strict_plan_and_runtime_counts_reject_boolean_integers() -> None:
    """Reject JSON Booleans substituted into exact plan and compile counts."""

    plan = contract.campaign_plan("screen")
    changed_plan = copy.deepcopy(plan)
    changed_plan["schema_version"] = True
    assert contract.validate_plan(changed_plan, "screen")
    changed_count = copy.deepcopy(plan)
    changed_count["selected_call_coordinate_count"] = True
    assert contract.validate_plan(changed_count, "screen")

    result = fakes.timing_result()
    identity = fakes.identity("timing")
    result["compilation"]["candidate_compile_count"] = True
    assert runtime_schema.validate_role_result(result, identity)
    changed_schedule = fakes.timing_result()
    changed_schedule["excluded_output_validations"][0]["first"]["schedule"][
        "observed_schedule_config"
    ]["outer_width"] = True
    changed_schedule["excluded_output_validations"][0]["first"]["schedule"][
        "schedule_config_matches"
    ] = 1
    assert runtime_schema.validate_role_result(changed_schedule, identity)
    assert not common.json_exact(
        {"sample_count": True, "gate": 1},
        {"sample_count": 1, "gate": True},
    )


def test_identity_cross_binding_rejects_controls_source_and_path_mutations() -> None:
    """Bind one identity to exact controls, source, sequence, and path family."""

    payload, identity = fakes.worker_payload("timing")
    plan = fakes.mini_plan()
    aggregate = fakes.aggregate_identity_context()
    source_sha = payload["source_provenance_before"]["manifest_sha256"]
    _, errors = identity_schema.validate_identity(
        identity, role="timing", index=0, plan=plan, aggregate=aggregate,
        launcher_source_sha256=source_sha, capability_sha256=fakes.SHA,
    )
    assert errors == []

    for mutate in (
        lambda row: row.__setitem__("sequence_index", True),
        lambda row: row.__setitem__("authorization_version", True),
        lambda row: row["worker_plan_controls"].__setitem__("warmups", True),
        lambda row: row.__setitem__("source_manifest_sha256", fakes.OTHER_SHA),
        lambda row: row.__setitem__("worker_output_path", row["fixture_path"]),
    ):
        changed = copy.deepcopy(identity)
        mutate(changed)
        _, errors = identity_schema.validate_identity(
            changed, role="timing", index=0, plan=plan, aggregate=aggregate,
            launcher_source_sha256=source_sha, capability_sha256=fakes.SHA,
        )
        assert errors


def test_every_role_runtime_is_deeply_typed_and_dependency_bound() -> None:
    """Reject a malformed device ID from each non-timing evidence role."""

    for role in ("fixture", "audit", "memory"):
        payload, identity = fakes.worker_payload(role)
        assert schema.validate_worker_payload(payload, identity) == []
        changed = copy.deepcopy(payload)
        changed["runtime_environment"]["devices"][0]["id"] = False
        assert schema.validate_worker_payload(changed, identity)
    assert environment_schema.validate_runtime_environment(
        fakes.runtime_environment(), fakes.source_provenance()
    ) == []
    progress = fakes.binding_progress()
    provenance_row = fakes.source_provenance()
    assert environment_schema.reference_host(progress, provenance_row) is True
    for role in ("fixture", "audit", "memory"):
        changed = copy.deepcopy(progress)
        changed[role][0]["payload"]["runtime_environment"]["jax_version"] = "0.4.32"
        assert environment_schema.reference_host(changed, provenance_row) is False


def test_paired_adapter_timings_carry_exact_component_scope_labels() -> None:
    """Reject direct paired durations with a broader workflow claim."""

    result = fakes.audit_result()
    identity = fakes.identity("audit")
    assert runtime_schema.validate_role_result(result, identity) == []
    result["project_selected_rollout_timing_claim"] = True
    assert "audit.paired_timing_labels" in runtime_schema.validate_role_result(
        result, identity
    )
