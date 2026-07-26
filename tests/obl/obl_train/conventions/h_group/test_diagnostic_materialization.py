"""Host validation and materialization of canonical HSM diagnostics."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import pytest

from obl.obl_train.conventions import h_group
from obl.obl_train.conventions.h_group.contract import (
    MAX_ACTIONS,
    MAX_DIAGNOSES,
    HSMEvaluationRequest,
    HSMFullDiagnosticPayload,
    ObligationKind,
    empty_hsm_result,
)
from obl.obl_train.conventions.h_group.outcomes import (
    empty_full_diagnostic_computation,
    full_diagnostic_outcome,
)
from obl.obl_train.conventions.h_group.semantics import (
    HSMHostContractViolation,
    HSMNumericEvaluationFailure,
    materialize_full_diagnostic_outcome,
)


def _request() -> HSMEvaluationRequest:
    """Return the smallest supported full-diagnostic coordinate."""

    return HSMEvaluationRequest(
        target_boundary=jnp.asarray(0, dtype=jnp.int16),
        evidence_boundary=jnp.asarray(0, dtype=jnp.int16),
        perspective_player=jnp.asarray(0, dtype=jnp.int8),
        action_count=jnp.asarray(21, dtype=jnp.int8),
        noop_action_id=jnp.asarray(20, dtype=jnp.int8),
        legal_action_mask=(jnp.arange(MAX_ACTIONS, dtype=jnp.int16) < 21),
        semantic_profile=h_group.semantic_profile_from_config({}),
    )


def _valid_two_diagnosis_payload() -> HSMFullDiagnosticPayload:
    """Build a complete correlated fixture with recomputable projections."""

    request = _request()
    result = empty_hsm_result(
        generation_id=jnp.asarray(41, dtype=jnp.uint32),
        request=request,
    )
    computation = empty_full_diagnostic_computation(result)
    diagnosis_classification = computation.diagnoses.action_classification.replace(
        available=(
            computation.diagnoses.action_classification.available.at[:2].set(True)
        ),
        final_follow_mask=(
            computation.diagnoses.action_classification.final_follow_mask.at[0, 1].set(
                True
            )
        ),
        final_violation_mask=(
            computation.diagnoses.action_classification.final_violation_mask.at[
                1, 2
            ].set(True)
        ),
    )
    diagnoses = computation.diagnoses.replace(
        count=jnp.asarray(2, dtype=jnp.int32),
        valid=computation.diagnoses.valid.at[:2].set(True),
        physical_guard=computation.diagnoses.physical_guard.replace(
            count=computation.diagnoses.physical_guard.count.at[:2].set(1),
            valid=computation.diagnoses.physical_guard.valid.at[:2, 0].set(True),
            card_valid=(
                computation.diagnoses.physical_guard.card_valid.at[0, 0, 0]
                .set(True)
                .at[1, 0, 1]
                .set(True)
            ),
            identity_domain_mask=(
                computation.diagnoses.physical_guard.identity_domain_mask.at[0, 0, 0]
                .set(jnp.uint32(1))
                .at[1, 0, 1]
                .set(jnp.uint32(2))
            ),
            physical_feasibility_proven=(
                computation.diagnoses.physical_guard.physical_feasibility_proven.at[
                    :2, 0
                ].set(True)
            ),
            evidence_boundary=(
                computation.diagnoses.physical_guard.evidence_boundary.at[:2, 0].set(0)
            ),
            semantic_profile_id=(
                computation.diagnoses.physical_guard.semantic_profile_id.at[:2, 0].set(
                    result.semantic_profile_id
                )
            ),
        ),
        action_classification=diagnosis_classification,
    )
    aggregate_classification = result.action_classification.replace(
        available=jnp.asarray(True, dtype=jnp.bool_),
        final_violation_mask=result.action_classification.final_violation_mask.at[
            2
        ].set(True),
    )
    consensus_classification = result.action_classification.replace(
        available=jnp.asarray(True, dtype=jnp.bool_),
    )
    return HSMFullDiagnosticPayload(
        result=result.replace(action_classification=aggregate_classification),
        diagnoses=diagnoses,
        consensus=computation.consensus.replace(
            action_classification=consensus_classification
        ),
    )


def _payload_with_partial_semantic_rows() -> HSMFullDiagnosticPayload:
    """Add diagnosis-specific rows whose aggregate is a union, not consensus."""

    payload = _valid_two_diagnosis_payload()
    diagnosis_connections = payload.diagnoses.play_connections.replace(
        valid=payload.diagnoses.play_connections.valid.at[0, 0].set(True),
        source_transition_index=(
            payload.diagnoses.play_connections.source_transition_index.at[0, 0].set(0)
        ),
        available_from_boundary=(
            payload.diagnoses.play_connections.available_from_boundary.at[0, 0].set(1)
        ),
        provenance_id=payload.diagnoses.play_connections.provenance_id.at[0, 0].set(0),
        focus_card_id=payload.diagnoses.play_connections.focus_card_id.at[0, 0].set(0),
        focus_identity_mask=(
            payload.diagnoses.play_connections.focus_identity_mask.at[0, 0].set(
                jnp.uint32(1)
            )
        ),
    )
    aggregate_connections = payload.result.play_connections.replace(
        valid=payload.result.play_connections.valid.at[0].set(True),
        source_transition_index=(
            payload.result.play_connections.source_transition_index.at[0].set(0)
        ),
        available_from_boundary=(
            payload.result.play_connections.available_from_boundary.at[0].set(1)
        ),
        provenance_id=payload.result.play_connections.provenance_id.at[0].set(0),
        focus_card_id=payload.result.play_connections.focus_card_id.at[0].set(0),
        focus_identity_mask=(
            payload.result.play_connections.focus_identity_mask.at[0].set(jnp.uint32(1))
        ),
    )
    diagnosis_obligations = payload.diagnoses.obligations.replace(
        valid=payload.diagnoses.obligations.valid.at[1, 0].set(True),
        source_transition_index=(
            payload.diagnoses.obligations.source_transition_index.at[1, 0].set(0)
        ),
        available_from_boundary=(
            payload.diagnoses.obligations.available_from_boundary.at[1, 0].set(1)
        ),
        provenance_id=payload.diagnoses.obligations.provenance_id.at[1, 0].set(0),
        kind=payload.diagnoses.obligations.kind.at[1, 0].set(
            int(ObligationKind.PROMPT)
        ),
        owner_player=payload.diagnoses.obligations.owner_player.at[1, 0].set(1),
        focus_card_id=payload.diagnoses.obligations.focus_card_id.at[1, 0].set(1),
        focus_identity_mask=(
            payload.diagnoses.obligations.focus_identity_mask.at[1, 0].set(
                jnp.uint32(2)
            )
        ),
        candidate_count=payload.diagnoses.obligations.candidate_count.at[1, 0].set(1),
        current_candidate_index=(
            payload.diagnoses.obligations.current_candidate_index.at[1, 0].set(0)
        ),
        candidate_card_ids=(
            payload.diagnoses.obligations.candidate_card_ids.at[1, 0, 0].set(2)
        ),
        candidate_identity_masks=(
            payload.diagnoses.obligations.candidate_identity_masks.at[1, 0, 0].set(
                jnp.uint32(4)
            )
        ),
    )
    aggregate_obligations = payload.result.obligations.replace(
        valid=payload.result.obligations.valid.at[0].set(True),
        source_transition_index=(
            payload.result.obligations.source_transition_index.at[0].set(0)
        ),
        available_from_boundary=(
            payload.result.obligations.available_from_boundary.at[0].set(1)
        ),
        provenance_id=payload.result.obligations.provenance_id.at[0].set(0),
        kind=payload.result.obligations.kind.at[0].set(int(ObligationKind.PROMPT)),
        owner_player=payload.result.obligations.owner_player.at[0].set(1),
        focus_card_id=payload.result.obligations.focus_card_id.at[0].set(1),
        focus_identity_mask=(
            payload.result.obligations.focus_identity_mask.at[0].set(jnp.uint32(2))
        ),
        candidate_count=payload.result.obligations.candidate_count.at[0].set(1),
        current_candidate_index=(
            payload.result.obligations.current_candidate_index.at[0].set(0)
        ),
        candidate_card_ids=payload.result.obligations.candidate_card_ids.at[0, 0].set(
            2
        ),
        candidate_identity_masks=(
            payload.result.obligations.candidate_identity_masks.at[0, 0].set(
                jnp.uint32(4)
            )
        ),
    )
    return payload.replace(
        result=payload.result.replace(
            play_connections=aggregate_connections,
            obligations=aggregate_obligations,
        ),
        diagnoses=payload.diagnoses.replace(
            play_connections=diagnosis_connections,
            obligations=diagnosis_obligations,
        ),
    )


def test_aggregate_semantic_rows_are_the_union_and_consensus_is_intersection() -> None:
    """Diagnosis-specific aligned rows publish in aggregate but not consensus."""

    materialized = h_group.materialize_full_diagnostic(
        _payload_with_partial_semantic_rows()
    )

    assert sum(len(row.play_connections) for row in materialized.diagnoses) == 1
    assert sum(len(row.connection_obligations) for row in materialized.diagnoses) == 1
    assert materialized.consensus.play_connections == ()
    assert materialized.consensus.connection_obligations == ()


def test_correlated_rows_reject_metadata_disagreement_between_valid_diagnoses() -> None:
    """The same aligned row cannot mean two different things."""

    payload = _payload_with_partial_semantic_rows()
    connections = jax.tree_util.tree_map(
        lambda value: value.at[1, 0].set(value[0, 0]),
        payload.diagnoses.play_connections,
    )
    connections = connections.replace(
        focus_card_id=connections.focus_card_id.at[1, 0].set(3)
    )
    corrupt = payload.replace(
        diagnoses=payload.diagnoses.replace(play_connections=connections),
        consensus=payload.consensus.replace(
            play_connections=payload.result.play_connections
        ),
    )

    with pytest.raises(
        HSMHostContractViolation,
        match="disagree on Play Connections metadata focus_card_id",
    ):
        h_group.materialize_full_diagnostic(corrupt)


def test_host_materialization_orders_exact_diagnoses_not_device_rows() -> None:
    """Presentation and JSON order do not depend on exact-search discovery order."""

    payload = _valid_two_diagnosis_payload()
    canonical = h_group.materialize_full_diagnostic(payload)

    reverse = jnp.arange(MAX_DIAGNOSES).at[0].set(1).at[1].set(0)
    reordered = payload.replace(
        diagnoses=jax.tree_util.tree_map(
            lambda value: (
                value[reverse]
                if value.ndim > 0 and value.shape[0] == MAX_DIAGNOSES
                else value
            ),
            payload.diagnoses,
        )
    )
    materialized_reordered = h_group.materialize_full_diagnostic(reordered)

    assert materialized_reordered == canonical
    assert materialized_reordered.to_json_bytes() == canonical.to_json_bytes()


def test_transport_uses_one_sha_identity_and_opaque_symbolic_guards() -> None:
    """Host JSON exposes commitments, never masks, worlds, or hidden identities."""

    materialized = h_group.materialize_full_diagnostic(_valid_two_diagnosis_payload())
    encoded = materialized.to_json_bytes()

    assert materialized.semantic_program_id.startswith("sha256:")
    assert len(materialized.semantic_program_id) == len("sha256:") + 64
    assert all(
        clause.startswith("sha256:")
        for diagnosis in materialized.diagnoses
        for clause in diagnosis.physical_guard.clause_ids
    )
    assert b"identity_domain_mask" not in encoded
    assert b"world_ids" not in encoded
    assert b"card_domains" not in encoded


def test_materializer_filters_nonclaims_and_inactive_consensus_values() -> None:
    """False/false classifications and inactive consensus values stay absent."""

    materialized = h_group.materialize_full_diagnostic(_valid_two_diagnosis_payload())

    assert materialized.aggregate_action_classifications == (
        h_group.MaterializedClassification(
            action_id=2,
            classifier="hierarchy-resolved",
            follow=False,
            violation=True,
        ),
    )
    assert materialized.consensus.classifications == ()
    assert materialized.consensus.semantic_values == ()
    assert all(
        row.follow or row.violation
        for diagnosis in materialized.diagnoses
        for row in diagnosis.classifications
    )


def test_deep_validator_rejects_guard_application_and_aggregate_drift() -> None:
    """Neither a corrupt guard nor a stale aggregate can cross publication."""

    payload = _valid_two_diagnosis_payload()
    corrupt_guard = payload.replace(
        diagnoses=payload.diagnoses.replace(
            physical_guard=payload.diagnoses.physical_guard.replace(
                application_applicable=(
                    payload.diagnoses.physical_guard.application_applicable.at[
                        0, 0, 0
                    ].set(True)
                )
            )
        )
    )
    with pytest.raises(
        HSMHostContractViolation,
        match="application assignment",
    ):
        h_group.materialize_full_diagnostic(corrupt_guard)

    stale_aggregate = payload.replace(
        result=payload.result.replace(
            action_classification=payload.result.action_classification.replace(
                final_violation_mask=(
                    payload.result.action_classification.final_violation_mask.at[2].set(
                        False
                    )
                )
            )
        )
    )
    with pytest.raises(HSMHostContractViolation, match="do not recompute"):
        h_group.materialize_full_diagnostic(stale_aggregate)


def test_deep_validator_rejects_shape_padding_and_duplicate_signatures() -> None:
    """Fixed shapes, canonical padding, and exact signature uniqueness are enforced."""

    payload = _valid_two_diagnosis_payload()
    bad_shape = payload.replace(
        diagnoses=payload.diagnoses.replace(
            physical_guard=payload.diagnoses.physical_guard.replace(
                card_valid=payload.diagnoses.physical_guard.card_valid[:, :, :-1]
            )
        )
    )
    with pytest.raises(HSMHostContractViolation, match="shape"):
        h_group.materialize_full_diagnostic(bad_shape)

    bad_padding = payload.replace(
        diagnoses=payload.diagnoses.replace(
            physical_guard=payload.diagnoses.physical_guard.replace(
                identity_domain_mask=(
                    payload.diagnoses.physical_guard.identity_domain_mask.at[
                        0, 1, 0
                    ].set(jnp.uint32(1))
                )
            )
        )
    )
    with pytest.raises(HSMHostContractViolation, match="padding"):
        h_group.materialize_full_diagnostic(bad_padding)

    duplicate = payload.replace(
        diagnoses=payload.diagnoses.replace(
            action_classification=(
                payload.diagnoses.action_classification.replace(
                    final_follow_mask=(
                        payload.diagnoses.action_classification.final_follow_mask.at[
                            :2
                        ].set(False)
                    ),
                    final_violation_mask=(
                        payload.diagnoses.action_classification.final_violation_mask.at[
                            :2, 2
                        ].set(True)
                    ),
                )
            )
        ),
        result=payload.result.replace(
            action_classification=payload.result.action_classification.replace(
                final_violation_mask=(
                    payload.result.action_classification.final_violation_mask.at[2].set(
                        True
                    )
                )
            )
        ),
        consensus=payload.consensus.replace(
            action_classification=(
                payload.consensus.action_classification.replace(
                    final_violation_mask=(
                        payload.consensus.action_classification.final_violation_mask.at[
                            2
                        ].set(True)
                    )
                )
            )
        ),
    )
    with pytest.raises(HSMHostContractViolation, match="duplicate semantic signatures"):
        h_group.materialize_full_diagnostic(duplicate)


def test_typed_numeric_failure_is_selected_before_success_materialization() -> None:
    """A failed outcome raises its typed failure and never decodes padded success."""

    request = _request()
    payload = _valid_two_diagnosis_payload()
    failed_result = payload.result.replace(
        capacity_diagnostics=payload.result.capacity_diagnostics.replace(
            within_proven_capacity=jnp.asarray(False, dtype=jnp.bool_)
        )
    )
    outcome = full_diagnostic_outcome(
        empty_full_diagnostic_computation(failed_result),
        request,
    )

    with pytest.raises(HSMNumericEvaluationFailure) as raised:
        materialize_full_diagnostic_outcome(outcome)

    assert int(raised.value.failure.category) > 0
    assert int(raised.value.failure.phase) > 0
