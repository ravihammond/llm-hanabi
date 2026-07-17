"""Production HSM diagnostics shared by JAXMARL evaluation workflows."""

from __future__ import annotations

import jax
import jaxmarl
import jax.numpy as jnp
import pytest

from obl.obl_train import hsm
from obl.obl_train.hsm.config import semantic_profile_from_config
from obl.obl_train.hsm.contract import MAX_ACTIONS


def _standard_deck() -> list[tuple[int, int]]:
    return [
        (color, rank)
        for color in range(5)
        for rank, copies in enumerate((3, 2, 2, 2, 1))
        for _ in range(copies)
    ]


class _CountingReplaySpine(hsm.ArchiveReplaySpine):
    """Count calls at the public semantic-operation boundary."""

    def __init__(self) -> None:
        super().__init__()
        self.evaluation_count = 0

    def evaluate_hsm(self, archive, request):
        self.evaluation_count += 1
        return super().evaluate_hsm(archive, request)


def test_evaluation_decision_reuses_one_complete_pre_action_result() -> None:
    """Selection, rule diagnostics, metrics, and replay share one HSM result."""

    implementation = _CountingReplaySpine()
    adapter = hsm.JAXMARLHSMAdapter(implementation)
    history = adapter.initialize_history(
        generation_id=135,
        deck_order=_standard_deck(),
        num_players=2,
        source_id="ordinary-evaluation-lane",
    )
    authority_legal = jnp.zeros((21,), dtype=jnp.bool_).at[
        jnp.asarray([5, 10])
    ].set(True)
    profile = semantic_profile_from_config({})

    decision = hsm.evaluate_jaxmarl_diagnostic_decision(
        implementation,
        history.archive,
        authority_legal_mask=authority_legal,
        selected_action_id=jnp.asarray(10, dtype=jnp.int8),
        semantic_profile=profile,
    )
    projected_legal = jnp.zeros((MAX_ACTIONS,), dtype=jnp.bool_).at[
        : authority_legal.shape[0]
    ].set(authority_legal)

    assert implementation.evaluation_count == 1
    assert int(decision.cache_identity.generation_id) == 135
    assert int(decision.cache_identity.target_boundary) == 0
    assert int(decision.cache_identity.evidence_boundary) == 0
    assert int(decision.cache_identity.perspective_player) == 0
    assert int(decision.cache_identity.semantic_profile_id) == 1
    assert jnp.array_equal(
        decision.cache_identity.legal_action_mask,
        decision.cached_result.action_classification.action_valid
        & projected_legal,
    )
    assert int(decision.cached_result.target_boundary) == 0
    assert int(decision.selected_action.target_boundary) == 0
    assert int(decision.next_archive.transition_count) == 1
    assert int(decision.selected_action.selected_action_id) == 10
    assert jnp.array_equal(
        decision.selected_action.rule_follow_mask,
        decision.cached_result.action_classification.rule_follow_mask[:, 10],
    )
    assert jnp.array_equal(
        decision.selected_action.rule_violation_mask,
        decision.cached_result.action_classification.rule_violation_mask[:, 10],
    )
    assert int(decision.selected_action.exact_status) == int(
        decision.cached_result.exact_status
    )
    assert int(decision.selected_action.relaxed_source_count) == int(
        decision.cached_result.relaxed_sources.count
    )
    assert jnp.array_equal(
        decision.selected_action.relaxed_source_valid,
        decision.cached_result.relaxed_sources.valid,
    )
    assert int(decision.metric_delta.decision_count) == 1
    assert int(
        decision.metric_delta.follow_count
        + decision.metric_delta.violation_count
        + decision.metric_delta.neutral_count
    ) == 1

    training_shaped = hsm.evaluate_hsm(
        implementation,
        history.archive,
        target_boundary=jnp.asarray(0, dtype=jnp.int16),
        evidence_boundary=jnp.asarray(0, dtype=jnp.int16),
        perspective_player=jnp.asarray(0, dtype=jnp.int8),
        action_count=jnp.asarray(21, dtype=jnp.int8),
        noop_action_id=jnp.asarray(20, dtype=jnp.int8),
        legal_action_mask=projected_legal,
        semantic_profile=profile,
    )
    hsm.assert_hsm_results_equal(decision.cached_result, training_shaped)


def test_jaxmarl_reset_state_initializes_the_normalized_archive_under_jit() -> None:
    """Ordinary and proxy evaluation can initialize from their authority state."""

    env = jaxmarl.make("hanabi", num_agents=2)
    _, state = env.reset_from_deck_of_pairs(jnp.asarray(_standard_deck()))
    implementation = hsm.ArchiveReplaySpine()

    archive = jax.jit(
        lambda raw_state: hsm.initialize_jaxmarl_evaluation_archive(
            implementation,
            generation_id=jnp.asarray(17, dtype=jnp.uint32),
            state=raw_state,
        )
    )(state)
    expected = hsm.JAXMARLHSMAdapter(implementation).initialize_history(
        generation_id=17,
        deck_order=_standard_deck(),
        num_players=2,
        source_id="fixture",
    )

    hsm.assert_hsm_archives_equal(archive, expected.archive)


def test_invalid_evaluation_decision_publishes_no_result_or_stale_diagnostic() -> None:
    """A fatal authority invariant fails before semantic evaluation or replay."""

    implementation = _CountingReplaySpine()
    history = hsm.JAXMARLHSMAdapter(implementation).initialize_history(
        generation_id=19,
        deck_order=_standard_deck(),
        num_players=2,
        source_id="fatal-evaluation-lane",
    )

    with pytest.raises(ValueError, match="physically legal"):
        hsm.evaluate_jaxmarl_diagnostic_decision(
            implementation,
            history.archive,
            authority_legal_mask=jnp.zeros((21,), dtype=jnp.bool_).at[10].set(True),
            selected_action_id=jnp.asarray(5, dtype=jnp.int8),
            semantic_profile=semantic_profile_from_config({}),
        )

    assert implementation.evaluation_count == 0
    assert int(history.archive.transition_count) == 0


def test_evaluation_metric_rates_publish_explicit_decision_denominators() -> None:
    """Rates are pure reductions and neutral is independent of both masks."""

    implementation = hsm.ArchiveReplaySpine()
    history = hsm.JAXMARLHSMAdapter(implementation).initialize_history(
        generation_id=23,
        deck_order=_standard_deck(),
        num_players=2,
        source_id="proxy-evaluation-lane",
    )
    decision = hsm.evaluate_jaxmarl_diagnostic_decision(
        implementation,
        history.archive,
        authority_legal_mask=jnp.zeros((21,), dtype=jnp.bool_).at[10].set(True),
        selected_action_id=jnp.asarray(10, dtype=jnp.int8),
        semantic_profile=semantic_profile_from_config({}),
    )
    totals = hsm.add_evaluation_metrics(
        hsm.add_evaluation_metrics(
            hsm.empty_evaluation_metric_totals(), decision.metric_delta
        ),
        decision.metric_delta,
    )

    rates = hsm.evaluation_metric_rates(totals)

    assert int(rates.decision_denominator) == 2
    assert float(rates.follow_rate + rates.violation_rate + rates.neutral_rate) == 1.0
    assert jnp.array_equal(
        rates.rule_follow_rate,
        totals.rule_follow_count / rates.decision_denominator,
    )
    assert jnp.array_equal(
        rates.rule_violation_rate,
        totals.rule_violation_count / rates.decision_denominator,
    )
