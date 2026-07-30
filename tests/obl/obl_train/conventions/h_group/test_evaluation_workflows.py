"""Canonical HSM diagnostics shared by JAXMARL evaluation workflows."""

from __future__ import annotations

import jax
import jaxmarl
import jax.numpy as jnp
import pytest

from obl.obl_train.conventions import h_group
from obl.obl_train.conventions.h_group.config import semantic_profile_from_config
from obl.obl_train.conventions.h_group.contract import (
    MAX_ACTIONS,
    empty_hsm_result,
)
from obl.obl_train.conventions.h_group.outcomes import full_diagnostic_outcome


def _standard_deck() -> list[tuple[int, int]]:
    """Build one complete standard Hanabi deck.

    Returns:
        Canonical ``(color, rank)`` pairs in deterministic order.
    """

    return [
        (color, rank)
        for color in range(5)
        for rank, copies in enumerate((3, 2, 2, 2, 1))
        for _ in range(copies)
    ]


def test_evaluation_generation_ids_are_nonzero_and_distinct_per_game_seed() -> None:
    """Archive Generation IDs distinguish consecutive evaluation games."""

    game_seed_keys = jax.vmap(jax.random.PRNGKey)(jnp.arange(3))

    generation_ids = jax.vmap(h_group.evaluation_generation_id)(game_seed_keys)

    assert jnp.all(generation_ids != 0)
    assert len(set(map(int, generation_ids))) == 3
    assert (
        int(
            h_group.evaluation_generation_id(
                jnp.asarray([0, jnp.iinfo(jnp.uint32).max], dtype=jnp.uint32)
            )
        )
        != 0
    )


class _CountingReplaySpine(h_group.ArchiveReplaySpine):
    """Count calls at the public semantic-operation boundary."""

    def __init__(self) -> None:
        super().__init__()
        self.evaluation_count = 0

    def evaluate_hsm(
        self,
        archive,
        request,
        *,
        output_mode,
        selected_action_id,
    ):
        self.evaluation_count += 1
        return super().evaluate_hsm(
            archive,
            request,
            output_mode=output_mode,
            selected_action_id=selected_action_id,
        )


def test_evaluation_decision_reuses_one_complete_pre_action_result() -> None:
    """Selection, rule diagnostics, metrics, and replay share one HSM result."""

    implementation = _CountingReplaySpine()
    adapter = h_group.JAXMARLHSMAdapter(implementation)
    history = adapter.initialize_history(
        generation_id=135,
        deck_order=_standard_deck(),
        num_players=2,
        source_id="ordinary-evaluation-lane",
    )
    authority_legal = (
        jnp.zeros((21,), dtype=jnp.bool_).at[jnp.asarray([5, 10])].set(True)
    )
    profile = semantic_profile_from_config({})

    decision = h_group.evaluate_jaxmarl_diagnostic_decision(
        implementation,
        history.archive,
        authority_legal_mask=authority_legal,
        selected_action_id=jnp.asarray(10, dtype=jnp.int8),
        semantic_profile=profile,
    )
    projected_legal = (
        jnp.zeros((MAX_ACTIONS,), dtype=jnp.bool_)
        .at[: authority_legal.shape[0]]
        .set(authority_legal)
    )

    assert implementation.evaluation_count == 1
    assert int(decision.cache_identity.generation_id) == 135
    assert int(decision.cache_identity.target_boundary) == 0
    assert int(decision.cache_identity.evidence_boundary) == 0
    assert int(decision.cache_identity.perspective_player) == 0
    assert int(decision.cache_identity.semantic_profile_id) == 1
    assert jnp.array_equal(
        decision.cache_identity.legal_action_mask,
        decision.cached_result.action_classification.action_valid & projected_legal,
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
    assert int(decision.metric_delta.decision_count) == 1
    assert int(decision.metric_delta.within_proven_capacity_count) == int(
        decision.cached_result.capacity_diagnostics.within_proven_capacity
    )
    assert int(decision.metric_delta.connection_count) == int(
        decision.cached_result.capacity_diagnostics.connection_count
    )
    assert int(decision.metric_delta.obligation_count) == int(
        decision.cached_result.capacity_diagnostics.obligation_count
    )
    assert (
        int(
            decision.metric_delta.follow_count
            + decision.metric_delta.violation_count
            + decision.metric_delta.neutral_count
        )
        == 1
    )

    training_outcome = h_group.evaluate_hsm(
        implementation,
        history.archive,
        target_boundary=jnp.asarray(0, dtype=jnp.int16),
        evidence_boundary=jnp.asarray(0, dtype=jnp.int16),
        perspective_player=jnp.asarray(0, dtype=jnp.int8),
        action_count=jnp.asarray(21, dtype=jnp.int8),
        noop_action_id=jnp.asarray(20, dtype=jnp.int8),
        legal_action_mask=projected_legal,
        semantic_profile=profile,
        output_mode=h_group.FullDiagnosticMode(),
    )
    training_shaped = training_outcome.success.result
    h_group.assert_hsm_results_equal(decision.cached_result, training_shaped)


def test_jaxmarl_reset_state_initializes_the_normalized_archive_under_jit() -> None:
    """Ordinary and proxy evaluation can initialize from their authority state."""

    env = jaxmarl.make("hanabi", num_agents=2)
    _, state = env.reset_from_deck_of_pairs(jnp.asarray(_standard_deck()))
    implementation = h_group.ArchiveReplaySpine()

    archive = jax.jit(
        lambda raw_state: h_group.initialize_jaxmarl_evaluation_archive(
            implementation,
            generation_id=jnp.asarray(17, dtype=jnp.uint32),
            state=raw_state,
        )
    )(state)
    expected = h_group.JAXMARLHSMAdapter(implementation).initialize_history(
        generation_id=17,
        deck_order=_standard_deck(),
        num_players=2,
        source_id="fixture",
    )

    h_group.assert_hsm_archives_equal(archive, expected.archive)


def test_diagnostic_observation_does_not_change_authoritative_jaxmarl_step() -> None:
    """HSM observation leaves actions, transitions, rewards, and resets unchanged."""

    env = jaxmarl.make("hanabi", num_agents=2)
    _, raw_state = env.reset_from_deck_of_pairs(jnp.asarray(_standard_deck()))
    legal_moves = env.get_legal_moves(raw_state)
    actor_seat = int(jnp.argmax(raw_state.cur_player_idx))
    authority_agent = int(raw_state.seat_order[actor_seat])
    selected_action = jnp.nonzero(legal_moves[env.agents[authority_agent]], size=1)[0][
        0
    ]
    actions = {
        agent: selected_action if index == authority_agent else jnp.asarray(0)
        for index, agent in enumerate(env.agents)
    }
    step_key = jax.random.PRNGKey(991)

    baseline = env.step(step_key, raw_state, actions)
    implementation = h_group.ArchiveReplaySpine()
    archive = h_group.initialize_jaxmarl_evaluation_archive(
        implementation,
        generation_id=jnp.asarray(31, dtype=jnp.uint32),
        state=raw_state,
    )
    observed = h_group.observe_jaxmarl_diagnostic_decision(
        implementation,
        h_group.initialize_jaxmarl_evaluation_state(archive),
        authority_legal_mask=legal_moves[env.agents[authority_agent]].astype(jnp.bool_),
        selected_action_id=selected_action.astype(jnp.int8),
        semantic_profile=semantic_profile_from_config({}),
        workflow="test",
    )
    with_diagnostics = env.step(step_key, raw_state, actions)

    assert bool(observed.valid)
    assert jax.tree_util.tree_all(
        jax.tree.map(jnp.array_equal, baseline, with_diagnostics)
    )
    assert jnp.array_equal(
        legal_moves[env.agents[authority_agent]],
        env.get_legal_moves(raw_state)[env.agents[authority_agent]],
    )


def test_invalid_evaluation_decision_publishes_no_result_or_stale_diagnostic() -> None:
    """A fatal authority invariant fails before semantic evaluation or replay."""

    implementation = _CountingReplaySpine()
    history = h_group.JAXMARLHSMAdapter(implementation).initialize_history(
        generation_id=19,
        deck_order=_standard_deck(),
        num_players=2,
        source_id="fatal-evaluation-lane",
    )

    with pytest.raises(ValueError, match="physically legal"):
        h_group.evaluate_jaxmarl_diagnostic_decision(
            implementation,
            history.archive,
            authority_legal_mask=jnp.zeros((21,), dtype=jnp.bool_).at[10].set(True),
            selected_action_id=jnp.asarray(5, dtype=jnp.int8),
            semantic_profile=semantic_profile_from_config({}),
        )

    assert implementation.evaluation_count == 0
    assert int(history.archive.transition_count) == 0


def test_compiled_invalid_decision_stops_without_metrics_or_archive_advance() -> None:
    """Traced authority defects remain fatal instead of publishing a substitute."""

    implementation = h_group.ArchiveReplaySpine()
    history = h_group.JAXMARLHSMAdapter(implementation).initialize_history(
        generation_id=29,
        deck_order=_standard_deck(),
        num_players=2,
        source_id="compiled-fatal-evaluation-lane",
    )
    state = h_group.initialize_jaxmarl_evaluation_state(history.archive)

    observed = jax.jit(
        lambda evaluation_state, action: h_group.observe_jaxmarl_diagnostic_decision(
            implementation,
            evaluation_state,
            authority_legal_mask=jnp.zeros((21,), dtype=jnp.bool_).at[10].set(True),
            selected_action_id=action,
            semantic_profile=semantic_profile_from_config({}),
            workflow="test",
        )
    )(state, jnp.asarray(5, dtype=jnp.int8))

    assert not bool(observed.valid)
    assert int(observed.archive.transition_count) == 0
    assert int(observed.metric_totals.decision_count) == 0

    with pytest.raises(ValueError, match="prevented result publication"):
        h_group.require_valid_evaluation(jnp.asarray([observed.valid]))


def test_compiled_hsm_failure_stops_without_metrics_or_archive_advance() -> None:
    """Typed semantic failure gates every derived compiled workflow output."""

    class _UnsatisfiableReplaySpine(h_group.ArchiveReplaySpine):
        def evaluate_hsm(
            self,
            archive,
            request,
            *,
            output_mode,
            selected_action_id,
        ):
            del output_mode, selected_action_id
            result = empty_hsm_result(
                generation_id=archive.generation_id,
                request=request,
            )
            result = result.replace(
                solver_diagnostics=result.solver_diagnostics.replace(
                    retained_interpretation_count=jnp.asarray(0, dtype=jnp.int32)
                )
            )
            return full_diagnostic_outcome(result, request)

    implementation = _UnsatisfiableReplaySpine()
    history = h_group.JAXMARLHSMAdapter(implementation).initialize_history(
        generation_id=31,
        deck_order=_standard_deck(),
        num_players=2,
        source_id="compiled-typed-failure-lane",
    )
    state = h_group.initialize_jaxmarl_evaluation_state(history.archive)

    failed_decision = jax.jit(
        lambda archive: h_group.evaluate_jaxmarl_diagnostic_decision(
            implementation,
            archive,
            authority_legal_mask=jnp.zeros((21,), dtype=jnp.bool_).at[10].set(True),
            selected_action_id=jnp.asarray(10, dtype=jnp.int8),
            semantic_profile=semantic_profile_from_config({}),
        )
    )(history.archive)
    assert not bool(failed_decision.valid)
    assert int(failed_decision.next_archive.transition_count) == 0
    assert int(failed_decision.metric_delta.decision_count) == 0
    assert not bool(failed_decision.selected_action.final_follow)
    assert not bool(failed_decision.selected_action.final_violation)

    observed = jax.jit(
        lambda evaluation_state: h_group.observe_jaxmarl_diagnostic_decision(
            implementation,
            evaluation_state,
            authority_legal_mask=jnp.zeros((21,), dtype=jnp.bool_).at[10].set(True),
            selected_action_id=jnp.asarray(10, dtype=jnp.int8),
            semantic_profile=semantic_profile_from_config({}),
            workflow="test",
        )
    )(state)

    assert not bool(observed.valid)
    assert int(observed.archive.transition_count) == 0
    assert int(observed.metric_totals.decision_count) == 0


def test_evaluation_metric_rates_publish_explicit_decision_denominators() -> None:
    """Rates are pure reductions and neutral is independent of both masks."""

    implementation = h_group.ArchiveReplaySpine()
    history = h_group.JAXMARLHSMAdapter(implementation).initialize_history(
        generation_id=23,
        deck_order=_standard_deck(),
        num_players=2,
        source_id="proxy-evaluation-lane",
    )
    decision = h_group.evaluate_jaxmarl_diagnostic_decision(
        implementation,
        history.archive,
        authority_legal_mask=jnp.zeros((21,), dtype=jnp.bool_).at[10].set(True),
        selected_action_id=jnp.asarray(10, dtype=jnp.int8),
        semantic_profile=semantic_profile_from_config({}),
    )
    totals = h_group.add_evaluation_metrics(
        h_group.add_evaluation_metrics(
            h_group.empty_evaluation_metric_totals(), decision.metric_delta
        ),
        decision.metric_delta,
    )

    rates = h_group.evaluation_metric_rates(totals)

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
    assert float(rates.within_proven_capacity_rate) == 1.0


def test_selected_action_performance_accumulates_same_run_profile_counters() -> None:
    """Lightweight evaluation totals retain branch, cache, and Work Arena work."""

    telemetry = h_group.empty_hsm_profile_telemetry()
    telemetry = telemetry.replace(
        semantic_result_valid=jnp.asarray(True),
        program=telemetry.program.replace(
            represented_decisions=jnp.asarray(4, jnp.int32),
            pruned_decisions=jnp.asarray(1, jnp.int32),
        ),
        search=telemetry.search.replace(
            exact_solver_invocations=jnp.asarray(1, jnp.int32),
            decision_choice_attempts=jnp.asarray(7, jnp.int32),
            immediately_inconsistent_choices=jnp.asarray(2, jnp.int32),
            semantic_cells_attempted=jnp.asarray(5, jnp.int32),
            semantic_cells_verified=jnp.asarray(4, jnp.int32),
            completed_state_reuses=jnp.asarray(11, jnp.int32),
            cache_misses=jnp.asarray(12, jnp.int32),
            parallel_lane_forks=jnp.asarray(14, jnp.int32),
            backpressure_descents=jnp.asarray(15, jnp.int32),
            peak_active_lanes=jnp.asarray(3, jnp.int32),
        ),
    )

    sidecar = h_group.selected_action_performance_sidecar(telemetry)
    totals = h_group.add_hsm_performance(
        h_group.empty_hsm_performance_totals(),
        sidecar,
    )
    totals = h_group.add_hsm_performance(totals, sidecar)
    result = h_group.hsm_performance_result(totals)

    assert int(totals.decision_count) == 2
    assert int(totals.search.exact_solver_invocations) == 2
    assert int(totals.search.backpressure_descents) == 30
    assert int(totals.search.peak_active_lanes) == 3
    assert result["rates"]["pruning"]["denominator"] == 8
    assert result["rates"]["contradiction"]["value"] == pytest.approx(2 / 7)
    assert result["rates"]["semantic_cell_survival"]["value"] == 0.8
    assert result["rates"]["cache_reuse"]["denominator"] == 46
