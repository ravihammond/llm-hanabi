"""Diagnostic-only production HSM operation for JAXMARL evaluation."""

from __future__ import annotations

import jax
import jax.numpy as jnp
from flax import struct

from . import api
from .archive import HSMArchiveState
from .config import SemanticProfile
from .contract import (
    MAX_ACTIONS,
    MAX_CARDS,
    MAX_HAND_SIZE,
    MAX_PLAYERS,
    NUM_CLASSIFIERS,
    NUM_EVIDENCE_FLAGS,
    NUM_FOCUSED_MEANINGS,
    ActionTimeClassificationRecord,
    BoundaryZeroGame,
    ExactStatus,
    HSMResult,
)
from .workflow_adapters import canonical_transition_from_action_id


@struct.dataclass
class HSMEvaluationMetricTotals:
    """Additive decision metrics derived from cached HSM results.

    Every field has an explicit count denominator. Callers may sum this pytree
    across decisions, games, and evaluation batches without reconstructing HSM
    classifications or treating follow and violation as complements.
    """

    decision_count: jnp.ndarray
    follow_count: jnp.ndarray
    violation_count: jnp.ndarray
    neutral_count: jnp.ndarray
    rule_follow_count: jnp.ndarray
    rule_violation_count: jnp.ndarray
    focused_meaning_count: jnp.ndarray
    semantic_evidence_count: jnp.ndarray
    exact_trusted_count: jnp.ndarray
    exact_relaxed_count: jnp.ndarray
    relaxed_source_count: jnp.ndarray
    retained_interpretation_count: jnp.ndarray
    solver_decision_count: jnp.ndarray
    propagation_count: jnp.ndarray
    exact_knowledge_query_count: jnp.ndarray


@struct.dataclass
class HSMEvaluationMetricRates:
    """Published rates and averages with their explicit denominator."""

    decision_denominator: jnp.ndarray
    follow_rate: jnp.ndarray
    violation_rate: jnp.ndarray
    neutral_rate: jnp.ndarray
    rule_follow_rate: jnp.ndarray
    rule_violation_rate: jnp.ndarray
    focused_meaning_rate: jnp.ndarray
    semantic_evidence_rate: jnp.ndarray
    exact_trusted_rate: jnp.ndarray
    exact_relaxed_rate: jnp.ndarray
    relaxed_sources_per_decision: jnp.ndarray
    retained_interpretations_per_decision: jnp.ndarray
    solver_decisions_per_decision: jnp.ndarray
    propagations_per_decision: jnp.ndarray
    exact_knowledge_queries_per_decision: jnp.ndarray


@struct.dataclass
class HSMResultCacheIdentity:
    """Complete semantic identity for one current-result cache entry."""

    generation_id: jnp.ndarray
    target_boundary: jnp.ndarray
    evidence_boundary: jnp.ndarray
    perspective_player: jnp.ndarray
    semantic_profile_id: jnp.ndarray
    legal_action_mask: jnp.ndarray


@struct.dataclass
class JAXMARLHSMEvaluationDecision:
    """One diagnostic decision and its already-advanced archive.

    Attributes:
        cache_identity: Complete key for the cached semantic result.
        cached_result: Complete pre-action result evaluated exactly once.
        selected_action: Detached selected-action and per-rule projection.
        metric_delta: Pure additive reduction of ``cached_result``.
        next_archive: Archive after recording the accepted selected action.
    """

    cache_identity: HSMResultCacheIdentity
    cached_result: HSMResult
    selected_action: ActionTimeClassificationRecord
    metric_delta: HSMEvaluationMetricTotals
    next_archive: HSMArchiveState


def initialize_jaxmarl_evaluation_archive(
    implementation: api.HSMImplementation[HSMArchiveState],
    *,
    generation_id: jnp.ndarray,
    state: object,
) -> HSMArchiveState:
    """Initialize an archive from an authoritative JAXMARL reset state.

    JAXMARL retains dealt cards in ``player_hands`` and the undealt suffix in
    ``deck``. Rejoining those arrays recovers its seeded initial Deck Order
    without using observations or policy-visible data.

    Args:
        implementation: Production replay-and-solve implementation.
        generation_id: Nonzero identity for this environment-lane generation.
        state: Raw JAXMARL state immediately after reset.

    Returns:
        The normalized Boundary-0 archive for the evaluation lane.

    Raises:
        ValueError: If the raw state is outside standard Hanabi geometry.
    """

    hands = state.player_hands
    deck = state.deck
    current_player = state.cur_player_idx
    if hands.ndim != 4 or hands.shape[-2:] != (5, 5):
        raise ValueError("JAXMARL player hands violate standard Hanabi geometry")
    num_players, hand_size = hands.shape[:2]
    if num_players < 2 or num_players > MAX_PLAYERS or hand_size not in (4, 5):
        raise ValueError("JAXMARL reset state is outside supported geometry")
    if deck.shape != (MAX_CARDS, 5, 5):
        raise ValueError("JAXMARL deck violates standard Hanabi geometry")
    if current_player.shape != (num_players,):
        raise ValueError("JAXMARL current-player axis violates game geometry")

    hand_valid_live = jnp.any(hands, axis=(-2, -1))
    hand_identity_live = jnp.argmax(
        hands.reshape((num_players, hand_size, 25)), axis=-1
    ).astype(jnp.uint8)
    hand_valid = jnp.zeros((MAX_PLAYERS, MAX_HAND_SIZE), dtype=jnp.bool_).at[
        :num_players, :hand_size
    ].set(hand_valid_live)
    hand_identity = jnp.zeros((MAX_PLAYERS, MAX_HAND_SIZE), dtype=jnp.uint8).at[
        :num_players, :hand_size
    ].set(jnp.where(hand_valid_live, hand_identity_live, 0))

    dealt = num_players * hand_size
    undealt = deck[dealt:]
    draw_valid_live = jnp.any(undealt, axis=(-2, -1))
    draw_identity_live = jnp.argmax(undealt.reshape((-1, 25)), axis=-1).astype(
        jnp.uint8
    )
    draw_valid = jnp.zeros((MAX_CARDS,), dtype=jnp.bool_).at[
        : undealt.shape[0]
    ].set(draw_valid_live)
    draw_identity = jnp.zeros((MAX_CARDS,), dtype=jnp.uint8).at[
        : undealt.shape[0]
    ].set(jnp.where(draw_valid_live, draw_identity_live, 0))
    game = BoundaryZeroGame(
        num_players=jnp.asarray(num_players, dtype=jnp.int8),
        hand_size=jnp.asarray(hand_size, dtype=jnp.int8),
        first_player=jnp.argmax(current_player).astype(jnp.int8),
        initial_hand_valid=hand_valid,
        initial_hand_identity=hand_identity,
        draw_pile_valid=draw_valid,
        draw_pile_identity=draw_identity,
    )
    return api.initialize_archive(
        implementation,
        generation_id=generation_id,
        boundary_zero_game=game,
    )


def evaluation_metric_delta(
    result: HSMResult,
    selected: ActionTimeClassificationRecord,
) -> HSMEvaluationMetricTotals:
    """Reduce one cached result and selected action into additive metrics.

    Args:
        result: Complete cached result for the pre-action boundary.
        selected: Detached selected-action projection from ``result``.

    Returns:
        One-decision additive metric counts.
    """

    follow = selected.final_follow.astype(jnp.int32)
    violation = selected.final_violation.astype(jnp.int32)
    neutral = jnp.logical_not(
        jnp.logical_or(selected.final_follow, selected.final_violation)
    ).astype(jnp.int32)
    diagnostics = result.solver_diagnostics
    return HSMEvaluationMetricTotals(
        decision_count=jnp.asarray(1, dtype=jnp.int32),
        follow_count=follow,
        violation_count=violation,
        neutral_count=neutral,
        rule_follow_count=selected.rule_follow_mask.astype(jnp.int32),
        rule_violation_count=selected.rule_violation_mask.astype(jnp.int32),
        focused_meaning_count=selected.focused_meaning_mask.astype(jnp.int32),
        semantic_evidence_count=selected.semantic_evidence_mask.astype(jnp.int32),
        exact_trusted_count=(
            result.exact_status == int(ExactStatus.EXACT_TRUSTED)
        ).astype(jnp.int32),
        exact_relaxed_count=(
            result.exact_status == int(ExactStatus.EXACT_RELAXED)
        ).astype(jnp.int32),
        relaxed_source_count=result.relaxed_sources.count.astype(jnp.int32),
        retained_interpretation_count=(
            diagnostics.retained_interpretation_count.astype(jnp.int32)
        ),
        solver_decision_count=diagnostics.decision_count.astype(jnp.int32),
        propagation_count=diagnostics.propagation_count.astype(jnp.int32),
        exact_knowledge_query_count=(
            diagnostics.exact_knowledge_query_count.astype(jnp.int32)
        ),
    )


def empty_evaluation_metric_totals() -> HSMEvaluationMetricTotals:
    """Return the additive identity for evaluation diagnostic metrics."""

    scalar = jnp.asarray(0, dtype=jnp.int32)
    return HSMEvaluationMetricTotals(
        decision_count=scalar,
        follow_count=scalar,
        violation_count=scalar,
        neutral_count=scalar,
        rule_follow_count=jnp.zeros((NUM_CLASSIFIERS,), dtype=jnp.int32),
        rule_violation_count=jnp.zeros((NUM_CLASSIFIERS,), dtype=jnp.int32),
        focused_meaning_count=jnp.zeros(
            (NUM_FOCUSED_MEANINGS,), dtype=jnp.int32
        ),
        semantic_evidence_count=jnp.zeros((NUM_EVIDENCE_FLAGS,), dtype=jnp.int32),
        exact_trusted_count=scalar,
        exact_relaxed_count=scalar,
        relaxed_source_count=scalar,
        retained_interpretation_count=scalar,
        solver_decision_count=scalar,
        propagation_count=scalar,
        exact_knowledge_query_count=scalar,
    )


def add_evaluation_metrics(
    totals: HSMEvaluationMetricTotals,
    delta: HSMEvaluationMetricTotals,
) -> HSMEvaluationMetricTotals:
    """Add two metric pytrees without introducing implicit denominators.

    Args:
        totals: Previously accumulated nonnegative metric counts.
        delta: Nonnegative counts to add.

    Returns:
        Saturating sums, preserving valid diagnostics at ``int32`` capacity.
    """

    limit = jnp.asarray(jnp.iinfo(jnp.int32).max, dtype=jnp.int32)

    def add_saturating(left: jnp.ndarray, right: jnp.ndarray) -> jnp.ndarray:
        return jnp.where(right > limit - left, limit, left + right)

    return jax.tree.map(add_saturating, totals, delta)


def evaluation_metric_rates(
    totals: HSMEvaluationMetricTotals,
) -> HSMEvaluationMetricRates:
    """Derive rates and averages using the published decision denominator.

    Args:
        totals: Additive counts across decisions, games, or batches.

    Returns:
        Rates and averages paired with the actual decision denominator. Empty
        totals retain denominator zero and publish zero-valued reductions.
    """

    denominator = totals.decision_count
    safe_denominator = jnp.maximum(denominator, 1).astype(jnp.float32)

    def divide(value: jnp.ndarray) -> jnp.ndarray:
        return value.astype(jnp.float32) / safe_denominator
    return HSMEvaluationMetricRates(
        decision_denominator=denominator,
        follow_rate=divide(totals.follow_count),
        violation_rate=divide(totals.violation_count),
        neutral_rate=divide(totals.neutral_count),
        rule_follow_rate=divide(totals.rule_follow_count),
        rule_violation_rate=divide(totals.rule_violation_count),
        focused_meaning_rate=divide(totals.focused_meaning_count),
        semantic_evidence_rate=divide(totals.semantic_evidence_count),
        exact_trusted_rate=divide(totals.exact_trusted_count),
        exact_relaxed_rate=divide(totals.exact_relaxed_count),
        relaxed_sources_per_decision=divide(totals.relaxed_source_count),
        retained_interpretations_per_decision=divide(
            totals.retained_interpretation_count
        ),
        solver_decisions_per_decision=divide(totals.solver_decision_count),
        propagations_per_decision=divide(totals.propagation_count),
        exact_knowledge_queries_per_decision=divide(
            totals.exact_knowledge_query_count
        ),
    )


def evaluate_jaxmarl_diagnostic_decision(
    implementation: api.HSMImplementation[HSMArchiveState],
    archive: HSMArchiveState,
    *,
    authority_legal_mask: jnp.ndarray,
    selected_action_id: jnp.ndarray,
    semantic_profile: SemanticProfile,
) -> JAXMARLHSMEvaluationDecision:
    """Observe and record one accepted JAXMARL decision without affecting it.

    The selected action and authority legality are inputs, never outputs. The
    HSM result therefore cannot alter policy state, action sampling, physical
    legality, rewards, partner behavior, or environment transitions.

    Args:
        implementation: Production replay-and-solve implementation.
        archive: Evaluation lane archive at the pre-action boundary.
        authority_legal_mask: Unmodified JAXMARL acting-player legal mask.
        selected_action_id: Action already selected by the evaluation policy.
        semantic_profile: Stable production semantic profile.

    Returns:
        The single cached result, its selected-action diagnostics and metric
        reduction, and the archive advanced by the accepted action.

    Raises:
        ValueError: If eager inputs do not identify a physically legal action.
    """

    action_count = (
        2 * archive.hand_size + 10 * (archive.num_players - 1) + 1
    ).astype(jnp.int8)
    if authority_legal_mask.ndim != 1 or authority_legal_mask.dtype != jnp.dtype(
        jnp.bool_
    ):
        raise ValueError("authority legal mask must be a one-dimensional boolean mask")
    if selected_action_id.shape != () or selected_action_id.dtype != jnp.dtype(
        jnp.int8
    ):
        raise ValueError("selected action ID violates its fixed scalar schema")
    if not isinstance(action_count, jax.core.Tracer):
        expected = int(action_count)
        if authority_legal_mask.shape != (expected,):
            raise ValueError("authority legal mask does not match JAXMARL geometry")
        selected = int(selected_action_id)
        if selected < 0 or selected >= expected - 1:
            raise ValueError("selected action is outside acting-player geometry")
        if not bool(authority_legal_mask[selected]):
            raise ValueError("selected action must be physically legal")

    legal_action_mask = jnp.zeros((MAX_ACTIONS,), dtype=jnp.bool_).at[
        : authority_legal_mask.shape[0]
    ].set(authority_legal_mask)
    boundary = archive.transition_count.astype(jnp.int16)
    perspective = archive.current_player[boundary].astype(jnp.int8)
    cached_result = api.evaluate_hsm(
        implementation,
        archive,
        target_boundary=boundary,
        evidence_boundary=boundary,
        perspective_player=perspective,
        action_count=action_count,
        noop_action_id=(action_count - 1).astype(jnp.int8),
        legal_action_mask=legal_action_mask,
        semantic_profile=semantic_profile,
    )
    cache_identity = HSMResultCacheIdentity(
        generation_id=archive.generation_id,
        target_boundary=boundary,
        evidence_boundary=boundary,
        perspective_player=perspective,
        semantic_profile_id=semantic_profile.profile_id,
        legal_action_mask=legal_action_mask,
    )
    selected_action = api.capture_action_time_classification(
        cached_result,
        selected_action_id=selected_action_id,
    )
    metric_delta = evaluation_metric_delta(cached_result, selected_action)
    transition = canonical_transition_from_action_id(archive, selected_action_id)
    next_archive = api.record_transition(implementation, archive, transition)
    return JAXMARLHSMEvaluationDecision(
        cache_identity=cache_identity,
        cached_result=jax.lax.stop_gradient(cached_result),
        selected_action=selected_action,
        metric_delta=metric_delta,
        next_archive=next_archive,
    )
