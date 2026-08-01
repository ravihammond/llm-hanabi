"""Diagnostic-only canonical HSM operation for JAXMARL evaluation."""

from __future__ import annotations

import jax
import jax.numpy as jnp
from flax import struct

from . import api
from .outcomes import require_full_diagnostic_success
from .archive import HSMArchiveState
from .config import SemanticProfile
from .contract import (
    NUM_CLASSIFIERS,
    NUM_EVIDENCE_FLAGS,
    NUM_FOCUSED_MEANINGS,
    ActionTimeClassificationRecord,
    HSMEvaluationFailure,
    HSMProfileProgramStatistics,
    HSMProfileSearchStatistics,
    HSMProfileTelemetry,
    HSMResult,
    empty_hsm_profile_telemetry,
)
from .workflow_adapters import JAXMARLHSMAdapter


def evaluation_generation_id(game_seed_key: jnp.ndarray) -> jnp.ndarray:
    """Derive a nonzero Archive Generation ID from a JAX Game Seed key.

    The canonical typed key stores the public seed in the second word of its
    key data. Adding one gives each supported Game Seed a distinct nonzero
    identity, with the maximum seed mapped to the maximum unsigned value.

    Args:
        game_seed_key: Typed or legacy JAX key used for the authoritative reset.

    Returns:
        Nonzero generation-scoped cache and Replay Boundary identity.

    Raises:
        ValueError: If the value is not one scalar JAX key.
    """

    if jax.dtypes.issubdtype(game_seed_key.dtype, jax.dtypes.prng_key):
        if game_seed_key.shape != ():
            raise ValueError("Game Seed key must be one scalar typed JAX key")
        key_data = jax.random.key_data(game_seed_key)
    else:
        key_data = game_seed_key
    if key_data.shape != (2,) or key_data.dtype != jnp.dtype(jnp.uint32):
        raise ValueError("Game Seed key must contain two uint32 words")
    candidate = key_data[1] + jnp.asarray(1, dtype=jnp.uint32)
    return jnp.where(
        candidate == 0,
        jnp.asarray(jnp.iinfo(jnp.uint32).max, dtype=jnp.uint32),
        candidate,
    )


@struct.dataclass
class HSMEvaluationMetricTotals:
    """Additive decision metrics derived from cached HSM results.

    Every field has an explicit count denominator. Callers may sum this pytree
    across decisions, games, and evaluation batches without reconstructing HSM
    classifications or treating follow and violation as complements.

    Attributes:
        decision_count: Successfully observed acting decisions.
        follow_count: Selected actions classified as following.
        violation_count: Selected actions classified as violating.
        neutral_count: Selected actions in neither final mask.
        rule_follow_count: Per-classifier selected following counts.
        rule_violation_count: Per-classifier selected violation counts.
        focused_meaning_count: Selected focused-meaning evidence counts.
        semantic_evidence_count: Selected semantic-evidence flag counts.
        mistaken_action_count: Universally proven historical mistakes observed.
        retained_interpretation_count: Exact interpretations retained.
        solver_decision_count: Finite-domain solver decision work.
        propagation_count: Solver propagation work.
        exact_knowledge_query_count: Exact knowledge-query work.
        within_proven_capacity_count: Results within every proven capacity.
        transition_count: Archive transitions represented by results.
        card_count: Stable Cards represented by results.
        connection_count: Play connections represented by results.
        obligation_count: Prompt/Finesse obligations represented by results.
        transition_capacity: Published transition capacities.
        card_capacity: Published Stable Card capacities.
        connection_capacity: Published Play connection capacities.
        obligation_capacity: Published obligation capacities.
    """

    decision_count: jnp.ndarray
    follow_count: jnp.ndarray
    violation_count: jnp.ndarray
    neutral_count: jnp.ndarray
    rule_follow_count: jnp.ndarray
    rule_violation_count: jnp.ndarray
    focused_meaning_count: jnp.ndarray
    semantic_evidence_count: jnp.ndarray
    mistaken_action_count: jnp.ndarray
    retained_interpretation_count: jnp.ndarray
    solver_decision_count: jnp.ndarray
    propagation_count: jnp.ndarray
    exact_knowledge_query_count: jnp.ndarray
    within_proven_capacity_count: jnp.ndarray
    transition_count: jnp.ndarray
    card_count: jnp.ndarray
    connection_count: jnp.ndarray
    obligation_count: jnp.ndarray
    transition_capacity: jnp.ndarray
    card_capacity: jnp.ndarray
    connection_capacity: jnp.ndarray
    obligation_capacity: jnp.ndarray


@struct.dataclass
class HSMEvaluationMetricRates:
    """Published rates and averages with their explicit denominator.

    Attributes:
        decision_denominator: Successfully observed decision count.
        follow_rate: Selected following actions per decision.
        violation_rate: Selected violating actions per decision.
        neutral_rate: Selected neutral actions per decision.
        rule_follow_rate: Per-classifier follows per decision.
        rule_violation_rate: Per-classifier violations per decision.
        focused_meaning_rate: Focused meanings per decision.
        semantic_evidence_rate: Semantic evidence flags per decision.
        mistaken_actions_per_decision: Historical Mistaken Action average.
        retained_interpretations_per_decision: Retained interpretation average.
        solver_decisions_per_decision: Solver decision average.
        propagations_per_decision: Propagation average.
        exact_knowledge_queries_per_decision: Knowledge-query average.
        within_proven_capacity_rate: Capacity-proof success rate.
        transitions_per_decision: Archive transition usage average.
        cards_per_decision: Stable Card usage average.
        connections_per_decision: Play connection usage average.
        obligations_per_decision: Obligation usage average.
        transition_capacity_per_decision: Transition capacity average.
        card_capacity_per_decision: Stable Card capacity average.
        connection_capacity_per_decision: Connection capacity average.
        obligation_capacity_per_decision: Obligation capacity average.
    """

    decision_denominator: jnp.ndarray
    follow_rate: jnp.ndarray
    violation_rate: jnp.ndarray
    neutral_rate: jnp.ndarray
    rule_follow_rate: jnp.ndarray
    rule_violation_rate: jnp.ndarray
    focused_meaning_rate: jnp.ndarray
    semantic_evidence_rate: jnp.ndarray
    mistaken_actions_per_decision: jnp.ndarray
    retained_interpretations_per_decision: jnp.ndarray
    solver_decisions_per_decision: jnp.ndarray
    propagations_per_decision: jnp.ndarray
    exact_knowledge_queries_per_decision: jnp.ndarray
    within_proven_capacity_rate: jnp.ndarray
    transitions_per_decision: jnp.ndarray
    cards_per_decision: jnp.ndarray
    connections_per_decision: jnp.ndarray
    obligations_per_decision: jnp.ndarray
    transition_capacity_per_decision: jnp.ndarray
    card_capacity_per_decision: jnp.ndarray
    connection_capacity_per_decision: jnp.ndarray
    obligation_capacity_per_decision: jnp.ndarray


@struct.dataclass
class HSMResultCacheIdentity:
    """Complete semantic identity for one current-result cache entry.

    Attributes:
        generation_id: Archive Generation identity.
        target_boundary: Replay Boundary being interpreted.
        evidence_boundary: Replay Boundary supplying grounded evidence.
        perspective_player: Observer perspective for the result.
        semantic_profile_id: Stable semantic configuration identity.
        legal_action_mask: Authority legal-action projection.
    """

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
        valid: Whether a complete HSM success exists for this decision.
        failure: Typed HSM failure or canonical inactive padding.
    """

    cache_identity: HSMResultCacheIdentity
    cached_result: HSMResult
    selected_action: ActionTimeClassificationRecord
    metric_delta: HSMEvaluationMetricTotals
    next_archive: HSMArchiveState
    valid: jnp.ndarray
    failure: HSMEvaluationFailure


@struct.dataclass
class JAXMARLHSMEvaluationState:
    """Compiled diagnostic state carried by one evaluation lane.

    Attributes:
        archive: Current authority-neutral HSM Archive State.
        metric_totals: Additive metrics for successfully observed decisions.
        valid: Whether every authority decision observed so far was valid.
    """

    archive: HSMArchiveState
    metric_totals: HSMEvaluationMetricTotals
    valid: jnp.ndarray


@struct.dataclass
class HSMSelectedActionPerformanceSidecar:
    """Small same-run performance projection for one selected HSM action."""

    valid: jnp.ndarray
    program: HSMProfileProgramStatistics
    search: HSMProfileSearchStatistics
    transition_count: jnp.ndarray
    card_count: jnp.ndarray
    connection_count: jnp.ndarray
    obligation_count: jnp.ndarray
    transition_capacity: jnp.ndarray
    card_capacity: jnp.ndarray
    connection_capacity: jnp.ndarray
    obligation_capacity: jnp.ndarray
    within_proven_capacity: jnp.ndarray


@struct.dataclass
class HSMPerformanceTotals:
    """Additive selected-action HSM performance across evaluation decisions."""

    decision_count: jnp.ndarray
    program: HSMProfileProgramStatistics
    search: HSMProfileSearchStatistics
    transition_count: jnp.ndarray
    card_count: jnp.ndarray
    connection_count: jnp.ndarray
    obligation_count: jnp.ndarray
    transition_capacity: jnp.ndarray
    card_capacity: jnp.ndarray
    connection_capacity: jnp.ndarray
    obligation_capacity: jnp.ndarray
    within_proven_capacity_count: jnp.ndarray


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
        implementation: Canonical replay-and-solve implementation.
        generation_id: Nonzero identity for this environment-lane generation.
        state: Raw JAXMARL state immediately after reset.

    Returns:
        The normalized Boundary-0 archive for the evaluation lane.

    Raises:
        ValueError: If the raw state is outside standard Hanabi geometry.
    """

    return JAXMARLHSMAdapter(implementation).initialize_archive_from_state(
        generation_id=generation_id,
        state=state,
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
    capacities = result.capacity_diagnostics
    action_id = selected.selected_action_id.astype(jnp.int32)
    classification = result.action_classification
    return HSMEvaluationMetricTotals(
        decision_count=jnp.asarray(1, dtype=jnp.int32),
        follow_count=follow,
        violation_count=violation,
        neutral_count=neutral,
        rule_follow_count=selected.rule_follow_mask.astype(jnp.int32),
        rule_violation_count=selected.rule_violation_mask.astype(jnp.int32),
        focused_meaning_count=classification.focused_meaning_mask[action_id].astype(
            jnp.int32
        ),
        semantic_evidence_count=classification.semantic_evidence_mask[action_id].astype(
            jnp.int32
        ),
        mistaken_action_count=result.mistaken_actions.count.astype(jnp.int32),
        retained_interpretation_count=(
            diagnostics.retained_interpretation_count.astype(jnp.int32)
        ),
        solver_decision_count=diagnostics.decision_count.astype(jnp.int32),
        propagation_count=diagnostics.propagation_count.astype(jnp.int32),
        exact_knowledge_query_count=(
            diagnostics.exact_knowledge_query_count.astype(jnp.int32)
        ),
        within_proven_capacity_count=(
            capacities.within_proven_capacity.astype(jnp.int32)
        ),
        transition_count=capacities.transition_count.astype(jnp.int32),
        card_count=capacities.card_count.astype(jnp.int32),
        connection_count=capacities.connection_count.astype(jnp.int32),
        obligation_count=capacities.obligation_count.astype(jnp.int32),
        transition_capacity=capacities.transition_capacity.astype(jnp.int32),
        card_capacity=capacities.card_capacity.astype(jnp.int32),
        connection_capacity=capacities.connection_capacity.astype(jnp.int32),
        obligation_capacity=capacities.obligation_capacity.astype(jnp.int32),
    )


def empty_evaluation_metric_totals() -> HSMEvaluationMetricTotals:
    """Return the additive identity for evaluation diagnostic metrics.

    Returns:
        Zeroed metric totals with fixed per-rule and evidence axes.
    """

    scalar = jnp.asarray(0, dtype=jnp.int32)
    return HSMEvaluationMetricTotals(
        decision_count=scalar,
        follow_count=scalar,
        violation_count=scalar,
        neutral_count=scalar,
        rule_follow_count=jnp.zeros((NUM_CLASSIFIERS,), dtype=jnp.int32),
        rule_violation_count=jnp.zeros((NUM_CLASSIFIERS,), dtype=jnp.int32),
        focused_meaning_count=jnp.zeros((NUM_FOCUSED_MEANINGS,), dtype=jnp.int32),
        semantic_evidence_count=jnp.zeros((NUM_EVIDENCE_FLAGS,), dtype=jnp.int32),
        mistaken_action_count=scalar,
        retained_interpretation_count=scalar,
        solver_decision_count=scalar,
        propagation_count=scalar,
        exact_knowledge_query_count=scalar,
        within_proven_capacity_count=scalar,
        transition_count=scalar,
        card_count=scalar,
        connection_count=scalar,
        obligation_count=scalar,
        transition_capacity=scalar,
        card_capacity=scalar,
        connection_capacity=scalar,
        obligation_capacity=scalar,
    )


def selected_action_performance_sidecar(
    telemetry: HSMProfileTelemetry,
) -> HSMSelectedActionPerformanceSidecar:
    """Project performance only from an already-computed selected-action result.

    Args:
        telemetry: Same-run selected-action profile telemetry.

    Returns:
        Lightweight performance data without semantic result payloads.
    """

    capacity = telemetry.capacity_diagnostics
    return HSMSelectedActionPerformanceSidecar(
        valid=telemetry.semantic_result_valid,
        program=telemetry.program,
        search=telemetry.search,
        transition_count=capacity.transition_count,
        card_count=capacity.card_count,
        connection_count=capacity.connection_count,
        obligation_count=capacity.obligation_count,
        transition_capacity=capacity.transition_capacity,
        card_capacity=capacity.card_capacity,
        connection_capacity=capacity.connection_capacity,
        obligation_capacity=capacity.obligation_capacity,
        within_proven_capacity=capacity.within_proven_capacity,
    )


def empty_hsm_performance_totals() -> HSMPerformanceTotals:
    """Return the additive identity for opt-in evaluation performance.

    Returns:
        Zeroed fixed-shape HSM performance totals.
    """

    telemetry = empty_hsm_profile_telemetry()
    scalar = jnp.asarray(0, dtype=jnp.int32)
    return HSMPerformanceTotals(
        decision_count=scalar,
        program=telemetry.program,
        search=telemetry.search,
        transition_count=scalar,
        card_count=scalar,
        connection_count=scalar,
        obligation_count=scalar,
        transition_capacity=scalar,
        card_capacity=scalar,
        connection_capacity=scalar,
        obligation_capacity=scalar,
        within_proven_capacity_count=scalar,
    )


def add_hsm_performance(
    totals: HSMPerformanceTotals,
    sidecar: HSMSelectedActionPerformanceSidecar,
) -> HSMPerformanceTotals:
    """Accumulate one same-run selected-action performance sidecar.

    Args:
        totals: Previously accumulated performance.
        sidecar: Same-run performance for one selected action.

    Returns:
        Saturating totals with maximum peak-lane usage and sticky overflow.
    """

    limit = jnp.asarray(jnp.iinfo(jnp.int32).max, dtype=jnp.int32)
    valid = sidecar.valid.astype(jnp.bool_)

    def add(left: jnp.ndarray, right: jnp.ndarray) -> jnp.ndarray:
        right = jnp.where(valid, right.astype(jnp.int32), 0)
        return jnp.where(right > limit - left, limit, left + right)

    program = totals.program.replace(
        **{
            coordinate: add(
                getattr(totals.program, coordinate),
                getattr(sidecar.program, coordinate),
            )
            for coordinate in totals.program.__dataclass_fields__
        }
    )
    search_values: dict[str, jnp.ndarray] = {}
    for coordinate in totals.search.__dataclass_fields__:
        current = getattr(totals.search, coordinate)
        observed = getattr(sidecar.search, coordinate)
        if coordinate == "counter_overflow":
            search_values[coordinate] = current | (observed & valid)
        elif coordinate == "peak_active_lanes":
            search_values[coordinate] = jnp.maximum(
                current,
                jnp.where(valid, observed, 0),
            )
        else:
            search_values[coordinate] = add(current, observed)
    search = totals.search.replace(**search_values)
    return totals.replace(
        decision_count=add(totals.decision_count, jnp.asarray(1, jnp.int32)),
        program=program,
        search=search,
        transition_count=add(totals.transition_count, sidecar.transition_count),
        card_count=add(totals.card_count, sidecar.card_count),
        connection_count=add(totals.connection_count, sidecar.connection_count),
        obligation_count=add(totals.obligation_count, sidecar.obligation_count),
        transition_capacity=add(
            totals.transition_capacity,
            sidecar.transition_capacity,
        ),
        card_capacity=add(totals.card_capacity, sidecar.card_capacity),
        connection_capacity=add(
            totals.connection_capacity,
            sidecar.connection_capacity,
        ),
        obligation_capacity=add(
            totals.obligation_capacity,
            sidecar.obligation_capacity,
        ),
        within_proven_capacity_count=add(
            totals.within_proven_capacity_count,
            sidecar.within_proven_capacity.astype(jnp.int32),
        ),
    )


def hsm_performance_result(totals: HSMPerformanceTotals) -> dict[str, object]:
    """Materialize JSON-ready selected-action performance totals and rates.

    Args:
        totals: Reduced performance totals for an evaluation.

    Returns:
        Counts, capacity information, and derived rates with denominators.
    """

    def integer(value: jnp.ndarray) -> int:
        return int(jax.device_get(value))

    def rate(numerator: int, denominator: int) -> dict[str, int | float | None]:
        return {
            "numerator": numerator,
            "denominator": denominator,
            "value": None if denominator == 0 else numerator / denominator,
        }

    program = {
        coordinate: integer(getattr(totals.program, coordinate))
        for coordinate in totals.program.__dataclass_fields__
    }
    search = {
        coordinate: (
            jax.device_get(getattr(totals.search, coordinate)).tolist()
            if getattr(totals.search, coordinate).ndim
            else integer(getattr(totals.search, coordinate))
        )
        for coordinate in totals.search.__dataclass_fields__
    }
    cache_denominator = integer(totals.search.completed_state_reuses) + integer(
        totals.search.cache_misses
    )
    return {
        "decision_count": integer(totals.decision_count),
        "program": program,
        "search": search,
        "rates": {
            "pruning": rate(
                program["pruned_decisions"],
                program["represented_decisions"],
            ),
            "contradiction": rate(
                search["immediately_inconsistent_choices"],
                search["decision_choice_attempts"],
            ),
            "semantic_cell_survival": rate(
                search["semantic_cells_verified"],
                search["semantic_cells_attempted"],
            ),
            "cache_reuse": rate(
                search["completed_state_reuses"],
                cache_denominator,
            ),
        },
        "capacity": {
            coordinate: integer(getattr(totals, coordinate))
            for coordinate in (
                "transition_count",
                "card_count",
                "connection_count",
                "obligation_count",
                "transition_capacity",
                "card_capacity",
                "connection_capacity",
                "obligation_capacity",
                "within_proven_capacity_count",
            )
        },
    }


def reduce_hsm_performance_totals(
    totals: HSMPerformanceTotals,
) -> HSMPerformanceTotals:
    """Reduce batched evaluation lanes into one additive performance result.

    Args:
        totals: Performance totals with leading policy and rollout axes.

    Returns:
        Saturating scalar totals and maximum peak-lane usage.
    """

    limit = jnp.asarray(jnp.iinfo(jnp.int32).max, dtype=jnp.int32)

    def saturating_sum(value: jnp.ndarray) -> jnp.ndarray:
        flattened = value.reshape((-1,))

        def add(index: int, current: jnp.ndarray) -> jnp.ndarray:
            observed = flattened[index].astype(jnp.int32)
            return jnp.where(observed > limit - current, limit, current + observed)

        return jax.lax.fori_loop(
            0,
            flattened.shape[0],
            add,
            jnp.asarray(0, jnp.int32),
        )

    program = totals.program.replace(
        **{
            coordinate: saturating_sum(getattr(totals.program, coordinate))
            for coordinate in totals.program.__dataclass_fields__
        }
    )
    search_values: dict[str, jnp.ndarray] = {}
    for coordinate in totals.search.__dataclass_fields__:
        value = getattr(totals.search, coordinate)
        if coordinate == "counter_overflow":
            search_values[coordinate] = jnp.any(
                value, axis=tuple(range(value.ndim - 1))
            )
        elif coordinate == "peak_active_lanes":
            search_values[coordinate] = jnp.max(value)
        else:
            search_values[coordinate] = saturating_sum(value)
    scalar_coordinates = (
        "decision_count",
        "transition_count",
        "card_count",
        "connection_count",
        "obligation_count",
        "transition_capacity",
        "card_capacity",
        "connection_capacity",
        "obligation_capacity",
        "within_proven_capacity_count",
    )
    return totals.replace(
        program=program,
        search=totals.search.replace(**search_values),
        **{
            coordinate: saturating_sum(getattr(totals, coordinate))
            for coordinate in scalar_coordinates
        },
    )


def initialize_jaxmarl_evaluation_state(
    archive: HSMArchiveState,
) -> JAXMARLHSMEvaluationState:
    """Initialize compiled diagnostic state for one evaluation lane.

    Args:
        archive: Boundary-0 archive initialized by the JAXMARL adapter.

    Returns:
        Valid state with empty additive metrics.
    """

    return JAXMARLHSMEvaluationState(
        archive=archive,
        metric_totals=empty_evaluation_metric_totals(),
        valid=jnp.asarray(True, dtype=jnp.bool_),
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
        mistaken_actions_per_decision=divide(totals.mistaken_action_count),
        retained_interpretations_per_decision=divide(
            totals.retained_interpretation_count
        ),
        solver_decisions_per_decision=divide(totals.solver_decision_count),
        propagations_per_decision=divide(totals.propagation_count),
        exact_knowledge_queries_per_decision=divide(totals.exact_knowledge_query_count),
        within_proven_capacity_rate=divide(totals.within_proven_capacity_count),
        transitions_per_decision=divide(totals.transition_count),
        cards_per_decision=divide(totals.card_count),
        connections_per_decision=divide(totals.connection_count),
        obligations_per_decision=divide(totals.obligation_count),
        transition_capacity_per_decision=divide(totals.transition_capacity),
        card_capacity_per_decision=divide(totals.card_capacity),
        connection_capacity_per_decision=divide(totals.connection_capacity),
        obligation_capacity_per_decision=divide(totals.obligation_capacity),
    )


def log_evaluation_decision(
    decision: JAXMARLHSMEvaluationDecision,
    *,
    workflow: str,
) -> None:
    """Publish complete selected-action and correctness diagnostics.

    Args:
        decision: Valid decision derived from one cached complete HSM Result.
        workflow: Stable evaluation workflow label for the diagnostic record.
    """

    selected = decision.selected_action
    result = decision.cached_result
    action_id = selected.selected_action_id.astype(jnp.int32)
    classification = result.action_classification
    jax.debug.print(
        f"[hsm][{workflow}][decision] generation={{}} boundary={{}} perspective={{}} "
        "profile={} action={} follow={} violation={} rule_follow={} "
        "rule_violation={} focused_meanings={} semantic_evidence={} "
        "mistaken_actions={} solver={} capacity={}",
        selected.generation_id,
        selected.target_boundary,
        selected.perspective_player,
        selected.semantic_profile_id,
        selected.selected_action_id,
        selected.final_follow,
        selected.final_violation,
        selected.rule_follow_mask,
        selected.rule_violation_mask,
        classification.focused_meaning_mask[action_id],
        classification.semantic_evidence_mask[action_id],
        result.mistaken_actions,
        result.solver_diagnostics,
        result.capacity_diagnostics,
    )


def log_evaluation_metrics(
    totals: HSMEvaluationMetricTotals,
    *,
    workflow: str,
    valid: jnp.ndarray,
) -> None:
    """Publish every aggregate diagnostic only for a valid evaluation lane.

    Args:
        totals: Pure additive reductions of cached HSM Results.
        workflow: Stable evaluation workflow label for the aggregate record.
        valid: Whether the lane completed without an authority/HSM defect.
    """

    rates = evaluation_metric_rates(totals)

    def publish(_: None) -> None:
        jax.debug.print(f"[hsm][{workflow}][aggregate] {{}}", rates)

    jax.lax.cond(valid, publish, lambda _: None, operand=None)


def require_valid_evaluation(valid: jnp.ndarray) -> None:
    """Abort a host workflow before publishing invalid scores or diagnostics.

    Args:
        valid: Concrete scalar or batched validity flags returned by compiled
            evaluation lanes.

    Raises:
        ValueError: If any lane encountered an authority or HSM invariant defect.
    """

    if not bool(jnp.all(valid)):
        raise ValueError("fatal HSM invariant prevented result publication")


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
        implementation: Canonical replay-and-solve implementation.
        archive: Evaluation lane archive at the pre-action boundary.
        authority_legal_mask: Unmodified JAXMARL acting-player legal mask.
        selected_action_id: Action already selected by the evaluation policy.
        semantic_profile: Stable H-Group semantic profile.

    Returns:
        The single cached result, its selected-action diagnostics and metric
        reduction, and the archive advanced by the accepted action.

    Raises:
        ValueError: If eager inputs do not identify a physically legal action.
    """

    action_count = (2 * archive.hand_size + 10 * (archive.num_players - 1) + 1).astype(
        jnp.int8
    )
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

    adapter = JAXMARLHSMAdapter(implementation)
    legal_action_mask = adapter.project_legal_actions_archive(
        archive, authority_legal_mask
    )
    boundary = archive.transition_count.astype(jnp.int16)
    perspective = archive.current_player[boundary].astype(jnp.int8)
    outcome = api.evaluate_full_diagnostic(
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
    cached_result = require_full_diagnostic_success(
        outcome,
        consumer="JAXMARL diagnostic evaluation",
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
    advanced_archive = adapter.record_action_archive(archive, selected_action_id)
    success_valid = outcome.success_valid
    selected_action = jax.tree.map(
        lambda value: jnp.where(success_valid, value, jnp.zeros_like(value)),
        selected_action,
    )
    metric_delta = jax.tree.map(
        lambda value, padding: jnp.where(success_valid, value, padding),
        metric_delta,
        empty_evaluation_metric_totals(),
    )
    next_archive = jax.tree.map(
        lambda advanced, original: jnp.where(success_valid, advanced, original),
        advanced_archive,
        archive,
    )
    return JAXMARLHSMEvaluationDecision(
        cache_identity=cache_identity,
        cached_result=jax.lax.stop_gradient(cached_result),
        selected_action=selected_action,
        metric_delta=metric_delta,
        next_archive=next_archive,
        valid=success_valid,
        failure=outcome.failure,
    )


def observe_jaxmarl_diagnostic_decision(
    implementation: api.HSMImplementation[HSMArchiveState],
    state: JAXMARLHSMEvaluationState,
    *,
    authority_legal_mask: jnp.ndarray,
    selected_action_id: jnp.ndarray,
    semantic_profile: SemanticProfile,
    workflow: str | None = None,
) -> JAXMARLHSMEvaluationState:
    """Observe a traced decision, suppressing all output after an authority defect.

    The returned ``valid`` flag must be checked at the host workflow boundary
    before scores or diagnostics are published. An invalid action performs no
    semantic evaluation, records no transition, and contributes no metric.

    Args:
        implementation: Canonical replay-and-solve implementation.
        state: Current compiled evaluation-lane state.
        authority_legal_mask: Unmodified acting-agent JAXMARL legal mask.
        selected_action_id: Action already selected by the evaluation policy.
        semantic_profile: Stable H-Group semantic profile.
        workflow: Optional configured logging label for complete diagnostics.

    Returns:
        Advanced diagnostic state, or an invalid unchanged state on a defect.

    Raises:
        ValueError: If static array schemas are malformed.
    """

    if authority_legal_mask.ndim != 1 or authority_legal_mask.dtype != jnp.dtype(
        jnp.bool_
    ):
        raise ValueError("authority legal mask must be a one-dimensional boolean mask")
    if selected_action_id.shape != () or selected_action_id.dtype != jnp.dtype(
        jnp.int8
    ):
        raise ValueError("selected action ID violates its fixed scalar schema")

    archive = state.archive
    action_count = (2 * archive.hand_size + 10 * (archive.num_players - 1) + 1).astype(
        jnp.int32
    )
    action = selected_action_id.astype(jnp.int32)
    safe_action = jnp.clip(action, 0, authority_legal_mask.shape[0] - 1)
    decision_valid = (
        state.valid
        & (action_count == authority_legal_mask.shape[0])
        & (action >= 0)
        & (action < action_count - 1)
        & authority_legal_mask[safe_action]
    )

    def observe_valid(_: None) -> JAXMARLHSMEvaluationState:
        decision = evaluate_jaxmarl_diagnostic_decision(
            implementation,
            archive,
            authority_legal_mask=authority_legal_mask,
            selected_action_id=selected_action_id,
            semantic_profile=semantic_profile,
        )

        def publish_success(_: None) -> JAXMARLHSMEvaluationState:
            if workflow is not None:
                log_evaluation_decision(decision, workflow=workflow)
            return JAXMARLHSMEvaluationState(
                archive=decision.next_archive,
                metric_totals=add_evaluation_metrics(
                    state.metric_totals, decision.metric_delta
                ),
                valid=jnp.asarray(True, dtype=jnp.bool_),
            )

        return jax.lax.cond(
            decision.valid,
            publish_success,
            reject_invalid,
            operand=None,
        )

    def reject_invalid(_: None) -> JAXMARLHSMEvaluationState:
        return state.replace(valid=jnp.asarray(False, dtype=jnp.bool_))

    if not isinstance(decision_valid, jax.core.Tracer):
        if bool(decision_valid):
            return observe_valid(None)
        return reject_invalid(None)
    return jax.lax.cond(decision_valid, observe_valid, reject_invalid, operand=None)
