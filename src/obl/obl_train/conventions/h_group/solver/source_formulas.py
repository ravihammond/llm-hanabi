"""Source Formulas ownership moved from the mature compiler."""

from __future__ import annotations


from typing import TYPE_CHECKING


import jax.numpy as jnp


from ..replay.projection import HSMEvaluationRequest


from ..replay.limits import (
    MAX_HAND_SIZE,
    MAX_PLAYERS,
    MAX_TRANSITIONS,
    NUM_IDENTITIES,
    STANDARD_IDENTITY_COPY_COUNTS,
)


from ..projections.semantic import HSMResult

from .._runtime_shapes import license_contribution_count

if TYPE_CHECKING:
    from ._runtime_shapes import RuntimeShape
from ..program import (
    GuardedTemporalConstraintProgram,
    KnowledgeFrameKind,
    PredicateFormulaKind,
)


_FULL_IDENTITY_MASK = (1 << NUM_IDENTITIES) - 1
_RANK_ZERO_IDENTITY_MASK = sum(1 << identity for identity in range(0, 25, 5))
_FRAME_KIND_COUNT = len(KnowledgeFrameKind)
_COPY_COUNTS = jnp.asarray(STANDARD_IDENTITY_COPY_COUNTS, dtype=jnp.uint8)
_LICENSE_CONTRIBUTION_COUNT = license_contribution_count(MAX_HAND_SIZE)
_MAX_PLAY_PREREQUISITES = MAX_HAND_SIZE
_MAX_HISTORICAL_FOCUS_LANES = 5
_PHYSICAL_SEMANTIC_VARIANT_COUNT = MAX_PLAYERS + 1
from ..rules.relationships.guarded import GuardedResultSemanticReferences


def attach_source_linked_predicate_formulas(
    program: GuardedTemporalConstraintProgram,
    request: HSMEvaluationRequest,
    result: HSMResult,
    references: GuardedResultSemanticReferences,
    source_by_transition: jnp.ndarray,
) -> tuple[
    GuardedTemporalConstraintProgram, GuardedResultSemanticReferences, jnp.ndarray
]:
    """Gate historical physical meanings by continued Source activity.

    Each unique historical condition owns one shared four-row formula package:
    Physical Set, Source Active, their conjunction, and its negation. Consumers
    with several signed conditions receive a short shared-AND chain. Current
    root packages keep their direct physical-set references because no Source
    row exists for an action that is still being classified.

    Overflow is all-or-nothing. The original predicate references remain in
    place, the formula table stays empty, and the returned capacity proof is
    false so no partially source-linked result can be published.
    """
    predicate_width = references.connections.predicate_set_ids.shape[1]
    consumer_set_ids = jnp.concatenate(
        (
            references.connections.predicate_set_ids,
            references.obligations.predicate_set_ids,
        ),
        axis=0,
    )
    consumer_expected = jnp.concatenate(
        (
            references.connections.predicate_set_expected,
            references.obligations.predicate_set_expected,
        ),
        axis=0,
    )
    consumer_source_transition = jnp.concatenate(
        (
            references.connections.predicate_source_transition,
            references.obligations.predicate_source_transition,
        ),
        axis=0,
    )
    consumer_count = jnp.concatenate(
        (
            references.connections.predicate_set_count,
            references.obligations.predicate_set_count,
        )
    )
    predicate_axis = jnp.arange(predicate_width, dtype=jnp.int32)
    active_slot = predicate_axis[None, :] < consumer_count[:, None]
    safe_source_transition = jnp.clip(
        consumer_source_transition, 0, MAX_TRANSITIONS - 1
    )
    consumer_source_id = source_by_transition[safe_source_transition]
    historical_slot = (
        active_slot
        & (consumer_set_ids >= 0)
        & (consumer_source_transition >= 0)
        & (consumer_source_transition < request.target_boundary)
        & (consumer_source_id >= 0)
    )
    set_capacity = program.physical_predicate_sets.valid.size
    flat_valid = historical_slot.reshape(-1)
    flat_set_id = consumer_set_ids.reshape(-1)
    flat_source_id = consumer_source_id.reshape(-1)
    flat_expected = consumer_expected.reshape(-1)
    pair_key = flat_source_id * set_capacity + flat_set_id
    pair_axis = jnp.arange(pair_key.size, dtype=jnp.int32)
    invalid_pair_key = set_capacity * program.sources.valid.size
    sorted_pair_position = jnp.argsort(
        jnp.where(flat_valid, pair_key, invalid_pair_key), stable=True
    )
    sorted_pair_key = pair_key[sorted_pair_position]
    sorted_pair_valid = flat_valid[sorted_pair_position]
    unique_sorted_pair = sorted_pair_valid & (
        (pair_axis == 0) | (sorted_pair_key != jnp.roll(sorted_pair_key, 1))
    )
    pair_index_sorted = jnp.cumsum(unique_sorted_pair.astype(jnp.int32)) - 1
    pair_index = (
        jnp.full_like(pair_index_sorted, -1)
        .at[sorted_pair_position]
        .set(pair_index_sorted)
    )
    unique_pair_count = jnp.sum(unique_sorted_pair, dtype=jnp.int32)
    packed_unique_sorted_position = jnp.nonzero(
        unique_sorted_pair, size=pair_key.size, fill_value=0
    )[0]
    packed_unique_pair = sorted_pair_position[packed_unique_sorted_position]
    unique_pair_valid = pair_axis < unique_pair_count
    signed_literal_id = 4 * pair_index + jnp.where(flat_expected, 2, 3)
    signed_literal_id = jnp.where(flat_valid, signed_literal_id, -1).reshape(
        historical_slot.shape
    )
    literal_sort_key = jnp.where(
        historical_slot,
        predicate_axis[None, :],
        predicate_width + predicate_axis[None, :],
    )
    packed_literal_slot = jnp.argsort(literal_sort_key, axis=1, stable=True)
    packed_literal_id = jnp.take_along_axis(
        signed_literal_id, packed_literal_slot, axis=1
    )
    historical_count = jnp.sum(historical_slot, axis=1, dtype=jnp.int32)
    operator_width = max(predicate_width - 1, 1)
    operator_stage = jnp.arange(operator_width, dtype=jnp.int32)
    operator_valid = operator_stage[None, :] < jnp.maximum(
        historical_count[:, None] - 1, 0
    )
    operator_rank = jnp.cumsum(operator_valid.reshape(-1).astype(jnp.int32)) - 1
    operator_count = jnp.sum(operator_valid, dtype=jnp.int32)
    package_row_count = 4 * unique_pair_count
    operator_row_id = (package_row_count + operator_rank).reshape(operator_valid.shape)
    safe_final_operator = jnp.clip(historical_count - 2, 0, operator_width - 1)
    final_operator_id = jnp.take_along_axis(
        operator_row_id, safe_final_operator[:, None], axis=1
    )[:, 0]
    consumer_formula_id = jnp.where(
        historical_count == 1,
        packed_literal_id[:, 0],
        jnp.where(historical_count > 1, final_operator_id, -1),
    ).astype(jnp.int32)
    formulas = program.predicate_formulas
    required_formula_count = package_row_count + operator_count
    within_capacity = required_formula_count <= formulas.valid.size
    formula_axis = jnp.arange(formulas.valid.size, dtype=jnp.int32)
    published_formula_count = jnp.where(within_capacity, required_formula_count, 0)
    formula_valid = formula_axis < published_formula_count
    formula_kind = jnp.zeros_like(formulas.kind)
    formula_set_id = jnp.full_like(formulas.physical_predicate_set_id, -1)
    formula_source_id = jnp.full_like(formulas.source_id, -1)
    formula_left_id = jnp.full_like(formulas.left_id, -1)
    formula_right_id = jnp.full_like(formulas.right_id, -1)
    unique_index = jnp.arange(pair_key.size, dtype=jnp.int32)
    package_valid = within_capacity & unique_pair_valid
    package_base = 4 * unique_index
    selected_set_id = flat_set_id[packed_unique_pair]
    selected_source_id = flat_source_id[packed_unique_pair]
    formula_kind = formula_kind.at[package_base].set(
        jnp.where(package_valid, int(PredicateFormulaKind.PHYSICAL_SET), 0).astype(
            jnp.uint8
        ),
        mode="drop",
    )
    formula_set_id = formula_set_id.at[package_base].set(
        jnp.where(package_valid, selected_set_id, -1), mode="drop"
    )
    formula_kind = formula_kind.at[package_base + 1].set(
        jnp.where(package_valid, int(PredicateFormulaKind.SOURCE_ACTIVE), 0).astype(
            jnp.uint8
        ),
        mode="drop",
    )
    formula_source_id = formula_source_id.at[package_base + 1].set(
        jnp.where(package_valid, selected_source_id, -1), mode="drop"
    )
    formula_kind = formula_kind.at[package_base + 2].set(
        jnp.where(package_valid, int(PredicateFormulaKind.AND), 0).astype(jnp.uint8),
        mode="drop",
    )
    formula_left_id = formula_left_id.at[package_base + 2].set(
        jnp.where(package_valid, package_base, -1), mode="drop"
    )
    formula_right_id = formula_right_id.at[package_base + 2].set(
        jnp.where(package_valid, package_base + 1, -1), mode="drop"
    )
    formula_kind = formula_kind.at[package_base + 3].set(
        jnp.where(package_valid, int(PredicateFormulaKind.NOT), 0).astype(jnp.uint8),
        mode="drop",
    )
    formula_left_id = formula_left_id.at[package_base + 3].set(
        jnp.where(package_valid, package_base + 2, -1), mode="drop"
    )
    flat_operator_valid = within_capacity & operator_valid.reshape(-1)
    flat_operator_row = operator_row_id.reshape(-1)
    operator_destination = jnp.where(
        flat_operator_valid, flat_operator_row, formulas.valid.size
    )
    flat_operator_stage = jnp.broadcast_to(
        operator_stage[None, :], operator_valid.shape
    ).reshape(-1)
    flat_operator_consumer = jnp.broadcast_to(
        jnp.arange(consumer_set_ids.shape[0], dtype=jnp.int32)[:, None],
        operator_valid.shape,
    ).reshape(-1)
    operator_left = jnp.where(
        flat_operator_stage == 0,
        packed_literal_id[flat_operator_consumer, 0],
        flat_operator_row - 1,
    )
    operator_right = packed_literal_id[
        flat_operator_consumer,
        jnp.clip(flat_operator_stage + 1, 0, predicate_width - 1),
    ]
    formula_kind = formula_kind.at[operator_destination].set(
        jnp.where(flat_operator_valid, int(PredicateFormulaKind.AND), 0).astype(
            jnp.uint8
        ),
        mode="drop",
    )
    formula_left_id = formula_left_id.at[operator_destination].set(
        jnp.where(flat_operator_valid, operator_left, -1), mode="drop"
    )
    formula_right_id = formula_right_id.at[operator_destination].set(
        jnp.where(flat_operator_valid, operator_right, -1), mode="drop"
    )
    formula_table = formulas.replace(
        count=published_formula_count.astype(jnp.int32),
        valid=formula_valid,
        kind=formula_kind,
        physical_predicate_set_id=formula_set_id,
        source_id=formula_source_id,
        left_id=formula_left_id,
        right_id=formula_right_id,
    )
    connection_capacity = result.play_connections.valid.size
    connection_formula_id = consumer_formula_id[:connection_capacity]
    obligation_formula_id = consumer_formula_id[connection_capacity:]
    publish_formula = within_capacity & (consumer_formula_id >= 0)
    publish_slot = within_capacity & historical_slot
    retained_slot = active_slot & ~publish_slot
    retained_sort_key = jnp.where(
        retained_slot,
        predicate_axis[None, :],
        predicate_width + predicate_axis[None, :],
    )
    retained_order = jnp.argsort(retained_sort_key, axis=1, stable=True)
    retained_count = jnp.sum(retained_slot, axis=1, dtype=jnp.int32)
    retained_valid = predicate_axis[None, :] < retained_count[:, None]
    retained_set_ids = jnp.where(
        retained_valid,
        jnp.take_along_axis(consumer_set_ids, retained_order, axis=1),
        -1,
    )
    retained_set_expected = jnp.where(
        retained_valid,
        jnp.take_along_axis(consumer_expected, retained_order, axis=1),
        True,
    )
    retained_source_transition = jnp.where(
        retained_valid,
        jnp.take_along_axis(consumer_source_transition, retained_order, axis=1),
        -1,
    ).astype(jnp.int16)
    return (
        program.replace(predicate_formulas=formula_table),
        references.replace(
            connections=references.connections.replace(
                predicate_set_count=retained_count[:connection_capacity],
                predicate_set_ids=retained_set_ids[:connection_capacity],
                predicate_set_expected=retained_set_expected[:connection_capacity],
                predicate_source_transition=retained_source_transition[
                    :connection_capacity
                ],
                formula_id=jnp.where(
                    publish_formula[:connection_capacity], connection_formula_id, -1
                ),
            ),
            obligations=references.obligations.replace(
                predicate_set_count=retained_count[connection_capacity:],
                predicate_set_ids=retained_set_ids[connection_capacity:],
                predicate_set_expected=retained_set_expected[connection_capacity:],
                predicate_source_transition=retained_source_transition[
                    connection_capacity:
                ],
                formula_id=jnp.where(
                    publish_formula[connection_capacity:], obligation_formula_id, -1
                ),
            ),
        ),
        within_capacity,
    )
