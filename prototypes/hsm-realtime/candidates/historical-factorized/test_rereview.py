"""Regression tests for the second independent factorized-adapter review."""

from __future__ import annotations

import inspect

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import test_factorized as suite


adapter = suite.adapter
factorized = suite.factorized


@pytest.fixture(scope="module")
def guarded_two_save():
    """Return one synthetic canonical guarded 2-Save package and IDs."""

    case = suite._load("capture").capture_case(3)
    history, _ = suite._with_guarded_package(
        case, int(adapter.FocusedMeaning.TWO_SAVE)
    )
    interpretations = history.plan.focused_interpretations
    interpretation_id = int(np.asarray(interpretations.count)) - 1
    output_id = int(np.asarray(interpretations.output_start[interpretation_id]))
    set_id = int(
        np.asarray(
            history.plan.output_contributions.physical_predicate_set_ids[
                output_id, 0
            ]
        )
    )
    assert bool(adapter._set_semantics(history.plan).valid_input)
    return history, interpretation_id, output_id, set_id


def test_rejects_second_mapped_nonowner_save(guarded_two_save) -> None:
    """Reject another mapped Critical Save sharing a guarded 2-Save set."""

    history, interpretation_id, output_id, _ = guarded_two_save
    plan = history.plan
    outputs, copied_output = suite._append_clone(
        plan.output_contributions, output_id
    )
    interpretations, copied_interpretation = suite._append_clone(
        plan.focused_interpretations, interpretation_id
    )
    interpretations = interpretations.replace(
        output_start=interpretations.output_start.at[copied_interpretation].set(
            copied_output
        ),
        meaning=interpretations.meaning.at[copied_interpretation].set(
            int(adapter.FocusedMeaning.CRITICAL_SAVE)
        ),
    )
    malformed = plan.replace(
        output_contributions=outputs,
        focused_interpretations=interpretations,
    )
    assert not bool(adapter._set_semantics(malformed).valid_input)


def test_rejects_two_save_false_set_expectation(guarded_two_save) -> None:
    """Reject a guarded output that expects its reused set to be false."""

    history, _, output_id, _ = guarded_two_save
    plan = history.plan
    outputs = plan.output_contributions.replace(
        physical_predicate_set_expected=(
            plan.output_contributions.physical_predicate_set_expected.at[
                output_id, 0
            ].set(False)
        )
    )
    malformed = plan.replace(output_contributions=outputs)
    assert not bool(adapter._set_semantics(malformed).valid_input)


def test_rejects_two_save_direct_mask_not_implied(guarded_two_save) -> None:
    """Reject a direct focus gate narrower than a reused FULL set clause."""

    history, _, output_id, set_id = guarded_two_save
    plan = history.plan
    assert int(np.asarray(plan.physical_predicate_sets.identity_masks[set_id, 0, 0])) == (
        factorized.FULL_IDENTITY_MASK
    )
    outputs = plan.output_contributions.replace(
        identity_mask=plan.output_contributions.identity_mask.at[output_id].set(
            jnp.uint32(1)
        )
    )
    malformed = plan.replace(output_contributions=outputs)
    assert not bool(adapter._set_semantics(malformed).valid_input)


def _private_surface_signature():
    """Load the private retained surface used by both provenance negatives."""

    integration = suite._load("retained_integration")
    signature = inspect.signature(integration._resolve_retained_history_chunk)
    assert tuple(signature.parameters) == (
        "boundaries",
        "requests",
        "states",
        "shape",
    )
    assert not hasattr(adapter, "resolve_atomic_factorized_mistaken_actions_bucketed")
    return signature


def test_actor_mask_mutation_cannot_enter_selected_surface() -> None:
    """Reject a historical actor-mask record at the selected API boundary."""

    case = suite._load("capture").capture_case(3)
    masks = case.compilation.actor_candidate_identity_masks
    mutated = case.compilation.replace(
        actor_candidate_identity_masks=masks.at[0, 0].set(
            masks[0, 0] ^ jnp.uint32(1)
        )
    )
    with pytest.raises(TypeError):
        _private_surface_signature().bind(
            None, None, None, None, compilation=mutated
        )


def test_live_literal_plan_mutation_cannot_enter_selected_surface() -> None:
    """Reject a semantically live literal-plan record at the private boundary."""

    case = suite._load("capture").capture_case(3)
    plan = case.compilation.plan
    live = np.flatnonzero(np.asarray(plan.identity_restrictions.valid))
    assert live.size > 0
    row = int(live[0])
    restrictions = plan.identity_restrictions.replace(
        allowed_identity_mask=plan.identity_restrictions.allowed_identity_mask.at[
            row
        ].set(
            plan.identity_restrictions.allowed_identity_mask[row] ^ jnp.uint32(1)
        )
    )
    mutated = case.compilation.replace(
        plan=plan.replace(identity_restrictions=restrictions)
    )
    with pytest.raises(TypeError):
        _private_surface_signature().bind(
            None, None, None, None, compilation=mutated
        )


def test_no_positive_guard_is_before_pair_compilation() -> None:
    """Certify a no-history value and the lexical placement of the runtime cond."""

    case = suite._load("capture").capture_case(0)
    values = adapter._atomic_inputs_from_compilation(
        case.boundary, case.compilation, case.request
    )
    value = adapter._factorized_from_atomic_inputs(
        values,
        jnp.zeros((1, factorized.SOURCE_CAPACITY), dtype=jnp.bool_),
    )
    within, valid = factorized.factorized_history_status(value)
    jax.block_until_ready((within, valid))
    assert bool(within) and bool(valid)
    assert not bool(
        adapter._has_positive_historical_violation(case.request, values.history)
    )
    source = inspect.getsource(adapter._resolve_prepared_bucketed)
    status = source.index("factorized_history_status")
    conditional = source.index("jax.lax.cond")
    compile_families = source.index("compile_factorized_history_bucketed")
    assert status < conditional < compile_families
    empty = adapter._no_family_result(values.history, within, valid)
    assert bool(empty.valid_input) and int(empty.pass_count) == 0


def test_scalar_scatter_is_exact_and_linear_in_rows() -> None:
    """Match duplicate and malformed row keys without an H-by-9 broadcast."""

    rows = jnp.asarray((True, True, True, True, True, True, False, True))
    roots = jnp.asarray((0, 0, 71, 72, -1, 3, 3, 3), dtype=jnp.int32)
    classifiers = jnp.asarray((1, 1, 8, 1, 1, 6, 6, 4), dtype=jnp.int32)
    actual = adapter._scatter_scalar(rows, roots, classifiers)
    expected = np.zeros((factorized.ROOT_CAPACITY, 9), dtype=bool)
    expected[0, 1] = True
    expected[71, 8] = True
    expected[3, 6] = True
    expected[3, 4] = True
    np.testing.assert_array_equal(actual, expected)
    source = inspect.getsource(adapter._scatter_scalar)
    assert ".at[flat].add" in source
    assert "rows[None" not in source


def test_chunk_scheduler_serializes_only_compacted_active_lanes() -> None:
    """Keep expensive family branches in scalar lax.map, not an outer vmap."""

    integration = suite._load("retained_integration")
    source = inspect.getsource(integration._run_active_lanes)
    assert "jnp.nonzero" in source
    assert "jax.lax.map" in source
    assert "compile_factorized_history_bucketed" in source
    assert "jax.vmap" not in source
