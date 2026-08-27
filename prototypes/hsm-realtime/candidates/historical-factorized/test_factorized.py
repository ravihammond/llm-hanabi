"""Correctness tests for shared historical Violation/Source factorization."""

from __future__ import annotations

from dataclasses import replace
import importlib.util
import inspect
from pathlib import Path
import sys

import jax
import jax.numpy as jnp
import numpy as np
import pytest


_HERE = Path(__file__).resolve().parent


def _load(name: str):
    """Load one prototype module from its isolated hyphenated directory."""

    path = _HERE / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


factorized = _load("factorized")
adapter = _load("adapter")


def _pack(values: np.ndarray) -> jax.Array:
    """Pack one NumPy Boolean assignment row through the independent helper."""

    return factorized.dense_mask.pack_words(jnp.asarray(values))


def _empty_value(root_count: int = 2, cut_count: int = 2):
    """Return one canonical fixed-capacity input with no Source or rectangles."""

    base = np.zeros((factorized.ASSIGNMENT_COUNT,), bool)
    base[:4096] = True
    roots = np.arange(factorized.ROOT_CAPACITY) < root_count
    return factorized.FactorizedHistory(
        _pack(base),
        jnp.zeros((72, 42), dtype=jnp.bool_),
        jnp.zeros((72, 42, 4), dtype=jnp.uint32),
        jnp.zeros((72, 9), dtype=jnp.bool_),
        jnp.full((72,), -1, dtype=jnp.int32),
        jnp.zeros((72,), dtype=jnp.bool_),
        jnp.zeros((72,), dtype=jnp.bool_),
        jnp.zeros((72,), dtype=jnp.int16),
        jnp.zeros((72,), dtype=jnp.int16),
        jnp.zeros((72,), dtype=jnp.int32),
        jnp.asarray(roots),
        jnp.zeros((72,), dtype=jnp.bool_),
        jnp.arange(72, dtype=jnp.int16),
        jnp.full((72,), -1, dtype=jnp.int32),
        jnp.ones((72,), dtype=jnp.bool_),
        jnp.zeros((cut_count, 72), dtype=jnp.bool_),
        jnp.asarray(True),
        jnp.asarray(True),
        jnp.asarray(True),
        jnp.asarray(True),
    )


def _random_descriptors(seed: int):
    """Generate fixed-seed canonical boxes at every audited family capacity."""

    rng = np.random.default_rng(seed)
    valid = np.zeros((72, 42), bool)
    masks = np.zeros((72, 42, 4), np.uint32)
    for root, limits in enumerate(((1, 1, 5, 34, 1), (1, 0, 3, 9, 0))):
        for (start, stop), count in zip(((0, 1), (1, 2), (2, 7), (7, 41), (41, 42)), limits):
            for slot in range(start, start + count):
                valid[root, slot] = True
                for axis in range(4):
                    chosen = rng.choice(25, size=int(rng.integers(1, 8)), replace=False)
                    masks[root, slot, axis] = np.bitwise_or.reduce(
                        np.left_shift(np.uint32(1), chosen.astype(np.uint32))
                    )
    return valid, masks


def _append_clone(table, source: int):
    """Append one exact table-row clone while preserving the counted prefix."""

    destination = int(np.asarray(table.count))
    updates = {"count": table.count + 1}
    for name in table.__dataclass_fields__:
        if name == "count":
            continue
        values = getattr(table, name)
        updates[name] = values.at[destination].set(values[source])
    return table.replace(**updates), destination


def _with_guarded_package(case, meaning: int):
    """Append one canonical physical set, focused output/FI, and license pair."""

    plan = case.plan
    source_by_transition = np.asarray(case.history.source_by_transition)
    transition = max(int(row) for row in np.flatnonzero(source_by_transition >= 0))
    source = int(source_by_transition[transition])
    focus = int(case.history.source_graph.chronology.focus_card_id[transition])
    action = int(case.history.historical_roots.action_id[transition])
    sets = plan.physical_predicate_sets
    set_id = int(np.asarray(sets.count))
    sets = sets.replace(
        count=sets.count + 1,
        valid=sets.valid.at[set_id].set(True),
        clause_count=sets.clause_count.at[set_id].set(1),
        atom_count=sets.atom_count.at[set_id, 0].set(1),
        physical_card_ids=sets.physical_card_ids.at[set_id, 0, 0].set(focus),
        identity_masks=sets.identity_masks.at[set_id, 0, 0].set(
            jnp.uint32(factorized.FULL_IDENTITY_MASK)
        ),
    )
    outputs = plan.output_contributions
    output_id = int(np.asarray(outputs.count))
    outputs = outputs.replace(
        count=outputs.count + 1,
        valid=outputs.valid.at[output_id].set(True),
        source_id=outputs.source_id.at[output_id].set(source),
        physical_card_id=outputs.physical_card_id.at[output_id].set(focus),
        identity_mask=outputs.identity_mask.at[output_id].set(
            jnp.uint32(factorized.FULL_IDENTITY_MASK)
        ),
        physical_predicate_set_count=(
            outputs.physical_predicate_set_count.at[output_id].set(1)
        ),
        physical_predicate_set_ids=(
            outputs.physical_predicate_set_ids.at[output_id, 0].set(set_id)
        ),
    )
    interpretations = plan.focused_interpretations
    interpretation_id = int(np.asarray(interpretations.count))
    interpretations = interpretations.replace(
        count=interpretations.count + 1,
        valid=interpretations.valid.at[interpretation_id].set(True),
        source_id=interpretations.source_id.at[interpretation_id].set(source),
        action_id=interpretations.action_id.at[interpretation_id].set(action),
        focus_card_id=interpretations.focus_card_id.at[interpretation_id].set(focus),
        output_start=interpretations.output_start.at[interpretation_id].set(output_id),
        meaning=interpretations.meaning.at[interpretation_id].set(meaning),
    )
    licenses = plan.action_licenses
    start = int(np.asarray(licenses.count))
    rows = jnp.asarray((start, start + 1), dtype=jnp.int32)
    licenses = licenses.replace(
        count=licenses.count + 2,
        valid=licenses.valid.at[rows].set(True),
        positive=licenses.positive.at[rows].set(jnp.asarray((True, False))),
        root_boundary=licenses.root_boundary.at[rows].set(transition),
        action_id=licenses.action_id.at[rows].set(action),
        classifier_id=licenses.classifier_id.at[rows].set(int(adapter.Classifier.FOCUSED_CLUE)),
        physical_predicate_set_count=(
            licenses.physical_predicate_set_count.at[rows].set(1)
        ),
        physical_predicate_set_ids=(
            licenses.physical_predicate_set_ids.at[rows, 0].set(set_id)
        ),
        kind=licenses.kind.at[rows].set(
            jnp.asarray(
                (int(adapter.LicenseKind.FOLLOW), int(adapter.LicenseKind.VIOLATION)),
                dtype=licenses.kind.dtype,
            )
        ),
    )
    plan = plan.replace(
        physical_predicate_sets=sets,
        output_contributions=outputs,
        focused_interpretations=interpretations,
        action_licenses=licenses,
    )
    return case.history.replace(plan=plan), start


def _with_duplicated_source_package(case, *, distinct: bool):
    """Append a second ordered expected/actual Save response package."""

    plan = case.plan
    licenses = plan.action_licenses
    source_row = int(
        np.flatnonzero(
            np.asarray(licenses.valid) & (np.asarray(licenses.source_id) >= 0)
        )[0]
    )
    source = int(licenses.source_id[source_row])
    focus = int(licenses.physical_card_ids[source_row, 0])
    interpretations = plan.focused_interpretations
    outputs = plan.output_contributions
    candidates = []
    for row in np.flatnonzero(np.asarray(interpretations.valid)):
        output = int(interpretations.output_start[row])
        save = int(interpretations.meaning[row]) in tuple(
            int(value) for value in adapter._SAVE_MEANING
        )
        paired = (
            0 <= output < outputs.valid.size
            and bool(outputs.valid[output])
            and int(outputs.source_id[output]) == source
            and int(outputs.physical_card_id[output]) == focus
            and int(outputs.identity_mask[output])
            == int(licenses.physical_identity_masks[source_row, 0])
            and int(outputs.physical_predicate_set_count[output])
            == int(licenses.physical_predicate_set_count[source_row])
            and np.array_equal(
                np.asarray(outputs.physical_predicate_set_ids[output]),
                np.asarray(licenses.physical_predicate_set_ids[source_row]),
            )
            and np.array_equal(
                np.asarray(outputs.physical_predicate_set_expected[output]),
                np.asarray(licenses.physical_predicate_set_expected[source_row]),
            )
            and int(outputs.formula_id[output]) == int(licenses.formula_id[source_row])
            and bool(outputs.formula_expected[output])
            == bool(licenses.formula_expected[source_row])
            and int(interpretations.guard_id[row]) == int(licenses.guard_id[source_row])
        )
        if (
            save
            and int(interpretations.source_id[row]) == source
            and int(interpretations.focus_card_id[row]) == focus
            and paired
        ):
            candidates.append(int(row))
    assert len(candidates) == 1
    interpretation_row = candidates[0]
    output_row = int(interpretations.output_start[interpretation_row])
    outputs, new_output = _append_clone(outputs, output_row)
    interpretations, new_interpretation = _append_clone(
        interpretations, interpretation_row
    )
    interpretations = interpretations.replace(
        output_start=interpretations.output_start.at[new_interpretation].set(new_output)
    )
    licenses, new_license = _append_clone(licenses, source_row)
    if distinct:
        new_mask = licenses.physical_identity_masks[source_row, 0] ^ jnp.uint32(1)
        outputs = outputs.replace(
            identity_mask=outputs.identity_mask.at[new_output].set(new_mask)
        )
        licenses = licenses.replace(
            physical_identity_masks=(
                licenses.physical_identity_masks.at[new_license, 0].set(new_mask)
            )
        )
    return plan.replace(
        output_contributions=outputs,
        focused_interpretations=interpretations,
        action_licenses=licenses,
    ), source_row, new_license


def test_five_family_pair_join_matches_independent_row_loop() -> None:
    """Compare all 42 primitive slots with the prior exact rectangle loop."""

    value = _empty_value()
    valid, masks = _random_descriptors(20260826)
    value = value._replace(
        descriptor_valid=jnp.asarray(valid),
        descriptor_axis_masks=jnp.asarray(masks),
        source_by_transition=value.source_by_transition.at[0].set(0),
        source_valid=value.source_valid.at[0].set(True),
        source_transition=value.source_transition.at[0].set(0),
        source_available=value.source_available.at[0].set(1),
        source_focus_card=value.source_focus_card.at[0].set(7),
    )
    actual = factorized.evaluate_factorized_history(value)
    jax.block_until_ready(actual)
    assert bool(actual.valid_input)
    for root in range(2):
        expected = factorized.dense_mask.compile_rectangle_groups(
            value.descriptor_valid[root],
            factorized._FAMILY_BY_SLOT,
            value.descriptor_axis_masks[root],
            group_count=5,
        )
        np.testing.assert_array_equal(actual.family_words[root], expected)


def test_exact_rank_buckets_match_unbucketed_fallback() -> None:
    """Match boundary-adjacent live ranks against the fixed-rank oracle."""

    live_counts = (0, 1, 2, 3, 7, 8, 9, 15, 16, 17, 41, 42)
    value = _empty_value(root_count=len(live_counts))
    rng = np.random.default_rng(20260826)
    valid = np.zeros((72, 42), bool)
    masks = np.zeros((72, 42, 4), np.uint32)
    for root, count in enumerate(live_counts):
        allocation = (range(7, 41), range(2, 7), range(1, 2), range(0, 1), range(41, 42))
        slots = np.asarray(
            [slot for family in allocation for slot in family][:count], dtype=np.int32
        )
        valid[root, slots] = True
        masks[root, slots] = rng.integers(
            1, factorized.FULL_IDENTITY_MASK + 1, size=(count, 4), dtype=np.uint32
        )
    value = value._replace(
        descriptor_valid=jnp.asarray(valid),
        descriptor_axis_masks=jnp.asarray(masks),
        source_by_transition=value.source_by_transition.at[11].set(0),
        source_valid=value.source_valid.at[0].set(True),
        source_transition=value.source_transition.at[0].set(11),
        source_available=value.source_available.at[0].set(12),
        source_focus_card=value.source_focus_card.at[0].set(7),
    )
    expected = factorized.evaluate_factorized_history(value)
    actual = factorized.evaluate_factorized_history_bucketed(value)
    jax.block_until_ready((actual, expected))
    assert jax.tree_util.tree_all(
        jax.tree.map(jnp.array_equal, actual, expected)
    )


def test_empty_exact_base_is_satisfiable_false_not_vacuously_universal() -> None:
    """Keep exact emptiness valid while suppressing every universal result."""

    value = _empty_value()._replace(
        base_words=jnp.zeros((factorized.WORD_COUNT,), dtype=jnp.uint32)
    )
    result = factorized.evaluate_factorized_history(value)
    jax.block_until_ready(result)
    assert bool(result.valid_input)
    assert not bool(jnp.any(result.satisfiable))
    assert not bool(jnp.any(result.universal_rule_violation))
    assert not bool(jnp.any(result.universal_final_violation))


def test_negative_focused_union_and_scalar_channels_are_not_conflated() -> None:
    """Keep asserted Focused, retracted guarded, Good Touch, and scalar masks."""

    value = _empty_value(root_count=1)
    valid = np.zeros((72, 42), bool)
    masks = np.zeros((72, 42, 4), np.uint32)
    full = np.uint32(factorized.FULL_IDENTITY_MASK)
    valid[0, [0, 1, 2, 7]] = True
    masks[0, [0, 1, 2, 7]] = full
    masks[0, 1, 0] = np.uint32(1)
    masks[0, 2, 0] = np.uint32(2)
    masks[0, 7, 0] = np.uint32(4)
    scalar = np.zeros((72, 9), bool)
    scalar[0, 6] = True
    value = value._replace(
        descriptor_valid=jnp.asarray(valid),
        descriptor_axis_masks=jnp.asarray(masks),
        scalar_violation=jnp.asarray(scalar),
    )
    result = factorized.evaluate_factorized_history(value)
    jax.block_until_ready(result)
    assert bool(result.valid_input)
    assert bool(result.universal_rule_violation[0, 0, 6])
    assert not bool(result.universal_rule_violation[0, 0, 0])
    assert not bool(result.universal_rule_violation[0, 0, 4])
    assert bool(result.universal_final_violation[0, 0])


def test_chronological_sources_query_before_add_and_respect_each_cut() -> None:
    """A Source born at a transition affects only later matching-card plays."""

    value = _empty_value(root_count=4)
    full = np.uint32(factorized.FULL_IDENTITY_MASK)
    valid = np.zeros((72, 42), bool)
    masks = np.zeros((72, 42, 4), np.uint32)
    valid[0, 41] = True
    masks[0, 41] = full
    masks[0, 41, 0] = np.uint32(1)
    valid[2, 41] = True
    masks[2, 41] = full
    masks[2, 41, 0] = np.uint32(2)
    base_axes = np.asarray(factorized.dense_mask.ASSIGNMENT_AXES)
    base = base_axes[0] == 0
    source_by_transition = np.full((72,), -1, np.int32)
    source_by_transition[[0, 2]] = [0, 1]
    source_valid = np.zeros((72,), bool)
    source_valid[:2] = True
    source_transition = np.zeros((72,), np.int16)
    source_transition[:2] = [0, 2]
    source_available = np.zeros((72,), np.int16)
    source_available[:2] = [1, 3]
    source_focus = np.zeros((72,), np.int32)
    source_focus[:2] = 7
    is_play = np.zeros((72,), bool)
    is_play[[1, 3]] = True
    played = np.full((72,), -1, np.int32)
    played[[1, 3]] = 7
    cuts = np.zeros((2, 72), bool)
    cuts[1, 0] = True
    value = value._replace(
        base_words=_pack(base),
        descriptor_valid=jnp.asarray(valid),
        descriptor_axis_masks=jnp.asarray(masks),
        source_by_transition=jnp.asarray(source_by_transition),
        source_valid=jnp.asarray(source_valid),
        source_transition=jnp.asarray(source_transition),
        source_available=jnp.asarray(source_available),
        source_focus_card=jnp.asarray(source_focus),
        root_is_play=jnp.asarray(is_play),
        played_stable_card=jnp.asarray(played),
        disabled_by_cut=jnp.asarray(cuts),
    )
    result = factorized.evaluate_factorized_history(value)
    jax.block_until_ready(result)
    assert bool(result.valid_input)
    assert bool(result.universal_rule_violation[0, 1, 1])
    assert not bool(result.universal_rule_violation[1, 1, 1])
    assert bool(result.universal_rule_violation[0, 3, 1])
    assert not bool(result.universal_rule_violation[1, 3, 1])
    assert not bool(result.universal_rule_violation[0, 0, 1])


@pytest.mark.parametrize(
    "mutation",
    (
        "unsafe",
        "incomplete",
        "invalid_base",
        "invalid_ir",
        "high_bit",
        "invalid_padding",
        "nonprefix",
        "illegal_scalar",
        "orphan_ordinary_source",
        "root_capacity",
        "reverse_source",
    ),
)
def test_malformed_or_uncertified_fragments_are_rejected(mutation: str) -> None:
    """Reject each reviewed certificate, descriptor, capacity, and Source fault."""

    value = _empty_value()
    valid = np.zeros((72, 42), bool)
    masks = np.zeros((72, 42, 4), np.uint32)
    if mutation == "unsafe":
        value = value._replace(accepted_safe=jnp.asarray(False))
    elif mutation == "incomplete":
        value = value._replace(accepted_complete=jnp.asarray(False))
    elif mutation == "invalid_base":
        value = value._replace(shared_base_valid=jnp.asarray(False))
    elif mutation == "invalid_ir":
        value = value._replace(primitive_ir_valid=jnp.asarray(False))
    elif mutation == "high_bit":
        valid[0, 0], masks[0, 0] = True, np.uint32(1 << 25)
    elif mutation == "invalid_padding":
        masks[0, 0] = np.uint32(1)
    elif mutation == "nonprefix":
        valid[0, 3], masks[0, 3] = True, np.uint32(1)
    elif mutation == "illegal_scalar":
        value = value._replace(scalar_violation=value.scalar_violation.at[0, 2].set(True))
    elif mutation == "orphan_ordinary_source":
        valid[0, 41], masks[0, 41] = True, np.uint32(1)
    elif mutation == "root_capacity":
        value = value._replace(root_capacity_fit=value.root_capacity_fit.at[0].set(False))
    elif mutation == "reverse_source":
        value = value._replace(source_by_transition=value.source_by_transition.at[0].set(0))
    value = value._replace(
        descriptor_valid=jnp.asarray(valid), descriptor_axis_masks=jnp.asarray(masks)
    )
    result = factorized.evaluate_factorized_history(value)
    jax.block_until_ready(result)
    assert not bool(result.valid_input)


def test_vmap_two_heterogeneous_histories_matches_individual_results() -> None:
    """Preserve exact outputs under a leading simultaneous-game axis."""

    first = _empty_value(root_count=1)
    second = _empty_value(root_count=3)
    scalar = second.scalar_violation.at[1, 8].set(True)
    second = second._replace(scalar_violation=scalar)
    batch = jax.tree.map(lambda left, right: jnp.stack((left, right)), first, second)
    actual = jax.jit(jax.vmap(factorized.evaluate_factorized_history))(batch)
    expected = (factorized.evaluate_factorized_history(first), factorized.evaluate_factorized_history(second))
    jax.block_until_ready((actual, expected))
    for index in range(2):
        assert jax.tree_util.tree_all(
            jax.tree.map(lambda x, y: jnp.array_equal(x[index], y), actual, expected[index])
        )


@pytest.mark.parametrize("boundary_count", (3, 18, 51))
def test_captured_seed0_plan_matches_direct_dense_row_oracle(boundary_count: int) -> None:
    """Compare every root and classifier on the required protected-plan captures."""

    capture = _load("capture")
    case = capture.capture_case(boundary_count)
    assert case.accepted_safe and case.accepted_complete
    assert bool(case.value.shared_base_valid)
    if boundary_count == 51:
        sourced = np.flatnonzero(
            np.asarray(case.plan.action_licenses.valid)
            & (np.asarray(case.plan.action_licenses.source_id) >= 0)
        )
        assert sourced.size == 1
        source = int(case.plan.action_licenses.source_id[sourced[0]])
        case = replace(
            case,
            value=case.value._replace(
                disabled_by_cut=case.value.disabled_by_cut.at[1, source].set(True)
            ),
        )
    expected = capture.dense_oracle(case)
    device_value = adapter._build_test_only_factorized_history_jit(
        case.boundary,
        case.compilation,
        case.request,
        case.value.disabled_by_cut,
    )
    actual = factorized.evaluate_factorized_history_bucketed(device_value)
    jax.block_until_ready((device_value, actual))
    assert jax.tree_util.tree_all(
        jax.tree.map(jnp.array_equal, device_value, case.value)
    )
    assert bool(actual.valid_input) == expected["valid_input"]
    assert bool(actual.within_capacity) == expected["within_capacity"]
    np.testing.assert_array_equal(actual.satisfiable, expected["satisfiable"])
    np.testing.assert_array_equal(
        actual.universal_rule_violation, expected["universal_rule_violation"]
    )
    np.testing.assert_array_equal(
        actual.universal_final_violation, expected["universal_final_violation"]
    )


def test_atomic_surface_derives_context_and_compiler_fit_internally() -> None:
    """Expose no caller-supplied base relation or completion Boolean."""

    parameters = inspect.signature(
        adapter._build_test_only_factorized_history
    ).parameters
    assert tuple(parameters) == (
        "boundary",
        "compilation",
        "request",
        "disabled_by_cut",
    )
    case = _load("capture").capture_case(3)
    changed_context = case.context._replace(
        base_words=case.context.base_words.at[0].set(
            case.context.base_words[0] ^ jnp.uint32(1)
        )
    )
    internal = adapter._build_factorized_history(
        case.history,
        changed_context,
        case.value.played_stable_card,
        jnp.asarray(case.accepted_complete),
        jnp.asarray(False),
        case.value.disabled_by_cut,
    )
    jax.block_until_ready(internal)
    assert not bool(internal.primitive_ir_valid)


def test_atomic_surface_rejects_request_coordinate_mismatch() -> None:
    """Reject a request whose observer does not own the prepared boundary."""

    case = _load("capture").capture_case(3)
    mismatch = case.request.replace(
        perspective_player=(case.request.perspective_player + 1) % 5
    )
    value = adapter._build_test_only_factorized_history_jit(
        case.boundary,
        case.compilation,
        mismatch,
        case.value.disabled_by_cut,
    )
    jax.block_until_ready(value)
    assert not bool(value.primitive_ir_valid)


def test_coordinate_certificate_rejects_source_graph_boundary_mismatch() -> None:
    """Reject a graph built through a different chronological boundary."""

    case = _load("capture").capture_case(18)
    changed_graph = case.history.source_graph.replace(
        built_through_boundary=case.request.target_boundary - 1
    )
    changed_history = case.history.replace(source_graph=changed_graph)
    valid = adapter._coordinate_certificate(
        case.boundary,
        case.compilation,
        case.request,
        changed_history,
        case.context,
    )
    jax.block_until_ready(valid)
    assert not bool(valid)


@pytest.mark.parametrize(
    "meaning,slot",
    (
        (int(adapter.FocusedMeaning.PLAY), 1),
        (int(adapter.FocusedMeaning.TWO_SAVE), 2),
    ),
)
def test_guarded_focused_families_require_exact_writer_pair(
    meaning: int, slot: int
) -> None:
    """Map guarded families and reject a re-compacted missing negative row."""

    case = _load("capture").capture_case(3)
    history, pair_start = _with_guarded_package(case, meaning)
    value = adapter._build_factorized_history(
        history,
        case.context,
        case.value.played_stable_card,
        jnp.asarray(True),
        jnp.asarray(True),
        case.value.disabled_by_cut,
    )
    jax.block_until_ready(value)
    assert bool(value.primitive_ir_valid)
    assert bool(value.descriptor_valid[2, slot])
    licenses = history.plan.action_licenses
    missing = licenses.replace(
        count=licenses.count - 1,
        valid=licenses.valid.at[pair_start + 1].set(False),
    )
    malformed = history.replace(
        plan=history.plan.replace(action_licenses=missing)
    )
    rejected = adapter._build_factorized_history(
        malformed,
        case.context,
        case.value.played_stable_card,
        jnp.asarray(True),
        jnp.asarray(True),
        case.value.disabled_by_cut,
    )
    jax.block_until_ready(rejected)
    assert not bool(rejected.primitive_ir_valid)


def test_guarded_pair_certificate_rejects_duplicate_and_wrong_owner() -> None:
    """Reject one-extra Follow and one mismatched clue-action owner independently."""

    case = _load("capture").capture_case(3)
    history, pair_start = _with_guarded_package(
        case, int(adapter.FocusedMeaning.TWO_SAVE)
    )
    plan = history.plan
    licenses, duplicate = _append_clone(plan.action_licenses, pair_start)
    duplicate_plan = plan.replace(action_licenses=licenses)
    duplicate_sets = adapter._set_semantics(duplicate_plan)
    assert not bool(adapter._guarded_pair_certificate(duplicate_plan, duplicate_sets))
    wrong = plan.action_licenses.replace(
        action_id=plan.action_licenses.action_id.at[pair_start + 1].add(1)
    )
    wrong_plan = plan.replace(action_licenses=wrong)
    wrong_sets = adapter._set_semantics(wrong_plan)
    assert not bool(adapter._guarded_pair_certificate(wrong_plan, wrong_sets))
    assert duplicate > pair_start


def test_guarded_pair_certificate_allows_save_principle_set_follow() -> None:
    """Ignore the authentic positive Save-Principle reuse of a guarded set."""

    case = _load("capture").capture_case(3)
    history, pair_start = _with_guarded_package(
        case, int(adapter.FocusedMeaning.TWO_SAVE)
    )
    plan = history.plan
    licenses, extra = _append_clone(plan.action_licenses, pair_start)
    licenses = licenses.replace(
        classifier_id=licenses.classifier_id.at[extra].set(
            int(adapter.Classifier.SAVE_PRINCIPLE)
        ),
        kind=licenses.kind.at[extra].set(int(adapter.LicenseKind.FOLLOW)),
        positive=licenses.positive.at[extra].set(True),
    )
    extended = plan.replace(action_licenses=licenses)
    sets = adapter._set_semantics(extended)
    assert bool(adapter._guarded_pair_certificate(extended, sets))


def test_ordered_source_certificate_preserves_equal_duplicates_and_order() -> None:
    """Keep duplicate positions but reject a permutation of distinct payloads."""

    case = _load("capture").capture_case(51)
    equal_plan, _, _ = _with_duplicated_source_package(case, distinct=False)
    roots = case.history.historical_roots
    assert bool(
        adapter._source_license_certificate(
            equal_plan,
            roots,
            case.value.played_stable_card,
            case.value.root_is_play,
        )
    )
    distinct_plan, first, second = _with_duplicated_source_package(
        case, distinct=True
    )
    assert bool(
        adapter._source_license_certificate(
            distinct_plan,
            roots,
            case.value.played_stable_card,
            case.value.root_is_play,
        )
    )
    masks = distinct_plan.action_licenses.physical_identity_masks
    swapped = masks.at[first, 0].set(masks[second, 0]).at[second, 0].set(masks[first, 0])
    reordered = distinct_plan.replace(
        action_licenses=distinct_plan.action_licenses.replace(
            physical_identity_masks=swapped
        )
    )
    assert not bool(
        adapter._source_license_certificate(
            reordered,
            roots,
            case.value.played_stable_card,
            case.value.root_is_play,
        )
    )


def test_ordered_source_certificate_rejects_missing_and_zero_eligible_rows() -> None:
    """Reject one missing response and one sourced row at a nonplay root."""

    case = _load("capture").capture_case(51)
    plan = case.plan
    source_row = int(
        np.flatnonzero(
            np.asarray(plan.action_licenses.valid)
            & (np.asarray(plan.action_licenses.source_id) >= 0)
        )[0]
    )
    missing = plan.action_licenses.replace(
        valid=plan.action_licenses.valid.at[source_row].set(False)
    )
    missing_plan = plan.replace(action_licenses=missing)
    assert not bool(
        adapter._source_license_certificate(
            missing_plan,
            case.history.historical_roots,
            case.value.played_stable_card,
            case.value.root_is_play,
        )
    )
    nonplay = int(np.flatnonzero(~np.asarray(case.value.root_is_play) & np.asarray(case.value.root_evaluable))[0])
    licenses, extra = _append_clone(plan.action_licenses, source_row)
    licenses = licenses.replace(
        root_boundary=licenses.root_boundary.at[extra].set(nonplay),
        action_id=licenses.action_id.at[extra].set(
            case.history.historical_roots.action_id[nonplay]
        ),
    )
    extra_plan = plan.replace(action_licenses=licenses)
    assert not bool(
        adapter._source_license_certificate(
            extra_plan,
            case.history.historical_roots,
            case.value.played_stable_card,
            case.value.root_is_play,
        )
    )


def test_mcvp_enabled_atomic_adapter_matches_dense_row_oracle() -> None:
    """Exercise reachable enabled MCVP Follow/Violation emission."""

    capture = _load("capture")
    case = capture.capture_case(18, mcvp_enabled=True)
    expected = capture.dense_oracle(case)
    value = adapter._build_test_only_factorized_history_jit(
        case.boundary,
        case.compilation,
        case.request,
        case.value.disabled_by_cut,
    )
    actual = factorized.evaluate_factorized_history_bucketed(value)
    jax.block_until_ready((value, actual))
    assert bool(jnp.any(value.scalar_violation[:, int(adapter.Classifier.MCVP)]))
    assert bool(actual.valid_input) == expected["valid_input"]
    np.testing.assert_array_equal(
        actual.universal_rule_violation, expected["universal_rule_violation"]
    )
    np.testing.assert_array_equal(
        actual.universal_final_violation, expected["universal_final_violation"]
    )


@pytest.mark.parametrize("row_count,expected", ((180, True), (181, True), (182, False)))
def test_root_selected_row_capacity_boundary(row_count: int, expected: bool) -> None:
    """Check the exact protected 181-row compaction boundary."""

    case = _load("capture").capture_case(3)
    licenses = case.plan.action_licenses
    axis = jnp.arange(licenses.valid.size)
    root = 0
    licenses = licenses.replace(
        valid=axis < row_count,
        root_boundary=licenses.root_boundary.at[:row_count].set(root),
        action_id=licenses.action_id.at[:row_count].set(
            case.history.historical_roots.action_id[root]
        ),
        physical_predicate_count=(
            licenses.physical_predicate_count.at[:row_count].set(0)
        ),
    )
    plan = case.plan.replace(action_licenses=licenses)
    fit, _ = adapter._root_fit_and_frames(plan, case.history.historical_roots)
    assert bool(fit[root]) is expected


def test_compile_once_queries_two_cuts_without_repacking() -> None:
    """Keep dynamic Source cuts outside the expensive primitive compilation."""

    value = _empty_value(root_count=3, cut_count=2)
    compiled = factorized.compile_factorized_history_jit(value)
    stage0 = factorized.query_compiled_history_jit(
        compiled, value.disabled_by_cut[:1]
    )
    stage1 = factorized.query_compiled_history_jit(
        compiled, value.disabled_by_cut[1:]
    )
    combined = factorized.evaluate_factorized_history(value)
    jax.block_until_ready((stage0, stage1, combined))
    np.testing.assert_array_equal(
        jnp.concatenate(
            (stage0.universal_rule_violation, stage1.universal_rule_violation)
        ),
        combined.universal_rule_violation,
    )
    np.testing.assert_array_equal(
        jnp.concatenate(
            (stage0.universal_final_violation, stage1.universal_final_violation)
        ),
        combined.universal_final_violation,
    )


def test_b51_device_adapter_rejects_changed_source_payload() -> None:
    """Reject a Source license whose physical mask no longer matches its output."""

    capture = _load("capture")
    case = capture.capture_case(51)
    licenses = case.plan.action_licenses
    row = jnp.min(
        jnp.where(licenses.valid & (licenses.source_id >= 0), jnp.arange(licenses.valid.size), licenses.valid.size)
    )
    changed = licenses.replace(
        physical_identity_masks=licenses.physical_identity_masks.at[row, 0].set(
            licenses.physical_identity_masks[row, 0] ^ jnp.uint32(1)
        )
    )
    malformed = case.history.replace(plan=case.plan.replace(action_licenses=changed))
    value = adapter._build_factorized_history(
        malformed,
        case.context,
        case.value.played_stable_card,
        jnp.asarray(case.accepted_complete),
        jnp.asarray(True),
        case.value.disabled_by_cut,
    )
    jax.block_until_ready(value)
    assert not bool(value.primitive_ir_valid)


def _dense_mistaken_oracle(case, capture):
    """Apply protected fixed-point transfer to independent dense-row queries."""

    empty = jnp.zeros_like(case.plan.sources.valid)

    def query(cut):
        value = case.value._replace(disabled_by_cut=cut[None, :])
        return capture.dense_oracle(replace(case, value=value))

    stage0 = query(empty)
    fit0 = stage0["valid_input"] and stage0["within_capacity"]
    proven0 = adapter._proven_historical_roots(
        case.request,
        case.history,
        jnp.asarray(stage0["satisfiable"]),
        jnp.asarray(stage0["universal_final_violation"][0]),
        jnp.asarray(fit0),
    )
    disabled1 = adapter._disable_proven_sources(
        case.history, proven0, empty
    )
    final = query(disabled1) if fit0 and bool(jnp.any(disabled1)) else stage0
    final_fit = final["valid_input"] and final["within_capacity"]
    proven = adapter._proven_historical_roots(
        case.request,
        case.history,
        jnp.asarray(final["satisfiable"]),
        jnp.asarray(final["universal_final_violation"][0]),
        jnp.asarray(final_fit),
    )
    disabled_final = adapter._disable_proven_sources(
        case.history, proven, disabled1
    )
    stable = fit0 and final_fit and bool(jnp.array_equal(disabled_final, disabled1))
    mistaken = adapter._mistaken_actions_from_proofs(
        case.history,
        proven & stable,
        jnp.asarray(final["universal_rule_violation"][0]),
    )
    return adapter.FactorizedMistakenResult(
        adapter.MistakenActionResolution(mistaken, disabled1),
        jnp.asarray(stage0["within_capacity"] and final["within_capacity"]),
        jnp.asarray(stable),
        jnp.asarray(2 if fit0 and bool(jnp.any(disabled1)) else 1, dtype=jnp.int32),
    )


def test_b51_two_stage_device_resolution_matches_dense_oracle() -> None:
    """Derive the dynamic cut on device and reuse the compiled five families."""

    capture = _load("capture")
    case = capture.capture_case(51)
    expected = _dense_mistaken_oracle(case, capture)
    actual = adapter._resolve_test_only_atomic_bucketed_jit(
        case.boundary,
        case.compilation,
        case.request,
    )
    jax.block_until_ready(actual)
    assert jax.tree_util.tree_all(
        jax.tree.map(jnp.array_equal, actual, expected)
    )
