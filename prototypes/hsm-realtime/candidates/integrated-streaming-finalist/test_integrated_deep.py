"""Authority and private-oracle validation for the streaming finalist."""

from __future__ import annotations

import hashlib
import importlib.util
from pathlib import Path
import sys
from typing import NamedTuple

import jax
import jax.numpy as jnp
import pytest

from obl.obl_train.conventions.h_group.solver.plan_compilation import (
    knowledge_frame_id,
)
from obl.obl_train.conventions.h_group.solver.vocabulary import (
    KnowledgeFrameKind,
)


_HERE = Path(__file__).resolve().parent
_FIXTURE_PATH = _HERE / "validation_fixtures.py"
_EXPECTED_FIXTURE_HASH = "d5753b82c69cdd46f8f07cf3f248f6dfb1a9d98cfbbbc979962fda916c437843"
_HISTORY_FIELDS = (
    "plan",
    "historical_roots",
    "source_graph",
    "source_by_transition",
    "disabled_sources",
    "within_capacity",
)
_CONTEXT_FIELDS = (
    "valid_input",
    "base_words",
    "identity_domains",
    "card_valid",
    "frontier_valid",
    "frontier_cards",
    "satisfiable",
    "frame_id",
)
_PASS_FIELDS = (
    "satisfiable",
    "universal_final_violation",
    "universal_rule_violation",
    "within_capacity",
    "valid_input",
)
_COMPILED_METADATA = (
    "base_words",
    "scalar_violation",
    "source_by_transition",
    "source_valid",
    "source_literal",
    "source_transition",
    "source_available",
    "source_focus_card",
    "root_evaluable",
    "root_is_play",
    "root_boundary",
    "played_stable_card",
    "within_capacity",
    "valid_input",
)
_STATE_GLOBAL_FIELDS = (
    "schema_version",
    "specialization_version",
    "num_players",
    "hand_size",
    "root_count",
    "generation_id",
    "observed_boundary",
    "card_birth_boundary",
    "repair_valid",
    "repair_allowed",
    "repair_excluded",
)
_STATE_OBSERVER_FIELDS = (
    "cached_through",
    "requires_full_rebuild",
    "row_valid",
    "candidate_masks",
    "candidate_masks_mirror",
    "input_identity_domains",
    "input_hand_card_ids",
    "input_hand_valid",
    "input_card_valid",
    "row_input_valid",
    "row_frontier_within_eight",
    "row_frontier_count",
)


def _load_fixture():
    """Load only the hash-bound authority fixture beside this test."""

    actual = hashlib.sha256(_FIXTURE_PATH.read_bytes()).hexdigest()
    if actual != _EXPECTED_FIXTURE_HASH:
        raise ImportError(
            f"authority fixture drift: expected {_EXPECTED_FIXTURE_HASH}, got {actual}"
        )
    name = "integrated_streaming_finalist_validation_fixtures"
    existing = sys.modules.get(name)
    if existing is not None:
        if Path(getattr(existing, "__file__", "")).resolve() != _FIXTURE_PATH:
            raise ImportError("authority fixture module name was substituted")
        return existing
    spec = importlib.util.spec_from_file_location(name, _FIXTURE_PATH)
    if spec is None or spec.loader is None:
        raise ImportError("cannot load authority fixture")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


fixtures = _load_fixture()
integrated = fixtures.integrated
adapter = integrated.historical_adapter
factorized = integrated.factorized
streaming = integrated.historical_streaming


class _AcceptedEvidence(NamedTuple):
    """Small exact evidence for activation normalization and direct context."""

    coordinate_valid: jax.Array
    chronology_valid: jax.Array
    chronology_equal: jax.Array
    observer_state_equal: jax.Array
    history_equal: jax.Array
    context_equal: jax.Array
    raw_history_fit: jax.Array
    normalized_fit: jax.Array
    atomic_fit: jax.Array
    root_count: jax.Array
    retained_state: object


class _DeepEvidence(NamedTuple):
    """Exact current-context and two-stage historical oracle evidence."""

    coordinate_valid: jax.Array
    chronology_valid: jax.Array
    chronology_equal: jax.Array
    observer_state_equal: jax.Array
    history_equal: jax.Array
    context_equal: jax.Array
    atomic_fit: jax.Array
    coordinate_certificate: jax.Array
    root_count: jax.Array
    factor_within_capacity: jax.Array
    factor_valid: jax.Array
    compiled_metadata_equal: jax.Array
    derived_relations_equal: jax.Array
    first_pass: object
    first_pass_equal: jax.Array
    first_proven: jax.Array
    first_disabled: jax.Array
    first_finalize_equal: jax.Array
    final_pass: object
    final_pass_equal: jax.Array
    final_proven: jax.Array
    final_disabled: jax.Array
    final_finalize_equal: jax.Array
    third_pass_equal: jax.Array
    third_disabled: jax.Array
    third_stable: jax.Array
    mistaken_equal: jax.Array
    mistaken: object
    retained_state: object


def _equal_fields(left, right, names) -> jax.Array:
    """Compare every named record field without transferring large payloads."""

    return jnp.stack(
        tuple(_tree_equal(getattr(left, name), getattr(right, name)) for name in names)
    )


def _tree_equal(left, right) -> jax.Array:
    """Compare every pytree leaf exactly inside the compiled test executable."""

    left_leaves = jax.tree.leaves(left)
    right_leaves = jax.tree.leaves(right)
    if len(left_leaves) != len(right_leaves):
        return jnp.asarray(False, dtype=jnp.bool_)
    if not left_leaves:
        return jnp.asarray(True, dtype=jnp.bool_)
    return jnp.all(
        jnp.stack(
            tuple(
                jnp.array_equal(actual, expected)
                for actual, expected in zip(left_leaves, right_leaves)
            )
        )
    )


def _private_inputs(lane, state, mcvp_enabled):
    """Rebuild every private same-coordinate input from the public seam."""

    request, boundary = integrated._request_and_boundary(
        lane, mcvp_enabled=mcvp_enabled
    )
    chronology = integrated.chronology_retained.compile_chronological_knowledge_retained(
        boundary, request, state, integrated._SHAPE
    )
    fresh = integrated.chronology_retained.compile_chronological_knowledge_retained(
        boundary, request, integrated.initialize_state(lane), integrated._SHAPE
    )
    normalized = adapter.accepted_history.interpret_accepted_actions_with_fit(
        boundary, chronology.compilation, request
    )
    atomic = integrated._atomic_inputs(boundary, request, chronology)
    frame_id = knowledge_frame_id(
        request.target_boundary,
        request.perspective_player,
        boundary.replay.num_players,
        KnowledgeFrameKind.ONTIC,
    )
    generic_context = adapter.selected_classifier.build_dense_physical_context(
        normalized.history.plan, frame_id
    )
    return request, boundary, chronology, fresh, normalized, atomic, generic_context


def _observer_state_equal(actual, expected, observer) -> jax.Array:
    """Compare global evidence and every cache field owned by this observer."""

    global_equal = _equal_fields(actual, expected, _STATE_GLOBAL_FIELDS)
    observer_equal = jnp.stack(
        tuple(
            jnp.array_equal(
                getattr(actual, name)[observer], getattr(expected, name)[observer]
            )
            for name in _STATE_OBSERVER_FIELDS
        )
    )
    return jnp.all(global_equal) & jnp.all(observer_equal)


def _coordinate_evidence(request, boundary, state, expected_boundary):
    """Fail closed on selected boundary, topology, capacity, and state cursor."""

    target = request.target_boundary.astype(jnp.int32)
    safe_target = jnp.clip(target, 0, boundary.replay.current_player.size - 1)
    return (
        (target == expected_boundary)
        & (request.evidence_boundary == target)
        & (boundary.replay.target_boundary == target)
        & (boundary.replay.evidence_boundary == request.evidence_boundary)
        & (boundary.replay.num_players == 5)
        & (boundary.replay.hand_size == 4)
        & (request.perspective_player == boundary.replay.current_player[safe_target])
        & (request.action_count == 49)
        & (request.noop_action_id == 48)
        & (state.num_players == 5)
        & (state.hand_size == 4)
        & (state.root_count == factorized.ROOT_CAPACITY + 1)
        & (state.generation_id == boundary.replay.generation_id)
        & (state.observed_boundary == expected_boundary - 1)
    )


def _accepted_evidence(lane, state, mcvp_enabled, expected_boundary):
    """Trace the B3 normalization edge without historical pair compilation."""

    request, boundary, chronology, fresh, normalized, atomic, generic = _private_inputs(
        lane, state, mcvp_enabled
    )
    return _AcceptedEvidence(
        _coordinate_evidence(request, boundary, state, expected_boundary),
        chronology.validity.exact_output & chronology.validity.protocol_valid,
        _tree_equal(chronology.compilation, fresh.compilation),
        _observer_state_equal(
            chronology.state, fresh.state, request.perspective_player
        ),
        _equal_fields(atomic.history, normalized.history, _HISTORY_FIELDS),
        _equal_fields(atomic.context, generic, _CONTEXT_FIELDS),
        normalized.history.within_capacity,
        normalized.accepted_complete_fit,
        atomic.accepted_complete,
        jnp.sum(atomic.history.historical_roots.valid, dtype=jnp.int32),
        chronology.state,
    )


def _compile_deep_oracles(value):
    """Compile the reviewed streaming and independent five-family oracles."""

    actual = streaming.compile_streaming_history(value)
    expected = factorized.compile_factorized_history_bucketed(value)
    metadata = _equal_fields(actual, expected, _COMPILED_METADATA)
    families = expected.family_words
    relations = jnp.stack(
        (
            jnp.array_equal(
                actual.effective_focus_words,
                families[:, 0] & ~(families[:, 1] | families[:, 2]),
            ),
            jnp.array_equal(actual.good_touch_words, families[:, 3]),
            jnp.array_equal(
                actual.source_words_by_transition, families[:, 2] | families[:, 4]
            ),
        )
    )
    return actual, expected, metadata, relations


def _pass_pair(
    actual_compiled, expected_compiled, actual_disabled, expected_disabled
):
    """Query one exact disabled cut through both independent representations."""

    actual = streaming.query_derived_history(
        actual_compiled, actual_disabled[None, :]
    )
    expected = factorized.query_compiled_history(
        expected_compiled, expected_disabled[None, :]
    )
    return actual, expected, _equal_fields(actual, expected, _PASS_FIELDS)


def _deep_evidence(lane, state, mcvp_enabled, expected_boundary):
    """Trace direct context and all Source/Mistaken stages at one boundary."""

    request, boundary, chronology, fresh, normalized, atomic, generic = _private_inputs(
        lane, state, mcvp_enabled
    )
    empty = jnp.zeros((factorized.SOURCE_CAPACITY,), dtype=jnp.bool_)
    value = adapter._factorized_from_atomic_inputs(atomic, empty[None, :])
    actual_compiled, expected_compiled, metadata, relations = _compile_deep_oracles(
        value
    )
    first = streaming.stage0_pass(actual_compiled)
    expected_first = factorized.query_compiled_history(
        expected_compiled, empty[None, :]
    )
    first_proven, disabled1, fit0 = streaming._finalize(
        request, atomic.history, first, empty
    )
    expected_proven1, expected_disabled1, expected_fit0 = adapter._finalize(
        request, atomic.history, expected_first, empty
    )
    final, expected_final, final_equal = _pass_pair(
        actual_compiled, expected_compiled, disabled1, expected_disabled1
    )
    final_proven, disabled_final, final_fit = streaming._finalize(
        request, atomic.history, final, disabled1
    )
    expected_proven_final, expected_disabled_final, expected_final_fit = (
        adapter._finalize(request, atomic.history, expected_final, expected_disabled1)
    )
    third, expected_third, third_equal = _pass_pair(
        actual_compiled,
        expected_compiled,
        disabled_final,
        expected_disabled_final,
    )
    _, third_disabled, third_fit = streaming._finalize(
        request, atomic.history, third, disabled_final
    )
    mistaken = integrated._resolve_mistaken_streaming(request, atomic)
    expected_mistaken = adapter._resolve_prepared_bucketed(
        request, atomic.history, value
    )
    factor_within, factor_valid = factorized.factorized_history_status(value)
    return _DeepEvidence(
        _coordinate_evidence(request, boundary, state, expected_boundary),
        chronology.validity.exact_output & chronology.validity.protocol_valid,
        _tree_equal(chronology.compilation, fresh.compilation),
        _observer_state_equal(
            chronology.state, fresh.state, request.perspective_player
        ),
        _equal_fields(atomic.history, normalized.history, _HISTORY_FIELDS),
        _equal_fields(atomic.context, generic, _CONTEXT_FIELDS),
        atomic.accepted_complete,
        atomic.coordinate_valid,
        jnp.sum(atomic.history.historical_roots.valid, dtype=jnp.int32),
        factor_within,
        factor_valid,
        metadata,
        relations,
        first,
        _equal_fields(first, expected_first, _PASS_FIELDS),
        first_proven,
        disabled1,
        jnp.stack(
            (
                jnp.array_equal(first_proven, expected_proven1),
                jnp.array_equal(disabled1, expected_disabled1),
                fit0 == expected_fit0,
            )
        ),
        final,
        final_equal,
        final_proven,
        disabled_final,
        jnp.stack(
            (
                jnp.array_equal(final_proven, expected_proven_final),
                jnp.array_equal(disabled_final, expected_disabled_final),
                final_fit == expected_final_fit,
            )
        ),
        third_equal & _equal_fields(third, expected_third, _PASS_FIELDS),
        third_disabled,
        third_fit
        & jnp.array_equal(third_disabled, disabled_final)
        & jnp.all(_equal_fields(third, final, _PASS_FIELDS)),
        _tree_equal(mistaken, expected_mistaken),
        mistaken,
        chronology.state,
    )


_accepted_evidence_jit = jax.jit(
    _accepted_evidence, static_argnums=(2, 3)
)
_deep_evidence_jit = jax.jit(_deep_evidence, static_argnums=(2, 3))


def _sync(value):
    """Synchronize every nested leaf before host assertions."""

    jax.block_until_ready(value)
    return value


def _assert_vector(names, values) -> None:
    """Name the exact field that differs instead of accepting aggregate parity."""

    assert len(names) == int(values.size)
    for index, name in enumerate(names):
        assert bool(values[index]), name


def _assert_selected(result) -> None:
    """Require every exact semantic stage and final state adoption gate."""

    for field in (
        "valid_input",
        "action_valid",
        "protocol_valid",
        "chronology_exact",
        "direct_context_valid",
        "accepted_complete",
        "historical_valid",
        "historical_complete",
        "current_complete",
        "compact_complete",
        "plan_complete",
    ):
        assert bool(getattr(result, field)), field


def _assert_tree_equal(actual, expected) -> None:
    """Compare every retained-state field after synchronized public adoption."""

    actual_leaves = jax.tree.leaves(actual)
    expected_leaves = jax.tree.leaves(expected)
    assert len(actual_leaves) == len(expected_leaves)
    for index, (actual_leaf, expected_leaf) in enumerate(
        zip(actual_leaves, expected_leaves)
    ):
        assert bool(jnp.array_equal(actual_leaf, expected_leaf)), index


@pytest.mark.parametrize("mcvp_enabled", (False, True), ids=("off", "on"))
def test_b3_activation_normalized_fit_matches_components(mcvp_enabled: bool) -> None:
    """Accept B3 although the inactive Play-as-clue raw aggregate fit is false."""

    coordinate = fixtures.build_coordinate(
        "preset", 0, 3, mcvp_enabled=mcvp_enabled
    )
    evidence = _sync(
        _accepted_evidence_jit(
            coordinate.lane,
            coordinate.incoming_state,
            mcvp_enabled,
            3,
        )
    )
    selected = _sync(
        integrated.evaluate_selected_action_jit(
            coordinate.lane,
            coordinate.selected_action,
            coordinate.incoming_state,
            mcvp_enabled=mcvp_enabled,
        )
    )
    assert tuple(map(int, coordinate.accepted_prefix)) == (28, 6, 9)
    assert len(coordinate.transition_certificates) == 3
    assert bool(coordinate.raw_legal_mask[int(coordinate.selected_action)])
    assert bool(evidence.coordinate_valid)
    assert bool(evidence.chronology_valid)
    assert bool(evidence.chronology_equal)
    assert bool(evidence.observer_state_equal)
    _assert_vector(_HISTORY_FIELDS, evidence.history_equal)
    _assert_vector(_CONTEXT_FIELDS, evidence.context_equal)
    assert not bool(evidence.raw_history_fit)
    assert bool(evidence.normalized_fit)
    assert bool(evidence.atomic_fit)
    assert int(evidence.root_count) == 3
    _assert_selected(selected)
    _assert_tree_equal(selected.state, evidence.retained_state)


@pytest.mark.parametrize("mcvp_enabled", (False, True), ids=("off", "on"))
def test_b51_two_source_passes_match_deep_oracles(mcvp_enabled: bool) -> None:
    """Match first/final Source cuts, per-root proofs, and two-pass stability."""

    coordinate = fixtures.build_coordinate(
        "preset", 0, 51, mcvp_enabled=mcvp_enabled
    )
    evidence = _sync(
        _deep_evidence_jit(
            coordinate.lane,
            coordinate.incoming_state,
            mcvp_enabled,
            51,
        )
    )
    selected = _sync(
        integrated.evaluate_selected_action_jit(
            coordinate.lane,
            coordinate.selected_action,
            coordinate.incoming_state,
            mcvp_enabled=mcvp_enabled,
        )
    )
    _assert_deep_common(evidence, selected, 51)
    assert len(coordinate.transition_certificates) == 51
    assert int(evidence.mistaken.pass_count) == 2
    assert bool(jnp.any(evidence.first_proven))
    assert bool(jnp.any(evidence.first_disabled))
    assert bool(jnp.array_equal(evidence.final_disabled, evidence.first_disabled))
    assert bool(jnp.array_equal(evidence.third_disabled, evidence.final_disabled))
    assert bool(evidence.third_stable)


@pytest.mark.parametrize("mcvp_enabled", (False, True), ids=("off", "on"))
def test_b71_maximum_history_matches_private_oracles(mcvp_enabled: bool) -> None:
    """Match direct current and historical private seams at maximum history."""

    coordinate = fixtures.build_coordinate(
        "max_history", 0, 71, mcvp_enabled=mcvp_enabled
    )
    evidence = _sync(
        _deep_evidence_jit(
            coordinate.lane,
            coordinate.incoming_state,
            mcvp_enabled,
            71,
        )
    )
    selected = _sync(
        integrated.evaluate_selected_action_jit(
            coordinate.lane,
            coordinate.selected_action,
            coordinate.incoming_state,
            mcvp_enabled=mcvp_enabled,
        )
    )
    assert len(coordinate.transition_certificates) == 71
    assert int(coordinate.lane.archive.transition_count) == 71
    assert not bool(coordinate.lane.archive.terminal[71])
    _assert_deep_common(evidence, selected, 71)


def _assert_deep_common(evidence: _DeepEvidence, selected, boundary: int) -> None:
    """Compare every shared context/history/result/state field exactly."""

    assert bool(evidence.coordinate_valid)
    assert bool(evidence.chronology_valid)
    assert bool(evidence.chronology_equal)
    assert bool(evidence.observer_state_equal)
    _assert_vector(_HISTORY_FIELDS, evidence.history_equal)
    _assert_vector(_CONTEXT_FIELDS, evidence.context_equal)
    assert bool(evidence.atomic_fit)
    assert bool(evidence.coordinate_certificate)
    assert int(evidence.root_count) == boundary
    assert bool(evidence.factor_within_capacity)
    assert bool(evidence.factor_valid)
    _assert_vector(_COMPILED_METADATA, evidence.compiled_metadata_equal)
    _assert_vector(
        ("effective_focus", "good_touch", "source_payload"),
        evidence.derived_relations_equal,
    )
    _assert_vector(_PASS_FIELDS, evidence.first_pass_equal)
    _assert_vector(
        ("first_proven", "first_disabled", "first_fit"),
        evidence.first_finalize_equal,
    )
    _assert_vector(_PASS_FIELDS, evidence.final_pass_equal)
    _assert_vector(
        ("final_proven", "final_disabled", "final_fit"),
        evidence.final_finalize_equal,
    )
    _assert_vector(_PASS_FIELDS, evidence.third_pass_equal)
    assert bool(evidence.mistaken_equal)
    _assert_selected(selected)
    _assert_tree_equal(selected.state, evidence.retained_state)
