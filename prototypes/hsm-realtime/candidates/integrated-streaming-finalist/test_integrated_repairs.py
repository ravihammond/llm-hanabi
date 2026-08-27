"""Grounded Repair, reset, rollback, and non-adoption finalist tests."""

from __future__ import annotations

import hashlib
import importlib.util
from pathlib import Path
import sys
from typing import NamedTuple

import jax
import jax.numpy as jnp
import pytest

from obl.obl_train.conventions.h_group.history.interpretation import (
    compile_chronological_knowledge,
)
from obl.obl_train.conventions.h_group.solver.plan_compilation import (
    knowledge_frame_id,
)
from obl.obl_train.conventions.h_group.solver.vocabulary import (
    KnowledgeFrameKind,
)


_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parents[3]
_FIXTURE_PATH = _HERE / "repair_fixtures.py"
_EXPECTED_FIXTURE_HASH = (
    "ac98d37ec951ec90495d711c13edfeeff6cfd83ba015041cfe5afcf2ad8b1ea6"
)
_ORACLE_PATHS = {
    "protected_chronology": _REPO
    / "src/obl/obl_train/conventions/h_group/history/interpretation.py",
    "observer_projection": _REPO
    / "src/obl/obl_train/conventions/h_group/replay/projection.py",
    "prepared_boundary": _REPO
    / "src/obl/obl_train/conventions/h_group/replay/preparation.py",
}
_EXPECTED_ORACLE_HASHES = {
    "protected_chronology": (
        "61d522787f32fe0e4325b7e515c63e0924485ea398f0dab1b033b64e2fc483d4"
    ),
    "observer_projection": (
        "b44d3094dc08de30ffc96fae8dc7dffa7b91a8ff68c48e47f36878cdf379cf06"
    ),
    "prepared_boundary": (
        "d8631b64e4098dcd760a8737990cddb1f3a540a6daacb21b7e163e33d3ff7421"
    ),
}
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
_ROW_FIELDS = (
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
_CLEARED_ROW_FIELDS = (
    ("row_valid", False),
    ("candidate_masks", jnp.uint32(0)),
    ("candidate_masks_mirror", jnp.uint32(0)),
    ("input_identity_domains", jnp.uint32(0)),
    ("input_hand_card_ids", jnp.int8(-1)),
    ("input_hand_valid", False),
    ("input_card_valid", False),
    ("row_input_valid", False),
    ("row_frontier_within_eight", False),
    ("row_frontier_count", jnp.int16(0)),
)
_FINAL_FOLD_FIELDS = (
    "valid_input",
    "satisfiable",
    "universal_rule_violation",
    "final_follow",
    "final_violation",
    "universal_final_violation",
)


def _load_fixture():
    """Load the hash-bound repair helper and reject protected-oracle drift."""

    actual_fixture = hashlib.sha256(_FIXTURE_PATH.read_bytes()).hexdigest()
    mismatches = []
    if actual_fixture != _EXPECTED_FIXTURE_HASH:
        mismatches.append(
            f"fixture: expected {_EXPECTED_FIXTURE_HASH}, got {actual_fixture}"
        )
    for name, path in _ORACLE_PATHS.items():
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        expected = _EXPECTED_ORACLE_HASHES[name]
        if actual != expected:
            mismatches.append(f"{name}: expected {expected}, got {actual}")
    if mismatches:
        raise ImportError("repair test input drift: " + "; ".join(mismatches))
    name = "integrated_streaming_finalist_repair_fixtures"
    spec = importlib.util.spec_from_file_location(name, _FIXTURE_PATH)
    if spec is None or spec.loader is None:
        raise ImportError("cannot load repair fixture")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


fixtures = _load_fixture()
integrated = fixtures.integrated
adapter = integrated.historical_adapter
factorized = integrated.factorized


class _RepairEvidence(NamedTuple):
    """Exact rebuild, component, and state-suffix evidence for one repair."""

    actual_validity: object
    empty_validity: object
    compilation_equal: jax.Array
    direct_valid: jax.Array
    observer_state_equal: jax.Array
    affected_state_equal: jax.Array
    context_equal: jax.Array
    accepted_complete: jax.Array
    factor_within_capacity: jax.Array
    factor_valid: jax.Array
    mistaken_equal: jax.Array
    mistaken: object
    final_fold_equal: jax.Array
    streaming_fold: object
    component_fold: object
    proposed_state: object


class _InvalidRepairEvidence(NamedTuple):
    """One authentic repair proposal followed by a private downstream fault."""

    chronology_validity: object
    proposal_differs: jax.Array
    mutation_changed: jax.Array
    result: object


def _tree_equal(left, right) -> jax.Array:
    """Compare every leaf of two fixed pytrees inside JAX."""

    left_leaves = jax.tree.leaves(left)
    right_leaves = jax.tree.leaves(right)
    if len(left_leaves) != len(right_leaves):
        return jnp.asarray(False, dtype=jnp.bool_)
    return jnp.all(
        jnp.stack(
            tuple(
                jnp.array_equal(actual, expected)
                for actual, expected in zip(left_leaves, right_leaves)
            )
        )
    )


def _field_vector(left, right, fields) -> jax.Array:
    """Return one exact Boolean per named field, including nested records."""

    return jnp.stack(
        tuple(_tree_equal(getattr(left, name), getattr(right, name)) for name in fields)
    )


def _masked_equal(actual, expected, mask) -> jax.Array:
    """Compare only rows selected by a two-dimensional observer/root mask."""

    expanded = mask.reshape(mask.shape + (1,) * (actual.ndim - 2))
    return jnp.all(~expanded | (actual == expected))


def _affected_state_evidence(actual, incoming, empty, boundary, request, q):
    """Check unchanged prefixes, cleared peers, cursors, and repair witnesses."""

    roots = actual.row_valid.shape[1]
    root_axis = jnp.arange(roots, dtype=jnp.int16)
    player_axis = jnp.arange(actual.row_valid.shape[0], dtype=jnp.int8)
    observer = request.perspective_player
    before = jnp.broadcast_to(root_axis[None, :] < q, actual.row_valid.shape)
    other = player_axis != observer
    other_suffix = other[:, None] & (root_axis[None, :] >= q)
    prefix_equal = jnp.stack(
        tuple(
            _masked_equal(getattr(actual, name), getattr(incoming, name), before)
            for name in _ROW_FIELDS
        )
    )
    cleared = jnp.stack(
        tuple(
            _masked_equal(
                getattr(actual, name),
                jnp.full_like(getattr(actual, name), fill),
                other_suffix,
            )
            for name, fill in _CLEARED_ROW_FIELDS
        )
    )
    expected_cached = jnp.minimum(incoming.cached_through, q - jnp.int16(1))
    expected_required = incoming.requires_full_rebuild | (
        incoming.cached_through >= q
    )
    peer_cursors = jnp.all(~other | (actual.cached_through == expected_cached))
    peer_flags = jnp.all(~other | (actual.requires_full_rebuild == expected_required))
    current_equal = jnp.stack(
        tuple(
            jnp.array_equal(
                getattr(actual, name)[observer], getattr(empty, name)[observer]
            )
            for name in _ROW_FIELDS
        )
    )
    global_exact = (
        (actual.cached_through[observer] == request.target_boundary)
        & ~actual.requires_full_rebuild[observer]
        & (actual.observed_boundary == request.target_boundary)
        & jnp.array_equal(
            actual.card_birth_boundary, boundary.replay.card_birth_boundary
        )
        & jnp.array_equal(
            actual.repair_valid,
            boundary.replay.grounded_repair_valid[:roots],
        )
        & jnp.array_equal(
            actual.repair_allowed,
            boundary.replay.grounded_allowed_identity_mask[:roots],
        )
        & jnp.array_equal(
            actual.repair_excluded,
            boundary.replay.grounded_excluded_identity_mask[:roots],
        )
    )
    return (
        jnp.all(prefix_equal)
        & jnp.all(cleared)
        & peer_cursors
        & peer_flags
        & jnp.all(current_equal)
        & global_exact
    )


def _repair_inputs(lane, state, mcvp_enabled):
    """Compile paired, empty-catchup, direct, and protected chronology."""

    request, boundary = integrated._request_and_boundary(
        lane, mcvp_enabled=mcvp_enabled
    )
    retained = integrated.chronology_retained
    actual = retained.compile_chronological_knowledge_retained(
        boundary, request, state, integrated._SHAPE
    )
    empty = retained.compile_chronological_knowledge_retained(
        boundary, request, integrated.initialize_state(lane), integrated._SHAPE
    )
    direct = retained.direct.compile_chronological_knowledge_direct(
        boundary, request, integrated._SHAPE
    )
    protected = compile_chronological_knowledge(
        boundary, request, integrated._SHAPE
    )
    return request, boundary, actual, empty, direct, protected


def _repair_component_evidence(
    boundary, request, chronology, selected_action_id
):
    """Compare context, Mistaken, and final-fold component oracles."""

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
    generic = adapter.selected_classifier.build_dense_physical_context(
        normalized.history.plan, frame_id
    )
    empty_cut = jnp.zeros((1, factorized.SOURCE_CAPACITY), dtype=jnp.bool_)
    value = adapter._factorized_from_atomic_inputs(atomic, empty_cut)
    actual_mistaken = integrated._resolve_mistaken_streaming(request, atomic)
    expected_mistaken = adapter._resolve_prepared_bucketed(
        request, atomic.history, value
    )
    within, valid = factorized.factorized_history_status(value)
    semantics = integrated._PreparedSemanticState(
        chronology,
        atomic.history,
        atomic.context,
        actual_mistaken,
        atomic.accepted_complete,
    )
    current, compact, compact_fit = integrated._compile_current(
        boundary, request, semantics, selected_action_id
    )
    action_valid = (selected_action_id >= 0) & (
        selected_action_id < request.noop_action_id
    )
    plan_complete = integrated._capacity_fit(
        semantics, current, compact_fit, action_valid
    )
    streaming_fold = integrated._classify_current(
        compact, atomic.context, frame_id, selected_action_id, plan_complete
    )
    component_fold = adapter.selected_classifier.classify_dense_action_with_context(
        compact,
        context=atomic.context,
        frame_id=frame_id,
        selected_action_id=selected_action_id,
        capacity_fit=plan_complete,
    )
    return (
        _field_vector(atomic.context, generic, _CONTEXT_FIELDS),
        atomic.accepted_complete,
        within,
        valid,
        _tree_equal(actual_mistaken, expected_mistaken),
        actual_mistaken,
        _field_vector(streaming_fold, component_fold, _FINAL_FOLD_FIELDS),
        streaming_fold,
        component_fold,
    )


def _repair_evidence(lane, action, state, q, mcvp_enabled):
    """Build all exact repair evidence without caller-authored semantic IR."""

    request, boundary, actual, empty, direct, protected = _repair_inputs(
        lane, state, mcvp_enabled
    )
    component = _repair_component_evidence(
        boundary, request, actual, action
    )
    expected_solved = request.target_boundary.astype(jnp.int32) - q + 1
    compilation_equal = jnp.stack(
        (
            _tree_equal(actual.compilation, empty.compilation),
            _tree_equal(actual.compilation, direct.compilation),
            _tree_equal(actual.compilation, protected),
            actual.validity.solved_root_count == expected_solved,
        )
    )
    observer = request.perspective_player
    observer_state_equal = jnp.stack(
        tuple(
            jnp.array_equal(
                getattr(actual.state, name)[observer],
                getattr(empty.state, name)[observer],
            )
            for name in _ROW_FIELDS
        )
    )
    return _RepairEvidence(
        actual.validity,
        empty.validity,
        compilation_equal,
        direct.valid_input & direct.frontier_within_bound,
        observer_state_equal,
        _affected_state_evidence(
            actual.state, state, empty.state, boundary, request, q
        ),
        component[0],
        component[1],
        component[2],
        component[3],
        component[4],
        component[5],
        component[6],
        component[7],
        component[8],
        actual.state,
    )


def _invalid_after_repair(lane, action, state, card_id, mcvp_enabled):
    """Zero one born-card evidence domain after authentic repair chronology."""

    request, boundary = integrated._request_and_boundary(
        lane, mcvp_enabled=mcvp_enabled
    )
    chronology = (
        integrated.chronology_retained.compile_chronological_knowledge_retained(
            boundary, request, state, integrated._SHAPE
        )
    )
    card = card_id.astype(jnp.int32)
    original = boundary.replay.card_identity_mask[card]
    malformed_replay = boundary.replay.replace(
        card_identity_mask=boundary.replay.card_identity_mask.at[card].set(
            jnp.uint32(0)
        )
    )
    malformed_boundary = boundary.replace(replay=malformed_replay)
    result = integrated._evaluate_from_chronology(
        malformed_boundary, request, chronology, action, state
    )
    return _InvalidRepairEvidence(
        chronology.validity,
        ~_tree_equal(chronology.state, state),
        original != 0,
        result,
    )


_repair_evidence_jit = jax.jit(_repair_evidence, static_argnums=(3, 4))
_invalid_after_repair_jit = jax.jit(_invalid_after_repair, static_argnums=(4,))


def _sync(value):
    """Synchronize all nested outputs before host assertions."""

    jax.block_until_ready(value)
    return value


def _assert_tree_equal(actual, expected) -> None:
    """Require exact equality of every retained-state or result leaf."""

    actual_leaves = jax.tree.leaves(actual)
    expected_leaves = jax.tree.leaves(expected)
    assert len(actual_leaves) == len(expected_leaves)
    for index, (actual_leaf, expected_leaf) in enumerate(
        zip(actual_leaves, expected_leaves)
    ):
        assert bool(jnp.array_equal(actual_leaf, expected_leaf)), index


def _assert_neutral_nonadoption(result, incoming) -> None:
    """Require one invalid call to publish no semantics and preserve every leaf."""

    assert not bool(result.valid_input)
    assert not bool(result.follows)
    assert not bool(result.violates)
    _assert_tree_equal(result.state, incoming)


def _assert_selected_stages(result) -> None:
    """Require every public exactness premise on the repaired selected path."""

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


@pytest.mark.parametrize(
    ("role", "q"), tuple(fixtures.REPAIR_CUTS.items()), ids=tuple(fixtures.REPAIR_CUTS)
)
def test_repair_full_rebuild_matches_component_oracles(role: str, q: int) -> None:
    """Match q0/qmid/qlate rebuild, component folds, and exact state."""

    coordinate = fixtures.build_repair_coordinate(role, mcvp_enabled=False)
    evidence = _sync(
        _repair_evidence_jit(
            coordinate.repaired_lane,
            coordinate.ordinary.selected_action,
            coordinate.ordinary.incoming_state,
            q,
            False,
        )
    )
    actual = _sync(
        integrated.evaluate_selected_action_jit(
            coordinate.repaired_lane,
            coordinate.ordinary.selected_action,
            coordinate.ordinary.incoming_state,
            mcvp_enabled=False,
        )
    )
    _assert_selected_stages(actual)
    assert bool(actual.used_full_rebuild)
    assert int(actual.solved_root_count) == 52 - q
    assert bool(evidence.actual_validity.repair_changed)
    assert bool(evidence.actual_validity.used_full_rebuild)
    assert bool(evidence.actual_validity.exact_output)
    assert bool(evidence.actual_validity.protocol_valid)
    assert bool(evidence.empty_validity.exact_output)
    assert bool(evidence.empty_validity.used_full_rebuild)
    assert not bool(evidence.empty_validity.protocol_valid)
    assert bool(jnp.all(evidence.compilation_equal))
    assert bool(evidence.direct_valid)
    assert bool(jnp.all(evidence.observer_state_equal))
    assert bool(evidence.affected_state_equal)
    assert bool(jnp.all(evidence.context_equal))
    assert bool(evidence.accepted_complete)
    assert bool(evidence.factor_within_capacity)
    assert bool(evidence.factor_valid)
    assert bool(evidence.mistaken_equal)
    assert bool(jnp.all(evidence.final_fold_equal))
    assert bool(
        jnp.array_equal(actual.valid_input, evidence.component_fold.valid_input)
    )
    assert bool(jnp.array_equal(actual.follows, evidence.component_fold.final_follow))
    assert bool(
        jnp.array_equal(actual.violates, evidence.component_fold.final_violation)
    )
    assert int(actual.historical_pass_count) == int(evidence.mistaken.pass_count)
    assert int(actual.current_rectangle_count) == int(
        evidence.streaming_fold.rectangle_count
    )
    assert int(actual.current_scan_cost) == int(evidence.streaming_fold.scan_cost)
    assert int(actual.current_backend_id) == int(evidence.streaming_fold.backend_id)
    _assert_tree_equal(actual.state, evidence.proposed_state)


def test_repair_then_downstream_invalid_does_not_adopt() -> None:
    """Discard every repair-state leaf after a replay-evidence domain fault."""

    coordinate = fixtures.build_repair_coordinate("qmid", mcvp_enabled=False)
    evidence = _sync(
        _invalid_after_repair_jit(
            coordinate.repaired_lane,
            coordinate.ordinary.selected_action,
            coordinate.ordinary.incoming_state,
            coordinate.card_id,
            False,
        )
    )
    assert bool(evidence.chronology_validity.repair_changed)
    assert bool(evidence.chronology_validity.used_full_rebuild)
    assert bool(evidence.chronology_validity.exact_output)
    assert bool(evidence.chronology_validity.protocol_valid)
    assert bool(evidence.proposal_differs)
    assert bool(evidence.mutation_changed)
    assert not bool(evidence.result.direct_context_valid)
    _assert_neutral_nonadoption(
        evidence.result, coordinate.ordinary.incoming_state
    )


def test_midgame_empty_state_is_exact_but_protocol_invalid() -> None:
    """Reject an unpaired midgame state even when full chronology is exact."""

    coordinate = fixtures.base.build_coordinate(
        "preset", 0, 18, mcvp_enabled=False
    )
    result = _sync(
        integrated.evaluate_selected_action_jit(
            coordinate.lane,
            coordinate.selected_action,
            coordinate.empty_state,
            mcvp_enabled=False,
        )
    )
    assert bool(result.chronology_exact)
    assert bool(result.used_full_rebuild)
    assert not bool(result.protocol_valid)
    _assert_neutral_nonadoption(result, coordinate.empty_state)


def test_same_generation_rollback_is_protocol_invalid() -> None:
    """Reject future retained state presented to an earlier same-generation lane."""

    late = fixtures.base.build_coordinate("preset", 0, 18, mcvp_enabled=False)
    early = fixtures.base.build_coordinate("preset", 0, 3, mcvp_enabled=False)
    assert int(late.incoming_state.generation_id) == int(
        early.lane.archive.generation_id
    )
    result = _sync(
        integrated.evaluate_selected_action_jit(
            early.lane,
            early.selected_action,
            late.incoming_state,
            mcvp_enabled=False,
        )
    )
    assert bool(result.chronology_exact)
    assert bool(result.used_full_rebuild)
    assert not bool(result.protocol_valid)
    _assert_neutral_nonadoption(result, late.incoming_state)


def test_generation_reset_at_b0_matches_clean_state() -> None:
    """Replace a prior-generation carry only at the next generation's B0."""

    old = fixtures.base.build_coordinate("preset", 0, 3, mcvp_enabled=False)
    new = fixtures.base.build_coordinate("preset", 1, 0, mcvp_enabled=False)
    assert int(old.incoming_state.generation_id) != int(new.lane.archive.generation_id)
    reset = _sync(
        integrated.evaluate_selected_action_jit(
            new.lane,
            new.selected_action,
            old.incoming_state,
            mcvp_enabled=False,
        )
    )
    clean = _sync(
        integrated.evaluate_selected_action_jit(
            new.lane,
            new.selected_action,
            new.empty_state,
            mcvp_enabled=False,
        )
    )
    assert bool(reset.valid_input)
    assert bool(reset.protocol_valid)
    assert int(reset.state.generation_id) == int(new.lane.archive.generation_id)
    _assert_tree_equal(reset, clean)
