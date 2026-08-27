"""Exactness and fail-closed tests for the direct current ONTIC context."""

from __future__ import annotations

import importlib.util
import itertools
import json
from pathlib import Path
import sys

import jax
import jax.numpy as jnp
import numpy as np

from obl.obl_train.conventions.h_group.solver.capacities import (
    selected_runtime_shape,
)
from obl.obl_train.conventions.h_group.solver.plan_compilation import (
    knowledge_frame_id,
)
from obl.obl_train.conventions.h_group.solver.vocabulary import (
    KnowledgeFrameKind,
)


_HERE = Path(__file__).resolve().parent
_CANDIDATES = _HERE.parent
_PROTOTYPE = _CANDIDATES.parent
_MAX_CORPUS = _PROTOTYPE / "validation" / "max-history-corpus" / "corpus.json"
_SHAPE = selected_runtime_shape(5)


def _load(path: Path, name: str):
    """Load one prototype dependency exactly once for this test process."""

    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


direct = _load(_HERE / "direct_current_context.py", "tested_direct_current_context")
integrated = _load(_HERE / "integrated.py", "direct_context_test_integrated")
fixture = _load(
    _CANDIDATES / "integrated-dense-engine" / "trusted_fixture.py",
    "direct_context_test_fixture",
)
accepted_history = _load(
    _CANDIDATES / "integrated-dense-engine" / "accepted_history.py",
    "direct_context_test_accepted_history",
)
selected_classifier = _load(
    _CANDIDATES / "integrated-dense-engine" / "selected_classifier.py",
    "direct_context_test_selected_classifier",
)


def _frame_id(boundary, request):
    """Return the selected current ONTIC dense row ID."""

    return knowledge_frame_id(
        request.target_boundary,
        request.perspective_player,
        boundary.replay.num_players,
        KnowledgeFrameKind.ONTIC,
    )


def _build_both(boundary, request, compilation):
    """Build accepted history and both exact contexts in one executable."""

    accepted = accepted_history.interpret_accepted_actions_with_fit(
        boundary, compilation, request
    )
    frame_id = _frame_id(boundary, request)
    expected = selected_classifier.build_dense_physical_context(
        accepted.history.plan, frame_id
    )
    actual = direct._build_direct_current_ontic_context(
        boundary,
        request,
        compilation,
        accepted.history.plan,
        accepted.accepted_complete_fit,
    )
    return accepted, expected, actual


_build_both_jit = jax.jit(_build_both)
_accepted_jit = jax.jit(
    accepted_history.interpret_accepted_actions_with_fit
)


def _assert_context_equal(expected, actual) -> None:
    """Require every observable dense-context field to agree exactly."""

    assert bool(actual.valid_input)
    names = direct.DensePhysicalContext._fields
    for name, expected_value, actual_value in zip(names, expected, actual):
        assert bool(jnp.array_equal(expected_value, actual_value)), name


def _ordinary_compilation(boundary_count: int):
    """Return one protected literal compilation for a trusted seed-zero prefix."""

    boundary, request, _, compilation, _ = fixture.prepared_history(
        boundary_count, seed=0
    )
    return boundary, request, compilation


def _max_history_actions(seed: int = 0) -> list[int]:
    """Load one authority-validated 72-turn maximum-history action sequence."""

    payload = json.loads(_MAX_CORPUS.read_text())
    for game in payload["games"]:
        if int(game["game_seed"]) == seed:
            return [int(value) for value in game["canonical_action_ids"]]
    raise ValueError(f"maximum-history corpus has no seed {seed}")


def _maximum_compilation(boundary_count: int = 71):
    """Reach B71 through the retained exact chronology protocol."""

    replay, lane = fixture.lane_at_boundary(0, seed=0)
    actions = _max_history_actions(0)
    state = integrated.initialize_state(lane)
    chronology = None
    boundary = None
    request = None
    for index in range(boundary_count + 1):
        request, boundary = integrated._request_and_boundary(
            lane, mcvp_enabled=False
        )
        chronology = integrated.historical.retained.compile_chronological_knowledge_retained_jit(
            boundary, request, state, _SHAPE
        )
        jax.block_until_ready(chronology)
        assert bool(chronology.validity.exact_output)
        state = chronology.state
        if index < boundary_count:
            action = jnp.asarray(actions[index], dtype=jnp.int8)
            lane = replay.advance(lane, selected_action_id=action)
            jax.block_until_ready(lane)
    assert chronology is not None and boundary is not None and request is not None
    return boundary, request, chronology.compilation


def test_captured_b0_b3_b18_b51_contexts_match_protected_path() -> None:
    """Match all dense fields on early, middle, and late trusted captures."""

    for boundary_count in (0, 3, 18, 51):
        boundary, request, compilation = _ordinary_compilation(boundary_count)
        accepted, expected, actual = _build_both_jit(
            boundary, request, compilation
        )
        jax.block_until_ready((accepted, expected, actual))
        assert bool(accepted.accepted_complete_fit)
        _assert_context_equal(expected, actual)


def test_captured_b71_maximum_history_matches_protected_path() -> None:
    """Match every context field at the supported maximum-history boundary."""

    boundary, request, compilation = _maximum_compilation(71)
    accepted, expected, actual = _build_both_jit(boundary, request, compilation)
    jax.block_until_ready((accepted, expected, actual))
    assert int(request.target_boundary) == 71
    assert bool(accepted.accepted_complete_fit)
    _assert_context_equal(expected, actual)


def _case_at_three():
    """Return one accepted B3 plan for negative certificate mutations."""

    boundary, request, compilation = _ordinary_compilation(3)
    accepted = _accepted_jit(boundary, compilation, request)
    jax.block_until_ready(accepted)
    assert bool(accepted.accepted_complete_fit)
    return boundary, request, compilation, accepted


def _evaluate_mutation(boundary, request, compilation, accepted, plan):
    """Run the direct seam with one intentionally malformed accepted plan."""

    result = direct.build_direct_current_ontic_context_jit(
        boundary,
        request,
        compilation,
        plan,
        accepted.accepted_complete_fit,
    )
    jax.block_until_ready(result)
    assert not bool(result.valid_input)
    assert not bool(result.satisfiable)
    assert not bool(jnp.any(result.base_words))


def test_injected_unguarded_current_restriction_fails_closed() -> None:
    """Reject an extra Source-free current-frame restriction row."""

    boundary, request, compilation, accepted = _case_at_three()
    plan = accepted.history.plan
    rows = plan.identity_restrictions
    row = int(rows.count)
    born = np.flatnonzero(np.asarray(boundary.replay.card_birth_boundary) >= 0)
    card = int(born[0])
    frame = _frame_id(boundary, request)
    rows = rows.replace(
        count=rows.count + 1,
        valid=rows.valid.at[row].set(True),
        frame_id=rows.frame_id.at[row].set(frame),
        card_id=rows.card_id.at[row].set(card),
        guard_id=rows.guard_id.at[row].set(-1),
        source_id=rows.source_id.at[row].set(-1),
        allowed_identity_mask=rows.allowed_identity_mask.at[row].set(
            boundary.replay.card_identity_mask[card]
        ),
    )
    _evaluate_mutation(
        boundary, request, compilation, accepted, plan.replace(identity_restrictions=rows)
    )


def test_nonstandard_current_copy_row_fails_closed() -> None:
    """Reject a current Cardinality row with a nonstandard copy maximum."""

    boundary, request, compilation, accepted = _case_at_three()
    plan = accepted.history.plan
    rows = plan.cardinalities
    row = int(request.target_boundary) * 25
    rows = rows.replace(
        maximum_count=rows.maximum_count.at[row].set(
            rows.maximum_count[row] - jnp.uint8(1)
        )
    )
    _evaluate_mutation(
        boundary, request, compilation, accepted, plan.replace(cardinalities=rows)
    )


def test_injected_unguarded_relationship_fails_closed() -> None:
    """Reject a convention relationship not owned by a true-only clue Guard."""

    boundary, request, compilation, accepted = _case_at_three()
    plan = accepted.history.plan
    rows = plan.play_connections
    row = int(rows.count)
    rows = rows.replace(
        count=rows.count + 1,
        valid=rows.valid.at[row].set(True),
        guard_id=rows.guard_id.at[row].set(-1),
        source_id=rows.source_id.at[row].set(-1),
    )
    _evaluate_mutation(
        boundary, request, compilation, accepted, plan.replace(play_connections=rows)
    )


def test_unreferenced_malformed_branch_decision_fails_closed() -> None:
    """Reject a malformed Branch even when no Guard happens to reference it."""

    boundary, request, compilation, accepted = _case_at_three()
    plan = accepted.history.plan
    rows = plan.decisions
    row = int(rows.count)
    rows = rows.replace(
        count=rows.count + 1,
        valid=rows.valid.at[row].set(True),
        kind=rows.kind.at[row].set(int(direct.DecisionKind.BRANCH)),
        domain_size=rows.domain_size.at[row].set(2),
        domain_mask=rows.domain_mask.at[row].set(jnp.uint32(1)),
        source_id=rows.source_id.at[row].set(-1),
    )
    _evaluate_mutation(
        boundary, request, compilation, accepted, plan.replace(decisions=rows)
    )


def _brute_reduced(domains: np.ndarray, born: np.ndarray):
    """Enumerate exact support for one two-identity reduced physical instance."""

    valid_cards = np.flatnonzero(born)
    choices = [
        [identity for identity in range(2) if domains[card] & (1 << identity)]
        for card in valid_cards
    ]
    supported = np.zeros((50,), dtype=np.uint32)
    satisfiable = False
    for assignment in itertools.product(*choices):
        counts = np.bincount(assignment, minlength=2)
        if counts[0] > 3 or counts[1] > 2:
            continue
        satisfiable = True
        for card, identity in zip(valid_cards, assignment):
            supported[card] |= np.uint32(1 << identity)
    return satisfiable, supported


def test_exhaustive_reduced_residual_support_matches_enumeration() -> None:
    """Exhaust all 972 two-identity domains and residual-copy occupancies."""

    cases = []
    expected_satisfiable = []
    expected_supported = []
    for fixed_zero in range(4):
        for fixed_one in range(3):
            for masks in itertools.product((1, 2, 3), repeat=4):
                domains = np.zeros((50,), dtype=np.uint32)
                born = np.zeros((50,), dtype=bool)
                domains[:4] = masks
                born[:4] = True
                cursor = 4
                domains[cursor : cursor + fixed_zero] = 1
                born[cursor : cursor + fixed_zero] = True
                cursor += fixed_zero
                domains[cursor : cursor + fixed_one] = 2
                born[cursor : cursor + fixed_one] = True
                cases.append((domains, born))
                satisfiable, supported = _brute_reduced(domains, born)
                expected_satisfiable.append(satisfiable)
                expected_supported.append(supported)
    domains = jnp.asarray(np.stack([case[0] for case in cases]))
    born = jnp.asarray(np.stack([case[1] for case in cases]))
    actual = jax.jit(jax.vmap(direct._solve_evidence_support))(domains, born)
    jax.block_until_ready(actual)
    assert bool(
        jnp.array_equal(
            actual.satisfiable, jnp.asarray(expected_satisfiable, dtype=jnp.bool_)
        )
    )
    assert bool(
        jnp.array_equal(
            actual.supported_domains,
            jnp.asarray(np.stack(expected_supported), dtype=jnp.uint32),
        )
    )
