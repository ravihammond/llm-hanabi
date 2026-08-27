"""Synthetic internal backend envelopes for the integrated finalist.

These are hash-bound component differentials, not authority-reachable Hanabi
turns. Historical cases reuse the reviewed Source-order fixture; current cases
reuse the reviewed certified-current fixture before changing only rectangle
mask geometry or declared rank.
"""

from __future__ import annotations

import hashlib
import importlib.util
from pathlib import Path
import sys
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import pytest


_HERE = Path(__file__).resolve().parent
_CANDIDATES = _HERE.parent
_PATHS = {
    "integrated": _HERE / "integrated.py",
    "historical_test": _CANDIDATES
    / "historical-derived-streaming/test_streaming.py",
    "historical_streaming": _CANDIDATES
    / "historical-derived-streaming/streaming.py",
    "factorized": _CANDIDATES / "historical-factorized/factorized.py",
    "adapter": _CANDIDATES / "historical-factorized/adapter.py",
    "capture": _CANDIDATES / "historical-factorized/capture.py",
    "current_test": _CANDIDATES
    / "final-streaming-classifier/test_streaming_classifier.py",
    "final_streaming": _CANDIDATES
    / "final-streaming-classifier/streaming_classifier.py",
    "final_certificates": _CANDIDATES
    / "final-streaming-classifier/certificates.py",
    "trusted_fixture": _CANDIDATES
    / "integrated-dense-engine/trusted_fixture.py",
    "current_action": _CANDIDATES / "integrated-dense-engine/current_action.py",
    "selected_classifier": _CANDIDATES
    / "integrated-dense-engine/selected_classifier.py",
    "normalizer": _CANDIDATES / "integrated-dense-engine/normalizer.py",
    "frame_solver": _CANDIDATES / "integrated-dense-engine/frame_solver.py",
    "dense_mask": _CANDIDATES / "dense-physical-mask/dense_mask.py",
    "sparse_backend": _CANDIDATES / "sparse-rectangle-backend/backend.py",
}
_EXPECTED_HASHES = {
    "integrated": "4decfb88357e9ad17b7fcf2b01ee3f774bc14e84829f73c6cf9e7aa9d5faa088",
    "historical_test": (
        "1d011d8cfeea8cd9e3dbd1ce9dd20c2681f864f883a0f7eac936023edbedf4dd"
    ),
    "historical_streaming": (
        "6c8abdb544ce98c1613ddaf5e53e70e844fd495d42a89314347abe9ea41f9993"
    ),
    "factorized": "00e9cd06945afd159f7b3ccb495398bafa0af76117ec1b24b9a1ab5447aaa889",
    "adapter": "e7ac979a5f0d0a838a04e4addb99ca68087ddd5cd9748f89e3a9f1f739c3c48b",
    "capture": "a8be10f98de1a19b0e2a447326fa019ec910f82a5716d7d2669c40b9dd615d45",
    "current_test": "d06e06172ff5cebe4a2446cfbab7a6da83be7e6cd0bc7b3febf81d0a658b1cd1",
    "final_streaming": (
        "1f389cc608efd59b8d086275e8d92b5aaf762dc81600ef6731b2f62530324bba"
    ),
    "final_certificates": (
        "eb05019143a2eace8913b332611de7020fea542f52cab4ca4a9ec0f524c0ca67"
    ),
    "trusted_fixture": (
        "0c27a6046d21c85689841097cbbacaadeccd4dcf6da0e78b1ca2393b236dfa07"
    ),
    "current_action": (
        "3e6fcc359d47b63759578f4ebe17c4b69af56f6b37fdcb22edf624cf2b0bdf62"
    ),
    "selected_classifier": (
        "d93c6399ad892059bbf5dd999a586b92ebfcb89b328543bd6fe351ca3d5d0df9"
    ),
    "normalizer": "b35b5d8771acc0b62abd701a0b18dc9cb853ec34c318e3e27ce3ce6472c2a340",
    "frame_solver": "567289b1fd619741073f509276d65b70a73d1ef86fdc4959b760248352556db5",
    "dense_mask": "180a56c71b46f6109eadf8002d007ced2152575956bc6a8dde54242c525d1476",
    "sparse_backend": (
        "e9b156885bb761e7995b7bfa87ff8ae16b41ae636b4d318c4cc3196b258cb995"
    ),
}
_HISTORICAL_RANKS = (1, 2, 3, 8, 9, 16, 17, 41, 42)
_HISTORICAL_SCANS = (511, 512, 513)
_HISTORY_PASS_FIELDS = (
    "satisfiable",
    "universal_final_violation",
    "universal_rule_violation",
    "within_capacity",
    "valid_input",
)
_FOLD_FIELDS = (
    "valid_input",
    "satisfiable",
    "universal_rule_violation",
    "final_follow",
    "final_violation",
    "universal_final_violation",
)
_FULL_MASK = (1 << 25) - 1


def _verify_inputs() -> None:
    """Reject drift in every prototype file dynamically loaded by this test."""

    mismatches = []
    for name, expected in _EXPECTED_HASHES.items():
        actual = hashlib.sha256(_PATHS[name].read_bytes()).hexdigest()
        if actual != expected:
            mismatches.append(f"{name}: expected {expected}, got {actual}")
    if mismatches:
        raise ImportError("backend-edge input drift: " + "; ".join(mismatches))


def _load(path: Path, name: str):
    """Load one exact path and reject a same-name path substitution."""

    existing = sys.modules.get(name)
    if existing is not None:
        loaded = getattr(existing, "__file__", None)
        if loaded is None or Path(loaded).resolve() != path.resolve():
            raise ImportError(f"module {name} is not owned by {path}")
        return existing
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


_verify_inputs()
integrated = _load(_PATHS["integrated"], "backend_edges_integrated")
historical_cases = _load(
    _PATHS["historical_test"], "backend_edges_historical_cases"
)
current_cases = _load(_PATHS["current_test"], "backend_edges_current_cases")


class _HistoricalEvidence(NamedTuple):
    """Exact relation, query, route, and Source evidence for one root shape."""

    valid: jax.Array
    relation_equal: jax.Array
    pass_equal: jax.Array
    hybrid_axis: jax.Array
    pair_axis: jax.Array
    source_query: jax.Array


class _CurrentEvidence(NamedTuple):
    """Private finalist and frozen current-fold component evidence."""

    private: object
    component: object
    dense: object
    component_equal: jax.Array
    dense_equal: jax.Array
    metrics_equal: jax.Array
    source_enabled: jax.Array
    constructed_nonconstant_count: jax.Array


def _tree_equal(left, right) -> jax.Array:
    """Compare every leaf in two fixed pytrees inside JAX."""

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
    """Return one exact equality bit per named observable field."""

    return jnp.stack(
        tuple(
            _tree_equal(getattr(left, field), getattr(right, field))
            for field in fields
        )
    )


def _mask_for_cost(cost: int) -> np.uint32:
    """Encode one 25-identity axis mask with exact smaller-side scan cost."""

    if cost < 0 or cost > 12:
        raise ValueError("axis scan cost must be in [0, 12]")
    return np.uint32(_FULL_MASK if cost == 0 else (1 << cost) - 1)


def _historical_value(*, rank: int, scan_cost: int | None):
    """Specialize the reviewed chronological Source-order factor fixture."""

    value = historical_cases._source_order_value()
    valid = np.zeros_like(np.asarray(value.descriptor_valid), dtype=bool)
    masks = np.zeros_like(np.asarray(value.descriptor_axis_masks), dtype=np.uint32)
    slots = tuple(range(rank - 1)) + (41,)
    valid[0, list(slots)] = True
    masks[0, list(slots)] = np.uint32(_FULL_MASK)
    masks[0, 41, 0] = np.uint32(3)
    if scan_cost is None:
        for slot in slots:
            if slot != 41:
                masks[0, slot] = np.uint32(1)
    else:
        remaining = scan_cost - 2
        for slot in slots:
            if slot == 41:
                continue
            for axis in range(4):
                cost = min(12, remaining)
                masks[0, slot, axis] = _mask_for_cost(cost)
                remaining -= cost
        if remaining != 0:
            raise ValueError("requested historical scan cost is not representable")
    return value._replace(
        descriptor_valid=jnp.asarray(valid),
        descriptor_axis_masks=jnp.asarray(masks),
    )


def _historical_scan_cost(value) -> int:
    """Compute the exact source implementation's smaller-side scan census."""

    valid = np.asarray(value.descriptor_valid[0])
    masks = np.asarray(value.descriptor_axis_masks[0])
    total = 0
    for row in masks[valid]:
        for mask in row:
            width = int(mask).bit_count()
            total += min(width, 25 - width)
    return total


def _historical_evidence(value) -> _HistoricalEvidence:
    """Compare the finalist hybrid with forced pair and frozen factor query."""

    hybrid = integrated.historical_streaming.compile_streaming_history(value)
    pair = historical_cases.streaming.compile_streaming_history_pair(value)
    frozen = historical_cases.factorized.compile_factorized_history_bucketed(value)
    families = frozen.family_words
    expected_relations = (
        families[:, 0] & ~(families[:, 1] | families[:, 2]),
        families[:, 3],
        families[:, 2] | families[:, 4],
    )
    names = (
        "effective_focus_words",
        "good_touch_words",
        "source_words_by_transition",
    )
    relation_equal = []
    for name, expected in zip(names, expected_relations):
        relation_equal.append(jnp.array_equal(getattr(hybrid, name), expected))
        relation_equal.append(jnp.array_equal(getattr(pair, name), expected))
    hybrid_pass = integrated.historical_streaming.query_derived_history(
        hybrid, value.disabled_by_cut
    )
    pair_pass = historical_cases.streaming.query_derived_history(
        pair, value.disabled_by_cut
    )
    frozen_pass = historical_cases.factorized.query_compiled_history(
        frozen, value.disabled_by_cut
    )
    return _HistoricalEvidence(
        jnp.stack((hybrid.valid_input, pair.valid_input, frozen.valid_input)),
        jnp.stack(tuple(relation_equal)),
        jnp.concatenate(
            (
                _field_vector(hybrid_pass, frozen_pass, _HISTORY_PASS_FIELDS),
                _field_vector(pair_pass, frozen_pass, _HISTORY_PASS_FIELDS),
            )
        ),
        hybrid.axis_backend_selected[0],
        pair.axis_backend_selected[0],
        jnp.stack(
            (
                value.source_valid[0],
                value.source_by_transition[0] == 0,
                value.disabled_by_cut[1, 0],
                jnp.any(hybrid.source_words_by_transition[0] != 0),
                ~hybrid_pass.universal_rule_violation[0, 0, 1],
                hybrid_pass.universal_rule_violation[0, 1, 1],
                ~hybrid_pass.universal_rule_violation[1, 1, 1],
            )
        ),
    )


_historical_evidence_jit = jax.jit(_historical_evidence)


def _supported_mask(context, axis: int, cost: int) -> np.uint32:
    """Choose an exact-cost mask containing a context-supported identity."""

    if cost == 0:
        return np.uint32(_FULL_MASK)
    card = int(np.asarray(context.frontier_cards[axis]))
    domain = int(np.asarray(context.identity_domains[card]))
    supported = [identity for identity in range(25) if domain & (1 << identity)]
    if not supported:
        raise ValueError("current fixture axis has no supported identity")
    alternatives = [identity for identity in range(25) if identity != supported[0]]
    chosen = (supported[0], *alternatives[: cost - 1])
    return np.uint32(sum(1 << identity for identity in chosen))


def _current_costs(rank: int, target: int) -> np.ndarray:
    """Allocate exact scan cost while keeping every rectangle nonconstant."""

    if target < rank or target > 48 * rank:
        raise ValueError("target cannot keep every current rectangle nonconstant")
    costs = np.zeros((rank, 4), dtype=np.int8)
    costs[:, 0] = 1
    remaining = target - rank
    for row in range(rank):
        for axis in range(4):
            room = 12 - int(costs[row, axis])
            added = min(room, remaining)
            costs[row, axis] += added
            remaining -= added
    if remaining != 0:
        raise ValueError("current scan target allocation failed")
    return costs


def _set_current_scan_cost(plan, context, rank: int, target: int):
    """Replace reviewed fixture rectangle masks with an exact-cost matrix."""

    costs = _current_costs(rank, target)
    masks = np.zeros((rank, 4), dtype=np.uint32)
    for row in range(rank):
        for axis in range(4):
            masks[row, axis] = _supported_mask(context, axis, int(costs[row, axis]))
    table = plan.action_licenses
    table = table.replace(
        physical_identity_masks=table.physical_identity_masks.at[:rank, :4].set(
            jnp.asarray(masks)
        )
    )
    return plan.replace(action_licenses=table)


def _current_case(role: str):
    """Build one reviewed current fixture with a synthetic internal envelope."""

    if role == "scalar":
        return (
            *current_cases._case(0, 0)[:4],
            0,
            0,
            integrated.final_streaming.BACKEND_SCALAR,
        )
    if role in {"scan319", "scan320", "scan321"}:
        target = int(role.removeprefix("scan"))
        rank = 7
    elif role == "pair":
        target, rank = 480, 10
    elif role == "rank180":
        target, rank = 180, 180
    elif role == "rank181":
        plan, context, action, proof = current_cases._source_rectangle_case(
            181, balanced=False
        )
        return (
            plan,
            context,
            action,
            proof,
            -1,
            -1,
            integrated.final_streaming.BACKEND_UNSUPPORTED,
        )
    else:
        raise ValueError(f"unknown current backend role {role}")
    plan, context, action, proof = current_cases._source_rectangle_case(
        rank, balanced=False
    )
    plan = _set_current_scan_cost(plan, context, rank, target)
    backend = (
        integrated.final_streaming.BACKEND_AXIS_STREAM
        if target <= integrated.final_streaming._AXIS_SCAN_COST_LIMIT
        else integrated.final_streaming.BACKEND_PAIR
    )
    return plan, context, action, proof, rank, target, backend


def _current_evidence(plan, context, action, proof) -> _CurrentEvidence:
    """Compare the finalist private fold with public and dense frozen folds."""

    classifier = integrated.historical_adapter.selected_classifier
    enabled, semantic_valid = classifier._license_semantic_gate(
        plan, proof.request.frame_id, action
    )
    gates = integrated.final_streaming._LicenseGates(enabled, semantic_valid)
    private_program = integrated.final_streaming._compile_fast_program(
        plan, context, gates
    )
    private = integrated._classify_current(
        plan,
        context,
        proof.request.frame_id,
        action,
        jnp.asarray(True),
    )
    component = current_cases.candidate.classify_streaming_current_action(
        plan,
        context=context,
        selected_action_id=action,
        provenance=proof,
    )
    dense = current_cases.dense_classifier.classify_dense_action_with_context(
        plan,
        context=context,
        frame_id=proof.request.frame_id,
        selected_action_id=action,
        capacity_fit=jnp.asarray(True),
    )
    sources = plan.action_licenses.source_id.astype(jnp.int32)
    source_enabled = jnp.any(
        plan.action_licenses.valid
        & (sources >= 0)
        & plan.sources.valid[jnp.clip(sources, 0, plan.sources.valid.size - 1)]
    )
    return _CurrentEvidence(
        private,
        component,
        dense,
        _field_vector(private, component, _FOLD_FIELDS),
        _field_vector(private, dense, _FOLD_FIELDS),
        _field_vector(
            private, component, ("rectangle_count", "scan_cost", "backend_id")
        ),
        source_enabled,
        private_program.rectangle_count,
    )


_current_evidence_jit = jax.jit(_current_evidence)


def _sync(value):
    """Synchronize every nested leaf before host assertions."""

    jax.block_until_ready(value)
    return value


def _assert_history_evidence(evidence, *, expected_axis: bool) -> None:
    """Require exact relations, Source query, and route identity."""

    assert bool(jnp.all(evidence.valid))
    assert bool(jnp.all(evidence.relation_equal))
    assert bool(jnp.all(evidence.pass_equal))
    assert bool(evidence.hybrid_axis) is expected_axis
    assert not bool(evidence.pair_axis)
    assert bool(jnp.all(evidence.source_query))


def _assert_unsupported_current_fold(value) -> None:
    """Require the neutral unsupported selected-fragment observable."""

    assert not bool(value.valid_input)
    assert not bool(value.satisfiable)
    assert not bool(jnp.any(value.universal_rule_violation))
    assert not bool(value.final_follow)
    assert not bool(value.final_violation)
    assert not bool(value.universal_final_violation)
    assert int(value.rectangle_count) == -1
    assert int(value.scan_cost) == -1
    assert int(value.backend_id) == integrated.final_streaming.BACKEND_UNSUPPORTED


@pytest.mark.parametrize(
    "rank", _HISTORICAL_RANKS, ids=tuple(f"rank{rank}" for rank in _HISTORICAL_RANKS)
)
def test_synthetic_historical_rank_bucket_matches_pair_and_source_query(
    rank: int,
) -> None:
    """Cross the 2/8/16/42 pair buckets without claiming a legal turn."""

    value = _historical_value(rank=rank, scan_cost=None)
    assert int(np.sum(np.asarray(value.descriptor_valid[0]))) == rank
    assert _historical_scan_cost(value) == 2 + 4 * (rank - 1)
    evidence = _sync(_historical_evidence_jit(value))
    _assert_history_evidence(evidence, expected_axis=True)


@pytest.mark.parametrize(
    "scan_cost",
    _HISTORICAL_SCANS,
    ids=tuple(f"scan{cost}" for cost in _HISTORICAL_SCANS),
)
def test_synthetic_historical_scan_threshold_matches_pair_and_source_query(
    scan_cost: int,
) -> None:
    """Route exact costs 511/512/513 while retaining Source chronology."""

    value = _historical_value(rank=12, scan_cost=scan_cost)
    assert integrated.historical_streaming.AXIS_SCAN_COST_LIMIT == 512
    assert _historical_scan_cost(value) == scan_cost
    evidence = _sync(_historical_evidence_jit(value))
    _assert_history_evidence(evidence, expected_axis=scan_cost <= 512)


@pytest.mark.parametrize(
    "role",
    ("scalar", "scan319", "scan320", "scan321", "pair", "rank180", "rank181"),
)
def test_synthetic_current_backend_and_rank_edges_match_frozen_folds(
    role: str,
) -> None:
    """Match six fold fields and backend IDs on internal current envelopes."""

    plan, context, action, proof, rectangles, scan_cost, backend = _current_case(role)
    assert integrated.final_streaming._AXIS_SCAN_COST_LIMIT == 320
    evidence = _sync(_current_evidence_jit(plan, context, action, proof))
    assert bool(jnp.all(evidence.component_equal))
    assert bool(jnp.all(evidence.metrics_equal))
    if role == "rank181":
        assert int(evidence.constructed_nonconstant_count) == 181
        _assert_unsupported_current_fold(evidence.private)
        _assert_unsupported_current_fold(evidence.component)
        assert int(evidence.private.backend_id) == int(backend)
        # Dense has no selected-fragment rank certificate and is not an oracle
        # beyond the streaming classifier's declared 180-rectangle capacity.
        assert bool(evidence.dense.valid_input)
        assert not bool(jnp.all(evidence.dense_equal))
        return
    assert bool(jnp.all(evidence.dense_equal))
    assert bool(evidence.private.valid_input)
    assert int(evidence.private.rectangle_count) == rectangles
    assert int(evidence.private.scan_cost) == scan_cost
    assert int(evidence.private.backend_id) == backend
    if role != "scalar":
        assert bool(evidence.source_enabled)
