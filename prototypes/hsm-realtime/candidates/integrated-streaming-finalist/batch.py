"""Exact static batch shell for the integrated streaming finalist experiment.

Widths one, two, four, and eight share the reviewed retained chronology batch.
Chronology-exact active lanes are compacted on device and their complete heavy
semantic bodies execute through scalar ``lax.map`` slots.  This deliberately
preserves scalar axis/pair conditionals; it is a bounded-memory reference
schedule, not a claim of parallel downstream execution.
"""

from __future__ import annotations

import hashlib
import importlib.util
from pathlib import Path
import sys
from typing import NamedTuple

import jax
import jax.numpy as jnp


_HERE = Path(__file__).resolve().parent
_INTEGRATED_PATH = _HERE / "integrated.py"
_EXPECTED_INTEGRATED_HASH = (
    "4decfb88357e9ad17b7fcf2b01ee3f774bc14e84829f73c6cf9e7aa9d5faa088"
)
_SUPPORTED_WIDTHS = (1, 2, 4, 8)

FAIL_REQUEST_ACTION = jnp.uint16(1 << 0)
FAIL_PROTOCOL = jnp.uint16(1 << 1)
FAIL_CHRONOLOGY = jnp.uint16(1 << 2)
FAIL_ACCEPTED = jnp.uint16(1 << 3)
FAIL_CONTEXT = jnp.uint16(1 << 4)
FAIL_HISTORICAL = jnp.uint16(1 << 5)
FAIL_CURRENT = jnp.uint16(1 << 6)
FAIL_COMPACT = jnp.uint16(1 << 7)
FAIL_PLAN = jnp.uint16(1 << 8)
FAIL_FINAL = jnp.uint16(1 << 9)
FAIL_INTERNAL_OTHER = jnp.uint16(1 << 15)


def _load(path: Path, name: str):
    """Load one exact source path and reject same-name substitution."""

    existing = sys.modules.get(name)
    if existing is not None:
        loaded_file = getattr(existing, "__file__", None)
        if loaded_file is None or Path(loaded_file).resolve() != path.resolve():
            raise ImportError(f"module name {name} is not owned by {path}")
        return existing
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load prototype dependency {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _verify_scalar_hash() -> None:
    """Bind this schedule to the exact scalar source reviewed with it."""

    actual = hashlib.sha256(_INTEGRATED_PATH.read_bytes()).hexdigest()
    if actual != _EXPECTED_INTEGRATED_HASH:
        raise ImportError(
            "integrated scalar drift: "
            f"expected {_EXPECTED_INTEGRATED_HASH}, got {actual}"
        )


_verify_scalar_hash()
integrated = _load(_INTEGRATED_PATH, "integrated_streaming_finalist_scalar")
retained = integrated.chronology_retained


class BatchSelectedCarry(NamedTuple):
    """Workflow-owned pairing of canonical lane archives and opaque states."""

    lanes: object
    retained: object


class BatchSelectedResult(NamedTuple):
    """Exact lane results, adopted carry, failure bits, and schedule evidence."""

    follows: jax.Array
    violates: jax.Array
    valid_input: jax.Array
    next_carry: BatchSelectedCarry
    failure_bits: jax.Array
    execution_active: jax.Array
    request_action_valid: jax.Array
    semantic_scheduled: jax.Array
    downstream_slot_count: jax.Array
    protocol_valid: jax.Array
    chronology_exact: jax.Array
    direct_context_valid: jax.Array
    accepted_complete: jax.Array
    historical_valid: jax.Array
    historical_complete: jax.Array
    current_complete: jax.Array
    compact_complete: jax.Array
    plan_complete: jax.Array
    final_complete: jax.Array
    used_full_rebuild: jax.Array
    solved_root_count: jax.Array
    historical_pass_count: jax.Array
    current_rectangle_count: jax.Array
    current_scan_cost: jax.Array
    current_backend_id: jax.Array


class _LaneSemanticResult(NamedTuple):
    """Small result emitted by one compact downstream scalar slot."""

    follows: jax.Array
    violates: jax.Array
    valid_input: jax.Array
    direct_context_valid: jax.Array
    accepted_complete: jax.Array
    historical_valid: jax.Array
    historical_complete: jax.Array
    current_complete: jax.Array
    compact_complete: jax.Array
    plan_complete: jax.Array
    final_complete: jax.Array
    historical_pass_count: jax.Array
    current_rectangle_count: jax.Array
    current_scan_cost: jax.Array
    current_backend_id: jax.Array


def _batch_width(values, name: str) -> int:
    """Return one supported common leading pytree width."""

    leaves = jax.tree_util.tree_leaves(values)
    if not leaves or any(leaf.ndim < 1 for leaf in leaves):
        raise ValueError(f"{name} must be a nonempty batched pytree")
    width = leaves[0].shape[0]
    if width not in _SUPPORTED_WIDTHS:
        raise ValueError(f"batch width must be one of {_SUPPORTED_WIDTHS}, got {width}")
    if any(leaf.shape[0] != width for leaf in leaves):
        raise ValueError(f"{name} leaves must share leading width {width}")
    return width


def _validate_inputs(carry, actions, active) -> int:
    """Validate static batch shapes and public argument dtypes."""

    width = _batch_width(carry.lanes, "carry.lanes")
    if _batch_width(carry.retained, "carry.retained") != width:
        raise ValueError("lane and retained-state widths differ")
    if actions.shape != (width,) or active.shape != (width,):
        raise ValueError("actions and execution_active must have shape [batch]")
    if not jnp.issubdtype(actions.dtype, jnp.integer):
        raise TypeError("selected_action_ids must have an integer dtype")
    if active.dtype != jnp.bool_:
        raise TypeError("execution_active must have Boolean dtype")
    return width


def initialize_batch_carry(lanes) -> BatchSelectedCarry:
    """Create fresh retained states for boundary-zero canonical lanes."""

    _batch_width(lanes, "lanes")
    return BatchSelectedCarry(lanes, jax.vmap(integrated.initialize_state)(lanes))


def _empty_semantic_result() -> _LaneSemanticResult:
    """Return the fail-closed value for one padded scalar work slot."""

    false = jnp.asarray(False)
    zero = jnp.asarray(0, dtype=jnp.int32)
    return _LaneSemanticResult(
        false,
        false,
        false,
        false,
        false,
        false,
        false,
        false,
        false,
        false,
        false,
        zero,
        zero,
        zero,
        jnp.asarray(final_streaming_backend_unsupported(), dtype=jnp.int8),
    )


def final_streaming_backend_unsupported() -> int:
    """Keep the fallback backend ID tied to the selected fold authority."""

    return int(integrated.final_streaming.BACKEND_UNSUPPORTED)


def _evaluate_semantics(boundary, request, chronology, action, previous_state):
    """Run one compiler-owned downstream path after shared chronology."""

    result = integrated._evaluate_from_chronology(
        boundary, request, chronology, action, previous_state
    )
    return _LaneSemanticResult(
        result.follows,
        result.violates,
        result.valid_input,
        result.direct_context_valid,
        result.accepted_complete,
        result.historical_valid,
        result.historical_complete,
        result.current_complete,
        result.compact_complete,
        result.plan_complete,
        result.valid_input,
        result.historical_pass_count,
        result.current_rectangle_count,
        result.current_scan_cost,
        result.current_backend_id,
    )


def _run_compacted_semantics(
    boundaries, requests, chronology, actions, states, selected
):
    """Visit compact live lanes with scalar conditionals and drop padding."""

    width = selected.shape[0]
    count = jnp.sum(selected, dtype=jnp.int32)
    slots = jnp.nonzero(selected, size=width, fill_value=0)[0]
    slot_active = jnp.arange(width, dtype=jnp.int32) < count

    def run_one(inputs):
        lane_id, run = inputs
        values = jax.tree.map(
            lambda leaf: leaf[lane_id],
            (boundaries, requests, chronology, actions, states),
        )
        return jax.lax.cond(
            run,
            lambda _: _evaluate_semantics(*values),
            lambda _: _empty_semantic_result(),
            None,
        )

    compact = jax.lax.map(run_one, (slots, slot_active))
    targets = jnp.where(slot_active, slots, width)
    baseline = jax.tree.map(
        lambda leaf: jnp.broadcast_to(leaf, (width,) + leaf.shape),
        _empty_semantic_result(),
    )
    scattered = jax.tree.map(
        lambda base, leaf: base.at[targets].set(leaf, mode="drop"),
        baseline,
        compact,
    )
    return scattered, count


def _adopt_states(valid, proposed, previous):
    """Atomically select every retained-state leaf by final lane validity."""

    return jax.tree.map(
        lambda new, old: jnp.where(
            valid.reshape(valid.shape + (1,) * (new.ndim - 1)), new, old
        ),
        proposed,
        previous,
    )


def _failure_bits(active, action_valid, chronology, semantics, valid):
    """Name the first failed stage and cover every active invalid lane."""

    status = chronology.validity
    bits = jnp.zeros(active.shape, dtype=jnp.uint16)

    def mark(values, enabled, failed, bit):
        return values | jnp.where(enabled & failed, bit, jnp.uint16(0))

    bits = mark(bits, active, ~action_valid, FAIL_REQUEST_ACTION)
    ready = active & action_valid
    bits = mark(bits, ready, ~status.protocol_valid, FAIL_PROTOCOL)
    ready &= status.protocol_valid
    bits = mark(bits, ready, ~status.exact_output, FAIL_CHRONOLOGY)
    ready &= status.exact_output
    bits = mark(bits, ready, ~semantics.accepted_complete, FAIL_ACCEPTED)
    ready &= semantics.accepted_complete
    bits = mark(bits, ready, ~semantics.direct_context_valid, FAIL_CONTEXT)
    ready &= semantics.direct_context_valid
    bits = mark(bits, ready, ~semantics.historical_complete, FAIL_HISTORICAL)
    ready &= semantics.historical_complete
    bits = mark(bits, ready, ~semantics.current_complete, FAIL_CURRENT)
    ready &= semantics.current_complete
    bits = mark(bits, ready, ~semantics.compact_complete, FAIL_COMPACT)
    ready &= semantics.compact_complete
    bits = mark(bits, ready, ~semantics.plan_complete, FAIL_PLAN)
    ready &= semantics.plan_complete
    bits = mark(bits, ready, ~semantics.final_complete, FAIL_FINAL)
    unexplained = active & ~valid & (bits == 0)
    return bits | jnp.where(unexplained, FAIL_INTERNAL_OTHER, jnp.uint16(0))


def evaluate_selected_action_batch(
    carry,
    selected_action_ids,
    execution_active,
    *,
    mcvp_enabled: bool = False,
) -> BatchSelectedResult:
    """Evaluate one exact static batch through a serial compact heavy schedule."""

    _validate_inputs(carry, selected_action_ids, execution_active)

    def prepare(lane):
        return integrated._request_and_boundary(
            lane, mcvp_enabled=mcvp_enabled
        )

    requests, boundaries = jax.vmap(prepare)(carry.lanes)
    chronology = retained.compile_chronological_knowledge_retained_batch(
        boundaries, requests, carry.retained, integrated._SHAPE
    )
    action_valid = (
        boundaries.active
        & (selected_action_ids >= 0)
        & (selected_action_ids < requests.noop_action_id)
    )
    scheduled = (
        execution_active
        & action_valid
        & chronology.validity.protocol_valid
        & chronology.validity.exact_output
    )
    semantics, slot_count = _run_compacted_semantics(
        boundaries,
        requests,
        chronology,
        selected_action_ids,
        carry.retained,
        scheduled,
    )
    valid = scheduled & semantics.valid_input
    adopted = _adopt_states(valid, chronology.state, carry.retained)
    bits = _failure_bits(
        execution_active, action_valid, chronology, semantics, valid
    )
    return BatchSelectedResult(
        jnp.where(valid, semantics.follows, False),
        jnp.where(valid, semantics.violates, False),
        valid,
        BatchSelectedCarry(carry.lanes, adopted),
        bits,
        execution_active,
        execution_active & action_valid,
        scheduled,
        slot_count,
        execution_active & chronology.validity.protocol_valid,
        execution_active & chronology.validity.exact_output,
        semantics.direct_context_valid,
        semantics.accepted_complete,
        semantics.historical_valid,
        semantics.historical_complete,
        semantics.current_complete,
        semantics.compact_complete,
        semantics.plan_complete,
        semantics.final_complete,
        jnp.where(execution_active, chronology.validity.used_full_rebuild, False),
        jnp.where(execution_active, chronology.validity.solved_root_count, 0),
        semantics.historical_pass_count,
        semantics.current_rectangle_count,
        semantics.current_scan_cost,
        semantics.current_backend_id,
    )


evaluate_selected_action_batch_jit = jax.jit(
    evaluate_selected_action_batch,
    static_argnames=("mcvp_enabled",),
)
