"""Shared types and exact frozen seams for the corrected parallel prototype.

PROTOTYPE QUESTION: can a direct five-player selected-action batch keep all
large compiler values inside fixed lane/semantic chunks while exposing enough
device counters to audit which heterogeneous routes actually executed?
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
_SERIAL_PATH = _HERE / "batch.py"
_INTEGRATED_PATH = _HERE / "integrated.py"
_EXPECTED_HASHES = {
    "serial": "5aa2c1d08957bd548d212cda306b03297b971bf405bfa21aa971cae9271be14b",
    "integrated": (
        "4decfb88357e9ad17b7fcf2b01ee3f774bc14e84829f73c6cf9e7aa9d5faa088"
    ),
}


def _verify_frozen_seams() -> None:
    """Reject drift in the scalar and serial authorities."""

    paths = {"serial": _SERIAL_PATH, "integrated": _INTEGRATED_PATH}
    mismatches = []
    for name, path in paths.items():
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        if actual != _EXPECTED_HASHES[name]:
            mismatches.append(
                f"{name}: expected {_EXPECTED_HASHES[name]}, got {actual}"
            )
    if mismatches:
        raise ImportError("parallel-v2 authority drift: " + "; ".join(mismatches))


def _load(path: Path, name: str):
    """Load one exact source path and reject same-name substitution."""

    existing = sys.modules.get(name)
    if existing is not None:
        loaded = Path(getattr(existing, "__file__", "")).resolve()
        if loaded != path.resolve():
            raise ImportError(f"module name {name} owns {loaded}")
        return existing
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load prototype dependency {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


_verify_frozen_seams()
serial = _load(_SERIAL_PATH, "integrated_streaming_finalist_serial_batch")
integrated = serial.integrated
retained = integrated.chronology_retained
streaming = integrated.historical_streaming
factorized = integrated.factorized
final_streaming = integrated.final_streaming

BatchSelectedCarry = serial.BatchSelectedCarry


class ScheduleConfig(NamedTuple):
    """Static widths and exact route thresholds closed over by one executable."""

    outer_width: jax.Array
    lane_chunk_width: jax.Array
    semantic_width: jax.Array
    repair_root_width: jax.Array
    history_axis_width: jax.Array
    history_pair_width: jax.Array
    current_axis_width: jax.Array
    current_pair_width: jax.Array
    history_axis_limit: jax.Array
    current_axis_limit: jax.Array


class ScheduleCounts(NamedTuple):
    """Auditable route and compiler counts emitted by the complete batch step."""

    lane_chunks: jax.Array
    chronology_ready_lanes: jax.Array
    chronology_ordinary_lanes: jax.Array
    chronology_full_lanes: jax.Array
    chronology_ordinary_roots: jax.Array
    chronology_full_roots: jax.Array
    chronology_full_root_chunks: jax.Array
    semantic_lanes: jax.Array
    semantic_groups: jax.Array
    literal_plan_builds: jax.Array
    atomic_input_builds: jax.Array
    no_positive_lanes: jax.Array
    positive_lanes: jax.Array
    factor_ir_builds: jax.Array
    history_assembly_scans: jax.Array
    history_empty_roots: jax.Array
    history_axis_roots: jax.Array
    history_pair_rank2_roots: jax.Array
    history_pair_rank8_roots: jax.Array
    history_pair_rank16_roots: jax.Array
    history_pair_rank42_roots: jax.Array
    history_axis_chunks: jax.Array
    history_pair_chunks: jax.Array
    history_second_passes: jax.Array
    current_program_builds: jax.Array
    current_scalar_lanes: jax.Array
    current_axis_lanes: jax.Array
    current_pair_lanes: jax.Array
    current_axis_chunks: jax.Array
    current_pair_chunks: jax.Array


class ParallelBatchResult(NamedTuple):
    """Exact selected results plus compact end-to-end schedule evidence."""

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
    schedule_config: ScheduleConfig
    schedule_counts: ScheduleCounts


class ChunkLaneResult(NamedTuple):
    """Lane-shaped values emitted by one rolled outer chunk."""

    follows: jax.Array
    violates: jax.Array
    valid_input: jax.Array
    adopted_state: object
    failure_bits: jax.Array
    execution_active: jax.Array
    request_action_valid: jax.Array
    semantic_scheduled: jax.Array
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


def zero_counts() -> ScheduleCounts:
    """Return the additive identity for every schedule counter."""

    zero = jnp.asarray(0, dtype=jnp.int32)
    return ScheduleCounts(*(zero for _ in ScheduleCounts._fields))


def add_counts(left: ScheduleCounts, right: ScheduleCounts) -> ScheduleCounts:
    """Add two compact counter records leaf by leaf."""

    return jax.tree.map(lambda a, b: a + b, left, right)


def replace_counts(values: ScheduleCounts, **updates) -> ScheduleCounts:
    """Return a counter record with named fields replaced."""

    return values._replace(**updates)


def tree_gather(values, ids):
    """Gather static slots; clipped padding must never execute heavy work."""

    size = jax.tree.leaves(values)[0].shape[0]
    safe = jnp.clip(ids, 0, size - 1)
    return jax.tree.map(lambda value: value[safe], values)


def tree_scatter(base, targets, live, updates):
    """Scatter unique live slots and drop every one-past-end target."""

    size = jax.tree.leaves(base)[0].shape[0]
    destinations = jnp.where(live, targets, size)
    return jax.tree.map(
        lambda old, new: old.at[destinations].set(new, mode="drop"), base, updates
    )


def scatter_one(base, target, update):
    """Scatter one known-live tree value into one unique slot."""

    return jax.tree.map(lambda old, new: old.at[target].set(new), base, update)


def tree_where(mask, selected, fallback):
    """Select batched pytrees with rank-aware Boolean broadcasting."""

    return jax.tree.map(
        lambda new, old: jnp.where(
            mask.reshape(mask.shape + (1,) * (new.ndim - mask.ndim)), new, old
        ),
        selected,
        fallback,
    )


def broadcast_one(value, width: int):
    """Broadcast one already-built scalar pytree to a static slot capacity."""

    return jax.tree.map(
        lambda leaf: jnp.broadcast_to(leaf, (width,) + leaf.shape), value
    )


def lane_at(values, lane):
    """Gather one scalar lane from a batched pytree."""

    return jax.tree.map(lambda leaf: leaf[lane], values)


def batch_width(values, name: str) -> int:
    """Return one common positive leading pytree width without the serial cap."""

    leaves = jax.tree.leaves(values)
    if not leaves or any(leaf.ndim < 1 for leaf in leaves):
        raise ValueError(f"{name} must be a nonempty batched pytree")
    width = leaves[0].shape[0]
    if width < 1 or any(leaf.shape[0] != width for leaf in leaves):
        raise ValueError(f"{name} leaves must share one positive leading width")
    return width


def initialize_batch_carry(lanes) -> BatchSelectedCarry:
    """Create clean retained state at any declared v2 outer width."""

    batch_width(lanes, "lanes")
    return BatchSelectedCarry(lanes, jax.vmap(integrated.initialize_state)(lanes))


def validate_inputs(carry, actions, active) -> int:
    """Validate public argument widths and dtypes without narrowing outer N."""

    width = batch_width(carry.lanes, "carry.lanes")
    if batch_width(carry.retained, "carry.retained") != width:
        raise ValueError("lane and retained-state widths differ")
    if actions.shape != (width,) or active.shape != (width,):
        raise ValueError("actions and execution_active must have shape [batch]")
    if not jnp.issubdtype(actions.dtype, jnp.integer):
        raise TypeError("selected_action_ids must have an integer dtype")
    if active.dtype != jnp.bool_:
        raise TypeError("execution_active must have Boolean dtype")
    return width
