"""Corrected direct static JAX batch for the integrated streaming finalist.

This research-only executable rolls outer games through ``C``-wide scan
iterations, preclassifies chronology before subset solving, and uses compact
homogeneous history/current worklists.  It never calls the frozen scalar
selected wrapper under an outer ``vmap`` and never delegates to the rejected
retained chronology batch.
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
_HELPER_PATHS = {
    "common": _HERE / "parallel_batch_v2_common.py",
    "chronology": _HERE / "parallel_batch_v2_chronology.py",
    "history": _HERE / "parallel_batch_v2_history.py",
    "current": _HERE / "parallel_batch_v2_current.py",
    "semantics": _HERE / "parallel_batch_v2_semantics.py",
}
_EXPECTED_HELPER_HASHES = {
    "common": "393e6e0fe0c9e21040c16fa51382c3d45ce80c148672045caba46ab79d3d11ed",
    "chronology": "e782080c37ce1e82528eab6c7527997f15499786711be9e1177f1f56ff8f7ad7",
    "history": "48eff3b0e740361e18c1e87ed1ae7a8010fe95449b845c93788c3c0d850559bc",
    "current": "23dc8b1238d5f78789c5420171177841ea97f35d431178e3c10e22223630d4ae",
    "semantics": "f45cd64500fcc610d2d8cf7cff03286e09415897cd4bf5351400ff7adfc22769",
}
_SUPPORTED_OUTER_WIDTHS = (1, 2, 4, 8, 16, 32, 64)
_SMALL_WIDTHS = (1, 2, 4, 8)
_PAIR_WIDTHS = (1, 2)
_REPAIR_ROOT_WIDTH = 8


def _verify_helpers() -> None:
    """Bind the public executable to one exact corrected helper graph."""

    mismatches = []
    for name, path in _HELPER_PATHS.items():
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        expected = _EXPECTED_HELPER_HASHES[name]
        if actual != expected:
            mismatches.append(f"{name}: expected {expected}, got {actual}")
    if mismatches:
        raise ImportError("parallel-v2 helper drift: " + "; ".join(mismatches))


def _load(path: Path, name: str):
    """Load one exact helper path under its dependency-visible module name."""

    existing = sys.modules.get(name)
    if existing is not None:
        loaded = Path(getattr(existing, "__file__", "")).resolve()
        if loaded != path.resolve():
            raise ImportError(f"module name {name} owns {loaded}")
        return existing
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load parallel-v2 helper {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


_verify_helpers()
common = _load(_HELPER_PATHS["common"], "parallel_batch_v2_common")
chronology = _load(
    _HELPER_PATHS["chronology"], "parallel_batch_v2_chronology"
)
history = _load(_HELPER_PATHS["history"], "parallel_batch_v2_history")
current = _load(_HELPER_PATHS["current"], "parallel_batch_v2_current")
semantics = _load(_HELPER_PATHS["semantics"], "parallel_batch_v2_semantics")

serial = common.serial
integrated = common.integrated
BatchSelectedCarry = common.BatchSelectedCarry
ParallelBatchResult = common.ParallelBatchResult
ScheduleConfig = common.ScheduleConfig
ScheduleCounts = common.ScheduleCounts
initialize_batch_carry = common.initialize_batch_carry


class _ChunkOutput(NamedTuple):
    """Compact scan output: lane results, semantic count, and route counters."""

    lanes: common.ChunkLaneResult
    downstream_slots: jax.Array
    counts: ScheduleCounts


def _evaluate_chunk(
    carry,
    actions,
    execution_active,
    *,
    mcvp_enabled: bool,
    semantic_width: int,
    repair_root_width: int,
    history_axis_width: int,
    history_pair_width: int,
    current_axis_width: int,
    current_pair_width: int,
) -> _ChunkOutput:
    """Evaluate one C-wide scan iteration and emit no plan-shaped values."""

    prepare = lambda lane: integrated._request_and_boundary(
        lane, mcvp_enabled=mcvp_enabled
    )
    requests, boundaries = jax.vmap(prepare)(carry.lanes)
    chronology_result = chronology.schedule_chronology(
        boundaries,
        requests,
        carry.retained,
        actions,
        execution_active,
        repair_root_width=repair_root_width,
    )
    semantic, slots, semantic_counts = semantics.run_compacted_semantics(
        boundaries,
        requests,
        chronology_result.chronology,
        actions,
        chronology_result.scheduled,
        semantic_width=semantic_width,
        history_axis_width=history_axis_width,
        history_pair_width=history_pair_width,
        current_axis_width=current_axis_width,
        current_pair_width=current_pair_width,
    )
    valid = chronology_result.scheduled & semantic.valid_input
    adopted = serial._adopt_states(
        valid, chronology_result.chronology.state, carry.retained
    )
    bits = serial._failure_bits(
        execution_active,
        chronology_result.action_valid,
        chronology_result.chronology,
        semantic,
        valid,
    )
    status = chronology_result.chronology.validity
    lanes = common.ChunkLaneResult(
        jnp.where(valid, semantic.follows, False),
        jnp.where(valid, semantic.violates, False),
        valid,
        adopted,
        bits,
        execution_active,
        execution_active & chronology_result.action_valid,
        chronology_result.scheduled,
        execution_active & status.protocol_valid,
        execution_active & status.exact_output,
        semantic.direct_context_valid,
        semantic.accepted_complete,
        semantic.historical_valid,
        semantic.historical_complete,
        semantic.current_complete,
        semantic.compact_complete,
        semantic.plan_complete,
        semantic.final_complete,
        jnp.where(execution_active, status.used_full_rebuild, False),
        jnp.where(execution_active, status.solved_root_count, 0),
        semantic.historical_pass_count,
        semantic.current_rectangle_count,
        semantic.current_scan_cost,
        semantic.current_backend_id,
    )
    counts = common.add_counts(chronology_result.counts, semantic_counts)
    counts = common.replace_counts(
        counts, lane_chunks=jnp.asarray(1, dtype=jnp.int32)
    )
    return _ChunkOutput(lanes, slots, counts)


def _chunk_tree(values, chunk_count: int, chunk_width: int):
    """Reshape one N-leading pytree into exact ``[N/C, C, ...]`` chunks."""

    return jax.tree.map(
        lambda leaf: leaf.reshape((chunk_count, chunk_width) + leaf.shape[1:]),
        values,
    )


def _flatten_tree(values, outer_width: int):
    """Merge the scan and chunk axes back to the public outer game axis."""

    return jax.tree.map(
        lambda leaf: leaf.reshape((outer_width,) + leaf.shape[2:]), values
    )


def _sum_scan_counts(values):
    """Reduce compact per-chunk evidence without retaining compiler values."""

    return jax.tree.map(lambda leaf: jnp.sum(leaf, axis=0), values)


def _schedule_config(
    outer_width: int,
    lane_chunk_width: int,
    semantic_width: int,
    repair_root_width: int,
    history_axis_width: int,
    history_pair_width: int,
    current_axis_width: int,
    current_pair_width: int,
) -> ScheduleConfig:
    """Materialize static schedule coordinates as compact result evidence."""

    i32 = lambda value: jnp.asarray(value, dtype=jnp.int32)
    return ScheduleConfig(
        i32(outer_width),
        i32(lane_chunk_width),
        i32(semantic_width),
        i32(repair_root_width),
        i32(history_axis_width),
        i32(history_pair_width),
        i32(current_axis_width),
        i32(current_pair_width),
        i32(common.streaming.AXIS_SCAN_COST_LIMIT),
        i32(common.final_streaming._AXIS_SCAN_COST_LIMIT),
    )


def _evaluate_parallel_batch(
    carry,
    selected_action_ids,
    execution_active,
    *,
    outer_width: int,
    lane_chunk_width: int,
    semantic_width: int,
    repair_root_width: int,
    history_axis_width: int,
    history_pair_width: int,
    current_axis_width: int,
    current_pair_width: int,
    mcvp_enabled: bool,
) -> ParallelBatchResult:
    """Evaluate one direct batch through a single rolled outer ``lax.scan``."""

    actual_width = common.validate_inputs(
        carry, selected_action_ids, execution_active
    )
    if actual_width != outer_width:
        raise ValueError(
            f"program width {outer_width} received width {actual_width}"
        )
    chunk_count = outer_width // lane_chunk_width
    chunk_lanes = _chunk_tree(carry.lanes, chunk_count, lane_chunk_width)
    chunk_states = _chunk_tree(carry.retained, chunk_count, lane_chunk_width)
    chunk_actions = selected_action_ids.reshape(chunk_count, lane_chunk_width)
    chunk_active = execution_active.reshape(chunk_count, lane_chunk_width)

    def scan_chunk(token, inputs):
        lanes, states, actions, active = inputs
        output = _evaluate_chunk(
            BatchSelectedCarry(lanes, states),
            actions,
            active,
            mcvp_enabled=mcvp_enabled,
            semantic_width=semantic_width,
            repair_root_width=repair_root_width,
            history_axis_width=history_axis_width,
            history_pair_width=history_pair_width,
            current_axis_width=current_axis_width,
            current_pair_width=current_pair_width,
        )
        return token, output

    _, chunks = jax.lax.scan(
        scan_chunk,
        jnp.asarray(0, dtype=jnp.int8),
        (chunk_lanes, chunk_states, chunk_actions, chunk_active),
    )
    lanes = _flatten_tree(chunks.lanes, outer_width)
    counts = _sum_scan_counts(chunks.counts)
    slots = jnp.sum(chunks.downstream_slots, dtype=jnp.int32)
    config = _schedule_config(
        outer_width,
        lane_chunk_width,
        semantic_width,
        repair_root_width,
        history_axis_width,
        history_pair_width,
        current_axis_width,
        current_pair_width,
    )
    return ParallelBatchResult(
        lanes.follows,
        lanes.violates,
        lanes.valid_input,
        BatchSelectedCarry(carry.lanes, lanes.adopted_state),
        lanes.failure_bits,
        lanes.execution_active,
        lanes.request_action_valid,
        lanes.semantic_scheduled,
        slots,
        lanes.protocol_valid,
        lanes.chronology_exact,
        lanes.direct_context_valid,
        lanes.accepted_complete,
        lanes.historical_valid,
        lanes.historical_complete,
        lanes.current_complete,
        lanes.compact_complete,
        lanes.plan_complete,
        lanes.final_complete,
        lanes.used_full_rebuild,
        lanes.solved_root_count,
        lanes.historical_pass_count,
        lanes.current_rectangle_count,
        lanes.current_scan_cost,
        lanes.current_backend_id,
        config,
        counts,
    )


def _validate_configuration(
    outer_width: int,
    lane_chunk_width: int,
    semantic_width: int,
    repair_root_width: int,
    history_axis_width: int,
    history_pair_width: int,
    current_axis_width: int,
    current_pair_width: int,
) -> None:
    """Validate every shape-affecting choice before executable construction."""

    if outer_width not in _SUPPORTED_OUTER_WIDTHS:
        raise ValueError(
            f"outer_width must be one of {_SUPPORTED_OUTER_WIDTHS}"
        )
    if lane_chunk_width not in _SMALL_WIDTHS or outer_width % lane_chunk_width:
        raise ValueError("lane_chunk_width must be <=8 and divide outer_width")
    if semantic_width not in _SMALL_WIDTHS or semantic_width > lane_chunk_width:
        raise ValueError("semantic_width must be <= lane_chunk_width")
    if repair_root_width != _REPAIR_ROOT_WIDTH:
        raise ValueError("the reviewed repair root width is exactly eight")
    if history_axis_width not in _SMALL_WIDTHS:
        raise ValueError("history_axis_width must be one of 1,2,4,8")
    if history_pair_width not in _PAIR_WIDTHS:
        raise ValueError("history_pair_width must be one or two")
    if current_axis_width not in _SMALL_WIDTHS or current_axis_width > semantic_width:
        raise ValueError("current_axis_width must be <= semantic_width")
    if current_pair_width not in _PAIR_WIDTHS or current_pair_width > semantic_width:
        raise ValueError("current_pair_width must be <= semantic_width and <=2")


def make_parallel_batch_program(
    *,
    outer_width: int,
    mcvp_enabled: bool,
    lane_chunk_width: int | None = None,
    semantic_width: int | None = None,
    repair_root_width: int = 8,
    history_axis_width: int | None = None,
    history_pair_width: int = 1,
    current_axis_width: int | None = None,
    current_pair_width: int = 1,
):
    """Create one static direct batch executable, including profiles beyond N=8."""

    chunk = min(outer_width, 8) if lane_chunk_width is None else lane_chunk_width
    semantic = min(chunk, 2) if semantic_width is None else semantic_width
    history_axis = min(semantic, 4) if history_axis_width is None else history_axis_width
    current_axis = semantic if current_axis_width is None else current_axis_width
    _validate_configuration(
        outer_width,
        chunk,
        semantic,
        repair_root_width,
        history_axis,
        history_pair_width,
        current_axis,
        current_pair_width,
    )
    if not isinstance(mcvp_enabled, bool):
        raise TypeError("mcvp_enabled must be one static Python Boolean")

    def program(carry, selected_action_ids, execution_active):
        return _evaluate_parallel_batch(
            carry,
            selected_action_ids,
            execution_active,
            outer_width=outer_width,
            lane_chunk_width=chunk,
            semantic_width=semantic,
            repair_root_width=repair_root_width,
            history_axis_width=history_axis,
            history_pair_width=history_pair_width,
            current_axis_width=current_axis,
            current_pair_width=current_pair_width,
            mcvp_enabled=mcvp_enabled,
        )

    return jax.jit(program)
