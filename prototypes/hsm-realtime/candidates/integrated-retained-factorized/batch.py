"""PROTOTYPE: direct static batch scheduling for integrated selected play.

The question is whether widths 1, 2, 4, and 8 can share one retained
chronology call while keeping heterogeneous downstream semantic branches out
of an outer ``vmap``.  This first implementation compacts chronology-exact
lanes on device, visits the compact slots with scalar ``lax.map`` branches,
and atomically adopts each proposed chronology state only after its complete
selected fold validates.

Inactive lanes remain explicit and keep their input carry.  They must still
contain canonical five-player lane/state values because the current retained
batch chronology Interface has no active-mask parameter and prepares every
static lane before downstream compaction.
"""

from __future__ import annotations

import hashlib
import importlib.util
import sys
from pathlib import Path
from typing import NamedTuple

import jax
import jax.numpy as jnp

from obl.obl_train.conventions.h_group.solver.plan_compilation import (
    knowledge_frame_id,
)
from obl.obl_train.conventions.h_group.solver.vocabulary import (
    KnowledgeFrameKind,
)

_HERE = Path(__file__).resolve().parent
_INTEGRATED_PATH = _HERE / "integrated.py"
_CHRONOLOGY_PATH = _HERE.parent / "chronology-retained" / "chronology_retained.py"
_EXPECTED_HASHES = {
    _INTEGRATED_PATH: "a2b8fc188887797b4e67177cf86826e6512e07cc7ca9316b877cfa7bb57dc465",
    _CHRONOLOGY_PATH: "30ea51a3ebcf0e754040284c0e27184b58710f1b3d74529a8e71245e817c540d",
}
_EXPECTED_MODULE_PATHS = {
    "integrated_retained_factorized_history": (
        _HERE.parent / "historical-factorized" / "retained_integration.py"
    ),
    "factorized": _HERE.parent / "historical-factorized" / "factorized.py",
    "historical_factorized_adapter": (
        _HERE.parent / "historical-factorized" / "adapter.py"
    ),
    "historical_factorized_retained_chronology": _CHRONOLOGY_PATH,
    "integrated_retained_current_action": (
        _HERE.parent / "integrated-dense-engine" / "current_action.py"
    ),
    "integrated_retained_sparse_backend": (
        _HERE.parent / "sparse-rectangle-backend" / "backend.py"
    ),
    "integrated_private_final_streaming": (
        _HERE.parent / "final-streaming-classifier" / "streaming_classifier.py"
    ),
}
_SUPPORTED_WIDTHS = (1, 2, 4, 8)

FAIL_REQUEST_ACTION = jnp.uint16(1 << 0)
FAIL_PROTOCOL = jnp.uint16(1 << 1)
FAIL_CHRONOLOGY = jnp.uint16(1 << 2)
FAIL_ACCEPTED = jnp.uint16(1 << 3)
FAIL_HISTORICAL = jnp.uint16(1 << 4)
FAIL_CURRENT = jnp.uint16(1 << 5)
FAIL_COMPACT = jnp.uint16(1 << 6)
FAIL_PLAN = jnp.uint16(1 << 7)
FAIL_FINAL = jnp.uint16(1 << 8)
FAIL_INTERNAL_OTHER = jnp.uint16(1 << 15)


def _load(path: Path, name: str):
    """Load one frozen sibling prototype without changing import paths."""

    if name in sys.modules:
        existing = sys.modules[name]
        loaded_file = getattr(existing, "__file__", None)
        if loaded_file is None:
            raise ImportError(f"module name {name} has no source path")
        loaded = Path(loaded_file).resolve()
        if loaded != path.resolve():
            raise ImportError(f"module name {name} already owns {loaded}")
        return existing
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load prototype dependency {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _verify_dependencies() -> None:
    """Fail import when the reviewed scalar or chronology coordinate drifts."""

    mismatches = []
    for path, expected in _EXPECTED_HASHES.items():
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        if actual != expected:
            mismatches.append(f"{path.name}: expected {expected}, got {actual}")
    if mismatches:
        raise ImportError("batch prototype dependency drift: " + "; ".join(mismatches))


def _reject_wrong_preloads() -> None:
    """Reject transitive dynamic-import names already owned by another path."""

    for name, expected in _EXPECTED_MODULE_PATHS.items():
        existing = sys.modules.get(name)
        if existing is None:
            continue
        loaded_file = getattr(existing, "__file__", None)
        if loaded_file is None:
            raise ImportError(f"module name {name} has no source path")
        loaded = Path(loaded_file).resolve()
        if loaded != expected.resolve():
            raise ImportError(f"module name {name} already owns {loaded}")


_verify_dependencies()
_reject_wrong_preloads()
integrated = _load(_INTEGRATED_PATH, "integrated_retained_factorized_batch_scalar")
retained = integrated.historical.retained


class BatchSelectedCarry(NamedTuple):
    """Workflow-owned pairing of canonical lane archives and opaque states."""

    lanes: object
    retained: object


class BatchSelectedResult(NamedTuple):
    """Exact lane results, adopted carry, and fail-closed schedule evidence."""

    follows: jax.Array
    violates: jax.Array
    valid_input: jax.Array
    next_carry: BatchSelectedCarry
    failure_bits: jax.Array
    execution_active: jax.Array
    request_action_valid: jax.Array
    semantic_scheduled: jax.Array
    protocol_valid: jax.Array
    chronology_exact: jax.Array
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


class _LaneSemanticResult(NamedTuple):
    """Small downstream result emitted by one compact scalar work slot."""

    follows: jax.Array
    violates: jax.Array
    valid_input: jax.Array
    accepted_complete: jax.Array
    historical_valid: jax.Array
    historical_complete: jax.Array
    current_complete: jax.Array
    compact_complete: jax.Array
    plan_complete: jax.Array
    final_complete: jax.Array
    historical_pass_count: jax.Array


def _batch_width(values, name: str) -> int:
    """Return and validate one supported static leading width."""

    leaves = jax.tree_util.tree_leaves(values)
    if not leaves or any(leaf.ndim < 1 for leaf in leaves):
        raise ValueError(f"{name} must be a nonempty batched pytree")
    width = leaves[0].shape[0]
    if width not in _SUPPORTED_WIDTHS:
        raise ValueError(f"batch width must be one of {_SUPPORTED_WIDTHS}, got {width}")
    if any(leaf.shape[0] != width for leaf in leaves):
        raise ValueError(f"{name} leaves must share leading width {width}")
    return width


def _validate_inputs(carry, selected_action_ids, execution_active) -> int:
    """Check only static API shapes and dtypes before tracing semantic work."""

    width = _batch_width(carry.lanes, "carry.lanes")
    if _batch_width(carry.retained, "carry.retained") != width:
        raise ValueError("lane and retained-state widths differ")
    if selected_action_ids.shape != (width,):
        raise ValueError("selected_action_ids must have shape [batch]")
    if execution_active.shape != (width,):
        raise ValueError("execution_active must have shape [batch]")
    if not jnp.issubdtype(selected_action_ids.dtype, jnp.integer):
        raise TypeError("selected_action_ids must have an integer dtype")
    if execution_active.dtype != jnp.bool_:
        raise TypeError("execution_active must have Boolean dtype")
    return width


def initialize_batch_carry(lanes) -> BatchSelectedCarry:
    """Create boundary-zero opaque retained states for a supported lane batch.

    Args:
        lanes: Canonical boundary-zero lane pytree with leading width 1, 2, 4,
            or 8.

    Returns:
        The workflow pairing of the original lanes and fresh retained states.
    """

    _batch_width(lanes, "lanes")
    states = jax.vmap(integrated.initialize_state)(lanes)
    return BatchSelectedCarry(lanes, states)


def _empty_semantic_result() -> _LaneSemanticResult:
    """Return the scalar fail-closed value for an unscheduled work slot."""

    false = jnp.asarray(False)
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
        jnp.asarray(0, dtype=jnp.int32),
    )


def _evaluate_semantics(boundary, request, chronology, selected_action_id):
    """Run one compiler-owned downstream path from batched chronology."""

    adapter = integrated.historical.adapter
    atomic = adapter._atomic_inputs_from_trusted_chronology(
        boundary, chronology, request
    )
    mistaken = integrated._resolve_mistaken_fast(request, atomic)
    semantics = integrated._PreparedSemanticState(
        chronology,
        atomic.history,
        atomic.context,
        mistaken,
        atomic.accepted_complete,
    )
    current, compact, compact_fit = integrated._compile_current(
        boundary, request, semantics, selected_action_id
    )
    frame_id = knowledge_frame_id(
        request.target_boundary,
        request.perspective_player,
        boundary.replay.num_players,
        KnowledgeFrameKind.ONTIC,
    )
    plan_complete = integrated._capacity_fit(semantics, current, compact_fit)
    fold = integrated._classify_current_streaming(
        compact,
        semantics.context,
        frame_id,
        selected_action_id,
        plan_complete,
    )
    return _LaneSemanticResult(
        fold.final_follow,
        fold.final_violation,
        fold.valid_input,
        semantics.accepted_complete,
        mistaken.valid_input,
        mistaken.within_capacity & mistaken.valid_input,
        current.current_complete_fit,
        compact_fit,
        plan_complete,
        fold.valid_input,
        mistaken.pass_count,
    )


def _run_compacted_semantics(boundaries, requests, chronology, actions, selected):
    """Visit compact live lanes with scalar branches and scatter by lane ID."""

    width = selected.shape[0]
    count = jnp.sum(selected, dtype=jnp.int32)
    slots = jnp.nonzero(selected, size=width, fill_value=0)[0]
    slot_active = jnp.arange(width, dtype=jnp.int32) < count

    def run_one(inputs):
        lane_id, run = inputs
        values = jax.tree.map(
            lambda leaf: leaf[lane_id],
            (boundaries, requests, chronology, actions),
        )
        return jax.lax.cond(
            run,
            lambda _: _evaluate_semantics(*values),
            lambda _: _empty_semantic_result(),
            None,
        )

    compact = jax.lax.map(run_one, (slots, slot_active))
    targets = jnp.where(slot_active, slots, width)
    return jax.tree.map(
        lambda leaf: jnp.zeros((width,), dtype=leaf.dtype)
        .at[targets]
        .set(leaf, mode="drop"),
        compact,
    )


def _adopt_states(valid, proposed, previous):
    """Select complete proposed states without partially adopting failures."""

    return jax.tree.map(
        lambda new, old: jnp.where(
            valid.reshape(valid.shape + (1,) * (new.ndim - 1)), new, old
        ),
        proposed,
        previous,
    )


def _failure_bits(active, action_valid, chronology, semantics, valid):
    """Encode stage-local reasons and guarantee a bit for every active failure."""

    validity = chronology.validity
    bits = jnp.zeros(active.shape, dtype=jnp.uint16)
    chronology_ready = active & action_valid
    projection_ready = chronology_ready & validity.protocol_valid
    downstream = projection_ready & validity.exact_output

    def mark(values, enabled, failed, bit):
        return values | jnp.where(enabled & failed, bit, jnp.uint16(0))

    bits = mark(bits, active, ~action_valid, FAIL_REQUEST_ACTION)
    bits = mark(bits, chronology_ready, ~validity.protocol_valid, FAIL_PROTOCOL)
    bits = mark(bits, projection_ready, ~validity.exact_output, FAIL_CHRONOLOGY)
    bits = mark(bits, downstream, ~semantics.accepted_complete, FAIL_ACCEPTED)
    history_ready = downstream & semantics.accepted_complete
    bits = mark(bits, history_ready, ~semantics.historical_complete, FAIL_HISTORICAL)
    current_ready = history_ready & semantics.historical_complete
    bits = mark(bits, current_ready, ~semantics.current_complete, FAIL_CURRENT)
    compact_ready = current_ready & semantics.current_complete
    bits = mark(bits, compact_ready, ~semantics.compact_complete, FAIL_COMPACT)
    plan_ready = compact_ready & semantics.compact_complete
    bits = mark(bits, plan_ready, ~semantics.plan_complete, FAIL_PLAN)
    final_ready = plan_ready & semantics.plan_complete
    bits = mark(bits, final_ready, ~semantics.final_complete, FAIL_FINAL)
    unexplained = active & ~valid & (bits == 0)
    return bits | jnp.where(unexplained, FAIL_INTERNAL_OTHER, jnp.uint16(0))


def evaluate_selected_action_batch(
    carry,
    selected_action_ids,
    execution_active,
    *,
    mcvp_enabled: bool = False,
) -> BatchSelectedResult:
    """Evaluate one exact static batch without vmapping the scalar wrapper.

    Args:
        carry: Canonical lane archives paired with compiler-produced retained
            states. Every leaf has static leading width 1, 2, 4, or 8.
        selected_action_ids: One canonical selected action per lane.
        execution_active: The caller's ``workflow_active &
            authority_prevalid`` mask. Inactive lanes must still be canonical.
        mcvp_enabled: Executable-wide static MCVP writer profile.

    Returns:
        Fail-closed lane results and a carry whose retained state is adopted
        only for complete valid evaluations. Archive advancement remains the
        workflow Adapter's subsequent atomic operation.

    Raises:
        TypeError: If action or activity dtypes are unsupported.
        ValueError: If batch shapes or static widths are unsupported.
    """

    _validate_inputs(carry, selected_action_ids, execution_active)

    def prepare(lane):
        return integrated._request_and_boundary(lane, mcvp_enabled=mcvp_enabled)

    requests, boundaries = jax.vmap(prepare)(carry.lanes)
    chronology = retained.compile_chronological_knowledge_retained_batch(
        boundaries, requests, carry.retained, integrated._SHAPE
    )
    request_action_valid = (
        boundaries.active
        & (selected_action_ids >= 0)
        & (selected_action_ids < requests.noop_action_id)
    )
    semantic_scheduled = (
        execution_active
        & request_action_valid
        & chronology.validity.protocol_valid
        & chronology.validity.exact_output
    )
    semantics = _run_compacted_semantics(
        boundaries,
        requests,
        chronology,
        selected_action_ids,
        semantic_scheduled,
    )
    valid = semantic_scheduled & semantics.valid_input
    adopted = _adopt_states(valid, chronology.state, carry.retained)
    next_carry = BatchSelectedCarry(carry.lanes, adopted)
    failure_bits = _failure_bits(
        execution_active,
        request_action_valid,
        chronology,
        semantics,
        valid,
    )
    return BatchSelectedResult(
        jnp.where(valid, semantics.follows, False),
        jnp.where(valid, semantics.violates, False),
        valid,
        next_carry,
        failure_bits,
        execution_active,
        execution_active & request_action_valid,
        semantic_scheduled,
        execution_active & chronology.validity.protocol_valid,
        execution_active & chronology.validity.exact_output,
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
    )


evaluate_selected_action_batch_jit = jax.jit(
    evaluate_selected_action_batch,
    static_argnames=("mcvp_enabled",),
)
