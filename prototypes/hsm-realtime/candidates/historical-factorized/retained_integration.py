"""Private retained-chronology integration and explicit batch scheduling."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
from typing import NamedTuple

import jax
import jax.numpy as jnp


_HERE = Path(__file__).resolve().parent
_RETAINED = _HERE.parent / "chronology-retained" / "chronology_retained.py"


def _load(path: Path, name: str):
    """Load one isolated prototype dependency without editing source paths."""

    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


factorized = _load(_HERE / "factorized.py", "factorized")
adapter = _load(_HERE / "adapter.py", "historical_factorized_adapter")
retained = _load(_RETAINED, "historical_factorized_retained_chronology")


class RetainedHistoricalResult(NamedTuple):
    """Compact historical result paired with the updated opaque state."""

    factorized: object
    state: object
    chronology_exact: jax.Array
    protocol_valid: jax.Array
    solved_root_count: jax.Array


def _prepare_trusted(boundary, request, chronology):
    """Consume a retained result immediately and stop before pair joins."""

    values = adapter._atomic_inputs_from_trusted_chronology(
        boundary, chronology, request
    )
    empty_cut = jnp.zeros((1, factorized.SOURCE_CAPACITY), dtype=jnp.bool_)
    value = adapter._factorized_from_atomic_inputs(values, empty_cut)
    return values.history, value


def _merge_active(base, replacements, slots, slot_active, selected):
    """Scatter compacted scalar-lane results back to one static chunk."""

    lane_axis = jnp.arange(selected.size, dtype=slots.dtype)
    matches = slot_active[:, None] & (slots[:, None] == lane_axis[None, :])
    replacement_slot = jnp.argmax(matches, axis=0)
    gathered = jax.tree.map(lambda leaf: leaf[replacement_slot], replacements)

    def choose(base_leaf, gathered_leaf):
        mask = selected.reshape(selected.shape + (1,) * (base_leaf.ndim - 1))
        return jnp.where(mask, gathered_leaf, base_leaf)

    return jax.tree.map(choose, base, gathered)


def _run_active_lanes(requests, histories, values, base, selected):
    """Serialize only positive valid lanes so batched cond cannot predicate joins."""

    width = selected.size
    count = jnp.sum(selected, dtype=jnp.int32)
    slots = jnp.nonzero(selected, size=width, fill_value=0)[0]
    slot_active = jnp.arange(width, dtype=jnp.int32) < count

    def run_one(inputs):
        lane, run = inputs
        request = jax.tree.map(lambda leaf: leaf[lane], requests)
        history = jax.tree.map(lambda leaf: leaf[lane], histories)
        value = jax.tree.map(lambda leaf: leaf[lane], values)
        fallback = jax.tree.map(lambda leaf: leaf[lane], base)
        return jax.lax.cond(
            run,
            lambda _: adapter._resolve_positive_compiled(
                request,
                history,
                factorized.compile_factorized_history_bucketed(value),
            ),
            lambda _: fallback,
            None,
        )

    replacements = jax.lax.map(run_one, (slots, slot_active))
    return _merge_active(base, replacements, slots, slot_active, selected)


def _resolve_retained_history_chunk(boundaries, requests, states, shape):
    """Resolve one fixed-width chunk without exposing a compilation argument."""

    chronology = retained.compile_chronological_knowledge_retained_batch(
        boundaries, requests, states, shape
    )
    histories, values = jax.vmap(_prepare_trusted)(
        boundaries, requests, chronology
    )
    within, valid = jax.vmap(factorized.factorized_history_status)(values)
    positive = jax.vmap(adapter._has_positive_historical_violation)(
        requests, histories
    )
    base = jax.vmap(adapter._no_family_result)(histories, within, valid)
    selected = valid & positive
    resolved = jax.lax.cond(
        jnp.any(selected),
        lambda _: _run_active_lanes(
            requests, histories, values, base, selected
        ),
        lambda _: base,
        None,
    )
    return RetainedHistoricalResult(
        resolved,
        chronology.state,
        chronology.validity.exact_output,
        chronology.validity.protocol_valid,
        chronology.validity.solved_root_count,
    )


_resolve_retained_history_chunk_jit = jax.jit(
    _resolve_retained_history_chunk, static_argnames=("shape",)
)
