"""Atomic retained/factorized five-player selected-action prototype.

This research-only module composes three independently developed prototype
pieces behind one narrow input surface.  Callers provide only the canonical
archive lane, the selected action, and an opaque retained chronology state.
Accepted-history capacity, Source preparation, Mistaken Action resolution,
physical context, and the selected plan are all derived inside the call.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
from typing import NamedTuple

import jax
import jax.numpy as jnp

from obl.obl_train.conventions.h_group.history.interpretation import (
    prepare_current_action,
)
from obl.obl_train.conventions.h_group.replay import CanonicalReplay
from obl.obl_train.conventions.h_group.rules.clues.licenses import (
    clue_action_license_capacity,
)
from obl.obl_train.conventions.h_group.solver.capacities import (
    selected_runtime_shape,
)
from obl.obl_train.conventions.h_group.solver.plan_compilation import (
    knowledge_frame_id,
)
from obl.obl_train.conventions.h_group.solver.solve import _prepare_action_plan
from obl.obl_train.conventions.h_group.solver.vocabulary import (
    KnowledgeFrameKind,
)


_HERE = Path(__file__).resolve().parent
_CANDIDATES = _HERE.parent
_SHAPE = selected_runtime_shape(5)
_REPLAY = CanonicalReplay()


def _load(path: Path, name: str):
    """Load one sibling prototype once without changing import paths."""

    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load prototype dependency {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


historical = _load(
    _CANDIDATES / "historical-factorized" / "retained_integration.py",
    "integrated_retained_factorized_history",
)
current_action = _load(
    _CANDIDATES / "integrated-dense-engine" / "current_action.py",
    "integrated_retained_current_action",
)
sparse_backend = _load(
    _CANDIDATES / "sparse-rectangle-backend" / "backend.py",
    "integrated_retained_sparse_backend",
)
final_streaming = _load(
    _CANDIDATES / "final-streaming-classifier" / "streaming_classifier.py",
    "integrated_private_final_streaming",
)

_AXIS_SCAN_COST_LIMIT = 512


class IntegratedSelectedResult(NamedTuple):
    """Exact selected result, retained state, and fail-closed evidence."""

    follows: jax.Array
    violates: jax.Array
    valid_input: jax.Array
    state: object
    protocol_valid: jax.Array
    chronology_exact: jax.Array
    accepted_complete: jax.Array
    historical_valid: jax.Array
    current_complete: jax.Array
    compact_complete: jax.Array
    used_full_rebuild: jax.Array
    solved_root_count: jax.Array
    historical_pass_count: jax.Array


class _PreparedSemanticState(NamedTuple):
    """Internal same-coordinate values shared by history and current action."""

    chronology: object
    history: object
    context: object
    mistaken: object
    accepted_complete: jax.Array


def _pack_route_once(route, rows, masks, capacity: int):
    """Pack one family after one global scan, not one scan per root."""

    root_count = historical.factorized.ROOT_CAPACITY
    total = root_count * capacity
    root_ok = (rows >= 0) & (rows < root_count)
    selected = route & root_ok
    count = jnp.sum(selected, dtype=jnp.int32)
    ids = jnp.nonzero(selected, size=total, fill_value=0)[0]
    live = jnp.arange(total, dtype=jnp.int32) < count
    selected_root = jnp.where(live, rows[ids], root_count)
    key = selected_root * (route.size + 1) + ids
    order = jnp.argsort(key, stable=True)
    sorted_ids = ids[order]
    sorted_live = live[order]
    sorted_root = selected_root[order]
    full_counts = (
        jnp.zeros((root_count,), dtype=jnp.int32)
        .at[jnp.where(root_ok, rows, root_count)]
        .add(selected.astype(jnp.int32), mode="drop")
    )
    starts = jnp.cumsum(full_counts) - full_counts
    safe_root = jnp.clip(sorted_root, 0, root_count - 1)
    position = jnp.arange(total, dtype=jnp.int32) - starts[safe_root]
    slot_ok = sorted_live & (sorted_root < root_count) & (position < capacity)
    target_root = jnp.where(slot_ok, sorted_root, root_count)
    target_slot = jnp.clip(position, 0, capacity - 1)
    valid = jnp.zeros((root_count, capacity), dtype=jnp.bool_).at[
        target_root, target_slot
    ].set(slot_ok, mode="drop")
    packed_masks = jnp.zeros(
        (root_count, capacity, masks.shape[1]), dtype=jnp.uint32
    ).at[target_root, target_slot].set(
        jnp.where(slot_ok[:, None], masks[sorted_ids], jnp.uint32(0)),
        mode="drop",
    )
    return valid, packed_masks, full_counts <= capacity


def _pack_routes_streaming(routes, rows, masks, license_count):
    """Pack all four families in one pass over the canonical live prefix."""

    factorized = historical.factorized
    root_count = factorized.ROOT_CAPACITY
    family_count = 4
    offsets = jnp.asarray((0, 1, 2, 7), dtype=jnp.int32)
    capacities = jnp.asarray((1, 1, 5, 34), dtype=jnp.int32)
    route_matrix = jnp.stack(
        (routes.focused, routes.finesse, routes.two_save, routes.good_touch),
        axis=1,
    )
    initial = (
        jnp.zeros((root_count, family_count), dtype=jnp.int32),
        jnp.zeros((root_count, 41), dtype=jnp.bool_),
        jnp.zeros((root_count, 41, masks.shape[1]), dtype=jnp.uint32),
    )

    def add(index, carry):
        counts, valid, packed = carry
        route = route_matrix[index]
        family = jnp.argmax(route).astype(jnp.int32)
        root = rows[index].astype(jnp.int32)
        active = jnp.any(route) & (root >= 0) & (root < root_count)
        safe_root = jnp.clip(root, 0, root_count - 1)
        position = counts[safe_root, family]
        fits = active & (position < capacities[family])
        target_root = jnp.where(fits, root, root_count)
        target_slot = jnp.where(fits, offsets[family] + position, 41)
        valid = valid.at[target_root, target_slot].set(True, mode="drop")
        packed = packed.at[target_root, target_slot].set(
            masks[index], mode="drop"
        )
        count_root = jnp.where(active, root, root_count)
        counts = counts.at[count_root, family].add(
            active.astype(jnp.int32), mode="drop"
        )
        return counts, valid, packed

    rectangle_limit = jnp.clip(
        license_count.astype(jnp.int32) * 5, 0, rows.size
    )
    counts, valid, packed = jax.lax.fori_loop(
        0, rectangle_limit, add, initial
    )
    fits = counts <= capacities[None, :]
    return (
        (valid[:, 0:1], packed[:, 0:1], fits[:, 0]),
        (valid[:, 1:2], packed[:, 1:2], fits[:, 1]),
        (valid[:, 2:7], packed[:, 2:7], fits[:, 2]),
        (valid[:, 7:41], packed[:, 7:41], fits[:, 3]),
    )


def _factorized_history_fast(atomic, disabled_by_cut):
    """Build the reviewed factor IR with linear global family packing."""

    adapter = historical.adapter
    factorized = historical.factorized
    history = atomic.history
    context = atomic.context
    plan = history.plan
    ir = adapter.normalizer.normalize_action_license_rectangles(
        plan.action_licenses,
        plan.physical_predicate_sets,
        plan.action_licenses.valid,
        context.frontier_valid,
        context.frontier_cards,
        context.identity_domains,
        context.card_valid,
        context.satisfiable,
    )
    sets = adapter._set_semantics(plan)
    guarded_pairs_ok = adapter._guarded_pair_certificate(plan, sets)
    routes = adapter._license_routes(plan, history.historical_roots, ir, sets)
    rectangle_rows = plan.action_licenses.root_boundary[
        ir.rectangle_license_id.astype(jnp.int32)
    ].astype(jnp.int32)
    families = _pack_routes_streaming(
        routes,
        rectangle_rows,
        ir.axis_masks,
        plan.action_licenses.count,
    )
    ordinary = adapter._source_interpretations(plan, history, context)
    ordinary_valid, ordinary_boxes, source_focus, source_output_ok = ordinary
    source_map = history.source_by_transition[: factorized.ROOT_CAPACITY]
    descriptor_valid, descriptor_masks = adapter._assemble_descriptors(
        families, source_map, ordinary_valid, ordinary_boxes
    )
    roots = history.historical_roots
    root_fit, frames_ok = adapter._root_fit_and_frames(plan, roots)
    root_is_play = roots.valid & (roots.action_id >= 4) & (roots.action_id < 8)
    ranks_ok = jnp.all(jnp.stack(tuple(item[2] for item in families)))
    source_license_ok = adapter._source_license_certificate(
        plan, roots, atomic.played_stable_card, root_is_play
    )
    accepted_safe = adapter.historical_dense.accepted_plan_source_guard_certificate(
        history
    )
    tail_mask = jnp.uint32(factorized.LAST_WORD_MASK)
    base_tail = (context.base_words[-1] & ~tail_mask) == 0
    played_valid = jnp.all(
        ~roots.valid
        | jnp.where(
            root_is_play,
            (atomic.played_stable_card >= 0) & (atomic.played_stable_card < 50),
            atomic.played_stable_card == -1,
        )
    )
    ir_valid = (
        ir.valid_input & sets.valid_input & routes.valid_input & ranks_ok
        & guarded_pairs_ok & source_output_ok & source_license_ok & frames_ok
        & played_valid & atomic.coordinate_valid
    )
    return factorized.FactorizedHistory(
        context.base_words,
        descriptor_valid,
        descriptor_masks,
        routes.scalar,
        source_map,
        plan.sources.valid,
        plan.sources.literal,
        plan.sources.source_transition_index,
        plan.sources.available_from_boundary,
        source_focus,
        roots.valid,
        root_is_play,
        roots.pre_action_boundary,
        atomic.played_stable_card,
        root_fit,
        disabled_by_cut,
        accepted_safe,
        atomic.accepted_complete,
        context.valid_input & base_tail,
        ir_valid,
    )


def _compile_one_root_hybrid(inputs):
    """Choose exact axis or pair compilation from bounded mask scan cost."""

    valid, masks = inputs
    factorized = historical.factorized
    count = jnp.sum(valid, dtype=jnp.int32)
    ids = jnp.nonzero(
        valid, size=factorized.PRIMITIVE_RANK, fill_value=0
    )[0]
    compact_valid = (
        jnp.arange(factorized.PRIMITIVE_RANK, dtype=jnp.int32) < count
    )
    compact_masks = jnp.where(
        compact_valid[:, None], masks[ids], jnp.uint32(0)
    )
    compact_groups = factorized._FAMILY_BY_SLOT[ids]
    widths = jax.lax.population_count(compact_masks).astype(jnp.int32)
    scan_cost = jnp.sum(
        jnp.where(compact_valid[:, None], jnp.minimum(widths, 25 - widths), 0),
        dtype=jnp.int32,
    )

    def axis(_):
        result = sparse_backend.compile_axis_bitset_stream(
            compact_valid,
            compact_groups,
            compact_masks,
            group_count=factorized.FAMILY_COUNT,
        )
        return result.words, result.valid_input

    def pair(_):
        return factorized._compile_one_root_bucketed((valid, masks)), jnp.asarray(True)

    return jax.lax.cond(
        scan_cost <= _AXIS_SCAN_COST_LIMIT, axis, pair, None
    )


def _compile_factorized_hybrid(value):
    """Compile all roots with an exact scan-cost-routed backend."""

    factorized = historical.factorized
    factorized._check_shapes(value)
    families, backend_valid = jax.lax.map(
        _compile_one_root_hybrid,
        (value.descriptor_valid, value.descriptor_axis_masks),
    )
    compiled = factorized._finish_compilation(value, families)
    return compiled._replace(
        valid_input=compiled.valid_input & jnp.all(backend_valid)
    )


def _resolve_prepared_hybrid(request, history, value):
    """Guard exact hybrid family compilation behind complete IR status."""

    factorized = historical.factorized
    adapter = historical.adapter
    within, valid = factorized.factorized_history_status(value)
    positive = adapter._has_positive_historical_violation(request, history)
    return jax.lax.cond(
        valid & positive,
        lambda _: adapter._resolve_positive_compiled(
            request, history, _compile_factorized_hybrid(value)
        ),
        lambda _: adapter._no_family_result(history, within, valid),
        None,
    )


def _empty_mistaken_result(atomic):
    """Return exact no-proof state after cheap complete-plan certificates."""

    adapter = historical.adapter
    roots = atomic.history.historical_roots
    root_fit, frames_ok = adapter._root_fit_and_frames(
        atomic.history.plan, roots
    )
    within = jnp.all(~roots.valid | root_fit)
    accepted_safe = adapter.historical_dense.accepted_plan_source_guard_certificate(
        atomic.history
    )
    valid = (
        within & frames_ok & accepted_safe & atomic.accepted_complete
        & atomic.coordinate_valid
    )
    return adapter._no_family_result(atomic.history, within, valid)


def _resolve_mistaken_fast(request, atomic):
    """Skip all factor IR work when the complete accepted plan has no proof."""

    positive = historical.adapter._has_positive_historical_violation(
        request, atomic.history
    )

    def resolve(_):
        empty_cut = jnp.zeros(
            (1, historical.factorized.SOURCE_CAPACITY), dtype=jnp.bool_
        )
        value = _factorized_history_fast(atomic, empty_cut)
        return _resolve_prepared_hybrid(request, atomic.history, value)

    return jax.lax.cond(
        positive, resolve, lambda _: _empty_mistaken_result(atomic), None
    )


def initialize_state(lane):
    """Create the opaque boundary-zero chronology state for one lane."""

    return historical.retained.empty_retained_chronology_state(
        lane.archive.generation_id, _SHAPE
    )


def _request_and_boundary(lane, *, mcvp_enabled: bool):
    """Prepare the exact current-actor observer coordinate."""

    target = lane.archive.transition_count.astype(jnp.int16)
    request = _REPLAY.selected_evaluation_request(
        lane.archive,
        boundary=target,
        perspective_player=lane.archive.current_player[target].astype(jnp.int8),
        mcvp_enabled=mcvp_enabled,
    )
    return request, _REPLAY.prepare(lane.archive, request)


def _prepare_semantics(boundary, request, state):
    """Compile retained chronology and exact factorized Mistaken semantics."""

    chronology = historical.retained.compile_chronological_knowledge_retained(
        boundary, request, state, _SHAPE
    )
    atomic = historical.adapter._atomic_inputs_from_trusted_chronology(
        boundary, chronology, request
    )
    mistaken = _resolve_mistaken_fast(request, atomic)
    return _PreparedSemanticState(
        chronology,
        atomic.history,
        atomic.context,
        mistaken,
        atomic.accepted_complete,
    )


def _compile_current(
    boundary, request, semantics, selected_action_id
):
    """Compile and compact the selected current action from shared semantics."""

    disabled = semantics.mistaken.resolution.disabled_sources
    compilation = semantics.chronology.compilation
    prepared = prepare_current_action(
        boundary,
        compilation,
        request,
        semantics.history,
        disabled,
    )
    current = current_action.compile_current_action_with_fit(
        boundary,
        compilation,
        request,
        prepared,
        selected_action_id,
    )
    compact, compact_fit = _prepare_action_plan(
        current.finalized.plan,
        root_boundary=request.target_boundary,
        selected_action_id=selected_action_id,
        disabled_sources=disabled,
        license_row_capacity=clue_action_license_capacity(5, 4),
        physical_predicate_width=4,
    )
    return current, compact, compact_fit


def _capacity_fit(semantics, current, compact_fit):
    """Conjoin every internally derived exactness and capacity premise."""

    chronology = semantics.chronology.validity
    mistaken = semantics.mistaken
    all_false = historical.adapter.historical_dense.plan_all_false_certificate(
        current.finalized.plan
    )
    return (
        chronology.exact_output
        & chronology.protocol_valid
        & semantics.accepted_complete
        & mistaken.within_capacity
        & mistaken.valid_input
        & current.current_complete_fit
        & compact_fit
        & all_false
    )


def _adopt_state(valid, candidate, previous):
    """Commit the opaque chronology carry only after full-path validation."""

    return jax.tree.map(
        lambda new, old: jnp.where(valid, new, old), candidate, previous
    )


def _classify_current_streaming(
    plan, context, frame_id, selected_action_id, capacity_fit
):
    """Run reviewed compact fold algebra on compiler-owned current rows."""

    classifier = historical.adapter.selected_classifier
    enabled, semantic_valid = classifier._license_semantic_gate(
        plan, frame_id, selected_action_id
    )
    gates = final_streaming._LicenseGates(enabled, semantic_valid)
    program = final_streaming._compile_fast_program(plan, context, gates)
    valid = (
        context.valid_input
        & classifier._context_is_canonical(context)
        & (context.frame_id == frame_id)
        & capacity_fit
        & program.valid_input
    )

    def classify(_):
        def physical(__):
            return jax.lax.cond(
                program.scan_cost <= final_streaming._AXIS_SCAN_COST_LIMIT,
                lambda ___: final_streaming._axis_stream_fold(
                    program, context, valid
                ),
                lambda ___: final_streaming._pair_fold(
                    program, context, valid
                ),
                None,
            )

        return jax.lax.cond(
            program.rectangle_count == 0,
            lambda __: final_streaming._scalar_fold(program, context, valid),
            physical,
            None,
        )

    return jax.lax.cond(
        valid,
        classify,
        lambda _: final_streaming._invalid_fold(),
        None,
    )


def evaluate_selected_action(
    lane, selected_action_id, state, *, mcvp_enabled: bool = False
) -> IntegratedSelectedResult:
    """Evaluate one complete selected action through the atomic prototype."""

    request, boundary = _request_and_boundary(
        lane, mcvp_enabled=mcvp_enabled
    )
    semantics = _prepare_semantics(boundary, request, state)
    current, compact, compact_fit = _compile_current(
        boundary, request, semantics, selected_action_id
    )
    frame_id = knowledge_frame_id(
        request.target_boundary,
        request.perspective_player,
        boundary.replay.num_players,
        KnowledgeFrameKind.ONTIC,
    )
    fold = _classify_current_streaming(
        compact,
        semantics.context,
        frame_id,
        selected_action_id,
        _capacity_fit(semantics, current, compact_fit),
    )
    validity = semantics.chronology.validity
    next_state = _adopt_state(
        fold.valid_input, semantics.chronology.state, state
    )
    return IntegratedSelectedResult(
        fold.final_follow,
        fold.final_violation,
        fold.valid_input,
        next_state,
        validity.protocol_valid,
        validity.exact_output,
        semantics.accepted_complete,
        semantics.mistaken.valid_input,
        current.current_complete_fit,
        compact_fit,
        validity.used_full_rebuild,
        validity.solved_root_count,
        semantics.mistaken.pass_count,
    )


evaluate_selected_action_jit = jax.jit(
    evaluate_selected_action, static_argnames=("mcvp_enabled",)
)
