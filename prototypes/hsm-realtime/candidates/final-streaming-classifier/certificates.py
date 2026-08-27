"""PROTOTYPE: fail-closed current-writer provenance certificates.

This module deliberately recognizes only the reviewed five-player current
writer.  More expressive Decision, Guard, required-Source, or Formula inputs
are unsupported and receive no semantic answer.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import NamedTuple

import jax
import jax.numpy as jnp

from obl.obl_train.conventions.h_group.replay.limits import (
    MAX_CARDS,
    MAX_TRANSITIONS,
    NUM_IDENTITIES,
    STANDARD_IDENTITY_COPY_COUNTS,
)
from obl.obl_train.conventions.h_group.rules.meaning import Classifier
from obl.obl_train.conventions.h_group.solver.limits import (
    MAX_PHYSICAL_PREDICATE_ATOMS,
    MAX_PHYSICAL_PREDICATE_CLAUSES,
)
from obl.obl_train.conventions.h_group.solver.plan_compilation import (
    knowledge_frame_id,
)
from obl.obl_train.conventions.h_group.solver.vocabulary import (
    KnowledgeFrameKind,
    LicenseKind,
    NUM_CLASSIFIERS,
    PhysicalPredicatePolarity,
)

_HERE = Path(__file__).resolve().parent
_CANDIDATES = _HERE.parent
_FULL = jnp.uint32((1 << NUM_IDENTITIES) - 1)
_COPY_COUNTS = jnp.asarray(STANDARD_IDENTITY_COPY_COUNTS, dtype=jnp.int8)
_IDENTITY_BITS = jnp.left_shift(
    jnp.uint32(1), jnp.arange(NUM_IDENTITIES, dtype=jnp.uint32)
)
SELECTED_LICENSE_CAPACITY = 181
MAX_CURRENT_RECTANGLES = 180


def _load_module(name: str, path: Path):
    """Load one reviewed sibling prototype without package mutation."""

    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load prototype dependency {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


dense_mask = _load_module(
    "final_streaming_certificate_dense_mask",
    _CANDIDATES / "dense-physical-mask" / "dense_mask.py",
)
historical_dense = _load_module(
    "final_streaming_certificate_history",
    _CANDIDATES / "integrated-dense-engine" / "historical_dense.py",
)


class CurrentWriterCoordinate(NamedTuple):
    """Collision-free selected-request coordinate copied by every stage."""

    generation_id: jax.Array
    target_boundary: jax.Array
    evidence_boundary: jax.Array
    perspective_player: jax.Array
    frame_id: jax.Array
    num_players: jax.Array
    hand_size: jax.Array
    action_count: jax.Array
    noop_action_id: jax.Array
    mcvp_enabled: jax.Array


class CurrentWriterProvenance(NamedTuple):
    """Same-request context, Source-stage, and capacity evidence."""

    request: CurrentWriterCoordinate
    context_stage: CurrentWriterCoordinate
    source_stage: CurrentWriterCoordinate
    capacity_stage: CurrentWriterCoordinate
    evidence_domains: jax.Array
    evidence_card_valid: jax.Array
    derived_frontier_domains: jax.Array
    derived_residual_copy_counts: jax.Array
    raw_sources: object
    source_by_transition: jax.Array
    disabled_sources: jax.Array
    source_graph_built_through: jax.Array
    context_exact_fit: jax.Array
    accepted_plan_fit: jax.Array
    first_source_graph_fit: jax.Array
    mistaken_fixed_point_fit: jax.Array
    final_source_graph_fit: jax.Array
    current_compile_fit: jax.Array
    compaction_exact: jax.Array
    selected_raw_count: jax.Array
    direct_predicate_width: jax.Array


def coordinate_from_boundary(boundary, request, frame_id) -> CurrentWriterCoordinate:
    """Derive one request coordinate from the observer-safe replay boundary."""

    replay = boundary.replay
    return CurrentWriterCoordinate(
        replay.generation_id,
        request.target_boundary,
        request.evidence_boundary,
        request.perspective_player,
        frame_id,
        replay.num_players,
        replay.hand_size,
        request.action_count,
        request.noop_action_id,
        jnp.asarray(request.mcvp_enabled, dtype=jnp.bool_),
    )


def evidence_from_boundary(boundary):
    """Return birth-masked evidence domains and their canonical valid axis."""

    card_valid = boundary.replay.card_birth_boundary >= 0
    domains = jnp.where(
        card_valid,
        boundary.replay.card_identity_mask,
        jnp.uint32(0),
    )
    return domains, card_valid


def _require_array(name, value, shape, *, dtype=None, integer=False):
    """Reject one incompatible static input geometry while tracing."""

    if value.shape != shape:
        raise ValueError(f"{name} has shape {value.shape}, expected {shape}")
    if dtype is not None and value.dtype != dtype:
        raise ValueError(f"{name} has dtype {value.dtype}, expected {dtype}")
    if integer and not jnp.issubdtype(value.dtype, jnp.integer):
        raise ValueError(f"{name} must have an integer dtype")


def _check_coordinate(name, coordinate):
    """Validate static scalar shapes and numeric kinds for one coordinate."""

    dtypes = {
        "generation_id": jnp.uint32,
        "target_boundary": jnp.int16,
        "evidence_boundary": jnp.int16,
        "perspective_player": jnp.int8,
        "frame_id": jnp.int32,
        "num_players": jnp.int8,
        "hand_size": jnp.int8,
        "action_count": jnp.int8,
        "noop_action_id": jnp.int8,
    }
    for field, dtype in dtypes.items():
        _require_array(
            f"{name}.{field}", getattr(coordinate, field), (), dtype=dtype
        )
    _require_array(
        f"{name}.mcvp_enabled", coordinate.mcvp_enabled, (), dtype=jnp.bool_
    )


def check_static_shapes(plan, context, selected_action_id, provenance):
    """Validate every public static array before staging device work."""

    _require_array("selected_action_id", selected_action_id, (), dtype=jnp.int8)
    _require_array(
        "context.base_words",
        context.base_words,
        (dense_mask.WORD_COUNT,),
        dtype=jnp.uint32,
    )
    _require_array(
        "context.identity_domains",
        context.identity_domains,
        (MAX_CARDS,),
        dtype=jnp.uint32,
    )
    _require_array(
        "context.card_valid", context.card_valid, (MAX_CARDS,), dtype=jnp.bool_
    )
    _require_array(
        "context.frontier_valid", context.frontier_valid, (4,), dtype=jnp.bool_
    )
    _require_array("context.frontier_cards", context.frontier_cards, (4,), integer=True)
    for field in ("valid_input", "satisfiable"):
        _require_array(f"context.{field}", getattr(context, field), (), dtype=jnp.bool_)
    _require_array("context.frame_id", context.frame_id, (), dtype=jnp.int32)
    for name in ("request", "context_stage", "source_stage", "capacity_stage"):
        _check_coordinate(f"provenance.{name}", getattr(provenance, name))
    _require_array(
        "provenance.evidence_domains", provenance.evidence_domains,
        (MAX_CARDS,), dtype=jnp.uint32,
    )
    _require_array(
        "provenance.evidence_card_valid", provenance.evidence_card_valid,
        (MAX_CARDS,), dtype=jnp.bool_,
    )
    _require_array(
        "provenance.derived_frontier_domains",
        provenance.derived_frontier_domains,
        (4,),
        dtype=jnp.uint32,
    )
    _require_array(
        "provenance.derived_residual_copy_counts",
        provenance.derived_residual_copy_counts,
        (NUM_IDENTITIES,),
        dtype=jnp.int8,
    )
    _require_array(
        "provenance.source_by_transition", provenance.source_by_transition,
        (MAX_TRANSITIONS,), dtype=jnp.int32,
    )
    _require_array(
        "provenance.disabled_sources", provenance.disabled_sources,
        plan.sources.valid.shape, dtype=jnp.bool_,
    )
    for name in (
        "context_exact_fit", "accepted_plan_fit", "first_source_graph_fit",
        "mistaken_fixed_point_fit", "final_source_graph_fit",
        "current_compile_fit", "compaction_exact",
    ):
        _require_array(
            f"provenance.{name}", getattr(provenance, name), (), dtype=jnp.bool_
        )
    _require_array(
        "provenance.source_graph_built_through",
        provenance.source_graph_built_through,
        (),
        dtype=jnp.int16,
    )
    for name in ("selected_raw_count", "direct_predicate_width"):
        _require_array(
            f"provenance.{name}", getattr(provenance, name), (), dtype=jnp.int32
        )
    raw = provenance.raw_sources
    for name in (
        "valid", "literal", "source_transition_index", "available_from_boundary",
        "provenance_id",
    ):
        _require_array(
            f"raw_sources.{name}",
            getattr(raw, name),
            plan.sources.valid.shape,
            dtype=getattr(plan.sources, name).dtype,
        )
    _require_array("raw_sources.count", raw.count, (), integer=True)


def _coordinate_equal(left, right):
    """Compare every collision-free request field without hashing."""

    return jnp.all(
        jnp.stack(
            tuple(
                getattr(left, field) == getattr(right, field)
                for field in left._fields
            )
        )
    )


def _valid_prefix(valid, count):
    """Return whether one fixed-capacity relation has a canonical prefix."""

    axis = jnp.arange(valid.size, dtype=jnp.int32)
    return (count >= 0) & (count <= valid.size) & jnp.all(valid == (axis < count))


def _coordinate_certificate(plan, context, selected_action_id, provenance):
    """Authenticate selected ONTIC frame, observer, request, and topology."""

    request = provenance.request
    expected_frame = knowledge_frame_id(
        request.target_boundary,
        request.perspective_player,
        request.num_players,
        KnowledgeFrameKind.ONTIC,
    )
    frames = plan.knowledge_frames
    in_range = (request.frame_id >= 0) & (request.frame_id < frames.valid.size)
    safe_frame = jnp.clip(request.frame_id, 0, frames.valid.size - 1)
    frame = (
        in_range
        & frames.valid[safe_frame]
        & (frames.kind[safe_frame] == int(KnowledgeFrameKind.ONTIC))
        & (frames.boundary[safe_frame] == request.target_boundary)
        & (frames.observer_player[safe_frame] == request.perspective_player)
        & (frames.source_id[safe_frame] == -1)
    )
    return (
        _coordinate_equal(request, provenance.context_stage)
        & _coordinate_equal(request, provenance.source_stage)
        & _coordinate_equal(request, provenance.capacity_stage)
        & (request.generation_id != 0)
        & (request.target_boundary == request.evidence_boundary)
        & (request.target_boundary >= 0)
        & (request.target_boundary <= MAX_TRANSITIONS)
        & (request.perspective_player >= 0)
        & (request.perspective_player < 5)
        & (request.num_players == 5)
        & (request.hand_size == 4)
        & (request.action_count == 49)
        & (request.noop_action_id == 48)
        & (selected_action_id >= 0)
        & (selected_action_id < request.noop_action_id)
        & (request.frame_id == expected_frame)
        & (context.frame_id == request.frame_id)
        & frame
    )


def _source_mapping_certificate(provenance):
    """Validate the raw clue-Source prefix and collision-free transition map."""

    sources = provenance.raw_sources
    mapping = provenance.source_by_transition.astype(jnp.int32)
    source_axis = jnp.arange(sources.valid.size, dtype=jnp.int32)
    mapped_count = jnp.sum(
        mapping[:, None] == source_axis[None, :], axis=0, dtype=jnp.int32
    )
    transition = sources.source_transition_index.astype(jnp.int32)
    transition_ok = (transition >= 0) & (transition < mapping.size)
    safe_transition = jnp.clip(transition, 0, mapping.size - 1)
    mapped = (mapping >= 0) & (mapping < sources.valid.size)
    safe_mapped = jnp.clip(mapping, 0, sources.valid.size - 1)
    forward = jnp.all((mapping == -1) | (mapped & sources.valid[safe_mapped]))
    live = (
        ~sources.literal
        & transition_ok
        & (sources.available_from_boundary == transition + 1)
        & (sources.provenance_id == -1)
        & (mapped_count == 1)
        & (mapping[safe_transition] == source_axis)
    )
    padding = (
        ~sources.literal
        & (sources.source_transition_index == 0)
        & (sources.available_from_boundary == 0)
        & (sources.provenance_id == -1)
    )
    return (
        _valid_prefix(sources.valid, sources.count)
        & forward
        & jnp.all(~sources.valid | live)
        & jnp.all(sources.valid | padding)
        & jnp.all(sources.valid | ~provenance.disabled_sources)
    )


def _source_preparation_certificate(plan, provenance):
    """Recompute destructive Source preparation and bind its fixed-point cut."""

    raw = provenance.raw_sources
    root = provenance.request.target_boundary.astype(jnp.int32)
    transition = raw.source_transition_index.astype(jnp.int32)
    expected_valid = raw.valid & (
        raw.literal
        | ((transition >= 0) & (transition < root) & ~provenance.disabled_sources)
    )
    prepared = plan.sources
    same_payload = (
        prepared.count == raw.count
        & jnp.array_equal(prepared.literal, raw.literal)
        & jnp.array_equal(prepared.source_transition_index, raw.source_transition_index)
        & jnp.array_equal(prepared.available_from_boundary, raw.available_from_boundary)
        & jnp.array_equal(prepared.provenance_id, raw.provenance_id)
        & jnp.array_equal(prepared.valid, expected_valid)
    )
    fits = (
        provenance.context_exact_fit
        & provenance.accepted_plan_fit
        & provenance.first_source_graph_fit
        & provenance.mistaken_fixed_point_fit
        & provenance.final_source_graph_fit
        & provenance.current_compile_fit
        & provenance.compaction_exact
    )
    return (
        _source_mapping_certificate(provenance)
        & same_payload
        & (provenance.source_graph_built_through == root)
        & fits
    )


def _context_certificate(context, provenance):
    """Rebuild and compare the exact copy-respecting packed base relation."""

    domains = context.identity_domains
    card_valid = context.card_valid
    widths = jax.lax.population_count(domains).astype(jnp.int32)
    ambiguous = card_valid & (widths > 1)
    frontier_count = jnp.sum(ambiguous, dtype=jnp.int32)
    expected_cards = jnp.nonzero(ambiguous, size=4, fill_value=-1)[0]
    expected_valid = jnp.arange(4, dtype=jnp.int32) < frontier_count
    safe_frontier = jnp.clip(expected_cards, 0, MAX_CARDS - 1)
    expected_frontier_domains = jnp.where(
        expected_valid, domains[safe_frontier], jnp.uint32(0)
    )
    fixed = card_valid & (widths == 1)
    fixed_identity = jnp.argmax(
        (domains[:, None] & _IDENTITY_BITS[None, :]) != 0, axis=1
    )
    fixed_count = jnp.zeros((NUM_IDENTITIES,), dtype=jnp.int8).at[fixed_identity].add(
        fixed.astype(jnp.int8)
    )
    residual = _COPY_COUNTS - fixed_count
    domain_geometry = (
        jnp.all((domains & ~_FULL) == 0)
        & jnp.all(card_valid | (domains == 0))
        & jnp.array_equal(card_valid, provenance.evidence_card_valid)
        & jnp.all(~card_valid | ((domains & ~provenance.evidence_domains) == 0))
        & jnp.all((provenance.evidence_domains & ~_FULL) == 0)
        & jnp.all(provenance.evidence_card_valid | (provenance.evidence_domains == 0))
        & (frontier_count <= 4)
        & jnp.all(residual >= 0)
        & jnp.array_equal(
            provenance.derived_frontier_domains,
            expected_frontier_domains,
        )
        & jnp.array_equal(
            provenance.derived_residual_copy_counts,
            residual,
        )
    )
    relation_input = domain_geometry & jnp.all(~card_valid | (domains != 0))
    expected_base = dense_mask.build_physical_base(
        expected_valid,
        provenance.derived_frontier_domains,
        provenance.derived_residual_copy_counts,
        relation_input,
    )
    nonempty = jnp.any(expected_base != 0)
    return (
        context.valid_input
        & domain_geometry
        & jnp.array_equal(context.frontier_valid, expected_valid)
        & jnp.array_equal(context.frontier_cards, expected_cards)
        & jnp.array_equal(context.base_words, expected_base)
        & (context.satisfiable == nonempty)
    )


def _physical_set_certificate(plan, context):
    """Validate every signed-DNF prefix, atom, and canonical padding cell."""

    sets = plan.physical_predicate_sets
    set_axis = jnp.arange(sets.valid.size, dtype=jnp.int32)
    clause_axis = jnp.arange(MAX_PHYSICAL_PREDICATE_CLAUSES, dtype=jnp.int32)
    atom_axis = jnp.arange(MAX_PHYSICAL_PREDICATE_ATOMS, dtype=jnp.int32)
    set_live = set_axis < sets.count
    clause = set_live[:, None] & (clause_axis[None, :] < sets.clause_count[:, None])
    atom = clause[:, :, None] & (atom_axis[None, None, :] < sets.atom_count[:, :, None])
    cards = sets.physical_card_ids
    safe_cards = jnp.clip(cards, 0, MAX_CARDS - 1)
    atom_ok = (
        (cards >= 0)
        & (cards < MAX_CARDS)
        & context.card_valid[safe_cards]
        & (sets.identity_masks != 0)
        & ((sets.identity_masks & ~_FULL) == 0)
        & ((sets.polarity == int(PhysicalPredicatePolarity.MATCH))
           | (sets.polarity == int(PhysicalPredicatePolarity.EXCLUDE)))
    )
    padding = (
        (cards == -1)
        & (sets.identity_masks == 0)
        & (sets.polarity == int(PhysicalPredicatePolarity.MATCH))
    )
    return (
        _valid_prefix(sets.valid, sets.count)
        & jnp.all(set_live | (sets.clause_count == 0))
        & jnp.all(~set_live | ((sets.clause_count >= 1)
                               & (sets.clause_count <= MAX_PHYSICAL_PREDICATE_CLAUSES)))
        & jnp.all(~clause | ((sets.atom_count >= 1)
                             & (sets.atom_count <= MAX_PHYSICAL_PREDICATE_ATOMS)))
        & jnp.all(clause | (sets.atom_count == 0))
        & jnp.all(~atom | atom_ok)
        & jnp.all(atom | padding)
    )


def _canonical_empty_formulas(plan):
    """Reject both live and stale Formula rows in the current-writer profile."""

    formulas = plan.predicate_formulas
    return (
        (formulas.count == 0)
        & ~jnp.any(formulas.valid)
        & jnp.all(formulas.kind == 0)
        & jnp.all(formulas.physical_predicate_set_id == -1)
        & jnp.all(formulas.source_id == -1)
        & jnp.all(formulas.left_id == -1)
        & jnp.all(formulas.right_id == -1)
    )


def _writer_route_certificate(plan, selected_action_id, provenance):
    """Recognize only the three reviewed current Action-License writer routes."""

    rows = plan.action_licenses
    valid = rows.valid
    classifier = rows.classifier_id.astype(jnp.int32)
    kind = rows.kind.astype(jnp.int32)
    sourced = rows.source_id >= 0
    scalar = (rows.physical_predicate_count == 0) & (
        rows.physical_predicate_set_count == 0
    )
    clue = (selected_action_id >= 8) & (selected_action_id < 48)
    play = (selected_action_id >= 4) & (selected_action_id < 8)
    discard = (selected_action_id >= 0) & (selected_action_id < 4)
    focused = clue & (classifier == int(Classifier.FOCUSED_CLUE)) & ~sourced & (
        rows.positive
        | ((kind == int(LicenseKind.VIOLATION))
           & (rows.physical_predicate_count == 0)
           & (rows.physical_predicate_set_count == 1))
    )
    good_touch = (
        clue
        & (classifier == int(Classifier.GOOD_TOUCH))
        & ~sourced
        & rows.positive
    )
    save = (
        clue & (classifier == int(Classifier.SAVE_PRINCIPLE)) & ~sourced
        & rows.positive & (kind == int(LicenseKind.FOLLOW))
    )
    mcvp = (
        clue & (classifier == int(Classifier.MCVP)) & ~sourced
        & rows.positive & scalar
    )
    resolved_play = (
        play & ~sourced & rows.positive & scalar
        & ((classifier == int(Classifier.PLAY_RESPONSE))
           | ((classifier == int(Classifier.PROMPT_RESPONSE))
              & (kind == int(LicenseKind.FOLLOW)))
           | ((classifier == int(Classifier.FINESSE_RESPONSE))
              & (kind == int(LicenseKind.FOLLOW))))
    )
    source_save = (
        play & sourced & rows.positive
        & (classifier == int(Classifier.PLAY_RESPONSE))
        & (kind == int(LicenseKind.VIOLATION))
    )
    discard_rule = (
        discard & ~sourced & rows.positive & scalar
        & ((classifier == int(Classifier.EARLY_GAME))
           | (classifier == int(Classifier.TRASH_BEFORE_CHOP)))
    )
    route = (
        focused
        | good_touch
        | save
        | mcvp
        | resolved_play
        | source_save
        | discard_rule
    )
    mcvp_rows = valid & (classifier == int(Classifier.MCVP))
    mcvp_count = jnp.sum(mcvp_rows, dtype=jnp.int32)
    mcvp_static = jnp.where(
        provenance.request.mcvp_enabled,
        mcvp_count <= 1,
        mcvp_count == 0,
    )
    live_direct = jnp.where(valid, rows.physical_predicate_count, 0)
    direct_width = jnp.max(live_direct)
    return (
        jnp.all(~valid | route)
        & jnp.all(~valid | ((classifier >= 0) & (classifier < NUM_CLASSIFIERS)))
        & jnp.all(~valid | ((kind == int(LicenseKind.FOLLOW))
                            | (kind == int(LicenseKind.VIOLATION))))
        & jnp.all(~valid | (rows.root_boundary == provenance.request.target_boundary))
        & jnp.all(~valid | (rows.action_id == selected_action_id))
        & mcvp_static
        & (rows.count == provenance.selected_raw_count)
        & (provenance.selected_raw_count >= 0)
        & (provenance.selected_raw_count <= SELECTED_LICENSE_CAPACITY)
        & (direct_width == provenance.direct_predicate_width)
        & (provenance.direct_predicate_width >= 0)
        & (provenance.direct_predicate_width <= 4)
    )


def supported_current_writer(plan, context, selected_action_id, provenance):
    """Return the complete narrow same-request specialization certificate."""

    check_static_shapes(plan, context, selected_action_id, provenance)
    raw_plan = plan.replace(sources=provenance.raw_sources)
    return (
        _coordinate_certificate(plan, context, selected_action_id, provenance)
        & _source_preparation_certificate(plan, provenance)
        & _context_certificate(context, provenance)
        & historical_dense.plan_all_false_certificate(raw_plan)
        & _physical_set_certificate(plan, context)
        & _canonical_empty_formulas(plan)
        & _writer_route_certificate(plan, selected_action_id, provenance)
    )
