"""PROTOTYPE: exact persistent chronological Knowledge projections.

The question is whether observer-keyed literal CURRENT_ACTOR projections can
be retained across ordinary five-player turns so only the five roots appended
since that observer last acted need exact copy-feasibility solving.  The plan
remains call-local; this module retains only exact projection inputs, outputs,
and exact invalidation evidence.  The state is an opaque compiler-produced
carry, not an authenticated external cache.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import NamedTuple

import jax
import jax.numpy as jnp
from flax import struct

from obl.obl_train.conventions.h_group.history.interpretation import (
    ChronologicalKnowledgeCompilation,
)
from obl.obl_train.conventions.h_group.replay.limits import (
    MAX_CARDS,
    MAX_HAND_SIZE,
    MAX_PLAYERS,
    NUM_IDENTITIES,
)
from obl.obl_train.conventions.h_group.solver.plan_compilation import (
    compile_action_local_plan,
)
from obl.obl_train.conventions.h_group.solver.state import initialize_solver_state

_HERE = Path(__file__).resolve().parent
_DIRECT_PATH = _HERE.parent / "chronology-direct" / "chronology_direct.py"
_SPEC = importlib.util.spec_from_file_location(
    "chronology_retained_direct_component", _DIRECT_PATH
)
if _SPEC is None or _SPEC.loader is None:
    raise ImportError(f"cannot load {_DIRECT_PATH}")
direct = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(direct)

_FULL_IDENTITY_MASK = jnp.uint32((1 << NUM_IDENTITIES) - 1)
_FAST_WORK_ITEMS = 5
_STATE_SCHEMA_VERSION = 1
_SPECIALIZATION_VERSION = 1
_SUPPORTED_PLAYERS = 5
_SUPPORTED_HAND_SIZE = 4


@struct.dataclass
class RetainedChronologyState:
    """Opaque compiler-produced projection carry and exact source witnesses."""

    schema_version: jax.Array
    specialization_version: jax.Array
    num_players: jax.Array
    hand_size: jax.Array
    root_count: jax.Array
    generation_id: jax.Array
    observed_boundary: jax.Array
    cached_through: jax.Array
    requires_full_rebuild: jax.Array
    row_valid: jax.Array
    candidate_masks: jax.Array
    candidate_masks_mirror: jax.Array
    input_identity_domains: jax.Array
    input_hand_card_ids: jax.Array
    input_hand_valid: jax.Array
    input_card_valid: jax.Array
    row_input_valid: jax.Array
    row_frontier_within_eight: jax.Array
    row_frontier_count: jax.Array
    card_birth_boundary: jax.Array
    repair_valid: jax.Array
    repair_allowed: jax.Array
    repair_excluded: jax.Array


class RetainedChronologyValidity(NamedTuple):
    """Exactness, protocol, invalidation, and work evidence for one call."""

    exact_output: jax.Array
    incoming_state_valid: jax.Array
    protocol_valid: jax.Array
    generation_reset: jax.Array
    repair_changed: jax.Array
    prefix_changed: jax.Array
    used_full_rebuild: jax.Array
    used_adaptive_fallback: jax.Array
    solved_root_count: jax.Array
    cache_complete: jax.Array


class RetainedChronologicalResult(NamedTuple):
    """Protected-compatible compilation, updated state, and exact validity."""

    compilation: ChronologicalKnowledgeCompilation
    state: RetainedChronologyState
    validity: RetainedChronologyValidity


class _ProjectionBatch(NamedTuple):
    """Exact projected hands and width/input certificates for static roots."""

    candidate_masks: jax.Array
    input_valid: jax.Array
    frontier_within_bound: jax.Array
    frontier_within_eight: jax.Array
    frontier_count: jax.Array


class _PreparedState(NamedTuple):
    """Validated and invalidated state entering one update schedule."""

    state: RetainedChronologyState
    incoming_valid: jax.Array
    protocol_valid: jax.Array
    generation_reset: jax.Array
    repair_changed: jax.Array
    prefix_changed: jax.Array
    observer: jax.Array


class _ScheduledUpdate(NamedTuple):
    """One already-selected ordinary or full-suffix subset update."""

    state: RetainedChronologyState
    exact: jax.Array
    solved: jax.Array


def empty_retained_chronology_state(generation_id, shape):
    """Initialize the sole supported opaque carry at Replay Boundary zero."""

    roots = shape.history.target_bound + 1
    observers = MAX_PLAYERS
    return RetainedChronologyState(
        schema_version=jnp.asarray(_STATE_SCHEMA_VERSION, dtype=jnp.uint16),
        specialization_version=jnp.asarray(
            _SPECIALIZATION_VERSION, dtype=jnp.uint16
        ),
        num_players=jnp.asarray(_SUPPORTED_PLAYERS, dtype=jnp.int8),
        hand_size=jnp.asarray(_SUPPORTED_HAND_SIZE, dtype=jnp.int8),
        root_count=jnp.asarray(roots, dtype=jnp.int16),
        generation_id=jnp.asarray(generation_id, dtype=jnp.uint32),
        observed_boundary=jnp.asarray(-1, dtype=jnp.int16),
        cached_through=jnp.full((observers,), -1, dtype=jnp.int16),
        requires_full_rebuild=jnp.zeros((observers,), dtype=jnp.bool_),
        row_valid=jnp.zeros((observers, roots), dtype=jnp.bool_),
        candidate_masks=jnp.zeros(
            (observers, roots, MAX_HAND_SIZE), dtype=jnp.uint32
        ),
        candidate_masks_mirror=jnp.zeros(
            (observers, roots, MAX_HAND_SIZE), dtype=jnp.uint32
        ),
        input_identity_domains=jnp.zeros(
            (observers, roots, MAX_CARDS), dtype=jnp.uint32
        ),
        input_hand_card_ids=jnp.full(
            (observers, roots, MAX_HAND_SIZE), -1, dtype=jnp.int8
        ),
        input_hand_valid=jnp.zeros(
            (observers, roots, MAX_HAND_SIZE), dtype=jnp.bool_
        ),
        input_card_valid=jnp.zeros(
            (observers, roots, MAX_CARDS), dtype=jnp.bool_
        ),
        row_input_valid=jnp.zeros((observers, roots), dtype=jnp.bool_),
        row_frontier_within_eight=jnp.zeros(
            (observers, roots), dtype=jnp.bool_
        ),
        row_frontier_count=jnp.zeros((observers, roots), dtype=jnp.int16),
        card_birth_boundary=jnp.full((MAX_CARDS,), -1, dtype=jnp.int16),
        repair_valid=jnp.zeros((roots, MAX_CARDS), dtype=jnp.bool_),
        repair_allowed=jnp.zeros((roots, MAX_CARDS), dtype=jnp.uint32),
        repair_excluded=jnp.zeros((roots, MAX_CARDS), dtype=jnp.uint32),
    )


def _row_sources(boundary, roots, selected):
    """Gather canonical direct-solver inputs for fixed root coordinates."""

    safe_roots = jnp.clip(roots, 0, boundary.actors.valid.shape[0] - 1)
    born = boundary.replay.card_birth_boundary
    card_valid = (born[None, :] >= 0) & (born[None, :] <= safe_roots[:, None])
    valid = selected & boundary.actors.valid[safe_roots]
    domains = jnp.where(
        valid[:, None],
        boundary.actors.identity_domains[safe_roots],
        jnp.uint32(0),
    )
    hand_ids = jnp.where(
        valid[:, None], boundary.actors.hand_card_ids[safe_roots], jnp.int8(-1)
    )
    hand_valid = valid[:, None] & boundary.actors.hand_valid[safe_roots]
    return safe_roots, valid, domains, hand_ids, hand_valid, card_valid & valid[:, None]


def _source_certificates(domains, card_valid, hand_ids, hand_valid):
    """Return exact physical/hand validity and frontier-width evidence."""

    canonical = jnp.where(card_valid, domains, jnp.uint32(0))
    widths = jax.lax.population_count(canonical).astype(jnp.int16)
    frontier = jnp.sum(card_valid & (widths > 1), axis=1, dtype=jnp.int16)
    safe_cards = jnp.clip(hand_ids, 0, MAX_CARDS - 1)
    ids_in_range = (hand_ids >= 0) & (hand_ids < MAX_CARDS)
    padding_exact = hand_valid | (hand_ids == -1)
    pair_valid = hand_valid[:, :, None] & hand_valid[:, None, :]
    duplicate = pair_valid & (hand_ids[:, :, None] == hand_ids[:, None, :])
    duplicate &= ~jnp.eye(MAX_HAND_SIZE, dtype=jnp.bool_)[None, :, :]
    hand_prefix = jnp.all(~hand_valid[:, 1:] | hand_valid[:, :-1], axis=1)
    supported_geometry = hand_prefix & ~hand_valid[:, _SUPPORTED_HAND_SIZE]
    hand_card_valid = jax.vmap(lambda valid, cards: valid[cards])(
        card_valid, safe_cards
    )
    hand_ok = jnp.all(
        (~hand_valid | (ids_in_range & hand_card_valid)) & padding_exact,
        axis=1,
    ) & ~jnp.any(duplicate, axis=(1, 2)) & supported_geometry
    input_valid = jnp.all(
        (canonical & ~_FULL_IDENTITY_MASK) == 0, axis=1
    ) & hand_ok
    return input_valid, frontier


def _solve_subset_batch(domains, card_valid, hand_ids, hand_valid, row_valid):
    """Solve a fixed batch with the unconditional exact width-eight kernel."""

    solver = direct.frame_solver.frontier_dp._frame_8
    physical = jax.vmap(solver)(domains, card_valid)
    safe_cards = jnp.clip(hand_ids, 0, MAX_CARDS - 1)
    masks = jax.vmap(lambda values, cards: values[cards])(
        physical.supported_domains, safe_cards
    )
    input_valid, frontier = _source_certificates(
        domains, card_valid, hand_ids, hand_valid
    )
    return _ProjectionBatch(
        candidate_masks=jnp.where(hand_valid, masks, jnp.uint32(0)),
        input_valid=row_valid & input_valid & physical.valid_input,
        frontier_within_bound=frontier <= 8,
        frontier_within_eight=frontier <= 8,
        frontier_count=frontier,
    )


def _state_profile_valid(state, roots):
    """Check the exact opaque-state schema and supported specialization."""

    observed_ok = (state.observed_boundary >= -1) & (
        state.observed_boundary < roots
    )
    through_ok = jnp.all(
        (state.cached_through >= -1)
        & (state.cached_through < roots)
        & (state.cached_through <= state.observed_boundary)
    )
    birth_ok = jnp.all(
        (state.card_birth_boundary >= -1)
        & (state.card_birth_boundary < roots)
        & (
            (state.card_birth_boundary < 0)
            | (state.card_birth_boundary <= state.observed_boundary)
        )
    )
    return (
        (state.schema_version == _STATE_SCHEMA_VERSION)
        & (state.specialization_version == _SPECIALIZATION_VERSION)
        & (state.num_players == _SUPPORTED_PLAYERS)
        & (state.hand_size == _SUPPORTED_HAND_SIZE)
        & (state.root_count == roots)
        & observed_ok
        & through_ok
        & birth_ok
    )


def _stored_source_evidence_valid(state, roots):
    """Recompute every cheap source certificate stored in opaque state."""

    rows = state.row_valid
    domains = state.input_identity_domains.reshape((-1, MAX_CARDS))
    card_valid = state.input_card_valid.reshape((-1, MAX_CARDS))
    hand_ids = state.input_hand_card_ids.reshape((-1, MAX_HAND_SIZE))
    hand_valid = state.input_hand_valid.reshape((-1, MAX_HAND_SIZE))
    source_valid, frontier = _source_certificates(
        domains, card_valid, hand_ids, hand_valid
    )
    source_valid = source_valid.reshape(rows.shape)
    frontier = frontier.reshape(rows.shape)
    root_axis = jnp.arange(roots, dtype=jnp.int16)
    born = state.card_birth_boundary
    expected_cards = rows[:, :, None] & (
        (born[None, None, :] >= 0)
        & (born[None, None, :] <= root_axis[None, :, None])
    )
    return (
        jnp.all(state.input_card_valid == expected_cards)
        & jnp.all(~rows | (source_valid & (frontier <= 8)))
        & jnp.all(state.row_input_valid == (rows & source_valid))
        & jnp.all(state.row_frontier_count == jnp.where(rows, frontier, 0))
        & jnp.all(
            state.row_frontier_within_eight == (rows & (frontier <= 8))
        )
    )


def _stored_padding_valid(state):
    """Require canonical zero/-1/false payload for every unfilled row."""

    empty = ~state.row_valid

    def empty_values(values, fill):
        mask = empty.reshape(empty.shape + (1,) * (values.ndim - 2))
        return jnp.all(~mask | (values == fill))

    return (
        empty_values(state.candidate_masks, jnp.uint32(0))
        & empty_values(state.candidate_masks_mirror, jnp.uint32(0))
        & empty_values(state.input_identity_domains, jnp.uint32(0))
        & empty_values(state.input_hand_card_ids, jnp.int8(-1))
        & empty_values(state.input_hand_valid, False)
        & empty_values(state.input_card_valid, False)
        & jnp.all(~empty | ~state.row_input_valid)
        & jnp.all(~empty | ~state.row_frontier_within_eight)
        & jnp.all(~empty | (state.row_frontier_count == 0))
    )


def _canonical_state_valid(state, roots):
    """Check opaque compiler-state self-consistency without authentication."""

    axis = jnp.arange(roots, dtype=jnp.int16)
    expected_rows = axis[None, :] <= state.cached_through[:, None]
    valid_slots = state.input_hand_valid
    candidate_ok = (
        jnp.all(state.candidate_masks == state.candidate_masks_mirror)
        & jnp.all((state.candidate_masks & ~_FULL_IDENTITY_MASK) == 0)
        & jnp.all(valid_slots | (state.candidate_masks == 0))
    )
    safe_hands = jnp.clip(state.input_hand_card_ids, 0, MAX_CARDS - 1)
    hand_domains = jnp.take_along_axis(
        state.input_identity_domains[:, :, None, :],
        safe_hands[..., None],
        axis=3,
    )[..., 0]
    candidate_ok &= jnp.all(
        ~valid_slots | ((state.candidate_masks & ~hand_domains) == 0)
    )
    bits_ok = jnp.all(
        (state.input_identity_domains & ~_FULL_IDENTITY_MASK) == 0
    ) & jnp.all(
        ((state.repair_allowed | state.repair_excluded) & ~_FULL_IDENTITY_MASK)
        == 0
    )
    repair_domain = state.repair_allowed & ~state.repair_excluded
    repair_values_ok = jnp.all(
        jnp.where(
            state.repair_valid,
            repair_domain != 0,
            (state.repair_allowed | state.repair_excluded) == 0,
        )
    )
    unseen = axis > state.observed_boundary
    repair_padding = (
        jnp.all(~unseen[:, None] | ~state.repair_valid)
        & jnp.all(~unseen[:, None] | (state.repair_allowed == 0))
        & jnp.all(~unseen[:, None] | (state.repair_excluded == 0))
    )
    return (
        _state_profile_valid(state, roots)
        & jnp.all(state.row_valid == expected_rows)
        & candidate_ok
        & bits_ok
        & repair_values_ok
        & repair_padding
        & _stored_source_evidence_valid(state, roots)
        & _stored_padding_valid(state)
    )


def _first_true(values, default):
    """Return the first true coordinate or a caller-supplied sentinel."""

    axis = jnp.arange(values.shape[0], dtype=jnp.int16)
    return jnp.min(jnp.where(values, axis, jnp.int16(default)))


def _truncate(state, cutoff, observers):
    """Clear every selected observer cache suffix at one exact root."""

    roots = state.row_valid.shape[1]
    axis = jnp.arange(roots, dtype=jnp.int16)
    drop = observers[:, None] & (axis[None, :] >= cutoff)
    keep = state.row_valid & ~drop
    new_through = jnp.where(
        observers,
        jnp.minimum(state.cached_through, cutoff - jnp.int16(1)),
        state.cached_through,
    )

    def clear(values, fill):
        return jnp.where(
            drop.reshape(drop.shape + (1,) * (values.ndim - 2)), fill, values
        )

    return state.replace(
        cached_through=new_through,
        requires_full_rebuild=(
            state.requires_full_rebuild
            | (observers & (state.cached_through >= cutoff))
        ),
        row_valid=keep,
        candidate_masks=clear(state.candidate_masks, jnp.uint32(0)),
        candidate_masks_mirror=clear(
            state.candidate_masks_mirror, jnp.uint32(0)
        ),
        input_identity_domains=clear(
            state.input_identity_domains, jnp.uint32(0)
        ),
        input_hand_card_ids=clear(state.input_hand_card_ids, jnp.int8(-1)),
        input_hand_valid=clear(state.input_hand_valid, False),
        input_card_valid=clear(state.input_card_valid, False),
        row_input_valid=jnp.where(drop, False, state.row_input_valid),
        row_frontier_within_eight=jnp.where(
            drop, False, state.row_frontier_within_eight
        ),
        row_frontier_count=jnp.where(drop, 0, state.row_frontier_count),
    )


def _repair_change(boundary, state, target):
    """Find the earliest exactly changed Grounded Repair checkpoint."""

    roots = state.row_valid.shape[1]
    axis = jnp.arange(roots, dtype=jnp.int16)
    compared = axis <= jnp.minimum(state.observed_boundary, target)
    changed = compared & (
        jnp.any(state.repair_valid != boundary.replay.grounded_repair_valid[:roots], 1)
        | jnp.any(
            state.repair_allowed
            != boundary.replay.grounded_allowed_identity_mask[:roots],
            1,
        )
        | jnp.any(
            state.repair_excluded
            != boundary.replay.grounded_excluded_identity_mask[:roots],
            1,
        )
    )
    return jnp.any(changed), _first_true(changed, roots)


def _birth_change_cutoff(boundary, state):
    """Detect non-append changes to immutable Stable Card birth facts."""

    old = state.card_birth_boundary
    new = boundary.replay.card_birth_boundary
    changed = old != new
    ordinary_birth = (old < 0) & (new > state.observed_boundary)
    bad = changed & ~ordinary_birth
    sentinel = jnp.int16(state.row_valid.shape[1])
    old_boundary = jnp.where(old >= 0, old, sentinel)
    new_boundary = jnp.where(new >= 0, new, sentinel)
    earliest = jnp.minimum(old_boundary, new_boundary)
    return jnp.any(bad), jnp.min(
        jnp.where(bad, earliest, sentinel)
    )


def _observer_source_change(boundary, state, observer, target):
    """Find the first cached row whose complete direct input changed."""

    roots = state.row_valid.shape[1]
    axis = jnp.arange(roots, dtype=jnp.int16)
    selected = state.row_valid[observer] & (axis <= target)
    _, _, domains, hands, hand_valid, card_valid = _row_sources(
        boundary, axis, selected
    )
    same = (
        jnp.all(state.input_identity_domains[observer] == domains, axis=1)
        & jnp.all(state.input_hand_card_ids[observer] == hands, axis=1)
        & jnp.all(state.input_hand_valid[observer] == hand_valid, axis=1)
        & jnp.all(state.input_card_valid[observer] == card_valid, axis=1)
    )
    changed = selected & ~same
    return jnp.any(changed), _first_true(changed, roots)


def _prepare_state(boundary, request, state, shape):
    """Validate generation/prefix/cache evidence and invalidate exact suffixes."""

    roots = shape.history.target_bound + 1
    target = request.target_boundary.astype(jnp.int16)
    observer = jnp.clip(request.perspective_player, 0, MAX_PLAYERS - 1)
    incoming_valid = _canonical_state_valid(state, roots)
    same_generation = state.generation_id == boundary.replay.generation_id
    monotone = target >= state.observed_boundary
    reset = ~(incoming_valid & same_generation & monotone)
    empty = empty_retained_chronology_state(boundary.replay.generation_id, shape)
    current = jax.lax.cond(reset, lambda _: empty, lambda _: state, None)
    repair_changed, repair_cut = _repair_change(boundary, current, target)
    birth_changed, birth_cut = _birth_change_cutoff(boundary, current)
    global_changed = repair_changed | birth_changed
    global_cut = jnp.minimum(repair_cut, birth_cut)
    current = jax.lax.cond(
        global_changed,
        lambda value: _truncate(
            value, global_cut, jnp.ones((MAX_PLAYERS,), dtype=jnp.bool_)
        ),
        lambda value: value,
        current,
    )
    source_changed, source_cut = _observer_source_change(
        boundary, current, observer, target
    )
    selected_observer = jnp.arange(MAX_PLAYERS, dtype=jnp.int8) == observer
    current = jax.lax.cond(
        source_changed,
        lambda value: _truncate(value, source_cut, selected_observer),
        lambda value: value,
        current,
    )
    generation_reset = ~same_generation
    midgame_initialization = (state.observed_boundary < 0) & (target != 0)
    protocol_valid = incoming_valid & (monotone | generation_reset)
    protocol_valid &= ~(generation_reset & (target != 0))
    protocol_valid &= ~midgame_initialization
    return _PreparedState(
        current,
        incoming_valid,
        protocol_valid,
        generation_reset,
        repair_changed,
        birth_changed | source_changed | (~monotone & same_generation),
        observer,
    )


def _store_rows(state, observer, roots, selected, sources, projected):
    """Install exact source/output rows into one observer's contiguous cache."""

    _, _, domains, hands, hand_valid, card_valid = sources
    root_capacity = state.row_valid.shape[1]
    target_roots = jnp.where(selected, roots, root_capacity)

    def put(values, updates):
        return values.at[observer, target_roots].set(updates, mode="drop")

    state = state.replace(
        row_valid=state.row_valid.at[observer, target_roots].set(
            True, mode="drop"
        ),
        candidate_masks=put(state.candidate_masks, projected.candidate_masks),
        candidate_masks_mirror=put(
            state.candidate_masks_mirror, projected.candidate_masks
        ),
        input_identity_domains=put(state.input_identity_domains, domains),
        input_hand_card_ids=put(state.input_hand_card_ids, hands),
        input_hand_valid=put(state.input_hand_valid, hand_valid),
        input_card_valid=put(state.input_card_valid, card_valid),
        row_input_valid=state.row_input_valid.at[observer, target_roots].set(
            projected.input_valid, mode="drop"
        ),
        row_frontier_within_eight=(
            state.row_frontier_within_eight.at[observer, target_roots].set(
                projected.frontier_within_eight, mode="drop"
            )
        ),
        row_frontier_count=state.row_frontier_count.at[observer, target_roots].set(
            projected.frontier_count, mode="drop"
        ),
    )
    count = jnp.sum(selected, dtype=jnp.int16)
    through = state.cached_through[observer] + count
    return state.replace(cached_through=state.cached_through.at[observer].set(through))


def _refresh_global_evidence(state, boundary, target):
    """Persist exact repair/birth evidence through the observed target."""

    roots = state.row_valid.shape[1]
    available = jnp.arange(roots, dtype=jnp.int16) <= target
    return state.replace(
        observed_boundary=jnp.maximum(state.observed_boundary, target),
        card_birth_boundary=boundary.replay.card_birth_boundary,
        repair_valid=jnp.where(
            available[:, None],
            boundary.replay.grounded_repair_valid[:roots],
            state.repair_valid,
        ),
        repair_allowed=jnp.where(
            available[:, None],
            boundary.replay.grounded_allowed_identity_mask[:roots],
            state.repair_allowed,
        ),
        repair_excluded=jnp.where(
            available[:, None],
            boundary.replay.grounded_excluded_identity_mask[:roots],
            state.repair_excluded,
        ),
    )


def _compilation(boundary, request, shape, candidate_rows):
    """Rebuild the protected-compatible call-local literal plan and projection."""

    plan = compile_action_local_plan(boundary.replay, request, shape)
    target = request.target_boundary.astype(jnp.int32)
    hand_valid = boundary.actors.hand_valid[target]
    hand_ids = boundary.actors.hand_card_ids[target]
    return ChronologicalKnowledgeCompilation(
        plan=plan,
        actor_candidate_identity_masks=candidate_rows,
        solver_state=initialize_solver_state(plan),
        hand_valid=hand_valid,
        hand_card_ids=hand_ids,
        candidate_identity_masks=candidate_rows[target],
    )


def _fast_update(boundary, request, state, observer, shape):
    """Solve exactly five gathered missing roots with one subset-DP batch."""

    target = request.target_boundary.astype(jnp.int16)
    start = state.cached_through[observer] + jnp.int16(1)
    roots = start + jnp.arange(_FAST_WORK_ITEMS, dtype=jnp.int16)
    selected = roots <= target
    sources = _row_sources(boundary, roots, selected)
    projected = _solve_subset_batch(
        sources[2], sources[5], sources[3], sources[4], sources[1]
    )
    eligible = jnp.all(
        ~selected | (projected.input_valid & projected.frontier_within_bound)
    )
    updated = _store_rows(state, observer, roots, selected, sources, projected)
    complete = updated.cached_through[observer] >= target
    return _ScheduledUpdate(
        updated,
        eligible & complete,
        jnp.sum(selected, dtype=jnp.int32),
    )


def _fast_schedule_eligible(boundary, request, state, observer):
    """Certify the five gathered roots before executing subset DP."""

    target = request.target_boundary.astype(jnp.int16)
    start = state.cached_through[observer] + jnp.int16(1)
    roots = start + jnp.arange(_FAST_WORK_ITEMS, dtype=jnp.int16)
    selected = roots <= target
    sources = _row_sources(boundary, roots, selected)
    input_valid, frontier = _source_certificates(
        sources[2], sources[5], sources[3], sources[4]
    )
    return jnp.all(
        ~selected | (sources[1] & input_valid & (frontier <= 8))
    )


def _full_subset_update(boundary, request, state, observer, shape):
    """Recompute the complete missing suffix with one static root batch."""

    roots = jnp.arange(shape.history.target_bound + 1, dtype=jnp.int16)
    target = request.target_boundary.astype(jnp.int16)
    selected = (roots > state.cached_through[observer]) & (roots <= target)
    sources = _row_sources(boundary, roots, selected)
    projected = _solve_subset_batch(
        sources[2], sources[5], sources[3], sources[4], sources[1]
    )
    eligible = jnp.all(
        ~selected | (projected.input_valid & projected.frontier_within_bound)
    )
    updated = _store_rows(state, observer, roots, selected, sources, projected)
    updated = updated.replace(
        requires_full_rebuild=updated.requires_full_rebuild.at[observer].set(False)
    )
    return _ScheduledUpdate(
        updated,
        eligible,
        jnp.sum(selected, dtype=jnp.int32),
    )


def _base_force_full(boundary, request, prepared):
    """Return exact state/protocol reasons that prohibit ordinary work."""

    current = prepared.state
    target = request.target_boundary.astype(jnp.int16)
    backlog = target - current.cached_through[prepared.observer]
    topology_ok = (boundary.replay.num_players == 5) & (
        boundary.replay.hand_size == 4
    )
    cached_evidence_ok = jnp.all(
        ~current.row_valid[prepared.observer]
        | (
            current.row_input_valid[prepared.observer]
            & current.row_frontier_within_eight[prepared.observer]
        )
    )
    return (
        ~prepared.incoming_valid
        | ~prepared.protocol_valid
        | ~topology_ok
        | ~cached_evidence_ok
        | current.requires_full_rebuild[prepared.observer]
        | (backlog > _FAST_WORK_ITEMS)
    )


def _full_update(boundary, request, prepared, shape):
    """Run the static full suffix and fail closed if its certificate fails."""

    scheduled = _full_subset_update(
        boundary, request, prepared.state, prepared.observer, shape
    )
    topology_ok = (boundary.replay.num_players == _SUPPORTED_PLAYERS) & (
        boundary.replay.hand_size == _SUPPORTED_HAND_SIZE
    )
    return _ScheduledUpdate(
        scheduled.state,
        scheduled.exact & topology_ok,
        scheduled.solved,
    )


def _finish_update(boundary, request, prepared, scheduled, used_full, shape):
    """Refresh exact source witnesses and expose schedule evidence."""

    target = request.target_boundary.astype(jnp.int16)
    updated = _refresh_global_evidence(scheduled.state, boundary, target)
    complete = updated.cached_through[prepared.observer] >= target
    compilation = _compilation(
        boundary,
        request,
        shape,
        updated.candidate_masks[prepared.observer],
    )
    validity = RetainedChronologyValidity(
        exact_output=scheduled.exact & complete,
        incoming_state_valid=prepared.incoming_valid,
        protocol_valid=prepared.protocol_valid,
        generation_reset=prepared.generation_reset,
        repair_changed=prepared.repair_changed,
        prefix_changed=prepared.prefix_changed,
        used_full_rebuild=used_full,
        used_adaptive_fallback=jnp.asarray(False),
        solved_root_count=scheduled.solved,
        cache_complete=complete,
    )
    return RetainedChronologicalResult(compilation, updated, validity)


def compile_chronological_knowledge_retained(boundary, request, state, shape):
    """Compile chronology and update its opaque persistent projection carry."""

    prepared = _prepare_state(boundary, request, state, shape)
    fast_eligible = _fast_schedule_eligible(
        boundary, request, prepared.state, prepared.observer
    )
    used_full = _base_force_full(boundary, request, prepared) | ~fast_eligible
    scheduled = jax.lax.cond(
        used_full,
        lambda _: _full_update(boundary, request, prepared, shape),
        lambda _: _fast_update(
            boundary, request, prepared.state, prepared.observer, shape
        ),
        None,
    )
    return _finish_update(
        boundary, request, prepared, scheduled, used_full, shape
    )


def _select_exceptional_lanes(ordinary, replacements, slots, active, selected):
    """Merge compacted exceptional results into an ordinary batch result."""

    lane_axis = jnp.arange(selected.shape[0], dtype=slots.dtype)
    matches = active[:, None] & (slots[:, None] == lane_axis[None, :])
    replacement_slot = jnp.argmax(matches, axis=0)
    gathered = jax.tree.map(lambda leaf: leaf[replacement_slot], replacements)

    def choose(ordinary_leaf, replacement_leaf):
        mask = selected.reshape(selected.shape + (1,) * (ordinary_leaf.ndim - 1))
        return jnp.where(mask, replacement_leaf, ordinary_leaf)

    return jax.tree.map(choose, ordinary, gathered)


def _replace_exceptional_lanes(
    boundaries, requests, prepared, ordinary, selected, shape
):
    """Run full work only for compacted exceptional lanes with scalar branches."""

    batch_size = selected.shape[0]
    count = jnp.sum(selected, dtype=jnp.int32)
    slots = jnp.nonzero(selected, size=batch_size, fill_value=0)[0]
    active = jnp.arange(batch_size, dtype=jnp.int32) < count

    def replace_one(inputs):
        lane, run = inputs
        lane_inputs = jax.tree.map(
            lambda leaf: leaf[lane],
            (boundaries, requests, prepared),
        )
        ordinary_lane = jax.tree.map(lambda leaf: leaf[lane], ordinary)
        return jax.lax.cond(
            run,
            lambda _: _full_update(*lane_inputs, shape),
            lambda _: ordinary_lane,
            None,
        )

    replacements = jax.lax.map(replace_one, (slots, active))
    return _select_exceptional_lanes(
        ordinary, replacements, slots, active, selected
    )


def compile_chronological_knowledge_retained_batch(
    boundaries, requests, states, shape
):
    """Compile a batch without batching scalar full/ordinary conditionals."""

    prepare = lambda boundary, request, state: _prepare_state(
        boundary, request, state, shape
    )
    prepared = jax.vmap(prepare)(boundaries, requests, states)
    fast_eligible = jax.vmap(_fast_schedule_eligible)(
        boundaries, requests, prepared.state, prepared.observer
    )
    exceptional = jax.vmap(_base_force_full)(
        boundaries, requests, prepared
    ) | ~fast_eligible
    ordinary = jax.vmap(
        lambda boundary, request, current, observer: _fast_update(
            boundary, request, current, observer, shape
        )
    )(boundaries, requests, prepared.state, prepared.observer)
    scheduled = jax.lax.cond(
        jnp.any(exceptional),
        lambda _: _replace_exceptional_lanes(
            boundaries, requests, prepared, ordinary, exceptional, shape
        ),
        lambda _: ordinary,
        None,
    )
    return jax.vmap(
        lambda boundary, request, lane, update, used_full: _finish_update(
            boundary, request, lane, update, used_full, shape
        )
    )(boundaries, requests, prepared, scheduled, exceptional)


compile_chronological_knowledge_retained_jit = jax.jit(
    compile_chronological_knowledge_retained, static_argnames=("shape",)
)
compile_chronological_knowledge_retained_batch_jit = jax.jit(
    compile_chronological_knowledge_retained_batch, static_argnames=("shape",)
)
