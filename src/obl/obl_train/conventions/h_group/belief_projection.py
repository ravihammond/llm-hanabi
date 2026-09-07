"""Exact literal and trusted joint belief projection."""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp

from .card_notes import (
    compile_promises,
    condition_card_notes,
)
from .copy_grounding import GroundedDomains, ground_domains, repair_grounding
from .promise_frames import AssignmentFrames, _conditioned_frames, _gather_owner
from .redundancy import project_redundancy
from .route_projection import project_routes
from .trash_semantics import unreachable_identity_mask
from .types import (
    IDENTITY_BITS,
    MAX_CARDS,
    HSMState,
    _BeliefProjection,
    _CardNoteProjection,
    _GroundingContext,
    _PromiseProjection,
)


class _OwnerBeliefs(NamedTuple):
    """Owner-relative support, concrete notes, and effective Route cursors."""

    grounded: jax.Array
    semantic: jax.Array
    feasible: jax.Array
    notes: _CardNoteProjection
    effective_indices: jax.Array


def scatter_hand_values(
    hand_card_ids: jax.Array,
    values: jax.Array,
    *,
    fill: int | bool,
) -> jax.Array:
    """Scatter current hand-slot values onto the Stable Card axis."""

    batch_size = hand_card_ids.shape[0]
    cards = hand_card_ids.reshape(batch_size, -1)
    flat_values = values.reshape(batch_size, -1)
    result = jnp.full((batch_size, MAX_CARDS), fill, dtype=values.dtype)
    batch = jnp.arange(batch_size, dtype=jnp.int32)[:, None]
    return result.at[batch, cards].set(flat_values, mode="drop")


def _physical_counts_by_owner(physical_domains: jax.Array) -> jax.Array:
    """Count exact physical hand identities per owner."""

    membership = physical_domains[..., None] == IDENTITY_BITS
    return jnp.sum(membership, axis=2, dtype=jnp.int8)


def _literal_frame_grid(
    state: HSMState,
    owner_domains: jax.Array,
    physical_domains: jax.Array,
    public_capacities: jax.Array,
) -> AssignmentFrames:
    """Build each distinct ``[observer, modeled owner]`` frame once."""

    batch_size, num_players, hand_size = state.hand_card_ids.shape
    shape = (batch_size, num_players, num_players, hand_size)
    outer_cards = jnp.broadcast_to(state.hand_card_ids[:, :, None], shape)
    owner_cards = jnp.broadcast_to(state.hand_card_ids[:, None], shape)
    outer_domains = jnp.broadcast_to(owner_domains[:, :, None], shape)
    modeled_domains = jnp.broadcast_to(owner_domains[:, None], shape)
    players = jnp.arange(num_players, dtype=jnp.int8)
    distinct = players[None, :, None] != players[None, None, :]
    distinct = jnp.broadcast_to(distinct, shape[:-1])
    valid = jnp.concatenate(
        (outer_cards >= 0, distinct[..., None] & (owner_cards >= 0)), axis=-1
    )
    domains = jnp.concatenate((outer_domains, modeled_domains), axis=-1)
    counts = _physical_counts_by_owner(physical_domains)
    visible = jnp.sum(counts, axis=1, dtype=jnp.int8)[:, None, None]
    visible -= counts[:, :, None]
    visible -= jnp.where(distinct[..., None], counts[:, None], jnp.int8(0))
    capacities = jnp.maximum(public_capacities[:, None, None] - visible, jnp.int8(0))
    return AssignmentFrames(
        domains, valid, capacities, outer_cards, owner_cards, distinct
    )


def _gather_outer(values: jax.Array, outer: jax.Array) -> jax.Array:
    """Gather a distinct-observer axis into the stored variant axis."""

    batch = jnp.arange(values.shape[0], dtype=jnp.int32)[:, None]
    safe = jnp.clip(outer.astype(jnp.int32), 0, values.shape[1] - 1)
    return values[batch, safe]


def _variant_frames(frames: AssignmentFrames, outer: jax.Array) -> AssignmentFrames:
    """Gather literal frame data for every semantic variant."""

    return AssignmentFrames(*(_gather_outer(value, outer) for value in frames))


def _gather_view_values(values: jax.Array, cards: jax.Array) -> jax.Array:
    """Gather Stable Card values for a batch/variant card grid."""

    batch_size, variant_count = values.shape[:2]
    batch = jnp.arange(batch_size, dtype=jnp.int32).reshape(
        (batch_size, 1) + (1,) * (cards.ndim - 2)
    )
    variant = jnp.arange(variant_count, dtype=jnp.int32).reshape(
        (1, variant_count) + (1,) * (cards.ndim - 2)
    )
    gathered = values[batch, variant, jnp.clip(cards, 0, MAX_CARDS - 1)]
    return jnp.where(cards >= 0, gathered, jnp.zeros((), values.dtype))


def _exact_gotten_counts(domains: jax.Array, gotten: jax.Array) -> jax.Array:
    """Count exact gotten identities along the final card axis."""

    exact = (domains != 0) & (domains & (domains - jnp.uint32(1)) == 0)
    membership = (
        gotten[..., None] & exact[..., None] & (domains[..., None] == IDENTITY_BITS)
    )
    return jnp.sum(membership, axis=-2, dtype=jnp.int8)


def _owner_trash_masks(
    state: HSMState,
    grid: AssignmentFrames,
    grounded_masks: jax.Array,
    physical_domains: jax.Array,
    gotten: jax.Array,
    outer: jax.Array,
    fireworks: jax.Array,
    discards: jax.Array,
) -> jax.Array:
    """Return physically established Trash identities for each frame."""

    num_players = grid.owner_cards.shape[2]
    hand_size = grid.owner_cards.shape[-1]
    all_cards = jnp.broadcast_to(state.hand_card_ids[:, None], grid.owner_cards.shape)
    hand_gotten = _gather_view_values(gotten, all_cards)
    physical = jnp.broadcast_to(physical_domains[:, None], grid.owner_cards.shape)
    visible_by_owner = _exact_gotten_counts(physical, hand_gotten)
    total_visible = jnp.sum(visible_by_owner, axis=2, dtype=jnp.int8)
    safe_outer = jnp.clip(outer.astype(jnp.int32), 0, num_players - 1)
    outer_visible = _gather_owner(visible_by_owner, safe_outer)
    visible = total_visible[:, :, None] - outer_visible[:, :, None]
    visible -= jnp.where(grid.distinct[..., None], visible_by_owner, jnp.int8(0))
    outer_gotten = _gather_view_values(gotten, grid.outer_cards)
    owner_gotten = _gather_view_values(gotten, grid.owner_cards)
    outer_hidden = _exact_gotten_counts(
        grounded_masks[..., :hand_size],
        outer_gotten,
    )
    owner_hidden = _exact_gotten_counts(grounded_masks[..., hand_size:], owner_gotten)
    counts = (
        visible
        + outer_hidden
        + jnp.where(grid.distinct[..., None], owner_hidden, jnp.int8(0))
    )
    duplicate = jnp.bitwise_or.reduce(
        jnp.where(counts >= 2, IDENTITY_BITS, jnp.uint32(0)), axis=-1
    )
    return duplicate | unreachable_identity_mask(fireworks, discards)[:, None, None]


def _owner_hand_masks(
    grid: AssignmentFrames, identity_masks: jax.Array, hand_size: int
) -> jax.Array:
    """Select each modeled owner's own-hand half from joint frames."""

    return jnp.where(
        grid.distinct[..., None],
        identity_masks[..., hand_size:],
        identity_masks[..., :hand_size],
    )


def _scatter_view_cards(
    result: jax.Array, card_ids: jax.Array, values: jax.Array
) -> jax.Array:
    """Scatter batched variant card rows onto Stable Card IDs once."""

    batch_size, variant_count = card_ids.shape[:2]
    rows = batch_size * variant_count
    cards = card_ids.reshape(rows, -1)
    flat_values = values.reshape(rows, -1)
    valid = cards >= 0
    cards = jnp.where(valid, cards, MAX_CARDS)
    flat_values = jnp.where(valid, flat_values, jnp.zeros((), values.dtype))
    row = jnp.arange(rows, dtype=jnp.int32)[:, None]
    scattered = (
        result.reshape(rows, MAX_CARDS).at[row, cards].set(flat_values, mode="drop")
    )
    return scattered.reshape(result.shape)


def _stable_subject_masks(
    state: HSMState,
    grid: AssignmentFrames,
    identity_masks: jax.Array,
    physical_domains: jax.Array,
    subject: jax.Array,
) -> jax.Array:
    """Scatter one subject frame into leak-free Stable Card domains."""

    batch_size, variants = state.variant_outer[:, : identity_masks.shape[1]].shape
    hand_size = state.hand_card_ids.shape[2]
    selected = _gather_owner(identity_masks, subject)
    physical = scatter_hand_values(state.hand_card_ids, physical_domains, fill=0)
    result = jnp.broadcast_to(physical[:, None], (batch_size, variants, MAX_CARDS))
    result = _scatter_view_cards(
        result, grid.outer_cards[:, :, 0], selected[..., :hand_size]
    )
    modeled = state.hand_card_ids[jnp.arange(batch_size), subject]
    modeled = jnp.broadcast_to(modeled[:, None], grid.outer_cards[:, :, 0].shape)
    distinct = state.variant_outer[:, :variants] != subject[:, None]
    return _scatter_view_cards(
        result,
        jnp.where(distinct[..., None], modeled, jnp.int8(-1)),
        selected[..., hand_size:],
    )


def _grounding_context(
    state: HSMState,
    grid: AssignmentFrames,
    semantic_support: GroundedDomains,
    promised: jax.Array,
    promise_capacities: jax.Array,
    promise_minimums: jax.Array,
    raw_promised: jax.Array,
    subject: jax.Array,
    recipient: jax.Array,
) -> _GroundingContext:
    """Gather repairable joint witnesses for action semantics."""

    variants = semantic_support.identity_masks.shape[1]
    outer = state.variant_outer[:, :variants]
    safe_outer = jnp.clip(outer.astype(jnp.int32), 0, grid.owner_cards.shape[2] - 1)

    def gather(owner: jax.Array) -> tuple[jax.Array, ...]:
        return (
            _gather_owner(semantic_support.identity_masks, owner),
            _gather_owner(grid.valid, owner),
            _gather_owner(grid.capacities, owner),
            _gather_owner(semantic_support.feasible, owner),
            _gather_owner(semantic_support.matching, owner),
            _gather_owner(promised, owner),
            _gather_owner(promise_capacities, owner),
            _gather_owner(promise_minimums, owner),
        )

    subject_values = gather(subject)
    observer_values = gather(safe_outer)
    recipient_values = gather(recipient)
    hands = jnp.broadcast_to(state.hand_card_ids[:, None], raw_promised.shape)
    stable_promised = _scatter_view_cards(
        jnp.zeros(outer.shape + (MAX_CARDS,), dtype=jnp.bool_),
        hands,
        raw_promised,
    )
    return _GroundingContext(
        *subject_values, *observer_values, *recipient_values, stable_promised
    )


def _literal_fallback(
    state: HSMState,
    frames: AssignmentFrames,
    literal_distinct: GroundedDomains,
    physical_domains: jax.Array,
    literal_gotten: jax.Array,
    fireworks: jax.Array,
    discards: jax.Array,
    subject: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Project literal Grounded and Trash without a semantic variant."""

    outer = subject[:, None]
    grid = _variant_frames(frames, outer)
    literal = jax.tree.map(lambda value: _gather_outer(value, outer), literal_distinct)
    hand_size = state.hand_card_ids.shape[2]
    grounded = _owner_hand_masks(grid, literal.identity_masks, hand_size)[:, 0]
    trash = _owner_trash_masks(
        state,
        grid,
        literal.identity_masks,
        physical_domains,
        literal_gotten[:, None],
        outer,
        fireworks,
        discards,
    )[:, 0]
    return grounded, grounded & trash[..., None]


def _repair_semantic_support(
    state: HSMState,
    grid: AssignmentFrames,
    literal: GroundedDomains,
    raw: _PromiseProjection,
    trash: jax.Array,
    physical_domains: jax.Array,
    unreachable: jax.Array,
    outer: jax.Array,
) -> tuple[GroundedDomains, jax.Array, jax.Array, jax.Array]:
    """Repair one trusted variant relation from its literal witness."""

    domains, promised, capacities, minimums, visible = _conditioned_frames(
        state, grid, literal, raw, trash, physical_domains, unreachable
    )
    stored = outer >= 0
    base_feasible = literal.feasible & stored[..., None] & visible
    semantic_support = repair_grounding(
        domains,
        grid.valid,
        grid.capacities,
        base_feasible,
        literal.matching,
        max_repairs=domains.shape[-1],
        promised=promised,
        promise_capacities=capacities,
        promise_minimums=minimums,
    )
    return semantic_support, promised, capacities, minimums


def _project_owner_beliefs(
    state: HSMState,
    grid: AssignmentFrames,
    literal: GroundedDomains,
    semantic_support: GroundedDomains,
    raw: _PromiseProjection,
    trash: jax.Array,
    outer: jax.Array,
    redundancy: tuple[jax.Array, jax.Array],
) -> _OwnerBeliefs:
    """Condition owner masks and project retained Routes exactly once."""

    stored = outer >= 0
    hand_size = state.hand_card_ids.shape[2]
    grounded = _owner_hand_masks(grid, literal.identity_masks, hand_size)
    conditioned = _owner_hand_masks(grid, semantic_support.identity_masks, hand_size)
    grounded = jnp.where(stored[..., None, None], grounded, jnp.uint32(0))
    conditioned = jnp.where(semantic_support.feasible[..., None], conditioned, 0)
    observer_feasible = _gather_owner(semantic_support.feasible, jnp.clip(outer, 0))
    feasible = stored & observer_feasible
    active = feasible[..., None] & semantic_support.feasible
    routes = project_routes(state, conditioned)
    notes = condition_card_notes(
        raw,
        grounded_masks=grounded,
        semantic_identity_masks=conditioned,
        redundancy_masks=redundancy,
        trash_identity_masks=trash,
        active=active,
        routes=routes,
    )
    return _OwnerBeliefs(
        grounded, conditioned, feasible, notes, routes.effective_indices
    )


def _assemble_beliefs(
    state: HSMState,
    grid: AssignmentFrames,
    semantic_support: GroundedDomains,
    constraints: tuple[jax.Array, jax.Array, jax.Array],
    raw: _PromiseProjection,
    owner: _OwnerBeliefs,
    fallback: tuple[jax.Array, jax.Array],
    physical_domains: jax.Array,
    subject: jax.Array,
    recipient: jax.Array,
) -> _BeliefProjection:
    """Collect owner notes, literal fallback, and reusable subject witnesses."""

    return _BeliefProjection(
        subject_identity_masks=_stable_subject_masks(
            state, grid, semantic_support.identity_masks, physical_domains, subject
        ),
        grounded_masks=owner.grounded,
        semantic_identity_masks=owner.semantic,
        literal_grounded_masks=fallback[0],
        literal_trash_masks=fallback[1],
        effective_route_indices=owner.effective_indices,
        card_notes=owner.notes,
        variant_feasible=owner.feasible,
        grounding=_grounding_context(
            state,
            grid,
            semantic_support,
            *constraints,
            raw.promised,
            subject,
            recipient,
        ),
    )


def _project_convention_beliefs(
    state: HSMState,
    grid: AssignmentFrames,
    literal: GroundedDomains,
    physical_domains: jax.Array,
    gotten: jax.Array,
    fireworks: jax.Array,
    discards: jax.Array,
) -> tuple[_PromiseProjection, GroundedDomains, tuple[jax.Array, ...], _OwnerBeliefs]:
    """Derive trusted support and owner notes from complete literal frames."""

    variant_limit = literal.identity_masks.shape[1]
    outer = state.variant_outer[:, :variant_limit]
    raw = compile_promises(state, variant_limit)
    trash = _owner_trash_masks(
        state,
        grid,
        literal.identity_masks,
        physical_domains,
        gotten,
        outer,
        fireworks,
        discards,
    )
    unreachable = unreachable_identity_mask(fireworks, discards)
    semantic_support, *constraints = _repair_semantic_support(
        state, grid, literal, raw, trash, physical_domains, unreachable, outer
    )
    redundancy = project_redundancy(state, grid, literal, physical_domains, unreachable)
    owner = _project_owner_beliefs(
        state, grid, literal, semantic_support, raw, trash, outer, redundancy
    )
    return raw, semantic_support, tuple(constraints), owner


def project_beliefs(
    state: HSMState,
    owner_domains: jax.Array,
    physical_domains: jax.Array,
    public_capacities: jax.Array,
    literal_gotten: jax.Array,
    gotten: jax.Array,
    fireworks: jax.Array,
    discards: jax.Array,
    subject: jax.Array,
    recipient: jax.Array,
    variant_limit: int,
) -> _BeliefProjection:
    """Project literal Grounded beliefs and trusted semantic support."""

    frames = _literal_frame_grid(
        state, owner_domains, physical_domains, public_capacities
    )
    literal_distinct = ground_domains(frames.domains, frames.valid, frames.capacities)
    outer = state.variant_outer[:, :variant_limit]
    grid = _variant_frames(frames, outer)
    literal = jax.tree.map(lambda value: _gather_outer(value, outer), literal_distinct)
    raw, semantic_support, constraints, owner = _project_convention_beliefs(
        state, grid, literal, physical_domains, gotten, fireworks, discards
    )
    fallback = _literal_fallback(
        state,
        frames,
        literal_distinct,
        physical_domains,
        literal_gotten,
        fireworks,
        discards,
        subject,
    )
    return _assemble_beliefs(
        state,
        grid,
        semantic_support,
        constraints,
        raw,
        owner,
        fallback,
        physical_domains,
        subject,
        recipient,
    )
