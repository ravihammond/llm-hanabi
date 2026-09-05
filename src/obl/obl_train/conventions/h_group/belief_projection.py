"""Exact literal and trusted joint belief projection."""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp

from .card_notes import (
    _prompt_reason_masks,
    compile_promises,
    condition_card_notes,
    effective_route_indices,
)
from .copy_grounding import ground_domains, repair_grounding
from .trash_semantics import unreachable_identity_mask
from .types import (
    FULL_IDENTITY_MASK,
    IDENTITY_BITS,
    MAX_CARDS,
    NUM_IDENTITIES,
    HSMState,
    _BeliefProjection,
    _GroundingContext,
    _PromiseProjection,
)


class _LiteralFrames(NamedTuple):
    """Distinct observer/owner physical assignment frames."""

    domains: jax.Array
    valid: jax.Array
    capacities: jax.Array
    outer_cards: jax.Array
    owner_cards: jax.Array
    distinct: jax.Array


class _VariantFrames(NamedTuple):
    """Literal frames gathered for each trusted observer variant."""

    domains: jax.Array
    valid: jax.Array
    capacities: jax.Array
    outer_cards: jax.Array
    owner_cards: jax.Array
    distinct: jax.Array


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
) -> _LiteralFrames:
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
    capacities = jnp.maximum(
        public_capacities[:, None, None] - visible, jnp.int8(0)
    )
    return _LiteralFrames(
        domains, valid, capacities, outer_cards, owner_cards, distinct
    )


def _gather_outer(values: jax.Array, outer: jax.Array) -> jax.Array:
    """Gather a distinct-observer axis into the stored variant axis."""

    batch = jnp.arange(values.shape[0], dtype=jnp.int32)[:, None]
    safe = jnp.clip(outer.astype(jnp.int32), 0, values.shape[1] - 1)
    return values[batch, safe]


def _gather_owner(values: jax.Array, owner: jax.Array) -> jax.Array:
    """Gather one modeled-owner frame for each batch/variant coordinate."""

    batch_size, variant_count = values.shape[:2]
    batch = jnp.arange(batch_size, dtype=jnp.int32)[:, None]
    variant = jnp.arange(variant_count, dtype=jnp.int32)[None, :]
    selected = (
        jnp.broadcast_to(owner[:, None], (batch_size, variant_count))
        if owner.ndim == 1
        else owner
    )
    return values[batch, variant, selected]


def _variant_frames(frames: _LiteralFrames, outer: jax.Array) -> _VariantFrames:
    """Gather literal frame data for every semantic variant."""

    return _VariantFrames(*(_gather_outer(value, outer) for value in frames))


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
    membership = gotten[..., None] & exact[..., None] & (
        domains[..., None] == IDENTITY_BITS
    )
    return jnp.sum(membership, axis=-2, dtype=jnp.int8)


def _owner_trash_masks(
    state: HSMState,
    grid: _VariantFrames,
    grounded_masks: jax.Array,
    physical_domains: jax.Array,
    gotten: jax.Array,
    outer: jax.Array,
    fireworks: jax.Array,
    discards: jax.Array,
) -> jax.Array:
    """Return physically established Trash identities for each frame."""

    batch_size, variant_count, num_players = grid.owner_cards.shape[:3]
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
    owner_hidden = _exact_gotten_counts(
        grounded_masks[..., hand_size:], owner_gotten
    )
    counts = visible + outer_hidden + jnp.where(
        grid.distinct[..., None], owner_hidden, jnp.int8(0)
    )
    duplicate = jnp.bitwise_or.reduce(
        jnp.where(counts >= 2, IDENTITY_BITS, jnp.uint32(0)), axis=-1
    )
    return duplicate | unreachable_identity_mask(fireworks, discards)[:, None, None]


def _owner_hand_masks(
    grid: _VariantFrames, identity_masks: jax.Array, hand_size: int
) -> jax.Array:
    """Select each modeled owner's own-hand half from joint frames."""

    return jnp.where(
        grid.distinct[..., None],
        identity_masks[..., hand_size:],
        identity_masks[..., :hand_size],
    )


def _promise_capacity(
    raw: _PromiseProjection,
    physical_domains: jax.Array,
    outer: jax.Array,
    distinct: jax.Array,
    unreachable: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Consume capacity for exact promised cards visible outside each frame."""

    exact = physical_domains[..., None] == IDENTITY_BITS
    counts = jnp.sum(
        raw.promised[..., None] & exact[:, None], axis=3, dtype=jnp.int8
    )
    total = jnp.sum(counts, axis=2, dtype=jnp.int8)
    outer_counts = _gather_owner(counts, outer)
    visible = total[:, :, None] - outer_counts[:, :, None]
    visible -= jnp.where(distinct[..., None], counts, jnp.int8(0))
    physical_allowed = (raw.local_masks & physical_domains[:, None]) != 0
    useful = (physical_domains[:, None] & unreachable[:, None, None, None]) == 0
    invalid = raw.promised & ~(physical_allowed & useful)
    invalid_by_owner = jnp.any(invalid, axis=3).astype(jnp.int8)
    visible_invalid = jnp.sum(invalid_by_owner, axis=2, dtype=jnp.int8)
    visible_invalid = visible_invalid[:, :, None] - _gather_owner(
        invalid_by_owner, outer
    )[:, :, None]
    visible_invalid -= jnp.where(distinct, invalid_by_owner, jnp.int8(0))
    feasible = jnp.all(visible <= 1, axis=3) & (visible_invalid == 0)
    capacity = jnp.maximum(jnp.int8(1) - visible, jnp.int8(0))
    return capacity, feasible, visible


def _conditioned_frames(
    state: HSMState,
    grid: _VariantFrames,
    literal: object,
    raw: _PromiseProjection,
    trash: jax.Array,
    physical_domains: jax.Array,
    unreachable: jax.Array,
) -> tuple[jax.Array, ...]:
    """Build local semantic domains and joint useful-promise capacities."""

    batch_size, variants, owners = grid.owner_cards.shape[:3]
    hand_size = grid.owner_cards.shape[-1]
    outer = state.variant_outer[:, :variants]
    batch = jnp.arange(batch_size, dtype=jnp.int32)[:, None]
    variant = jnp.arange(variants, dtype=jnp.int32)[None, :]
    safe_outer = jnp.clip(outer.astype(jnp.int32), 0, owners - 1)
    outer_local = raw.local_masks[batch, variant, safe_outer]
    outer_local &= state.variant_guard_masks[:, :variants]
    outer_local = jnp.broadcast_to(
        outer_local[:, :, None], grid.outer_cards.shape
    )
    local = jnp.concatenate((outer_local, raw.local_masks), axis=-1)
    outer_promised = raw.promised[batch, variant, safe_outer]
    outer_promised = jnp.broadcast_to(
        outer_promised[:, :, None], grid.outer_cards.shape
    )
    promised = jnp.concatenate((outer_promised, raw.promised), axis=-1)
    eligible = literal.identity_masks & local
    domains = eligible & jnp.where(
        promised, ~trash[..., None], jnp.bitwise_not(jnp.uint32(0))
    )
    promise_capacities, visible_feasible, visible = _promise_capacity(
        raw, physical_domains, safe_outer, grid.distinct, unreachable
    )
    promise_minimums = jnp.maximum(
        raw.promise_minimums[:, :, None] - visible, jnp.int8(0)
    )
    return (
        domains,
        promised,
        promise_capacities,
        promise_minimums,
        visible_feasible,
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
    scattered = result.reshape(rows, MAX_CARDS).at[row, cards].set(
        flat_values, mode="drop"
    )
    return scattered.reshape(result.shape)


def _stable_subject_masks(
    state: HSMState,
    grid: _VariantFrames,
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
    result = _scatter_view_cards(result, grid.outer_cards[:, :, 0], selected[..., :hand_size])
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
    grid: _VariantFrames,
    semantic_support: object,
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
    hands = jnp.broadcast_to(
        state.hand_card_ids[:, None], raw_promised.shape
    )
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
    frames: _LiteralFrames,
    literal_distinct: object,
    physical_domains: jax.Array,
    literal_gotten: jax.Array,
    fireworks: jax.Array,
    discards: jax.Array,
    subject: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Project literal Grounded and Trash without a semantic variant."""

    outer = subject[:, None]
    grid = _variant_frames(frames, outer)
    literal = jax.tree.map(
        lambda value: _gather_outer(value, outer), literal_distinct
    )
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
    grid: _VariantFrames,
    literal: object,
    raw: _PromiseProjection,
    trash: jax.Array,
    physical_domains: jax.Array,
    unreachable: jax.Array,
    outer: jax.Array,
) -> tuple[object, jax.Array, jax.Array, jax.Array]:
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
        project_duplicate_trash=True,
    )
    return semantic_support, promised, capacities, minimums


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
    stored = outer >= 0
    semantic_support, promised, promise_capacities, promise_minimums = (
        _repair_semantic_support(
            state, grid, literal, raw, trash, physical_domains, unreachable, outer
        )
    )
    hand_size = state.hand_card_ids.shape[2]
    grounded = _owner_hand_masks(grid, literal.identity_masks, hand_size)
    conditioned = _owner_hand_masks(grid, semantic_support.identity_masks, hand_size)
    grounded = jnp.where(stored[..., None, None], grounded, jnp.uint32(0))
    conditioned = jnp.where(semantic_support.feasible[..., None], conditioned, 0)
    observer_feasible = _gather_owner(semantic_support.feasible, jnp.clip(outer, 0))
    feasible = stored & observer_feasible
    active = feasible[..., None] & semantic_support.feasible
    effective_indices = effective_route_indices(state, conditioned, variant_limit)
    notes = condition_card_notes(
        raw,
        grounded_masks=grounded,
        semantic_identity_masks=conditioned,
        duplicate_identity_masks=_owner_hand_masks(
            grid, semantic_support.duplicate_identity_masks, hand_size
        ),
        trash_identity_masks=trash,
        active=active,
        prompt_reason_masks=_prompt_reason_masks(
            state, effective_indices, variant_limit
        ),
    )
    literal_grounded_masks, literal_trash_masks = _literal_fallback(
        state,
        frames,
        literal_distinct,
        physical_domains,
        literal_gotten,
        fireworks,
        discards,
        subject,
    )
    return _BeliefProjection(
        subject_identity_masks=_stable_subject_masks(
            state,
            grid,
            semantic_support.identity_masks,
            physical_domains,
            subject,
        ),
        grounded_masks=grounded,
        semantic_identity_masks=conditioned,
        literal_grounded_masks=literal_grounded_masks,
        literal_trash_masks=literal_trash_masks,
        effective_route_indices=effective_indices,
        card_notes=notes,
        variant_feasible=feasible,
        grounding=_grounding_context(
            state,
            grid,
            semantic_support,
            promised,
            promise_capacities,
            promise_minimums,
            raw.promised,
            subject,
            recipient,
        ),
    )
