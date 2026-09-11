"""Profiler-only projections retained from the shared HSM classifier."""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple

import jax
import jax.numpy as jnp

from .hierarchy import RuleKind
from .route_state import card_owner_and_slot
from .trash_semantics import known_trash_by_slot, trash_masks
from .types import (
    MAX_CARDS,
    CardNoteKind,
    HSMClassification,
    RouteKind,
    _SafeProjection,
)

if TYPE_CHECKING:
    from .machine import _ClassificationWork


class _ProfilerEvidence(NamedTuple):
    """Profiler-only projection retained from the shared classifier."""

    rule_follows: jax.Array
    rule_violations: jax.Array
    known_trash: jax.Array
    chop: jax.Array
    focus_card_id: jax.Array
    focus_slot: jax.Array
    direct_route: jax.Array
    prompt_route: jax.Array
    finesse_route: jax.Array
    good_touch: jax.Array
    good_touch_playable: jax.Array
    save_principle: jax.Array
    play_meaning: jax.Array
    five_save_meaning: jax.Array
    two_save_meaning: jax.Array
    critical_save_meaning: jax.Array
    card_note_masks: jax.Array
    ready_masks: jax.Array
    capacity_overflow: jax.Array
    minimum_value: jax.Array
    known_trash_by_card: jax.Array


class _ProfiledClassification(NamedTuple):
    """Narrow classification plus command-private profiler evidence."""

    result: HSMClassification
    evidence: _ProfilerEvidence


def _variant_any(value: jax.Array, work: _ClassificationWork) -> jax.Array:
    """Reduce a flattened Boolean projection over active variants."""

    shape = work.shape + value.shape[1:]
    active = work.variants.pre.active.reshape(work.shape)
    mask = active.reshape(active.shape + (1,) * (value.ndim - 1))
    return jnp.any(mask & value.reshape(shape), axis=2)


def _variant_all(value: jax.Array, work: _ClassificationWork) -> jax.Array:
    """Require a Boolean projection in every active actor variant."""

    shape = work.shape + value.shape[1:]
    active = work.variants.pre.active.reshape(work.shape)
    mask = active.reshape(active.shape + (1,) * (value.ndim - 1))
    universal = jnp.all(~mask | value.reshape(shape), axis=2)
    return universal & jnp.any(active, axis=2).reshape(
        active.shape[:2] + (1,) * (value.ndim - 1)
    )


def _profile_card_notes(views: _SafeProjection) -> tuple[jax.Array, jax.Array]:
    """Marginalize trusted variants with existential and definite rules."""

    active = views.variant_active & (views.outer_observer == views.subject_player)
    notes = jnp.bitwise_or.reduce(
        jnp.where(
            active[..., None, None, None],
            views.card_notes.masks,
            jnp.uint32(0),
        ),
        axis=1,
    )
    grounded = views.literal_grounded_masks[:, 0]
    possible = jnp.bitwise_or.reduce(
        jnp.where(
            active[..., None, None], views.card_notes.redundancy_possible_masks, 0
        ),
        axis=1,
    )
    possibly_useful = jnp.bitwise_or.reduce(
        jnp.where(active[..., None, None], views.card_notes.redundancy_useful_masks, 0),
        axis=1,
    )
    # An impossible identity supplies no counterexample to conditional Trash.
    literal_trash = views.literal_trash_masks[:, 0]
    notes = notes.at[..., int(CardNoteKind.GROUNDED)].set(grounded)
    notes = notes.at[..., int(CardNoteKind.TRASH)].set(
        trash_masks(grounded, literal_trash, possible, possibly_useful)
    )
    ready = jnp.bitwise_or.reduce(
        jnp.where(
            active[..., None, None, None],
            views.card_notes.ready_masks,
            jnp.uint32(0),
        ),
        axis=1,
    )
    return notes, ready


def _profile_known_trash(views: _SafeProjection) -> jax.Array:
    """Return definite known-trash cards for the inspected observer.

    Args:
        views: Existing projections indexed by game, variant, seat, and slot.

    Returns:
        A Boolean array indexed by game, seat, and slot.
    """
    active = views.variant_active & (views.outer_observer == views.subject_player)
    known_trash = known_trash_by_slot(views)
    every_variant = jnp.all(~active[..., None, None] | known_trash, axis=1)
    has_variant = jnp.any(active, axis=1)
    return every_variant & has_variant[:, None, None]


def _profile_focus(work: _ClassificationWork) -> tuple[jax.Array, jax.Array]:
    """Project focus-card coordinates from active action variants."""

    pre = work.variants.pre
    focus_id = jnp.max(
        jnp.where(pre.active, pre.focus_card_id, jnp.int8(-1)).reshape(work.shape),
        axis=2,
    )
    _, slots = card_owner_and_slot(pre.view.hand_card_ids)
    batch = jnp.arange(pre.active.shape[0], dtype=jnp.int32)
    focus_slot = slots[batch, jnp.clip(pre.focus_card_id, 0, MAX_CARDS - 1)]
    focus_slot = jnp.max(
        jnp.where(pre.active, focus_slot, -1).reshape(work.shape), axis=2
    )
    return focus_id, focus_slot


def _profile_evidence(work: _ClassificationWork) -> _ProfilerEvidence:
    """Reshape already-computed facts for profiler presentation."""

    variant = work.variants
    focus_id, focus_slot = _profile_focus(work)
    plan = variant.analysis.connection_plan
    plan_active = plan.valid[..., None]
    prompt = jnp.any(plan_active & (plan.prerequisite_kinds == 3), axis=(1, 2))
    finesse = jnp.any(plan_active & (plan.prerequisite_kinds == 4), axis=(1, 2))
    direct = jnp.any(variant.analysis.direct_play_lanes, axis=1)
    positions = jnp.arange(plan.prerequisite_kinds.shape[-1])
    remaining = positions < plan.prerequisite_count[..., None]
    established = jnp.all(
        ~remaining | (plan.prerequisite_kinds == int(RouteKind.PLAY)), axis=-1
    )
    direct |= jnp.any(plan.valid & established, axis=-1)
    connected = jnp.any(variant.analysis.connection_lanes, axis=1)
    card_notes, ready_masks = _profile_card_notes(work.views)
    rule_shape = work.shape + (len(RuleKind),)
    active = variant.pre.active.reshape(work.shape)
    rule_follows = jnp.all(
        ~active[..., None] | variant.rule_follows.reshape(rule_shape), axis=2
    )
    rule_violations = jnp.any(
        active[..., None] & variant.rule_violations.reshape(rule_shape), axis=2
    )
    return _ProfilerEvidence(
        rule_follows,
        rule_violations,
        _variant_all(variant.known_trash, work),
        _variant_all(variant.chop, work),
        focus_id,
        focus_slot,
        _variant_any(direct, work),
        _variant_any(prompt, work),
        _variant_any(finesse, work),
        rule_follows[..., int(RuleKind.GOOD_TOUCH)],
        _variant_all(variant.good_touch_playable, work) & work.result.follows,
        rule_follows[..., int(RuleKind.SAVE_PRINCIPLE)],
        _variant_any(direct | connected, work),
        _variant_any(jnp.any(variant.analysis.save.five_save, axis=1), work),
        _variant_any(jnp.any(variant.analysis.save.two_save, axis=1), work),
        _variant_any(jnp.any(variant.analysis.save.critical_save, axis=1), work),
        card_notes,
        ready_masks,
        work.result.capacity_overflow,
        work.minimum_value,
        _profile_known_trash(work.views),
    )
