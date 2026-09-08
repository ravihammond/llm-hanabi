"""Fixed-tensor qualifying-clue reduction for Early Game."""

from __future__ import annotations

from typing import NamedTuple

import jax.numpy as jnp
from flax import struct

from .connection_semantics import prerequisite_identities, resolve_prerequisites
from .copy_grounding import public_copy_capacities
from .good_touch_semantics import (
    GoodTouchClueGeometry,
    GoodTouchContext,
    GoodTouchProjection,
    project_good_touch,
)
from .play_semantics import (
    candidate_play_results,
    established_two_play_lanes,
    response_priority,
)
from .topology import Topology
from .trash_semantics import trash_identity_membership
from .types import (
    FULL_IDENTITY_MASK,
    IDENTITY_BITS,
    IDENTITY_COLORS,
    IDENTITY_RANKS,
    MAX_CARDS,
    MAX_PREREQUISITES,
    _PreAction,
    _SafeProjection,
)

NUM_CLUE_COMPONENTS = 10


class EarlyAlternatives(NamedTuple):
    """Boundary alternatives and independent clue value per target/component."""

    qualifying_alternative: jnp.ndarray
    clue_minimum_value: jnp.ndarray


@struct.dataclass
class EarlyClueTensor:
    """All topology-padded clue geometry on `[batch, target, clue, ...]`."""

    valid: jnp.ndarray
    hands: jnp.ndarray
    hand_domains: jnp.ndarray
    gotten: jnp.ndarray
    touched: jnp.ndarray
    newly_touched: jnp.ndarray
    chop_slot: jnp.ndarray
    focus_slot: jnp.ndarray
    focus_card_id: jnp.ndarray
    focus_domain: jnp.ndarray
    clue_is_color: jnp.ndarray
    clue_value: jnp.ndarray


def _focus_geometry(
    hands: jnp.ndarray,
    gotten: jnp.ndarray,
    touched: jnp.ndarray,
) -> tuple[jnp.ndarray, ...]:
    """Select newly touched cards, chop, and focus for the clue tensor."""

    newly_touched = touched & ~gotten[:, :, None, :]
    hand_size = hands.shape[2]
    slots = jnp.arange(hand_size, dtype=jnp.int32)
    hand_valid = hands >= 0
    chop_slot = jnp.min(
        jnp.where(hand_valid & ~gotten, slots[None, None, :], hand_size),
        axis=2,
    )
    new_count = jnp.sum(newly_touched, axis=3)
    leftmost_new = jnp.max(
        jnp.where(newly_touched, slots[None, None, None, :], -1), axis=3
    )
    leftmost_retouched = jnp.max(
        jnp.where(touched, slots[None, None, None, :], -1), axis=3
    )
    chop_touched = jnp.take_along_axis(
        touched,
        jnp.clip(chop_slot, 0, hand_size - 1)[:, :, None, None],
        axis=3,
    )[..., 0]
    focus_slot = jnp.where(
        new_count == 0,
        leftmost_retouched,
        jnp.where(
            (new_count >= 2) & chop_touched,
            chop_slot[:, :, None],
            leftmost_new,
        ),
    )
    safe_focus = jnp.clip(focus_slot, 0, hand_size - 1)
    broadcast_hands = jnp.broadcast_to(hands[:, :, None, :], touched.shape)
    focus_card = jnp.take_along_axis(broadcast_hands, safe_focus[..., None], axis=3)[
        ..., 0
    ]
    return newly_touched, chop_slot, focus_slot, focus_card


def _clue_geometry(
    summary: _SafeProjection,
    pre: _PreAction,
    topology: Topology,
) -> EarlyClueTensor:
    """Derive clue touches and canonical focus for every possible clue."""

    batch = jnp.arange(summary.early_game.shape[0], dtype=jnp.int32)[:, None, None]
    hands = summary.hand_card_ids
    safe_cards = jnp.clip(hands, 0, MAX_CARDS - 1)
    domains = summary.subject_identity_masks[batch, safe_cards]
    support = (domains[..., None] & IDENTITY_BITS) != 0
    clue_axis = jnp.arange(NUM_CLUE_COMPONENTS, dtype=jnp.int32)
    clue_is_color = clue_axis < 5
    clue_value = clue_axis % 5
    matches = jnp.where(
        clue_is_color[:, None],
        IDENTITY_COLORS[None, :] == clue_value[:, None],
        IDENTITY_RANKS[None, :] == clue_value[:, None],
    )
    touched = jnp.any(
        support[:, :, :, None, :] & matches[None, None, None, :, :], axis=4
    ).swapaxes(2, 3)
    gotten = summary.gotten[batch, safe_cards]
    newly_touched, chop_slot, focus_slot, focus_card = _focus_geometry(
        hands, gotten, touched
    )
    focus_domain = summary.subject_identity_masks[
        jnp.arange(summary.early_game.shape[0])[:, None, None],
        jnp.clip(focus_card, 0, MAX_CARDS - 1),
    ]
    player = jnp.arange(summary.hand_card_ids.shape[1], dtype=jnp.int32)
    target_valid = (player[None, :] < topology.num_players) & (
        player[None, :] != pre.actor[:, None]
    )
    valid = target_valid[:, :, None] & jnp.any(touched, axis=3)
    return EarlyClueTensor(
        valid=valid,
        hands=hands,
        hand_domains=domains,
        gotten=gotten,
        touched=touched,
        newly_touched=newly_touched,
        chop_slot=chop_slot,
        focus_slot=focus_slot,
        focus_card_id=focus_card,
        focus_domain=focus_domain,
        clue_is_color=clue_is_color,
        clue_value=clue_value,
    )


def _literal_clue_restriction(clues: EarlyClueTensor) -> jnp.ndarray:
    """Pack positive and negative literal restrictions for each clue."""

    clue_mask = jnp.bitwise_or.reduce(
        jnp.where(
            jnp.where(
                clues.clue_is_color[:, None],
                IDENTITY_COLORS[None, :] == clues.clue_value[:, None],
                IDENTITY_RANKS[None, :] == clues.clue_value[:, None],
            ),
            IDENTITY_BITS[None, :],
            jnp.uint32(0),
        ),
        axis=1,
    )
    return jnp.where(
        clues.touched,
        clue_mask[None, None, :, None],
        FULL_IDENTITY_MASK ^ clue_mask[None, None, :, None],
    )


def _good_touch(
    summary: _SafeProjection,
    pre: _PreAction,
    clues: EarlyClueTensor,
    context: GoodTouchContext,
) -> GoodTouchProjection:
    """Project every Early Game candidate through shared Good Touch logic."""

    num_players = summary.hand_card_ids.shape[1]
    recipient = summary.semantic_identity_masks
    restriction = _literal_clue_restriction(clues)
    candidate_shape = clues.touched.shape
    card_ids = jnp.broadcast_to(clues.hands[:, :, None, :], candidate_shape)
    source_domains = jnp.broadcast_to(
        clues.hand_domains[:, :, None, :], candidate_shape
    )
    targets = jnp.broadcast_to(
        jnp.arange(num_players, dtype=jnp.int8)[None, :, None],
        clues.valid.shape,
    )
    geometry = GoodTouchClueGeometry(
        valid=clues.valid,
        target_player=targets,
        card_ids=card_ids,
        source_identity_masks=source_domains,
        recipient_identity_masks=recipient[:, :, None, :] & restriction,
        touched=clues.touched,
        newly_touched=clues.newly_touched,
        focus_slot=clues.focus_slot,
        clue_identity_mask=jnp.bitwise_or.reduce(
            jnp.where(clues.touched, restriction, jnp.uint32(0)), axis=-1
        ),
    )
    return project_good_touch(summary, pre, geometry, context)


def _minimum_clue_value(
    clues: EarlyClueTensor,
    good_touch: GoodTouchProjection,
    new_finesse: jnp.ndarray,
) -> jnp.ndarray:
    """Return whether each clue newly gets a useful card or finesse connector."""

    # View 1 retains the giver's useful-card evidence independently of Follow.
    useful = good_touch.useful_identity_masks[..., 1, :] != 0
    newly_useful = clues.newly_touched & useful & ~good_touch.known_trash_by_card
    return clues.valid & (jnp.any(newly_useful, axis=-1) | new_finesse)


def _connection_meaning(
    summary: _SafeProjection,
    pre: _PreAction,
    clues: EarlyClueTensor,
    focus_identity: jnp.ndarray,
    topology: Topology,
    context: GoodTouchContext,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Recognize complete connections with the selected-clue prerequisite resolver."""

    gap, required_bits, needed = prerequisite_identities(summary, focus_identity)
    focus_ids = jnp.broadcast_to(clues.focus_card_id[..., None], required_bits.shape)
    targets = jnp.broadcast_to(
        jnp.arange(summary.hand_card_ids.shape[1])[None, :, None], focus_identity.shape
    )
    plan = resolve_prerequisites(
        summary, pre, required_bits, focus_ids, targets, topology, context
    )
    trash = jnp.take_along_axis(
        trash_identity_membership(summary, clues.focus_card_id),
        focus_identity.astype(jnp.int32)[..., None],
        axis=-1,
    )[..., 0]
    connected = (
        (gap > 0)
        & (gap <= MAX_PREREQUISITES)
        & ~trash
        & jnp.all(~needed | plan.found, axis=-1)
    )
    # The retained flag avoids materializing unrelated established-Play proofs.
    new_finesse = connected & jnp.any(needed & plan.finesse, axis=-1)
    return connected, new_finesse


def _two_save_copy_eligibility(
    summary: _SafeProjection,
    clues: EarlyClueTensor,
    focus_identity: jnp.ndarray,
) -> jnp.ndarray:
    """Recognize single visible copies and the documented double-chop exception."""

    support = (clues.hand_domains[..., None] & IDENTITY_BITS) != 0
    exact = (clues.hand_domains != 0) & (
        clues.hand_domains & (clues.hand_domains - jnp.uint32(1)) == 0
    )
    visible_count = jnp.sum(support & exact[..., None], axis=(1, 2), dtype=jnp.int8)
    chop_domains = jnp.take_along_axis(
        clues.hand_domains,
        jnp.clip(clues.chop_slot, 0, summary.hand_card_ids.shape[2] - 1)[..., None],
        axis=2,
    )[..., 0]
    chop_support = (chop_domains[..., None] & IDENTITY_BITS) != 0
    chop_count = jnp.sum(chop_support, axis=1, dtype=jnp.int8)
    focus_visible_count = jnp.take_along_axis(
        visible_count[:, None, :], focus_identity.astype(jnp.int32), axis=2
    )
    focus_chop_count = jnp.take_along_axis(
        chop_count[:, None, :], focus_identity.astype(jnp.int32), axis=2
    )
    return (focus_visible_count <= 1) | (
        (focus_visible_count == 2) & (focus_chop_count == 2)
    )


def _chop_protection_allowed(
    clues: EarlyClueTensor,
    focus_good: jnp.ndarray,
    known_trash: jnp.ndarray,
) -> jnp.ndarray:
    """Require a newly protected useful chop and no recipient Trash option."""

    slot = jnp.arange(clues.hands.shape[2], dtype=jnp.int32)
    focus_new = jnp.any(
        clues.newly_touched
        & (slot[None, None, None, :] == clues.focus_slot[..., None]),
        axis=3,
    )
    focus_on_chop = clues.focus_slot == clues.chop_slot[:, :, None]
    recipient_trash = jnp.any(known_trash, axis=3)
    return focus_new & focus_on_chop & focus_good & ~recipient_trash


def _save_meaning(
    summary: _SafeProjection,
    delayed_play_lanes: jnp.ndarray,
    clues: EarlyClueTensor,
    focus_identity: jnp.ndarray,
    play: jnp.ndarray,
    focus_good: jnp.ndarray,
    known_trash: jnp.ndarray,
) -> jnp.ndarray:
    """Apply focused Saves and full Save Principle to clue candidates."""

    colors = focus_identity // 5
    ranks = focus_identity % 5
    heights = jnp.take_along_axis(
        summary.public_fireworks[:, None, :], colors.astype(jnp.int32), axis=2
    )
    ready = heights == ranks
    remaining = jnp.take_along_axis(
        public_copy_capacities(summary.public_fireworks, summary.public_discards)[
            :, None, :
        ],
        focus_identity.astype(jnp.int32),
        axis=2,
    )
    five = (
        ~clues.clue_is_color[None, None, :]
        & (clues.clue_value[None, None, :] == 4)
        & (ranks == 4)
        & ~ready
    )
    two_eligible = _two_save_copy_eligibility(summary, clues, focus_identity)
    two_eligible &= ~jnp.take_along_axis(
        delayed_play_lanes[:, None, :], focus_identity, axis=2
    )
    two = (
        ~clues.clue_is_color[None, None, :]
        & (clues.clue_value[None, None, :] == 1)
        & (ranks == 1)
        & (remaining == 2)
        & (heights < 1)
        & two_eligible
    )
    trash = jnp.take_along_axis(
        trash_identity_membership(summary, clues.focus_card_id),
        focus_identity.astype(jnp.int32)[..., None],
        axis=-1,
    )[..., 0]
    critical = (remaining == 1) & (ranks != 4) & ~ready & ~trash
    base = _chop_protection_allowed(clues, focus_good, known_trash)
    return base & ~trash & (play | five | two | critical)


def _side_save_override(
    clues: EarlyClueTensor,
    focus_identity: jnp.ndarray,
    save: jnp.ndarray,
    good: jnp.ndarray,
    bad: jnp.ndarray,
    focus_good: jnp.ndarray,
) -> jnp.ndarray:
    """Allow unavoidable side Bad Touch only without a clean sibling Save."""

    sibling_index = jnp.where(
        clues.clue_is_color[None, None, :], 5 + focus_identity % 5, focus_identity // 5
    ).astype(jnp.int32)
    sibling_focus = jnp.take_along_axis(clues.focus_card_id, sibling_index, axis=2)
    sibling_save = jnp.take_along_axis(save, sibling_index, axis=2)
    sibling_good = jnp.take_along_axis(good, sibling_index, axis=2)
    exact_focus = (clues.focus_domain != 0) & (
        clues.focus_domain & (clues.focus_domain - jnp.uint32(1)) == 0
    )
    clean_sibling = (sibling_focus == clues.focus_card_id) & sibling_save & sibling_good
    return exact_focus & save & bad & focus_good & ~clean_sibling


def _direct_meaning(
    summary: _SafeProjection, clues: EarlyClueTensor
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Identify each focus and whether it is directly playable."""

    focus_support = (clues.focus_domain[..., None] & IDENTITY_BITS) != 0
    focus_identity = jnp.argmax(focus_support.astype(jnp.int8), axis=3)
    colors = focus_identity // 5
    ranks = focus_identity % 5
    heights = jnp.take_along_axis(
        summary.public_fireworks[:, None, :], colors.astype(jnp.int32), axis=2
    )
    direct = jnp.any(focus_support, axis=3) & (heights == ranks)
    return focus_identity, direct


def _candidate_clue_results(
    summary: _SafeProjection,
    pre: _PreAction,
    topology: Topology,
    context: GoodTouchContext,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Classify every legal clue before observer-variant reduction."""

    clues = _clue_geometry(summary, pre, topology)
    focus_identity, direct = _direct_meaning(summary, clues)
    connection, new_finesse = _connection_meaning(
        summary, pre, clues, focus_identity, topology, context
    )
    good_touch = _good_touch(summary, pre, clues, context)
    good, bad = good_touch.follow, good_touch.violation
    focus_good = ~good_touch.focus_bad
    play = direct | connection
    delayed = established_two_play_lanes(summary, pre, context)
    save = _save_meaning(
        summary,
        delayed,
        clues,
        focus_identity,
        play,
        focus_good,
        good_touch.known_trash_by_card,
    )
    side_override = _side_save_override(
        clues, focus_identity, save, good, bad, focus_good
    )
    route_need = (
        direct.astype(jnp.int8) + connection.astype(jnp.int8) + save.astype(jnp.int8)
    )
    capacity = (summary.good_touch_slots_available > 0)[:, None, None] & (
        route_need <= summary.route_slots_available[:, None, None]
    )
    legal = clues.valid & (summary.public_tokens > 0)[:, None, None]
    response = response_priority(summary, pre.actor)
    response_violation = (response.prompt | response.finesse)[:, None, None]
    recognized = play | save
    violations = (
        legal & capacity & (~recognized | (bad & ~side_override) | response_violation)
    )
    follows = (
        legal[..., None]
        & capacity[..., None]
        & jnp.stack((recognized, good, save), axis=3)
    )
    return follows, violations, _minimum_clue_value(clues, good_touch, new_finesse)


def _final_follow_exists(
    follows: jnp.ndarray,
    violations: jnp.ndarray,
    active: jnp.ndarray,
    variant_shape: tuple[int, int],
) -> jnp.ndarray:
    """Reduce matching candidates with the public variant hierarchy."""

    batch_size, variants = variant_shape
    rule_count = follows.shape[-1]
    candidate_count = follows.size // (batch_size * variants * rule_count)
    candidate_shape = (batch_size, variants, candidate_count)
    follows = follows.reshape(candidate_shape + (rule_count,))
    violations = violations.reshape(candidate_shape)
    active = active.reshape(variant_shape)
    universal = jnp.all(~active[..., None, None] | follows, axis=1)
    universal &= jnp.any(active, axis=1)[:, None, None]
    established = jnp.any(active[..., None] & violations, axis=1)
    final_follows = jnp.any(universal, axis=2) & ~established
    return jnp.any(final_follows, axis=1)


def early_alternative_exists(
    summary: _SafeProjection,
    pre: _PreAction,
    topology: Topology,
    context: GoodTouchContext,
    variant_shape: tuple[int, int],
) -> EarlyAlternatives:
    """Return following alternatives and independent universal clue value."""

    play_follows, play_violations = candidate_play_results(summary, pre.actor)
    clue_follows, clue_violations, clue_values = _candidate_clue_results(
        summary, pre, topology, context
    )
    # Filter every local rule row without changing the clue's classification.
    clue_follows &= clue_values[..., None]
    follows = jnp.concatenate(
        (
            play_follows,
            clue_follows.reshape(play_follows.shape[0], -1, play_follows.shape[-1]),
        ),
        axis=1,
    )
    violations = jnp.concatenate(
        (play_violations, clue_violations.reshape(play_violations.shape[0], -1)), axis=1
    )
    active = summary.variant_active & (summary.outer_observer == summary.subject_player)
    values = clue_values.reshape(variant_shape + clue_values.shape[1:])
    active_variants = active.reshape(variant_shape)
    minimum_value = jnp.all(~active_variants[..., None, None] | values, axis=1)
    minimum_value &= jnp.any(active_variants, axis=1)[:, None, None]
    return EarlyAlternatives(
        _final_follow_exists(follows, violations, active, variant_shape), minimum_value
    )
