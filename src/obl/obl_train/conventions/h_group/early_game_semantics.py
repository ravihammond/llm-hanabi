"""Fixed-tensor qualifying-clue reduction for Early Game."""

from __future__ import annotations

import jax.numpy as jnp
from flax import struct

from .connection_semantics import prompt_candidates
from .copy_grounding import public_copy_capacities
from .good_touch_semantics import (
    GoodTouchClueGeometry,
    GoodTouchContext,
    project_good_touch,
)
from .play_semantics import candidate_play_results, response_priority
from .topology import Topology
from .trash_semantics import trash_identity_membership
from .types import (
    FULL_IDENTITY_MASK,
    IDENTITY_BITS,
    IDENTITY_COLORS,
    IDENTITY_RANKS,
    MAX_CARDS,
    MAX_PREREQUISITES,
    NUM_IDENTITIES,
    MeaningKind,
    _PreAction,
    _SafeProjection,
)

NUM_CLUE_COMPONENTS = 10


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


def _clue_geometry(
    summary: _SafeProjection,
    pre: _PreAction,
    topology: Topology,
) -> EarlyClueTensor:
    """Derive clue touches and canonical focus for every possible clue."""

    batch = jnp.arange(summary.early_game.shape[0], dtype=jnp.int32)[:, None, None]
    hands = summary.hand_card_ids
    safe_cards = jnp.clip(hands, 0, MAX_CARDS - 1)
    domains = summary.identity_masks[batch, safe_cards]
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
    newly_touched = touched & ~gotten[:, :, None, :]
    hand_size = summary.hand_card_ids.shape[2]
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
    focus_domain = summary.identity_masks[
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


def _good_touch(
    summary: _SafeProjection,
    pre: _PreAction,
    clues: EarlyClueTensor,
    context: GoodTouchContext,
) -> tuple[jnp.ndarray, ...]:
    """Project every Early Game candidate through shared Good Touch logic."""

    batch_size = summary.early_game.shape[0]
    batch = jnp.arange(batch_size, dtype=jnp.int32)[:, None, None]
    num_players = summary.hand_card_ids.shape[1]
    safe_cards = jnp.clip(clues.hands, 0, MAX_CARDS - 1)
    recipient = summary.belief_masks[batch, safe_cards]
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
    restriction = jnp.where(
        clues.touched,
        clue_mask[None, None, :, None],
        FULL_IDENTITY_MASK ^ clue_mask[None, None, :, None],
    )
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
    )
    projection = project_good_touch(summary, pre, geometry, context)
    return (
        projection.follow,
        projection.violation,
        ~projection.focus_bad,
        projection.known_trash_by_card,
    )


def _connection_meaning(
    summary: _SafeProjection,
    pre: _PreAction,
    clues: EarlyClueTensor,
    focus_identity: jnp.ndarray,
    topology: Topology,
    context: GoodTouchContext,
) -> jnp.ndarray:
    """Recognize a complete Prompt/Finesse chain without creating routes."""

    colors = focus_identity // 5
    ranks = focus_identity % 5
    heights = jnp.take_along_axis(
        summary.public_fireworks[:, None, :], colors.astype(jnp.int32), axis=2
    )
    gap = ranks - heights
    q_axis = jnp.arange(MAX_PREREQUISITES, dtype=jnp.int32)
    required_identity = colors[..., None] * 5 + heights[..., None] + q_axis
    required_bits = jnp.left_shift(
        jnp.uint32(1),
        jnp.clip(required_identity, 0, NUM_IDENTITIES - 1).astype(jnp.uint32),
    )
    needed = q_axis[None, None, None, :] < gap[..., None]

    num_players = summary.hand_card_ids.shape[1]
    hand_size = summary.hand_card_ids.shape[2]
    hands = summary.hand_card_ids
    safe_cards = jnp.clip(hands, 0, MAX_CARDS - 1)
    focus_ids = jnp.broadcast_to(clues.focus_card_id[..., None], required_bits.shape)
    prompt_facts = prompt_candidates(
        summary, pre, required_bits, focus_ids, topology, context
    )
    prompt, prompt_owner_count = prompt_facts[:2]

    batch = jnp.arange(summary.early_game.shape[0], dtype=jnp.int32)[:, None, None]
    effective = summary.gotten[batch, safe_cards]
    slots = jnp.arange(hand_size, dtype=jnp.int32)
    finesse_slot = jnp.max(
        jnp.where((hands >= 0) & ~effective, slots[None, None, :], -1), axis=2
    )
    finesse_card = jnp.take_along_axis(
        hands, jnp.clip(finesse_slot, 0, hand_size - 1)[..., None], axis=2
    )[..., 0]
    finesse_domain = summary.identity_masks[
        jnp.arange(summary.early_game.shape[0])[:, None],
        jnp.clip(finesse_card, 0, MAX_CARDS - 1),
    ]
    owner_distance = (
        jnp.arange(num_players)[None, :] - pre.actor[:, None]
    ) % topology.num_players
    target_distance = (
        jnp.arange(num_players)[None, :] - pre.actor[:, None]
    ) % topology.num_players
    between = (owner_distance[:, None, :] > 0) & (
        owner_distance[:, None, :] < target_distance[:, :, None]
    )
    meanings = summary.meaning_masks[batch, safe_cards, int(MeaningKind.FINESSE)]
    blocked = jnp.any((hands >= 0) & (meanings != 0), axis=2)
    finesse_owner = between[:, :, None, :] & ~blocked[:, None, None, :] & (
        finesse_slot[:, None, None, :] >= 0
    ) & (finesse_domain[:, None, None, :] & required_bits[..., 0, None]) != 0 & (
        prompt_owner_count[..., 0, None] == 0
    )
    finesse = jnp.sum(finesse_owner, axis=3) == 1
    found = prompt.at[..., 0].set(prompt[..., 0] | finesse)
    trash = jnp.take_along_axis(
        trash_identity_membership(summary)[:, None, :],
        focus_identity.astype(jnp.int32),
        axis=2,
    )
    return (
        (gap > 0)
        & (gap <= MAX_PREREQUISITES)
        & ~trash
        & jnp.all(~needed | found, axis=3)
    )


def _save_meaning(
    summary: _SafeProjection,
    pre: _PreAction,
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
    two_eligible = (focus_visible_count <= 1) | (
        (focus_visible_count == 2) & (focus_chop_count == 2)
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
        trash_identity_membership(summary)[:, None, :],
        focus_identity.astype(jnp.int32),
        axis=2,
    )
    critical = (remaining == 1) & (ranks != 4) & ~ready & ~trash
    slot = jnp.arange(summary.hand_card_ids.shape[2], dtype=jnp.int32)
    focus_new = jnp.any(
        clues.newly_touched
        & (slot[None, None, None, :] == clues.focus_slot[..., None]),
        axis=3,
    )
    focus_on_chop = clues.focus_slot == clues.chop_slot[:, :, None]
    recipient_trash = jnp.any(known_trash, axis=3)
    base = focus_new & focus_on_chop & focus_good & ~recipient_trash
    return base & ~trash & (play | five | two | critical)


def _candidate_clue_results(
    summary: _SafeProjection,
    pre: _PreAction,
    topology: Topology,
    context: GoodTouchContext,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Classify every legal clue before observer-variant reduction."""

    clues = _clue_geometry(summary, pre, topology)
    focus_support = (clues.focus_domain[..., None] & IDENTITY_BITS) != 0
    focus_identity = jnp.argmax(focus_support.astype(jnp.int8), axis=3)
    colors = focus_identity // 5
    ranks = focus_identity % 5
    heights = jnp.take_along_axis(
        summary.public_fireworks[:, None, :], colors.astype(jnp.int32), axis=2
    )
    direct = jnp.any(focus_support, axis=3) & (heights == ranks)
    connection = _connection_meaning(
        summary, pre, clues, focus_identity, topology, context
    )
    good, bad, focus_good, known_trash = _good_touch(summary, pre, clues, context)
    play = direct | connection
    save = _save_meaning(
        summary, pre, clues, focus_identity, play, focus_good, known_trash
    )
    sibling_index = jnp.where(
        clues.clue_is_color[None, None, :], 5 + ranks, colors
    ).astype(jnp.int32)
    sibling_focus = jnp.take_along_axis(clues.focus_card_id, sibling_index, axis=2)
    sibling_save = jnp.take_along_axis(save, sibling_index, axis=2)
    sibling_good = jnp.take_along_axis(good, sibling_index, axis=2)
    exact_focus = (clues.focus_domain != 0) & (
        clues.focus_domain & (clues.focus_domain - jnp.uint32(1)) == 0
    )
    clean_sibling = (sibling_focus == clues.focus_card_id) & sibling_save & sibling_good
    side_override = exact_focus & save & bad & focus_good & ~clean_sibling
    route_need = (
        direct.astype(jnp.int8) + connection.astype(jnp.int8) + save.astype(jnp.int8)
    )
    capacity = (summary.good_touch_slots_available > 0)[:, None, None] & (
        route_need <= summary.route_slots_available[:, None, None]
    )
    legal = clues.valid & (summary.public_tokens > 0)[:, None, None]
    response = response_priority(summary)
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
    return follows, violations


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
) -> jnp.ndarray:
    """Return whether one matching play or clue final-follows per game."""

    play = candidate_play_results(summary, pre.actor)
    clues = _candidate_clue_results(summary, pre, topology, context)
    follows = jnp.concatenate(
        (play[0], clues[0].reshape(play[0].shape[0], -1, play[0].shape[2])), axis=1
    )
    violations = jnp.concatenate(
        (play[1], clues[1].reshape(play[1].shape[0], -1)), axis=1
    )
    active = summary.variant_active & (summary.outer_observer == summary.subject_player)
    return _final_follow_exists(follows, violations, active, variant_shape)
