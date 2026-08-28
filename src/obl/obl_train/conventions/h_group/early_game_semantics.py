"""Fixed-tensor qualifying-clue reduction for Early Game."""

from __future__ import annotations

import jax.numpy as jnp
from flax import struct

from .good_touch_semantics import GoodTouchClueGeometry, project_good_touch
from .types import (
    FULL_IDENTITY_MASK,
    MAX_CARDS,
    MAX_PREREQUISITES,
    NUM_IDENTITIES,
    CardZone,
    _PreAction,
    HSMState,
    RouteKind,
)
from .route_state import effective_gotten
from .source_state import source_capacity_available
from .topology import Topology
from .trash_semantics import trash_identity_membership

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
    summary: HSMState,
    pre: _PreAction,
    topology: Topology,
) -> EarlyClueTensor:
    """Derive literal touches and canonical focus for every possible clue."""

    batch = jnp.arange(summary.early_game.shape[0], dtype=jnp.int32)[:, None, None]
    hands = summary.hand_card_ids
    safe_cards = jnp.clip(hands, 0, MAX_CARDS - 1)
    domains = pre.visible_identity_masks[batch, safe_cards]
    identities = jnp.arange(NUM_IDENTITIES, dtype=jnp.int32)
    bits = jnp.left_shift(jnp.uint32(1), identities.astype(jnp.uint32))
    support = (domains[..., None] & bits) != 0
    clue_axis = jnp.arange(NUM_CLUE_COMPONENTS, dtype=jnp.int32)
    clue_is_color = clue_axis < 5
    clue_value = clue_axis % 5
    matches = jnp.where(
        clue_is_color[:, None],
        identities[None, :] // 5 == clue_value[:, None],
        identities[None, :] % 5 == clue_value[:, None],
    )
    touched = jnp.any(
        support[:, :, :, None, :] & matches[None, None, None, :, :], axis=4
    ).swapaxes(2, 3)
    gotten = effective_gotten(summary)[batch, safe_cards]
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
    focus_domain = pre.visible_identity_masks[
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
    summary: HSMState,
    pre: _PreAction,
    clues: EarlyClueTensor,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Project every Early Game candidate through shared Good Touch logic."""

    batch_size = summary.early_game.shape[0]
    batch = jnp.arange(batch_size, dtype=jnp.int32)[:, None, None]
    num_players = summary.hand_card_ids.shape[1]
    players = jnp.arange(num_players, dtype=jnp.int32)[None, :, None]
    safe_cards = jnp.clip(clues.hands, 0, MAX_CARDS - 1)
    literal = summary.literal_identity_masks[batch, players, safe_cards]
    identities = jnp.arange(NUM_IDENTITIES, dtype=jnp.int32)
    bits = jnp.left_shift(jnp.uint32(1), identities.astype(jnp.uint32))
    clue_mask = jnp.bitwise_or.reduce(
        jnp.where(
            jnp.where(
                clues.clue_is_color[:, None],
                identities[None, :] // 5 == clues.clue_value[:, None],
                identities[None, :] % 5 == clues.clue_value[:, None],
            ),
            bits[None, :],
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
        recipient_identity_masks=literal[:, :, None, :] & restriction,
        touched=clues.touched,
        newly_touched=clues.newly_touched,
        focus_slot=clues.focus_slot,
    )
    projection = project_good_touch(summary, pre, geometry)
    return projection.follow, ~projection.focus_bad, projection.known_trash_by_card


def _connection_meaning(
    summary: HSMState,
    pre: _PreAction,
    clues: EarlyClueTensor,
    focus_identity: jnp.ndarray,
    topology: Topology,
) -> jnp.ndarray:
    """Recognize a complete Prompt/Finesse chain without creating routes."""

    colors = focus_identity // 5
    ranks = focus_identity % 5
    heights = jnp.take_along_axis(
        summary.fireworks[:, None, :], colors.astype(jnp.int32), axis=2
    )
    gap = ranks - heights
    q_axis = jnp.arange(MAX_PREREQUISITES, dtype=jnp.int32)
    required_identity = colors[..., None] * 5 + heights[..., None] + q_axis
    required_bits = jnp.left_shift(
        jnp.uint32(1),
        jnp.clip(required_identity, 0, NUM_IDENTITIES - 1).astype(jnp.uint32),
    )
    needed = q_axis[None, None, None, :] < gap[..., None]

    batch = jnp.arange(summary.early_game.shape[0], dtype=jnp.int32)[:, None, None]
    num_players = summary.hand_card_ids.shape[1]
    hand_size = summary.hand_card_ids.shape[2]
    players = jnp.arange(num_players, dtype=jnp.int32)[None, :, None]
    hands = summary.hand_card_ids
    safe_cards = jnp.clip(hands, 0, MAX_CARDS - 1)
    literal = summary.literal_identity_masks[batch, players, safe_cards]
    option = (hands[:, None, None, None, :, :] >= 0) & summary.literal_gotten[
        batch, safe_cards
    ][:, None, None, None, :, :] & (
        literal[:, None, None, None, :, :] & required_bits[..., None, None]
    ) != 0
    option &= (
        hands[:, None, None, None, :, :] != clues.focus_card_id[..., None, None, None]
    )
    active_owner = jnp.arange(num_players) < topology.num_players
    option &= active_owner[None, None, None, None, :, None]
    exact = option & (
        literal[:, None, None, None, :, :] == required_bits[..., None, None]
    )
    selected = jnp.where(jnp.any(exact, axis=(4, 5))[..., None, None], exact, option)
    prompt_owner_count = jnp.sum(jnp.any(selected, axis=5), axis=4)
    prompt = prompt_owner_count == 1

    effective = effective_gotten(summary)[batch, safe_cards]
    slots = jnp.arange(hand_size, dtype=jnp.int32)
    finesse_slot = jnp.max(
        jnp.where((hands >= 0) & ~effective, slots[None, None, :], -1), axis=2
    )
    finesse_card = jnp.take_along_axis(
        hands, jnp.clip(finesse_slot, 0, hand_size - 1)[..., None], axis=2
    )[..., 0]
    finesse_domain = pre.visible_identity_masks[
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
    blocked = jnp.any(
        summary.route_active[:, :, None]
        & (summary.route_kind[:, :, None] == int(RouteKind.FINESSE))
        & (summary.route_owner[:, :, None] == jnp.arange(num_players)[None, None, :]),
        axis=1,
    )
    finesse_owner = between[:, :, None, :] & ~blocked[:, None, None, :] & (
        finesse_slot[:, None, None, :] >= 0
    ) & (finesse_domain[:, None, None, :] & required_bits[..., 0, None]) != 0 & (
        prompt_owner_count[..., 0, None] == 0
    )
    finesse = jnp.sum(finesse_owner, axis=3) == 1
    found = prompt.at[..., 0].set(prompt[..., 0] | finesse)
    trash = jnp.take_along_axis(
        trash_identity_membership(summary, pre)[:, None, :],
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
    summary: HSMState,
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
        summary.fireworks[:, None, :], colors.astype(jnp.int32), axis=2
    )
    ready = heights == ranks
    played = heights > ranks
    copies = jnp.asarray([3, 2, 2, 2, 1], dtype=jnp.int8)[ranks]
    discarded = jnp.take_along_axis(
        summary.discard_counts[:, None, :], focus_identity.astype(jnp.int32), axis=2
    )
    remaining = copies - discarded - played.astype(jnp.int8)
    five = (
        ~clues.clue_is_color[None, None, :]
        & (clues.clue_value[None, None, :] == 4)
        & (ranks == 4)
        & ~ready
    )
    identities = jnp.arange(NUM_IDENTITIES, dtype=jnp.int32)
    bits = jnp.left_shift(jnp.uint32(1), identities.astype(jnp.uint32))
    support = (clues.hand_domains[..., None] & bits) != 0
    exact = (clues.hand_domains != 0) & (
        clues.hand_domains & (clues.hand_domains - jnp.uint32(1)) == 0
    )
    visible_count = jnp.sum(support & exact[..., None], axis=(1, 2), dtype=jnp.int8)
    chop_domains = jnp.take_along_axis(
        clues.hand_domains,
        jnp.clip(clues.chop_slot, 0, summary.hand_card_ids.shape[2] - 1)[..., None],
        axis=2,
    )[..., 0]
    chop_support = (chop_domains[..., None] & bits) != 0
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
        trash_identity_membership(summary, pre)[:, None, :],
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


def qualifying_clue_remains(
    summary: HSMState,
    pre: _PreAction,
    topology: Topology,
) -> jnp.ndarray:
    """Reduce all legal non-Tempo Play/Connection/Save clues once."""

    clues = _clue_geometry(summary, pre, topology)
    identity_bits = jnp.left_shift(
        jnp.uint32(1), jnp.arange(NUM_IDENTITIES, dtype=jnp.uint32)
    )
    focus_support = (clues.focus_domain[..., None] & identity_bits) != 0
    focus_identity = jnp.argmax(focus_support.astype(jnp.int8), axis=3)
    colors = focus_identity // 5
    ranks = focus_identity % 5
    heights = jnp.take_along_axis(
        summary.fireworks[:, None, :], colors.astype(jnp.int32), axis=2
    )
    direct = jnp.any(focus_support, axis=3) & (heights == ranks)
    connection = _connection_meaning(summary, pre, clues, focus_identity, topology)
    good, focus_good, known_trash = _good_touch(summary, pre, clues)
    play = direct | connection
    save = _save_meaning(
        summary, pre, clues, focus_identity, play, focus_good, known_trash
    )
    tempo = direct & ~jnp.any(clues.newly_touched, axis=3) & ~connection
    route_need = (
        direct.astype(jnp.int8) + connection.astype(jnp.int8) + save.astype(jnp.int8)
    )
    route_space = jnp.sum(~summary.route_active, axis=1, dtype=jnp.int8)
    capacity = source_capacity_available(summary)[:, None, None] & (
        route_need <= route_space[:, None, None]
    )
    qualifies = (
        clues.valid
        & (summary.information_tokens > 0)[:, None, None]
        & capacity
        & (((play & good) | save) & ~tempo)
    )
    return jnp.any(qualifies, axis=(1, 2))
