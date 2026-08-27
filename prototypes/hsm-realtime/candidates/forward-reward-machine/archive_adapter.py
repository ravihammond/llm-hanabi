"""Project canonical replay state into bounded reward-machine evidence."""

from __future__ import annotations

import jax
import jax.numpy as jnp

from obl.obl_train.conventions.h_group.replay.hand_geometry import select_focus_slot
from obl.obl_train.conventions.h_group.replay.normalization import (
    canonical_transition_from_action_id,
)
from obl.obl_train.conventions.h_group.replay.state import CardZone

from reward_machine import (
    MAX_CARDS,
    MAX_HAND_SIZE,
    MAX_PLAYERS,
    InitialPublicState,
    PostActionEvidence,
    PreActionEvidence,
    PublicTurnEvidence,
)
from route_state import effective_gotten
from topology import DEFAULT_TOPOLOGY, TopologySpec


def validate_archive_topology(lane: object, topology: TopologySpec) -> None:
    """Reject an eager archive batch compiled for a different topology."""

    archive = lane.archive
    values = (archive.num_players, archive.hand_size)
    if any(isinstance(value, jax.core.Tracer) for value in values):
        return
    if not bool(jnp.all(archive.num_players == topology.num_players)):
        raise ValueError("archive player count does not match reward topology")
    if not bool(jnp.all(archive.hand_size == topology.hand_size)):
        raise ValueError("archive hand size does not match reward topology")


def _gather_boundary(values: jnp.ndarray, boundary: jnp.ndarray) -> jnp.ndarray:
    """Gather one boundary-indexed row independently for every batch lane."""

    batch = jnp.arange(boundary.shape[0], dtype=jnp.int32)
    return values[batch, boundary.astype(jnp.int32)]


def initial_public_state_from_lane(
    lane: object, topology: TopologySpec = DEFAULT_TOPOLOGY
) -> InitialPublicState:
    """Project batched boundary-zero archive facts into initial machine state."""

    validate_archive_topology(lane, topology)
    archive = lane.archive
    card_axis = jnp.arange(MAX_CARDS, dtype=jnp.int32)
    card_valid = card_axis[None, :] < archive.card_count[:, None]
    return InitialPublicState(
        generation_id=archive.generation_id,
        current_player=archive.current_player[:, 0],
        information_tokens=archive.information_tokens[:, 0],
        life_tokens=archive.life_tokens[:, 0],
        fireworks=archive.fireworks[:, 0],
        discard_counts=archive.discard_counts[:, 0],
        terminal=archive.terminal[:, 0],
        hand_card_ids=archive.hand_card_ids[:, 0],
        card_valid=card_valid,
        card_zone=archive.card_zone[:, 0],
        card_owner=archive.card_owner_seat[:, 0],
        card_slot=archive.card_slot[:, 0],
        literal_identity_masks=archive.literal_identity_mask_before[:, 0],
        literal_gotten=archive.literal_gotten_before[:, 0],
    )


def _pre_action_geometry(
    archive: object,
    boundary: jnp.ndarray,
    transition: object,
    reward_summary: object,
) -> tuple[jnp.ndarray, ...]:
    """Derive clue touch/focus and observer-visible masks before transition."""

    batch_size = boundary.shape[0]
    batch = jnp.arange(batch_size, dtype=jnp.int32)
    actor = _gather_boundary(archive.current_player, boundary)
    hands = _gather_boundary(archive.hand_card_ids, boundary)
    zones = _gather_boundary(archive.card_zone, boundary)
    owners = _gather_boundary(archive.card_owner_seat, boundary)
    literal = _gather_boundary(archive.literal_identity_mask_before, boundary)
    gotten = effective_gotten(reward_summary)
    target = jnp.clip(transition.target_player.astype(jnp.int32), 0, MAX_PLAYERS - 1)
    target_cards = hands[batch, target]
    safe_target_cards = jnp.clip(target_cards, 0, MAX_CARDS - 1)
    identities = archive.card_identity[batch[:, None], safe_target_cards]
    attributes = jnp.where(
        transition.clue_is_color[:, None], identities // 5, identities % 5
    )
    touched_slots = (target_cards >= 0) & (attributes == transition.clue_value[:, None])
    scatter_cards = jnp.where(target_cards >= 0, target_cards, MAX_CARDS)
    touched = jnp.zeros((batch_size, MAX_CARDS), dtype=jnp.bool_)
    touched = touched.at[batch[:, None], scatter_cards].set(touched_slots, mode="drop")
    gotten_slots = gotten[batch[:, None], safe_target_cards] & (target_cards >= 0)
    focus_slot = select_focus_slot(
        touched_slots,
        gotten_slots,
        target_cards >= 0,
        archive.hand_size,
    )
    safe_focus_slot = jnp.clip(focus_slot, 0, MAX_HAND_SIZE - 1)
    focus_card = target_cards[batch, safe_focus_slot]
    safe_focus = jnp.clip(focus_card, 0, MAX_CARDS - 1)
    focus_identity = archive.card_identity[batch, safe_focus]
    focus_mask = jnp.where(
        focus_card >= 0,
        jnp.left_shift(jnp.uint32(1), focus_identity.astype(jnp.uint32)),
        jnp.uint32(0),
    )
    card_axis = jnp.arange(MAX_CARDS, dtype=jnp.int32)
    identity_bits = jnp.left_shift(
        jnp.uint32(1), archive.card_identity.astype(jnp.uint32)
    )
    own_literal = literal[batch, actor]
    in_hand = zones == int(CardZone.HAND)
    visible = jnp.where(
        in_hand & (owners != actor[:, None]),
        identity_bits,
        jnp.where(in_hand & (owners == actor[:, None]), own_literal, jnp.uint32(0)),
    )
    valid_cards = card_axis[None, :] < archive.card_count[:, None]
    return actor, touched & valid_cards, focus_card, focus_mask, visible


def public_turn_evidence_from_lanes(
    before_lane: object,
    after_lane: object,
    selected_actions: jnp.ndarray,
    active: jnp.ndarray,
    reward_summary: object,
) -> PublicTurnEvidence:
    """Build one batched causal evidence packet from canonical lane states."""

    before = before_lane.archive
    after = after_lane.archive
    boundary = before.transition_count
    transition = jax.vmap(canonical_transition_from_action_id)(before, selected_actions)
    actor, touched, focus, focus_mask, visible = _pre_action_geometry(
        before, boundary, transition, reward_summary
    )
    post_boundary = after.transition_count
    revealed = _gather_boundary(after.revealed_identity, boundary)
    successful = _gather_boundary(after.play_successful, boundary)
    drawn = _gather_boundary(after.drawn_card_id, boundary)
    pre = PreActionEvidence(
        active=active,
        generation_id=before.generation_id,
        turn=boundary,
        actor=actor,
        action_kind=transition.action_kind,
        card_id=transition.card_id,
        target_player=transition.target_player,
        clue_value=transition.clue_value,
        clue_is_color=transition.clue_is_color,
        touched_card_mask=touched,
        focus_card_id=jnp.where(active, focus, -1).astype(jnp.int8),
        focus_visible_identity_mask=jnp.where(active, focus_mask, jnp.uint32(0)),
        visible_identity_masks=jnp.where(active[:, None], visible, jnp.uint32(0)),
    )
    post = PostActionEvidence(
        accepted=active,
        next_player=_gather_boundary(after.current_player, post_boundary),
        information_tokens=_gather_boundary(after.information_tokens, post_boundary),
        life_tokens=_gather_boundary(after.life_tokens, post_boundary),
        fireworks=_gather_boundary(after.fireworks, post_boundary),
        discard_counts=_gather_boundary(after.discard_counts, post_boundary),
        terminal=_gather_boundary(after.terminal, post_boundary),
        revealed_identity=revealed,
        play_successful=successful,
        drawn_card_id=drawn,
    )
    return PublicTurnEvidence(pre_action=pre, post_action=post)
