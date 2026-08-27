"""Public fixed-array schemas for the forward H-Group reward prototype."""

from __future__ import annotations

from enum import IntEnum
from typing import NamedTuple

import jax.numpy as jnp
from flax import struct

MAX_PLAYERS = 5
MAX_HAND_SIZE = 5
MAX_CARDS = 50
NUM_IDENTITIES = 25
MAX_PREREQUISITES = 4
FULL_IDENTITY_MASK = jnp.uint32((1 << NUM_IDENTITIES) - 1)


class ActionKind(IntEnum):
    """Accepted public action kinds used by the prototype."""

    DISCARD = 0
    PLAY = 1
    REVEAL_COLOR = 2
    REVEAL_RANK = 3


class CardZone(IntEnum):
    """Public Stable Card zones retained by the reward summary."""

    UNBORN = 0
    HAND = 1
    DISCARD = 2
    FIREWORK = 3


class RouteKind(IntEnum):
    """Current prescription carried by one active route configuration."""

    NONE = 0
    SAVE = 1
    PLAY = 2
    PROMPT = 3
    FINESSE = 4


ROUTE_PRIORITY_TABLE = jnp.asarray([0, 1, 2, 4, 3], dtype=jnp.uint8)
ROUTE_EXPECTS_PLAY_TABLE = jnp.asarray(
    [False, False, True, True, True], dtype=jnp.bool_
)
ROUTE_IS_SAVE_TABLE = jnp.asarray([False, True, False, False, False], dtype=jnp.bool_)


@struct.dataclass
class InitialPublicState:
    """Fixed-shape public state at the initial Replay Boundary."""

    generation_id: jnp.ndarray
    current_player: jnp.ndarray
    information_tokens: jnp.ndarray
    life_tokens: jnp.ndarray
    fireworks: jnp.ndarray
    discard_counts: jnp.ndarray
    terminal: jnp.ndarray
    hand_card_ids: jnp.ndarray
    card_valid: jnp.ndarray
    card_zone: jnp.ndarray
    card_owner: jnp.ndarray
    card_slot: jnp.ndarray
    literal_identity_masks: jnp.ndarray
    literal_gotten: jnp.ndarray


@struct.dataclass
class PreActionEvidence:
    """Observer-legal evidence fixed before the selected action is applied."""

    active: jnp.ndarray
    generation_id: jnp.ndarray
    turn: jnp.ndarray
    actor: jnp.ndarray
    action_kind: jnp.ndarray
    card_id: jnp.ndarray
    target_player: jnp.ndarray
    clue_value: jnp.ndarray
    clue_is_color: jnp.ndarray
    touched_card_mask: jnp.ndarray
    focus_card_id: jnp.ndarray
    focus_visible_identity_mask: jnp.ndarray
    visible_identity_masks: jnp.ndarray


@struct.dataclass
class PostActionEvidence:
    """Accepted outcome evidence available only to summary advancement."""

    accepted: jnp.ndarray
    next_player: jnp.ndarray
    information_tokens: jnp.ndarray
    life_tokens: jnp.ndarray
    fireworks: jnp.ndarray
    discard_counts: jnp.ndarray
    terminal: jnp.ndarray
    revealed_identity: jnp.ndarray
    play_successful: jnp.ndarray
    drawn_card_id: jnp.ndarray


@struct.dataclass
class PublicTurnEvidence:
    """Complete fixed-shape public evidence for one attempted turn."""

    pre_action: PreActionEvidence
    post_action: PostActionEvidence


@struct.dataclass
class RewardSummary:
    """Fixed-capacity forward convention and public physical summary."""

    generation_id: jnp.ndarray
    turn: jnp.ndarray
    current_player: jnp.ndarray
    information_tokens: jnp.ndarray
    life_tokens: jnp.ndarray
    fireworks: jnp.ndarray
    discard_counts: jnp.ndarray
    terminal: jnp.ndarray
    early_game: jnp.ndarray
    hand_card_ids: jnp.ndarray
    card_valid: jnp.ndarray
    card_zone: jnp.ndarray
    card_owner: jnp.ndarray
    card_slot: jnp.ndarray
    literal_identity_masks: jnp.ndarray
    literal_gotten: jnp.ndarray
    meaning_identity_masks: jnp.ndarray
    card_source_mask_words: jnp.ndarray
    source_active: jnp.ndarray
    source_turn: jnp.ndarray
    source_focus_card_id: jnp.ndarray
    source_recipient: jnp.ndarray
    source_good_touch_accepted: jnp.ndarray
    source_note_card_ids: jnp.ndarray
    source_recipient_note_masks: jnp.ndarray
    source_outside_note_masks: jnp.ndarray
    route_active: jnp.ndarray
    route_expired: jnp.ndarray
    route_resolved: jnp.ndarray
    route_invalid: jnp.ndarray
    route_kind: jnp.ndarray
    route_priority: jnp.ndarray
    route_owner: jnp.ndarray
    route_focus_card_id: jnp.ndarray
    route_candidate_card_id: jnp.ndarray
    route_candidate_card_ids: jnp.ndarray
    route_candidate_counts: jnp.ndarray
    route_candidate_indices: jnp.ndarray
    route_identity_mask: jnp.ndarray
    route_prerequisite_identity_masks: jnp.ndarray
    route_prerequisite_kinds: jnp.ndarray
    route_prerequisite_owners: jnp.ndarray
    route_prerequisite_count: jnp.ndarray
    route_cursor: jnp.ndarray
    route_source_id: jnp.ndarray
    route_provenance_id: jnp.ndarray
    overflow: jnp.ndarray


class RewardUpdate(NamedTuple):
    """One causal update result."""

    next_summary: RewardSummary
    follows: jnp.ndarray
    violates: jnp.ndarray
