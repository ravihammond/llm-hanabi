"""Fixed-array schemas for the production forward HSM."""

from __future__ import annotations

from enum import IntEnum
from typing import NamedTuple

import jax
import jax.numpy as jnp
from flax import struct

MAX_CARDS = 50
NUM_IDENTITIES = 25
MAX_PREREQUISITES = 4
MAX_SOURCES = 64
SOURCE_WORDS = 2
NUM_MEANINGS = 6
FULL_IDENTITY_MASK = jnp.uint32((1 << NUM_IDENTITIES) - 1)


class ActionKind(IntEnum):
    """Hanabi action kinds consumed by semantic rules."""

    DISCARD = 0
    PLAY = 1
    REVEAL_COLOR = 2
    REVEAL_RANK = 3


class CardZone(IntEnum):
    """Current physical zone for a Stable Card ID."""

    UNBORN = 0
    HAND = 1
    DISCARD = 2
    FIREWORK = 3


class RouteKind(IntEnum):
    """Current prescription carried by an active route."""

    NONE = 0
    SAVE = 1
    PLAY = 2
    PROMPT = 3
    FINESSE = 4


ROUTE_PRIORITY_TABLE = jnp.asarray([0, 1, 2, 4, 3], dtype=jnp.int8)
ROUTE_EXPECTS_PLAY_TABLE = jnp.asarray(
    [False, False, True, True, True], dtype=jnp.bool_
)
ROUTE_IS_SAVE_TABLE = jnp.asarray([False, True, False, False, False], dtype=jnp.bool_)


@struct.dataclass
class HSMState:
    """Bounded persistent convention state for a batch of games."""

    information_tokens: jax.Array
    fireworks: jax.Array
    discard_counts: jax.Array
    early_game: jax.Array
    hand_card_ids: jax.Array
    card_valid: jax.Array
    card_zone: jax.Array
    card_owner: jax.Array
    card_slot: jax.Array
    literal_identity_masks: jax.Array
    literal_gotten: jax.Array
    meaning_identity_masks: jax.Array
    card_source_mask_words: jax.Array
    source_active: jax.Array
    source_focus_card_id: jax.Array
    source_recipient: jax.Array
    source_good_touch_accepted: jax.Array
    source_note_card_ids: jax.Array
    source_recipient_note_masks: jax.Array
    source_outside_note_masks: jax.Array
    route_active: jax.Array
    route_kind: jax.Array
    route_priority: jax.Array
    route_owner: jax.Array
    route_focus_card_id: jax.Array
    route_candidate_card_id: jax.Array
    route_candidate_card_ids: jax.Array
    route_candidate_counts: jax.Array
    route_candidate_indices: jax.Array
    route_identity_mask: jax.Array
    route_prerequisite_identity_masks: jax.Array
    route_prerequisite_kinds: jax.Array
    route_prerequisite_owners: jax.Array
    route_prerequisite_count: jax.Array
    route_cursor: jax.Array
    route_source_id: jax.Array
    capacity_overflow: jax.Array


@struct.dataclass
class _PreAction:
    """Private transient action facts used by semantic functions."""

    active: jax.Array
    actor: jax.Array
    action_kind: jax.Array
    card_id: jax.Array
    target_player: jax.Array
    clue_value: jax.Array
    clue_is_color: jax.Array
    touched_card_mask: jax.Array
    focus_card_id: jax.Array
    focus_visible_identity_mask: jax.Array
    observer_identity_masks: jax.Array
    observer_meaning_masks: jax.Array


@struct.dataclass
class _PostAction:
    """Private transient real-action outcome used only for advancement."""

    accepted: jax.Array
    next_player: jax.Array
    information_tokens: jax.Array
    fireworks: jax.Array
    discard_counts: jax.Array
    terminal: jax.Array
    revealed_identity: jax.Array
    play_successful: jax.Array
    drawn_card_id: jax.Array


class HSMClassification(NamedTuple):
    """Classification masks for a fixed action catalogue."""

    follows: jax.Array
    violations: jax.Array
    capacity_overflow: jax.Array


class HSMUpdate(NamedTuple):
    """Selected-action classification and next persistent state."""

    next_state: HSMState
    follows: jax.Array
    violations: jax.Array
    capacity_overflow: jax.Array
