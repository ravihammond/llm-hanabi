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
MAX_OBSERVER_VARIANTS = 32
MAX_GOOD_TOUCH_FACTS = 64
IDENTITY_INDEX = jnp.arange(NUM_IDENTITIES, dtype=jnp.int32)
IDENTITY_BITS = jnp.left_shift(jnp.uint32(1), IDENTITY_INDEX.astype(jnp.uint32))
IDENTITY_COLORS = IDENTITY_INDEX // 5
IDENTITY_RANKS = IDENTITY_INDEX % 5
IDENTITY_COPY_COUNTS = jnp.asarray([3, 2, 2, 2, 1] * 5, dtype=jnp.int8)
FULL_IDENTITY_MASK = jnp.bitwise_or.reduce(IDENTITY_BITS)


class ActionKind(IntEnum):
    """Hanabi action kinds consumed by semantic rules."""

    DISCARD = 0
    PLAY = 1
    REVEAL_COLOR = 2
    REVEAL_RANK = 3


class CardZone(IntEnum):
    """Transient physical zone derived from public authority facts."""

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


class CardNoteKind(IntEnum):
    """Authoritative current card-note rows in public display order."""

    GROUNDED = 0
    GOOD_TOUCH = 1
    PLAY = 2
    PROMPT = 3
    FINESSE = 4
    FIVE_SAVE = 5
    TWO_SAVE = 6
    CRITICAL_SAVE = 7
    TRASH = 8


NUM_CARD_NOTES = len(CardNoteKind)
ROUTE_KIND_MASK = 0b00000111
SAVE_FIVE_FLAG = 0b00001000
SAVE_TWO_FLAG = 0b00010000
SAVE_CRITICAL_FLAG = 0b00100000
SAVE_REASON_MASK = SAVE_FIVE_FLAG | SAVE_TWO_FLAG | SAVE_CRITICAL_FLAG
assert max(RouteKind) <= ROUTE_KIND_MASK
assert int(RouteKind.SAVE) | SAVE_REASON_MASK <= jnp.iinfo(jnp.int8).max
ROUTE_PRIORITY_TABLE = jnp.asarray([0, 1, 2, 4, 3], dtype=jnp.int8)
ROUTE_EXPECTS_PLAY_TABLE = jnp.asarray(
    [False, False, True, True, True], dtype=jnp.bool_
)
ROUTE_IS_SAVE_TABLE = jnp.asarray([False, True, False, False, False], dtype=jnp.bool_)


@struct.dataclass
class HSMState:
    """Bounded persistent observer-relative convention state."""

    hand_card_ids: jax.Array
    variant_outer: jax.Array
    variant_guard_masks: jax.Array
    early_game_active: jax.Array
    good_touch_card_id: jax.Array
    good_touch_identity_mask: jax.Array
    good_touch_variant_bits: jax.Array
    route_variant_bits: jax.Array
    route_focus_card_id: jax.Array
    route_identity_mask: jax.Array
    route_final_kind: jax.Array
    route_candidate_card_ids: jax.Array
    route_candidate_counts: jax.Array
    route_candidate_indices: jax.Array
    route_prerequisite_identity_masks: jax.Array
    route_prerequisite_kinds: jax.Array
    route_prerequisite_owners: jax.Array
    route_prerequisite_count: jax.Array
    route_cursor: jax.Array
    capacity_overflow: jax.Array


class _OwnerGrounding(NamedTuple):
    """Already-solved witnesses indexed by game, variant, and modeled owner."""

    domains: jax.Array
    valid: jax.Array
    capacities: jax.Array
    feasible: jax.Array
    matching: jax.Array
    promised: jax.Array
    promise_capacities: jax.Array
    promise_minimums: jax.Array


@struct.dataclass
class _GroundingContext:
    """Action-independent witnesses for the selected and observer frames."""

    subject_domains: jax.Array
    subject_valid: jax.Array
    subject_capacities: jax.Array
    subject_feasible: jax.Array
    subject_matching: jax.Array
    subject_promised: jax.Array
    subject_promise_capacities: jax.Array
    subject_promise_minimums: jax.Array
    observer_domains: jax.Array
    observer_valid: jax.Array
    observer_capacities: jax.Array
    observer_feasible: jax.Array
    observer_matching: jax.Array
    observer_promised: jax.Array
    observer_promise_capacities: jax.Array
    observer_promise_minimums: jax.Array
    recipient_domains: jax.Array
    recipient_valid: jax.Array
    recipient_capacities: jax.Array
    recipient_feasible: jax.Array
    recipient_matching: jax.Array
    recipient_promised: jax.Array
    recipient_promise_capacities: jax.Array
    recipient_promise_minimums: jax.Array
    stable_promised: jax.Array
    owners: _OwnerGrounding | None


@struct.dataclass
class _CluePromiseProjection:
    """Reusable literal and semantic child feasibility for one clue."""

    guards: jax.Array
    valid: jax.Array
    identity_filters: jax.Array
    literal_guards: jax.Array
    literal_feasible: jax.Array
    observer_applies: jax.Array
    recipient_masks: jax.Array
    recipient_feasible: jax.Array
    touch_identity_masks: jax.Array
    good_touch_trusted: jax.Array
    good_touch_feasible: jax.Array


@struct.dataclass
class _CardNoteProjection:
    """Public notes with private response readiness and redundancy evidence."""

    masks: jax.Array
    ready_masks: jax.Array
    redundancy_possible_masks: jax.Array
    redundancy_useful_masks: jax.Array


@struct.dataclass
class _PromiseProjection:
    """Transient per-card constraints compiled from trusted semantics."""

    local_masks: jax.Array
    promised: jax.Array
    prompt_eligible_masks: jax.Array
    promise_minimums: jax.Array
    reason_masks: jax.Array
    play_ready_masks: jax.Array


@struct.dataclass
class _BeliefProjection:
    """Literal beliefs and internal semantic support for safe views."""

    subject_identity_masks: jax.Array
    grounded_masks: jax.Array
    semantic_identity_masks: jax.Array
    literal_grounded_masks: jax.Array
    literal_trash_masks: jax.Array
    effective_route_indices: jax.Array
    card_notes: _CardNoteProjection
    variant_feasible: jax.Array
    grounding: _GroundingContext


@struct.dataclass
class _SafeProjection:
    """Grounded authority-safe facts for one observer/subject frame."""

    outer_observer: jax.Array
    subject_player: jax.Array
    variant_index: jax.Array
    variant_live: jax.Array
    variant_active: jax.Array
    hand_card_ids: jax.Array
    chop_slots: jax.Array
    subject_identity_masks: jax.Array
    grounded_masks: jax.Array
    semantic_identity_masks: jax.Array
    literal_grounded_masks: jax.Array
    literal_trash_masks: jax.Array
    effective_route_indices: jax.Array
    gotten: jax.Array
    card_notes: _CardNoteProjection
    early_game: jax.Array
    route_slots_available: jax.Array
    good_touch_slots_available: jax.Array
    capacity_overflow: jax.Array
    public_fireworks: jax.Array
    public_discards: jax.Array
    public_tokens: jax.Array
    grounding: _GroundingContext


@struct.dataclass
class _PreAction:
    """Private safe action projection consumed by semantic functions."""

    view: _SafeProjection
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


@struct.dataclass
class _PublicTransition:
    """Private public result of one accepted authority transition."""

    accepted: jax.Array
    next_player: jax.Array
    next_hand_card_ids: jax.Array
    owner_identity_masks: jax.Array
    removed_card_id: jax.Array
    removed_slot: jax.Array
    public_fireworks: jax.Array
    public_discards: jax.Array
    public_tokens: jax.Array
    terminal: jax.Array
    revealed_identity: jax.Array
    play_successful: jax.Array
    drawn_card_id: jax.Array
    discarded_unclued: jax.Array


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
