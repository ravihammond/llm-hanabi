"""Milestone 2 semantic-memory schema contracts for H-Group.

This module defines the bounded, JAX-compatible dataclasses and enums that
Milestone 2 uses as its semantic-memory substrate. It intentionally stops at
schema and allocation concerns: the state containers here must not encode clue
meaning, replay-first repair fields, or Milestone 3 semantics.

JAX compatibility note: every dataclass registered as a pytree must have only
JAX-legal types (arrays, booleans, integers, or other JAX-registered pytrees)
in its data fields. Non-array metadata (such as Python strings or arbitrary
Python objects) must be placed in ``meta_fields`` so JAX does not attempt to
trace them. See ``_register_pytree_dataclass`` and its ``meta_fields`` argument.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
from typing import Any, TypeVar

import jax.tree_util

from .config import HanabiGameLayout


NULL_CARD_ID = -1
NULL_SLOT = -1
NULL_OWNER = -1
NULL_BUNDLE_ID = -1
NULL_RECORD_ID = -1
NULL_DESTINATION_INDEX = -1

_DataclassT = TypeVar("_DataclassT")


def _register_pytree_dataclass(
    cls: _DataclassT,
    *,
    meta_fields: tuple[str, ...] = (),
) -> _DataclassT:
    """Register a frozen dataclass as a JAX pytree with explicit data/meta splits.

    By default all dataclass fields are treated as JAX data leaves, meaning JAX
    will attempt to trace them as arrays. Callers that have non-array fields
    (e.g. Python ``str`` values used as diagnostic tags) must list those field
    names in ``meta_fields`` so JAX ignores them during tracing.

    This function can be used either as a zero-argument decorator (for classes
    with no meta fields) or called explicitly after the class definition for
    classes that need a custom ``meta_fields`` split.

    Args:
        cls: The frozen dataclass type to register.
        meta_fields: Names of fields that should be treated as static pytree
            metadata rather than JAX data leaves. All remaining fields become
            data leaves. Defaults to the empty tuple (all fields are data).

    Returns:
        The same class, now registered as a JAX pytree.

    Notes:
        JAX traces every data leaf through ``jit``/``vmap``/``scan``. Passing
        a raw Python object such as ``str`` as a data leaf will fail tracing,
        so callers must list such fields in ``meta_fields`` instead. Meta
        fields remain part of the pytree structure but are treated as static
        compile-time metadata.
    """

    all_field_names = tuple(field.name for field in cls.__dataclass_fields__.values())
    meta_set = set(meta_fields)
    data_fields = tuple(name for name in all_field_names if name not in meta_set)
    jax.tree_util.register_dataclass(
        cls,
        data_fields=data_fields,
        meta_fields=meta_fields,
    )
    return cls


class SupportKind(IntEnum):
    """Kinds of provenance support rows reserved by the Milestone 2 contract."""

    NONE = 0
    CLUE_BRANCH = 1
    FOCUS_RULE = 2
    GOOD_TOUCH_PURITY = 3
    SAVE_OVERRIDE = 4
    STACK_DEPENDENCY = 5
    OBLIGATION_STEP = 6
    PUBLIC_REVEAL = 7
    PUBLIC_COUNT = 8
    DUPLICATE_VISIBILITY = 9


class SupportState(IntEnum):
    """Lifecycle states for support tokens."""

    INACTIVE = 0
    ACTIVE = 1
    SATISFIED = 2
    BROKEN = 3


class FamilyKind(IntEnum):
    """Semantic-family row kinds reserved for later milestones."""

    NONE = 0
    PLAY = 1
    DELAYED_PLAY = 2
    TWO_SAVE = 3
    FIVE_SAVE = 4
    CRITICAL_SAVE = 5
    GOOD_TOUCH = 6
    PROMPT_TARGET = 7
    PROMPT_CONNECTOR = 8
    SELF_PROMPT_TARGET = 9
    FINESSE_TARGET = 10
    FINESSE_CONNECTOR = 11
    TRASH = 12
    PUBLIC_LOCK = 13


class SemanticStrength(IntEnum):
    """Relative semantic certainty for families and exclusions."""

    NONE = 0
    HARD = 1
    SOFT = 2
    PROVISIONAL = 3
    FORCED = 4


class ResolvedState(IntEnum):
    """Resolution status for semantic families."""

    INACTIVE = 0
    ACTIVE = 1
    SATISFIED = 2
    INVALIDATED = 3
    SUPERSEDED = 4
    CONSUMED = 5


class VisibilityScope(IntEnum):
    """Visibility scope attached to a semantic-family row."""

    PUBLIC_COMMON = 0
    OBSERVER_LOCAL = 1


class ExclusionReasonKind(IntEnum):
    """Reserved exclusion reasons for later semantic elimination logic."""

    NONE = 0
    GOOD_TOUCH_ELIM = 1
    DUPLICATE_ELIM = 2
    PUBLIC_COUNT_ELIM = 3
    PROMPT_ELIM = 4
    FINESSE_ELIM = 5
    SAVE_OVERRIDE_ELIM = 6
    PUBLIC_LOCK_ELIM = 7
    CONTRADICTION_ELIM = 8


class ObligationKind(IntEnum):
    """Reserved obligation kinds for prompt and finesse work in later slices."""

    NONE = 0
    WAIT_BEFORE_PLAY = 1
    PROMPT = 2
    SELF_PROMPT = 3
    FINESSE = 4
    DELAYED_BRANCH = 5


class ObligationState(IntEnum):
    """Lifecycle states for obligation rows."""

    INACTIVE = 0
    ACTIVE = 1
    WAITING = 2
    SATISFIED = 3
    FAILED = 4
    INVALIDATED = 5
    AMBIGUOUS_PASSBACK = 6
    SELF_PASSBACK = 7


class PromptStatus(IntEnum):
    """Prompt-status projection values stored on obligation chains."""

    NONE = 0
    CURRENT = 1
    WAITING = 2


class ContradictionKind(IntEnum):
    """Reserved contradiction kinds for later semantic invalidation logic."""

    NONE = 0
    PUBLIC_IDENTITY_CONTRADICTION = 1
    BROKEN_PROMPT = 2
    BROKEN_FINESSE = 3
    FORCED_SIDE_TOUCH_FAILURE = 4
    DUPLICATE_INVALIDATION = 5
    PUBLIC_COUNT_INVALIDATION = 6
    EMPTY_INTERSECTION = 7


class ResolutionKind(IntEnum):
    """Resolution actions that later contradiction handling may request."""

    NONE = 0
    INVALIDATE_FAMILIES = 1
    DROP_EXCLUSIONS = 2
    CLOSE_OBLIGATION = 3
    DOWNGRADE_TO_BASE_DOMAIN = 4


class NoteStatus(IntEnum):
    """Milestone 2 note-projection states."""

    EMPTY = 0
    HIDDEN_BASE_ONLY = 1
    VISIBLE_EXACT = 2
    PUBLIC_REVEALED = 3


class ProjectedNoteKind(IntEnum):
    """Fixed projected note-category slots reserved by Milestone 3."""

    PLAY = 0
    DELAYED_PLAY = 1
    FIVE_SAVE = 2
    TWO_SAVE = 3
    CRITICAL_SAVE = 4
    GOOD_TOUCH = 5
    PROMPT = 6
    FINESSE = 7
    TRASH = 8


class CardZone(IntEnum):
    """Physical zone in which a tracked card currently resides."""

    UNASSIGNED = 0
    HAND = 1
    DISCARD = 2
    FIREWORKS = 3


class PublicActionKind(IntEnum):
    """Public action category stored in the lightweight action trace."""

    NONE = 0
    CLUE = 1
    PLAY = 2
    DISCARD = 3


@_register_pytree_dataclass
@dataclass(frozen=True)
class HGroupConfig:
    """Fixed-capacity semantic-memory configuration derived from game layout.

    All capacities are fixed at construction time and never change during a
    game. This is required for JAX tracing: every array in the semantic-memory
    state is sized according to these constants.

    Attributes:
        num_players: Number of seats at the table (2–5 for standard Hanabi).
        hand_size: Cards per player hand (5 for 2–3P, 4 for 4–5P).
        num_colors: Number of distinct suit colors (5 in standard Hanabi).
        num_ranks: Number of distinct ranks per color (5 in standard Hanabi).
        deck_size: Total number of physical cards in the deck (50 for standard).
        num_identities: Total distinct (color, rank) identities; equals
            ``num_colors * num_ranks``.
        max_turns: Upper bound on total turns in a game; sized as
            ``2 * deck_size + max_info_tokens`` to cover the worst-case
            extended game where every discard refills an info token.
        max_families_per_card: Maximum semantic-family rows per stable card id.
            This is a conservative per-card budget; see ``family_capacity`` for
            the total.
        max_exclusions_per_card: Maximum identity-exclusion rows per card id.
        family_capacity: Total family rows per observer: ``deck_size *
            max_families_per_card``.
        exclusion_capacity: Total exclusion rows per observer: ``deck_size *
            max_exclusions_per_card``.
        max_support_refs: Maximum support-token back-references per family or
            exclusion row.
        max_parent_support_refs: Maximum parent-token ids per support row.
        max_chain_len: Maximum obligation chain length; set to ``hand_size`` so
            a prompt/finesse chain can span at most one full hand.
        max_obligations: Total obligation rows per observer; set to
            ``deck_size``.
        max_support_tokens: Total support rows per observer; set to
            ``8 * deck_size``.
        max_contradictions: Total contradiction rows per observer; set to
            ``2 * deck_size``.
        max_touched_cards: Maximum cards recorded as touched per action-trace
            clue row; set to ``hand_size``.
        max_affected_cards: Maximum cards listed in a contradiction row; set to
            ``num_players * hand_size`` (whole-table worst case).
    """

    num_players: int
    hand_size: int
    num_colors: int
    num_ranks: int
    deck_size: int
    num_identities: int
    max_turns: int
    max_families_per_card: int
    max_exclusions_per_card: int
    family_capacity: int
    exclusion_capacity: int
    max_support_refs: int
    max_parent_support_refs: int
    max_chain_len: int
    max_obligations: int
    max_support_tokens: int
    max_contradictions: int
    max_touched_cards: int
    max_affected_cards: int

    @classmethod
    def from_layout(
        cls,
        layout: HanabiGameLayout,
        deck_size: int,
        max_info_tokens: int,
    ) -> "HGroupConfig":
        """Build the Milestone 2 fixed-capacity contract from layout metadata.

        All capacity values are conservative fixed-size budgets chosen to
        accommodate realistic game trajectories without dynamic resizing. These
        formulas are checked by ``test_hgroup_config_from_layout_locks_capacity_formulas``.

        Args:
            layout: The ``HanabiGameLayout`` describing player count, hand size,
                and color/rank counts for this game topology.
            deck_size: Total physical cards in the deck. Must be 50 for a
                standard 5-color 5-rank game.
            max_info_tokens: The environment's maximum info-token count. Used
                only to size ``max_turns``.

        Returns:
            A fully initialized ``HGroupConfig`` with all capacities locked.

        Notes:
            These capacities are conservative fixed-size estimates chosen to
            keep the Milestone 2 substrate static-shape and JAX-safe. They are
            intentionally padded beyond the minimum reset-time footprint so
            later milestones can add semantic records without reallocating the
            root state.
        """

        num_identities = layout.num_colors * layout.num_ranks
        # 12 families per card leaves room for multiple simultaneous clue
        # readings, save interpretations, and later Good Touch-style overlays
        # without forcing dynamic growth of the family store.
        max_families_per_card = 12
        # Exclusions tend to churn faster than positive families because each
        # semantic interpretation can eliminate several identities over time.
        # Doubling the family budget keeps that elimination headroom explicit.
        max_exclusions_per_card = 24
        family_capacity = deck_size * max_families_per_card
        exclusion_capacity = deck_size * max_exclusions_per_card
        max_support_refs = 4
        max_parent_support_refs = 4
        # Obligation chains never need to exceed the maximum visible hand size:
        # prompt/finesse-style chains can traverse at most one card per slot.
        max_chain_len = layout.hand_size
        # Milestone 3 obligations conceptually attach to cards, so one
        # outstanding obligation per stable card id is a conservative bound.
        max_obligations = deck_size
        # Support tokens grow faster than card-attached families because one
        # semantic row can depend on several provenance links over a long game.
        # Budgeting 8 tokens per card keeps the store roomy without exploding
        # static state size.
        max_support_tokens = 8 * deck_size
        # Contradictions should be rare; allowing roughly two repair events per
        # card provides headroom for broken branches without overcommitting
        # memory in the static schema.
        max_contradictions = 2 * deck_size
        max_touched_cards = layout.hand_size
        max_affected_cards = layout.num_players * layout.hand_size
        # Worst case: every physical card is eventually played/discarded and
        # every discard can be separated by a clue that spends then refills an
        # info token, so we budget ``2 * deck_size + max_info_tokens`` rows.
        max_turns = (2 * deck_size) + max_info_tokens
        return cls(
            num_players=layout.num_players,
            hand_size=layout.hand_size,
            num_colors=layout.num_colors,
            num_ranks=layout.num_ranks,
            deck_size=deck_size,
            num_identities=num_identities,
            max_turns=max_turns,
            max_families_per_card=max_families_per_card,
            max_exclusions_per_card=max_exclusions_per_card,
            family_capacity=family_capacity,
            exclusion_capacity=exclusion_capacity,
            max_support_refs=max_support_refs,
            max_parent_support_refs=max_parent_support_refs,
            max_chain_len=max_chain_len,
            max_obligations=max_obligations,
            max_support_tokens=max_support_tokens,
            max_contradictions=max_contradictions,
            max_touched_cards=max_touched_cards,
            max_affected_cards=max_affected_cards,
        )


@dataclass(frozen=True)
class HGroupFaultState:
    """Sticky semantic fault state used for capacity overflows.

    Attributes:
        has_capacity_fault: True once any capacity overflow has been recorded.
            Remains True for the lifetime of the state; later overflow attempts
            are no-ops (sticky-fault contract).
        overflow_store_kind: Human-readable name of the store that first
            overflowed (e.g. ``"families"``). Stored as a pytree meta field so
            JAX never traces it as an array.
        overflow_observer: Seat index of the observer whose store overflowed.
        overflow_card_id: Stable card id involved in the first overflow.
        overflow_turn_index: Turn number when the first overflow occurred.
        overflow_requested_count: The row count that exceeded capacity at the
            first overflow.

    Notes:
        ``overflow_store_kind`` is a Python ``str`` and is registered as a
        pytree ``meta_field``. This means it is treated as static compile-time
        metadata by JAX and will NOT be traced through ``jit``, ``vmap``, or
        ``scan``. All numeric fields are registered as data leaves and are
        fully JAX-compatible.
    """

    has_capacity_fault: bool
    overflow_store_kind: str
    overflow_observer: int
    overflow_card_id: int
    overflow_turn_index: int
    overflow_requested_count: int


# Register HGroupFaultState explicitly so that the string field
# ``overflow_store_kind`` is treated as pytree metadata, not a JAX data leaf.
# Placing a raw Python str in data_fields causes jax.jit to raise TypeError.
_register_pytree_dataclass(HGroupFaultState, meta_fields=("overflow_store_kind",))


@_register_pytree_dataclass
@dataclass(frozen=True)
class SupportStore:
    """Dense support-token store with fixed observer-batched capacity.

    All arrays have a leading ``num_players`` observer axis. The second axis
    is ``max_support_tokens`` (total support rows per observer). Rows at or
    beyond ``next_support_id[observer]`` are unused padding.

    Attributes:
        active: Boolean active flag, shape ``[num_players, max_support_tokens]``.
        support_id: Monotonically assigned row id, shape
            ``[num_players, max_support_tokens]``. Unused rows hold
            ``NULL_RECORD_ID``.
        support_kind: ``SupportKind`` enum value for each row.
        source_bundle_id: Bundle id of the clue action that created this token.
        parent_support_ids: Back-references to parent support rows, shape
            ``[num_players, max_support_tokens, max_parent_support_refs]``.
            Unused slots hold ``NULL_RECORD_ID``.
        state: ``SupportState`` lifecycle value for each row.
        break_reason: Integer reason code set when a support token is broken.
        next_support_id: Per-observer next-row counter, shape
            ``[num_players]``.
    """

    active: Any
    support_id: Any
    support_kind: Any
    source_bundle_id: Any
    parent_support_ids: Any
    state: Any
    break_reason: Any
    next_support_id: Any


@_register_pytree_dataclass
@dataclass(frozen=True)
class FamilyStore:
    """Dense semantic-family store with fixed observer-batched capacity.

    All arrays have a leading ``num_players`` observer axis. The second axis
    is ``family_capacity`` (total family rows per observer). Each row
    describes one semantic interpretation of one card as seen by one observer.

    Attributes:
        active: Boolean active flag, shape ``[num_players, family_capacity]``.
        family_id: Monotonically assigned row id, shape
            ``[num_players, family_capacity]``.
        card_id: Stable card id this family is attached to.
        family_kind: ``FamilyKind`` semantic interpretation enum.
        identity_mask: Boolean mask of compatible identities, shape
            ``[num_players, family_capacity, num_identities]``.
        source_bundle_id: Bundle id of the clue that established this family.
        support_token_ids: Up to ``max_support_refs`` support ids, shape
            ``[num_players, family_capacity, max_support_refs]``.
        obligation_id: Linked obligation row id if any, else ``NULL_RECORD_ID``.
        strength: ``SemanticStrength`` enum value.
        display_priority: Ordering hint for later display and disambiguation.
        resolved_state: ``ResolvedState`` lifecycle value.
        visibility_scope: ``VisibilityScope`` indicating public vs. observer-local.
        next_family_id: Per-observer next-row counter, shape ``[num_players]``.
    """

    active: Any
    family_id: Any
    card_id: Any
    family_kind: Any
    identity_mask: Any
    source_bundle_id: Any
    support_token_ids: Any
    obligation_id: Any
    strength: Any
    display_priority: Any
    resolved_state: Any
    visibility_scope: Any
    next_family_id: Any


@_register_pytree_dataclass
@dataclass(frozen=True)
class ExclusionStore:
    """Dense identity-exclusion store with fixed observer-batched capacity.

    All arrays have a leading ``num_players`` observer axis. The second axis
    is ``exclusion_capacity`` (total exclusion rows per observer). Each row
    records that one observer has eliminated a set of identities for one card.

    Attributes:
        active: Boolean active flag, shape ``[num_players, exclusion_capacity]``.
        exclusion_id: Monotonically assigned row id.
        card_id: Stable card id this exclusion applies to.
        identity_mask: Boolean mask of excluded identities, shape
            ``[num_players, exclusion_capacity, num_identities]``.
        reason_kind: ``ExclusionReasonKind`` enum value.
        source_bundle_id: Bundle id of the action that triggered this exclusion.
        support_token_ids: Up to ``max_support_refs`` support ids, shape
            ``[num_players, exclusion_capacity, max_support_refs]``.
        strength: ``SemanticStrength`` enum value.
        next_exclusion_id: Per-observer next-row counter, shape ``[num_players]``.
    """

    active: Any
    exclusion_id: Any
    card_id: Any
    identity_mask: Any
    reason_kind: Any
    source_bundle_id: Any
    support_token_ids: Any
    strength: Any
    next_exclusion_id: Any


@_register_pytree_dataclass
@dataclass(frozen=True)
class ObligationStore:
    """Dense obligation store with fixed observer-batched capacity.

    All arrays have a leading ``num_players`` observer axis. The second axis
    is ``max_obligations`` (total obligation rows per observer). Each row
    describes one prompt, finesse, or delayed-play obligation chain as
    interpreted by one observer.

    Attributes:
        active: Boolean active flag, shape ``[num_players, max_obligations]``.
        obligation_id: Monotonically assigned row id.
        obligation_kind: ``ObligationKind`` enum value.
        source_bundle_id: Bundle id of the clue that created this obligation.
        focus_card_id: The primary card this obligation targets.
        focus_family_id: The family row linked to this obligation.
        reacting_player: Seat expected to react to this obligation.
        chain_card_ids: Ordered chain of card ids, shape
            ``[num_players, max_obligations, max_chain_len]``.
        chain_identity_masks: Identity masks for each chain entry, shape
            ``[num_players, max_obligations, max_chain_len, num_identities]``.
        current_index: Current progress index within the chain.
        state: ``ObligationState`` lifecycle value.
        support_token_ids: Up to ``max_support_refs`` support ids, shape
            ``[num_players, max_obligations, max_support_refs]``.
        prompt_status_projection: Per-chain-slot ``PromptStatus`` value, shape
            ``[num_players, max_obligations, max_chain_len]``.
        next_obligation_id: Per-observer next-row counter, shape ``[num_players]``.
    """

    active: Any
    obligation_id: Any
    obligation_kind: Any
    source_bundle_id: Any
    focus_card_id: Any
    focus_family_id: Any
    reacting_player: Any
    chain_card_ids: Any
    chain_identity_masks: Any
    current_index: Any
    state: Any
    support_token_ids: Any
    prompt_status_projection: Any
    next_obligation_id: Any


@_register_pytree_dataclass
@dataclass(frozen=True)
class ContradictionStore:
    """Dense contradiction store with fixed observer-batched capacity.

    All arrays have a leading ``num_players`` observer axis. The second axis
    is ``max_contradictions`` (total contradiction rows per observer). Each row
    records one detected semantic contradiction and the affected records.

    Attributes:
        active: Boolean active flag, shape ``[num_players, max_contradictions]``.
        contradiction_id: Monotonically assigned row id.
        trigger_turn: Turn index when the contradiction was detected.
        contradiction_kind: ``ContradictionKind`` enum value.
        trigger_bundle_id: Bundle id of the action that triggered the contradiction.
        affected_card_ids: Up to ``max_affected_cards`` card ids, shape
            ``[num_players, max_contradictions, max_affected_cards]``.
        affected_support_ids: Up to ``max_support_refs`` support ids, shape
            ``[num_players, max_contradictions, max_support_refs]``.
        affected_obligation_ids: Up to ``max_support_refs`` obligation ids,
            shape ``[num_players, max_contradictions, max_support_refs]``.
        resolution_kind: ``ResolutionKind`` value indicating how to repair.
        next_contradiction_id: Per-observer next-row counter, shape
            ``[num_players]``.
    """

    active: Any
    contradiction_id: Any
    trigger_turn: Any
    contradiction_kind: Any
    trigger_bundle_id: Any
    affected_card_ids: Any
    affected_support_ids: Any
    affected_obligation_ids: Any
    resolution_kind: Any
    next_contradiction_id: Any


@_register_pytree_dataclass
@dataclass(frozen=True)
class HGroupPublicState:
    """Shared public semantic-memory layer for Milestone 2.

    Contains only information that is fully public to all observers: board
    state, clue masks derived from observed hints, card zone assignments, and
    action trace rows. No observer-private data lives here.

    Card-level arrays are indexed by stable ``card_id`` (range ``[0, deck_size)``).
    Cards beyond ``registry.next_card_id`` at the time of initialization remain
    in the ``UNASSIGNED`` zone with null-sentinel values until drawn.

    Attributes:
        turn_index: Current turn number (0-indexed).
        current_player: Seat index of the player whose turn it is.
        early_game_active: True until a player discards their actual chop card.
            Never resets.
        info_tokens: Current number of available information tokens.
        life_tokens: Current number of remaining life tokens.
        fireworks: Per-color completed-rank count, shape ``[num_colors]``.
        discard_counts: Per-identity discard count, shape ``[num_identities]``.
        slot_card_ids: Slot-to-card-id mapping, shape ``[num_players, hand_size]``.
            Vacated or not-yet-drawn slots hold ``NULL_CARD_ID``.
        card_owner: Per-card owner seat, ``NULL_OWNER`` for non-hand cards.
        card_slot: Per-card slot index, ``NULL_SLOT`` for non-hand cards.
        card_zone: Per-card ``CardZone`` value.
        card_destination_index: Per-card fireworks or discard pile index after
            removal, ``NULL_DESTINATION_INDEX`` while in hand.
        card_has_positive_clue: True once any positive clue has touched the card.
        card_color_possible_mask: Clue-narrowed color domain, shape
            ``[deck_size, num_colors]``. All-ones before any clue; intersected
            on each positive-color hint.
        card_rank_possible_mask: Clue-narrowed rank domain, shape
            ``[deck_size, num_ranks]``.
        first_touch_bundle_id: Bundle id of the first positive clue that
            touched each card. ``NULL_BUNDLE_ID`` before first touch.
        last_touch_bundle_id: Bundle id of the most recent positive clue touch.
        touch_count: Number of positive clues that have touched each card.
        touched_this_turn_mask: True for cards positively touched this turn.
            Cleared on every play/discard transition.
        newly_touched_this_turn_mask: True only for cards receiving their first
            positive touch this turn. Cleared on play/discard.
        chop_when_first_touched: True if the card was the actual public chop
            when it received its first positive clue. Used by Milestone 3 focus
            rules.
        revealed_identity_mask: Exact identity singleton after public reveal
            (play/discard), shape ``[deck_size, num_identities]``. All-zero
            while the card is in hand.
        next_bundle_id: Monotonically incrementing bundle-id counter.
        action_trace_valid: Whether each trace row is populated, shape
            ``[max_turns]``.
        action_trace_bundle_id: Bundle id per trace row.
        action_trace_actor: Acting player per trace row.
        action_trace_action_kind: ``PublicActionKind`` per trace row.
        action_trace_target: Target player for clue rows; -1 for play/discard.
        action_trace_focus_card_id: Focus card id per row. Clue rows store the
            Milestone 3 focused stable ``card_id``; non-clue rows keep
            ``NULL_CARD_ID``.
        action_trace_touched_card_ids: Touched card ids per clue row, shape
            ``[max_turns, max_touched_cards]``. Padded with ``NULL_CARD_ID``.
    """

    turn_index: Any
    current_player: Any
    early_game_active: Any
    info_tokens: Any
    life_tokens: Any
    fireworks: Any
    discard_counts: Any
    slot_card_ids: Any
    card_owner: Any
    card_slot: Any
    card_zone: Any
    card_destination_index: Any
    card_has_positive_clue: Any
    card_color_possible_mask: Any
    card_rank_possible_mask: Any
    first_touch_bundle_id: Any
    last_touch_bundle_id: Any
    touch_count: Any
    touched_this_turn_mask: Any
    newly_touched_this_turn_mask: Any
    chop_when_first_touched: Any
    revealed_identity_mask: Any
    next_bundle_id: Any
    action_trace_valid: Any
    action_trace_bundle_id: Any
    action_trace_actor: Any
    action_trace_action_kind: Any
    action_trace_target: Any
    action_trace_focus_card_id: Any
    action_trace_touched_card_ids: Any


@_register_pytree_dataclass
@dataclass(frozen=True)
class HGroupObserverBatchState:
    """Observer-batched semantic-memory state for Milestone 2.

    All observer-private data lives here. The leading axis of every array
    (except the store scalars) is ``num_players``, so observer-local views
    are indexed as ``field[observer_index]``.

    Attributes:
        observer_index: Integer observer seat indices, shape ``[num_players]``.
        visible_to_observer: True for each (observer, card) pair where the
            observer can directly see the card's true identity (i.e. the card
            is a live opponent hand card). Shape ``[num_players, deck_size]``.
        visible_identity_mask: Exact singleton identity for each visible
            opponent card, shape ``[num_players, deck_size, num_identities]``.
            All-zero for hidden or public-zone cards.
        base_possible: Observer-safe base identity domain for every card as
            seen by each observer, shape ``[num_players, deck_size,
            num_identities]``. For own hand cards this domain uses only public
            clue masks and visible copy counts, never the true identity.
        active_possible_cache: Current active domain (starts equal to
            ``base_possible``; updated by semantic exclusions in later
            milestones).
        active_inferred_cache: Current inferred domain (starts equal to
            ``base_possible``; updated by families in later milestones).
        note_kind_masks: Fixed projected note-category mask, shape
            ``[num_players, deck_size, num_projected_note_kinds,
            num_identities]``. Milestone 3 widens this to stable category
            slots but does not yet require non-zero reducer projection.
        note_status: ``NoteStatus`` projection per card per observer, shape
            ``[num_players, deck_size]``.
        families: Observer-batched semantic-family store.
        exclusions: Observer-batched identity-exclusion store.
        obligations: Observer-batched obligation store.
        supports: Observer-batched support-token store.
        contradictions: Observer-batched contradiction store.
    """

    observer_index: Any
    visible_to_observer: Any
    visible_identity_mask: Any
    base_possible: Any
    active_possible_cache: Any
    active_inferred_cache: Any
    note_kind_masks: Any
    note_status: Any
    families: FamilyStore
    exclusions: ExclusionStore
    obligations: ObligationStore
    supports: SupportStore
    contradictions: ContradictionStore


@_register_pytree_dataclass
@dataclass(frozen=True)
class HGroupState:
    """Milestone 2 root semantic-memory state.

    The top-level state object that aggregates all Milestone 2 semantic memory.
    This is the value passed to the update reducer and the note-projection stub.

    Attributes:
        config: Fixed-capacity configuration for this game topology. Immutable
            for the lifetime of the game.
        public: Shared public semantic-memory layer visible to all observers.
        observers: Observer-batched private semantic-memory layer.
        fault: Sticky capacity-overflow fault record.
    """

    config: HGroupConfig
    public: HGroupPublicState
    observers: HGroupObserverBatchState
    fault: HGroupFaultState


def initialize_fault_state() -> HGroupFaultState:
    """Return the explicit no-fault semantic state."""

    return HGroupFaultState(
        has_capacity_fault=False,
        overflow_store_kind="",
        overflow_observer=NULL_OWNER,
        overflow_card_id=NULL_CARD_ID,
        overflow_turn_index=0,
        overflow_requested_count=0,
    )


def record_capacity_fault(
    fault: HGroupFaultState,
    *,
    store_kind: str,
    observer: int,
    card_id: int,
    turn_index: int,
    requested_count: int,
) -> HGroupFaultState:
    """Record the first capacity overflow and preserve it on all later calls.

    Once a fault is recorded it becomes sticky: subsequent overflow attempts
    for any store are silently ignored so the first fault's diagnostic
    information is preserved exactly.

    Args:
        fault: The current fault state.
        store_kind: Human-readable name of the overflowing store (e.g.
            ``"families"``). Stored as pytree metadata, not a JAX data leaf.
        observer: Seat index of the observer whose store overflowed.
        card_id: Stable card id involved in the overflow.
        turn_index: Turn number when the overflow occurred.
        requested_count: The row index that exceeded capacity.

    Returns:
        The original ``fault`` unchanged if a fault is already set; otherwise
        a new ``HGroupFaultState`` with the overflow details recorded.
    """

    if fault.has_capacity_fault:
        return fault
    return HGroupFaultState(
        has_capacity_fault=True,
        overflow_store_kind=store_kind,
        overflow_observer=observer,
        overflow_card_id=card_id,
        overflow_turn_index=turn_index,
        overflow_requested_count=requested_count,
    )
