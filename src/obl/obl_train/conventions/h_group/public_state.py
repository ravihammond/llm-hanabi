"""Milestone 2 public-state initialization and public-transition update layer.

This module owns the shared public semantic-memory layer for H-Group Milestone 2.
It initializes ``HGroupPublicState`` from a real-env reset state and a seeded
``CardRegistry``, and applies ``PublicTransition`` records to produce updated
public state.

Key design invariants:
- Clue masks are attached to stable ``card_id``s, not to slot positions.
- Slot compaction after play/discard preserves all mask data on surviving cards.
- The action trace is diagnostic only; it must not be used as a replay substrate.
- Semantic family, note, and focus logic is explicitly out of scope here.
"""

from __future__ import annotations

import numpy as np

from .action_codec import ActionKind
from .card_registry import CardRegistry
from .rules.chop import resolve_public_chop
from .rules.focus import resolve_clue_focus
from .transition import PublicTransition
from .types import (
    CardZone,
    HGroupConfig,
    HGroupPublicState,
    NULL_BUNDLE_ID,
    NULL_CARD_ID,
    NULL_DESTINATION_INDEX,
    NULL_OWNER,
    NULL_SLOT,
    PublicActionKind,
)


def initialize_public_state(
    raw_state,
    registry: CardRegistry,
    config: HGroupConfig,
) -> HGroupPublicState:
    """Build the initial shared public-memory layer from a reset-time env state.

    This function must only be called with a true reset state (turn == 0).
    All card-level arrays are sized to ``config.deck_size``; cards with ids
    beyond ``registry.next_card_id`` are left in ``UNASSIGNED`` zone with
    null sentinel values.

    Args:
        raw_state: The raw Hanabi environment state at turn 0.
        registry: A ``CardRegistry`` seeded from the same reset state.
        config: The fixed-capacity Milestone 2 config for this game topology.

    Returns:
        A fully initialized ``HGroupPublicState`` satisfying all Milestone 2
        reset invariants.

    Raises:
        ValueError: If ``raw_state.turn`` is not 0.
    """
    if int(raw_state.turn) != 0:
        raise ValueError(
            f"initialize_public_state requires a reset state (turn=0), "
            f"got turn={int(raw_state.turn)}."
        )

    D = config.deck_size
    P = config.num_players
    HS = config.hand_size
    NC = config.num_colors
    NR = config.num_ranks
    NI = config.num_identities
    MT = config.max_turns
    MTC = config.max_touched_cards

    # --- Slot and card-location arrays ---

    slot_card_ids = np.full((P, HS), NULL_CARD_ID, dtype=np.int32)
    for p in range(P):
        for s in range(HS):
            cid = registry.hand_card_ids[p][s]
            if cid is not None:
                slot_card_ids[p, s] = cid

    card_owner = np.full(D, NULL_OWNER, dtype=np.int32)
    card_slot = np.full(D, NULL_SLOT, dtype=np.int32)
    card_zone = np.full(D, int(CardZone.UNASSIGNED), dtype=np.int32)
    card_destination_index = np.full(D, NULL_DESTINATION_INDEX, dtype=np.int32)

    for tc in registry.cards:
        cid = tc.card_id
        # All cards in the registry at reset must be in-hand live cards.
        card_zone[cid] = int(CardZone.HAND)
        card_owner[cid] = tc.owner
        card_slot[cid] = tc.slot

    # --- Public clue-consistent domain masks ---
    # Live dealt cards start with all-ones masks (no clue information yet).
    # Unassigned future cards remain all-zero.

    card_color_possible_mask = np.zeros((D, NC), dtype=bool)
    card_rank_possible_mask = np.zeros((D, NR), dtype=bool)

    for cid in range(registry.next_card_id):
        card_color_possible_mask[cid] = True
        card_rank_possible_mask[cid] = True

    # --- Touch and clue-history metadata – all zero at reset ---

    card_has_positive_clue = np.zeros(D, dtype=bool)
    first_touch_bundle_id = np.full(D, NULL_BUNDLE_ID, dtype=np.int32)
    last_touch_bundle_id = np.full(D, NULL_BUNDLE_ID, dtype=np.int32)
    touch_count = np.zeros(D, dtype=np.int32)
    touched_this_turn_mask = np.zeros(D, dtype=bool)
    newly_touched_this_turn_mask = np.zeros(D, dtype=bool)
    chop_when_first_touched = np.zeros(D, dtype=bool)
    revealed_identity_mask = np.zeros((D, NI), dtype=bool)

    # --- Board state ---

    fireworks = np.zeros(NC, dtype=np.int32)
    discard_counts = np.zeros(NI, dtype=np.int32)
    info_tokens = int(np.asarray(raw_state.info_tokens).sum())
    life_tokens = int(np.asarray(raw_state.life_tokens).sum())

    # --- Action trace – all rows invalid at reset ---

    action_trace_valid = np.zeros(MT, dtype=bool)
    action_trace_bundle_id = np.full(MT, NULL_BUNDLE_ID, dtype=np.int32)
    action_trace_actor = np.full(MT, NULL_OWNER, dtype=np.int32)
    action_trace_action_kind = np.zeros(MT, dtype=np.int32)
    action_trace_target = np.full(MT, -1, dtype=np.int32)
    action_trace_focus_card_id = np.full(MT, NULL_CARD_ID, dtype=np.int32)
    action_trace_touched_card_ids = np.full((MT, MTC), NULL_CARD_ID, dtype=np.int32)

    return HGroupPublicState(
        turn_index=np.int32(0),
        current_player=np.int32(0),
        early_game_active=True,
        info_tokens=np.int32(info_tokens),
        life_tokens=np.int32(life_tokens),
        fireworks=fireworks,
        discard_counts=discard_counts,
        slot_card_ids=slot_card_ids,
        card_owner=card_owner,
        card_slot=card_slot,
        card_zone=card_zone,
        card_destination_index=card_destination_index,
        card_has_positive_clue=card_has_positive_clue,
        card_color_possible_mask=card_color_possible_mask,
        card_rank_possible_mask=card_rank_possible_mask,
        first_touch_bundle_id=first_touch_bundle_id,
        last_touch_bundle_id=last_touch_bundle_id,
        touch_count=touch_count,
        touched_this_turn_mask=touched_this_turn_mask,
        newly_touched_this_turn_mask=newly_touched_this_turn_mask,
        chop_when_first_touched=chop_when_first_touched,
        revealed_identity_mask=revealed_identity_mask,
        next_bundle_id=np.int32(0),
        action_trace_valid=action_trace_valid,
        action_trace_bundle_id=action_trace_bundle_id,
        action_trace_actor=action_trace_actor,
        action_trace_action_kind=action_trace_action_kind,
        action_trace_target=action_trace_target,
        action_trace_focus_card_id=action_trace_focus_card_id,
        action_trace_touched_card_ids=action_trace_touched_card_ids,
    )


def apply_public_transition(
    public_state: HGroupPublicState,
    transition: PublicTransition,
    registry: CardRegistry,
    raw_post_state,
    config: HGroupConfig,
) -> HGroupPublicState:
    """Apply one public transition and return the updated shared public layer.

    This function handles all three public action kinds: clue, play, and discard.
    It preserves clue masks by stable ``card_id`` across slot compaction. The
    action trace is written as diagnostics; clue rows carry the focused
    ``card_id`` while non-clue rows keep ``NULL_CARD_ID``.

    Args:
        public_state: The shared public layer before the transition.
        transition: The typed public transition record extracted by Milestone 1.
        registry: The ``CardRegistry`` **before** this transition. Used to
            determine the new card id when a draw occurs.
        raw_post_state: The raw env state after the transition. Accepted for API
            completeness; the public layer derives all values from ``transition``
            and ``registry`` rather than reading ``raw_post_state`` directly.
        config: The fixed-capacity Milestone 2 config.

    Returns:
        A new ``HGroupPublicState`` reflecting the transition.
    """
    kind = transition.action.kind

    if kind in (ActionKind.REVEAL_COLOR, ActionKind.REVEAL_RANK):
        return _apply_clue_transition(public_state, transition, config)

    if kind in (ActionKind.PLAY, ActionKind.DISCARD):
        return _apply_play_discard_transition(public_state, transition, registry, config)

    raise ValueError(
        f"apply_public_transition received unexpected action kind: {kind!r}. "
        "Only REVEAL_COLOR, REVEAL_RANK, PLAY, and DISCARD are valid."
    )


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _apply_clue_transition(
    ps: HGroupPublicState,
    transition: PublicTransition,
    config: HGroupConfig,
) -> HGroupPublicState:
    """Update public state for a clue (REVEAL_COLOR or REVEAL_RANK) transition.

    Positively touched cards have their relevant attribute mask intersected with
    the hinted singleton. Cards in the target hand that were not touched have
    the hinted attribute value ruled out. All touch-metadata fields are updated
    by stable card id.
    """
    hint = transition.hint
    assert hint is not None  # Narrowing for callers that checked action kind.

    target = hint.target_player
    attr = hint.attribute          # "color" or "rank"
    attr_index = hint.attribute_index
    touched_slots = set(hint.touched_slots)
    bundle_id = int(ps.next_bundle_id)
    turn_index = int(ps.turn_index)
    focus_resolution = resolve_clue_focus(ps, hint)
    chop_resolution = resolve_public_chop(ps, target)

    # Copy mutable arrays.
    card_color_possible_mask = np.copy(np.asarray(ps.card_color_possible_mask))
    card_rank_possible_mask = np.copy(np.asarray(ps.card_rank_possible_mask))
    card_has_positive_clue = np.copy(np.asarray(ps.card_has_positive_clue))
    first_touch_bundle_id = np.copy(np.asarray(ps.first_touch_bundle_id))
    last_touch_bundle_id = np.copy(np.asarray(ps.last_touch_bundle_id))
    touch_count = np.copy(np.asarray(ps.touch_count))
    touched_this_turn_mask = np.zeros(config.deck_size, dtype=bool)
    newly_touched_this_turn_mask = np.zeros(config.deck_size, dtype=bool)
    chop_when_first_touched = np.copy(np.asarray(ps.chop_when_first_touched))
    slot_card_ids = np.asarray(ps.slot_card_ids)

    for slot in range(config.hand_size):
        card_id = int(slot_card_ids[target, slot])
        if card_id == NULL_CARD_ID:
            continue

        if slot in touched_slots:
            # Positively touched: intersect the relevant attribute mask with the hinted singleton.
            if attr == "color":
                singleton = np.zeros(config.num_colors, dtype=bool)
                singleton[attr_index] = True
                card_color_possible_mask[card_id] &= singleton
            else:
                singleton = np.zeros(config.num_ranks, dtype=bool)
                singleton[attr_index] = True
                card_rank_possible_mask[card_id] &= singleton

            touched_this_turn_mask[card_id] = True

            was_unclued = not bool(card_has_positive_clue[card_id])
            card_has_positive_clue[card_id] = True
            touch_count[card_id] += 1
            last_touch_bundle_id[card_id] = bundle_id

            if was_unclued:
                newly_touched_this_turn_mask[card_id] = True
                first_touch_bundle_id[card_id] = bundle_id
                chop_when_first_touched[card_id] = (slot == chop_resolution.chop_slot)
        else:
            # Negatively touched: rule out the hinted attribute value.
            if attr == "color":
                card_color_possible_mask[card_id, attr_index] = False
            else:
                card_rank_possible_mask[card_id, attr_index] = False

    # Record action-trace row for this turn.
    action_trace_valid = np.copy(np.asarray(ps.action_trace_valid))
    action_trace_bundle_id = np.copy(np.asarray(ps.action_trace_bundle_id))
    action_trace_actor = np.copy(np.asarray(ps.action_trace_actor))
    action_trace_action_kind = np.copy(np.asarray(ps.action_trace_action_kind))
    action_trace_target = np.copy(np.asarray(ps.action_trace_target))
    action_trace_focus_card_id = np.copy(np.asarray(ps.action_trace_focus_card_id))
    action_trace_touched_card_ids = np.copy(np.asarray(ps.action_trace_touched_card_ids))

    if turn_index < config.max_turns:
        action_trace_valid[turn_index] = True
        action_trace_bundle_id[turn_index] = bundle_id
        action_trace_actor[turn_index] = transition.actor
        action_trace_action_kind[turn_index] = int(PublicActionKind.CLUE)
        action_trace_target[turn_index] = target
        action_trace_focus_card_id[turn_index] = focus_resolution.focus_card_id
        _fill_touched_card_ids(
            action_trace_touched_card_ids,
            turn_index,
            slot_card_ids,
            target,
            touched_slots,
            config,
        )

    return HGroupPublicState(
        turn_index=np.int32(turn_index + 1),
        current_player=np.int32(transition.next_player),
        early_game_active=ps.early_game_active,
        info_tokens=np.int32(transition.info_tokens_after),
        life_tokens=np.int32(transition.life_tokens_after),
        fireworks=np.asarray(ps.fireworks),
        discard_counts=np.asarray(ps.discard_counts),
        slot_card_ids=slot_card_ids,
        card_owner=np.asarray(ps.card_owner),
        card_slot=np.asarray(ps.card_slot),
        card_zone=np.asarray(ps.card_zone),
        card_destination_index=np.asarray(ps.card_destination_index),
        card_has_positive_clue=card_has_positive_clue,
        card_color_possible_mask=card_color_possible_mask,
        card_rank_possible_mask=card_rank_possible_mask,
        first_touch_bundle_id=first_touch_bundle_id,
        last_touch_bundle_id=last_touch_bundle_id,
        touch_count=touch_count,
        touched_this_turn_mask=touched_this_turn_mask,
        newly_touched_this_turn_mask=newly_touched_this_turn_mask,
        chop_when_first_touched=chop_when_first_touched,
        revealed_identity_mask=np.asarray(ps.revealed_identity_mask),
        next_bundle_id=np.int32(bundle_id + 1),
        action_trace_valid=action_trace_valid,
        action_trace_bundle_id=action_trace_bundle_id,
        action_trace_actor=action_trace_actor,
        action_trace_action_kind=action_trace_action_kind,
        action_trace_target=action_trace_target,
        action_trace_focus_card_id=action_trace_focus_card_id,
        action_trace_touched_card_ids=action_trace_touched_card_ids,
    )


def _apply_play_discard_transition(
    ps: HGroupPublicState,
    transition: PublicTransition,
    registry: CardRegistry,
    config: HGroupConfig,
) -> HGroupPublicState:
    """Update public state for a play or discard transition.

    Handles card-zone transitions, revealed-identity recording, slot compaction,
    optional draw initialization, discard-count bookkeeping, fireworks updates,
    and early-game flag management.
    """
    card_move = transition.card_move
    assert card_move is not None

    actor = transition.actor
    slot = transition.action.slot
    assert slot is not None
    chop_resolution = resolve_public_chop(ps, actor)

    turn_index = int(ps.turn_index)
    is_discard_action = (transition.action.kind == ActionKind.DISCARD)
    is_failed_play = (not is_discard_action) and (card_move.play_successful is False)
    is_successful_play = (not is_discard_action) and (card_move.play_successful is True)

    # --- Copy mutable arrays ---

    slot_card_ids = np.copy(np.asarray(ps.slot_card_ids))
    card_owner = np.copy(np.asarray(ps.card_owner))
    card_slot_arr = np.copy(np.asarray(ps.card_slot))
    card_zone = np.copy(np.asarray(ps.card_zone))
    card_destination_index = np.copy(np.asarray(ps.card_destination_index))
    card_color_possible_mask = np.copy(np.asarray(ps.card_color_possible_mask))
    card_rank_possible_mask = np.copy(np.asarray(ps.card_rank_possible_mask))
    card_has_positive_clue = np.copy(np.asarray(ps.card_has_positive_clue))
    first_touch_bundle_id = np.copy(np.asarray(ps.first_touch_bundle_id))
    last_touch_bundle_id = np.copy(np.asarray(ps.last_touch_bundle_id))
    touch_count = np.copy(np.asarray(ps.touch_count))
    chop_when_first_touched = np.copy(np.asarray(ps.chop_when_first_touched))
    revealed_identity_mask = np.copy(np.asarray(ps.revealed_identity_mask))
    discard_counts = np.copy(np.asarray(ps.discard_counts))
    fireworks = np.copy(np.asarray(ps.fireworks))

    # --- Remove the played/discarded card from the actor's hand ---

    removed_card_id = int(slot_card_ids[actor, slot])

    # Reveal the identity and update zone.
    revealed = card_move.revealed_card
    assert revealed is not None
    identity_index = revealed.color * config.num_ranks + revealed.rank
    revealed_identity_mask[removed_card_id, identity_index] = True

    card_owner[removed_card_id] = NULL_OWNER
    card_slot_arr[removed_card_id] = NULL_SLOT
    card_destination_index[removed_card_id] = int(card_move.destination_index)

    if is_successful_play:
        card_zone[removed_card_id] = int(CardZone.FIREWORKS)
        fireworks[revealed.color] += 1
    else:
        # Discard or failed play both go to the discard pile.
        card_zone[removed_card_id] = int(CardZone.DISCARD)
        discard_counts[identity_index] += 1

    # --- Compact the actor's hand and optionally add a drawn card ---

    actor_hand = list(slot_card_ids[actor])  # current card ids in slot order
    actor_hand.pop(slot)                     # remove the played/discarded slot

    new_card_id = NULL_CARD_ID
    if transition.draw is not None:
        new_card_id = registry.next_card_id
        card_zone[new_card_id] = int(CardZone.HAND)
        card_owner[new_card_id] = actor
        # The draw slot is always hand_size - 1 after compaction.
        card_slot_arr[new_card_id] = config.hand_size - 1
        card_color_possible_mask[new_card_id] = True   # all-ones: unknown new card
        card_rank_possible_mask[new_card_id] = True
        card_has_positive_clue[new_card_id] = False
        touch_count[new_card_id] = 0
        first_touch_bundle_id[new_card_id] = NULL_BUNDLE_ID
        last_touch_bundle_id[new_card_id] = NULL_BUNDLE_ID
        chop_when_first_touched[new_card_id] = False

    actor_hand.append(new_card_id)
    slot_card_ids[actor] = np.array(actor_hand, dtype=np.int32)

    # Update card_slot for all surviving cards in the actor's hand whose slots shifted.
    for new_slot_idx, cid in enumerate(actor_hand):
        if cid != NULL_CARD_ID:
            card_slot_arr[cid] = new_slot_idx

    # --- Early-game flag: flips only when a player discards their actual chop ---

    early_game_active = bool(ps.early_game_active)
    if is_discard_action and early_game_active and chop_resolution.chop_slot == slot:
        early_game_active = False

    # --- Action trace ---

    action_trace_valid = np.copy(np.asarray(ps.action_trace_valid))
    action_trace_bundle_id = np.copy(np.asarray(ps.action_trace_bundle_id))
    action_trace_actor = np.copy(np.asarray(ps.action_trace_actor))
    action_trace_action_kind = np.copy(np.asarray(ps.action_trace_action_kind))
    action_trace_target_arr = np.copy(np.asarray(ps.action_trace_target))
    action_trace_focus_card_id = np.copy(np.asarray(ps.action_trace_focus_card_id))
    action_trace_touched_card_ids = np.copy(np.asarray(ps.action_trace_touched_card_ids))

    if turn_index < config.max_turns:
        action_trace_valid[turn_index] = True
        action_trace_bundle_id[turn_index] = int(ps.next_bundle_id)
        action_trace_actor[turn_index] = actor
        action_trace_action_kind[turn_index] = int(
            PublicActionKind.PLAY if (is_successful_play or is_failed_play) else PublicActionKind.DISCARD
        )
        action_trace_target_arr[turn_index] = -1
        action_trace_focus_card_id[turn_index] = NULL_CARD_ID

    return HGroupPublicState(
        turn_index=np.int32(turn_index + 1),
        current_player=np.int32(transition.next_player),
        early_game_active=early_game_active,
        info_tokens=np.int32(transition.info_tokens_after),
        life_tokens=np.int32(transition.life_tokens_after),
        fireworks=fireworks,
        discard_counts=discard_counts,
        slot_card_ids=slot_card_ids,
        card_owner=card_owner,
        card_slot=card_slot_arr,
        card_zone=card_zone,
        card_destination_index=card_destination_index,
        card_has_positive_clue=card_has_positive_clue,
        card_color_possible_mask=card_color_possible_mask,
        card_rank_possible_mask=card_rank_possible_mask,
        first_touch_bundle_id=first_touch_bundle_id,
        last_touch_bundle_id=last_touch_bundle_id,
        touch_count=touch_count,
        # Touched masks are cleared on every play/discard transition.
        touched_this_turn_mask=np.zeros(config.deck_size, dtype=bool),
        newly_touched_this_turn_mask=np.zeros(config.deck_size, dtype=bool),
        chop_when_first_touched=chop_when_first_touched,
        revealed_identity_mask=revealed_identity_mask,
        next_bundle_id=ps.next_bundle_id,  # Unchanged: no new bundle for play/discard.
        action_trace_valid=action_trace_valid,
        action_trace_bundle_id=action_trace_bundle_id,
        action_trace_actor=action_trace_actor,
        action_trace_action_kind=action_trace_action_kind,
        action_trace_target=action_trace_target_arr,
        action_trace_focus_card_id=action_trace_focus_card_id,
        action_trace_touched_card_ids=action_trace_touched_card_ids,
    )


def _fill_touched_card_ids(
    action_trace_touched_card_ids: np.ndarray,
    turn_index: int,
    slot_card_ids: np.ndarray,
    target: int,
    touched_slots: set[int],
    config: HGroupConfig,
) -> None:
    """Write stable touched-card ids into the action-trace row for this turn.

    Pads unused entries with ``NULL_CARD_ID``. Mutates
    ``action_trace_touched_card_ids`` in place.
    """
    write_pos = 0
    for slot in sorted(touched_slots):
        if write_pos >= config.max_touched_cards:
            break
        cid = int(slot_card_ids[target, slot])
        if cid != NULL_CARD_ID:
            action_trace_touched_card_ids[turn_index, write_pos] = cid
            write_pos += 1
