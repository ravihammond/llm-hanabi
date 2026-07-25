"""Chronological observer-relative knowledge compilation for the HSM."""

from __future__ import annotations

from dataclasses import fields

from flax import struct
import jax
import jax.numpy as jnp
from jax import jit, lax

from .archive import CardZone, ObserverReplayProjection
from .focused_clues import select_focus_slot
from .contract import (
    MAX_ACTIONS,
    MAX_CARDS,
    MAX_CONNECTIONS,
    MAX_DIAGNOSTIC_OUTPUTS,
    MAX_HAND_SIZE,
    MAX_PLAYERS,
    MAX_TRANSITIONS,
    NUM_CLASSIFIERS,
    NUM_IDENTITIES,
    STANDARD_IDENTITY_COPY_COUNTS,
    ActionClassification,
    ActionKind,
    CardNotes,
    Classifier,
    EvidenceFlag,
    ExactStatus,
    FocusedMeaning,
    HSMEvaluationRequest,
    HSMFullDiagnosticComputation,
    HSMDiagnoses,
    HSMConsensusProjection,
    HSMResult,
    RelaxedSources,
    ObligationKind,
    empty_hsm_result,
)
from .manifests import ProgramTable, generate_shared_capacity_manifest
from .program import (
    CardinalityTable,
    DecisionKind,
    GuardedTemporalConstraintProgram,
    KnowledgeFrameTable,
    KnowledgeFrameKind,
    LicenseKind,
    OutputKind,
    empty_constraint_program,
    validate_constraint_program,
)
from .solver import (
    SolverState,
    initialize_solver_state,
    solve_knowledge_frame,
    solve_knowledge_queries,
    solve_exact_program,
    solve_exact_selected_program,
    validate_query_dependencies,
)

_FULL_IDENTITY_MASK = (1 << NUM_IDENTITIES) - 1
_RANK_ZERO_IDENTITY_MASK = sum(1 << identity for identity in range(0, 25, 5))
_SHARED_MANIFEST = generate_shared_capacity_manifest()
_FRAME_KIND_COUNT = len(KnowledgeFrameKind)
_COPY_COUNTS = jnp.asarray(STANDARD_IDENTITY_COPY_COUNTS, dtype=jnp.uint8)
_AGGREGATE_RESTRICTION_CAPACITY = MAX_CARDS + MAX_CONNECTIONS * (MAX_CARDS + 1)


def _representative_identity(
    projection: ObserverReplayProjection,
    card_ids: jnp.ndarray,
) -> jnp.ndarray:
    """Return a stable index for calculations separately guarded by a domain.

    The lowest possible identity is only an array-indexing representative. It
    is not evidence that the represented card has that identity; callers whose
    output depends on one concrete identity must separately prove the domain is
    a singleton or that every possible identity yields the same conclusion.
    """

    safe_card_ids = jnp.clip(card_ids, 0, MAX_CARDS - 1)
    domains = projection.card_identity_mask[safe_card_ids]
    identity_axis = jnp.arange(NUM_IDENTITIES, dtype=jnp.uint32)
    identity_bits = jnp.left_shift(jnp.uint32(1), identity_axis)
    possible = (domains[..., None] & identity_bits) != 0
    return jnp.argmax(possible, axis=-1).astype(jnp.int16)


def _identity_domain_is_singleton(domains: jnp.ndarray) -> jnp.ndarray:
    """Return whether each nonempty Physical Card Identity domain is exact."""

    return (domains != 0) & ((domains & (domains - jnp.uint32(1))) == 0)


def _trash_identity_mask(fireworks: jnp.ndarray) -> jnp.ndarray:
    """Return identities already made useless by the current fireworks."""

    identity_axis = jnp.arange(NUM_IDENTITIES, dtype=jnp.int32)
    colors = identity_axis // 5
    ranks = identity_axis % 5
    identity_bits = jnp.left_shift(jnp.uint32(1), identity_axis.astype(jnp.uint32))
    return jnp.bitwise_or.reduce(
        jnp.where(ranks < fireworks[colors], identity_bits, jnp.uint32(0))
    )


def _known_trash(
    candidate_masks: jnp.ndarray,
    trash_identity_mask: jnp.ndarray,
    valid: jnp.ndarray,
) -> jnp.ndarray:
    """Return valid cards whose every possible identity is Trash."""

    return (
        valid & (candidate_masks != 0) & (candidate_masks & ~trash_identity_mask == 0)
    )


def _known_duplicate_trash_identity_mask(
    archive: ObserverReplayProjection,
    boundary: jnp.ndarray,
    observer: jnp.ndarray,
    observer_hand_masks: jnp.ndarray,
) -> jnp.ndarray:
    """Return identities with at least two currently clued known copies."""

    hands = archive.hand_card_ids[boundary]
    valid = hands >= 0
    safe_hands = jnp.clip(hands, 0, MAX_CARDS - 1)
    transition_axis = jnp.arange(MAX_TRANSITIONS, dtype=jnp.int16)
    touched = jnp.any(
        archive.touched_card_mask & (transition_axis[:, None] < boundary), axis=0
    )
    clued = valid & touched[safe_hands]
    physical_masks = archive.card_identity_mask[safe_hands]
    player_axis = jnp.arange(MAX_PLAYERS, dtype=jnp.int8)
    known_masks = jnp.where(
        player_axis[:, None] == observer,
        observer_hand_masks[None, :],
        physical_masks,
    )
    exact = (known_masks != 0) & ((known_masks & (known_masks - 1)) == 0)
    identity_axis = jnp.arange(NUM_IDENTITIES, dtype=jnp.uint32)
    identity_bits = jnp.left_shift(jnp.uint32(1), identity_axis)
    known_clued_copy_count = jnp.sum(
        clued[:, :, None]
        & exact[:, :, None]
        & (known_masks[:, :, None] == identity_bits[None, None, :]),
        axis=(0, 1),
    )
    return jnp.bitwise_or.reduce(
        jnp.where(known_clued_copy_count >= 2, identity_bits, jnp.uint32(0))
    )


def _resolve_action_rules(
    classification: ActionClassification,
    rule_follow: jnp.ndarray,
    rule_violation: jnp.ndarray,
) -> ActionClassification:
    """Apply the shared violation-wins hierarchy to per-rule action masks."""

    any_violation = jnp.any(rule_violation, axis=0)
    any_follow = jnp.any(rule_follow, axis=0)
    return classification.replace(
        final_follow_mask=any_follow & ~any_violation,
        final_violation_mask=any_violation,
        rule_follow_mask=rule_follow,
        rule_violation_mask=rule_violation,
    )


@jit
def _literal_identity_masks_for_observer(
    archive: ObserverReplayProjection,
    boundary: jnp.ndarray,
    observer: jnp.ndarray,
) -> jnp.ndarray:
    """Return clue-literal identity masks for every Stable Card ID."""

    transition_axis = jnp.arange(MAX_TRANSITIONS, dtype=jnp.int16)
    identity_axis = jnp.arange(NUM_IDENTITIES, dtype=jnp.int16)
    identity_bits = jnp.left_shift(jnp.uint32(1), identity_axis.astype(jnp.uint32))
    event_matches_identity = jnp.where(
        archive.transition_clue_is_color[:, None],
        identity_axis[None, :] // 5 == archive.transition_clue_value[:, None],
        identity_axis[None, :] % 5 == archive.transition_clue_value[:, None],
    )
    event_identity_mask = jnp.bitwise_or.reduce(
        jnp.where(event_matches_identity, identity_bits[None, :], jnp.uint32(0)),
        axis=1,
    )
    event_allowed_mask = jnp.where(
        archive.touched_card_mask,
        event_identity_mask[:, None],
        jnp.bitwise_xor(event_identity_mask, jnp.uint32(_FULL_IDENTITY_MASK))[:, None],
    )

    # Literal positive and negative information applies only while the card was
    # in the observer's hand; later movement cannot expose earlier hidden truth.
    observer_hands = archive.hand_card_ids[transition_axis, observer]
    card_axis = jnp.arange(MAX_CARDS, dtype=jnp.int8)
    card_was_in_hand = jnp.any(
        observer_hands[:, :, None] == card_axis[None, None, :], axis=1
    )
    clue_to_observer = (
        (transition_axis < boundary)
        & (
            (archive.transition_action_kind == int(ActionKind.REVEAL_COLOR))
            | (archive.transition_action_kind == int(ActionKind.REVEAL_RANK))
        )
        & (archive.transition_target_player == observer)
    )
    return jnp.bitwise_and.reduce(
        jnp.where(
            clue_to_observer[:, None] & card_was_in_hand,
            event_allowed_mask,
            jnp.uint32(_FULL_IDENTITY_MASK),
        ),
        axis=0,
    )


@jit
def _historical_unambiguous_ready_play_cards(
    archive: ObserverReplayProjection,
    boundary: jnp.ndarray,
) -> jnp.ndarray:
    """Return cards whose earlier focus was ready Play without a Save peer."""

    transition_axis = jnp.arange(MAX_TRANSITIONS, dtype=jnp.int16)
    past_clue = (transition_axis < boundary) & (
        (archive.transition_action_kind == int(ActionKind.REVEAL_COLOR))
        | (archive.transition_action_kind == int(ActionKind.REVEAL_RANK))
    )
    touched_before = jnp.cumsum(archive.touched_card_mask.astype(jnp.int16), axis=0) > 0
    touched_before = jnp.concatenate(
        (jnp.zeros_like(touched_before[:1]), touched_before[:-1]), axis=0
    )

    targets = jnp.clip(archive.transition_target_player, 0, MAX_PLAYERS - 1)
    hands = archive.hand_card_ids[transition_axis, targets]
    hand_valid = hands >= 0
    safe_hands = jnp.clip(hands, 0, MAX_CARDS - 1)
    previously_touched = touched_before[transition_axis[:, None], safe_hands]
    slot_axis = jnp.arange(MAX_HAND_SIZE, dtype=jnp.int8)
    chop_slot = jnp.min(
        jnp.where(hand_valid & ~previously_touched, slot_axis, MAX_HAND_SIZE), axis=1
    )
    safe_focus = jnp.clip(archive.focus_card_id, 0, MAX_CARDS - 1)
    focus_slot = archive.card_slot[transition_axis, safe_focus]
    focus_on_chop = (archive.focus_card_id >= 0) & (focus_slot == chop_slot)

    focus_domains = archive.card_identity_mask[safe_focus]
    focus_identity = _representative_identity(archive, safe_focus)
    focus_color = focus_identity // 5
    focus_rank = focus_identity % 5
    fireworks = archive.fireworks[transition_axis]
    ready = fireworks[transition_axis, focus_color] == focus_rank
    identity_axis = jnp.arange(NUM_IDENTITIES, dtype=jnp.int16)
    identity_bits = jnp.left_shift(jnp.uint32(1), identity_axis.astype(jnp.uint32))
    possible_identity = (focus_domains[:, None] & identity_bits[None, :]) != 0
    possible_ready = fireworks[:, identity_axis // 5] == identity_axis[None, :] % 5
    unambiguously_ready = jnp.all(
        ~possible_identity | possible_ready,
        axis=1,
    )
    remaining = _COPY_COUNTS[focus_identity].astype(jnp.int16) - archive.discard_counts[
        transition_axis, focus_identity
    ].astype(jnp.int16)
    critical = remaining == 1

    # Ordinary 2 eligibility is observer-relative to the historical clue giver:
    # one visible copy qualifies, or both visible copies must be current chops.
    visible_hands = archive.hand_card_ids[transition_axis]
    visible_safe = jnp.clip(visible_hands, 0, MAX_CARDS - 1)
    visible_identity = _representative_identity(archive, visible_safe)
    player_axis = jnp.arange(MAX_PLAYERS, dtype=jnp.int8)
    visible_to_giver = (visible_hands >= 0) & (
        player_axis[None, :, None] != archive.transition_actor[:, None, None]
    )
    matching_visible = visible_to_giver & (
        visible_identity == focus_identity[:, None, None]
    )
    visible_copy_count = jnp.sum(matching_visible, axis=(1, 2))
    visible_previously_touched = touched_before[
        transition_axis[:, None, None], visible_safe
    ]
    visible_chop_slot = jnp.min(
        jnp.where(
            (visible_hands >= 0) & ~visible_previously_touched,
            slot_axis[None, None, :],
            MAX_HAND_SIZE,
        ),
        axis=2,
    )
    visible_chop_card = jnp.take_along_axis(
        visible_hands,
        jnp.clip(visible_chop_slot, 0, MAX_HAND_SIZE - 1)[..., None],
        axis=2,
    )[..., 0]
    all_visible_copies_are_chop = jnp.all(
        ~matching_visible | (visible_hands == visible_chop_card[:, :, None]),
        axis=(1, 2),
    )
    ordinary_two_eligible = (visible_copy_count == 1) | (
        (visible_copy_count == 2) & all_visible_copies_are_chop
    )

    rank_clue = archive.transition_action_kind == int(ActionKind.REVEAL_RANK)
    five_save = (
        focus_on_chop
        & rank_clue
        & (archive.transition_clue_value == 4)
        & (focus_rank == 4)
        & ~ready
    )
    two_save = (
        focus_on_chop
        & rank_clue
        & (archive.transition_clue_value == 1)
        & (focus_rank == 1)
        & ~critical
        & (fireworks[transition_axis, focus_color] < 1)
        & ordinary_two_eligible
    )
    critical_save = focus_on_chop & critical & (focus_rank != 4) & ~ready
    supported = (
        past_clue & unambiguously_ready & ~(five_save | two_save | critical_save)
    )
    card_axis = jnp.arange(MAX_CARDS, dtype=jnp.int8)
    return jnp.any(
        supported[:, None] & (archive.focus_card_id[:, None] == card_axis[None, :]),
        axis=0,
    )


@jit
def _project_historical_card_notes(
    archive: ObserverReplayProjection,
    request: HSMEvaluationRequest,
    card_notes: CardNotes,
) -> CardNotes:
    """Replay accepted focused meanings onto the observer's current hand."""

    transition_axis = jnp.arange(MAX_TRANSITIONS, dtype=jnp.int16)
    past = transition_axis < request.target_boundary
    clue = past & (
        (archive.transition_action_kind == int(ActionKind.REVEAL_COLOR))
        | (archive.transition_action_kind == int(ActionKind.REVEAL_RANK))
    )
    targets = jnp.clip(archive.transition_target_player, 0, MAX_PLAYERS - 1)
    hands = archive.hand_card_ids[transition_axis, targets]
    hand_valid = hands >= 0
    safe_hands = jnp.clip(hands, 0, MAX_CARDS - 1)

    touched_before = jnp.cumsum(archive.touched_card_mask.astype(jnp.int16), axis=0) > 0
    touched_before = jnp.concatenate(
        (jnp.zeros_like(touched_before[:1]), touched_before[:-1]), axis=0
    )
    previously_touched = touched_before[transition_axis[:, None], safe_hands]
    chop_candidates = hand_valid & ~previously_touched
    slot_axis = jnp.arange(MAX_HAND_SIZE, dtype=jnp.int8)
    chop_slot = jnp.min(jnp.where(chop_candidates, slot_axis, MAX_HAND_SIZE), axis=1)
    safe_focus = jnp.clip(archive.focus_card_id, 0, MAX_CARDS - 1)
    focus_slot = archive.card_slot[transition_axis, safe_focus]
    focus_on_chop = (archive.focus_card_id >= 0) & (focus_slot == chop_slot)

    identity_axis = jnp.arange(NUM_IDENTITIES, dtype=jnp.int16)
    colors = identity_axis // 5
    ranks = identity_axis % 5
    identity_bits = jnp.left_shift(jnp.uint32(1), identity_axis.astype(jnp.uint32))
    boundary_fireworks = archive.fireworks[transition_axis]
    ready = boundary_fireworks[:, colors] == ranks[None, :]
    grounded_identity_available = jnp.any(
        touched_before[:, :, None]
        & (archive.card_zone[transition_axis] == int(CardZone.HAND))[:, :, None]
        & (archive.card_identity_mask[None, :, None] == identity_bits[None, None, :]),
        axis=1,
    )
    prerequisite_needed = (
        (colors[None, :, None] == colors[None, None, :])
        & (ranks[None, None, :] >= boundary_fireworks[:, colors][:, :, None])
        & (ranks[None, None, :] < ranks[None, :, None])
    )
    waiting = (ranks[None, :] > boundary_fireworks[:, colors]) & jnp.all(
        ~prerequisite_needed | grounded_identity_available[:, None, :],
        axis=2,
    )
    rank_clue = archive.transition_action_kind == int(ActionKind.REVEAL_RANK)
    five_save = (
        focus_on_chop[:, None]
        & rank_clue[:, None]
        & (archive.transition_clue_value[:, None] == 4)
        & (ranks[None, :] == 4)
        & ~ready
    )
    remaining = _COPY_COUNTS[None, :].astype(jnp.int16) - archive.discard_counts[
        transition_axis
    ].astype(jnp.int16)
    critical = remaining == 1
    two_save = (
        focus_on_chop[:, None]
        & rank_clue[:, None]
        & (archive.transition_clue_value[:, None] == 1)
        & (ranks[None, :] == 1)
        & ~critical
        & (boundary_fireworks[:, colors] < 1)
    )
    clue_matches_identity = jnp.where(
        archive.transition_clue_is_color[:, None],
        colors[None, :] == archive.transition_clue_value[:, None],
        ranks[None, :] == archive.transition_clue_value[:, None],
    )
    critical_save = (
        focus_on_chop[:, None]
        & critical
        & (ranks[None, :] != 4)
        & ~ready
        & clue_matches_identity
    )
    ready_bits = jnp.bitwise_or.reduce(
        jnp.where(ready, identity_bits[None, :], jnp.uint32(0)), axis=1
    )
    waiting_bits = jnp.bitwise_or.reduce(
        jnp.where(waiting, identity_bits[None, :], jnp.uint32(0)), axis=1
    )
    five_bits = jnp.bitwise_or.reduce(
        jnp.where(five_save, identity_bits[None, :], jnp.uint32(0)), axis=1
    )
    two_bits = jnp.bitwise_or.reduce(
        jnp.where(two_save, identity_bits[None, :], jnp.uint32(0)), axis=1
    )
    critical_bits = jnp.bitwise_or.reduce(
        jnp.where(critical_save, identity_bits[None, :], jnp.uint32(0)), axis=1
    )

    current_cards = card_notes.stable_card_id
    applies = (
        clue[:, None]
        & (archive.transition_target_player[:, None] == request.perspective_player)
        & (archive.focus_card_id[:, None] == current_cards[None, :])
        & card_notes.valid[None, :]
    )

    def collect(masks: jnp.ndarray) -> jnp.ndarray:
        return (
            jnp.bitwise_or.reduce(
                jnp.where(applies, masks[:, None], jnp.uint32(0)), axis=0
            )
            & card_notes.candidate_identity_mask
        )

    ready_masks = collect(ready_bits)
    waiting_masks = collect(waiting_bits)
    five_masks = collect(five_bits)
    two_masks = collect(two_bits)
    critical_masks = collect(critical_bits)
    play_masks = ready_masks | waiting_masks
    peer_masks = play_masks | five_masks | two_masks | critical_masks
    trash_bits = _trash_identity_mask(archive.fireworks[request.target_boundary])
    trash_bits |= _known_duplicate_trash_identity_mask(
        archive,
        request.target_boundary,
        request.perspective_player,
        card_notes.candidate_identity_mask,
    )
    return card_notes.replace(
        play_identity_mask=play_masks,
        ready_play_identity_mask=ready_masks,
        waiting_play_identity_mask=waiting_masks,
        five_save_identity_mask=five_masks,
        two_save_identity_mask=two_masks,
        critical_save_identity_mask=critical_masks,
        good_touch_identity_mask=peer_masks,
        trash_identity_mask=card_notes.candidate_identity_mask & trash_bits,
    )


@jit
def _project_candidate_clues(
    archive: ObserverReplayProjection,
    request: HSMEvaluationRequest,
    result: HSMResult,
    program: GuardedTemporalConstraintProgram,
) -> HSMResult:
    """Classify physically legal focused clues at the selected boundary."""

    action_axis = jnp.arange(request.legal_action_mask.shape[0], dtype=jnp.int32)
    hand_size = archive.hand_size.astype(jnp.int32)
    clue_start = 2 * hand_size
    color_span = 5 * (archive.num_players.astype(jnp.int32) - 1)
    clue_end = request.noop_action_id.astype(jnp.int32)
    owns_decision = (
        archive.current_player[request.target_boundary] == request.perspective_player
    ) & ~archive.terminal[request.target_boundary]
    clue_valid = (
        (action_axis >= clue_start)
        & (action_axis < clue_end)
        & request.legal_action_mask
        & owns_decision
    )

    is_color = action_axis < clue_start + color_span
    clue_local = jnp.where(
        is_color,
        action_axis - clue_start,
        action_axis - clue_start - color_span,
    )
    recipient_offset = clue_local // 5 + 1
    recipient = (
        request.perspective_player.astype(jnp.int32) + recipient_offset
    ) % archive.num_players.astype(jnp.int32)
    clue_value = clue_local % 5

    cards = archive.hand_card_ids[request.target_boundary, recipient]
    card_valid = cards >= 0
    safe_cards = jnp.clip(cards, 0, MAX_CARDS - 1)
    identities = _representative_identity(archive, safe_cards)
    colors = identities // 5
    ranks = identities % 5
    attributes = jnp.where(is_color[:, None], colors, ranks)
    touched = card_valid & (attributes == clue_value[:, None]) & clue_valid[:, None]

    transition_axis = jnp.arange(MAX_TRANSITIONS, dtype=jnp.int16)
    previously_touched_by_card = jnp.any(
        archive.touched_card_mask
        & (transition_axis[:, None] < request.target_boundary),
        axis=0,
    )
    previously_touched = previously_touched_by_card[safe_cards] & card_valid
    newly_touched = touched & ~previously_touched
    slot_axis = jnp.arange(MAX_HAND_SIZE, dtype=jnp.int32)
    chop_candidates = card_valid & ~previously_touched
    chop_slot = jnp.min(jnp.where(chop_candidates, slot_axis, MAX_HAND_SIZE), axis=1)
    has_chop = chop_slot < hand_size
    focus_slot = select_focus_slot(
        touched, previously_touched, card_valid, archive.hand_size
    )
    safe_focus_slot = jnp.clip(focus_slot, 0, MAX_HAND_SIZE - 1)
    focus_identity = jnp.take_along_axis(identities, safe_focus_slot[:, None], axis=1)[
        :, 0
    ]
    focus_card_id = jnp.take_along_axis(cards, safe_focus_slot[:, None], axis=1)[:, 0]
    focus_color = focus_identity // 5
    focus_rank = focus_identity % 5
    focus_on_chop = has_chop & (focus_slot == chop_slot)
    fireworks = archive.fireworks[request.target_boundary]
    ready_play = fireworks[focus_color] == focus_rank
    prerequisite_count = jnp.maximum(
        focus_rank.astype(jnp.int16) - fireworks[focus_color].astype(jnp.int16), 0
    )
    prerequisite_axis = jnp.arange(MAX_CARDS, dtype=jnp.int16)
    prerequisite_rank = (
        fireworks[focus_color, None].astype(jnp.int16) + prerequisite_axis[None, :]
    )
    prerequisite_needed = prerequisite_axis[None, :] < prerequisite_count[:, None]
    prerequisite_identity = (
        focus_color[:, None].astype(jnp.int16) * 5 + prerequisite_rank
    )
    card_axis = jnp.arange(MAX_CARDS, dtype=jnp.int16)
    card_in_hand = archive.card_zone[request.target_boundary] == int(CardZone.HAND)
    card_owner = archive.card_owner_seat[request.target_boundary]
    unambiguous_ready_play = _historical_unambiguous_ready_play_cards(
        archive, request.target_boundary
    )
    actor_literal_masks = _literal_identity_masks_for_observer(
        archive, request.target_boundary, request.perspective_player
    )
    prerequisite_identity_bits = jnp.left_shift(
        jnp.uint32(1), prerequisite_identity.astype(jnp.uint32)
    )
    # Other hands are visible to the actor. A prerequisite in the actor's own
    # hand is usable only when public clue information fixes its exact identity;
    # physical self-card truth must never license a waiting Play.
    prerequisite_observable = (
        card_owner[None, None, :] != request.perspective_player
    ) | (actor_literal_masks[None, None, :] == prerequisite_identity_bits[:, :, None])
    prerequisite_matches = (
        previously_touched_by_card[None, None, :]
        & card_in_hand[None, None, :]
        & unambiguous_ready_play[None, None, :]
        & prerequisite_observable
        & (
            _representative_identity(archive, jnp.arange(MAX_CARDS, dtype=jnp.int8))[
                None, None, :
            ]
            == prerequisite_identity[:, :, None]
        )
        & (card_axis[None, None, :] != focus_card_id[:, None, None])
    )
    prompt_prerequisite_card_ids = jnp.min(
        jnp.where(prerequisite_matches, card_axis, MAX_CARDS), axis=2
    )
    owner_axis = jnp.arange(MAX_PLAYERS, dtype=jnp.int8)
    prompt_owner_has_candidate_by_prerequisite = jnp.any(
        prerequisite_matches[:, :, None, :]
        & (card_owner[None, None, None, :] == owner_axis[None, None, :, None]),
        axis=3,
    )
    prompt_owner_count_by_prerequisite = jnp.sum(
        prompt_owner_has_candidate_by_prerequisite, axis=2
    )
    prompt_owner_by_prerequisite = jnp.argmax(
        prompt_owner_has_candidate_by_prerequisite, axis=2
    ).astype(jnp.int8)

    # A Finesse belongs to the player who acts immediately after the clue giver,
    # before the more distant recipient can act on the focused Play clue.
    finesse_owner = jnp.broadcast_to(
        (request.perspective_player + 1) % archive.num_players, recipient.shape
    )
    finesse_hand = archive.hand_card_ids[request.target_boundary, finesse_owner]
    safe_finesse_hand = jnp.clip(finesse_hand, 0, MAX_CARDS - 1)
    finesse_unclued = (finesse_hand >= 0) & ~previously_touched_by_card[
        safe_finesse_hand
    ]
    finesse_slot = jnp.max(jnp.where(finesse_unclued, slot_axis, -1), axis=1)
    finesse_card = jnp.take_along_axis(
        finesse_hand,
        jnp.clip(finesse_slot, 0, MAX_HAND_SIZE - 1)[:, None],
        axis=1,
    )[:, 0]
    safe_finesse_card = jnp.clip(finesse_card, 0, MAX_CARDS - 1)
    finesse_matches = (
        (prerequisite_axis[None, :] == 0)
        & prerequisite_needed
        & (prompt_owner_count_by_prerequisite == 0)
        & (finesse_owner[:, None] != request.perspective_player)
        & (finesse_card[:, None] >= 0)
        & ~previously_touched_by_card[safe_finesse_card][:, None]
        & (
            _representative_identity(archive, safe_finesse_card)[:, None]
            == prerequisite_identity
        )
    )
    prerequisite_card_ids = jnp.where(
        prompt_prerequisite_card_ids < MAX_CARDS,
        prompt_prerequisite_card_ids,
        jnp.where(finesse_matches, finesse_card[:, None], MAX_CARDS),
    )
    prerequisite_found = prerequisite_card_ids < MAX_CARDS
    waiting_play = (prerequisite_count > 0) & jnp.all(
        ~prerequisite_needed | prerequisite_found, axis=1
    )

    five_save = (
        focus_on_chop & ~is_color & (clue_value == 4) & (focus_rank == 4) & ~ready_play
    )
    remaining_copies = _COPY_COUNTS[focus_identity] - archive.discard_counts[
        request.target_boundary, focus_identity
    ].astype(jnp.uint8)
    critical = remaining_copies == 1
    critical_save = focus_on_chop & critical & (focus_rank != 4) & ~ready_play

    visible_hands = archive.hand_card_ids[request.target_boundary]
    visible_safe = jnp.clip(visible_hands, 0, MAX_CARDS - 1)
    visible_identity = _representative_identity(archive, visible_safe)
    visible_to_actor = (visible_hands >= 0) & (
        jnp.arange(archive.hand_card_ids.shape[1], dtype=jnp.int8)[:, None]
        != request.perspective_player
    )
    matching_visible = visible_to_actor[None, :, :] & (
        visible_identity[None, :, :] == focus_identity[:, None, None]
    )
    visible_focus_copies = jnp.sum(matching_visible, axis=(1, 2))
    visible_previously_touched = previously_touched_by_card[visible_safe] & (
        visible_hands >= 0
    )
    visible_chop_slot = jnp.min(
        jnp.where(
            (visible_hands >= 0) & ~visible_previously_touched,
            slot_axis[None, :],
            MAX_HAND_SIZE,
        ),
        axis=1,
    )
    visible_chop_card = jnp.take_along_axis(
        visible_hands,
        jnp.clip(visible_chop_slot, 0, MAX_HAND_SIZE - 1)[:, None],
        axis=1,
    )[:, 0]
    every_visible_copy_is_chop = jnp.all(
        ~matching_visible
        | (visible_hands[None, :, :] == visible_chop_card[None, :, None]),
        axis=(1, 2),
    )
    ordinary_two_eligible = (visible_focus_copies == 1) | (
        (visible_focus_copies == 2) & every_visible_copy_is_chop
    )
    two_save = (
        focus_on_chop
        & ~is_color
        & (clue_value == 1)
        & (focus_rank == 1)
        & ~critical
        & (fireworks[focus_color] < 1)
        & ordinary_two_eligible
    )
    first_prerequisite_candidates = prerequisite_matches[:, 0]
    prompt_owner_count = prompt_owner_count_by_prerequisite[:, 0]
    prompt_owner = prompt_owner_by_prerequisite[:, 0]
    prompt_connection = waiting_play & (prompt_owner_count == 1)
    finesse_connection = waiting_play & finesse_matches[:, 0]
    connection_package = prompt_connection | finesse_connection
    # Waiting Play and its concrete connection are one atomic package. A path
    # with split Prompt ownership is rejected instead of choosing one witness.
    waiting_play &= connection_package
    play = ready_play | waiting_play
    peer_meaning = play | five_save | two_save | critical_save

    focus_selector = slot_axis[None, :] == focus_slot[:, None]
    side_new = newly_touched & ~focus_selector
    identity_axis = jnp.arange(NUM_IDENTITIES, dtype=jnp.int32)
    identity_ranks = identity_axis % 5
    identity_colors = identity_axis // 5
    identity_bits = jnp.left_shift(jnp.uint32(1), identity_axis.astype(jnp.uint32))
    literal_by_player = jnp.stack(
        tuple(
            _literal_identity_masks_for_observer(
                archive, request.target_boundary, jnp.asarray(player, dtype=jnp.int8)
            )
            for player in range(MAX_PLAYERS)
        )
    )
    pre_clue_literal_mask = literal_by_player[recipient[:, None], safe_cards]
    candidate_matches_identity = jnp.where(
        is_color[:, None],
        identity_colors[None, :] == clue_value[:, None],
        identity_ranks[None, :] == clue_value[:, None],
    )
    candidate_identity_mask = jnp.bitwise_or.reduce(
        jnp.where(candidate_matches_identity, identity_bits[None, :], jnp.uint32(0)),
        axis=1,
    )
    post_clue_literal_mask = pre_clue_literal_mask & jnp.where(
        touched,
        candidate_identity_mask[:, None],
        jnp.bitwise_xor(candidate_identity_mask, jnp.uint32(_FULL_IDENTITY_MASK))[
            :, None
        ],
    )

    # Each legal clue owns one guarded Counterfactual Post-Clue frame. Activate
    # only that branch and solve its recipient domains with the exact copy
    # constraints; invalid actions keep the cheap literal projection as padding.
    branch_decision = program.decisions.valid & (
        program.decisions.kind == int(DecisionKind.BRANCH)
    )
    root_state = initialize_solver_state(program)
    false_branch_domains = jnp.where(
        branch_decision, jnp.uint32(1), root_state.decision_domains
    )
    compact_action_index = jnp.cumsum(clue_valid.astype(jnp.int32)) - 1

    def solve_candidate_post_clue(args):
        valid, compact_index, candidate_recipient, candidate_cards, literal_masks = args
        safe_compact_index = jnp.clip(
            compact_index, 0, program.guards.valid.shape[0] - 1
        )
        decision_id = program.guards.decision_id[safe_compact_index]
        safe_decision_id = jnp.maximum(decision_id, 0)
        decision_domains = false_branch_domains.at[safe_decision_id].set(
            jnp.where(valid, jnp.uint32(2), false_branch_domains[safe_decision_id])
        )
        state = root_state.replace(decision_domains=decision_domains)
        frame_id = _knowledge_frame_id(
            request.target_boundary,
            candidate_recipient,
            archive.num_players,
            KnowledgeFrameKind.COUNTERFACTUAL_POST_CLUE,
        )

        def solve(_):
            solution = solve_knowledge_frame(program, frame_id, state)
            return solution.identity_domains[candidate_cards]

        return lax.cond(valid, solve, lambda _: literal_masks, operand=None)

    post_clue_identity_mask = lax.map(
        solve_candidate_post_clue,
        (
            clue_valid,
            compact_action_index,
            recipient,
            safe_cards,
            post_clue_literal_mask,
        ),
    )
    trash_identity_mask = _trash_identity_mask(fireworks)

    # Future-play support comes only from earlier unambiguous ready Plays. For
    # the receiver's own cards, literal knowledge must fix the identity; other
    # hands are physically visible to that receiver.
    supported_ready_card = _historical_unambiguous_ready_play_cards(
        archive, request.target_boundary
    )
    current_owner = archive.card_owner_seat[request.target_boundary]
    receiver_observes_identity = (
        current_owner[None, None, :] != recipient[:, None, None]
    ) | (literal_by_player[recipient][:, None, :] == identity_bits[None, :, None])
    supported_identity_available = jnp.any(
        supported_ready_card[None, None, :]
        & card_in_hand[None, None, :]
        & receiver_observes_identity
        & (
            _representative_identity(archive, jnp.arange(MAX_CARDS, dtype=jnp.int8))[
                None, None, :
            ].astype(jnp.int32)
            == identity_axis[None, :, None]
        ),
        axis=2,
    )
    needed_lower = (
        (identity_colors[None, :, None] == identity_colors[None, None, :])
        & (identity_ranks[None, None, :] >= fireworks[identity_colors][None, None, :])
        & (identity_ranks[None, None, :] < identity_ranks[None, :, None])
    )
    future_supported_identity = jnp.all(
        supported_identity_available[:, None, :] | ~needed_lower,
        axis=2,
    )
    future_identity_mask = jnp.bitwise_or.reduce(
        jnp.where(
            future_supported_identity,
            identity_bits[None, :],
            jnp.uint32(0),
        ),
        axis=1,
    )
    side_future_play = (post_clue_identity_mask != 0) & (
        post_clue_identity_mask & ~future_identity_mask[:, None] == 0
    )
    side_supported_mask = trash_identity_mask | future_identity_mask
    side_supported = (post_clue_identity_mask != 0) & (
        post_clue_identity_mask & ~side_supported_mask[:, None] == 0
    )
    side_ok = jnp.all(~side_new | side_supported, axis=1)
    good_touch = peer_meaning & side_ok

    literal_recipient_mask = pre_clue_literal_mask
    known_trash = (
        card_valid
        & (literal_recipient_mask != 0)
        & (literal_recipient_mask & ~trash_identity_mask == 0)
    )
    recipient_has_known_trash = jnp.any(known_trash, axis=1)

    save_meaning = five_save | two_save | critical_save
    protected_play = ready_play & (visible_focus_copies == 1)
    save_principle = (
        focus_on_chop
        & ~recipient_has_known_trash
        & (save_meaning | protected_play)
        & ~good_touch
    )
    tempo = play & ~jnp.any(newly_touched, axis=1) & ~connection_package
    valuable_new = jnp.any(
        newly_touched
        & ~known_trash
        & (focus_selector & peer_meaning[:, None] | side_future_play),
        axis=1,
    )
    mcvp_follow = (valuable_new | connection_package) & ~tempo

    focused_follow = clue_valid & peer_meaning
    focused_violation = clue_valid & ~peer_meaning
    good_touch_follow = clue_valid & good_touch
    good_touch_violation = clue_valid & ~good_touch & ~save_principle
    save_follow = clue_valid & save_principle
    mcvp_enabled = request.semantic_profile.mcvp_enabled
    mcvp_follow = clue_valid & mcvp_enabled & mcvp_follow
    mcvp_violation = clue_valid & mcvp_enabled & ~mcvp_follow

    rule_follow = result.action_classification.rule_follow_mask
    rule_violation = result.action_classification.rule_violation_mask
    rule_follow = rule_follow.at[int(Classifier.FOCUSED_CLUE)].set(focused_follow)
    rule_violation = rule_violation.at[int(Classifier.FOCUSED_CLUE)].set(
        focused_violation
    )
    rule_follow = rule_follow.at[int(Classifier.GOOD_TOUCH)].set(good_touch_follow)
    rule_violation = rule_violation.at[int(Classifier.GOOD_TOUCH)].set(
        good_touch_violation
    )
    rule_follow = rule_follow.at[int(Classifier.SAVE_PRINCIPLE)].set(save_follow)
    rule_follow = rule_follow.at[int(Classifier.MCVP)].set(mcvp_follow)
    rule_violation = rule_violation.at[int(Classifier.MCVP)].set(mcvp_violation)

    focused_meanings = result.action_classification.focused_meaning_mask
    focused_meanings = focused_meanings.at[:, int(FocusedMeaning.PLAY)].set(
        clue_valid & play
    )
    focused_meanings = focused_meanings.at[:, int(FocusedMeaning.FIVE_SAVE)].set(
        clue_valid & five_save
    )
    focused_meanings = focused_meanings.at[:, int(FocusedMeaning.TWO_SAVE)].set(
        clue_valid & two_save
    )
    focused_meanings = focused_meanings.at[:, int(FocusedMeaning.CRITICAL_SAVE)].set(
        clue_valid & critical_save
    )
    evidence = result.action_classification.semantic_evidence_mask
    evidence = evidence.at[:, int(EvidenceFlag.PLAY_READY)].set(clue_valid & ready_play)
    evidence = evidence.at[:, int(EvidenceFlag.PLAY_WAITING)].set(
        clue_valid & waiting_play
    )
    evidence = evidence.at[:, int(EvidenceFlag.TEMPO)].set(clue_valid & tempo)
    evidence = evidence.at[:, int(EvidenceFlag.SAVE_PRINCIPLE_APPLIED)].set(save_follow)

    classification = _resolve_action_rules(
        result.action_classification, rule_follow, rule_violation
    ).replace(
        focused_meaning_mask=focused_meanings,
        semantic_evidence_mask=evidence,
    )
    connection_actions = jnp.nonzero(
        clue_valid & play, size=result.play_connections.valid.shape[0], fill_value=0
    )[0]
    connection_count = jnp.sum(clue_valid & play, dtype=jnp.int32)
    connection_axis = jnp.arange(result.play_connections.valid.shape[0])
    connection_valid = connection_axis < connection_count
    selected_prerequisite_count = prerequisite_count[connection_actions]
    selected_prerequisites = prerequisite_card_ids[connection_actions]
    selected_prerequisite_valid = (
        prerequisite_axis[None, :] < selected_prerequisite_count[:, None]
    )
    selected_prerequisite_identity = prerequisite_identity[connection_actions]
    connections = result.play_connections.replace(
        valid=connection_valid,
        source_transition_index=jnp.where(
            connection_valid, request.target_boundary, -1
        ).astype(jnp.int16),
        available_from_boundary=jnp.where(
            connection_valid, request.target_boundary + 1, -1
        ).astype(jnp.int16),
        provenance_id=jnp.where(connection_valid, connection_axis, -1).astype(
            jnp.int16
        ),
        focus_card_id=jnp.where(
            connection_valid, focus_card_id[connection_actions], -1
        ).astype(jnp.int8),
        focus_identity_mask=jnp.where(
            connection_valid,
            jnp.left_shift(jnp.uint32(1), focus_identity[connection_actions]),
            jnp.uint32(0),
        ),
        prerequisite_count=jnp.where(
            connection_valid, selected_prerequisite_count, 0
        ).astype(jnp.int8),
        prerequisite_card_ids=jnp.where(
            connection_valid[:, None] & selected_prerequisite_valid,
            selected_prerequisites,
            -1,
        ).astype(jnp.int8),
        prerequisite_identity_masks=jnp.where(
            connection_valid[:, None] & selected_prerequisite_valid,
            jnp.left_shift(jnp.uint32(1), selected_prerequisite_identity),
            jnp.uint32(0),
        ),
    )
    selected_prompt = prompt_connection[connection_actions] & connection_valid
    selected_finesse = finesse_connection[connection_actions] & connection_valid
    selected_obligation = selected_prompt | selected_finesse
    selected_obligation_owner = jnp.where(
        selected_prompt,
        prompt_owner[connection_actions],
        finesse_owner[connection_actions],
    )
    selected_candidate_match = first_prerequisite_candidates[connection_actions]
    selected_candidate_match = (
        selected_prompt[:, None]
        & selected_candidate_match
        & (card_owner[None, :] == selected_obligation_owner[:, None])
    )
    selected_finesse_card = finesse_card[connection_actions]
    selected_candidate_match |= selected_finesse[:, None] & (
        jnp.arange(MAX_CARDS, dtype=jnp.int16)[None, :]
        == selected_finesse_card[:, None]
    )
    candidate_sort_key = jnp.where(
        selected_candidate_match,
        MAX_HAND_SIZE - 1 - archive.card_slot[request.target_boundary],
        MAX_HAND_SIZE + jnp.arange(MAX_CARDS, dtype=jnp.int8),
    )
    ordered_candidate_ids = jnp.argsort(candidate_sort_key, axis=1)[
        :, :MAX_HAND_SIZE
    ].astype(jnp.int8)
    candidate_count = jnp.sum(selected_candidate_match, axis=1).astype(jnp.int8)
    candidate_valid = (
        jnp.arange(MAX_HAND_SIZE, dtype=jnp.int8)[None, :] < candidate_count[:, None]
    )
    obligations = result.obligations.replace(
        valid=selected_obligation,
        source_transition_index=jnp.where(
            selected_obligation, request.target_boundary, -1
        ).astype(jnp.int16),
        available_from_boundary=jnp.where(
            selected_obligation, request.target_boundary + 1, -1
        ).astype(jnp.int16),
        provenance_id=jnp.where(selected_obligation, connection_axis, -1).astype(
            jnp.int16
        ),
        kind=jnp.where(
            selected_prompt,
            int(ObligationKind.PROMPT),
            jnp.where(selected_finesse, int(ObligationKind.FINESSE), 0),
        ).astype(jnp.uint8),
        owner_player=jnp.where(
            selected_obligation, selected_obligation_owner, -1
        ).astype(jnp.int8),
        focus_card_id=jnp.where(
            selected_obligation, focus_card_id[connection_actions], -1
        ).astype(jnp.int8),
        focus_identity_mask=jnp.where(
            selected_obligation,
            jnp.left_shift(jnp.uint32(1), focus_identity[connection_actions]),
            jnp.uint32(0),
        ),
        candidate_count=jnp.where(selected_obligation, candidate_count, 0).astype(
            jnp.int8
        ),
        current_candidate_index=jnp.where(selected_obligation, 0, -1).astype(jnp.int8),
        candidate_card_ids=jnp.where(
            selected_obligation[:, None] & candidate_valid,
            ordered_candidate_ids,
            -1,
        ).astype(jnp.int8),
        candidate_identity_masks=jnp.where(
            selected_obligation[:, None] & candidate_valid,
            jnp.left_shift(jnp.uint32(1), selected_prerequisite_identity[:, :1]),
            jnp.uint32(0),
        ),
    )
    capacity = result.capacity_diagnostics.replace(
        connection_count=connection_count.astype(jnp.int8),
        obligation_count=jnp.sum(selected_obligation, dtype=jnp.int8),
    )
    return result.replace(
        action_classification=classification,
        play_connections=connections,
        obligations=obligations,
        capacity_diagnostics=capacity,
    )


@jit
def _project_play_responses(
    archive: ObserverReplayProjection,
    request: HSMEvaluationRequest,
    result: HSMResult,
) -> HSMResult:
    """Classify legal plays supported by an established ready Play meaning."""

    slot_axis = jnp.arange(MAX_HAND_SIZE, dtype=jnp.int32)
    action_ids = archive.hand_size.astype(jnp.int32) + slot_axis
    action_in_topology = slot_axis < archive.hand_size
    safe_action_ids = jnp.clip(action_ids, 0, request.legal_action_mask.shape[0] - 1)
    current_hand = archive.hand_card_ids[
        request.target_boundary, request.perspective_player
    ]
    connections = result.play_connections
    connection_focus = connections.focus_card_id
    identity_axis = jnp.arange(NUM_IDENTITIES, dtype=jnp.int16)
    identity_bits = jnp.left_shift(jnp.uint32(1), identity_axis.astype(jnp.uint32))
    prerequisite_possible = (
        connections.prerequisite_identity_masks[:, :, None]
        & identity_bits[None, None, :]
    ) != 0
    identity_fulfilled = (
        archive.fireworks[
            request.target_boundary,
            identity_axis // 5,
        ]
        > identity_axis % 5
    )
    prerequisite_fulfilled = jnp.all(
        ~prerequisite_possible | identity_fulfilled[None, None, :],
        axis=2,
    )
    prerequisite_valid = (
        jnp.arange(MAX_CARDS)[None, :] < connections.prerequisite_count[:, None]
    )
    ready_connection = connections.valid & jnp.all(
        ~prerequisite_valid | prerequisite_fulfilled, axis=1
    )
    ready_slot = jnp.any(
        ready_connection[:, None]
        & (connection_focus[:, None] == current_hand[None, :]),
        axis=0,
    )
    save_peer = (
        (result.card_notes.five_save_identity_mask != 0)
        | (result.card_notes.two_save_identity_mask != 0)
        | (result.card_notes.critical_save_identity_mask != 0)
    )
    follows = (
        result.action_classification.available
        & action_in_topology
        & request.legal_action_mask[safe_action_ids]
        & ready_slot
        & ~save_peer
    )
    play_follow = (
        jnp.zeros_like(request.legal_action_mask).at[safe_action_ids].set(follows)
    )
    rule_follow = result.action_classification.rule_follow_mask.at[
        int(Classifier.PLAY_RESPONSE)
    ].set(play_follow)
    rule_violation = result.action_classification.rule_violation_mask
    classification = _resolve_action_rules(
        result.action_classification, rule_follow, rule_violation
    )
    return result.replace(action_classification=classification)


@jit
def _project_discards(
    archive: ObserverReplayProjection,
    request: HSMEvaluationRequest,
    result: HSMResult,
    program: GuardedTemporalConstraintProgram,
    solver_state: SolverState,
) -> HSMResult:
    """Classify known-Trash and ordinary chop discard targets."""

    slot_axis = jnp.arange(MAX_HAND_SIZE, dtype=jnp.int32)
    action_in_topology = slot_axis < archive.hand_size
    discard_legal = (
        result.action_classification.available
        & action_in_topology
        & request.legal_action_mask[slot_axis]
    )
    candidate_masks = result.card_notes.candidate_identity_mask
    trash_identity_mask = _trash_identity_mask(
        archive.fireworks[request.target_boundary]
    )
    trash_identity_mask |= _known_duplicate_trash_identity_mask(
        archive,
        request.target_boundary,
        request.perspective_player,
        candidate_masks,
    )
    known_trash = _known_trash(
        candidate_masks, trash_identity_mask, result.card_notes.valid
    )

    current_cards = result.card_notes.stable_card_id
    safe_cards = jnp.clip(current_cards, 0, MAX_CARDS - 1)
    transition_axis = jnp.arange(MAX_TRANSITIONS, dtype=jnp.int16)
    previously_touched_by_card = jnp.any(
        archive.touched_card_mask
        & (transition_axis[:, None] < request.target_boundary),
        axis=0,
    )
    chop_candidates = (
        result.card_notes.valid & ~previously_touched_by_card[safe_cards] & ~known_trash
    )
    chop_slot = jnp.min(jnp.where(chop_candidates, slot_axis, MAX_HAND_SIZE), axis=0)
    chop = result.card_notes.valid & (slot_axis == chop_slot)
    has_known_trash = jnp.any(known_trash)
    has_chop = chop_slot < archive.hand_size
    discard_target = jnp.where(has_known_trash, known_trash, chop & has_chop)
    target_established = has_known_trash | has_chop

    historical_hands = archive.hand_card_ids[
        transition_axis, jnp.clip(archive.transition_actor, 0, MAX_PLAYERS - 1)
    ]
    historical_valid = historical_hands >= 0
    historical_safe_cards = jnp.clip(historical_hands, 0, MAX_CARDS - 1)
    # Shift cumulative touches by one transition so historical chop and Trash
    # are reconstructed strictly from the actor's pre-action Knowledge Frame.
    touched_before = jnp.cumsum(archive.touched_card_mask.astype(jnp.int16), axis=0) > 0
    touched_before = jnp.concatenate(
        (jnp.zeros_like(touched_before[:1]), touched_before[:-1]), axis=0
    )
    historical_touched = touched_before[transition_axis[:, None], historical_safe_cards]

    # Re-solve only historical discard frames so negative clues and exact copy
    # elimination are interpreted from each actor's pre-action knowledge.
    historical_known_trash = jnp.zeros_like(historical_valid)

    def classify_historical_trash(
        index: jnp.ndarray, known_trash_by_transition: jnp.ndarray
    ) -> jnp.ndarray:
        is_prior_discard = (index < request.target_boundary) & (
            archive.transition_action_kind[index] == int(ActionKind.DISCARD)
        )

        def solve(current_known_trash: jnp.ndarray) -> jnp.ndarray:
            actor = jnp.clip(archive.transition_actor[index], 0, MAX_PLAYERS - 1)
            frame_id = _knowledge_frame_id(
                index,
                actor,
                archive.num_players,
                KnowledgeFrameKind.PRE_ACTION,
            )
            solution = solve_knowledge_frame(program, frame_id, solver_state)
            cards = historical_safe_cards[index]
            candidate_masks = solution.identity_domains[cards]
            historical_trash_identity_mask = _trash_identity_mask(
                archive.fireworks[index]
            )
            historical_trash_identity_mask |= _known_duplicate_trash_identity_mask(
                archive, index, actor, candidate_masks
            )
            known_trash_for_hand = _known_trash(
                candidate_masks,
                historical_trash_identity_mask,
                historical_valid[index] & solution.card_valid[cards],
            )
            return current_known_trash.at[index].set(known_trash_for_hand)

        return lax.cond(
            is_prior_discard,
            solve,
            lambda current_known_trash: current_known_trash,
            known_trash_by_transition,
        )

    historical_known_trash = lax.fori_loop(
        0,
        MAX_TRANSITIONS,
        classify_historical_trash,
        historical_known_trash,
    )
    historical_chop_slot = jnp.min(
        jnp.where(
            historical_valid & ~historical_touched & ~historical_known_trash,
            slot_axis[None, :],
            MAX_HAND_SIZE,
        ),
        axis=1,
    )
    historical_chop_card = jnp.take_along_axis(
        historical_hands,
        jnp.clip(historical_chop_slot, 0, MAX_HAND_SIZE - 1)[:, None],
        axis=1,
    )[:, 0]
    prior_chop_discard = (
        (transition_axis < request.target_boundary)
        & (archive.transition_action_kind == int(ActionKind.DISCARD))
        & (archive.transition_card_id == historical_chop_card)
        & (historical_chop_slot < archive.hand_size)
    )
    early_game = ~jnp.any(prior_chop_discard)
    clue_meaning = jnp.any(result.action_classification.focused_meaning_mask, axis=1)
    tempo = result.action_classification.semantic_evidence_mask[
        :, int(EvidenceFlag.TEMPO)
    ]
    # Tempo is Play metadata, but it is explicitly not a remaining Early Game clue.
    qualifying_clue_remains = jnp.any(
        result.action_classification.final_follow_mask & clue_meaning & ~tempo
    )

    follows = discard_legal & discard_target
    violations = discard_legal & target_established & ~discard_target
    follow_mask = jnp.zeros_like(request.legal_action_mask).at[slot_axis].set(follows)
    violation_mask = (
        jnp.zeros_like(request.legal_action_mask).at[slot_axis].set(violations)
    )
    rule_follow = result.action_classification.rule_follow_mask.at[
        int(Classifier.TRASH_BEFORE_CHOP)
    ].set(follow_mask)
    rule_violation = result.action_classification.rule_violation_mask.at[
        int(Classifier.TRASH_BEFORE_CHOP)
    ].set(violation_mask)
    early_follows = (
        discard_legal & early_game & (known_trash | (chop & ~qualifying_clue_remains))
    )
    early_violations = (
        discard_legal & early_game & chop & qualifying_clue_remains & ~known_trash
    )
    early_follow_mask = (
        jnp.zeros_like(request.legal_action_mask).at[slot_axis].set(early_follows)
    )
    early_violation_mask = (
        jnp.zeros_like(request.legal_action_mask).at[slot_axis].set(early_violations)
    )
    rule_follow = rule_follow.at[int(Classifier.EARLY_GAME)].set(early_follow_mask)
    rule_violation = rule_violation.at[int(Classifier.EARLY_GAME)].set(
        early_violation_mask
    )
    evidence = result.action_classification.semantic_evidence_mask
    evidence = evidence.at[slot_axis, int(EvidenceFlag.KNOWN_TRASH_DISCARD)].set(
        discard_legal & known_trash
    )
    evidence = evidence.at[slot_axis, int(EvidenceFlag.CHOP_DISCARD)].set(
        discard_legal & chop & has_chop
    )
    classification = _resolve_action_rules(
        result.action_classification.replace(semantic_evidence_mask=evidence),
        rule_follow,
        rule_violation,
    )
    return result.replace(action_classification=classification)


@jit
def _project_historical_connections(
    archive: ObserverReplayProjection,
    request: HSMEvaluationRequest,
    result: HSMResult,
) -> HSMResult:
    """Replay source-time Play paths and derive their current physical support."""

    transition_axis = jnp.arange(MAX_TRANSITIONS, dtype=jnp.int16)
    past_clue = (transition_axis < request.target_boundary) & (
        (archive.transition_action_kind == int(ActionKind.REVEAL_COLOR))
        | (archive.transition_action_kind == int(ActionKind.REVEAL_RANK))
    )
    prerequisite_axis = jnp.arange(MAX_CARDS, dtype=jnp.int16)
    card_axis = jnp.arange(MAX_CARDS, dtype=jnp.int16)
    player_axis = jnp.arange(MAX_PLAYERS, dtype=jnp.int8)
    slot_axis = jnp.arange(MAX_HAND_SIZE, dtype=jnp.int8)
    target_literal_masks = jnp.stack(
        tuple(
            _literal_identity_masks_for_observer(
                archive,
                request.target_boundary,
                jnp.asarray(player, dtype=jnp.int8),
            )
            for player in range(MAX_PLAYERS)
        )
    )

    def source_facts(source: jnp.ndarray):
        focus = archive.focus_card_id[source]
        safe_focus = jnp.clip(focus, 0, MAX_CARDS - 1)
        focus_domain = archive.card_identity_mask[safe_focus]
        focus_domain_is_singleton = _identity_domain_is_singleton(focus_domain)
        identity = _representative_identity(archive, safe_focus)
        color = identity // 5
        rank = identity % 5
        fireworks = archive.fireworks[source]
        prerequisite_count = jnp.maximum(rank - fireworks[color].astype(jnp.int16), 0)
        prerequisite_rank = fireworks[color].astype(jnp.int16) + prerequisite_axis
        prerequisite_needed = prerequisite_axis < prerequisite_count
        prerequisite_identity = color * 5 + prerequisite_rank
        in_hand = archive.card_zone[source] == int(CardZone.HAND)
        owner = archive.card_owner_seat[source]
        actor = archive.transition_actor[source]
        literal_masks = _literal_identity_masks_for_observer(archive, source, actor)
        prerequisite_bits = jnp.left_shift(
            jnp.uint32(1), prerequisite_identity.astype(jnp.uint32)
        )
        observable = (owner[None, :] != actor) | (
            literal_masks[None, :] == prerequisite_bits[:, None]
        )
        touched_before = jnp.any(
            archive.touched_card_mask & (transition_axis[:, None] < source),
            axis=0,
        )
        physical_matches = (
            prerequisite_needed[:, None]
            & touched_before[None, :]
            & in_hand[None, :]
            & observable
            & (archive.card_identity_mask[None, :] == prerequisite_bits[:, None])
            & (card_axis[None, :] != focus)
        )
        owner_literal_masks = jnp.stack(
            tuple(
                _literal_identity_masks_for_observer(
                    archive, source, jnp.asarray(player, dtype=jnp.int8)
                )
                for player in range(MAX_PLAYERS)
            )
        )
        safe_owner = jnp.clip(owner, 0, MAX_PLAYERS - 1)
        candidate_possible = (
            prerequisite_needed[:, None]
            & touched_before[None, :]
            & in_hand[None, :]
            & (owner[None, :] >= 0)
            & (
                owner_literal_masks[safe_owner, card_axis][None, :]
                & prerequisite_bits[:, None]
                != 0
            )
            & (card_axis[None, :] != focus)
        )
        owner_has_candidate = jnp.any(
            candidate_possible[:, None, :]
            & (owner[None, None, :] == player_axis[None, :, None]),
            axis=2,
        )
        owner_count = jnp.sum(owner_has_candidate, axis=1)
        prompt_owner = jnp.argmax(owner_has_candidate, axis=1).astype(jnp.int8)
        prompt_found = owner_count == 1

        finesse_owner = ((actor + 1) % archive.num_players).astype(jnp.int8)
        finesse_hand = archive.hand_card_ids[source, finesse_owner]
        safe_finesse_hand = jnp.clip(finesse_hand, 0, MAX_CARDS - 1)
        finesse_unclued = (finesse_hand >= 0) & ~touched_before[safe_finesse_hand]
        finesse_slot = jnp.max(jnp.where(finesse_unclued, slot_axis, -1))
        finesse_card = finesse_hand[jnp.clip(finesse_slot, 0, MAX_HAND_SIZE - 1)]
        safe_finesse_card = jnp.clip(finesse_card, 0, MAX_CARDS - 1)
        target = archive.transition_target_player[source]
        finesse_found = (
            prerequisite_needed
            & (prerequisite_axis == 0)
            & ~prompt_found
            & (finesse_owner != target)
            & (finesse_card >= 0)
            & (archive.card_identity_mask[safe_finesse_card] == prerequisite_bits)
        )
        found = prompt_found | finesse_found
        selected_owner = jnp.where(prompt_found, prompt_owner, finesse_owner)
        candidate_match = candidate_possible & (
            owner[None, :] == selected_owner[:, None]
        )
        candidate_sort_key = jnp.where(
            candidate_match,
            MAX_HAND_SIZE - 1 - archive.card_slot[source][None, :],
            MAX_HAND_SIZE + card_axis[None, :],
        )
        ordered_candidates = jnp.argsort(candidate_sort_key, axis=1)[
            :, :MAX_HAND_SIZE
        ].astype(jnp.int8)
        candidate_count = jnp.sum(candidate_match, axis=1).astype(jnp.int8)
        ordered_candidates = ordered_candidates.at[0, 0].set(
            jnp.where(finesse_found[0], finesse_card, ordered_candidates[0, 0])
        )
        candidate_count = candidate_count.at[0].set(
            jnp.where(finesse_found[0], 1, candidate_count[0])
        )
        selected_card = jnp.min(
            jnp.where(
                physical_matches & (owner[None, :] == selected_owner[:, None]),
                card_axis[None, :],
                MAX_CARDS,
            ),
            axis=1,
        )
        selected_card = jnp.where(finesse_found, finesse_card, selected_card)
        ready = prerequisite_count == 0
        waiting = (prerequisite_count > 0) & jnp.all(~prerequisite_needed | found)

        # Re-evaluate Good Touch at the source boundary. Physical focus identity
        # alone must not turn a clue rejected at action time into later Play
        # evidence, especially when the clue also newly touched an unsupported
        # side card.
        recipient = jnp.clip(
            archive.transition_target_player[source], 0, MAX_PLAYERS - 1
        )
        recipient_masks = _literal_identity_masks_for_observer(
            archive, source, recipient
        )
        clue_mask = _clue_identity_mask(
            jnp.clip(archive.transition_clue_value[source], 0, 4),
            archive.transition_clue_is_color[source],
        )
        post_clue_masks = recipient_masks & jnp.where(
            archive.touched_card_mask[source],
            clue_mask,
            jnp.bitwise_xor(clue_mask, jnp.uint32(_FULL_IDENTITY_MASK)),
        )
        identity_axis = jnp.arange(NUM_IDENTITIES, dtype=jnp.int16)
        identity_color = identity_axis // 5
        identity_rank = identity_axis % 5
        identity_bits = jnp.left_shift(jnp.uint32(1), identity_axis.astype(jnp.uint32))
        prior_ready_card = _historical_unambiguous_ready_play_cards(archive, source)
        receiver_observes_identity = (owner[None, :] != recipient) | (
            recipient_masks[None, :] == identity_bits[:, None]
        )
        supported_identity_available = jnp.any(
            prior_ready_card[None, :]
            & in_hand[None, :]
            & receiver_observes_identity
            & (archive.card_identity_mask[None, :] == identity_bits[:, None]),
            axis=1,
        )
        needed_lower_identity = (
            (identity_color[:, None] == identity_color[None, :])
            & (identity_rank[None, :] >= fireworks[identity_color][:, None])
            & (identity_rank[None, :] < identity_rank[:, None])
        )
        future_supported_identity = jnp.all(
            supported_identity_available[None, :] | ~needed_lower_identity,
            axis=1,
        )
        future_identity_mask = jnp.bitwise_or.reduce(
            jnp.where(future_supported_identity, identity_bits, jnp.uint32(0))
        )
        trash_identity_mask = jnp.bitwise_or.reduce(
            jnp.where(
                identity_rank < fireworks[identity_color],
                identity_bits,
                jnp.uint32(0),
            )
        )
        supported_side_mask = future_identity_mask | trash_identity_mask
        newly_touched = archive.touched_card_mask[source] & ~touched_before
        side_new = newly_touched & (card_axis != focus)
        side_supported = (post_clue_masks != 0) & (
            post_clue_masks & ~supported_side_mask == 0
        )
        good_touch = jnp.all(~side_new | side_supported)
        focus_post_clue_mask = post_clue_masks[safe_focus]
        ready_identity = fireworks[identity_color] == identity_rank
        observer_ready_mask = focus_post_clue_mask & jnp.bitwise_or.reduce(
            jnp.where(ready_identity, identity_bits, jnp.uint32(0))
        )
        observer_ready = (
            (observer_ready_mask != 0)
            & (observer_ready_mask == focus_post_clue_mask)
            & ~waiting
        )
        observer_ready_identity = jnp.argmax(
            (observer_ready_mask & identity_bits) != 0
        ).astype(jnp.int16)
        semantic_identity = jnp.where(observer_ready, observer_ready_identity, identity)
        semantic_identity_mask = jnp.where(
            observer_ready,
            observer_ready_mask,
            jnp.left_shift(jnp.uint32(1), identity.astype(jnp.uint32)),
        )
        semantic_prerequisite_count = jnp.where(
            observer_ready, jnp.int16(0), prerequisite_count
        )
        unambiguous_waiting = waiting & focus_domain_is_singleton
        established = (
            past_clue[source]
            & (focus >= 0)
            & (
                observer_ready
                | (ready & focus_domain_is_singleton)
                | unambiguous_waiting
            )
            & good_touch
        )

        target_fireworks = archive.fireworks[request.target_boundary, color]
        fulfilled = target_fireworks > prerequisite_rank
        candidate_slot_axis = jnp.arange(MAX_HAND_SIZE, dtype=jnp.int8)
        candidate_valid = candidate_slot_axis[None, :] < candidate_count[:, None]
        safe_ordered_candidates = jnp.clip(ordered_candidates, 0, MAX_CARDS - 1)
        candidate_in_hand = archive.card_zone[
            request.target_boundary, safe_ordered_candidates
        ] == int(CardZone.HAND)
        candidate_physical_identity = _representative_identity(
            archive, safe_ordered_candidates
        )
        history_before_target = transition_axis < request.target_boundary
        candidate_successful_play = jnp.any(
            history_before_target[None, None, :]
            & archive.play_successful[None, None, :]
            & (
                archive.transition_card_id[None, None, :]
                == ordered_candidates[:, :, None]
            ),
            axis=2,
        )
        # Prompt candidates remain in source-time left-to-right order. Only a
        # successful play known not to match the prerequisite advances the
        # current index; a misplay or removal makes the path unsupported below.
        successful_nonmatching = (
            candidate_valid
            & candidate_successful_play
            & (candidate_physical_identity != prerequisite_identity[:, None])
        )
        active_candidate_index = jnp.min(
            jnp.where(
                candidate_valid & ~successful_nonmatching,
                candidate_slot_axis[None, :],
                MAX_HAND_SIZE,
            ),
            axis=1,
        )
        safe_active_candidate_index = jnp.clip(
            active_candidate_index, 0, MAX_HAND_SIZE - 1
        )
        active_candidate_in_hand = jnp.take_along_axis(
            candidate_in_hand,
            safe_active_candidate_index[:, None],
            axis=1,
        )[:, 0] & (active_candidate_index < candidate_count)
        active_candidate = jnp.take_along_axis(
            ordered_candidates,
            safe_active_candidate_index[:, None],
            axis=1,
        )[:, 0]
        safe_active_candidate = jnp.clip(active_candidate, 0, MAX_CARDS - 1)
        current_candidate_owner = archive.card_owner_seat[
            request.target_boundary, safe_active_candidate
        ]
        safe_current_candidate_owner = jnp.clip(
            current_candidate_owner, 0, MAX_PLAYERS - 1
        )
        candidate_still_possible = (
            target_literal_masks[safe_current_candidate_owner, safe_active_candidate]
            & prerequisite_bits
            != 0
        )
        # Later literal evidence can retract a source-dependent Prompt meaning,
        # but it never mutates the source-boundary classification itself.
        active_candidate_in_hand &= candidate_still_possible
        prerequisite_supported = (
            ~prerequisite_needed | fulfilled | active_candidate_in_hand
        )
        focus_in_hand = archive.card_zone[request.target_boundary, safe_focus] == int(
            CardZone.HAND
        )
        supported = (
            established
            & focus_in_hand
            & (observer_ready | jnp.all(prerequisite_supported))
        )
        current_prerequisite = jnp.min(
            jnp.where(prerequisite_needed & ~fulfilled, prerequisite_axis, MAX_CARDS)
        )
        obligation_valid = supported & (current_prerequisite < MAX_CARDS)
        safe_current = jnp.clip(current_prerequisite, 0, MAX_CARDS - 1)
        obligation_kind = jnp.where(
            prompt_found[safe_current],
            int(ObligationKind.PROMPT),
            int(ObligationKind.FINESSE),
        )
        obligation_owner = selected_owner[safe_current]
        established_kind = jnp.where(
            prompt_found[0],
            int(ObligationKind.PROMPT),
            int(ObligationKind.FINESSE),
        )
        established_owner = selected_owner[0]
        return (
            supported,
            established,
            focus,
            semantic_identity,
            semantic_identity_mask,
            semantic_prerequisite_count,
            selected_card,
            prerequisite_identity,
            obligation_valid,
            obligation_kind,
            obligation_owner,
            established_kind,
            established_owner,
            ordered_candidates,
            candidate_count,
            active_candidate_index,
            current_prerequisite,
        )

    (
        source_valid,
        source_established,
        source_focus,
        source_identity,
        source_identity_mask,
        source_prerequisite_count,
        source_prerequisite_cards,
        source_prerequisite_identities,
        source_obligation_valid,
        source_obligation_kind,
        source_obligation_owner,
        source_established_kind,
        source_established_owner,
        source_ordered_candidates,
        source_candidate_count,
        source_active_candidate_index,
        source_current_prerequisite,
    ) = lax.map(source_facts, transition_axis)
    # Non-stacking is judged at each later source boundary. Keeping the
    # historical check separate from current support prevents a later loss of
    # the first connector from retroactively legalizing the second clue.
    raw_finesse = (
        source_established
        & (source_prerequisite_count > 0)
        & (source_established_kind == int(ObligationKind.FINESSE))
    )
    earlier_source = transition_axis[None, :] < transition_axis[:, None]
    first_connector = source_prerequisite_cards[:, 0]
    safe_first_connector = jnp.clip(first_connector, 0, MAX_CARDS - 1)
    connector_identity = _representative_identity(archive, safe_first_connector)
    connector_color = connector_identity // 5
    connector_rank = connector_identity % 5
    connector_still_in_hand = archive.card_zone[
        transition_axis[:, None], safe_first_connector[None, :]
    ] == int(CardZone.HAND)
    connector_not_fulfilled = (
        archive.fireworks[transition_axis[:, None], connector_color[None, :]]
        <= connector_rank[None, :]
    )
    same_finesse_owner = (
        source_established_owner[None, :] == source_established_owner[:, None]
    )
    prior_unresolved_finesse = jnp.any(
        earlier_source
        & raw_finesse[None, :]
        & same_finesse_owner
        & connector_still_in_hand
        & connector_not_fulfilled,
        axis=1,
    )
    accepted_source = ~(raw_finesse & prior_unresolved_finesse)
    source_valid &= accepted_source
    source_obligation_valid &= accepted_source
    source_indices = jnp.nonzero(source_valid, size=MAX_CONNECTIONS, fill_value=0)[0]
    source_count = jnp.sum(source_valid, dtype=jnp.int32)
    existing_count = jnp.sum(result.play_connections.valid, dtype=jnp.int32)
    connection_axis = jnp.arange(MAX_CONNECTIONS, dtype=jnp.int32)
    appended_axis = connection_axis - existing_count
    appended_valid = (appended_axis >= 0) & (appended_axis < source_count)
    safe_appended_axis = jnp.clip(appended_axis, 0, MAX_CONNECTIONS - 1)
    selected_source = source_indices[safe_appended_axis]
    selected_focus = source_focus[selected_source]
    selected_identity_mask = source_identity_mask[selected_source]
    selected_prerequisite_count = source_prerequisite_count[selected_source]
    selected_prerequisite_cards = source_prerequisite_cards[selected_source]
    selected_prerequisite_identities = source_prerequisite_identities[selected_source]
    selected_prerequisite_valid = (
        prerequisite_axis[None, :] < selected_prerequisite_count[:, None]
    )
    valid = result.play_connections.valid | appended_valid
    connections = result.play_connections.replace(
        valid=valid,
        source_transition_index=jnp.where(
            appended_valid,
            selected_source,
            result.play_connections.source_transition_index,
        ).astype(jnp.int16),
        available_from_boundary=jnp.where(
            appended_valid,
            selected_source + 1,
            result.play_connections.available_from_boundary,
        ).astype(jnp.int16),
        provenance_id=jnp.where(
            appended_valid,
            selected_source,
            result.play_connections.provenance_id,
        ).astype(jnp.int16),
        focus_card_id=jnp.where(
            appended_valid, selected_focus, result.play_connections.focus_card_id
        ).astype(jnp.int8),
        focus_identity_mask=jnp.where(
            appended_valid,
            selected_identity_mask,
            result.play_connections.focus_identity_mask,
        ),
        prerequisite_count=jnp.where(
            appended_valid,
            selected_prerequisite_count,
            result.play_connections.prerequisite_count,
        ).astype(jnp.int8),
        prerequisite_card_ids=jnp.where(
            appended_valid[:, None] & selected_prerequisite_valid,
            selected_prerequisite_cards,
            result.play_connections.prerequisite_card_ids,
        ).astype(jnp.int8),
        prerequisite_identity_masks=jnp.where(
            appended_valid[:, None] & selected_prerequisite_valid,
            jnp.left_shift(jnp.uint32(1), selected_prerequisite_identities),
            result.play_connections.prerequisite_identity_masks,
        ),
    )
    obligation_source_indices = jnp.nonzero(
        source_obligation_valid, size=MAX_CONNECTIONS, fill_value=0
    )[0]
    obligation_count = jnp.sum(source_obligation_valid, dtype=jnp.int32)
    obligation_axis = jnp.arange(result.obligations.valid.shape[0], dtype=jnp.int32)
    existing_obligation_count = jnp.sum(result.obligations.valid, dtype=jnp.int32)
    appended_obligation_axis = obligation_axis - existing_obligation_count
    appended_obligation_valid = (appended_obligation_axis >= 0) & (
        appended_obligation_axis < obligation_count
    )
    safe_appended_obligation_axis = jnp.clip(
        appended_obligation_axis, 0, MAX_CONNECTIONS - 1
    )
    selected_obligation_source = obligation_source_indices[
        safe_appended_obligation_axis
    ]
    selected_current_prerequisite = jnp.clip(
        source_current_prerequisite[selected_obligation_source],
        0,
        MAX_CARDS - 1,
    )
    selected_obligation_candidates = source_ordered_candidates[
        selected_obligation_source, selected_current_prerequisite
    ]
    selected_obligation_candidate_count = source_candidate_count[
        selected_obligation_source, selected_current_prerequisite
    ]
    selected_obligation_candidate_index = source_active_candidate_index[
        selected_obligation_source, selected_current_prerequisite
    ]
    selected_obligation_identity = source_prerequisite_identities[
        selected_obligation_source,
        selected_current_prerequisite,
    ]
    obligation_valid = result.obligations.valid | appended_obligation_valid
    obligations = result.obligations.replace(
        valid=obligation_valid,
        source_transition_index=jnp.where(
            appended_obligation_valid,
            selected_obligation_source,
            result.obligations.source_transition_index,
        ).astype(jnp.int16),
        available_from_boundary=jnp.where(
            appended_obligation_valid,
            selected_obligation_source + 1,
            result.obligations.available_from_boundary,
        ).astype(jnp.int16),
        provenance_id=jnp.where(
            appended_obligation_valid,
            selected_obligation_source,
            result.obligations.provenance_id,
        ).astype(jnp.int16),
        kind=jnp.where(
            appended_obligation_valid,
            source_obligation_kind[selected_obligation_source],
            result.obligations.kind,
        ).astype(jnp.uint8),
        owner_player=jnp.where(
            appended_obligation_valid,
            source_obligation_owner[selected_obligation_source],
            result.obligations.owner_player,
        ).astype(jnp.int8),
        focus_card_id=jnp.where(
            appended_obligation_valid,
            source_focus[selected_obligation_source],
            result.obligations.focus_card_id,
        ).astype(jnp.int8),
        focus_identity_mask=jnp.where(
            appended_obligation_valid,
            jnp.left_shift(jnp.uint32(1), source_identity[selected_obligation_source]),
            result.obligations.focus_identity_mask,
        ),
        candidate_count=jnp.where(
            appended_obligation_valid,
            selected_obligation_candidate_count,
            result.obligations.candidate_count,
        ).astype(jnp.int8),
        current_candidate_index=jnp.where(
            appended_obligation_valid,
            selected_obligation_candidate_index,
            result.obligations.current_candidate_index,
        ).astype(jnp.int8),
        candidate_card_ids=jnp.where(
            appended_obligation_valid[:, None]
            & (
                jnp.arange(MAX_HAND_SIZE)[None, :]
                < selected_obligation_candidate_count[:, None]
            ),
            selected_obligation_candidates,
            result.obligations.candidate_card_ids,
        ).astype(jnp.int8),
        candidate_identity_masks=jnp.where(
            appended_obligation_valid[:, None]
            & (
                jnp.arange(MAX_HAND_SIZE)[None, :]
                < selected_obligation_candidate_count[:, None]
            ),
            jnp.left_shift(jnp.uint32(1), selected_obligation_identity)[:, None],
            result.obligations.candidate_identity_masks,
        ),
    )
    total_connection_count = existing_count + source_count
    total_obligation_count = existing_obligation_count + obligation_count
    within_capacity = (
        result.capacity_diagnostics.within_proven_capacity
        & (total_connection_count <= connections.valid.shape[0])
        & (total_obligation_count <= obligations.valid.shape[0])
    )
    capacity = result.capacity_diagnostics.replace(
        within_proven_capacity=within_capacity,
        connection_count=total_connection_count.astype(jnp.int8),
        obligation_count=total_obligation_count.astype(jnp.int8),
    )
    current_hand = archive.hand_card_ids[
        request.target_boundary, request.perspective_player
    ]
    connection_focus = connections.focus_card_id
    focus_matches_slot = valid[:, None] & (
        connection_focus[:, None] == current_hand[None, :]
    )
    identity_axis = jnp.arange(NUM_IDENTITIES, dtype=jnp.int16)
    identity_bits = jnp.left_shift(jnp.uint32(1), identity_axis.astype(jnp.uint32))
    prerequisite_possible = (
        connections.prerequisite_identity_masks[:, :, None]
        & identity_bits[None, None, :]
    ) != 0
    identity_fulfilled = (
        archive.fireworks[
            request.target_boundary,
            identity_axis // 5,
        ]
        > identity_axis % 5
    )
    prerequisite_fulfilled = jnp.all(
        ~prerequisite_possible | identity_fulfilled[None, None, :],
        axis=2,
    )
    prerequisite_valid = (
        jnp.arange(MAX_CARDS)[None, :] < connections.prerequisite_count[:, None]
    )
    connection_ready = valid & jnp.all(
        ~prerequisite_valid | prerequisite_fulfilled, axis=1
    )
    ready_note = jnp.bitwise_or.reduce(
        jnp.where(
            focus_matches_slot & connection_ready[:, None],
            connections.focus_identity_mask[:, None],
            jnp.uint32(0),
        ),
        axis=0,
    )
    waiting_note = jnp.bitwise_or.reduce(
        jnp.where(
            focus_matches_slot & ~connection_ready[:, None],
            connections.focus_identity_mask[:, None],
            jnp.uint32(0),
        ),
        axis=0,
    )
    card_notes = result.card_notes.replace(
        play_identity_mask=result.card_notes.play_identity_mask
        | ready_note
        | waiting_note,
        ready_play_identity_mask=result.card_notes.ready_play_identity_mask
        | ready_note,
        waiting_play_identity_mask=result.card_notes.waiting_play_identity_mask
        | waiting_note,
        good_touch_identity_mask=result.card_notes.good_touch_identity_mask
        | ready_note
        | waiting_note,
    )
    return result.replace(
        play_connections=connections,
        obligations=obligations,
        card_notes=card_notes,
        capacity_diagnostics=capacity,
    )


@jit
def _project_obligation_responses(
    archive: ObserverReplayProjection,
    request: HSMEvaluationRequest,
    result: HSMResult,
) -> HSMResult:
    """Classify current Prompt and Finesse candidates without action priority."""

    obligation_axis = jnp.arange(result.obligations.valid.shape[0])
    current_index = jnp.clip(
        result.obligations.current_candidate_index, 0, MAX_HAND_SIZE - 1
    )
    candidate = result.obligations.candidate_card_ids[obligation_axis, current_index]
    current_hand = archive.hand_card_ids[
        request.target_boundary, request.perspective_player
    ]
    candidate_slot = jnp.argmax(current_hand[None, :] == candidate[:, None], axis=1)
    owned = (
        result.obligations.valid
        & (result.obligations.owner_player == request.perspective_player)
        & jnp.any(current_hand[None, :] == candidate[:, None], axis=1)
    )
    action_id = archive.hand_size.astype(jnp.int32) + candidate_slot
    safe_action_id = jnp.clip(action_id, 0, request.legal_action_mask.shape[0] - 1)
    legal = (
        result.action_classification.available
        & owned
        & request.legal_action_mask[safe_action_id]
    )
    prompt = legal & (result.obligations.kind == int(ObligationKind.PROMPT))
    finesse = legal & (result.obligations.kind == int(ObligationKind.FINESSE))
    prompt_follow = (
        jnp.zeros_like(request.legal_action_mask).at[safe_action_id].max(prompt)
    )
    finesse_follow = (
        jnp.zeros_like(request.legal_action_mask).at[safe_action_id].max(finesse)
    )
    rule_follow = result.action_classification.rule_follow_mask
    rule_follow = rule_follow.at[int(Classifier.PROMPT_RESPONSE)].set(prompt_follow)
    rule_follow = rule_follow.at[int(Classifier.FINESSE_RESPONSE)].set(finesse_follow)
    rule_violation = result.action_classification.rule_violation_mask
    classification = _resolve_action_rules(
        result.action_classification, rule_follow, rule_violation
    )
    candidate_mask = result.obligations.candidate_identity_masks[
        obligation_axis, current_index
    ]
    slot_matches = owned[:, None] & (current_hand[None, :] == candidate[:, None])
    prompt_note = jnp.bitwise_or.reduce(
        jnp.where(
            slot_matches
            & (result.obligations.kind[:, None] == int(ObligationKind.PROMPT)),
            candidate_mask[:, None],
            jnp.uint32(0),
        ),
        axis=0,
    )
    finesse_note = jnp.bitwise_or.reduce(
        jnp.where(
            slot_matches
            & (result.obligations.kind[:, None] == int(ObligationKind.FINESSE)),
            candidate_mask[:, None],
            jnp.uint32(0),
        ),
        axis=0,
    )
    card_notes = result.card_notes.replace(
        prompt_identity_mask=prompt_note,
        finesse_identity_mask=finesse_note,
    )
    return result.replace(
        action_classification=classification,
        card_notes=card_notes,
    )


@struct.dataclass
class ChronologicalKnowledgeCompilation:
    """Transient guarded program and its current observer projection.

    Attributes:
        program: Fixed-shape guarded temporal constraints for the request.
        solver_state: Query-resolved exact solver state shared by projections.
        hand_valid: Valid slots in the selected observer's current hand.
        hand_card_ids: Stable Card IDs occupying those hand slots.
        candidate_identity_masks: Literal actor knowledge for those cards.
    """

    program: GuardedTemporalConstraintProgram
    solver_state: SolverState
    hand_valid: jnp.ndarray
    hand_card_ids: jnp.ndarray
    candidate_identity_masks: jnp.ndarray


def _clue_identity_mask(clue_value: jnp.ndarray, is_color: jnp.ndarray) -> jnp.ndarray:
    """Return all Physical Card Identities named by one literal clue."""

    identities = jnp.arange(NUM_IDENTITIES, dtype=jnp.int8)
    attributes = jnp.where(is_color, identities // 5, identities % 5)
    matching_bits = jnp.left_shift(
        jnp.asarray(1, dtype=jnp.uint32), identities.astype(jnp.uint32)
    )
    return jnp.bitwise_or.reduce(
        jnp.where(attributes == clue_value, matching_bits, jnp.uint32(0))
    )


def _knowledge_frame_id(
    boundary: jnp.ndarray,
    observer_player: jnp.ndarray,
    num_players: jnp.ndarray,
    kind: KnowledgeFrameKind,
) -> jnp.ndarray:
    """Encode one dense Knowledge Frame row ID."""

    return (
        boundary.astype(jnp.int32) * num_players.astype(jnp.int32)
        + observer_player.astype(jnp.int32)
    ) * _FRAME_KIND_COUNT + int(kind)


def _grounded_domains(
    archive: ObserverReplayProjection,
    evidence_boundary: jnp.ndarray,
    card_ids: jnp.ndarray,
) -> jnp.ndarray:
    """Return physical domains already pruned by Observer-Legal Evidence."""

    del evidence_boundary
    return archive.card_identity_mask[card_ids]


@jit
def _apply_evidence_grounding(
    archive: ObserverReplayProjection,
    request: HSMEvaluationRequest,
    result: HSMResult,
) -> HSMResult:
    """Narrow latent semantic identities without changing historical knowledge.

    Candidate Identity Masks and Trash notes describe what the historical
    observer could know and therefore remain frozen at the target boundary.
    Possibility-bearing semantic fields instead describe surviving latent
    explanations, so Grounded Repairs admitted by the evidence boundary narrow
    them consistently across notes, connections, and obligations.
    """

    card_domains = _grounded_domains(
        archive,
        request.evidence_boundary,
        jnp.arange(MAX_CARDS, dtype=jnp.int8),
    )
    note_cards = jnp.clip(result.card_notes.stable_card_id, 0, MAX_CARDS - 1)
    note_domains = card_domains[note_cards]
    note_domains = jnp.where(result.card_notes.valid, note_domains, jnp.uint32(0))
    notes = result.card_notes.replace(
        play_identity_mask=result.card_notes.play_identity_mask & note_domains,
        ready_play_identity_mask=(
            result.card_notes.ready_play_identity_mask & note_domains
        ),
        waiting_play_identity_mask=(
            result.card_notes.waiting_play_identity_mask & note_domains
        ),
        five_save_identity_mask=(
            result.card_notes.five_save_identity_mask & note_domains
        ),
        two_save_identity_mask=result.card_notes.two_save_identity_mask & note_domains,
        critical_save_identity_mask=(
            result.card_notes.critical_save_identity_mask & note_domains
        ),
        prompt_identity_mask=result.card_notes.prompt_identity_mask & note_domains,
        finesse_identity_mask=result.card_notes.finesse_identity_mask & note_domains,
        good_touch_identity_mask=(
            result.card_notes.good_touch_identity_mask & note_domains
        ),
    )

    focus_cards = jnp.clip(result.play_connections.focus_card_id, 0, MAX_CARDS - 1)
    focus_domains = card_domains[focus_cards]
    prerequisite_cards = jnp.clip(
        result.play_connections.prerequisite_card_ids, 0, MAX_CARDS - 1
    )
    prerequisite_domains = card_domains[prerequisite_cards]
    connections = result.play_connections.replace(
        focus_identity_mask=(
            result.play_connections.focus_identity_mask & focus_domains
        ),
        prerequisite_identity_masks=(
            result.play_connections.prerequisite_identity_masks & prerequisite_domains
        ),
    )

    obligation_focus_cards = jnp.clip(
        result.obligations.focus_card_id, 0, MAX_CARDS - 1
    )
    obligation_focus_domains = card_domains[obligation_focus_cards]
    candidate_cards = jnp.clip(result.obligations.candidate_card_ids, 0, MAX_CARDS - 1)
    candidate_domains = card_domains[candidate_cards]
    obligations = result.obligations.replace(
        focus_identity_mask=(
            result.obligations.focus_identity_mask & obligation_focus_domains
        ),
        candidate_identity_masks=(
            result.obligations.candidate_identity_masks & candidate_domains
        ),
    )
    return result.replace(
        card_notes=notes,
        play_connections=connections,
        obligations=obligations,
    )


def _compile_knowledge_frames(
    program: GuardedTemporalConstraintProgram,
    archive: ObserverReplayProjection,
    request: HSMEvaluationRequest,
) -> KnowledgeFrameTable:
    """Enumerate every Knowledge Frame through the target boundary."""

    capacity = _SHARED_MANIFEST.compiler.table_rows[ProgramTable.KNOWLEDGE_FRAMES]
    axis = jnp.arange(capacity, dtype=jnp.int32)
    count = (
        (request.target_boundary.astype(jnp.int32) + 1)
        * archive.num_players.astype(jnp.int32)
        * _FRAME_KIND_COUNT
    )
    valid = axis < count
    kind = axis % _FRAME_KIND_COUNT
    observer = (axis // _FRAME_KIND_COUNT) % archive.num_players
    boundary = axis // (archive.num_players.astype(jnp.int32) * _FRAME_KIND_COUNT)
    return program.knowledge_frames.replace(
        count=count,
        valid=valid,
        kind=jnp.where(valid, kind, 0).astype(jnp.uint8),
        boundary=jnp.where(valid, boundary, 0).astype(jnp.int16),
        observer_player=jnp.where(valid, observer, 0).astype(jnp.int8),
    )


def _compile_copy_cardinalities(
    program: GuardedTemporalConstraintProgram,
    projection: ObserverReplayProjection,
    request: HSMEvaluationRequest,
) -> CardinalityTable:
    """Emit evidence-bounded standard-deck copy constraints."""

    capacity = _SHARED_MANIFEST.compiler.table_rows[ProgramTable.CARDINALITIES]
    axis = jnp.arange(capacity, dtype=jnp.int32)
    count = (request.target_boundary.astype(jnp.int32) + 1) * NUM_IDENTITIES
    valid = axis < count
    boundary = axis // NUM_IDENTITIES
    identity = axis % NUM_IDENTITIES
    evidence_card = (projection.card_birth_boundary >= 0) & (
        projection.card_birth_boundary <= request.evidence_boundary
    )
    card_count = jnp.broadcast_to(
        jnp.sum(evidence_card, dtype=jnp.int32), boundary.shape
    )
    member_card_ids = jnp.nonzero(
        evidence_card,
        size=MAX_CARDS,
        fill_value=0,
    )[0]
    member_ids = jnp.broadcast_to(
        member_card_ids,
        (capacity, MAX_CARDS),
    )
    member_ids = jnp.where(
        jnp.arange(MAX_CARDS, dtype=jnp.int32)[None, :] < card_count[:, None],
        member_ids,
        jnp.asarray(-1, dtype=jnp.int32),
    )
    frame_id = _knowledge_frame_id(
        boundary,
        jnp.asarray(0, dtype=jnp.int32),
        projection.num_players,
        KnowledgeFrameKind.ONTIC,
    )
    return program.cardinalities.replace(
        count=count,
        valid=valid,
        frame_id=jnp.where(valid, frame_id, -1),
        member_count=jnp.where(valid, card_count, 0),
        member_card_ids=jnp.where(valid[:, None], member_ids, -1),
        minimum_count=jnp.zeros((capacity,), dtype=jnp.uint8),
        maximum_count=jnp.where(valid, _COPY_COUNTS[identity], 0).astype(jnp.uint8),
        identity_mask=jnp.where(
            valid,
            jnp.left_shift(
                jnp.asarray(1, dtype=jnp.uint32), identity.astype(jnp.uint32)
            ),
            jnp.uint32(0),
        ),
    )


def _compile_guarded_program(
    archive: ObserverReplayProjection,
    request: HSMEvaluationRequest,
) -> GuardedTemporalConstraintProgram:
    """Compile temporal Knowledge Frames and identity constraints."""

    program = empty_constraint_program(_SHARED_MANIFEST)
    frames = _compile_knowledge_frames(program, archive, request)
    frame_capacity = frames.valid.shape[0]

    restriction_capacity = _SHARED_MANIFEST.compiler.table_rows[
        ProgramTable.IDENTITY_RESTRICTIONS
    ]
    # Epistemic frames contain only cards born by their historical boundary.
    # Ontic frames also contain evidence-visible future births so they can
    # constrain physical feasibility without receiving historical semantics.
    opportunity_count = frame_capacity * MAX_CARDS
    opportunity_axis = jnp.arange(opportunity_count, dtype=jnp.int32)
    opportunity_frame = opportunity_axis // MAX_CARDS
    opportunity_card = opportunity_axis % MAX_CARDS
    opportunity_boundary = frames.boundary[opportunity_frame]
    born = archive.card_birth_boundary[opportunity_card]
    physical_frame = frames.kind[opportunity_frame] == int(KnowledgeFrameKind.ONTIC)
    latest_relevant_boundary = jnp.where(
        physical_frame,
        request.evidence_boundary,
        opportunity_boundary,
    )
    opportunity_valid = (
        frames.valid[opportunity_frame]
        & (born >= 0)
        & (born <= latest_relevant_boundary)
    )
    restriction_count = jnp.sum(opportunity_valid, dtype=jnp.int32)
    selected = jnp.nonzero(
        opportunity_valid,
        size=restriction_capacity,
        fill_value=0,
    )[0]
    selected_frames = opportunity_frame[selected]
    selected_cards = opportunity_card[selected]
    selected_boundaries = frames.boundary[selected_frames]
    selected_observers = frames.observer_player[selected_frames]
    selected_kinds = frames.kind[selected_frames]
    restriction_axis = jnp.arange(restriction_capacity, dtype=jnp.int32)
    restriction_valid = restriction_axis < restriction_count

    literal_domains = jnp.full(
        (restriction_capacity,), _FULL_IDENTITY_MASK, dtype=jnp.uint32
    )

    def apply_literal_clue(index: jnp.ndarray, current: jnp.ndarray) -> jnp.ndarray:
        kind = archive.transition_action_kind[index]
        is_clue = (kind == int(ActionKind.REVEAL_COLOR)) | (
            kind == int(ActionKind.REVEAL_RANK)
        )
        was_in_hand = (
            archive.card_zone[index, selected_cards] == int(CardZone.HAND)
        ) & (archive.card_owner_seat[index, selected_cards] == selected_observers)
        applies = (
            (index < selected_boundaries)
            & is_clue
            & (archive.transition_target_player[index] == selected_observers)
            & was_in_hand
            & restriction_valid
        )
        positive = _clue_identity_mask(
            archive.transition_clue_value[index],
            archive.transition_clue_is_color[index],
        )
        negative = jnp.bitwise_xor(
            positive, jnp.asarray(_FULL_IDENTITY_MASK, dtype=jnp.uint32)
        )
        touched = archive.touched_card_mask[index, selected_cards]
        return jnp.where(
            applies,
            current & jnp.where(touched, positive, negative),
            current,
        )

    literal_domains = lax.fori_loop(
        0, MAX_TRANSITIONS, apply_literal_clue, literal_domains
    )
    zones = archive.card_zone[selected_boundaries, selected_cards]
    owners = archive.card_owner_seat[selected_boundaries, selected_cards]
    hidden_from_observer = (zones == int(CardZone.HAND)) & (
        owners == selected_observers
    )
    physical_masks = archive.card_identity_mask[selected_cards]
    observer_domains = jnp.where(hidden_from_observer, literal_domains, physical_masks)
    ontic_domains = _grounded_domains(
        archive, request.evidence_boundary, selected_cards
    )
    allowed_domains = jnp.where(
        selected_kinds == int(KnowledgeFrameKind.ONTIC),
        ontic_domains & observer_domains,
        observer_domains,
    )
    restrictions = program.identity_restrictions.replace(
        count=restriction_count,
        valid=restriction_valid,
        frame_id=jnp.where(restriction_valid, selected_frames, -1),
        card_id=jnp.where(restriction_valid, selected_cards, -1),
        allowed_identity_mask=jnp.where(
            restriction_valid, allowed_domains, jnp.uint32(0)
        ),
    )

    decision_capacity = _SHARED_MANIFEST.compiler.table_rows[ProgramTable.DECISIONS]
    decision_axis = jnp.arange(decision_capacity, dtype=jnp.int32)
    born_by_evidence = (archive.card_birth_boundary >= 0) & (
        archive.card_birth_boundary <= request.evidence_boundary
    )
    identity_decision_count = jnp.sum(born_by_evidence, dtype=jnp.int32)
    hand_size = archive.hand_size.astype(jnp.int32)
    action_axis = jnp.arange(request.legal_action_mask.shape[0], dtype=jnp.int32)
    clue_start = 2 * hand_size
    clue_end = request.noop_action_id.astype(jnp.int32)
    owns_decision = (
        archive.current_player[request.target_boundary] == request.perspective_player
    ) & ~archive.terminal[request.target_boundary]
    candidate_action_valid = (
        (action_axis >= clue_start)
        & (action_axis < clue_end)
        & request.legal_action_mask
        & owns_decision
    )
    candidate_action_count = jnp.sum(candidate_action_valid, dtype=jnp.int32)
    candidate_actions = jnp.nonzero(
        candidate_action_valid,
        size=request.legal_action_mask.shape[0],
        fill_value=0,
    )[0]
    decision_count = identity_decision_count + candidate_action_count
    decision_valid = decision_axis < decision_count
    decision_cards = jnp.clip(decision_axis, 0, MAX_CARDS - 1)
    decision_domains = _grounded_domains(
        archive, request.evidence_boundary, decision_cards
    )
    decisions = program.decisions.replace(
        count=decision_count,
        valid=decision_valid,
        kind=jnp.where(
            decision_axis < identity_decision_count,
            int(DecisionKind.IDENTITY),
            jnp.where(decision_valid, int(DecisionKind.BRANCH), 0),
        ).astype(jnp.uint8),
        domain_size=jnp.where(
            decision_axis < identity_decision_count,
            NUM_IDENTITIES,
            jnp.where(decision_valid, 2, 0),
        ).astype(jnp.uint8),
        domain_mask=jnp.where(
            decision_axis < identity_decision_count,
            decision_domains,
            jnp.where(decision_valid, jnp.uint32(3), jnp.uint32(0)),
        ),
    )

    guard_capacity = _SHARED_MANIFEST.compiler.table_rows[ProgramTable.GUARDS]
    guard_axis = jnp.arange(guard_capacity, dtype=jnp.int32)
    guard_valid = guard_axis < candidate_action_count
    guards = program.guards.replace(
        count=candidate_action_count,
        valid=guard_valid,
        decision_id=jnp.where(guard_valid, identity_decision_count + guard_axis, -1),
        allowed_value_mask=jnp.where(guard_valid, jnp.uint32(2), jnp.uint32(0)),
    )

    # Canonical clue actions group colors, then ranks, in relative-recipient
    # order. Each legal clue gets an independent guard over one recipient frame.
    candidate_opportunity_count = request.legal_action_mask.shape[0] * MAX_HAND_SIZE
    candidate_opportunity_axis = jnp.arange(
        candidate_opportunity_count, dtype=jnp.int32
    )
    candidate_index = candidate_opportunity_axis // MAX_HAND_SIZE
    candidate_slot = candidate_opportunity_axis % MAX_HAND_SIZE
    packed_action = candidate_actions[candidate_index]
    color_span = 5 * (archive.num_players.astype(jnp.int32) - 1)
    color_action = packed_action < clue_start + color_span
    clue_local = jnp.where(
        color_action,
        packed_action - clue_start,
        packed_action - clue_start - color_span,
    )
    recipient_offset = clue_local // 5 + 1
    candidate_recipient = (
        request.perspective_player.astype(jnp.int32) + recipient_offset
    ) % archive.num_players.astype(jnp.int32)
    candidate_clue_value = clue_local % 5
    candidate_card = archive.hand_card_ids[
        request.target_boundary,
        candidate_recipient,
        candidate_slot,
    ]
    candidate_opportunity_valid = (
        (candidate_index < candidate_action_count)
        & (candidate_slot < hand_size)
        & (candidate_card >= 0)
    )
    candidate_restriction_count = jnp.sum(candidate_opportunity_valid, dtype=jnp.int32)
    packed_candidates = jnp.nonzero(
        candidate_opportunity_valid,
        size=candidate_opportunity_count,
        fill_value=0,
    )[0]
    packed_candidate_index = candidate_index[packed_candidates]
    packed_candidate_card = candidate_card[packed_candidates]
    packed_candidate_recipient = candidate_recipient[packed_candidates]
    packed_candidate_value = candidate_clue_value[packed_candidates]
    packed_candidate_is_color = color_action[packed_candidates]
    candidate_identity = _representative_identity(archive, packed_candidate_card)
    candidate_attribute = jnp.where(
        packed_candidate_is_color,
        candidate_identity // 5,
        candidate_identity % 5,
    )
    candidate_positive = jnp.where(
        packed_candidate_is_color,
        jnp.left_shift(
            jnp.uint32(31),
            (5 * packed_candidate_value).astype(jnp.uint32),
        ),
        jnp.left_shift(
            jnp.uint32(_RANK_ZERO_IDENTITY_MASK),
            packed_candidate_value.astype(jnp.uint32),
        ),
    )
    candidate_negative = jnp.bitwise_xor(
        candidate_positive, jnp.uint32(_FULL_IDENTITY_MASK)
    )
    candidate_domains = jnp.where(
        candidate_attribute == packed_candidate_value,
        candidate_positive,
        candidate_negative,
    )
    candidate_frame = _knowledge_frame_id(
        request.target_boundary,
        packed_candidate_recipient,
        archive.num_players,
        KnowledgeFrameKind.COUNTERFACTUAL_POST_CLUE,
    )
    append_axis = jnp.arange(candidate_opportunity_count, dtype=jnp.int32)
    append_valid = append_axis < candidate_restriction_count
    append_rows = restriction_count + append_axis
    restrictions = restrictions.replace(
        count=restriction_count + candidate_restriction_count,
        valid=restrictions.valid.at[append_rows].set(append_valid, mode="drop"),
        frame_id=restrictions.frame_id.at[append_rows].set(
            jnp.where(append_valid, candidate_frame, -1), mode="drop"
        ),
        card_id=restrictions.card_id.at[append_rows].set(
            jnp.where(append_valid, packed_candidate_card, -1), mode="drop"
        ),
        guard_id=restrictions.guard_id.at[append_rows].set(
            jnp.where(append_valid, packed_candidate_index, -1), mode="drop"
        ),
        allowed_identity_mask=restrictions.allowed_identity_mask.at[append_rows].set(
            jnp.where(append_valid, candidate_domains, jnp.uint32(0)), mode="drop"
        ),
    )

    cardinalities = _compile_copy_cardinalities(program, archive, request)
    return program.replace(
        decisions=decisions,
        guards=guards,
        knowledge_frames=frames,
        identity_restrictions=restrictions,
        cardinalities=cardinalities,
    )


def compile_chronological_knowledge(
    projection: ObserverReplayProjection,
    request: HSMEvaluationRequest,
) -> ChronologicalKnowledgeCompilation:
    """Compile the selected archive prefix into its observer-facing projection.

    This compiler milestone projects physical hand structure and literal clue
    knowledge. Convention interpretation and exact solving populate the
    remaining result axes in later phases.

    Args:
        projection: Privacy-safe replay view for the evaluation coordinate.
        request: Target/evidence boundaries and selected observer perspective.

    Returns:
        The transient guarded program and current observer projection.
    """

    archive = projection
    hand_card_ids = archive.hand_card_ids[
        request.target_boundary, request.perspective_player
    ]
    hand_valid = hand_card_ids >= 0
    program = _compile_guarded_program(archive, request)
    current_frame_id = _knowledge_frame_id(
        request.target_boundary,
        request.perspective_player,
        archive.num_players,
        KnowledgeFrameKind.CURRENT_ACTOR,
    )
    solver_state = initialize_solver_state(program)
    solver_state = lax.cond(
        program.knowledge_queries.count > 0,
        lambda state: solve_knowledge_queries(program, state),
        lambda state: state,
        solver_state,
    )
    solution = solve_knowledge_frame(program, current_frame_id, solver_state)
    safe_hand_card_ids = jnp.maximum(hand_card_ids, 0)
    candidate_masks = solution.identity_domains[safe_hand_card_ids]
    candidate_masks = jnp.where(
        hand_valid, candidate_masks, jnp.asarray(0, dtype=jnp.uint32)
    )
    return ChronologicalKnowledgeCompilation(
        program=program,
        solver_state=solver_state,
        hand_valid=hand_valid,
        hand_card_ids=hand_card_ids,
        candidate_identity_masks=candidate_masks,
    )


def _truncate_program_table(table, capacity: int):
    """Return canonical empty storage with a smaller static leading capacity."""

    updates = {"count": jnp.asarray(0, dtype=jnp.int32)}
    for field in fields(table):
        value = getattr(table, field.name)
        if field.name == "count" or not hasattr(value, "ndim") or value.ndim == 0:
            continue
        updates[field.name] = value[:capacity]
    return table.replace(**updates)


def _empty_aggregate_program(
    request: HSMEvaluationRequest,
) -> GuardedTemporalConstraintProgram:
    """Build the compact exact program used only for final result reducers."""

    program = empty_constraint_program(_SHARED_MANIFEST)
    frames = _truncate_program_table(program.knowledge_frames, 1).replace(
        count=jnp.asarray(1, dtype=jnp.int32),
        valid=jnp.ones((1,), dtype=jnp.bool_),
        kind=jnp.full((1,), int(KnowledgeFrameKind.CURRENT_ACTOR), dtype=jnp.uint8),
        boundary=request.target_boundary.reshape((1,)),
        observer_player=request.perspective_player.reshape((1,)),
    )
    return program.replace(
        decisions=_truncate_program_table(program.decisions, MAX_TRANSITIONS),
        guards=_truncate_program_table(program.guards, 1),
        knowledge_frames=frames,
        identity_restrictions=_truncate_program_table(
            program.identity_restrictions, _AGGREGATE_RESTRICTION_CAPACITY
        ),
        knowledge_queries=_truncate_program_table(program.knowledge_queries, 1),
        cardinalities=_truncate_program_table(program.cardinalities, 1),
        focused_interpretations=_truncate_program_table(
            program.focused_interpretations, 1
        ),
        play_connections=_truncate_program_table(program.play_connections, 1),
        play_prerequisites=_truncate_program_table(program.play_prerequisites, 1),
        witnesses=_truncate_program_table(program.witnesses, 1),
        obligations=_truncate_program_table(program.obligations, 1),
        progress=_truncate_program_table(program.progress, 1),
        action_licenses=_truncate_program_table(
            program.action_licenses, program.action_licenses.valid.size
        ),
        sources=_truncate_program_table(program.sources, program.sources.valid.size),
        evidence_availability=_truncate_program_table(program.evidence_availability, 1),
        provenance=_truncate_program_table(program.provenance, 1),
        output_contributions=_truncate_program_table(
            program.output_contributions,
            program.output_contributions.valid.size,
        ),
    )


def _aggregate_projected_action_semantics(
    program: GuardedTemporalConstraintProgram,
    archive: ObserverReplayProjection,
    request: HSMEvaluationRequest,
    result: HSMResult,
    *,
    materialize_diagnoses: bool,
) -> HSMFullDiagnosticComputation | HSMResult:
    """Run projected action meaning through the shared exact reducers.

    The chronological compiler has already solved physical and counterfactual
    frames. This compact program contains only the semantic contributions for
    the selected replay coordinate, so final reduction cannot enumerate
    hypothetical clue combinations a second time.
    """

    represented_decision_count = program.decisions.count
    represented_query_count = program.knowledge_queries.count
    program = _empty_aggregate_program(request)
    classification = result.action_classification
    transition_axis = jnp.arange(MAX_TRANSITIONS, dtype=jnp.int32)
    past_clue = (transition_axis < request.target_boundary) & (
        (archive.transition_action_kind == int(ActionKind.REVEAL_COLOR))
        | (archive.transition_action_kind == int(ActionKind.REVEAL_RANK))
    )
    referenced_source_transition = jnp.zeros((MAX_TRANSITIONS,), dtype=jnp.bool_)
    safe_connection_transitions = jnp.clip(
        result.play_connections.source_transition_index,
        0,
        MAX_TRANSITIONS - 1,
    )
    referenced_source_transition = referenced_source_transition.at[
        safe_connection_transitions
    ].max(
        result.play_connections.valid
        & (result.play_connections.source_transition_index >= 0),
        mode="drop",
    )
    safe_obligation_transitions = jnp.clip(
        result.obligations.source_transition_index,
        0,
        MAX_TRANSITIONS - 1,
    )
    referenced_source_transition = referenced_source_transition.at[
        safe_obligation_transitions
    ].max(
        result.obligations.valid & (result.obligations.source_transition_index >= 0),
        mode="drop",
    )
    semantic_source = past_clue & referenced_source_transition
    source_capacity = program.sources.valid.size
    source_count = jnp.sum(semantic_source, dtype=jnp.int32)
    source_transition_indices = jnp.nonzero(
        semantic_source,
        size=source_capacity,
        fill_value=0,
    )[0]
    source_axis = jnp.arange(source_capacity, dtype=jnp.int32)
    source_valid = source_axis < source_count
    source_by_transition = (
        jnp.full((MAX_TRANSITIONS,), -1, dtype=jnp.int32)
        .at[jnp.where(source_valid, source_transition_indices, MAX_TRANSITIONS)]
        .set(
            source_axis,
            mode="drop",
        )
    )
    initial_decision_count = program.decisions.count
    trust_decision_ids = initial_decision_count + source_axis
    decisions = program.decisions.replace(
        count=initial_decision_count + source_count,
        valid=program.decisions.valid.at[trust_decision_ids].set(
            source_valid, mode="drop"
        ),
        kind=program.decisions.kind.at[trust_decision_ids].set(
            jnp.where(source_valid, int(DecisionKind.SOURCE_TRUST), 0), mode="drop"
        ),
        domain_size=program.decisions.domain_size.at[trust_decision_ids].set(
            jnp.where(source_valid, 2, 0), mode="drop"
        ),
        domain_mask=program.decisions.domain_mask.at[trust_decision_ids].set(
            jnp.where(source_valid, jnp.uint32(3), jnp.uint32(0)), mode="drop"
        ),
        source_id=program.decisions.source_id.at[trust_decision_ids].set(
            jnp.where(source_valid, source_axis, -1), mode="drop"
        ),
    )
    sources = program.sources.replace(
        count=source_count,
        valid=source_valid,
        literal=jnp.zeros_like(program.sources.literal),
        source_transition_index=jnp.where(
            source_valid, source_transition_indices, 0
        ).astype(jnp.int16),
        available_from_boundary=jnp.where(
            source_valid, source_transition_indices + 1, 0
        ).astype(jnp.int16),
        trust_decision_id=jnp.where(source_valid, trust_decision_ids, -1),
    )
    contribution_shape = NUM_CLASSIFIERS * MAX_ACTIONS
    asserted = jnp.concatenate(
        (
            classification.rule_follow_mask.reshape(-1),
            classification.rule_violation_mask.reshape(-1),
        )
    )
    license_capacity = program.action_licenses.valid.shape[0]
    license_count = jnp.sum(asserted, dtype=jnp.int32)
    selected = jnp.nonzero(asserted, size=license_capacity, fill_value=0)[0]
    selected_local = selected % contribution_shape
    license_axis = jnp.arange(license_capacity, dtype=jnp.int32)
    license_valid = license_axis < license_count
    licenses = program.action_licenses.replace(
        count=license_count,
        valid=license_valid,
        positive=license_valid,
        action_id=jnp.where(license_valid, selected_local % MAX_ACTIONS, -1),
        classifier_id=jnp.where(license_valid, selected_local // MAX_ACTIONS, -1),
        kind=jnp.where(
            license_valid,
            jnp.where(
                selected < contribution_shape,
                int(LicenseKind.FOLLOW),
                int(LicenseKind.VIOLATION),
            ),
            0,
        ).astype(jnp.uint8),
    )

    note_masks = jnp.stack(
        (
            result.card_notes.play_identity_mask,
            result.card_notes.ready_play_identity_mask,
            result.card_notes.waiting_play_identity_mask,
            result.card_notes.five_save_identity_mask,
            result.card_notes.two_save_identity_mask,
            result.card_notes.critical_save_identity_mask,
            result.card_notes.prompt_identity_mask,
            result.card_notes.finesse_identity_mask,
            result.card_notes.good_touch_identity_mask,
        )
    )
    note_fields, note_slots = jnp.indices(note_masks.shape, dtype=jnp.int32)
    note_output_valid = result.card_notes.valid[None, :] & (note_masks != 0)

    connection_rows, prerequisite_rows = jnp.indices(
        result.play_connections.prerequisite_identity_masks.shape,
        dtype=jnp.int32,
    )
    connection_focus_valid = result.play_connections.valid & (
        result.play_connections.focus_identity_mask != 0
    )
    prerequisite_output_valid = (
        result.play_connections.valid[:, None]
        & (prerequisite_rows < result.play_connections.prerequisite_count[:, None])
        & (result.play_connections.prerequisite_identity_masks != 0)
    )

    obligation_rows, candidate_rows = jnp.indices(
        result.obligations.candidate_identity_masks.shape,
        dtype=jnp.int32,
    )
    obligation_focus_valid = result.obligations.valid & (
        result.obligations.focus_identity_mask != 0
    )
    candidate_output_valid = (
        result.obligations.valid[:, None]
        & (candidate_rows < result.obligations.candidate_count[:, None])
        & (result.obligations.candidate_identity_masks != 0)
    )

    focused_actions, focused_fields = jnp.indices(
        classification.focused_meaning_mask.shape,
        dtype=jnp.int32,
    )
    evidence_actions, evidence_fields = jnp.indices(
        classification.semantic_evidence_mask.shape,
        dtype=jnp.int32,
    )
    output_valid_opportunities = jnp.concatenate(
        (
            note_output_valid.reshape(-1),
            connection_focus_valid,
            prerequisite_output_valid.reshape(-1),
            obligation_focus_valid,
            candidate_output_valid.reshape(-1),
            classification.focused_meaning_mask.reshape(-1),
            classification.semantic_evidence_mask.reshape(-1),
        )
    )
    output_kind_opportunities = jnp.concatenate(
        (
            jnp.full(note_masks.size, int(OutputKind.CARD_NOTE), dtype=jnp.uint8),
            jnp.full(
                result.play_connections.focus_identity_mask.size,
                int(OutputKind.PLAY_CONNECTION),
                dtype=jnp.uint8,
            ),
            jnp.full(
                result.play_connections.prerequisite_identity_masks.size,
                int(OutputKind.PLAY_CONNECTION),
                dtype=jnp.uint8,
            ),
            jnp.full(
                result.obligations.focus_identity_mask.size,
                int(OutputKind.OBLIGATION),
                dtype=jnp.uint8,
            ),
            jnp.full(
                result.obligations.candidate_identity_masks.size,
                int(OutputKind.OBLIGATION),
                dtype=jnp.uint8,
            ),
            jnp.full(
                classification.focused_meaning_mask.size,
                int(OutputKind.FOCUSED_MEANING),
                dtype=jnp.uint8,
            ),
            jnp.full(
                classification.semantic_evidence_mask.size,
                int(OutputKind.SEMANTIC_EVIDENCE),
                dtype=jnp.uint8,
            ),
        )
    )
    output_target_opportunities = jnp.concatenate(
        (
            note_slots.reshape(-1),
            jnp.arange(result.play_connections.valid.size, dtype=jnp.int32),
            connection_rows.reshape(-1),
            jnp.arange(result.obligations.valid.size, dtype=jnp.int32),
            obligation_rows.reshape(-1),
            focused_actions.reshape(-1),
            evidence_actions.reshape(-1),
        )
    )
    output_auxiliary_opportunities = jnp.concatenate(
        (
            note_fields.reshape(-1),
            jnp.zeros(result.play_connections.valid.size, dtype=jnp.int32),
            (prerequisite_rows + 1).reshape(-1),
            jnp.zeros(result.obligations.valid.size, dtype=jnp.int32),
            (candidate_rows + 1).reshape(-1),
            focused_fields.reshape(-1),
            evidence_fields.reshape(-1),
        )
    )
    output_mask_opportunities = jnp.concatenate(
        (
            note_masks.reshape(-1),
            result.play_connections.focus_identity_mask,
            result.play_connections.prerequisite_identity_masks.reshape(-1),
            result.obligations.focus_identity_mask,
            result.obligations.candidate_identity_masks.reshape(-1),
            jnp.zeros(classification.focused_meaning_mask.size, dtype=jnp.uint32),
            jnp.zeros(classification.semantic_evidence_mask.size, dtype=jnp.uint32),
        )
    ).astype(jnp.uint32)
    safe_connection_sources = jnp.clip(
        result.play_connections.source_transition_index,
        0,
        MAX_TRANSITIONS - 1,
    )
    connection_source_ids = jnp.where(
        result.play_connections.source_transition_index >= 0,
        source_by_transition[safe_connection_sources],
        -1,
    )
    safe_obligation_sources = jnp.clip(
        result.obligations.source_transition_index,
        0,
        MAX_TRANSITIONS - 1,
    )
    obligation_source_ids = jnp.where(
        result.obligations.source_transition_index >= 0,
        source_by_transition[safe_obligation_sources],
        -1,
    )
    prerequisite_axis = jnp.arange(
        result.play_connections.prerequisite_identity_masks.shape[1],
        dtype=jnp.int32,
    )
    focus_claim_valid = result.play_connections.valid & (connection_source_ids >= 0)
    prerequisite_claim_valid = focus_claim_valid[:, None] & (
        prerequisite_axis[None, :] < result.play_connections.prerequisite_count[:, None]
    )
    claim_valid = jnp.concatenate(
        (focus_claim_valid, prerequisite_claim_valid.reshape(-1))
    )
    claim_card_ids = jnp.concatenate(
        (
            result.play_connections.focus_card_id,
            result.play_connections.prerequisite_card_ids.reshape(-1),
        )
    ).astype(jnp.int32)
    claim_identity_masks = jnp.concatenate(
        (
            result.play_connections.focus_identity_mask,
            result.play_connections.prerequisite_identity_masks.reshape(-1),
        )
    ).astype(jnp.uint32)
    claim_source_ids = jnp.concatenate(
        (
            connection_source_ids,
            jnp.broadcast_to(
                connection_source_ids[:, None],
                result.play_connections.prerequisite_identity_masks.shape,
            ).reshape(-1),
        )
    )
    safe_claim_cards = jnp.clip(claim_card_ids, 0, MAX_CARDS - 1)
    referenced_cards = (
        jnp.zeros((MAX_CARDS,), dtype=jnp.bool_)
        .at[safe_claim_cards]
        .max(claim_valid, mode="drop")
    )
    base_card_count = jnp.sum(referenced_cards, dtype=jnp.int32)
    base_card_ids = jnp.nonzero(referenced_cards, size=MAX_CARDS, fill_value=0)[0]
    base_card_valid = jnp.arange(MAX_CARDS, dtype=jnp.int32) < base_card_count
    restriction_opportunity_valid = jnp.concatenate((base_card_valid, claim_valid))
    restriction_card_opportunities = jnp.concatenate((base_card_ids, claim_card_ids))
    restriction_source_opportunities = jnp.concatenate(
        (jnp.full((MAX_CARDS,), -1, dtype=jnp.int32), claim_source_ids)
    )
    restriction_mask_opportunities = jnp.concatenate(
        (
            jnp.full((MAX_CARDS,), _FULL_IDENTITY_MASK, dtype=jnp.uint32),
            claim_identity_masks,
        )
    )
    restriction_capacity = program.identity_restrictions.valid.size
    restriction_count = jnp.sum(restriction_opportunity_valid, dtype=jnp.int32)
    packed_restrictions = jnp.nonzero(
        restriction_opportunity_valid,
        size=restriction_capacity,
        fill_value=0,
    )[0]
    restriction_axis = jnp.arange(restriction_capacity, dtype=jnp.int32)
    restriction_valid = restriction_axis < restriction_count
    restrictions = program.identity_restrictions.replace(
        count=restriction_count,
        valid=restriction_valid,
        frame_id=jnp.where(restriction_valid, 0, -1),
        card_id=jnp.where(
            restriction_valid,
            restriction_card_opportunities[packed_restrictions],
            -1,
        ),
        source_id=jnp.where(
            restriction_valid,
            restriction_source_opportunities[packed_restrictions],
            -1,
        ),
        allowed_identity_mask=jnp.where(
            restriction_valid,
            restriction_mask_opportunities[packed_restrictions],
            jnp.uint32(0),
        ),
    )
    selected_license_classifier = jnp.where(
        license_valid, selected_local // MAX_ACTIONS, -1
    )
    selected_license_action = jnp.where(license_valid, selected_local % MAX_ACTIONS, -1)
    selected_play_slot = selected_license_action - archive.hand_size.astype(jnp.int32)
    selected_is_play = (selected_play_slot >= 0) & (
        selected_play_slot < archive.hand_size.astype(jnp.int32)
    )
    selected_action_card = archive.hand_card_ids[
        request.target_boundary,
        request.perspective_player,
        jnp.clip(selected_play_slot, 0, MAX_HAND_SIZE - 1),
    ]
    connection_support = (
        selected_is_play[:, None]
        & result.play_connections.valid[None, :]
        & (connection_source_ids[None, :] >= 0)
        & (
            result.play_connections.focus_card_id[None, :]
            == selected_action_card[:, None]
        )
    )
    candidate_axis_for_support = jnp.arange(MAX_HAND_SIZE, dtype=jnp.int32)
    obligation_candidate_valid = (
        candidate_axis_for_support[None, :]
        < result.obligations.candidate_count[:, None]
    )
    obligation_support = (
        selected_is_play[:, None]
        & result.obligations.valid[None, :]
        & (obligation_source_ids[None, :] >= 0)
        & jnp.any(
            obligation_candidate_valid[None, :, :]
            & (
                result.obligations.candidate_card_ids[None, :, :]
                == selected_action_card[:, None, None]
            ),
            axis=2,
        )
    )
    prompt_support = obligation_support & (
        result.obligations.kind[None, :] == int(ObligationKind.PROMPT)
    )
    finesse_support = obligation_support & (
        result.obligations.kind[None, :] == int(ObligationKind.FINESSE)
    )
    response_support = jnp.where(
        selected_license_classifier[:, None] == int(Classifier.PLAY_RESPONSE),
        connection_support,
        jnp.where(
            selected_license_classifier[:, None] == int(Classifier.PROMPT_RESPONSE),
            prompt_support,
            jnp.where(
                selected_license_classifier[:, None]
                == int(Classifier.FINESSE_RESPONSE),
                finesse_support,
                False,
            ),
        ),
    )
    response_source_ids = jnp.where(
        selected_license_classifier[:, None] == int(Classifier.PLAY_RESPONSE),
        connection_source_ids[None, :],
        obligation_source_ids[None, :],
    )
    response_support_count = jnp.sum(response_support, axis=1, dtype=jnp.int32)
    response_source_id = jnp.min(
        jnp.where(response_support, response_source_ids, source_capacity), axis=1
    )
    source_dependent_response = (
        (selected_license_classifier == int(Classifier.PLAY_RESPONSE))
        | (selected_license_classifier == int(Classifier.PROMPT_RESPONSE))
        | (selected_license_classifier == int(Classifier.FINESSE_RESPONSE))
    )
    licenses = licenses.replace(
        source_id=jnp.where(
            license_valid & source_dependent_response & (response_support_count == 1),
            response_source_id,
            -1,
        )
    )

    output_source_opportunities = jnp.concatenate(
        (
            jnp.full(note_masks.size, -1, dtype=jnp.int32),
            connection_source_ids,
            jnp.broadcast_to(
                connection_source_ids[:, None],
                result.play_connections.prerequisite_identity_masks.shape,
            ).reshape(-1),
            obligation_source_ids,
            jnp.broadcast_to(
                obligation_source_ids[:, None],
                result.obligations.candidate_identity_masks.shape,
            ).reshape(-1),
            jnp.full(classification.focused_meaning_mask.size, -1, dtype=jnp.int32),
            jnp.full(classification.semantic_evidence_mask.size, -1, dtype=jnp.int32),
        )
    )
    output_capacity = program.output_contributions.valid.size
    output_count = jnp.sum(output_valid_opportunities, dtype=jnp.int32)
    packed_output_ids = jnp.nonzero(
        output_valid_opportunities,
        size=output_capacity,
        fill_value=0,
    )[0]
    output_axis = jnp.arange(output_capacity, dtype=jnp.int32)
    output_valid = output_axis < output_count
    outputs = program.output_contributions.replace(
        count=output_count,
        valid=output_valid,
        positive=output_valid,
        kind=jnp.where(
            output_valid, output_kind_opportunities[packed_output_ids], 0
        ).astype(jnp.uint8),
        target_index=jnp.where(
            output_valid, output_target_opportunities[packed_output_ids], -1
        ),
        auxiliary_index=jnp.where(
            output_valid, output_auxiliary_opportunities[packed_output_ids], -1
        ),
        identity_mask=jnp.where(
            output_valid, output_mask_opportunities[packed_output_ids], jnp.uint32(0)
        ).astype(jnp.uint32),
        source_id=jnp.where(
            output_valid, output_source_opportunities[packed_output_ids], -1
        ),
    )
    exact_program = program.replace(
        decisions=decisions,
        action_licenses=licenses,
        sources=sources,
        identity_restrictions=restrictions,
        output_contributions=outputs,
    )
    if materialize_diagnoses:
        exact = solve_exact_program(
            exact_program,
            frame_id=jnp.asarray(0, dtype=jnp.int32),
        )
    else:
        exact = solve_exact_selected_program(
            exact_program,
            frame_id=jnp.asarray(0, dtype=jnp.int32),
        )
    exact_output_kind = outputs.kind
    exact_output_target = jnp.maximum(outputs.target_index, 0)
    exact_output_auxiliary = jnp.maximum(outputs.auxiliary_index, 0)

    def project_signature(
        rule_follow_mask,
        rule_violation_mask,
        final_follow_mask,
        final_violation_mask,
        signature_output_active,
        signature_output_identity_mask,
    ):
        """Project one compiler-declared signature into public semantic rows."""

        signature_output_active = signature_output_active & output_valid
        projected_classification = classification.replace(
            rule_follow_mask=rule_follow_mask,
            rule_violation_mask=rule_violation_mask,
            final_follow_mask=final_follow_mask,
            final_violation_mask=final_violation_mask,
        )
        note_output = signature_output_active & (
            exact_output_kind == int(OutputKind.CARD_NOTE)
        )
        projected_note_masks = (
            jnp.zeros_like(note_masks)
            .at[
                jnp.where(
                    note_output,
                    exact_output_auxiliary,
                    note_masks.shape[0],
                ),
                jnp.where(
                    note_output,
                    exact_output_target,
                    note_masks.shape[1],
                ),
            ]
            .set(signature_output_identity_mask, mode="drop")
            .astype(jnp.uint32)
        )
        notes = result.card_notes.replace(
            play_identity_mask=projected_note_masks[0],
            ready_play_identity_mask=projected_note_masks[1],
            waiting_play_identity_mask=projected_note_masks[2],
            five_save_identity_mask=projected_note_masks[3],
            two_save_identity_mask=projected_note_masks[4],
            critical_save_identity_mask=projected_note_masks[5],
            prompt_identity_mask=projected_note_masks[6],
            finesse_identity_mask=projected_note_masks[7],
            good_touch_identity_mask=projected_note_masks[8],
        )
        connection_output = signature_output_active & (
            exact_output_kind == int(OutputKind.PLAY_CONNECTION)
        )
        projected_connection_masks = (
            jnp.zeros(
                (
                    result.play_connections.valid.size,
                    result.play_connections.prerequisite_identity_masks.shape[1] + 1,
                ),
                dtype=jnp.uint32,
            )
            .at[
                jnp.where(
                    connection_output,
                    exact_output_target,
                    result.play_connections.valid.size,
                ),
                jnp.where(
                    connection_output,
                    exact_output_auxiliary,
                    result.play_connections.prerequisite_identity_masks.shape[1] + 1,
                ),
            ]
            .set(signature_output_identity_mask, mode="drop")
        )
        connections = result.play_connections.replace(
            valid=result.play_connections.valid
            & (projected_connection_masks[:, 0] != 0),
            focus_identity_mask=projected_connection_masks[:, 0],
            prerequisite_identity_masks=projected_connection_masks[:, 1:],
        )
        obligation_output = signature_output_active & (
            exact_output_kind == int(OutputKind.OBLIGATION)
        )
        projected_obligation_masks = (
            jnp.zeros(
                (
                    result.obligations.valid.size,
                    result.obligations.candidate_identity_masks.shape[1] + 1,
                ),
                dtype=jnp.uint32,
            )
            .at[
                jnp.where(
                    obligation_output,
                    exact_output_target,
                    result.obligations.valid.size,
                ),
                jnp.where(
                    obligation_output,
                    exact_output_auxiliary,
                    result.obligations.candidate_identity_masks.shape[1] + 1,
                ),
            ]
            .set(signature_output_identity_mask, mode="drop")
        )
        obligations = result.obligations.replace(
            valid=result.obligations.valid & (projected_obligation_masks[:, 0] != 0),
            focus_identity_mask=projected_obligation_masks[:, 0],
            candidate_identity_masks=projected_obligation_masks[:, 1:],
        )
        focused_meanings = (
            jnp.zeros_like(classification.focused_meaning_mask)
            .at[exact_output_target, exact_output_auxiliary]
            .max(
                signature_output_active
                & (exact_output_kind == int(OutputKind.FOCUSED_MEANING)),
                mode="drop",
            )
        )
        semantic_evidence = (
            jnp.zeros_like(classification.semantic_evidence_mask)
            .at[exact_output_target, exact_output_auxiliary]
            .max(
                signature_output_active
                & (exact_output_kind == int(OutputKind.SEMANTIC_EVIDENCE)),
                mode="drop",
            )
        )
        return (
            notes,
            connections,
            obligations,
            projected_classification.replace(
                focused_meaning_mask=focused_meanings,
                semantic_evidence_mask=semantic_evidence,
            ),
        )

    notes, connections, obligations, exact_classification = project_signature(
        exact.rule_follow_mask,
        exact.rule_violation_mask,
        exact.final_follow_mask,
        exact.final_violation_mask,
        exact.output_active,
        exact.output_identity_mask,
    )
    relaxed_sources = result.relaxed_sources.replace(
        count=jnp.sum(exact.relaxed_source_valid, dtype=jnp.int16),
        valid=exact.relaxed_source_valid,
        source_transition_index=exact.relaxed_source_transition_index,
    )
    solver_diagnostics = result.solver_diagnostics.replace(
        retained_interpretation_count=exact.retained_interpretation_count,
        decision_count=represented_decision_count + source_count,
        propagation_count=exact.propagation_count,
        exact_knowledge_query_count=represented_query_count,
        minimum_relaxed_source_count=exact.minimum_relaxed_source_count,
    )
    exact_capacity_proven = (
        (initial_decision_count + source_count <= decisions.valid.size)
        & (license_count <= license_capacity)
        & (output_count <= output_capacity)
        & (restriction_count <= restriction_capacity)
    )
    capacity_diagnostics = result.capacity_diagnostics.replace(
        within_proven_capacity=(
            result.capacity_diagnostics.within_proven_capacity & exact_capacity_proven
        )
    )
    projected_result = result.replace(
        exact_status=exact.exact_status,
        card_notes=notes,
        play_connections=connections,
        obligations=obligations,
        action_classification=exact_classification,
        relaxed_sources=relaxed_sources,
        solver_diagnostics=solver_diagnostics,
        capacity_diagnostics=capacity_diagnostics,
    )
    if not materialize_diagnoses:
        return projected_result

    (
        diagnosis_notes,
        diagnosis_connections,
        diagnosis_obligations,
        (diagnosis_classification),
    ) = jax.vmap(project_signature)(
        exact.diagnoses.rule_follow_mask,
        exact.diagnoses.rule_violation_mask,
        exact.diagnoses.final_follow_mask,
        exact.diagnoses.final_violation_mask,
        exact.diagnoses.output_active,
        exact.diagnoses.output_identity_mask,
    )
    (
        consensus_notes,
        consensus_connections,
        consensus_obligations,
        (consensus_classification),
    ) = project_signature(
        exact.consensus_rule_follow_mask,
        exact.consensus_rule_violation_mask,
        exact.consensus_final_follow_mask,
        exact.consensus_final_violation_mask,
        exact.consensus_output_active,
        exact.consensus_output_identity_mask,
    )
    diagnosis_valid = exact.diagnoses.valid
    diagnosis_padding = empty_hsm_result(
        generation_id=result.generation_id,
        request=request,
        exact_status=exact.exact_status,
    )

    def mask_diagnosis_tree(tree, padding):
        return jax.tree_util.tree_map(
            lambda value, empty: jnp.where(
                diagnosis_valid.reshape(
                    (diagnosis_valid.size,) + (1,) * (value.ndim - 1)
                ),
                value,
                jnp.broadcast_to(empty, value.shape),
            ),
            tree,
            padding,
        )

    diagnosis_notes = mask_diagnosis_tree(
        diagnosis_notes,
        diagnosis_padding.card_notes,
    )
    diagnosis_connections = mask_diagnosis_tree(
        diagnosis_connections,
        diagnosis_padding.play_connections,
    )
    diagnosis_obligations = mask_diagnosis_tree(
        diagnosis_obligations,
        diagnosis_padding.obligations,
    )
    diagnosis_classification = mask_diagnosis_tree(
        diagnosis_classification,
        diagnosis_padding.action_classification,
    )
    relaxed_axis = jnp.arange(MAX_TRANSITIONS, dtype=jnp.int16)
    diagnosis_relaxed_sources = RelaxedSources(
        count=jnp.sum(
            exact.diagnoses.relaxed_source_valid,
            axis=1,
            dtype=jnp.int16,
        ),
        valid=exact.diagnoses.relaxed_source_valid,
        source_transition_index=jnp.where(
            exact.diagnoses.relaxed_source_valid,
            relaxed_axis[None, :],
            jnp.asarray(-1, dtype=jnp.int16),
        ),
    )
    if exact.diagnoses.output_active.shape[1] != MAX_DIAGNOSTIC_OUTPUTS:
        raise ValueError(
            "compact semantic output axis violates the public diagnosis schema"
        )
    diagnoses = HSMDiagnoses(
        count=exact.diagnoses.count,
        valid=diagnosis_valid,
        semantic_output_active=exact.diagnoses.output_active,
        semantic_output_identity_mask=exact.diagnoses.output_identity_mask,
        guard_clause_count=exact.diagnoses.guard_clause_count,
        guard_clause_valid=exact.diagnoses.guard_clause_valid,
        guard_decision_domain=exact.diagnoses.guard_decision_domain,
        guard_identity_domain=exact.diagnoses.guard_identity_domain,
        relaxed_sources=diagnosis_relaxed_sources,
        card_notes=diagnosis_notes,
        play_connections=diagnosis_connections,
        obligations=diagnosis_obligations,
        action_classification=diagnosis_classification,
    )
    consensus = HSMConsensusProjection(
        card_notes=consensus_notes,
        play_connections=consensus_connections,
        obligations=consensus_obligations,
        action_classification=consensus_classification,
    )
    return HSMFullDiagnosticComputation(
        result=projected_result,
        diagnoses=diagnoses,
        consensus=consensus,
        capacity_exceeded=exact.diagnoses.capacity_exceeded,
    )


def _project_compiled_knowledge(
    projection: ObserverReplayProjection,
    request: HSMEvaluationRequest,
    compilation: ChronologicalKnowledgeCompilation,
    *,
    materialize_diagnoses: bool,
) -> HSMFullDiagnosticComputation | HSMResult:
    """Project compiled knowledge through one statically selected executable.

    Args:
        projection: Privacy-safe replay view for the evaluation coordinate.
        request: Target/evidence boundaries and selected observer perspective.
        compilation: Transient program and observer-facing hand projection.
        materialize_diagnoses: Whether to compile full diagnostic storage.

    Returns:
        Full computation or diagnosis-free aggregate selected at trace time.
    """

    archive = projection
    result = empty_hsm_result(
        generation_id=archive.generation_id,
        request=request,
        exact_status=ExactStatus.EXACT_TRUSTED,
    )
    card_notes = result.card_notes.replace(
        valid=compilation.hand_valid,
        stable_card_id=jnp.where(
            compilation.hand_valid,
            compilation.hand_card_ids,
            jnp.asarray(-1, dtype=jnp.int8),
        ),
        candidate_identity_mask=compilation.candidate_identity_masks,
    )
    card_notes = _project_historical_card_notes(archive, request, card_notes)
    classification = result.action_classification.replace(
        available=(
            archive.current_player[request.target_boundary]
            == request.perspective_player
        )
        & ~archive.terminal[request.target_boundary]
    )
    card_count = jnp.sum(
        (archive.card_birth_boundary >= 0)
        & (archive.card_birth_boundary <= request.target_boundary),
        dtype=jnp.int16,
    )
    capacity = result.capacity_diagnostics.replace(
        transition_count=request.target_boundary,
        card_count=card_count.astype(jnp.int8),
    )
    result = result.replace(
        card_notes=card_notes,
        action_classification=classification,
        capacity_diagnostics=capacity,
    )
    result = _project_candidate_clues(archive, request, result, compilation.program)
    result = _project_historical_connections(archive, request, result)
    result = _project_play_responses(archive, request, result)
    result = _project_obligation_responses(archive, request, result)
    result = _project_discards(
        archive,
        request,
        result,
        compilation.program,
        compilation.solver_state,
    )
    result = _apply_evidence_grounding(archive, request, result)
    return _aggregate_projected_action_semantics(
        compilation.program,
        archive,
        request,
        result,
        materialize_diagnoses=materialize_diagnoses,
    )


def project_compiled_full_diagnostic(
    projection: ObserverReplayProjection,
    request: HSMEvaluationRequest,
    compilation: ChronologicalKnowledgeCompilation,
) -> HSMFullDiagnosticComputation:
    """Project every correlated full-diagnostic row and universal consensus."""

    computation = _project_compiled_knowledge(
        projection,
        request,
        compilation,
        materialize_diagnoses=True,
    )
    assert isinstance(computation, HSMFullDiagnosticComputation)
    return computation


def project_compiled_knowledge(
    projection: ObserverReplayProjection,
    request: HSMEvaluationRequest,
    compilation: ChronologicalKnowledgeCompilation,
) -> HSMResult:
    """Project only the aggregate result used by selected-action consumers."""

    result = _project_compiled_knowledge(
        projection,
        request,
        compilation,
        materialize_diagnoses=False,
    )
    assert isinstance(result, HSMResult)
    return result


def validate_chronological_compilation(
    compilation: ChronologicalKnowledgeCompilation,
) -> None:
    """Validate every emitted row against the shared reviewed manifest.

    Args:
        compilation: Transient program and observer-facing hand projection.

    Raises:
        ValueError: If any row violates the reviewed structural manifest.
    """

    validate_constraint_program(compilation.program, _SHARED_MANIFEST)
    validate_query_dependencies(compilation.program)
    NUM_CLASSIFIERS,
