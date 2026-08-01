"""Chronological observer-relative knowledge compilation for the HSM."""

from __future__ import annotations

from collections.abc import Callable
from functools import partial
from typing import Any

from flax import struct
import jax
import jax.numpy as jnp
from jax import jit, lax

from .archive import CardZone, ObserverReplayProjection
from .focused_clues import select_focus_slot
from .contract import (
    MAX_ACTIONS,
    MAX_BOUNDARIES,
    MAX_CARDS,
    MAX_CONNECTIONS,
    MAX_DIAGNOSTIC_OUTPUTS,
    MAX_HAND_SIZE,
    MAX_HSM_PROFILE_DECISIONS,
    MAX_PLAYERS,
    MAX_TRANSITIONS,
    NUM_CLASSIFIERS,
    NUM_IDENTITIES,
    STANDARD_IDENTITY_COPY_COUNTS,
    ActionClassification,
    ActionKind,
    CardNotes,
    Classifier,
    ConventionApplications,
    EvidenceFlag,
    FocusedMeaning,
    HSMApplicationMeaning,
    HSMApplicationRule,
    HSMApplicationSubjectKind,
    HSMEvaluationRequest,
    HSMFullDiagnosticComputation,
    ModeledSelfBeliefs,
    HSMPhysicalGuard,
    HSMDiagnoses,
    HSMConsensusProjection,
    HSMResult,
    MistakenActions,
    ObligationKind,
    Obligations,
    SolverDiagnostics,
    empty_hsm_result,
)
from .manifests import CapacityManifest, CorrectnessCapacities, ProgramTable
from .program import (
    ActionLicenseTable,
    CardinalityTable,
    DecisionKind,
    GuardedTemporalConstraintProgram,
    KnowledgeFrameTable,
    KnowledgeFrameKind,
    LicenseKind,
    OutputContributionTable,
    OutputKind,
    ProgressState,
    WitnessKind,
    compiled_program_invariant_defect as _program_invariant_defect,
    empty_constraint_program,
    validate_constraint_program,
)
from .solver import (
    KnowledgeWorkCounts,
    MultiRootExactSummary,
    SchedulerDiagnostics,
    SolverState,
    add_knowledge_work_counts,
    empty_knowledge_work_counts,
    initialize_solver_state,
    solve_knowledge_frame,
    solve_knowledge_queries,
    solve_exact_multi_root,
    solve_exact_catalogue_program,
    solve_exact_program,
    solve_exact_selected_program,
    validate_query_dependencies,
)

_FULL_IDENTITY_MASK = (1 << NUM_IDENTITIES) - 1
_RANK_ZERO_IDENTITY_MASK = sum(1 << identity for identity in range(0, 25, 5))
_FRAME_KIND_COUNT = len(KnowledgeFrameKind)
_COPY_COUNTS = jnp.asarray(STANDARD_IDENTITY_COPY_COUNTS, dtype=jnp.uint8)
_LICENSE_CONTRIBUTION_COUNT = MAX_HAND_SIZE + 2


def _pad_profile_decision_axis(
    values: jnp.ndarray,
    *,
    fill_value: int | bool = 0,
) -> jnp.ndarray:
    """Pad a manifest-sized Decision axis to the profiler's fixed capacity."""

    retained = min(values.shape[0], MAX_HSM_PROFILE_DECISIONS)
    padded = jnp.full(
        (MAX_HSM_PROFILE_DECISIONS,) + values.shape[1:],
        fill_value,
        dtype=values.dtype,
    )
    return padded.at[:retained].set(values[:retained])


def _map_valid_prefix(
    valid: jnp.ndarray,
    empty_value: Any,
    map_row: Callable[[jnp.ndarray], Any],
) -> Any:
    """Map only a runtime-valid prefix into fixed-capacity output storage.

    Compiler-owned root tables use a contiguous valid prefix. Keeping the
    capacity axis in the returned PyTree preserves one executable across Replay
    Boundaries, while the dynamic loop bound prevents padded rows from
    performing semantic or exact-knowledge work.

    Args:
        valid: One-dimensional contiguous-prefix validity mask.
        empty_value: Canonical padding value for one output row.
        map_row: Pure JAX function producing one row from its scalar index.

    Returns:
        ``empty_value`` batched to the capacity of ``valid``, with its active
        prefix replaced by the mapped rows.
    """

    capacity = valid.shape[0]
    output = jax.tree.map(
        lambda value: jnp.broadcast_to(value, (capacity,) + value.shape),
        empty_value,
    )

    def store_row(row: jnp.ndarray, current: Any) -> Any:
        mapped = map_row(row)
        return jax.tree.map(
            lambda values, value: values.at[row].set(value),
            current,
            mapped,
        )

    return lax.fori_loop(
        0,
        jnp.sum(valid, dtype=jnp.int32),
        store_row,
        output,
    )


def _map_active_rows(
    active: jnp.ndarray,
    empty_value: Any,
    map_row: Callable[[jnp.ndarray], Any],
) -> Any:
    """Map runtime-active sparse rows into fixed-capacity output storage."""

    capacity = active.shape[0]
    active_rows = jnp.nonzero(active, size=capacity, fill_value=0)[0]
    output = jax.tree.map(
        lambda value: jnp.broadcast_to(value, (capacity,) + value.shape),
        empty_value,
    )

    def store_active_row(index: jnp.ndarray, current: Any) -> Any:
        row = active_rows[index]
        mapped = map_row(row)
        return jax.tree.map(
            lambda values, value: values.at[row].set(value),
            current,
            mapped,
        )

    return lax.fori_loop(
        0,
        jnp.sum(active, dtype=jnp.int32),
        store_active_row,
        output,
    )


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
    """Return clue literals, skipping the dense path when none can apply."""

    transition_axis = jnp.arange(MAX_TRANSITIONS, dtype=jnp.int16)
    clue_to_observer = (
        (transition_axis < boundary)
        & (
            (archive.transition_action_kind == int(ActionKind.REVEAL_COLOR))
            | (archive.transition_action_kind == int(ActionKind.REVEAL_RANK))
        )
        & (archive.transition_target_player == observer)
    )
    return lax.cond(
        jnp.any(clue_to_observer),
        lambda _: _literal_identity_masks_for_observer_impl(
            archive,
            boundary,
            observer,
        ),
        lambda _: jnp.full(
            (MAX_CARDS,),
            _FULL_IDENTITY_MASK,
            dtype=jnp.uint32,
        ),
        operand=None,
    )


@jit
def _literal_identity_masks_for_observer_impl(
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
def _historical_unambiguous_ready_play_source_transition(
    archive: ObserverReplayProjection,
    boundary: jnp.ndarray,
    disabled_source_transitions: jnp.ndarray,
) -> jnp.ndarray:
    """Return ready-Play sources, skipping dense work without active clues."""

    transition_axis = jnp.arange(MAX_TRANSITIONS, dtype=jnp.int16)
    active_clue = (
        (transition_axis < boundary)
        & (
            (archive.transition_action_kind == int(ActionKind.REVEAL_COLOR))
            | (archive.transition_action_kind == int(ActionKind.REVEAL_RANK))
        )
        & ~disabled_source_transitions
    )
    return lax.cond(
        jnp.any(active_clue),
        lambda _: _historical_unambiguous_ready_play_source_transition_impl(
            archive,
            boundary,
            disabled_source_transitions,
        ),
        lambda _: jnp.full((MAX_CARDS,), -1, dtype=jnp.int16),
        operand=None,
    )


@jit
def _historical_unambiguous_ready_play_source_transition_impl(
    archive: ObserverReplayProjection,
    boundary: jnp.ndarray,
    disabled_source_transitions: jnp.ndarray,
) -> jnp.ndarray:
    """Return one active ready-Play source transition for every Stable Card."""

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
        past_clue
        & ~disabled_source_transitions
        & unambiguously_ready
        & ~(five_save | two_save | critical_save)
    )
    card_axis = jnp.arange(MAX_CARDS, dtype=jnp.int8)
    matching_source = supported[:, None] & (
        archive.focus_card_id[:, None] == card_axis[None, :]
    )
    source = jnp.min(
        jnp.where(
            matching_source,
            transition_axis[:, None],
            jnp.asarray(MAX_TRANSITIONS, dtype=jnp.int16),
        ),
        axis=0,
    )
    return jnp.where(source < MAX_TRANSITIONS, source, jnp.int16(-1))


@jit
def _historical_unambiguous_ready_play_cards(
    archive: ObserverReplayProjection,
    boundary: jnp.ndarray,
    disabled_source_transitions: jnp.ndarray,
) -> jnp.ndarray:
    """Return cards whose earlier focus was ready Play without a Save peer."""

    return (
        _historical_unambiguous_ready_play_source_transition(
            archive,
            boundary,
            disabled_source_transitions,
        )
        >= 0
    )


@jit
def _project_historical_card_notes(
    archive: ObserverReplayProjection,
    request: HSMEvaluationRequest,
    card_notes: CardNotes,
    disabled_source_transitions: jnp.ndarray,
    semantic_actor: jnp.ndarray,
) -> CardNotes:
    """Replay accepted focused meanings onto the observer's current hand."""

    transition_axis = jnp.arange(MAX_TRANSITIONS, dtype=jnp.int16)
    past = transition_axis < request.target_boundary
    clue = (
        past
        & ~disabled_source_transitions
        & (
            (archive.transition_action_kind == int(ActionKind.REVEAL_COLOR))
            | (archive.transition_action_kind == int(ActionKind.REVEAL_RANK))
        )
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
        & (archive.transition_target_player[:, None] == semantic_actor)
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
        semantic_actor,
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


@partial(jit, static_argnames=("include_history",))
def _project_candidate_clues(
    archive: ObserverReplayProjection,
    request: HSMEvaluationRequest,
    result: HSMResult,
    program: GuardedTemporalConstraintProgram,
    roots: CompiledSemanticRootIndex,
    disabled_source_transitions: jnp.ndarray,
    historical_obligations: Obligations,
    *,
    include_history: bool = True,
) -> HSMResult:
    """Classify physically legal focused clues at the selected boundary.

    Args:
        include_history: Whether historical touches and ready-Play sources may
            contribute to current clue meaning. Boundary 0 passes `False` so
            those unreachable operations are not staged.
    """

    action_axis = jnp.arange(request.legal_action_mask.shape[0], dtype=jnp.int32)
    acting_player = archive.current_player[request.target_boundary]
    hand_size = archive.hand_size.astype(jnp.int32)
    clue_start = 2 * hand_size
    color_span = 5 * (archive.num_players.astype(jnp.int32) - 1)
    clue_end = request.noop_action_id.astype(jnp.int32)
    owns_decision = ~archive.terminal[request.target_boundary]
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
        acting_player.astype(jnp.int32) + recipient_offset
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

    if include_history:
        transition_axis = jnp.arange(MAX_TRANSITIONS, dtype=jnp.int16)
        previously_touched_by_card = jnp.any(
            archive.touched_card_mask
            & (transition_axis[:, None] < request.target_boundary),
            axis=0,
        )
    else:
        previously_touched_by_card = jnp.zeros((MAX_CARDS,), dtype=jnp.bool_)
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
    if include_history:
        unambiguous_ready_play = _historical_unambiguous_ready_play_cards(
            archive,
            request.target_boundary,
            disabled_source_transitions,
        )
        actor_literal_masks = _literal_identity_masks_for_observer(
            archive, request.target_boundary, acting_player
        )
    else:
        unambiguous_ready_play = jnp.zeros((MAX_CARDS,), dtype=jnp.bool_)
        actor_literal_masks = jnp.full(
            (MAX_CARDS,),
            _FULL_IDENTITY_MASK,
            dtype=jnp.uint32,
        )
    note_cards = jnp.clip(result.card_notes.stable_card_id, 0, MAX_CARDS - 1)
    semantic_ready_mask_by_card = (
        jnp.zeros((MAX_CARDS,), dtype=jnp.uint32)
        .at[jnp.where(result.card_notes.valid, note_cards, MAX_CARDS),]
        .set(
            jnp.where(
                result.card_notes.valid,
                result.card_notes.ready_play_identity_mask,
                jnp.uint32(0),
            ),
            mode="drop",
        )
    )
    prerequisite_identity_bits = jnp.left_shift(
        jnp.uint32(1), prerequisite_identity.astype(jnp.uint32)
    )
    # Other hands are physically visible to the actor. A prerequisite in the
    # actor's own hand is usable only when literal evidence or an earlier
    # canonical ready-Play meaning fixes the needed identity. The latter comes
    # from actor-relative Card Notes, never from the outer observer's singleton
    # physical domain.
    actor_knows_prerequisite = (
        actor_literal_masks[None, None, :] == prerequisite_identity_bits[:, :, None]
    ) | (
        semantic_ready_mask_by_card[None, None, :]
        == prerequisite_identity_bits[:, :, None]
    )
    prerequisite_observable = (card_owner[None, None, :] != acting_player) | (
        actor_knows_prerequisite
    )
    prerequisite_identity_possible = (
        archive.card_identity_mask[None, None, :]
        & prerequisite_identity_bits[:, :, None]
        != 0
    )
    prerequisite_known_ready = (
        unambiguous_ready_play[None, None, :]
        | actor_knows_prerequisite
        | (
            (card_owner[None, None, :] != acting_player)
            & prerequisite_identity_possible
        )
    )
    prerequisite_matches = (
        previously_touched_by_card[None, None, :]
        & card_in_hand[None, None, :]
        & prerequisite_known_ready
        & prerequisite_observable
        & prerequisite_identity_possible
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
        (acting_player + 1) % archive.num_players, recipient.shape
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
        & (finesse_owner[:, None] != acting_player)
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
        != acting_player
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
    root_guard_ids = roots.clue_guard_id[request.target_boundary]

    def solve_candidate_post_clue(args):
        valid, guard_id, candidate_recipient, candidate_cards, literal_masks = args
        safe_guard_id = jnp.clip(guard_id, 0, program.guards.valid.shape[0] - 1)
        decision_id = program.guards.decision_id[safe_guard_id]
        safe_decision_id = jnp.maximum(decision_id, 0)
        decision_domains = false_branch_domains.at[safe_decision_id].set(
            jnp.where(
                valid & (guard_id >= 0),
                jnp.uint32(2),
                false_branch_domains[safe_decision_id],
            )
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

        return lax.cond(
            valid & (guard_id >= 0),
            solve,
            lambda _: literal_masks,
            operand=None,
        )

    post_clue_identity_mask = lax.map(
        solve_candidate_post_clue,
        (
            clue_valid,
            root_guard_ids,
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
        archive,
        request.target_boundary,
        disabled_source_transitions,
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
    marginal_side_ok = jnp.all(~side_new | side_supported, axis=1)

    # Good Touch concerns the counterfactual set of every card that would be
    # clued after this action, not independent recipient-card marginals. The
    # recipient and every other non-actor hand are visible to the clue giver;
    # the giver's own already-clued cards retain their observer-relative
    # Candidate Identity Masks.
    all_hands = archive.hand_card_ids[request.target_boundary]
    all_hand_valid = all_hands >= 0
    all_safe_hands = jnp.clip(all_hands, 0, MAX_CARDS - 1)
    all_hand_identities = _representative_identity(archive, all_safe_hands)
    player_axis = jnp.arange(MAX_PLAYERS, dtype=jnp.int8)
    already_clued = all_hand_valid & previously_touched_by_card[all_safe_hands]
    candidate_touches = (
        player_axis[None, :, None] == recipient[:, None, None]
    ) & touched[:, None, :]
    post_clue_clued = already_clued[None, :, :] | candidate_touches
    visible_post_clue = post_clue_clued & (
        player_axis[None, :, None] != acting_player
    )

    new_identity_bits = jnp.left_shift(
        jnp.uint32(1), identities.astype(jnp.uint32)
    )
    visible_duplicate = jnp.any(
        visible_post_clue[:, None, :, :]
        & (
            all_hand_identities[None, None, :, :]
            == identities[:, :, None, None]
        )
        & (all_hands[None, None, :, :] != cards[:, :, None, None]),
        axis=(2, 3),
    )
    actor_cards = result.card_notes.stable_card_id
    actor_safe_cards = jnp.clip(actor_cards, 0, MAX_CARDS - 1)
    actor_already_clued = (
        result.card_notes.valid & previously_touched_by_card[actor_safe_cards]
    )
    hidden_actor_duplicate = jnp.any(
        actor_already_clued[None, None, :]
        & (actor_cards[None, None, :] != cards[:, :, None])
        & (
            result.card_notes.candidate_identity_mask[None, None, :]
            & new_identity_bits[:, :, None]
            != 0
        ),
        axis=2,
    )
    newly_touched_already_played = (
        fireworks[identities // 5] > identities % 5
    )
    # Physical equality is observer-legal only from the clue giver's view. A
    # different perspective keeps the giver-visible hands symbolic instead of
    # leaking their actual identities into historical replay.
    counterfactual_bad_touch_by_slot = newly_touched & (
        newly_touched_already_played
        | visible_duplicate
        | hidden_actor_duplicate
    )
    counterfactual_bad_touch_by_slot &= (
        request.perspective_player == acting_player
    )
    focus_bad_touch = ~peer_meaning | jnp.any(
        focus_selector & counterfactual_bad_touch_by_slot,
        axis=1,
    )
    side_bad_touch = ~marginal_side_ok | jnp.any(
        side_new & counterfactual_bad_touch_by_slot,
        axis=1,
    )
    good_touch = ~focus_bad_touch & ~side_bad_touch

    literal_recipient_mask = pre_clue_literal_mask
    known_trash = (
        card_valid
        & (literal_recipient_mask != 0)
        & (literal_recipient_mask & ~trash_identity_mask == 0)
    )
    recipient_has_known_trash = jnp.any(known_trash, axis=1)

    focus_newly_touched = jnp.any(focus_selector & newly_touched, axis=1)
    focus_known_trash = jnp.any(focus_selector & known_trash, axis=1)
    historical_obligation_axis = jnp.arange(
        historical_obligations.valid.size,
        dtype=jnp.int32,
    )
    historical_candidate_index = jnp.clip(
        historical_obligations.current_candidate_index,
        0,
        MAX_HAND_SIZE - 1,
    )
    historical_candidate_card = historical_obligations.candidate_card_ids[
        historical_obligation_axis,
        historical_candidate_index,
    ]
    focus_already_gotten = jnp.any(
        historical_obligations.valid[None, :]
        & (focus_card_id[:, None] == historical_candidate_card[None, :]),
        axis=1,
    )
    protective_meaning = (
        ready_play
        | prompt_connection
        | finesse_connection
        | five_save
        | two_save
        | critical_save
    )
    save_principle = (
        clue_valid
        & focus_on_chop
        & focus_newly_touched
        & ~focus_bad_touch
        & ~focus_already_gotten
        & ~focus_known_trash
        & ~recipient_has_known_trash
        & protective_meaning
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
    good_touch_violation = clue_valid & (
        focus_bad_touch | (side_bad_touch & ~save_principle)
    )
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
    evidence = evidence.at[:, int(EvidenceFlag.PLAY_PROMPT)].set(
        clue_valid & prompt_connection
    )
    evidence = evidence.at[:, int(EvidenceFlag.PLAY_FINESSE)].set(
        clue_valid & finesse_connection
    )
    evidence = evidence.at[:, int(EvidenceFlag.TEMPO)].set(clue_valid & tempo)
    evidence = evidence.at[:, int(EvidenceFlag.SAVE_PRINCIPLE_APPLIED)].set(save_follow)

    classification = _resolve_action_rules(
        result.action_classification, rule_follow, rule_violation
    ).replace(
        focused_meaning_mask=focused_meanings,
        semantic_evidence_mask=evidence,
        clue_focus_slot=jnp.where(clue_valid, focus_slot, -1).astype(jnp.int8),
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
            jnp.left_shift(
                jnp.uint32(1),
                focus_identity[connection_actions].astype(jnp.uint32),
            ),
            jnp.uint32(0),
        ).astype(jnp.uint32),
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
            jnp.left_shift(
                jnp.uint32(1),
                selected_prerequisite_identity.astype(jnp.uint32),
            ),
            jnp.uint32(0),
        ).astype(jnp.uint32),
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
            jnp.left_shift(
                jnp.uint32(1),
                focus_identity[connection_actions].astype(jnp.uint32),
            ),
            jnp.uint32(0),
        ).astype(jnp.uint32),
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
            jnp.left_shift(
                jnp.uint32(1),
                selected_prerequisite_identity[:, :1].astype(jnp.uint32),
            ),
            jnp.uint32(0),
        ).astype(jnp.uint32),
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
    semantic_actor: jnp.ndarray,
) -> HSMResult:
    """Classify legal plays supported by an established ready Play meaning."""

    slot_axis = jnp.arange(MAX_HAND_SIZE, dtype=jnp.int32)
    action_ids = archive.hand_size.astype(jnp.int32) + slot_axis
    action_in_topology = slot_axis < archive.hand_size
    safe_action_ids = jnp.clip(action_ids, 0, request.legal_action_mask.shape[0] - 1)
    current_hand = archive.hand_card_ids[request.target_boundary, semantic_actor]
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
    ready_connection_slot = jnp.any(
        ready_connection[:, None]
        & (connection_focus[:, None] == current_hand[None, :]),
        axis=0,
    )
    immediately_playable = (
        archive.fireworks[
            request.target_boundary,
            identity_axis // 5,
        ]
        == identity_axis % 5
    )
    immediately_playable_mask = jnp.bitwise_or.reduce(
        jnp.where(immediately_playable, identity_bits, jnp.uint32(0))
    )
    candidate_masks = result.card_notes.candidate_identity_mask
    every_identity_playable = (candidate_masks != 0) & (
        candidate_masks & ~immediately_playable_mask == 0
    )
    due_slot = ready_connection_slot | every_identity_playable
    save_peer = (
        (result.card_notes.five_save_identity_mask != 0)
        | (result.card_notes.two_save_identity_mask != 0)
        | (result.card_notes.critical_save_identity_mask != 0)
    )
    follows = (
        result.action_classification.available
        & action_in_topology
        & request.legal_action_mask[safe_action_ids]
        & due_slot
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


@partial(jit, static_argnames=("include_history",))
def _project_discards(
    archive: ObserverReplayProjection,
    request: HSMEvaluationRequest,
    result: HSMResult,
    program: GuardedTemporalConstraintProgram,
    solver_state: SolverState,
    semantic_actor: jnp.ndarray,
    *,
    include_history: bool = True,
) -> HSMResult:
    """Classify known-Trash and ordinary chop discard targets.

    Args:
        include_history: Whether prior touches, discard frames, and earlier
            chop discards may contribute. Boundary 0 passes `False` so replay
            processing is absent from its staged program.
    """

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
        semantic_actor,
        candidate_masks,
    )
    known_trash = _known_trash(
        candidate_masks, trash_identity_mask, result.card_notes.valid
    )

    current_cards = result.card_notes.stable_card_id
    safe_cards = jnp.clip(current_cards, 0, MAX_CARDS - 1)
    if include_history:
        transition_axis = jnp.arange(MAX_TRANSITIONS, dtype=jnp.int16)
        previously_touched_by_card = jnp.any(
            archive.touched_card_mask
            & (transition_axis[:, None] < request.target_boundary),
            axis=0,
        )
    else:
        previously_touched_by_card = jnp.zeros((MAX_CARDS,), dtype=jnp.bool_)
    chop_candidates = (
        result.card_notes.valid & ~previously_touched_by_card[safe_cards] & ~known_trash
    )
    chop_slot = jnp.min(jnp.where(chop_candidates, slot_axis, MAX_HAND_SIZE), axis=0)
    chop = result.card_notes.valid & (slot_axis == chop_slot)
    has_known_trash = jnp.any(known_trash)
    has_chop = chop_slot < archive.hand_size
    discard_target = jnp.where(has_known_trash, known_trash, chop & has_chop)

    if include_history:
        historical_hands = archive.hand_card_ids[
            transition_axis, jnp.clip(archive.transition_actor, 0, MAX_PLAYERS - 1)
        ]
        historical_valid = historical_hands >= 0
        historical_safe_cards = jnp.clip(historical_hands, 0, MAX_CARDS - 1)
        # Shift cumulative touches by one transition so historical chop and Trash
        # are reconstructed strictly from the actor's pre-action Knowledge Frame.
        touched_before = (
            jnp.cumsum(archive.touched_card_mask.astype(jnp.int16), axis=0) > 0
        )
        touched_before = jnp.concatenate(
            (jnp.zeros_like(touched_before[:1]), touched_before[:-1]), axis=0
        )
        historical_touched = touched_before[
            transition_axis[:, None], historical_safe_cards
        ]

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
            request.target_boundary.astype(jnp.int32),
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
    else:
        early_game = jnp.asarray(True, dtype=jnp.bool_)
    clue_meaning = jnp.any(result.action_classification.focused_meaning_mask, axis=1)
    tempo = result.action_classification.semantic_evidence_mask[
        :, int(EvidenceFlag.TEMPO)
    ]
    # Tempo is Play metadata, but it is explicitly not a remaining Early Game clue.
    qualifying_clue_remains = jnp.any(
        result.action_classification.final_follow_mask & clue_meaning & ~tempo
    )

    follows = discard_legal & discard_target
    violations = discard_legal & ~discard_target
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
    disabled_source_transitions: jnp.ndarray,
    semantic_actor: jnp.ndarray,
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
        # The outer observer may own this hidden connector. Preserve a
        # source-actor-visible Finesse as a guarded possibility until the exact
        # solver resolves the connector identity.
        finesse_found = (
            prerequisite_needed
            & (prerequisite_axis == 0)
            & (owner_count == 0)
            & (finesse_owner != target)
            & (finesse_card >= 0)
            & (
                archive.card_identity_mask[safe_finesse_card]
                & prerequisite_bits
                != 0
            )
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
        # A Prompt candidate in the outer observer's own hand is not physical
        # truth, but its source-time literal domain is still a guarded possible
        # witness. Keep that Stable Card ID so exact solving can resolve it.
        selected_card = jnp.where(
            prompt_found,
            ordered_candidates[:, 0],
            selected_card,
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
        prior_ready_card = _historical_unambiguous_ready_play_cards(
            archive,
            source,
            disabled_source_transitions,
        )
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
        guarded_ready = ready & (focus_domain != 0)
        guarded_waiting = waiting & (focus_domain != 0)
        established = (
            past_clue[source]
            & (focus >= 0)
            & (
                observer_ready
                | guarded_ready
                | guarded_waiting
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

    empty_source_facts = (
        jnp.asarray(False),
        jnp.asarray(False),
        jnp.asarray(-1, dtype=jnp.int8),
        jnp.asarray(-1, dtype=jnp.int16),
        jnp.asarray(0, dtype=jnp.uint32),
        jnp.asarray(0, dtype=jnp.int16),
        jnp.full((MAX_CARDS,), -1, dtype=jnp.int16),
        jnp.full((MAX_CARDS,), -1, dtype=jnp.int16),
        jnp.asarray(False),
        jnp.asarray(0, dtype=jnp.int32),
        jnp.asarray(-1, dtype=jnp.int8),
        jnp.asarray(0, dtype=jnp.int32),
        jnp.asarray(-1, dtype=jnp.int8),
        jnp.full((MAX_CARDS, MAX_HAND_SIZE), -1, dtype=jnp.int8),
        jnp.zeros((MAX_CARDS,), dtype=jnp.int8),
        jnp.zeros((MAX_CARDS,), dtype=jnp.int8),
        jnp.asarray(MAX_CARDS, dtype=jnp.int16),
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
    ) = _map_active_rows(
        past_clue & ~disabled_source_transitions,
        empty_source_facts,
        source_facts,
    )
    source_enabled = ~disabled_source_transitions
    source_valid &= source_enabled
    source_established &= source_enabled
    source_obligation_valid &= source_enabled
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
            jnp.left_shift(
                jnp.uint32(1),
                selected_prerequisite_identities.astype(jnp.uint32),
            ),
            result.play_connections.prerequisite_identity_masks,
        ).astype(jnp.uint32),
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
            jnp.left_shift(
                jnp.uint32(1),
                source_identity[selected_obligation_source].astype(jnp.uint32),
            ),
            result.obligations.focus_identity_mask,
        ).astype(jnp.uint32),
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
            jnp.left_shift(
                jnp.uint32(1),
                selected_obligation_identity.astype(jnp.uint32),
            )[:, None],
            result.obligations.candidate_identity_masks,
        ).astype(jnp.uint32),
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
    current_hand = archive.hand_card_ids[request.target_boundary, semantic_actor]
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
    semantic_actor: jnp.ndarray,
) -> HSMResult:
    """Classify current Prompt and Finesse candidates without action priority."""

    obligation_axis = jnp.arange(result.obligations.valid.shape[0])
    current_index = jnp.clip(
        result.obligations.current_candidate_index, 0, MAX_HAND_SIZE - 1
    )
    candidate = result.obligations.candidate_card_ids[obligation_axis, current_index]
    current_hand = archive.hand_card_ids[request.target_boundary, semantic_actor]
    candidate_slot = jnp.argmax(current_hand[None, :] == candidate[:, None], axis=1)
    owned = (
        result.obligations.valid
        & (result.obligations.owner_player == semantic_actor)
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


@jit
def _project_closed_world_play_violations(
    archive: ObserverReplayProjection,
    request: HSMEvaluationRequest,
    result: HSMResult,
) -> HSMResult:
    """Reject legal plays lacking every supported H-Group response."""

    action_axis = jnp.arange(request.legal_action_mask.size, dtype=jnp.int32)
    hand_size = archive.hand_size.astype(jnp.int32)
    legal_play = (
        result.action_classification.available
        & request.legal_action_mask
        & (action_axis >= hand_size)
        & (action_axis < 2 * hand_size)
    )
    rule_follow = result.action_classification.rule_follow_mask
    valid_play = (
        rule_follow[int(Classifier.PLAY_RESPONSE)]
        | rule_follow[int(Classifier.PROMPT_RESPONSE)]
        | rule_follow[int(Classifier.FINESSE_RESPONSE)]
    )
    rule_violation = result.action_classification.rule_violation_mask.at[
        int(Classifier.PLAY_RESPONSE)
    ].set(legal_play & ~valid_play)
    classification = _resolve_action_rules(
        result.action_classification,
        rule_follow,
        rule_violation,
    )
    return result.replace(action_classification=classification)


@struct.dataclass
class ChronologicalKnowledgeCompilation:
    """Transient guarded program and its current observer projection.

    Attributes:
        program: Fixed-shape guarded temporal constraints for the request.
        roots: Coordinate index into compiler-owned counterfactual clue guards.
        solver_state: Query-resolved exact solver state shared by projections.
        hand_valid: Valid slots in the selected observer's current hand.
        hand_card_ids: Stable Card IDs occupying those hand slots.
        candidate_identity_masks: Literal actor knowledge for those cards.
    """

    program: GuardedTemporalConstraintProgram
    roots: "CompiledSemanticRootIndex"
    solver_state: SolverState
    hand_valid: jnp.ndarray
    hand_card_ids: jnp.ndarray
    candidate_identity_masks: jnp.ndarray


@struct.dataclass
class CompiledSemanticRootIndex:
    """Coordinate-only index into one chronological guarded program.

    This structure owns no convention rules. It records which ordinary
    compiler-emitted counterfactual clue guard belongs to each Replay Boundary
    and Canonical Action, while preserving the historical actor/action
    coordinate needed by the Mistaken fixed point.

    Attributes:
        valid: Replay Boundaries represented by the compilation.
        outer_observer: Unchanged possible-world observer for every root.
        root_boundary: Replay Boundary selected by each row.
        historical_actor: Acting Roster Player at each represented boundary.
        accepted_action_id: Accepted action for historical roots, otherwise -1.
        clue_guard_id: Guard row for each compiled boundary/action clue branch.
        license_start: First packed Action License row owned by each root.
        license_count: Number of packed Action License rows owned by each root.
        hand_valid: Valid historical-actor hand slots at each root.
        hand_card_ids: Stable Cards held by the historical actor at each root.
        candidate_identity_masks: Historical actor knowledge at each root.
    """

    valid: jnp.ndarray
    outer_observer: jnp.ndarray
    root_boundary: jnp.ndarray
    historical_actor: jnp.ndarray
    accepted_action_id: jnp.ndarray
    clue_guard_id: jnp.ndarray
    license_start: jnp.ndarray
    license_count: jnp.ndarray
    hand_valid: jnp.ndarray
    hand_card_ids: jnp.ndarray
    candidate_identity_masks: jnp.ndarray


@struct.dataclass
class CompiledMultiRootSemantics:
    """One compiler-owned semantic program shared by every replay root.

    The chronological program and semantic rows are compiled once.  Root
    coordinates then select compact row ranges and the source-transition mask
    used by a fused diagnosis-free exact pass.  ``outer_observer`` remains the
    scalar stored by ``roots``; it is never replaced with a historical actor.

    Attributes:
        program: Shared guarded temporal constraint program.
        roots: Boundary/actor/action coordinates into the shared program.
        root_legal_action_mask: Historical singleton accepted actions plus the
            authority-provided current-root legal actions.
        root_source_transition_mask: Convention sources chronologically
            available to each root before Mistaken Action disabling.
    """

    program: GuardedTemporalConstraintProgram
    roots: CompiledSemanticRootIndex
    root_legal_action_mask: jnp.ndarray
    root_source_transition_mask: jnp.ndarray


def compiled_program_invariant_defect(
    compilation: ChronologicalKnowledgeCompilation | CompiledMultiRootSemantics,
) -> jnp.ndarray:
    """Return the JAX-safe typed structural defect for one compilation."""

    return _program_invariant_defect(compilation.program)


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
    manifest: CapacityManifest,
) -> KnowledgeFrameTable:
    """Enumerate every Knowledge Frame through the target boundary."""

    capacity = manifest.compiler.table_rows[ProgramTable.KNOWLEDGE_FRAMES]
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


def _compile_boundary_zero_knowledge_frames(
    program: GuardedTemporalConstraintProgram,
    manifest: CapacityManifest,
) -> KnowledgeFrameTable:
    """Emit only the current-boundary Knowledge Frame rows.

    The returned table retains its manifest-defined fixed shape, but all
    construction work is statically bounded by the topology's Boundary-0 row
    count instead of the maximum replay history.
    """

    count = manifest.topology.num_players * _FRAME_KIND_COUNT
    axis = jnp.arange(count, dtype=jnp.int32)
    frames = program.knowledge_frames
    return frames.replace(
        count=jnp.asarray(count, dtype=jnp.int32),
        valid=frames.valid.at[:count].set(True),
        kind=frames.kind.at[:count].set((axis % _FRAME_KIND_COUNT).astype(jnp.uint8)),
        boundary=frames.boundary.at[:count].set(jnp.int16(0)),
        observer_player=frames.observer_player.at[:count].set(
            (axis // _FRAME_KIND_COUNT).astype(jnp.int8)
        ),
    )


def _compile_copy_cardinalities(
    program: GuardedTemporalConstraintProgram,
    projection: ObserverReplayProjection,
    request: HSMEvaluationRequest,
    manifest: CapacityManifest,
) -> CardinalityTable:
    """Emit evidence-bounded standard-deck copy constraints."""

    capacity = manifest.compiler.table_rows[ProgramTable.CARDINALITIES]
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
        request.perspective_player,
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


def _compile_boundary_zero_copy_cardinalities(
    program: GuardedTemporalConstraintProgram,
    projection: ObserverReplayProjection,
    request: HSMEvaluationRequest,
) -> CardinalityTable:
    """Emit the 25 Boundary-0 standard-deck copy constraints.

    Evidence-bounded membership still includes every card available to the
    selected outer observer, including legally available hindsight evidence.
    Only the current root's identity rows are constructed before they are
    scattered into the manifest-shaped table.
    """

    evidence_card = (projection.card_birth_boundary >= 0) & (
        projection.card_birth_boundary <= request.evidence_boundary
    )
    card_count = jnp.sum(evidence_card, dtype=jnp.int32)
    member_card_ids = jnp.nonzero(
        evidence_card,
        size=MAX_CARDS,
        fill_value=0,
    )[0]
    member_card_ids = jnp.where(
        jnp.arange(MAX_CARDS, dtype=jnp.int32) < card_count,
        member_card_ids,
        jnp.asarray(-1, dtype=jnp.int32),
    )
    identity = jnp.arange(NUM_IDENTITIES, dtype=jnp.int32)
    frame_ids = _knowledge_frame_id(
        jnp.zeros((NUM_IDENTITIES,), dtype=jnp.int32),
        request.perspective_player,
        projection.num_players,
        KnowledgeFrameKind.ONTIC,
    )
    table = program.cardinalities
    rows = slice(0, NUM_IDENTITIES)
    return table.replace(
        count=jnp.asarray(NUM_IDENTITIES, dtype=jnp.int32),
        valid=table.valid.at[rows].set(True),
        frame_id=table.frame_id.at[rows].set(frame_ids),
        member_count=table.member_count.at[rows].set(card_count),
        member_card_ids=table.member_card_ids.at[rows].set(
            jnp.broadcast_to(
                member_card_ids,
                (NUM_IDENTITIES, MAX_CARDS),
            )
        ),
        minimum_count=table.minimum_count.at[rows].set(jnp.uint8(0)),
        maximum_count=table.maximum_count.at[rows].set(_COPY_COUNTS),
        identity_mask=table.identity_mask.at[rows].set(
            jnp.left_shift(
                jnp.asarray(1, dtype=jnp.uint32),
                identity.astype(jnp.uint32),
            )
        ),
    )


def _compile_guarded_program(
    archive: ObserverReplayProjection,
    request: HSMEvaluationRequest,
    manifest: CapacityManifest,
    *,
    boundary_zero: bool = False,
) -> tuple[GuardedTemporalConstraintProgram, CompiledSemanticRootIndex]:
    """Compile temporal Knowledge Frames and identity constraints.

    Args:
        archive: Observer Replay Projection containing privacy-safe physical
            history through the evidence Replay Boundary.
        request: Target/evidence coordinates and current-root action contract.
        manifest: Static capacities and history bounds selected for the request.
        boundary_zero: Whether to construct only the current Boundary-0 rows
            and statically omit replay-dependent work.

    Returns:
        The compiled constraint program and bounded semantic-root index.
    """

    program = empty_constraint_program(manifest)
    transition_work_count = manifest.topology.max_transitions
    root_count = manifest.history.target_bound + 1
    frames = (
        _compile_boundary_zero_knowledge_frames(program, manifest)
        if boundary_zero
        else _compile_knowledge_frames(program, archive, request, manifest)
    )
    frame_work_count = (
        manifest.topology.num_players * _FRAME_KIND_COUNT
        if boundary_zero
        else frames.valid.shape[0]
    )

    restriction_capacity = manifest.compiler.table_rows[
        ProgramTable.IDENTITY_RESTRICTIONS
    ]
    # Epistemic frames contain only cards born by their historical boundary.
    # Ontic frames also contain evidence-visible future births so they can
    # constrain physical feasibility without receiving historical semantics.
    opportunity_count = frame_work_count * MAX_CARDS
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
    restriction_work_capacity = (
        opportunity_count if boundary_zero else restriction_capacity
    )
    selected = jnp.nonzero(
        opportunity_valid,
        size=restriction_work_capacity,
        fill_value=0,
    )[0]
    selected_frames = opportunity_frame[selected]
    selected_cards = opportunity_card[selected]
    selected_boundaries = frames.boundary[selected_frames]
    selected_observers = frames.observer_player[selected_frames]
    selected_kinds = frames.kind[selected_frames]
    restriction_axis = jnp.arange(restriction_work_capacity, dtype=jnp.int32)
    restriction_valid = restriction_axis < restriction_count

    literal_domains = jnp.full(
        (restriction_work_capacity,), _FULL_IDENTITY_MASK, dtype=jnp.uint32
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

    if not boundary_zero:
        literal_domains = lax.fori_loop(
            0,
            jnp.minimum(
                request.evidence_boundary.astype(jnp.int32),
                jnp.asarray(transition_work_count, dtype=jnp.int32),
            ),
            apply_literal_clue,
            literal_domains,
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
    restrictions = program.identity_restrictions
    restriction_rows = slice(0, restriction_work_capacity)
    restrictions = restrictions.replace(
        count=restriction_count,
        valid=restrictions.valid.at[restriction_rows].set(restriction_valid),
        frame_id=restrictions.frame_id.at[restriction_rows].set(
            jnp.where(restriction_valid, selected_frames, -1)
        ),
        card_id=restrictions.card_id.at[restriction_rows].set(
            jnp.where(restriction_valid, selected_cards, -1)
        ),
        allowed_identity_mask=restrictions.allowed_identity_mask.at[
            restriction_rows
        ].set(jnp.where(restriction_valid, allowed_domains, jnp.uint32(0))),
    )

    decision_capacity = manifest.compiler.table_rows[ProgramTable.DECISIONS]
    decision_axis = jnp.arange(decision_capacity, dtype=jnp.int32)
    born_by_evidence = (archive.card_birth_boundary >= 0) & (
        archive.card_birth_boundary <= request.evidence_boundary
    )
    identity_decision_count = jnp.sum(born_by_evidence, dtype=jnp.int32)
    hand_size = archive.hand_size.astype(jnp.int32)
    action_axis = jnp.arange(request.legal_action_mask.shape[0], dtype=jnp.int32)
    clue_start = 2 * hand_size
    clue_end = request.noop_action_id.astype(jnp.int32)
    clue_action = (action_axis >= clue_start) & (action_axis < clue_end)

    # Compile the accepted clue branch at every historical root together with
    # every authority-legal clue at the requested current root. All roots share
    # the already compiled chronological Knowledge Frames; the index below only
    # locates their ordinary compiler-owned branch Guards.
    boundary_axis = jnp.arange(root_count, dtype=jnp.int32)
    transition_axis = jnp.arange(max(root_count - 1, 0), dtype=jnp.int32)
    if boundary_zero:
        accepted_action_ids = jnp.full(
            (root_count,),
            -1,
            dtype=jnp.int8,
        )
        historical_root_action = jnp.zeros(
            (root_count, MAX_ACTIONS),
            dtype=jnp.bool_,
        )
    else:
        accepted_action_ids = jax.vmap(
            lambda transition: _accepted_transition_action_id(archive, transition)
        )(transition_axis)
        accepted_action_ids = jnp.concatenate(
            (accepted_action_ids, jnp.asarray([-1], dtype=jnp.int8))
        )
        transition_is_clue = (
            archive.transition_action_kind[: root_count - 1]
            == int(ActionKind.REVEAL_COLOR)
        ) | (
            archive.transition_action_kind[: root_count - 1]
            == int(ActionKind.REVEAL_RANK)
        )
        transition_is_clue = jnp.concatenate(
            (transition_is_clue, jnp.asarray([False], dtype=jnp.bool_))
        )
        historical_root_action = (
            (boundary_axis[:, None] < request.target_boundary)
            & transition_is_clue[:, None]
            & (action_axis[None, :] == accepted_action_ids[:, None])
        )
    current_root_action = (
        (boundary_axis[:, None] == request.target_boundary)
        & clue_action[None, :]
        & request.legal_action_mask[None, :]
        & ~archive.terminal[request.target_boundary]
    )
    root_action_valid = historical_root_action | current_root_action
    candidate_action_count = jnp.sum(root_action_valid, dtype=jnp.int32)
    guard_capacity = manifest.compiler.table_rows[ProgramTable.GUARDS]
    packed_root_actions = jnp.nonzero(
        root_action_valid.reshape(-1),
        size=guard_capacity,
        fill_value=0,
    )[0]
    candidate_boundaries = packed_root_actions // MAX_ACTIONS
    candidate_actions = packed_root_actions % MAX_ACTIONS
    candidate_axis = jnp.arange(guard_capacity, dtype=jnp.int32)
    candidate_valid = candidate_axis < candidate_action_count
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

    guard_axis = jnp.arange(guard_capacity, dtype=jnp.int32)
    guard_valid = guard_axis < candidate_action_count
    guards = program.guards.replace(
        count=candidate_action_count,
        valid=guard_valid,
        decision_id=jnp.where(guard_valid, identity_decision_count + guard_axis, -1),
        allowed_value_mask=jnp.where(guard_valid, jnp.uint32(2), jnp.uint32(0)),
    )
    clue_guard_id = (
        jnp.full(
            (root_count, MAX_ACTIONS),
            -1,
            dtype=jnp.int32,
        )
        .at[
            jnp.where(candidate_valid, candidate_boundaries, root_count),
            jnp.where(candidate_valid, candidate_actions, MAX_ACTIONS),
        ]
        .set(jnp.where(candidate_valid, candidate_axis, -1), mode="drop")
    )

    # Canonical clue actions group colors, then ranks, in relative-recipient
    # order. Each compiled root/action owns one independent Guard over its
    # recipient's Counterfactual Post-Clue frame.
    candidate_opportunity_count = guard_capacity * MAX_HAND_SIZE
    candidate_opportunity_axis = jnp.arange(
        candidate_opportunity_count, dtype=jnp.int32
    )
    candidate_index = candidate_opportunity_axis // MAX_HAND_SIZE
    candidate_slot = candidate_opportunity_axis % MAX_HAND_SIZE
    packed_action = candidate_actions[candidate_index]
    packed_boundary = candidate_boundaries[candidate_index]
    acting_player = archive.current_player[packed_boundary]
    color_span = 5 * (archive.num_players.astype(jnp.int32) - 1)
    color_action = packed_action < clue_start + color_span
    clue_local = jnp.where(
        color_action,
        packed_action - clue_start,
        packed_action - clue_start - color_span,
    )
    recipient_offset = clue_local // 5 + 1
    candidate_recipient = (
        acting_player.astype(jnp.int32) + recipient_offset
    ) % archive.num_players.astype(jnp.int32)
    candidate_clue_value = clue_local % 5
    candidate_card = archive.hand_card_ids[
        packed_boundary,
        candidate_recipient,
        candidate_slot,
    ]
    candidate_opportunity_valid = (
        candidate_valid[candidate_index]
        & (candidate_slot < hand_size)
        & (candidate_card >= 0)
    )
    candidate_restriction_count = jnp.sum(candidate_opportunity_valid, dtype=jnp.int32)
    packed_candidates = jnp.nonzero(
        candidate_opportunity_valid,
        size=restriction_capacity,
        fill_value=0,
    )[0]
    packed_candidate_index = candidate_index[packed_candidates]
    packed_candidate_boundary = packed_boundary[packed_candidates]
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
        packed_candidate_boundary,
        packed_candidate_recipient,
        archive.num_players,
        KnowledgeFrameKind.COUNTERFACTUAL_POST_CLUE,
    )
    append_axis = jnp.arange(restriction_capacity, dtype=jnp.int32)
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

    cardinalities = (
        _compile_boundary_zero_copy_cardinalities(program, archive, request)
        if boundary_zero
        else _compile_copy_cardinalities(program, archive, request, manifest)
    )
    root_valid = (
        boundary_axis == 0
        if boundary_zero
        else boundary_axis <= request.target_boundary
    )
    root_index = CompiledSemanticRootIndex(
        valid=root_valid,
        outer_observer=request.perspective_player,
        root_boundary=boundary_axis.astype(jnp.int16),
        historical_actor=jnp.where(
            root_valid,
            archive.current_player[boundary_axis],
            jnp.asarray(-1, dtype=jnp.int8),
        ),
        accepted_action_id=jnp.where(
            boundary_axis < request.target_boundary,
            accepted_action_ids,
            jnp.asarray(-1, dtype=jnp.int8),
        ),
        clue_guard_id=clue_guard_id,
        license_start=jnp.zeros((root_count,), dtype=jnp.int32),
        license_count=jnp.zeros((root_count,), dtype=jnp.int32),
        hand_valid=jnp.zeros(
            (root_count, MAX_HAND_SIZE),
            dtype=jnp.bool_,
        ),
        hand_card_ids=jnp.full(
            (root_count, MAX_HAND_SIZE),
            -1,
            dtype=jnp.int8,
        ),
        candidate_identity_masks=jnp.zeros(
            (root_count, MAX_HAND_SIZE),
            dtype=jnp.uint32,
        ),
    )
    return (
        program.replace(
            decisions=decisions,
            guards=guards,
            knowledge_frames=frames,
            identity_restrictions=restrictions,
            cardinalities=cardinalities,
        ),
        root_index,
    )


def compile_chronological_knowledge(
    projection: ObserverReplayProjection,
    request: HSMEvaluationRequest,
    manifest: CapacityManifest,
    *,
    knowledge_queries_enabled: bool = True,
) -> ChronologicalKnowledgeCompilation:
    """Compile the selected archive prefix into its observer-facing projection.

    This compiler milestone projects physical hand structure and literal clue
    knowledge. Convention interpretation and exact solving populate the
    remaining result axes in later phases.

    Args:
        projection: Privacy-safe replay view for the evaluation coordinate.
        request: Target/evidence boundaries and selected observer perspective.
        manifest: Generated capacities selected for this topology and output mode.
        knowledge_queries_enabled: Whether the static program shape can contain
            exact Knowledge Query rows.

    Returns:
        The transient guarded program and current observer projection.
    """

    return _compile_chronological_knowledge(
        projection,
        request,
        manifest,
        boundary_zero=False,
        knowledge_queries_enabled=knowledge_queries_enabled,
    )


def compile_boundary_zero_chronological_knowledge(
    projection: ObserverReplayProjection,
    request: HSMEvaluationRequest,
    manifest: CapacityManifest,
    *,
    knowledge_queries_enabled: bool = True,
) -> ChronologicalKnowledgeCompilation:
    """Compile Boundary 0 without staging replay or historical-root work.

    Args:
        projection: Privacy-safe observer projection for the request.
        request: Evaluation coordinate whose target boundary must be zero.
        manifest: Capacity manifest selected for the request's topology and
            output mode.
        knowledge_queries_enabled: Whether the static program shape can contain
            exact Knowledge Query rows.

    Returns:
        Current-root chronological knowledge with no historical roots.
    """

    return _compile_chronological_knowledge(
        projection,
        request,
        manifest,
        boundary_zero=True,
        knowledge_queries_enabled=knowledge_queries_enabled,
    )


def _compile_chronological_knowledge(
    projection: ObserverReplayProjection,
    request: HSMEvaluationRequest,
    manifest: CapacityManifest,
    *,
    boundary_zero: bool,
    knowledge_queries_enabled: bool,
) -> ChronologicalKnowledgeCompilation:
    """Compile chronological knowledge for one static history class.

    Args:
        boundary_zero: Whether the request is statically specialized for
            Boundary 0. This omits replay loops and historical-root solves.
        knowledge_queries_enabled: Whether exact Knowledge Query rows belong to
            the static program shape.
    """

    archive = projection
    semantic_actor = archive.current_player[request.target_boundary]
    hand_card_ids = archive.hand_card_ids[request.target_boundary, semantic_actor]
    hand_valid = hand_card_ids >= 0
    program, roots = _compile_guarded_program(
        archive,
        request,
        manifest,
        boundary_zero=boundary_zero,
    )
    current_frame_id = _knowledge_frame_id(
        request.target_boundary,
        semantic_actor,
        archive.num_players,
        KnowledgeFrameKind.CURRENT_ACTOR,
    )
    solver_state = initialize_solver_state(program)
    if knowledge_queries_enabled:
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

    def project_root_hand(
        coordinate: tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray],
    ) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
        root_valid, root_boundary, root_actor = coordinate

        def project_valid(_: None) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
            root_hand_card_ids = archive.hand_card_ids[root_boundary, root_actor]
            root_hand_valid = root_hand_card_ids >= 0
            same_as_current = (root_boundary == request.target_boundary) & (
                root_actor == semantic_actor
            )

            def reuse_current(
                _: None,
            ) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
                return hand_valid, hand_card_ids, candidate_masks

            def solve_historical(
                _: None,
            ) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
                root_frame_id = _knowledge_frame_id(
                    root_boundary,
                    root_actor,
                    archive.num_players,
                    KnowledgeFrameKind.CURRENT_ACTOR,
                )
                root_solution = solve_knowledge_frame(
                    program,
                    root_frame_id,
                    solver_state,
                )
                safe_root_cards = jnp.maximum(root_hand_card_ids, 0)
                root_candidate_masks = root_solution.identity_domains[safe_root_cards]
                return (
                    root_hand_valid,
                    root_hand_card_ids,
                    jnp.where(
                        root_hand_valid,
                        root_candidate_masks,
                        jnp.asarray(0, dtype=jnp.uint32),
                    ),
                )

            return lax.cond(
                same_as_current,
                reuse_current,
                solve_historical,
                operand=None,
            )

        def project_invalid(
            _: None,
        ) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
            return (
                jnp.zeros((MAX_HAND_SIZE,), dtype=jnp.bool_),
                jnp.full((MAX_HAND_SIZE,), -1, dtype=jnp.int8),
                jnp.zeros((MAX_HAND_SIZE,), dtype=jnp.uint32),
            )

        return lax.cond(
            root_valid,
            project_valid,
            project_invalid,
            operand=None,
        )

    # A scalar map is intentional. Batching the branch with ``vmap`` executes
    # copy-feasibility matching for all padded MAX_BOUNDARIES rows, even though
    # only the valid root prefix can contribute semantic history.
    if boundary_zero:
        root_hand_valid = jnp.zeros_like(roots.hand_valid).at[0].set(hand_valid)
        root_hand_card_ids = (
            jnp.full_like(roots.hand_card_ids, -1).at[0].set(hand_card_ids)
        )
        root_candidate_masks = (
            jnp.zeros_like(roots.candidate_identity_masks).at[0].set(candidate_masks)
        )
    else:
        root_hand_valid, root_hand_card_ids, root_candidate_masks = _map_valid_prefix(
            roots.valid,
            (
                jnp.zeros((MAX_HAND_SIZE,), dtype=jnp.bool_),
                jnp.full((MAX_HAND_SIZE,), -1, dtype=jnp.int8),
                jnp.zeros((MAX_HAND_SIZE,), dtype=jnp.uint32),
            ),
            lambda root_id: project_root_hand(
                (
                    roots.valid[root_id],
                    roots.root_boundary[root_id],
                    roots.historical_actor[root_id],
                )
            ),
        )
    roots = roots.replace(
        hand_valid=root_hand_valid,
        hand_card_ids=root_hand_card_ids,
        candidate_identity_masks=root_candidate_masks,
    )
    return ChronologicalKnowledgeCompilation(
        program=program,
        roots=roots,
        solver_state=solver_state,
        hand_valid=hand_valid,
        hand_card_ids=hand_card_ids,
        candidate_identity_masks=candidate_masks,
    )


def compile_multi_root_semantics(
    projection: ObserverReplayProjection,
    compilation: ChronologicalKnowledgeCompilation,
    request: HSMEvaluationRequest,
    *,
    selected_action_id: jnp.ndarray | None = None,
    selected_license_contribution_count: int | None = None,
) -> CompiledMultiRootSemantics:
    """Build the fixed root/action/source index for semantic row compilation.

    Base semantics stage one independent Counterfactual Post-Clue Projection
    for each authority-provided legal action. Historical roots expose exactly
    their accepted Canonical Action. When ``selected_action_id`` is supplied,
    only that current-root action is packed into the exact-solver license table;
    sibling candidate meanings are not part of its relevance slice.
    """

    return _compile_multi_root_semantics(
        projection,
        compilation,
        request,
        boundary_zero=False,
        selected_action_id=selected_action_id,
        selected_license_contribution_count=selected_license_contribution_count,
    )


def compile_boundary_zero_semantics(
    projection: ObserverReplayProjection,
    compilation: ChronologicalKnowledgeCompilation,
    request: HSMEvaluationRequest,
) -> CompiledMultiRootSemantics:
    """Compile only the Boundary-0 current root and its action meanings.

    Args:
        projection: Privacy-safe observer projection for the request.
        compilation: Output of
            `compile_boundary_zero_chronological_knowledge` for this request.
        request: Evaluation coordinate whose target boundary must be zero.

    Returns:
        Current-root semantics without historical Convention Application
        sources.
    """

    return _compile_multi_root_semantics(
        projection,
        compilation,
        request,
        boundary_zero=True,
        selected_action_id=None,
        selected_license_contribution_count=None,
    )


def _compile_multi_root_semantics(
    projection: ObserverReplayProjection,
    compilation: ChronologicalKnowledgeCompilation,
    request: HSMEvaluationRequest,
    *,
    boundary_zero: bool,
    selected_action_id: jnp.ndarray | None,
    selected_license_contribution_count: int | None,
) -> CompiledMultiRootSemantics:
    """Compile semantic rows for one static history class.

    Args:
        boundary_zero: Whether to compile only the Boundary-0 current root and
            omit historical-source construction.
        selected_action_id: Optional runtime action used only to compact
            current-root licenses. It never narrows base legal-action semantics.
        selected_license_contribution_count: Static proof bound for valid
            contributions to each retained action and classifier.
    """

    roots = compilation.roots
    action_axis = jnp.arange(MAX_ACTIONS, dtype=jnp.int16)
    historical_root = (
        jnp.zeros_like(roots.valid)
        if boundary_zero
        else roots.valid & (roots.root_boundary < request.target_boundary)
    )
    current_root = roots.valid & (roots.root_boundary == request.target_boundary)
    historical_legal = historical_root[:, None] & (
        action_axis[None, :] == roots.accepted_action_id[:, None]
    )
    current_legal = current_root[:, None] & request.legal_action_mask[None, :]
    root_legal_action_mask = historical_legal | current_legal

    root_count = roots.valid.shape[0]
    source_transition_count = max(root_count - 1, 1)
    transition_axis = jnp.arange(source_transition_count, dtype=jnp.int16)
    root_source_transition_mask = (
        jnp.zeros((root_count, source_transition_count), dtype=jnp.bool_)
        if boundary_zero
        else roots.valid[:, None]
        & (transition_axis[None, :] < roots.root_boundary[:, None])
    )

    opportunity_shape = (
        _LICENSE_CONTRIBUTION_COUNT,
        NUM_CLASSIFIERS,
        1 if selected_action_id is not None else MAX_ACTIONS,
    )
    empty_opportunities = ActionLicenseOpportunities(
        valid=jnp.zeros(opportunity_shape, dtype=jnp.bool_),
        positive=jnp.zeros(opportunity_shape, dtype=jnp.bool_),
        kind=jnp.zeros(opportunity_shape, dtype=jnp.uint8),
        decision_id=jnp.full(opportunity_shape, -1, dtype=jnp.int32),
        guard_id=jnp.full(opportunity_shape, -1, dtype=jnp.int32),
        source_transition_index=jnp.full(
            opportunity_shape,
            -1,
            dtype=jnp.int16,
        ),
        required_source_count=jnp.zeros(
            opportunity_shape,
            dtype=jnp.int32,
        ),
        required_source_transition_indices=jnp.full(
            opportunity_shape + (MAX_HAND_SIZE,),
            -1,
            dtype=jnp.int16,
        ),
        physical_predicate_count=jnp.zeros(opportunity_shape, dtype=jnp.int32),
        physical_card_ids=jnp.full(
            opportunity_shape + (MAX_HAND_SIZE,),
            -1,
            dtype=jnp.int32,
        ),
        physical_identity_masks=jnp.zeros(
            opportunity_shape + (MAX_HAND_SIZE,),
            dtype=jnp.uint32,
        ),
    )
    disabled_none = jnp.zeros((MAX_TRANSITIONS,), dtype=jnp.bool_)

    def compile_root(root_id: jnp.ndarray) -> ActionLicenseOpportunities:
        root_boundary = roots.root_boundary[root_id]
        root_actor = roots.historical_actor[root_id]
        root_valid = (
            roots.valid[root_id]
            & (root_boundary <= request.target_boundary)
            & (root_actor >= 0)
            & jnp.any(root_legal_action_mask[root_id])
        )

        def compile_valid(_: None) -> ActionLicenseOpportunities:
            root_request = request.replace(
                target_boundary=root_boundary,
                legal_action_mask=root_legal_action_mask[root_id],
            )
            root_compilation = compilation.replace(
                hand_valid=roots.hand_valid[root_id],
                hand_card_ids=roots.hand_card_ids[root_id],
                candidate_identity_masks=roots.candidate_identity_masks[root_id],
            )
            retained_action_id = (
                jnp.where(
                    historical_root[root_id],
                    roots.accepted_action_id[root_id],
                    selected_action_id,
                )
                if selected_action_id is not None
                else None
            )
            if boundary_zero:
                base = _project_boundary_zero_base_knowledge(
                    projection,
                    root_request,
                    root_compilation,
                    root_actor,
                )
                return _compile_boundary_zero_action_license_opportunities(
                    base,
                    retained_action_id=retained_action_id,
                )
            base = _project_base_knowledge(
                projection,
                root_request,
                root_compilation,
                disabled_none,
                root_actor,
            )
            return _compile_action_license_opportunities(
                projection,
                root_request,
                base,
                root_actor,
                retained_action_id=retained_action_id,
            )

        return lax.cond(
            root_valid,
            compile_valid,
            lambda _: empty_opportunities,
            operand=None,
        )

    if boundary_zero:
        current_opportunities = compile_root(jnp.asarray(0, dtype=jnp.int32))
        root_opportunities = jax.tree.map(
            lambda value: jnp.zeros(
                (root_count,) + value.shape,
                dtype=value.dtype,
            )
            .at[0]
            .set(value),
            current_opportunities,
        )
    else:
        root_opportunities = _map_valid_prefix(
            roots.valid,
            empty_opportunities,
            compile_root,
        )

    source_capacity = compilation.program.sources.valid.size
    source_axis = jnp.arange(source_capacity, dtype=jnp.int32)
    if boundary_zero:
        sources = compilation.program.sources
        source_by_transition = jnp.full(
            (MAX_TRANSITIONS,),
            -1,
            dtype=jnp.int32,
        )
    else:
        source_transition_valid = (transition_axis < request.target_boundary) & (
            (
                projection.transition_action_kind[:source_transition_count]
                == int(ActionKind.REVEAL_COLOR)
            )
            | (
                projection.transition_action_kind[:source_transition_count]
                == int(ActionKind.REVEAL_RANK)
            )
        )
        source_count = jnp.sum(source_transition_valid, dtype=jnp.int32)
        source_transition_indices = jnp.nonzero(
            source_transition_valid,
            size=source_capacity,
            fill_value=0,
        )[0]
        source_valid = source_axis < source_count
        sources = compilation.program.sources.replace(
            count=source_count,
            valid=source_valid,
            literal=jnp.zeros_like(compilation.program.sources.literal),
            source_transition_index=jnp.where(
                source_valid,
                source_transition_indices,
                0,
            ).astype(jnp.int16),
            available_from_boundary=jnp.where(
                source_valid,
                source_transition_indices + 1,
                0,
            ).astype(jnp.int16),
        )
        source_by_transition = (
            jnp.full((MAX_TRANSITIONS,), -1, dtype=jnp.int32)
            .at[jnp.where(source_valid, source_transition_indices, MAX_TRANSITIONS)]
            .set(source_axis, mode="drop")
        )

    license_capacity = compilation.program.action_licenses.valid.size
    if selected_action_id is not None:
        if selected_license_contribution_count is None or not (
            0 < selected_license_contribution_count <= _LICENSE_CONTRIBUTION_COUNT
        ):
            raise ValueError(
                "selected-action license compilation requires a valid "
                "contribution proof bound"
            )
        selected_license_bound = (
            root_count * NUM_CLASSIFIERS * selected_license_contribution_count
        )
        if license_capacity < selected_license_bound:
            raise ValueError(
                "selected-action license capacity cannot cover every semantic root"
            )
    root_axis = jnp.arange(root_count, dtype=jnp.int16)
    classifier_axis = jnp.arange(NUM_CLASSIFIERS, dtype=jnp.int8)
    root_ids = jnp.broadcast_to(
        root_axis[:, None, None, None],
        root_opportunities.valid.shape,
    )
    classifiers = jnp.broadcast_to(
        classifier_axis[None, None, :, None],
        root_opportunities.valid.shape,
    )
    if selected_action_id is not None:
        retained_action_by_root = jnp.where(
            historical_root,
            roots.accepted_action_id,
            selected_action_id,
        ).astype(jnp.int16)
        actions = jnp.broadcast_to(
            retained_action_by_root[:, None, None, None],
            root_opportunities.valid.shape,
        )
    else:
        actions = jnp.broadcast_to(
            action_axis[None, None, None, :],
            root_opportunities.valid.shape,
        )
    opportunity_source_transition = root_opportunities.source_transition_index.reshape(
        -1
    )
    safe_opportunity_source = jnp.clip(
        opportunity_source_transition,
        0,
        MAX_TRANSITIONS - 1,
    )
    opportunity_source_id = source_by_transition[safe_opportunity_source]
    source_dependency_resolved = (opportunity_source_transition < 0) | (
        (opportunity_source_transition < MAX_TRANSITIONS) & (opportunity_source_id >= 0)
    )
    opportunity_required_count = root_opportunities.required_source_count.reshape(-1)
    opportunity_required_transition = (
        root_opportunities.required_source_transition_indices.reshape(
            -1,
            MAX_HAND_SIZE,
        )
    )
    required_slot_axis = jnp.arange(MAX_HAND_SIZE, dtype=jnp.int32)
    required_slot = required_slot_axis[None, :] < opportunity_required_count[:, None]
    safe_required_transition = jnp.clip(
        opportunity_required_transition,
        0,
        MAX_TRANSITIONS - 1,
    )
    opportunity_required_source_ids = source_by_transition[safe_required_transition]
    required_dependencies_resolved = (
        (opportunity_required_count >= 0)
        & (opportunity_required_count <= MAX_HAND_SIZE)
        & jnp.all(
            ~required_slot
            | (
                (opportunity_required_transition >= 0)
                & (opportunity_required_transition < MAX_TRANSITIONS)
                & (opportunity_required_source_ids >= 0)
            ),
            axis=1,
        )
    )
    flat_valid = (
        root_opportunities.valid.reshape(-1)
        & source_dependency_resolved
        & required_dependencies_resolved
    )
    license_count = jnp.sum(flat_valid, dtype=jnp.int32)
    packed = jnp.nonzero(
        flat_valid,
        size=license_capacity,
        fill_value=0,
    )[0]
    license_axis = jnp.arange(license_capacity, dtype=jnp.int32)
    license_valid = license_axis < license_count
    packed_root_id = root_ids.reshape(-1)[packed]
    packed_source_transition = opportunity_source_transition[packed]
    packed_source_id = opportunity_source_id[packed]
    licenses = compilation.program.action_licenses.replace(
        count=license_count,
        valid=license_valid,
        positive=jnp.where(
            license_valid,
            root_opportunities.positive.reshape(-1)[packed],
            False,
        ),
        root_boundary=jnp.where(
            license_valid,
            roots.root_boundary[packed_root_id],
            jnp.asarray(-1, dtype=jnp.int16),
        ),
        action_id=jnp.where(
            license_valid,
            actions.reshape(-1)[packed],
            jnp.asarray(-1, dtype=jnp.int16),
        ).astype(jnp.int8),
        classifier_id=jnp.where(
            license_valid,
            classifiers.reshape(-1)[packed],
            jnp.asarray(-1, dtype=jnp.int8),
        ),
        decision_id=jnp.where(
            license_valid,
            root_opportunities.decision_id.reshape(-1)[packed],
            -1,
        ),
        guard_id=jnp.where(
            license_valid,
            root_opportunities.guard_id.reshape(-1)[packed],
            -1,
        ),
        source_id=jnp.where(
            license_valid & (packed_source_transition >= 0),
            packed_source_id,
            -1,
        ),
        required_source_count=jnp.where(
            license_valid,
            opportunity_required_count[packed],
            0,
        ),
        required_source_ids=jnp.where(
            license_valid[:, None]
            & (required_slot_axis[None, :] < opportunity_required_count[packed, None]),
            opportunity_required_source_ids[packed],
            -1,
        ),
        physical_predicate_count=jnp.where(
            license_valid,
            root_opportunities.physical_predicate_count.reshape(-1)[packed],
            0,
        ),
        physical_card_ids=jnp.where(
            license_valid[:, None],
            root_opportunities.physical_card_ids.reshape(
                -1,
                MAX_HAND_SIZE,
            )[packed],
            -1,
        ),
        physical_identity_masks=jnp.where(
            license_valid[:, None],
            root_opportunities.physical_identity_masks.reshape(
                -1,
                MAX_HAND_SIZE,
            )[packed],
            jnp.uint32(0),
        ),
        kind=jnp.where(
            license_valid,
            root_opportunities.kind.reshape(-1)[packed],
            jnp.uint8(0),
        ),
    )
    resolved_opportunity_valid = flat_valid.reshape(root_opportunities.valid.shape)
    license_count_by_root = jnp.sum(
        resolved_opportunity_valid,
        axis=(1, 2, 3),
        dtype=jnp.int32,
    )
    license_end = jnp.cumsum(license_count_by_root, dtype=jnp.int32)
    roots = roots.replace(
        license_start=license_end - license_count_by_root,
        license_count=license_count_by_root,
    )
    program = compilation.program.replace(
        action_licenses=licenses,
        sources=sources,
    )
    return CompiledMultiRootSemantics(
        program=program,
        roots=roots,
        root_legal_action_mask=root_legal_action_mask,
        root_source_transition_mask=root_source_transition_mask,
    )


def _response_license_source_values(
    *,
    archive,
    request,
    result,
    semantic_actor,
    connection_source_values,
    obligation_source_values,
    missing_value,
    action_ids: jnp.ndarray | None = None,
) -> jnp.ndarray:
    """Return the unique source value for the requested classifier/actions."""

    action_axis = (
        jnp.arange(MAX_ACTIONS, dtype=jnp.int32)
        if action_ids is None
        else action_ids.astype(jnp.int32)
    )
    selected_play_slot = action_axis - archive.hand_size.astype(jnp.int32)
    selected_is_play = (selected_play_slot >= 0) & (
        selected_play_slot < archive.hand_size.astype(jnp.int32)
    )
    selected_action_card = archive.hand_card_ids[
        request.target_boundary,
        semantic_actor,
        jnp.clip(selected_play_slot, 0, MAX_HAND_SIZE - 1),
    ]
    connection_support = (
        selected_is_play[:, None]
        & result.play_connections.valid[None, :]
        & (connection_source_values[None, :] >= 0)
        & (
            result.play_connections.focus_card_id[None, :]
            == selected_action_card[:, None]
        )
    )
    candidate_axis = jnp.arange(MAX_HAND_SIZE, dtype=jnp.int32)
    obligation_candidate_valid = (
        candidate_axis[None, :] < result.obligations.candidate_count[:, None]
    )
    obligation_support = (
        selected_is_play[:, None]
        & result.obligations.valid[None, :]
        & (obligation_source_values[None, :] >= 0)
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
    response_support = jnp.stack(
        (
            connection_support,
            prompt_support,
            finesse_support,
        )
    )
    response_source_values = jnp.stack(
        (
            jnp.broadcast_to(connection_source_values, connection_support.shape),
            jnp.broadcast_to(obligation_source_values, prompt_support.shape),
            jnp.broadcast_to(obligation_source_values, finesse_support.shape),
        )
    )
    response_support_count = jnp.sum(response_support, axis=2, dtype=jnp.int32)
    response_source_value = jnp.min(
        jnp.where(response_support, response_source_values, missing_value),
        axis=2,
    )
    unique_source = jnp.where(
        response_support_count == 1,
        response_source_value,
        -1,
    )
    dense = jnp.full(
        (NUM_CLASSIFIERS, action_axis.shape[0]),
        -1,
        dtype=unique_source.dtype,
    )
    dense = dense.at[int(Classifier.PLAY_RESPONSE)].set(unique_source[0])
    dense = dense.at[int(Classifier.PROMPT_RESPONSE)].set(unique_source[1])
    return dense.at[int(Classifier.FINESSE_RESPONSE)].set(unique_source[2])


@struct.dataclass
class ActionLicenseOpportunities:
    """Dense canonical Follow/Violation rows before fixed-prefix packing.

    The leading axis contains bounded assertion/retraction contributions,
    followed by classifier and Canonical Action. Current-root and
    historical-root compilation both consume this exact carrier.
    """

    valid: jnp.ndarray
    positive: jnp.ndarray
    kind: jnp.ndarray
    decision_id: jnp.ndarray
    guard_id: jnp.ndarray
    source_transition_index: jnp.ndarray
    required_source_count: jnp.ndarray
    required_source_transition_indices: jnp.ndarray
    physical_predicate_count: jnp.ndarray
    physical_card_ids: jnp.ndarray
    physical_identity_masks: jnp.ndarray


def _compile_boundary_zero_action_license_opportunities(
    result: HSMResult,
    *,
    retained_action_id: jnp.ndarray | None = None,
) -> ActionLicenseOpportunities:
    """Compile current-root classifications without historical source logic."""

    classification = result.action_classification
    if retained_action_id is None:
        rule_follow = classification.rule_follow_mask
        rule_violation = classification.rule_violation_mask
    else:
        safe_retained_action = jnp.clip(retained_action_id, 0, MAX_ACTIONS - 1)
        rule_follow = lax.dynamic_index_in_dim(
            classification.rule_follow_mask,
            safe_retained_action,
            axis=1,
            keepdims=True,
        )
        rule_violation = lax.dynamic_index_in_dim(
            classification.rule_violation_mask,
            safe_retained_action,
            axis=1,
            keepdims=True,
        )
    shape = (_LICENSE_CONTRIBUTION_COUNT,) + rule_follow.shape
    valid = (
        jnp.zeros(shape, dtype=jnp.bool_)
        .at[0]
        .set(rule_follow)
        .at[1]
        .set(rule_violation)
    )
    references = jnp.full(shape, -1, dtype=jnp.int32)
    opportunities = ActionLicenseOpportunities(
        valid=valid,
        positive=valid,
        kind=jnp.broadcast_to(
            jnp.asarray(
                (int(LicenseKind.FOLLOW),)
                + (int(LicenseKind.VIOLATION),) * (_LICENSE_CONTRIBUTION_COUNT - 1),
                dtype=jnp.uint8,
            )[:, None, None],
            shape,
        ),
        decision_id=references,
        guard_id=references,
        source_transition_index=references.astype(jnp.int16),
        required_source_count=jnp.zeros(shape, dtype=jnp.int32),
        required_source_transition_indices=jnp.full(
            shape + (MAX_HAND_SIZE,),
            -1,
            dtype=jnp.int16,
        ),
        physical_predicate_count=jnp.zeros(shape, dtype=jnp.int32),
        physical_card_ids=jnp.full(
            shape + (MAX_HAND_SIZE,),
            -1,
            dtype=jnp.int32,
        ),
        physical_identity_masks=jnp.zeros(
            shape + (MAX_HAND_SIZE,),
            dtype=jnp.uint32,
        ),
    )
    return opportunities


def _compile_action_license_opportunities(
    archive: ObserverReplayProjection,
    request: HSMEvaluationRequest,
    result: HSMResult,
    acting_player: jnp.ndarray,
    *,
    retained_action_id: jnp.ndarray | None = None,
) -> ActionLicenseOpportunities:
    """Compile exact action licenses for one semantic root.

    The selected outer observer determines the surviving physical domains, but
    the historical actor interprets the action in each such world. Ordinary
    projected rule rows and hindsight physical predicates are emitted through
    this one canonical compiler.
    """

    transition = request.target_boundary.astype(jnp.int32)
    action_id = _accepted_transition_action_id(archive, transition)
    kind = archive.transition_action_kind[transition]
    clue = (kind == int(ActionKind.REVEAL_COLOR)) | (
        kind == int(ActionKind.REVEAL_RANK)
    )
    hindsight_visible = transition < request.evidence_boundary
    focus_card = archive.focus_card_id[transition].astype(jnp.int32)
    safe_focus_card = jnp.clip(focus_card, 0, MAX_CARDS - 1)
    domain = archive.card_identity_mask[safe_focus_card]
    identity_axis = jnp.arange(NUM_IDENTITIES, dtype=jnp.int32)
    identity_bits = jnp.left_shift(jnp.uint32(1), identity_axis.astype(jnp.uint32))
    colors = identity_axis // 5
    ranks = identity_axis % 5
    fireworks = archive.fireworks[transition]
    ready = fireworks[colors] == ranks

    hand = archive.hand_card_ids[
        transition,
        archive.transition_target_player[transition].astype(jnp.int32),
    ]
    safe_hand = jnp.clip(hand, 0, MAX_CARDS - 1)
    prior_touch = jnp.any(
        archive.touched_card_mask
        & (
            jnp.arange(MAX_TRANSITIONS, dtype=jnp.int16)[:, None]
            < transition.astype(jnp.int16)
        ),
        axis=0,
    )
    slot_axis = jnp.arange(MAX_HAND_SIZE, dtype=jnp.int32)
    chop_slot = jnp.min(
        jnp.where((hand >= 0) & ~prior_touch[safe_hand], slot_axis, MAX_HAND_SIZE)
    )
    focus_slot = archive.card_slot[transition, safe_focus_card].astype(jnp.int32)
    focus_on_chop = focus_slot == chop_slot
    clue_value = archive.transition_clue_value[transition].astype(jnp.int32)
    is_color = archive.transition_clue_is_color[transition]
    remaining_copies = _COPY_COUNTS[identity_axis] - archive.discard_counts[
        transition, identity_axis
    ].astype(jnp.uint8)
    critical = remaining_copies == 1
    five_save = focus_on_chop & ~is_color & (clue_value == 4) & (ranks == 4) & ~ready
    critical_save = focus_on_chop & critical & (ranks != 4) & ~ready
    visible_hands = archive.hand_card_ids[transition]
    visible_safe = jnp.clip(visible_hands, 0, MAX_CARDS - 1)
    visible_domains = archive.card_identity_mask[visible_safe]
    visible_to_actor = (visible_hands >= 0) & (
        jnp.arange(MAX_PLAYERS, dtype=jnp.int8)[:, None] != acting_player
    )
    matching_visible = visible_to_actor[None, :, :] & (
        visible_domains[None, :, :] == identity_bits[:, None, None]
    )
    visible_focus_copies = jnp.sum(matching_visible, axis=(1, 2))
    visible_previously_touched = prior_touch[visible_safe] & (visible_hands >= 0)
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
        & (ranks == 1)
        & ~critical
        & (fireworks[colors] < 1)
        & ordinary_two_eligible
    )
    connection_is_current_focus = (
        result.play_connections.valid
        & (result.play_connections.source_transition_index == transition)
        & (result.play_connections.focus_card_id == focus_card)
    )
    waiting_identity_mask = jnp.bitwise_or.reduce(
        jnp.where(
            connection_is_current_focus,
            result.play_connections.focus_identity_mask,
            jnp.uint32(0),
        )
    )
    waiting_play = (waiting_identity_mask & identity_bits) != 0
    peer_meaning = ready | waiting_play | five_save | two_save | critical_save
    follow_domain = domain & jnp.bitwise_or.reduce(
        jnp.where(peer_meaning, identity_bits, jnp.uint32(0))
    )
    violation_domain = domain & ~follow_domain

    recipient = archive.transition_target_player[transition].astype(jnp.int32)
    literal_recipient_masks = _literal_identity_masks_for_observer(
        archive,
        transition,
        recipient.astype(jnp.int8),
    )
    trash_identity_mask = _trash_identity_mask(fireworks)
    known_trash = (
        (hand >= 0)
        & (literal_recipient_masks[safe_hand] != 0)
        & ((literal_recipient_masks[safe_hand] & ~trash_identity_mask) == 0)
    )
    recipient_has_known_trash = jnp.any(known_trash)
    protected_play = ready & (visible_focus_copies == 1)
    save_identity = (
        focus_on_chop
        & ~recipient_has_known_trash
        & (five_save | two_save | critical_save | protected_play)
    )
    save_domain = domain & jnp.bitwise_or.reduce(
        jnp.where(save_identity, identity_bits, jnp.uint32(0))
    )
    focus_not_save_domain = follow_domain & ~save_domain

    touched_now = (hand >= 0) & archive.touched_card_mask[transition, safe_hand]
    newly_touched = touched_now & ~prior_touch[safe_hand]
    side_new = newly_touched & (hand != focus_card)
    hand_domains = archive.card_identity_mask[safe_hand]
    ready_source_by_card = _historical_unambiguous_ready_play_source_transition(
        archive,
        request.target_boundary,
        jnp.zeros((MAX_TRANSITIONS,), dtype=jnp.bool_),
    )
    card_axis = jnp.arange(MAX_CARDS, dtype=jnp.int32)
    card_domains = archive.card_identity_mask
    card_in_hand = archive.card_zone[transition] == int(CardZone.HAND)
    card_owner = archive.card_owner_seat[transition]
    recipient_observes_identity = (
        card_owner[None, :] != recipient.astype(jnp.int8)
    ) | (literal_recipient_masks[None, :] == identity_bits[:, None])
    supported_identity_available = jnp.any(
        (ready_source_by_card[None, :] >= 0)
        & card_in_hand[None, :]
        & recipient_observes_identity
        & ((card_domains[None, :] & identity_bits[:, None]) != 0)
        & (card_axis[None, :] != focus_card),
        axis=1,
    )
    needed_lower = (
        (colors[:, None] == colors[None, :])
        & (ranks[None, :] >= fireworks[colors][:, None])
        & (ranks[None, :] < ranks[:, None])
    )
    future_supported_identity = jnp.all(
        supported_identity_available[None, :] | ~needed_lower,
        axis=1,
    )
    future_identity_mask = jnp.bitwise_or.reduce(
        jnp.where(
            future_supported_identity,
            identity_bits,
            jnp.uint32(0),
        )
    )
    side_supported_identity_mask = trash_identity_mask | future_identity_mask
    side_supported_masks = hand_domains & side_supported_identity_mask
    side_unsupported_masks = hand_domains & ~side_supported_identity_mask

    active = (
        clue
        & hindsight_visible
        & (focus_card >= 0)
        & (action_id >= 0)
        & (acting_player == archive.transition_actor[transition])
    )
    safe_action = jnp.clip(action_id, 0, MAX_ACTIONS - 1)
    classification = result.action_classification
    if retained_action_id is None:
        rule_follow = classification.rule_follow_mask
        rule_violation = classification.rule_violation_mask
        opportunity_action_id = safe_action
        override_active = active
        response_action_ids = None
    else:
        safe_retained_action = jnp.clip(retained_action_id, 0, MAX_ACTIONS - 1)
        rule_follow = lax.dynamic_index_in_dim(
            classification.rule_follow_mask,
            safe_retained_action,
            axis=1,
            keepdims=True,
        )
        rule_violation = lax.dynamic_index_in_dim(
            classification.rule_violation_mask,
            safe_retained_action,
            axis=1,
            keepdims=True,
        )
        opportunity_action_id = jnp.asarray(0, dtype=jnp.int32)
        override_active = active & (safe_retained_action == safe_action)
        response_action_ids = jnp.reshape(safe_retained_action, (1,))
    projected_good_touch_violation = lax.dynamic_index_in_dim(
        rule_violation[int(Classifier.GOOD_TOUCH)],
        opportunity_action_id,
        axis=0,
        keepdims=False,
    )
    rule_override = jnp.zeros(rule_follow.shape, dtype=jnp.bool_)
    rule_override = rule_override.at[
        int(Classifier.FOCUSED_CLUE), opportunity_action_id
    ].set(override_active)
    follow_predicate = jnp.zeros_like(rule_override, dtype=jnp.uint32)
    violation_predicate = jnp.zeros_like(rule_override, dtype=jnp.uint32)
    follow_predicate = follow_predicate.at[
        int(Classifier.FOCUSED_CLUE), opportunity_action_id
    ].set(jnp.where(override_active, follow_domain, jnp.uint32(0)))
    violation_predicate = violation_predicate.at[
        int(Classifier.FOCUSED_CLUE), opportunity_action_id
    ].set(jnp.where(override_active, violation_domain, jnp.uint32(0)))
    follow_valid = jnp.where(
        rule_override,
        follow_predicate != 0,
        rule_follow,
    )
    violation_valid = jnp.where(
        rule_override,
        violation_predicate != 0,
        rule_violation,
    )
    valid = (
        jnp.zeros(
            (_LICENSE_CONTRIBUTION_COUNT,) + follow_valid.shape,
            dtype=jnp.bool_,
        )
        .at[0]
        .set(follow_valid)
        .at[1]
        .set(violation_valid)
    )
    physical_predicate_count = (
        jnp.zeros(valid.shape, dtype=jnp.int32)
        .at[0]
        .set(rule_override & (follow_predicate != 0))
        .at[1]
        .set(rule_override & (violation_predicate != 0))
    )
    physical_card_ids = jnp.full(
        valid.shape + (MAX_HAND_SIZE,),
        -1,
        dtype=jnp.int32,
    )
    physical_card_ids = physical_card_ids.at[0, :, :, 0].set(
        jnp.where(rule_override, focus_card, -1)
    )
    physical_card_ids = physical_card_ids.at[1, :, :, 0].set(
        jnp.where(rule_override, focus_card, -1)
    )
    physical_identity_masks = jnp.zeros(
        valid.shape + (MAX_HAND_SIZE,),
        dtype=jnp.uint32,
    )
    physical_identity_masks = physical_identity_masks.at[0, :, :, 0].set(
        follow_predicate
    )
    physical_identity_masks = physical_identity_masks.at[1, :, :, 0].set(
        violation_predicate
    )
    side_count = jnp.sum(side_new, dtype=jnp.int32)
    side_positions = jnp.cumsum(side_new.astype(jnp.int32))
    follow_clause_card_ids = (
        jnp.full((MAX_HAND_SIZE,), -1, dtype=jnp.int32)
        .at[0]
        .set(focus_card)
        .at[jnp.where(side_new, side_positions, MAX_HAND_SIZE)]
        .set(hand, mode="drop")
    )
    follow_clause_identity_masks = (
        jnp.zeros((MAX_HAND_SIZE,), dtype=jnp.uint32)
        .at[0]
        .set(follow_domain)
        .at[jnp.where(side_new, side_positions, MAX_HAND_SIZE)]
        .set(side_supported_masks, mode="drop")
    )
    every_side_has_supported_identity = jnp.all(~side_new | (side_supported_masks != 0))
    correlated_bad_touch = (
        projected_good_touch_violation
        & (follow_domain != 0)
        & every_side_has_supported_identity
    )
    correlated_violation_domain = jnp.where(
        correlated_bad_touch,
        focus_not_save_domain,
        jnp.uint32(0),
    )
    good_touch_clause_valid = (
        jnp.zeros((_LICENSE_CONTRIBUTION_COUNT,), dtype=jnp.bool_)
        .at[0]
        .set(
            active
            & (follow_domain != 0)
            & every_side_has_supported_identity
            & ~correlated_bad_touch
        )
        .at[1]
        .set(
            active
            & ((violation_domain != 0) | (correlated_violation_domain != 0))
        )
        .at[2 + slot_axis]
        .set(
            active
            & side_new
            & (focus_not_save_domain != 0)
            & (side_unsupported_masks != 0)
        )
    )
    good_touch_predicate_count = (
        jnp.zeros((_LICENSE_CONTRIBUTION_COUNT,), dtype=jnp.int32)
        .at[0]
        .set(1 + side_count)
        .at[1]
        .set(1)
        .at[2 + slot_axis]
        .set(2)
    )
    good_touch_card_ids = jnp.full(
        (_LICENSE_CONTRIBUTION_COUNT, MAX_HAND_SIZE),
        -1,
        dtype=jnp.int32,
    )
    good_touch_card_ids = good_touch_card_ids.at[0].set(follow_clause_card_ids)
    good_touch_card_ids = good_touch_card_ids.at[1, 0].set(focus_card)
    good_touch_card_ids = good_touch_card_ids.at[2 + slot_axis, 0].set(focus_card)
    good_touch_card_ids = good_touch_card_ids.at[2 + slot_axis, 1].set(hand)
    good_touch_identity_masks = jnp.zeros(
        (_LICENSE_CONTRIBUTION_COUNT, MAX_HAND_SIZE),
        dtype=jnp.uint32,
    )
    good_touch_identity_masks = good_touch_identity_masks.at[0].set(
        follow_clause_identity_masks
    )
    good_touch_identity_masks = good_touch_identity_masks.at[1, 0].set(
        violation_domain | correlated_violation_domain
    )
    good_touch_identity_masks = good_touch_identity_masks.at[2 + slot_axis, 0].set(
        focus_not_save_domain
    )
    good_touch_identity_masks = good_touch_identity_masks.at[2 + slot_axis, 1].set(
        side_unsupported_masks
    )
    good_touch_classifier = int(Classifier.GOOD_TOUCH)
    valid = valid.at[:, good_touch_classifier, opportunity_action_id].set(
        jnp.where(
            override_active,
            good_touch_clause_valid,
            valid[:, good_touch_classifier, opportunity_action_id],
        )
    )
    physical_predicate_count = physical_predicate_count.at[
        :, good_touch_classifier, opportunity_action_id
    ].set(
        jnp.where(
            override_active,
            jnp.where(good_touch_clause_valid, good_touch_predicate_count, 0),
            physical_predicate_count[:, good_touch_classifier, opportunity_action_id],
        )
    )
    physical_card_ids = physical_card_ids.at[
        :, good_touch_classifier, opportunity_action_id
    ].set(
        jnp.where(
            override_active & good_touch_clause_valid[:, None],
            good_touch_card_ids,
            physical_card_ids[:, good_touch_classifier, opportunity_action_id],
        )
    )
    physical_identity_masks = physical_identity_masks.at[
        :, good_touch_classifier, opportunity_action_id
    ].set(
        jnp.where(
            override_active & good_touch_clause_valid[:, None],
            good_touch_identity_masks,
            physical_identity_masks[:, good_touch_classifier, opportunity_action_id],
        )
    )
    response_source_transition = _response_license_source_values(
        archive=archive,
        request=request,
        result=result,
        semantic_actor=acting_player,
        connection_source_values=result.play_connections.source_transition_index,
        obligation_source_values=result.obligations.source_transition_index,
        missing_value=MAX_TRANSITIONS,
        action_ids=response_action_ids,
    ).astype(jnp.int16)
    focused_play = classification.focused_meaning_mask[:, int(FocusedMeaning.PLAY)]
    connection_action_ids = jnp.nonzero(
        focused_play,
        size=result.play_connections.valid.size,
        fill_value=0,
    )[0]
    connection_axis = jnp.arange(
        result.play_connections.valid.size,
        dtype=jnp.int32,
    )
    current_connection = (
        result.play_connections.valid
        & (result.play_connections.source_transition_index == request.target_boundary)
        & (connection_axis < jnp.sum(focused_play, dtype=jnp.int32))
    )
    prerequisite_axis = jnp.arange(
        result.play_connections.prerequisite_card_ids.shape[1],
        dtype=jnp.int32,
    )
    prerequisite_valid = current_connection[:, None] & (
        prerequisite_axis[None, :] < result.play_connections.prerequisite_count[:, None]
    )
    prerequisite_cards = jnp.clip(
        result.play_connections.prerequisite_card_ids,
        0,
        MAX_CARDS - 1,
    )
    prerequisite_sources = ready_source_by_card[prerequisite_cards]
    every_prerequisite_has_source = jnp.all(
        ~prerequisite_valid | (prerequisite_sources >= 0),
        axis=1,
    )
    connection_dependency_count = jnp.where(
        current_connection
        & (result.play_connections.prerequisite_count > 0)
        & every_prerequisite_has_source,
        result.play_connections.prerequisite_count,
        0,
    ).astype(jnp.int32)
    # The public connection carrier uses a MAX_CARDS-wide storage matrix, but
    # a Hanabi Play path has at most four lower-rank prerequisites. Action
    # Licenses therefore retain only their MAX_HAND_SIZE bounded prefix.
    connection_dependencies = jnp.where(
        prerequisite_valid & every_prerequisite_has_source[:, None],
        prerequisite_sources,
        jnp.int16(-1),
    )[:, :MAX_HAND_SIZE]
    if retained_action_id is None:
        dependency_actions = jnp.where(
            current_connection,
            connection_action_ids,
            MAX_ACTIONS,
        )
        opportunity_action_count = MAX_ACTIONS
        waiting_play = classification.semantic_evidence_mask[
            :, int(EvidenceFlag.PLAY_WAITING)
        ]
    else:
        selected_connection = current_connection & (
            connection_action_ids == safe_retained_action
        )
        dependency_actions = jnp.where(selected_connection, 0, 1)
        opportunity_action_count = 1
        waiting_play = lax.dynamic_index_in_dim(
            classification.semantic_evidence_mask[:, int(EvidenceFlag.PLAY_WAITING)],
            safe_retained_action,
            axis=0,
            keepdims=True,
        )
    action_dependency_count = (
        jnp.zeros((opportunity_action_count,), dtype=jnp.int32)
        .at[dependency_actions]
        .set(connection_dependency_count, mode="drop")
    )
    action_dependencies = (
        jnp.full(
            (opportunity_action_count, MAX_HAND_SIZE),
            -1,
            dtype=jnp.int16,
        )
        .at[dependency_actions]
        .set(connection_dependencies, mode="drop")
    )
    dependent_waiting = waiting_play & (action_dependency_count > 0)

    source_transition_index = jnp.broadcast_to(
        response_source_transition[None, :, :],
        valid.shape,
    )
    source_transition_index = source_transition_index.at[
        0, int(Classifier.FOCUSED_CLUE)
    ].set(
        jnp.where(
            dependent_waiting,
            jnp.int16(-1),
            source_transition_index[0, int(Classifier.FOCUSED_CLUE)],
        )
    )
    required_source_count = jnp.zeros(valid.shape, dtype=jnp.int32)
    required_source_count = required_source_count.at[
        0, int(Classifier.FOCUSED_CLUE)
    ].set(jnp.where(dependent_waiting, action_dependency_count, 0))
    required_source_count = required_source_count.at[
        3, int(Classifier.FOCUSED_CLUE)
    ].set(jnp.where(dependent_waiting, action_dependency_count, 0))
    required_source_transition_indices = jnp.full(
        valid.shape + (MAX_HAND_SIZE,),
        -1,
        dtype=jnp.int16,
    )
    required_dependencies = jnp.where(
        dependent_waiting[:, None],
        action_dependencies,
        jnp.int16(-1),
    )
    required_source_transition_indices = required_source_transition_indices.at[
        0, int(Classifier.FOCUSED_CLUE)
    ].set(required_dependencies)
    required_source_transition_indices = required_source_transition_indices.at[
        3, int(Classifier.FOCUSED_CLUE)
    ].set(required_dependencies)
    # A waiting interpretation occupies exactly the physical worlds covered by
    # its Follow row. Assert a root-local Violation over those same worlds and
    # retract it only while every prerequisite Source remains active. This is
    # separate from the ordinary Violation row, which can cover other physical
    # identities at the same root.
    fallback_violation = dependent_waiting & follow_valid[int(Classifier.FOCUSED_CLUE)]
    valid = valid.at[2, int(Classifier.FOCUSED_CLUE)].set(fallback_violation)
    valid = valid.at[3, int(Classifier.FOCUSED_CLUE)].set(fallback_violation)
    positive = valid.at[3, int(Classifier.FOCUSED_CLUE)].set(False)
    source_transition_index = source_transition_index.at[
        2:4, int(Classifier.FOCUSED_CLUE)
    ].set(jnp.int16(-1))
    physical_predicate_count = physical_predicate_count.at[
        2, int(Classifier.FOCUSED_CLUE)
    ].set(
        jnp.where(
            fallback_violation,
            physical_predicate_count[0, int(Classifier.FOCUSED_CLUE)],
            0,
        )
    )
    physical_predicate_count = physical_predicate_count.at[
        3, int(Classifier.FOCUSED_CLUE)
    ].set(
        jnp.where(
            fallback_violation,
            physical_predicate_count[0, int(Classifier.FOCUSED_CLUE)],
            0,
        )
    )
    physical_card_ids = physical_card_ids.at[2, int(Classifier.FOCUSED_CLUE)].set(
        jnp.where(
            fallback_violation[:, None],
            physical_card_ids[0, int(Classifier.FOCUSED_CLUE)],
            -1,
        )
    )
    physical_card_ids = physical_card_ids.at[3, int(Classifier.FOCUSED_CLUE)].set(
        jnp.where(
            fallback_violation[:, None],
            physical_card_ids[0, int(Classifier.FOCUSED_CLUE)],
            -1,
        )
    )
    physical_identity_masks = physical_identity_masks.at[
        2, int(Classifier.FOCUSED_CLUE)
    ].set(
        jnp.where(
            fallback_violation[:, None],
            physical_identity_masks[0, int(Classifier.FOCUSED_CLUE)],
            jnp.uint32(0),
        )
    )
    physical_identity_masks = physical_identity_masks.at[
        3, int(Classifier.FOCUSED_CLUE)
    ].set(
        jnp.where(
            fallback_violation[:, None],
            physical_identity_masks[0, int(Classifier.FOCUSED_CLUE)],
            jnp.uint32(0),
        )
    )
    reference_padding = jnp.full(valid.shape, -1, dtype=jnp.int32)
    return ActionLicenseOpportunities(
        valid=valid,
        positive=positive,
        kind=jnp.broadcast_to(
            jnp.asarray(
                (int(LicenseKind.FOLLOW),)
                + (int(LicenseKind.VIOLATION),) * (_LICENSE_CONTRIBUTION_COUNT - 1),
                dtype=jnp.uint8,
            )[:, None, None],
            valid.shape,
        ),
        decision_id=reference_padding,
        guard_id=reference_padding,
        source_transition_index=source_transition_index,
        required_source_count=required_source_count,
        required_source_transition_indices=required_source_transition_indices,
        physical_predicate_count=physical_predicate_count,
        physical_card_ids=physical_card_ids,
        physical_identity_masks=physical_identity_masks,
    )


def _compact_action_licenses(
    licenses: ActionLicenseTable,
    selected_rows: jnp.ndarray,
    *,
    capacity: int | None = None,
    physical_predicate_width: int | None = None,
) -> ActionLicenseTable:
    """Pack selected canonical Action License rows into one valid prefix."""

    source_capacity = licenses.valid.shape[0]
    capacity = source_capacity if capacity is None else capacity
    physical_predicate_width = (
        licenses.physical_card_ids.shape[1]
        if physical_predicate_width is None
        else physical_predicate_width
    )
    if not 0 < capacity <= source_capacity:
        raise ValueError("Action License compaction capacity is invalid")
    if not 0 < physical_predicate_width <= licenses.physical_card_ids.shape[1]:
        raise ValueError("physical predicate width is invalid")
    selected_count = jnp.sum(selected_rows, dtype=jnp.int32)
    count = jnp.minimum(selected_count, capacity)
    packed = jnp.nonzero(selected_rows, size=capacity, fill_value=0)[0]
    axis = jnp.arange(capacity, dtype=jnp.int32)
    valid = axis < count
    return licenses.replace(
        count=count,
        valid=valid,
        positive=jnp.where(valid, licenses.positive[packed], False),
        root_boundary=jnp.where(
            valid,
            licenses.root_boundary[packed],
            jnp.asarray(-1, dtype=jnp.int16),
        ),
        action_id=jnp.where(valid, licenses.action_id[packed], -1),
        classifier_id=jnp.where(valid, licenses.classifier_id[packed], -1),
        decision_id=jnp.where(valid, licenses.decision_id[packed], -1),
        guard_id=jnp.where(valid, licenses.guard_id[packed], -1),
        source_id=jnp.where(valid, licenses.source_id[packed], -1),
        required_source_count=jnp.where(
            valid,
            licenses.required_source_count[packed],
            0,
        ),
        required_source_ids=jnp.where(
            valid[:, None],
            licenses.required_source_ids[packed],
            -1,
        ),
        physical_predicate_count=jnp.where(
            valid,
            licenses.physical_predicate_count[packed],
            0,
        ),
        physical_card_ids=jnp.where(
            valid[:, None],
            licenses.physical_card_ids[
                packed,
                :physical_predicate_width,
            ],
            -1,
        ),
        physical_identity_masks=jnp.where(
            valid[:, None],
            licenses.physical_identity_masks[
                packed,
                :physical_predicate_width,
            ],
            jnp.uint32(0),
        ),
        kind=jnp.where(valid, licenses.kind[packed], 0).astype(jnp.uint8),
    )


def _compact_public_application_axis(
    outputs: OutputContributionTable,
    diagnosis_application_active: jnp.ndarray,
    diagnosis_valid: jnp.ndarray,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Map sparse internal output rows onto the frozen public application axis.

    The generated program owns a topology-sized Output Contribution table whose
    padding can be much wider than the public diagnostic declaration axis.
    Only compiler-declared Convention Applications belong in the public
    contract.  This function packs those rows in canonical internal row order,
    preserves each diagnosis' correlated Boolean assignment, and reports
    overflow rather than silently truncating declarations.

    Args:
        outputs: Internal compiler-owned Output Contribution table.
        diagnosis_application_active: Exact application assignments on the
            internal output row axis.
        diagnosis_valid: Valid exact diagnosis rows.

    Returns:
        Packed internal row IDs, public validity, correlated applicability, and
        a scalar sticky public-capacity overflow flag.

    Raises:
        ValueError: If the exact application matrix is not aligned with the
            compiler-owned internal output table.
    """

    if diagnosis_application_active.ndim != 2 or (
        diagnosis_application_active.shape[1] != outputs.valid.shape[0]
    ):
        raise ValueError(
            "exact application assignments must align with internal output rows"
        )
    if diagnosis_valid.shape != (diagnosis_application_active.shape[0],):
        raise ValueError("diagnosis validity must align with exact diagnosis rows")

    declared = (
        outputs.valid
        & (outputs.application_rule_id > 0)
        & (outputs.source_transition_index >= 0)
        & (outputs.source_id >= 0)
    )
    declared_count = jnp.sum(declared, dtype=jnp.int32)
    packed_rows = jnp.nonzero(
        declared,
        size=MAX_DIAGNOSTIC_OUTPUTS,
        fill_value=0,
    )[0]
    public_axis = jnp.arange(MAX_DIAGNOSTIC_OUTPUTS, dtype=jnp.int32)
    public_row_valid = public_axis < declared_count
    application_valid = diagnosis_valid[:, None] & public_row_valid[None, :]
    application_active = (
        application_valid & diagnosis_application_active[:, packed_rows]
    )
    return (
        packed_rows,
        application_valid,
        application_active,
        declared_count > MAX_DIAGNOSTIC_OUTPUTS,
    )


def _mask_invalid_projected_rows(tree, padding, row_valid):
    """Replace every invalid projected carrier row with canonical padding.

    Projection can make a connection or obligation invalid even though its
    base semantic carrier was valid. Replacing only the validity bit and
    identity masks would leave source, provenance, focus, count, and child
    metadata behind on an invalid row. The host contract correctly rejects
    that state, so all row-owned fields must be selected from the empty
    carrier together.
    """

    return jax.tree_util.tree_map(
        lambda value, empty: jnp.where(
            row_valid.reshape((row_valid.size,) + (1,) * (value.ndim - 1)),
            value,
            empty,
        ),
        tree,
        padding,
    )


def _aggregate_projected_action_semantics(
    compiled: CompiledMultiRootSemantics,
    archive: ObserverReplayProjection,
    request: HSMEvaluationRequest,
    result: HSMResult,
    *,
    materialize_diagnoses: bool,
    disabled_source_transitions: jnp.ndarray,
    correctness_capacities: CorrectnessCapacities,
    catalogue_actions: bool = False,
    selected_action_id: jnp.ndarray | None = None,
    selected_license_capacity: int | None = None,
    selected_physical_predicate_width: int | None = None,
    exact_solver=solve_exact_program,
) -> HSMFullDiagnosticComputation | HSMResult:
    """Run projected action meaning through the shared exact reducers.

    The chronological compiler has already solved physical and counterfactual
    frames. This compact program contains only the semantic contributions for
    the selected replay coordinate, so final reduction cannot enumerate
    hypothetical clue combinations a second time.
    """

    program = compiled.program
    represented_decision_count = program.decisions.count.astype(jnp.int32)
    represented_query_count = program.knowledge_queries.count
    acting_player = archive.current_player[request.target_boundary]
    exact_frame_id = _knowledge_frame_id(
        request.target_boundary,
        request.perspective_player,
        archive.num_players,
        KnowledgeFrameKind.ONTIC,
    )
    classification = result.action_classification
    source_capacity = program.sources.valid.size
    source_axis = jnp.arange(source_capacity, dtype=jnp.int32)
    source_valid = program.sources.valid
    source_transition_indices = program.sources.source_transition_index
    safe_source_transitions = jnp.clip(
        source_transition_indices,
        0,
        MAX_TRANSITIONS - 1,
    )
    source_disabled = (
        source_valid
        & ~program.sources.literal
        & (source_transition_indices >= 0)
        & disabled_source_transitions[safe_source_transitions]
    )
    source_by_transition = (
        jnp.full((MAX_TRANSITIONS,), -1, dtype=jnp.int32)
        .at[jnp.where(source_valid, source_transition_indices, MAX_TRANSITIONS)]
        .set(
            source_axis,
            mode="drop",
        )
    )
    decisions = program.decisions
    identity_decision_count = jnp.sum(
        decisions.valid & (decisions.kind == int(DecisionKind.IDENTITY)),
        dtype=jnp.int32,
    )
    sources = program.sources.replace(
        available_from_boundary=jnp.where(
            source_disabled,
            request.target_boundary + jnp.int16(1),
            program.sources.available_from_boundary,
        ).astype(jnp.int16),
    )
    target_license_rows = compiled.program.action_licenses.valid & (
        compiled.program.action_licenses.root_boundary == request.target_boundary
    )
    compact_selected_action = not materialize_diagnoses and not catalogue_actions
    licenses = _compact_action_licenses(
        compiled.program.action_licenses,
        target_license_rows,
        capacity=(selected_license_capacity if compact_selected_action else None),
        physical_predicate_width=(
            selected_physical_predicate_width if compact_selected_action else None
        ),
    )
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
    roots = compiled.roots
    safe_connection_actions = jnp.clip(
        roots.accepted_action_id[safe_connection_sources].astype(jnp.int32),
        0,
        MAX_ACTIONS - 1,
    )
    historical_connection_guard_ids = roots.clue_guard_id[
        safe_connection_sources,
        safe_connection_actions,
    ]
    current_connection = result.play_connections.valid & (
        result.play_connections.source_transition_index == request.target_boundary
    )
    # Current-root relationships have already survived the exact
    # counterfactual post-clue projection in ``_project_base_knowledge``.
    # Reusing that projection's clue guard here would turn one canonical
    # relationship package into an independent optional branch and create a
    # Cartesian product with historical interpretations. Historical
    # relationships still retain their owning clue guard.
    connection_guard_ids = jnp.where(
        current_connection,
        -1,
        jnp.where(
            (result.play_connections.source_transition_index >= 0)
            & (
                result.play_connections.source_transition_index
                < request.target_boundary
            ),
            historical_connection_guard_ids,
            -1,
        ),
    )
    safe_obligation_actions = jnp.clip(
        roots.accepted_action_id[safe_obligation_sources].astype(jnp.int32),
        0,
        MAX_ACTIONS - 1,
    )
    historical_obligation_guard_ids = roots.clue_guard_id[
        safe_obligation_sources,
        safe_obligation_actions,
    ]
    obligation_connection_match = (
        result.obligations.valid[:, None]
        & current_connection[None, :]
        & (
            result.obligations.source_transition_index[:, None]
            == result.play_connections.source_transition_index[None, :]
        )
        & (
            result.obligations.focus_card_id[:, None]
            == result.play_connections.focus_card_id[None, :]
        )
    )
    current_obligation = jnp.any(obligation_connection_match, axis=1)
    matched_connection = jnp.argmax(obligation_connection_match, axis=1)
    current_obligation_guard_ids = connection_guard_ids[matched_connection]
    obligation_guard_ids = jnp.where(
        current_obligation,
        current_obligation_guard_ids,
        jnp.where(
            (result.obligations.source_transition_index >= 0)
            & (result.obligations.source_transition_index < request.target_boundary),
            historical_obligation_guard_ids,
            -1,
        ),
    )
    # Current-root meanings and evidence were already produced by the exact
    # counterfactual projection with the corresponding clue guard enabled.
    # Reattaching that free guard to the public output rows would manufacture a
    # second optional semantic axis after the canonical action was classified.
    action_guard_ids = jnp.full((MAX_ACTIONS,), -1, dtype=jnp.int32)

    # Historical source-derived relationship rows share the exact clue guard
    # that owns their convention application.  The complete focus and ordered
    # prerequisite package is therefore checked as one physical proposition
    # whenever that branch is true; individual output components cannot drift
    # into a Cartesian union.
    connection_storage = program.play_connections
    prerequisite_storage = program.play_prerequisites
    result_prerequisite_width = result.play_connections.prerequisite_card_ids.shape[1]
    result_prerequisite_axis = jnp.arange(
        result_prerequisite_width,
        dtype=jnp.int32,
    )
    result_prerequisite_slot = (
        result_prerequisite_axis[None, :]
        < result.play_connections.prerequisite_count[:, None]
    )
    prerequisite_package_well_formed = jnp.all(
        ~result_prerequisite_slot
        | (
            (result.play_connections.prerequisite_card_ids >= 0)
            & (result.play_connections.prerequisite_card_ids < identity_decision_count)
            & (result.play_connections.prerequisite_identity_masks != 0)
        ),
        axis=1,
    )
    historical_connection_opportunity = (
        result.play_connections.valid
        & (connection_source_ids >= 0)
        & (connection_guard_ids >= 0)
        & (result.play_connections.focus_card_id >= 0)
        & (result.play_connections.focus_card_id < identity_decision_count)
        & (result.play_connections.focus_identity_mask != 0)
        & (result.play_connections.prerequisite_count <= result_prerequisite_width)
        & prerequisite_package_well_formed
    )
    typed_connection_count = jnp.sum(
        historical_connection_opportunity,
        dtype=jnp.int32,
    )
    packed_result_connections = jnp.nonzero(
        historical_connection_opportunity,
        size=connection_storage.valid.size,
        fill_value=0,
    )[0]
    typed_connection_axis = jnp.arange(
        connection_storage.valid.size,
        dtype=jnp.int32,
    )
    preliminary_connection_valid = typed_connection_axis < typed_connection_count
    result_connection_to_typed = (
        jnp.full(
            (result.play_connections.valid.size,),
            -1,
            dtype=jnp.int32,
        )
        .at[
            jnp.where(
                preliminary_connection_valid,
                packed_result_connections,
                result.play_connections.valid.size,
            )
        ]
        .set(
            jnp.where(
                preliminary_connection_valid,
                typed_connection_axis,
                -1,
            ),
            mode="drop",
        )
    )
    prerequisite_opportunity = (
        historical_connection_opportunity[:, None] & result_prerequisite_slot
    )
    typed_prerequisite_count = jnp.sum(
        prerequisite_opportunity,
        dtype=jnp.int32,
    )
    packed_result_prerequisites = jnp.nonzero(
        prerequisite_opportunity.reshape(-1),
        size=prerequisite_storage.valid.size,
        fill_value=0,
    )[0]
    packed_prerequisite_connection = (
        packed_result_prerequisites // result_prerequisite_width
    )
    packed_prerequisite_order = packed_result_prerequisites % result_prerequisite_width
    typed_prerequisite_axis = jnp.arange(
        prerequisite_storage.valid.size,
        dtype=jnp.int32,
    )
    preliminary_prerequisite_valid = typed_prerequisite_axis < typed_prerequisite_count
    decision_capacity = jnp.asarray(decisions.valid.size, dtype=jnp.int32)
    required_typed_decisions = (
        represented_decision_count + typed_connection_count + typed_prerequisite_count
    )
    typed_relations_within_capacity = (
        (typed_connection_count <= connection_storage.valid.size)
        & (typed_prerequisite_count <= prerequisite_storage.valid.size)
        & (required_typed_decisions <= decision_capacity)
    )
    typed_connection_valid = (
        preliminary_connection_valid & typed_relations_within_capacity
    )
    typed_prerequisite_valid = (
        preliminary_prerequisite_valid & typed_relations_within_capacity
    )
    typed_connection_count = jnp.where(
        typed_relations_within_capacity,
        typed_connection_count,
        0,
    )
    typed_prerequisite_count = jnp.where(
        typed_relations_within_capacity,
        typed_prerequisite_count,
        0,
    )
    packed_connection_prerequisite_count = result.play_connections.prerequisite_count[
        packed_result_connections
    ].astype(jnp.int32)
    connection_prerequisite_end = jnp.cumsum(
        packed_connection_prerequisite_count,
        dtype=jnp.int32,
    )
    connection_prerequisite_start = (
        connection_prerequisite_end - packed_connection_prerequisite_count
    )
    progress_decision_ids = (represented_decision_count + typed_connection_axis).astype(
        jnp.int32
    )
    witness_decision_ids = (
        represented_decision_count + typed_connection_count + typed_prerequisite_axis
    ).astype(jnp.int32)
    typed_connections = connection_storage.replace(
        count=typed_connection_count,
        valid=typed_connection_valid,
        source_id=jnp.where(
            typed_connection_valid,
            connection_source_ids[packed_result_connections],
            -1,
        ).astype(jnp.int32),
        focus_card_id=jnp.where(
            typed_connection_valid,
            result.play_connections.focus_card_id[packed_result_connections],
            -1,
        ).astype(jnp.int32),
        identity_decision_id=jnp.where(
            typed_connection_valid,
            result.play_connections.focus_card_id[packed_result_connections],
            -1,
        ).astype(jnp.int32),
        prerequisite_start=jnp.where(
            typed_connection_valid,
            connection_prerequisite_start,
            -1,
        ).astype(jnp.int32),
        prerequisite_count=jnp.where(
            typed_connection_valid,
            packed_connection_prerequisite_count,
            0,
        ).astype(jnp.int32),
        progress_decision_id=jnp.where(
            typed_connection_valid,
            progress_decision_ids,
            -1,
        ).astype(jnp.int32),
        guard_id=jnp.where(
            typed_connection_valid,
            connection_guard_ids[packed_result_connections],
            -1,
        ).astype(jnp.int32),
        focus_identity_mask=jnp.where(
            typed_connection_valid,
            result.play_connections.focus_identity_mask[packed_result_connections],
            jnp.uint32(0),
        ),
    )
    typed_prerequisite_cards = result.play_connections.prerequisite_card_ids[
        packed_prerequisite_connection,
        packed_prerequisite_order,
    ]
    typed_prerequisites = prerequisite_storage.replace(
        count=typed_prerequisite_count,
        valid=typed_prerequisite_valid,
        connection_id=jnp.where(
            typed_prerequisite_valid,
            result_connection_to_typed[packed_prerequisite_connection],
            -1,
        ).astype(jnp.int32),
        order=jnp.where(
            typed_prerequisite_valid,
            packed_prerequisite_order,
            0,
        ).astype(jnp.int32),
        card_id=jnp.where(
            typed_prerequisite_valid,
            typed_prerequisite_cards,
            -1,
        ).astype(jnp.int32),
        identity_decision_id=jnp.where(
            typed_prerequisite_valid,
            typed_prerequisite_cards,
            -1,
        ).astype(jnp.int32),
        witness_decision_id=jnp.where(
            typed_prerequisite_valid,
            witness_decision_ids,
            -1,
        ).astype(jnp.int32),
        guard_id=jnp.where(
            typed_prerequisite_valid,
            connection_guard_ids[packed_prerequisite_connection],
            -1,
        ).astype(jnp.int32),
        source_id=jnp.where(
            typed_prerequisite_valid,
            connection_source_ids[packed_prerequisite_connection],
            -1,
        ).astype(jnp.int32),
        kind=jnp.where(
            typed_prerequisite_valid,
            int(WitnessKind.PROMPT),
            0,
        ).astype(jnp.uint8),
        identity_mask=jnp.where(
            typed_prerequisite_valid,
            result.play_connections.prerequisite_identity_masks[
                packed_prerequisite_connection,
                packed_prerequisite_order,
            ],
            jnp.uint32(0),
        ),
    )
    progress_state = jnp.where(
        packed_connection_prerequisite_count == 0,
        int(ProgressState.READY),
        int(ProgressState.WAITING),
    ).astype(jnp.uint32)
    progress_rows = jnp.where(
        typed_connection_valid,
        progress_decision_ids,
        decision_capacity,
    )
    decisions = decisions.replace(
        count=jnp.where(
            typed_relations_within_capacity,
            required_typed_decisions,
            represented_decision_count,
        ),
        valid=decisions.valid.at[progress_rows].set(
            typed_connection_valid,
            mode="drop",
        ),
        kind=decisions.kind.at[progress_rows].set(
            jnp.where(
                typed_connection_valid,
                int(DecisionKind.PROGRESS),
                0,
            ).astype(jnp.uint8),
            mode="drop",
        ),
        domain_size=decisions.domain_size.at[progress_rows].set(
            jnp.where(typed_connection_valid, len(ProgressState), 0).astype(jnp.uint8),
            mode="drop",
        ),
        domain_mask=decisions.domain_mask.at[progress_rows].set(
            jnp.where(
                typed_connection_valid,
                jnp.left_shift(jnp.uint32(1), progress_state),
                jnp.uint32(0),
            ),
            mode="drop",
        ),
    )
    witness_rows = jnp.where(
        typed_prerequisite_valid,
        witness_decision_ids,
        decision_capacity,
    )
    decisions = decisions.replace(
        valid=decisions.valid.at[witness_rows].set(
            typed_prerequisite_valid,
            mode="drop",
        ),
        kind=decisions.kind.at[witness_rows].set(
            jnp.where(
                typed_prerequisite_valid,
                int(DecisionKind.WITNESS),
                0,
            ).astype(jnp.uint8),
            mode="drop",
        ),
        domain_size=decisions.domain_size.at[witness_rows].set(
            jnp.where(typed_prerequisite_valid, 2, 0).astype(jnp.uint8),
            mode="drop",
        ),
        domain_mask=decisions.domain_mask.at[witness_rows].set(
            jnp.where(
                typed_prerequisite_valid,
                jnp.uint32(1),
                jnp.uint32(0),
            ),
            mode="drop",
        ),
    )
    represented_decision_count = decisions.count
    program = program.replace(
        decisions=decisions,
        play_connections=typed_connections,
        play_prerequisites=typed_prerequisites,
    )
    license_capacity = licenses.valid.shape[0]
    license_count = licenses.count

    if compact_selected_action:
        if selected_action_id is None:
            raise ValueError("selected aggregation requires one Canonical Action ID")
        selected_license_valid = licenses.valid & (
            licenses.action_id == selected_action_id
        )
        raw_selected_license_valid = target_license_rows & (
            compiled.program.action_licenses.action_id == selected_action_id
        )
        raw_selected_license_count = jnp.sum(
            raw_selected_license_valid,
            dtype=jnp.int32,
        )
        if (
            selected_license_capacity is None
            or selected_physical_predicate_width is None
        ):
            raise ValueError("selected aggregation requires static license bounds")
        selected_licenses = _compact_action_licenses(
            licenses,
            selected_license_valid,
            capacity=selected_license_capacity,
            physical_predicate_width=selected_physical_predicate_width,
        )
        selected_license_count = selected_licenses.count
        exact_program = program.replace(
            decisions=decisions,
            action_licenses=selected_licenses,
            sources=sources,
        )
        exact = exact_solver(
            exact_program,
            frame_id=exact_frame_id,
            selected_action_id=selected_action_id,
        )
        safe_selected_action = jnp.clip(selected_action_id, 0, MAX_ACTIONS - 1)
        selected_rule_follow = (
            jnp.zeros_like(classification.rule_follow_mask)
            .at[:, safe_selected_action]
            .set(exact.rule_follow_mask)
        )
        selected_rule_violation = (
            jnp.zeros_like(classification.rule_violation_mask)
            .at[:, safe_selected_action]
            .set(exact.rule_violation_mask)
        )
        selected_final_follow = (
            jnp.zeros_like(classification.final_follow_mask)
            .at[safe_selected_action]
            .set(exact.final_follow)
        )
        selected_final_violation = (
            jnp.zeros_like(classification.final_violation_mask)
            .at[safe_selected_action]
            .set(exact.final_violation)
        )
        selected_classification = classification.replace(
            rule_follow_mask=selected_rule_follow,
            rule_violation_mask=selected_rule_violation,
            final_follow_mask=selected_final_follow,
            final_violation_mask=selected_final_violation,
            focused_meaning_mask=jnp.zeros_like(classification.focused_meaning_mask),
            semantic_evidence_mask=jnp.zeros_like(
                classification.semantic_evidence_mask
            ),
        )
        solver_diagnostics = result.solver_diagnostics.replace(
            retained_interpretation_count=exact.retained_interpretation_count,
            decision_count=exact.decision_count,
            propagation_count=exact.propagation_count,
            exact_knowledge_query_count=represented_query_count,
            branch_create_count=exact.scheduler.fork_count,
            completed_branch_count=exact.scheduler.completed_branch_count,
            reused_residual_count=exact.scheduler.reused_residual_count,
            distinct_guard_reuse_count=(exact.scheduler.distinct_guard_reuse_count),
            cache_miss_count=exact.scheduler.cache_miss_count,
            cache_fallback_count=exact.scheduler.cache_fallback_count,
            branch_release_count=exact.scheduler.branch_release_count,
            peak_active_lane_count=exact.scheduler.peak_active,
            backpressure_count=exact.scheduler.backpressure_count,
            selected_exact_solver_invocation_count=jnp.asarray(
                1,
                dtype=jnp.int32,
            ),
            decision_choice_attempt_count=exact.scheduler.choice_attempt_count,
            immediately_inconsistent_choice_count=(
                exact.scheduler.immediately_inconsistent_choice_count
            ),
            semantic_cell_attempt_count=(exact.scheduler.semantic_cell_attempt_count),
            semantic_cell_verified_count=(exact.scheduler.semantic_cell_verified_count),
            search_decision_mask=_pad_profile_decision_axis(
                exact.scheduler.search_decision_mask
            ),
            per_decision_choice_attempt_count=_pad_profile_decision_axis(
                exact.scheduler.decision_choice_attempt_count
            ),
            per_decision_feasible_child_count=_pad_profile_decision_axis(
                exact.scheduler.decision_feasible_child_count
            ),
            per_decision_contradictory_child_count=(
                _pad_profile_decision_axis(
                    exact.scheduler.decision_contradictory_child_count
                )
            ),
            per_decision_completed_residual_count=(
                _pad_profile_decision_axis(
                    exact.scheduler.decision_completed_residual_count
                )
            ),
            search_counter_overflow=exact.scheduler.counter_overflow,
            per_decision_counter_overflow=_pad_profile_decision_axis(
                exact.scheduler.decision_counter_overflow
            ),
        )
        solver_diagnostics = _merge_knowledge_work_diagnostics(
            solver_diagnostics,
            _scheduler_knowledge_work_counts(exact.scheduler),
        )
        raw_selected_predicates_fit = jnp.all(
            ~raw_selected_license_valid
            | (
                compiled.program.action_licenses.physical_predicate_count
                <= selected_physical_predicate_width
            )
        )
        exact_capacity_proven = (
            (raw_selected_license_count <= selected_license_capacity)
            & raw_selected_predicates_fit
            & (selected_license_count <= license_capacity)
            & typed_relations_within_capacity
        )
        capacity_diagnostics = result.capacity_diagnostics.replace(
            within_proven_capacity=(
                result.capacity_diagnostics.within_proven_capacity
                & exact_capacity_proven
            )
        )
        mistaken = exact.satisfiable & exact.universal_final_violation
        transition_axis = jnp.arange(MAX_TRANSITIONS, dtype=jnp.int16)
        mistaken_row = transition_axis == request.target_boundary
        mistaken_actions = result.mistaken_actions.replace(
            count=jnp.where(mistaken, 1, 0).astype(jnp.int16),
            valid=mistaken & mistaken_row,
            transition_index=jnp.where(
                mistaken & mistaken_row,
                transition_axis,
                jnp.asarray(-1, dtype=jnp.int16),
            ),
            historical_actor=jnp.where(
                mistaken & mistaken_row,
                acting_player,
                jnp.asarray(-1, dtype=jnp.int8),
            ),
            action_id=jnp.where(
                mistaken & mistaken_row,
                selected_action_id,
                jnp.asarray(-1, dtype=jnp.int8),
            ),
            rule_violation_mask=jnp.where(
                (mistaken & mistaken_row)[:, None],
                exact.universal_rule_violation_mask[None, :],
                False,
            ),
        )
        return result.replace(
            action_classification=selected_classification,
            mistaken_actions=mistaken_actions,
            solver_diagnostics=solver_diagnostics,
            capacity_diagnostics=capacity_diagnostics,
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
    output_source_transition_opportunities = jnp.concatenate(
        (
            jnp.full(note_masks.size, -1, dtype=jnp.int16),
            result.play_connections.source_transition_index,
            jnp.broadcast_to(
                result.play_connections.source_transition_index[:, None],
                result.play_connections.prerequisite_identity_masks.shape,
            ).reshape(-1),
            result.obligations.source_transition_index,
            jnp.broadcast_to(
                result.obligations.source_transition_index[:, None],
                result.obligations.candidate_identity_masks.shape,
            ).reshape(-1),
            jnp.full(classification.focused_meaning_mask.size, -1, dtype=jnp.int16),
            jnp.full(classification.semantic_evidence_mask.size, -1, dtype=jnp.int16),
        )
    )
    output_rule_opportunities = jnp.concatenate(
        (
            jnp.full(
                note_masks.size,
                int(HSMApplicationRule.CARD_NOTE),
                dtype=jnp.int16,
            ),
            jnp.full(
                result.play_connections.focus_identity_mask.size,
                int(HSMApplicationRule.PLAY_CONNECTION),
                dtype=jnp.int16,
            ),
            jnp.full(
                result.play_connections.prerequisite_identity_masks.size,
                int(HSMApplicationRule.PLAY_CONNECTION),
                dtype=jnp.int16,
            ),
            jnp.full(
                result.obligations.focus_identity_mask.size,
                int(HSMApplicationRule.CONNECTION_OBLIGATION),
                dtype=jnp.int16,
            ),
            jnp.full(
                result.obligations.candidate_identity_masks.size,
                int(HSMApplicationRule.CONNECTION_OBLIGATION),
                dtype=jnp.int16,
            ),
            jnp.full(
                classification.focused_meaning_mask.size,
                int(HSMApplicationRule.FOCUSED_ACTION_MEANING),
                dtype=jnp.int16,
            ),
            jnp.full(
                classification.semantic_evidence_mask.size,
                int(HSMApplicationRule.ACTION_SEMANTIC_EVIDENCE),
                dtype=jnp.int16,
            ),
        )
    )
    output_meaning_opportunities = jnp.concatenate(
        (
            (note_fields.reshape(-1) + int(HSMApplicationMeaning.PLAY_NOTE)).astype(
                jnp.int16
            ),
            jnp.full(
                result.play_connections.focus_identity_mask.size,
                int(HSMApplicationMeaning.CONNECTION_FOCUS),
                dtype=jnp.int16,
            ),
            jnp.full(
                result.play_connections.prerequisite_identity_masks.size,
                int(HSMApplicationMeaning.CONNECTION_PREREQUISITE),
                dtype=jnp.int16,
            ),
            jnp.full(
                result.obligations.focus_identity_mask.size,
                int(HSMApplicationMeaning.OBLIGATION_FOCUS),
                dtype=jnp.int16,
            ),
            jnp.full(
                result.obligations.candidate_identity_masks.size,
                int(HSMApplicationMeaning.OBLIGATION_CANDIDATE),
                dtype=jnp.int16,
            ),
            (
                focused_fields.reshape(-1) + int(HSMApplicationMeaning.FOCUSED_PLAY)
            ).astype(jnp.int16),
            (
                evidence_fields.reshape(-1) + int(HSMApplicationMeaning.EVIDENCE_TEMPO)
            ).astype(jnp.int16),
        )
    )
    output_subject_kind_opportunities = jnp.concatenate(
        (
            jnp.full(
                note_masks.size,
                int(HSMApplicationSubjectKind.STABLE_CARD),
                dtype=jnp.uint8,
            ),
            jnp.full(
                result.play_connections.focus_identity_mask.size,
                int(HSMApplicationSubjectKind.STABLE_CARD),
                dtype=jnp.uint8,
            ),
            jnp.full(
                result.play_connections.prerequisite_identity_masks.size,
                int(HSMApplicationSubjectKind.STABLE_CARD),
                dtype=jnp.uint8,
            ),
            jnp.full(
                result.obligations.focus_identity_mask.size,
                int(HSMApplicationSubjectKind.STABLE_CARD),
                dtype=jnp.uint8,
            ),
            jnp.full(
                result.obligations.candidate_identity_masks.size,
                int(HSMApplicationSubjectKind.STABLE_CARD),
                dtype=jnp.uint8,
            ),
            jnp.full(
                classification.focused_meaning_mask.size,
                int(HSMApplicationSubjectKind.CANONICAL_ACTION),
                dtype=jnp.uint8,
            ),
            jnp.full(
                classification.semantic_evidence_mask.size,
                int(HSMApplicationSubjectKind.CANONICAL_ACTION),
                dtype=jnp.uint8,
            ),
        )
    )
    output_subject_opportunities = jnp.concatenate(
        (
            result.card_notes.stable_card_id[note_slots].reshape(-1),
            result.play_connections.focus_card_id,
            result.play_connections.prerequisite_card_ids.reshape(-1),
            result.obligations.focus_card_id,
            result.obligations.candidate_card_ids.reshape(-1),
            focused_actions.astype(jnp.int16).reshape(-1),
            evidence_actions.astype(jnp.int16).reshape(-1),
        )
    )
    output_physical_card_opportunities = jnp.concatenate(
        (
            result.card_notes.stable_card_id[note_slots].reshape(-1),
            result.play_connections.focus_card_id,
            result.play_connections.prerequisite_card_ids.reshape(-1),
            result.obligations.focus_card_id,
            result.obligations.candidate_card_ids.reshape(-1),
            jnp.full(classification.focused_meaning_mask.size, -1, dtype=jnp.int16),
            jnp.full(classification.semantic_evidence_mask.size, -1, dtype=jnp.int16),
        )
    )
    output_provenance_opportunities = jnp.concatenate(
        (
            jnp.full(note_masks.size, -1, dtype=jnp.int32),
            result.play_connections.provenance_id,
            jnp.broadcast_to(
                result.play_connections.provenance_id[:, None],
                result.play_connections.prerequisite_identity_masks.shape,
            ).reshape(-1),
            result.obligations.provenance_id,
            jnp.broadcast_to(
                result.obligations.provenance_id[:, None],
                result.obligations.candidate_identity_masks.shape,
            ).reshape(-1),
            jnp.full(classification.focused_meaning_mask.size, -1, dtype=jnp.int32),
            jnp.full(classification.semantic_evidence_mask.size, -1, dtype=jnp.int32),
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
    output_guard_opportunities = jnp.concatenate(
        (
            jnp.full(note_masks.size, -1, dtype=jnp.int32),
            connection_guard_ids,
            jnp.broadcast_to(
                connection_guard_ids[:, None],
                result.play_connections.prerequisite_identity_masks.shape,
            ).reshape(-1),
            obligation_guard_ids,
            jnp.broadcast_to(
                obligation_guard_ids[:, None],
                result.obligations.candidate_identity_masks.shape,
            ).reshape(-1),
            jnp.broadcast_to(
                action_guard_ids[:, None],
                classification.focused_meaning_mask.shape,
            ).reshape(-1),
            jnp.broadcast_to(
                action_guard_ids[:, None],
                classification.semantic_evidence_mask.shape,
            ).reshape(-1),
        )
    )
    safe_output_source_transitions = jnp.clip(
        output_source_transition_opportunities,
        0,
        MAX_TRANSITIONS - 1,
    )
    output_historical_actor_opportunities = jnp.where(
        output_source_transition_opportunities >= 0,
        archive.transition_actor[safe_output_source_transitions],
        -1,
    ).astype(jnp.int8)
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
        physical_card_id=jnp.where(
            output_valid,
            output_physical_card_opportunities[packed_output_ids],
            -1,
        ).astype(jnp.int32),
        identity_decision_id=jnp.where(
            output_valid
            & (output_physical_card_opportunities[packed_output_ids] >= 0)
            & (
                output_physical_card_opportunities[packed_output_ids]
                < identity_decision_count
            ),
            output_physical_card_opportunities[packed_output_ids],
            -1,
        ).astype(jnp.int32),
        guard_id=jnp.where(
            output_valid,
            output_guard_opportunities[packed_output_ids],
            -1,
        ).astype(jnp.int32),
        source_id=jnp.where(
            output_valid, output_source_opportunities[packed_output_ids], -1
        ),
        application_provenance_id=jnp.where(
            output_valid,
            output_provenance_opportunities[packed_output_ids],
            -1,
        ),
        source_transition_index=jnp.where(
            output_valid,
            output_source_transition_opportunities[packed_output_ids],
            -1,
        ).astype(jnp.int16),
        historical_actor=jnp.where(
            output_valid,
            output_historical_actor_opportunities[packed_output_ids],
            -1,
        ).astype(jnp.int8),
        outer_observer=jnp.where(
            output_valid,
            archive.perspective_player,
            -1,
        ).astype(jnp.int8),
        application_rule_id=jnp.where(
            output_valid,
            output_rule_opportunities[packed_output_ids],
            -1,
        ).astype(jnp.int16),
        application_meaning_id=jnp.where(
            output_valid,
            output_meaning_opportunities[packed_output_ids],
            -1,
        ).astype(jnp.int16),
        application_subject_kind=jnp.where(
            output_valid,
            output_subject_kind_opportunities[packed_output_ids],
            0,
        ).astype(jnp.uint8),
        application_subject_id=jnp.where(
            output_valid,
            output_subject_opportunities[packed_output_ids],
            -1,
        ).astype(jnp.int16),
    )
    exact_program = program.replace(
        decisions=decisions,
        action_licenses=licenses,
        sources=sources,
        output_contributions=outputs,
    )
    exact_solver_arguments = {
        "frame_id": exact_frame_id,
        "diagnosis_capacity": max(
            correctness_capacities.materialized_diagnoses,
            1,
        ),
        "diagnosis_guard_clause_capacity": max(
            correctness_capacities.guard_clauses_per_diagnosis,
            1,
        ),
    }
    if catalogue_actions:
        exact_solver_arguments["legal_action_mask"] = request.legal_action_mask
    exact = exact_solver(exact_program, **exact_solver_arguments)
    # HSMResult retains every diagnosis-supported semantic row. Unanimous rows
    # are published separately through HSMConsensusProjection; classification
    # keeps its explicit universal-Follow/existential-Violation reducers.
    diagnosis_output_active = (
        exact.diagnoses.valid[:, None] & exact.diagnoses.application_active
    )
    if catalogue_actions:
        # Each row was exact-reduced inside its owning action-local search.
        # Combining the independently indexed rows cannot create a joint
        # counterfactual action world.
        aggregate_output_active = exact.output_active
        aggregate_output_identity_mask = exact.output_identity_mask
    else:
        aggregate_output_active = jnp.any(diagnosis_output_active, axis=0)
        aggregate_output_identity_mask = jnp.bitwise_or.reduce(
            jnp.where(
                diagnosis_output_active,
                exact.diagnoses.output_identity_mask,
                jnp.uint32(0),
            ),
            axis=0,
        )
    exact_output_kind = outputs.kind
    exact_output_target = jnp.maximum(outputs.target_index, 0)
    exact_output_auxiliary = jnp.maximum(outputs.auxiliary_index, 0)
    signature_padding = empty_hsm_result(
        generation_id=result.generation_id,
        request=request,
    )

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
        connection_valid = result.play_connections.valid & (
            projected_connection_masks[:, 0] != 0
        )
        connections = result.play_connections.replace(
            valid=connection_valid,
            focus_identity_mask=projected_connection_masks[:, 0],
            prerequisite_identity_masks=projected_connection_masks[:, 1:],
        )
        connections = _mask_invalid_projected_rows(
            connections,
            signature_padding.play_connections,
            connection_valid,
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
        obligation_valid = result.obligations.valid & (
            projected_obligation_masks[:, 0] != 0
        )
        obligations = result.obligations.replace(
            valid=obligation_valid,
            focus_identity_mask=projected_obligation_masks[:, 0],
            candidate_identity_masks=projected_obligation_masks[:, 1:],
        )
        obligations = _mask_invalid_projected_rows(
            obligations,
            signature_padding.obligations,
            obligation_valid,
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
        aggregate_output_active,
        aggregate_output_identity_mask,
    )
    solver_diagnostics = result.solver_diagnostics.replace(
        retained_interpretation_count=exact.retained_interpretation_count,
        decision_count=represented_decision_count,
        propagation_count=exact.propagation_count,
        exact_knowledge_query_count=represented_query_count,
        branch_create_count=exact.scheduler.fork_count,
        completed_branch_count=exact.scheduler.completed_branch_count,
        reused_residual_count=exact.scheduler.reused_residual_count,
        distinct_guard_reuse_count=exact.scheduler.distinct_guard_reuse_count,
        cache_miss_count=exact.scheduler.cache_miss_count,
        cache_fallback_count=exact.scheduler.cache_fallback_count,
        branch_release_count=exact.scheduler.branch_release_count,
        peak_active_lane_count=exact.scheduler.peak_active,
        backpressure_count=exact.scheduler.backpressure_count,
    )
    solver_diagnostics = _merge_knowledge_work_diagnostics(
        solver_diagnostics,
        _scheduler_knowledge_work_counts(exact.scheduler),
    )
    if catalogue_actions:
        solver_diagnostics = solver_diagnostics.replace(
            selected_exact_solver_invocation_count=(
                exact.action_local_solver_invocation_count
            ),
            decision_choice_attempt_count=exact.scheduler.choice_attempt_count,
            immediately_inconsistent_choice_count=(
                exact.scheduler.immediately_inconsistent_choice_count
            ),
            semantic_cell_attempt_count=(
                exact.scheduler.semantic_cell_attempt_count
            ),
            semantic_cell_verified_count=(
                exact.scheduler.semantic_cell_verified_count
            ),
            search_decision_mask=_pad_profile_decision_axis(
                exact.scheduler.search_decision_mask
            ),
            per_decision_choice_attempt_count=_pad_profile_decision_axis(
                exact.scheduler.decision_choice_attempt_count
            ),
            per_decision_feasible_child_count=_pad_profile_decision_axis(
                exact.scheduler.decision_feasible_child_count
            ),
            per_decision_contradictory_child_count=_pad_profile_decision_axis(
                exact.scheduler.decision_contradictory_child_count
            ),
            per_decision_completed_residual_count=_pad_profile_decision_axis(
                exact.scheduler.decision_completed_residual_count
            ),
            search_counter_overflow=exact.scheduler.counter_overflow,
            per_decision_counter_overflow=_pad_profile_decision_axis(
                exact.scheduler.decision_counter_overflow
            ),
        )
    exact_capacity_proven = (
        (license_count <= license_capacity)
        & (output_count <= output_capacity)
        & typed_relations_within_capacity
    )
    capacity_diagnostics = result.capacity_diagnostics.replace(
        within_proven_capacity=(
            result.capacity_diagnostics.within_proven_capacity & exact_capacity_proven
        )
    )
    projected_result = result.replace(
        card_notes=notes,
        play_connections=connections,
        obligations=obligations,
        action_classification=exact_classification,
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
        exact.diagnoses.application_active,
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
    diagnosis_padding = signature_padding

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
    (
        public_application_rows,
        application_valid,
        application_active,
        application_capacity_exceeded,
    ) = _compact_public_application_axis(
        outputs,
        exact.diagnoses.application_active,
        diagnosis_valid,
    )
    convention_applications = ConventionApplications(
        count=jnp.sum(application_valid, axis=1, dtype=jnp.int16),
        valid=application_valid,
        applicable=application_active,
        source_transition_index=jnp.where(
            application_valid,
            outputs.source_transition_index[public_application_rows][None, :],
            jnp.asarray(-1, dtype=jnp.int16),
        ),
        historical_actor=jnp.where(
            application_valid,
            outputs.historical_actor[public_application_rows][None, :],
            jnp.asarray(-1, dtype=jnp.int8),
        ),
        outer_observer=jnp.where(
            application_valid,
            outputs.outer_observer[public_application_rows][None, :],
            jnp.asarray(-1, dtype=jnp.int8),
        ),
        rule_id=jnp.where(
            application_valid,
            outputs.application_rule_id[public_application_rows][None, :],
            jnp.asarray(-1, dtype=jnp.int16),
        ),
        meaning_id=jnp.where(
            application_valid,
            outputs.application_meaning_id[public_application_rows][None, :],
            jnp.asarray(-1, dtype=jnp.int16),
        ),
        subject_kind=jnp.where(
            application_valid,
            outputs.application_subject_kind[public_application_rows][None, :],
            jnp.asarray(0, dtype=jnp.uint8),
        ),
        subject_id=jnp.where(
            application_valid,
            outputs.application_subject_id[public_application_rows][None, :],
            jnp.asarray(-1, dtype=jnp.int16),
        ),
        provenance_id=jnp.where(
            application_valid,
            outputs.application_provenance_id[public_application_rows][None, :],
            jnp.asarray(-1, dtype=jnp.int32),
        ),
    )
    clause_valid = diagnosis_valid[:, None] & exact.diagnoses.guard_clause_valid
    clause_application_valid = clause_valid[:, :, None] & application_valid[:, None, :]
    clause_card_valid = clause_valid[:, :, None] & (
        exact.diagnoses.guard_identity_domain != 0
    )
    physical_guard = HSMPhysicalGuard(
        count=exact.diagnoses.guard_clause_count,
        valid=clause_valid,
        application_valid=clause_application_valid,
        application_applicable=(
            clause_application_valid & application_active[:, None, :]
        ),
        card_valid=clause_card_valid,
        identity_domain_mask=jnp.where(
            clause_card_valid,
            exact.diagnoses.guard_identity_domain,
            jnp.uint32(0),
        ),
        physical_feasibility_proven=clause_valid,
        evidence_boundary=jnp.where(
            clause_valid,
            request.evidence_boundary,
            jnp.asarray(-1, dtype=jnp.int16),
        ),
        semantic_profile_id=jnp.where(
            clause_valid,
            request.semantic_profile.profile_id,
            jnp.asarray(0, dtype=jnp.uint32),
        ),
    )
    diagnoses = HSMDiagnoses(
        count=exact.diagnoses.count,
        valid=diagnosis_valid,
        convention_applications=convention_applications,
        physical_guard=physical_guard,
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
        capacity_exceeded=(
            exact.diagnoses.capacity_exceeded | application_capacity_exceeded
        ),
    )


def _append_valid_rows(prefix: Any, suffix: Any) -> Any:
    """Append one canonically packed fixed-shape carrier to another."""

    prefix_count = jnp.sum(prefix.valid, dtype=jnp.int32)
    suffix_count = jnp.sum(suffix.valid, dtype=jnp.int32)
    row_axis = jnp.arange(prefix.valid.size, dtype=jnp.int32)
    suffix_row = jnp.clip(row_axis - prefix_count, 0, suffix.valid.size - 1)
    use_suffix = (row_axis >= prefix_count) & (
        row_axis < prefix_count + suffix_count
    )

    def append_leaf(
        prefix_value: jnp.ndarray,
        suffix_value: jnp.ndarray,
    ) -> jnp.ndarray:
        row_mask = use_suffix.reshape(
            (use_suffix.size,) + (1,) * (prefix_value.ndim - 1)
        )
        return jnp.where(row_mask, suffix_value[suffix_row], prefix_value)

    return jax.tree_util.tree_map(append_leaf, prefix, suffix)


def _append_historical_semantics(
    candidate_result: HSMResult,
    historical_result: HSMResult,
) -> HSMResult:
    """Keep current candidate rows first and append surviving history once."""

    connections = _append_valid_rows(
        candidate_result.play_connections,
        historical_result.play_connections,
    )
    obligations = _append_valid_rows(
        candidate_result.obligations,
        historical_result.obligations,
    )
    # Count before fixed-axis truncation so an over-capacity append cannot look
    # valid merely because the destination carrier is already full.
    connection_count = (
        candidate_result.capacity_diagnostics.connection_count.astype(jnp.int32)
        + historical_result.capacity_diagnostics.connection_count.astype(jnp.int32)
    )
    obligation_count = (
        candidate_result.capacity_diagnostics.obligation_count.astype(jnp.int32)
        + historical_result.capacity_diagnostics.obligation_count.astype(jnp.int32)
    )
    capacity = candidate_result.capacity_diagnostics.replace(
        within_proven_capacity=(
            candidate_result.capacity_diagnostics.within_proven_capacity
            & historical_result.capacity_diagnostics.within_proven_capacity
            & (connection_count <= connections.valid.size)
            & (obligation_count <= obligations.valid.size)
        ),
        connection_count=connection_count.astype(jnp.int8),
        obligation_count=obligation_count.astype(jnp.int8),
    )
    return candidate_result.replace(
        card_notes=historical_result.card_notes,
        play_connections=connections,
        obligations=obligations,
        capacity_diagnostics=capacity,
    )


def _project_base_knowledge(
    projection: ObserverReplayProjection,
    request: HSMEvaluationRequest,
    compilation: ChronologicalKnowledgeCompilation,
    disabled_source_transitions: jnp.ndarray,
    semantic_actor: jnp.ndarray,
) -> HSMResult:
    """Project one coordinate after applying shared Mistaken Actions.

    Args:
        projection: Privacy-safe replay view for the evaluation coordinate.
        request: Target/evidence boundaries and selected observer perspective.
        compilation: Transient program and observer-facing hand projection.
        disabled_source_transitions: Historical actions whose convention-derived
            semantics have been disabled by universal violation proofs.
        semantic_actor: Roster Player whose convention meaning is projected.

    Returns:
        The projected pre-solver result.
    """

    archive = projection
    result = empty_hsm_result(
        generation_id=archive.generation_id,
        request=request,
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
    card_notes = _project_historical_card_notes(
        archive,
        request,
        card_notes,
        disabled_source_transitions,
        semantic_actor,
    )
    classification = result.action_classification.replace(
        available=(
            ~archive.terminal[request.target_boundary]
            & (semantic_actor == request.perspective_player)
        )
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
    action_axis = jnp.arange(request.legal_action_mask.size, dtype=jnp.int32)
    hand_size = archive.hand_size.astype(jnp.int32)
    legal_discard = request.legal_action_mask & (action_axis < hand_size)
    legal_play = (
        request.legal_action_mask
        & (action_axis >= hand_size)
        & (action_axis < 2 * hand_size)
    )
    legal_clue = request.legal_action_mask & (
        (action_axis >= 2 * hand_size) & (action_axis < request.noop_action_id)
    )
    historical_result = _project_historical_connections(
        archive,
        request,
        result,
        disabled_source_transitions,
        semantic_actor,
    )
    result = lax.cond(
        jnp.any(legal_clue),
        lambda current: _project_candidate_clues(
            archive,
            request,
            current,
            compilation.program,
            compilation.roots,
            disabled_source_transitions,
            historical_result.obligations,
        ),
        lambda current: current,
        result,
    )
    result = _append_historical_semantics(
        result,
        historical_result,
    )
    result = lax.cond(
        jnp.any(legal_play),
        lambda current: _project_play_responses(
            archive,
            request,
            current,
            semantic_actor,
        ),
        lambda current: current,
        result,
    )
    result = _project_obligation_responses(archive, request, result, semantic_actor)
    result = lax.cond(
        jnp.any(legal_play),
        lambda current: _project_closed_world_play_violations(
            archive,
            request,
            current,
        ),
        lambda current: current,
        result,
    )
    result = lax.cond(
        jnp.any(legal_discard),
        lambda current: _project_discards(
            archive,
            request,
            current,
            compilation.program,
            compilation.solver_state,
            semantic_actor,
        ),
        lambda current: current,
        result,
    )
    result = _apply_evidence_grounding(archive, request, result)
    return result


def _project_boundary_zero_base_knowledge(
    projection: ObserverReplayProjection,
    request: HSMEvaluationRequest,
    compilation: ChronologicalKnowledgeCompilation,
    semantic_actor: jnp.ndarray,
) -> HSMResult:
    """Project current-root meaning without traversing nonexistent history."""

    archive = projection
    result = empty_hsm_result(
        generation_id=archive.generation_id,
        request=request,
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
    classification = result.action_classification.replace(
        available=(
            ~archive.terminal[0]
            & (semantic_actor == request.perspective_player)
        )
    )
    card_count = jnp.sum(
        archive.card_birth_boundary == 0,
        dtype=jnp.int16,
    )
    result = result.replace(
        card_notes=card_notes,
        action_classification=classification,
        capacity_diagnostics=result.capacity_diagnostics.replace(
            transition_count=jnp.asarray(0, dtype=jnp.int16),
            card_count=card_count.astype(jnp.int8),
        ),
    )
    no_disabled_sources = jnp.zeros((MAX_TRANSITIONS,), dtype=jnp.bool_)
    result = _project_candidate_clues(
        archive,
        request,
        result,
        compilation.program,
        compilation.roots,
        no_disabled_sources,
        result.obligations,
        include_history=False,
    )
    result = _project_play_responses(
        archive,
        request,
        result,
        semantic_actor,
    )
    result = _project_obligation_responses(archive, request, result, semantic_actor)
    result = _project_closed_world_play_violations(archive, request, result)
    result = _project_discards(
        archive,
        request,
        result,
        compilation.program,
        compilation.solver_state,
        semantic_actor,
        include_history=False,
    )
    return _apply_evidence_grounding(archive, request, result)


def _accepted_transition_action_id(
    archive: ObserverReplayProjection,
    transition_index: jnp.ndarray,
) -> jnp.ndarray:
    """Invert one accepted Canonical Transition into its action-space ID."""

    kind = archive.transition_action_kind[transition_index]
    actor = archive.transition_actor[transition_index].astype(jnp.int32)
    card_id = archive.transition_card_id[transition_index]
    safe_card_id = jnp.clip(card_id, 0, MAX_CARDS - 1)
    slot = archive.card_slot[transition_index, safe_card_id].astype(jnp.int32)
    hand_size = archive.hand_size.astype(jnp.int32)
    num_players = archive.num_players.astype(jnp.int32)
    is_discard = kind == int(ActionKind.DISCARD)
    is_play = kind == int(ActionKind.PLAY)
    is_color = kind == int(ActionKind.REVEAL_COLOR)
    is_rank = kind == int(ActionKind.REVEAL_RANK)
    target = archive.transition_target_player[transition_index].astype(jnp.int32)
    relative_target = jnp.mod(target - actor - 1, num_players)
    clue_value = archive.transition_clue_value[transition_index].astype(jnp.int32)
    clue_start = 2 * hand_size
    color_span = (num_players - 1) * 5
    clue_action = (
        clue_start
        + relative_target * 5
        + clue_value
        + jnp.where(is_rank, color_span, 0)
    )
    action_id = jnp.where(
        is_discard,
        slot,
        jnp.where(is_play, hand_size + slot, clue_action),
    )
    valid = (
        (is_discard | is_play | is_color | is_rank)
        & (action_id >= 0)
        & (action_id < archive.hand_size * 2 + (archive.num_players - 1) * 10)
    )
    return jnp.where(valid, action_id, -1).astype(jnp.int8)


def _prove_mistaken_actions(
    request: HSMEvaluationRequest,
    compiled: CompiledMultiRootSemantics,
    summary: MultiRootExactSummary,
    initial: MistakenActions,
) -> MistakenActions:
    """Apply one fused multi-root universal-violation proof pass.

    Exact solving occurs before this reducer and returns one compact row per
    historical root.  All newly universal violations are therefore admitted
    simultaneously; no transition loop may compile or solve semantics.  A
    caller repeats the fused pass with the updated source-disable mask until
    this monotone table stops changing.
    """

    roots = compiled.roots
    transition_axis = jnp.arange(MAX_TRANSITIONS, dtype=jnp.int16)
    root_count = min(roots.valid.shape[0], MAX_TRANSITIONS)
    historical_root = (
        summary.root_valid[:root_count]
        & roots.valid[:root_count]
        & (roots.root_boundary[:root_count] < request.target_boundary)
        & (roots.accepted_action_id[:root_count] >= 0)
    )
    proven_roots = (
        historical_root
        & summary.satisfiable[:root_count]
        & summary.universal_final_violation[:root_count]
    )
    proven = (
        jnp.zeros((MAX_TRANSITIONS,), dtype=jnp.bool_).at[:root_count].set(proven_roots)
    )
    valid = initial.valid | proven
    return initial.replace(
        count=jnp.sum(valid, dtype=jnp.int16),
        valid=valid,
        transition_index=jnp.where(
            valid,
            transition_axis,
            jnp.int16(-1),
        ),
        historical_actor=jnp.where(
            proven,
            jnp.full((MAX_TRANSITIONS,), -1, dtype=jnp.int8)
            .at[:root_count]
            .set(roots.historical_actor[:root_count]),
            initial.historical_actor,
        ),
        action_id=jnp.where(
            proven,
            jnp.full((MAX_TRANSITIONS,), -1, dtype=jnp.int8)
            .at[:root_count]
            .set(roots.accepted_action_id[:root_count]),
            initial.action_id,
        ),
        rule_violation_mask=jnp.where(
            proven[:, None],
            jnp.zeros(
                (MAX_TRANSITIONS, NUM_CLASSIFIERS),
                dtype=jnp.bool_,
            )
            .at[:root_count]
            .set(summary.universal_rule_violation_mask[:root_count]),
            initial.rule_violation_mask,
        ),
    )


def _resolve_mistaken_actions(
    request: HSMEvaluationRequest,
    compiled: CompiledMultiRootSemantics,
    initial: MistakenActions,
    *,
    iteration_bound: int = MAX_TRANSITIONS,
    exact_solver=solve_exact_multi_root,
) -> tuple[MistakenActions, KnowledgeWorkCounts]:
    """Run the monotone Mistaken Action fixed point over one compiled program.

    Every pass performs one shared diagnosis-free exact traversal. All
    universally violating historical roots discovered by that traversal are
    admitted simultaneously, and their convention Sources are disabled for
    the next pass. At most one new transition can be required per historical
    root, so ``target_boundary`` is a sufficient static iteration bound.

    Args:
        request: Evaluation coordinate whose target bounds historical roots.
        compiled: Multi-root semantic program shared by every fixed-point pass.
        initial: Mistaken Actions already established before the fixed point.
        iteration_bound: Static pass bound selected from the target history
            class. It must cover every historical root that can become mistaken.
        exact_solver: Exact multi-root solver used for each necessary pass.

    Returns:
        The least fixed point and all exact-knowledge work performed to prove it.
    """

    active_iteration_bound = jnp.minimum(
        request.target_boundary.astype(jnp.int32),
        jnp.asarray(iteration_bound, dtype=jnp.int32),
    )
    licenses = compiled.program.action_licenses
    historical_violation_possible = jnp.any(
        licenses.valid
        & licenses.positive
        & (licenses.kind == int(LicenseKind.VIOLATION))
        & (licenses.root_boundary >= 0)
        & (licenses.root_boundary < request.target_boundary)
    )
    historical_root_valid = (
        compiled.roots.valid
        & (compiled.roots.root_boundary < request.target_boundary)
        & (compiled.roots.accepted_action_id >= 0)
    )

    def continue_resolving(
        state: tuple[
            jnp.ndarray,
            MistakenActions,
            jnp.ndarray,
            KnowledgeWorkCounts,
        ],
    ) -> jnp.ndarray:
        iteration, _, changed, _ = state
        return (iteration < active_iteration_bound) & changed

    def solve_pass(
        state: tuple[
            jnp.ndarray,
            MistakenActions,
            jnp.ndarray,
            KnowledgeWorkCounts,
        ],
    ) -> tuple[
        jnp.ndarray,
        MistakenActions,
        jnp.ndarray,
        KnowledgeWorkCounts,
    ]:
        iteration, mistaken, _, work = state
        summary = exact_solver(
            compiled.program,
            outer_observer=compiled.roots.outer_observer,
            root_valid=historical_root_valid,
            root_boundary=compiled.roots.root_boundary,
            root_actor=compiled.roots.historical_actor,
            root_legal_action_mask=compiled.root_legal_action_mask,
            root_source_transition_mask=compiled.root_source_transition_mask,
            disabled_source_transitions=mistaken.valid,
        )
        updated = _prove_mistaken_actions(
            request,
            compiled,
            summary,
            mistaken,
        )
        pass_work = summary.knowledge_work.replace(
            mistaken_action_fixed_point_passes=jnp.asarray(
                1,
                dtype=jnp.int32,
            ),
            historical_multi_root_solver_invocations=jnp.asarray(
                1,
                dtype=jnp.int32,
            ),
            historical_roots_evaluated=jnp.sum(
                summary.root_valid,
                dtype=jnp.int32,
            ),
        )
        return (
            iteration + 1,
            updated,
            jnp.any(updated.valid != mistaken.valid),
            add_knowledge_work_counts(work, pass_work),
        )

    _, resolved, _, work = lax.while_loop(
        continue_resolving,
        solve_pass,
        (
            jnp.asarray(0, dtype=jnp.int32),
            initial,
            (active_iteration_bound > 0) & historical_violation_possible,
            empty_knowledge_work_counts(),
        ),
    )
    return resolved, work


def _scheduler_knowledge_work_counts(
    scheduler: SchedulerDiagnostics,
) -> KnowledgeWorkCounts:
    """Project exact-solver scheduler counters to the shared knowledge shape."""

    return empty_knowledge_work_counts().replace(
        frame_solve_requests=scheduler.knowledge_frame_solve_requests,
        frame_cache_hits=scheduler.knowledge_frame_cache_hits,
        frame_cache_misses=scheduler.knowledge_frame_cache_misses,
        frame_cache_fallbacks=scheduler.knowledge_frame_cache_fallbacks,
        query_cache_hits=scheduler.knowledge_query_cache_hits,
        query_cache_misses=scheduler.knowledge_query_cache_misses,
        query_cache_fallbacks=scheduler.knowledge_query_cache_fallbacks,
        cardinality_passes_avoided=scheduler.cardinality_passes_avoided,
        cardinality_propagation_passes=(scheduler.cardinality_propagation_passes),
        matching_requests=scheduler.matching_requests,
        complete_matching_traversals=scheduler.complete_matching_traversals,
        exact_matching_reused_results=scheduler.exact_matching_reused_results,
        supported_identity_edges=scheduler.supported_identity_edges,
        matching_avoided_duplicate_work=(scheduler.matching_avoided_duplicate_work),
        semantic_cells_attempted=jnp.asarray(0, dtype=jnp.int32),
        semantic_cells_verified=jnp.asarray(0, dtype=jnp.int32),
        semantic_cell_counter_overflow=jnp.asarray(False, dtype=jnp.bool_),
        mistaken_action_fixed_point_passes=jnp.asarray(0, dtype=jnp.int32),
        historical_multi_root_solver_invocations=jnp.asarray(
            0,
            dtype=jnp.int32,
        ),
        historical_roots_evaluated=jnp.asarray(0, dtype=jnp.int32),
    )


def _merge_knowledge_work_diagnostics(
    diagnostics: SolverDiagnostics,
    work: KnowledgeWorkCounts,
) -> SolverDiagnostics:
    """Add exact-knowledge work to the public saturating diagnostics."""

    current = empty_knowledge_work_counts().replace(
        frame_solve_requests=diagnostics.knowledge_frame_solve_request_count,
        frame_cache_hits=diagnostics.knowledge_frame_cache_hit_count,
        frame_cache_misses=diagnostics.knowledge_frame_cache_miss_count,
        frame_cache_fallbacks=diagnostics.knowledge_frame_cache_fallback_count,
        query_cache_hits=diagnostics.knowledge_query_cache_hit_count,
        query_cache_misses=diagnostics.knowledge_query_cache_miss_count,
        query_cache_fallbacks=diagnostics.knowledge_query_cache_fallback_count,
        cardinality_passes_avoided=diagnostics.cardinality_pass_avoided_count,
        cardinality_propagation_passes=(diagnostics.cardinality_propagation_pass_count),
        matching_requests=diagnostics.matching_request_count,
        complete_matching_traversals=(diagnostics.complete_matching_traversal_count),
        exact_matching_reused_results=(diagnostics.exact_matching_reused_result_count),
        supported_identity_edges=diagnostics.supported_identity_edge_count,
        matching_avoided_duplicate_work=(
            diagnostics.matching_avoided_duplicate_work_count
        ),
        semantic_cells_attempted=diagnostics.semantic_cell_attempt_count,
        semantic_cells_verified=diagnostics.semantic_cell_verified_count,
        semantic_cell_counter_overflow=diagnostics.search_counter_overflow,
        mistaken_action_fixed_point_passes=(
            diagnostics.mistaken_action_fixed_point_pass_count
        ),
        historical_multi_root_solver_invocations=(
            diagnostics.historical_multi_root_solver_invocation_count
        ),
        historical_roots_evaluated=(diagnostics.historical_root_evaluation_count),
        decision_choice_attempts=diagnostics.decision_choice_attempt_count,
        immediately_inconsistent_choices=(
            diagnostics.immediately_inconsistent_choice_count
        ),
        completed_residuals=diagnostics.completed_branch_count,
        retained_interpretations=diagnostics.retained_interpretation_count,
        completed_state_reuses=diagnostics.reused_residual_count,
        cache_misses=diagnostics.cache_miss_count,
        cache_fallbacks=diagnostics.cache_fallback_count,
        parallel_lane_forks=diagnostics.branch_create_count,
        backpressure_descents=diagnostics.backpressure_count,
        peak_active_lanes=diagnostics.peak_active_lane_count,
        search_decision_mask=diagnostics.search_decision_mask,
        per_decision_choice_attempts=(diagnostics.per_decision_choice_attempt_count),
        per_decision_feasible_children=(diagnostics.per_decision_feasible_child_count),
        per_decision_contradictory_children=(
            diagnostics.per_decision_contradictory_child_count
        ),
        per_decision_completed_residuals=(
            diagnostics.per_decision_completed_residual_count
        ),
        search_counter_overflow=diagnostics.search_counter_overflow,
        per_decision_counter_overflow=(diagnostics.per_decision_counter_overflow),
    )
    totals = add_knowledge_work_counts(current, work)
    return diagnostics.replace(
        knowledge_frame_solve_request_count=totals.frame_solve_requests,
        knowledge_frame_cache_hit_count=totals.frame_cache_hits,
        knowledge_frame_cache_miss_count=totals.frame_cache_misses,
        knowledge_frame_cache_fallback_count=totals.frame_cache_fallbacks,
        knowledge_query_cache_hit_count=totals.query_cache_hits,
        knowledge_query_cache_miss_count=totals.query_cache_misses,
        knowledge_query_cache_fallback_count=totals.query_cache_fallbacks,
        cardinality_pass_avoided_count=totals.cardinality_passes_avoided,
        cardinality_propagation_pass_count=(totals.cardinality_propagation_passes),
        matching_request_count=totals.matching_requests,
        complete_matching_traversal_count=totals.complete_matching_traversals,
        exact_matching_reused_result_count=totals.exact_matching_reused_results,
        supported_identity_edge_count=totals.supported_identity_edges,
        matching_avoided_duplicate_work_count=(totals.matching_avoided_duplicate_work),
        semantic_cell_attempt_count=totals.semantic_cells_attempted,
        semantic_cell_verified_count=totals.semantic_cells_verified,
        search_counter_overflow=(
            totals.search_counter_overflow | totals.semantic_cell_counter_overflow
        ),
        mistaken_action_fixed_point_pass_count=(
            totals.mistaken_action_fixed_point_passes
        ),
        historical_multi_root_solver_invocation_count=(
            totals.historical_multi_root_solver_invocations
        ),
        historical_root_evaluation_count=totals.historical_roots_evaluated,
        decision_choice_attempt_count=totals.decision_choice_attempts,
        immediately_inconsistent_choice_count=(totals.immediately_inconsistent_choices),
        completed_branch_count=totals.completed_residuals,
        retained_interpretation_count=totals.retained_interpretations,
        reused_residual_count=totals.completed_state_reuses,
        cache_miss_count=totals.cache_misses,
        cache_fallback_count=totals.cache_fallbacks,
        branch_create_count=totals.parallel_lane_forks,
        backpressure_count=totals.backpressure_descents,
        peak_active_lane_count=totals.peak_active_lanes,
        search_decision_mask=totals.search_decision_mask,
        per_decision_choice_attempt_count=(totals.per_decision_choice_attempts),
        per_decision_feasible_child_count=(totals.per_decision_feasible_children),
        per_decision_contradictory_child_count=(
            totals.per_decision_contradictory_children
        ),
        per_decision_completed_residual_count=(totals.per_decision_completed_residuals),
        per_decision_counter_overflow=(totals.per_decision_counter_overflow),
    )


def _include_mistaken_action_knowledge_work(
    result: HSMResult,
    work: KnowledgeWorkCounts,
) -> HSMResult:
    """Add historical-root exact-knowledge work to published diagnostics."""

    return result.replace(
        solver_diagnostics=_merge_knowledge_work_diagnostics(
            result.solver_diagnostics,
            work,
        )
    )


def _project_compiled_knowledge(
    projection: ObserverReplayProjection,
    request: HSMEvaluationRequest,
    compilation: ChronologicalKnowledgeCompilation,
    multi_root: CompiledMultiRootSemantics,
    *,
    materialize_diagnoses: bool,
    correctness_capacities: CorrectnessCapacities,
    catalogue_actions: bool = False,
    selected_action_id: jnp.ndarray | None = None,
    exact_solver=solve_exact_program,
    multi_root_solver=solve_exact_multi_root,
    boundary_zero: bool = False,
    mistaken_iteration_bound: int = MAX_TRANSITIONS,
    selected_license_capacity: int | None = None,
    selected_physical_predicate_width: int | None = None,
) -> HSMFullDiagnosticComputation | HSMResult:
    """Project compiled knowledge through one statically selected executable.

    Args:
        projection: Observer Replay Projection for the complete request.
        request: Target/evidence coordinate being evaluated.
        compilation: Chronological Knowledge compilation for the request.
        multi_root: Multi-root semantic program and bounded root structures.
        materialize_diagnoses: Whether to retain full correlated diagnoses.
        correctness_capacities: Correctness-bearing result materialization bounds.
        selected_action_id: Optional Canonical Action ID for projection mode.
        exact_solver: Exact single-root solver used for final projection.
        multi_root_solver: Exact shared solver used by Mistaken Action passes.
        boundary_zero: Whether to use the current-root-only projection and
            omit the unreachable Mistaken Action fixed point.
        mistaken_iteration_bound: Static maximum number of Mistaken Action
            passes for this request's target history class.
        selected_license_capacity: Static selected-action license rows retained
            for one semantic root.
        selected_physical_predicate_width: Static physical predicate slots
            retained per selected-action license.

    Returns:
        A full-diagnostic computation or selected-action HSM Result.
    """

    seed_result = empty_hsm_result(
        generation_id=projection.generation_id,
        request=request,
    )
    if boundary_zero:
        mistaken_actions = seed_result.mistaken_actions
        mistaken_work = empty_knowledge_work_counts()
    else:
        mistaken_actions, mistaken_work = _resolve_mistaken_actions(
            request,
            multi_root,
            seed_result.mistaken_actions,
            iteration_bound=mistaken_iteration_bound,
            exact_solver=multi_root_solver,
        )
    semantic_actor = projection.current_player[request.target_boundary]
    if boundary_zero:
        result = _project_boundary_zero_base_knowledge(
            projection,
            request,
            compilation,
            semantic_actor,
        )
    else:
        result = _project_base_knowledge(
            projection,
            request,
            compilation,
            mistaken_actions.valid,
            semantic_actor,
        )
    aggregate = _aggregate_projected_action_semantics(
        multi_root,
        projection,
        request,
        result,
        materialize_diagnoses=materialize_diagnoses,
        catalogue_actions=catalogue_actions,
        disabled_source_transitions=mistaken_actions.valid,
        selected_action_id=selected_action_id,
        selected_license_capacity=selected_license_capacity,
        selected_physical_predicate_width=selected_physical_predicate_width,
        exact_solver=exact_solver,
        correctness_capacities=correctness_capacities,
    )
    if isinstance(aggregate, HSMFullDiagnosticComputation):
        return aggregate.replace(
            result=_include_mistaken_action_knowledge_work(
                aggregate.result.replace(mistaken_actions=mistaken_actions),
                mistaken_work,
            )
        )
    return _include_mistaken_action_knowledge_work(
        aggregate.replace(mistaken_actions=mistaken_actions),
        mistaken_work,
    )


def project_compiled_full_diagnostic(
    projection: ObserverReplayProjection,
    request: HSMEvaluationRequest,
    compilation: ChronologicalKnowledgeCompilation,
    multi_root: CompiledMultiRootSemantics,
    manifest: CapacityManifest,
    *,
    exact_solver=solve_exact_program,
    multi_root_solver=solve_exact_multi_root,
) -> HSMFullDiagnosticComputation:
    """Project every correlated full-diagnostic row and universal consensus."""

    computation = _project_compiled_knowledge(
        projection,
        request,
        compilation,
        multi_root,
        materialize_diagnoses=True,
        selected_action_id=None,
        exact_solver=exact_solver,
        multi_root_solver=multi_root_solver,
        correctness_capacities=manifest.correctness,
        mistaken_iteration_bound=manifest.history.target_bound,
    )
    assert isinstance(computation, HSMFullDiagnosticComputation)
    return computation


def project_boundary_zero_full_diagnostic(
    projection: ObserverReplayProjection,
    request: HSMEvaluationRequest,
    compilation: ChronologicalKnowledgeCompilation,
    multi_root: CompiledMultiRootSemantics,
    manifest: CapacityManifest,
    *,
    exact_solver=solve_exact_program,
) -> HSMFullDiagnosticComputation:
    """Project full Boundary-0 diagnostics without the Mistaken Action loop.

    Args:
        projection: Privacy-safe observer projection for the request.
        request: Evaluation coordinate whose target boundary must be zero.
        compilation: Matching Boundary-0 chronological compilation.
        multi_root: Matching Boundary-0 current-root semantics.
        manifest: Capacity manifest selected for the request's topology and
            full-diagnostic output mode.
        exact_solver: Exact solver used to materialize correlated diagnoses.

    Returns:
        Exact diagnoses, Physical Guards, consensus, and projected result.
    """

    computation = _project_compiled_knowledge(
        projection,
        request,
        compilation,
        multi_root,
        materialize_diagnoses=True,
        selected_action_id=None,
        exact_solver=exact_solver,
        correctness_capacities=manifest.correctness,
        boundary_zero=True,
    )
    assert isinstance(computation, HSMFullDiagnosticComputation)
    return computation


def project_compiled_knowledge(
    projection: ObserverReplayProjection,
    request: HSMEvaluationRequest,
    compilation: ChronologicalKnowledgeCompilation,
    multi_root: CompiledMultiRootSemantics,
    selected_action_id: jnp.ndarray,
    manifest: CapacityManifest,
) -> HSMResult:
    """Project one selected action through the diagnosis-free executable."""

    selected_license_capacity = NUM_CLASSIFIERS * (manifest.topology.hand_size + 2)
    exact_solver = partial(
        solve_exact_selected_program,
        merge_cache_capacity=manifest.caches.merges,
        knowledge_cache_capacity=manifest.caches.knowledge_queries,
        knowledge_queries_enabled=False,
    )
    multi_root_solver = partial(
        solve_exact_multi_root,
        knowledge_cache_capacity=manifest.caches.knowledge_queries,
        knowledge_queries_enabled=False,
        license_row_capacity=selected_license_capacity,
        physical_predicate_width=manifest.topology.hand_size,
    )
    result = _project_compiled_knowledge(
        projection,
        request,
        compilation,
        multi_root,
        materialize_diagnoses=False,
        selected_action_id=selected_action_id,
        exact_solver=exact_solver,
        multi_root_solver=multi_root_solver,
        correctness_capacities=manifest.correctness,
        mistaken_iteration_bound=manifest.history.target_bound,
        selected_license_capacity=selected_license_capacity,
        selected_physical_predicate_width=manifest.topology.hand_size,
    )
    assert isinstance(result, HSMResult)
    return result


def project_profiled_catalogue_knowledge(
    projection: ObserverReplayProjection,
    request: HSMEvaluationRequest,
    compilation: ChronologicalKnowledgeCompilation,
    multi_root: CompiledMultiRootSemantics,
    manifest: CapacityManifest,
) -> HSMResult:
    """Project all actions once without retaining correlated diagnoses."""

    selected_license_capacity = NUM_CLASSIFIERS * (manifest.topology.hand_size + 2)
    exact_solver = partial(
        solve_exact_catalogue_program,
        merge_cache_capacity=manifest.caches.merges,
        knowledge_cache_capacity=manifest.caches.knowledge_queries,
    )
    multi_root_solver = partial(
        solve_exact_multi_root,
        knowledge_cache_capacity=manifest.caches.knowledge_queries,
        knowledge_queries_enabled=False,
        license_row_capacity=selected_license_capacity,
        physical_predicate_width=manifest.topology.hand_size,
    )
    result = _project_compiled_knowledge(
        projection,
        request,
        compilation,
        multi_root,
        materialize_diagnoses=False,
        catalogue_actions=True,
        selected_action_id=None,
        exact_solver=exact_solver,
        multi_root_solver=multi_root_solver,
        correctness_capacities=manifest.correctness,
        mistaken_iteration_bound=manifest.history.target_bound,
    )
    assert isinstance(result, HSMResult)
    return result


def project_modeled_self_beliefs(
    projection: ObserverReplayProjection,
    request: HSMEvaluationRequest,
    compilation: ChronologicalKnowledgeCompilation,
    result: HSMResult,
) -> tuple[HSMResult, ModeledSelfBeliefs]:
    """Project every player's modeled self-beliefs within one outer perspective.

    Current-action counterfactual meanings are deliberately excluded. The
    projection retains exact Candidate Identity Masks and accepted historical
    annotations, while adding its Knowledge Frame and matching work to the
    result's same-run diagnostics.
    """

    player_axis = jnp.arange(MAX_PLAYERS, dtype=jnp.int8)
    player_valid = player_axis < projection.num_players
    hand_card_ids = projection.hand_card_ids[request.target_boundary]
    hand_valid = (hand_card_ids >= 0) & player_valid[:, None]
    current_frame_ids = _knowledge_frame_id(
        jnp.broadcast_to(request.target_boundary, player_axis.shape),
        player_axis,
        projection.num_players,
        KnowledgeFrameKind.CURRENT_ACTOR,
    )

    def solve_player(coordinate):
        valid, frame_id, cards, cards_valid = coordinate

        def solve(_):
            solution = solve_knowledge_frame(
                compilation.program,
                frame_id,
                compilation.solver_state,
            )
            masks = jnp.where(
                cards_valid,
                solution.identity_domains[jnp.maximum(cards, 0)],
                jnp.uint32(0),
            )
            work = jnp.asarray(
                (
                    solution.matching_requests,
                    solution.complete_matching_traversals,
                    solution.exact_reused_results,
                    solution.supported_edges,
                    solution.avoided_duplicate_work,
                ),
                dtype=jnp.int32,
            )
            return masks, work

        return lax.cond(
            valid,
            solve,
            lambda _: (
                jnp.zeros((MAX_HAND_SIZE,), dtype=jnp.uint32),
                jnp.zeros((5,), dtype=jnp.int32),
            ),
            operand=None,
        )

    candidate_masks, per_player_work = lax.map(
        solve_player,
        (player_valid, current_frame_ids, hand_card_ids, hand_valid),
    )
    seed_notes = empty_hsm_result(
        generation_id=projection.generation_id,
        request=request,
    ).card_notes

    def annotate_player(coordinate):
        player, cards_valid, cards, masks = coordinate
        notes = seed_notes.replace(
            valid=cards_valid,
            stable_card_id=jnp.where(cards_valid, cards, jnp.int8(-1)),
            candidate_identity_mask=masks,
        )
        notes = _project_historical_card_notes(
            projection,
            request,
            notes,
            result.mistaken_actions.valid,
            player,
        )
        historical = empty_hsm_result(
            generation_id=projection.generation_id,
            request=request,
        ).replace(card_notes=notes)
        historical = _project_historical_connections(
            projection,
            request,
            historical,
            result.mistaken_actions.valid,
            player,
        )
        return _project_obligation_responses(
            projection,
            request,
            historical,
            player,
        ).card_notes

    notes = lax.map(
        annotate_player,
        (player_axis, hand_valid, hand_card_ids, candidate_masks),
    )
    work_totals = jnp.sum(per_player_work, axis=0, dtype=jnp.int32)
    frame_solves = jnp.sum(player_valid, dtype=jnp.int32)
    extra_work = empty_knowledge_work_counts().replace(
        frame_solve_requests=frame_solves,
        frame_cache_misses=frame_solves,
        matching_requests=work_totals[0],
        complete_matching_traversals=work_totals[1],
        exact_matching_reused_results=work_totals[2],
        supported_identity_edges=work_totals[3],
        matching_avoided_duplicate_work=work_totals[4],
    )
    return (
        result.replace(
            solver_diagnostics=_merge_knowledge_work_diagnostics(
                result.solver_diagnostics,
                extra_work,
            )
        ),
        ModeledSelfBeliefs(
            player_valid=player_valid,
            card_notes=notes,
        ),
    )


def project_boundary_zero_knowledge(
    projection: ObserverReplayProjection,
    request: HSMEvaluationRequest,
    compilation: ChronologicalKnowledgeCompilation,
    multi_root: CompiledMultiRootSemantics,
    selected_action_id: jnp.ndarray,
    manifest: CapacityManifest,
) -> HSMResult:
    """Project one Boundary-0 action without Mistaken Action fixed-point work.

    Args:
        projection: Privacy-safe observer projection for the request.
        request: Evaluation coordinate whose target boundary must be zero.
        compilation: Matching Boundary-0 chronological compilation.
        multi_root: Matching Boundary-0 current-root semantics.
        selected_action_id: Canonical action whose classification is requested.
        manifest: Capacity manifest selected for the request's topology and
            selected-action output mode.

    Returns:
        The selected action's exact projection from Boundary-0 semantics.
    """

    selected_license_capacity = NUM_CLASSIFIERS * (manifest.topology.hand_size + 2)
    exact_solver = partial(
        solve_exact_selected_program,
        merge_cache_capacity=manifest.caches.merges,
        knowledge_cache_capacity=manifest.caches.knowledge_queries,
        knowledge_queries_enabled=False,
    )
    result = _project_compiled_knowledge(
        projection,
        request,
        compilation,
        multi_root,
        materialize_diagnoses=False,
        selected_action_id=selected_action_id,
        exact_solver=exact_solver,
        correctness_capacities=manifest.correctness,
        boundary_zero=True,
        selected_license_capacity=selected_license_capacity,
        selected_physical_predicate_width=manifest.topology.hand_size,
    )
    assert isinstance(result, HSMResult)
    return result


def validate_chronological_compilation(
    compilation: ChronologicalKnowledgeCompilation,
    manifest: CapacityManifest,
) -> None:
    """Validate every emitted row against the selected generated manifest.

    Args:
        compilation: Transient program and observer-facing hand projection.
        manifest: Generated capacities used to allocate the program.

    Raises:
        ValueError: If any row violates the reviewed structural manifest.
    """

    validate_constraint_program(compilation.program, manifest)
    validate_query_dependencies(compilation.program)
    NUM_CLASSIFIERS,
