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
from .canonical_semantics import (
    CanonicalSignedDNF,
    canonical_already_gotten,
    canonical_clue_identity_bits,
    canonical_focused_save_meanings,
    canonical_gtp_duplicate_projection,
    canonical_gtp_unary_duplicate_identity_masks,
    canonical_prefer_exact_identity_candidates,
    canonical_finesse_qualifying_owner_mask,
    canonical_finesse_owner,
    canonical_hidden_source_finesse_uniqueness,
    canonical_gtp,
    canonical_gtp_identity_domain,
    canonical_gtp_payload,
    canonical_save_principle,
    canonical_successful_play_identity_outcome,
    canonical_trash_identity_mask,
    canonical_two_save_visible_copy_eligibility,
    canonical_two_save_visible_copy_dnf,
    canonical_visible_copy_matches,
)
from .focused_clues import (
    select_chop_slot,
    select_finesse_position_slot,
    select_focus_slot,
)
from .contract import (
    MAX_ACTIONS,
    MAX_BOUNDARIES,
    MAX_CARDS,
    MAX_CONNECTIONS,
    MAX_DIAGNOSTIC_OUTPUTS,
    MAX_HAND_SIZE,
    MAX_HSM_PROFILE_DECISIONS,
    MAX_PLAYERS,
    MAX_PHYSICAL_PREDICATE_ATOMS,
    MAX_PHYSICAL_PREDICATE_CLAUSES,
    MAX_TRANSITIONS,
    NUM_CLASSIFIERS,
    NUM_FOCUSED_MEANINGS,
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
    HSMExactDiagnoses,
    HSMExactFullDiagnosticComputation,
    HSMExactPhysicalGuardClauses,
    ModeledSelfBeliefs,
    HSMConsensusProjection,
    HSMResult,
    MistakenActions,
    ObligationKind,
    SolverDiagnostics,
    empty_hsm_result,
)
from .manifests import (
    CapacityManifest,
    CorrectnessCapacities,
    ProgramTable,
    correlated_duplicate_predicate_count,
    guarded_clue_physical_predicate_set_count,
    license_contribution_count,
    root_action_license_count,
    selected_action_license_count,
)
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
    PredicateFormulaKind,
    ProgressState,
    WitnessKind,
    compiled_program_invariant_defect as _program_invariant_defect,
    empty_constraint_program,
    validate_constraint_program,
)
from .physical_semantics import (
    PhysicalPredicateSetOpportunities,
    pack_physical_predicate_sets,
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
_LICENSE_CONTRIBUTION_COUNT = license_contribution_count(MAX_HAND_SIZE)
_MAX_PLAY_PREREQUISITES = MAX_HAND_SIZE
_MAX_HISTORICAL_FOCUS_LANES = 5
_PHYSICAL_SEMANTIC_VARIANT_COUNT = MAX_PLAYERS + 1
_TWO_SAVE_PHYSICAL_SEMANTIC_VARIANT = MAX_PLAYERS
_ROOT_PHYSICAL_SEMANTIC_SET_COUNT = (
    _MAX_HISTORICAL_FOCUS_LANES * _PHYSICAL_SEMANTIC_VARIANT_COUNT
)
_GUARDED_CLUE_LICENSE_ROWS_PER_SET = 3
_GUARDED_CLUE_LICENSE_COUNT = (
    _ROOT_PHYSICAL_SEMANTIC_SET_COUNT * _GUARDED_CLUE_LICENSE_ROWS_PER_SET
)
_CORRELATED_DUPLICATE_PREDICATE_COUNT = correlated_duplicate_predicate_count(
    MAX_PLAYERS,
    MAX_HAND_SIZE,
)


def _pack_public_play_prerequisites(
    prerequisite_card_ids: jnp.ndarray,
    prerequisite_identities: jnp.ndarray,
    prerequisite_count: jnp.ndarray,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Pack compact prerequisite facts into the public Stable Card width.

    Internal Play semantics need at most one prerequisite per hand slot. The
    public contract retains a ``MAX_CARDS`` axis, so every producer crosses
    that representation boundary through this adapter. Invalid internal and
    public suffixes are canonicalized before any identity bit is shifted.

    Args:
        prerequisite_card_ids: Compact Stable Card IDs ending in the internal
            prerequisite axis.
        prerequisite_identities: Compact identity indices with the same shape.
        prerequisite_count: Number of valid prerequisites per leading row.

    Returns:
        Public-width prerequisite Stable Card IDs and packed identity masks.
    """

    internal_axis = jnp.arange(_MAX_PLAY_PREREQUISITES, dtype=jnp.int16)
    internal_valid = internal_axis < prerequisite_count[..., None]
    internal_cards = jnp.where(internal_valid, prerequisite_card_ids, -1)
    internal_identity_masks = jnp.where(
        internal_valid,
        jnp.left_shift(
            jnp.uint32(1),
            jnp.clip(
                prerequisite_identities,
                0,
                NUM_IDENTITIES - 1,
            ).astype(jnp.uint32),
        ),
        jnp.uint32(0),
    )
    public_shape = prerequisite_card_ids.shape[:-1] + (MAX_CARDS,)
    public_cards = jnp.full(public_shape, -1, dtype=prerequisite_card_ids.dtype)
    public_identity_masks = jnp.zeros(public_shape, dtype=jnp.uint32)
    return (
        public_cards.at[..., :_MAX_PLAY_PREREQUISITES].set(internal_cards),
        public_identity_masks.at[..., :_MAX_PLAY_PREREQUISITES].set(
            internal_identity_masks
        ),
    )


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
    already_gotten_by_card: jnp.ndarray,
) -> jnp.ndarray:
    """Return identities with at least two currently gotten known copies."""

    hands = archive.hand_card_ids[boundary]
    valid = hands >= 0
    safe_hands = jnp.clip(hands, 0, MAX_CARDS - 1)
    gotten = valid & already_gotten_by_card[safe_hands]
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
        gotten[:, :, None]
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


def _source_observer_identity_domains(
    archive: ObserverReplayProjection,
    boundary: jnp.ndarray,
    observer: jnp.ndarray,
    literal_identity_domains: jnp.ndarray,
    effective_identity_mask_by_card: jnp.ndarray,
) -> jnp.ndarray:
    """Return the identities available to a clue source at one boundary.

    A player sees every other hand, while their own hand is constrained only
    by literal clues and surviving Prompt/Finesse obligations. The archive's
    physical domains remain outer-observer relative, so a card hidden from the
    evaluation observer stays symbolic and can be resolved by exact guards.

    Args:
        archive: Privacy-safe replay projection for the outer observer.
        boundary: Replay Boundary at which the source acts.
        observer: Player whose source-time knowledge is reconstructed.
        literal_identity_domains: Cached clue-literal domains for ``observer``
            at ``boundary``.
        effective_identity_mask_by_card: Invisible-clue domains contributed by
            surviving Prompt/Finesse obligations.

    Returns:
        One observer-relative identity domain per Stable Card ID.
    """

    own_domains = jnp.where(
        effective_identity_mask_by_card != 0,
        effective_identity_mask_by_card,
        literal_identity_domains,
    )
    visible_domains = jnp.where(
        effective_identity_mask_by_card != 0,
        effective_identity_mask_by_card,
        archive.card_identity_mask,
    )
    owned_by_observer = archive.card_owner_seat[boundary] == observer
    return jnp.where(
        owned_by_observer,
        own_domains,
        visible_domains,
    )


def _owner_relative_identity_domains(
    literal_identity_masks_by_player: jnp.ndarray,
    card_owner: jnp.ndarray,
    effective_identity_mask_by_card: jnp.ndarray,
) -> jnp.ndarray:
    """Return each in-hand card's domain from its owner's perspective.

    Prompt candidates are interpreted by the player expected to act, rather
    than by choosing a physical identity visible to the clue giver. Surviving
    obligations are authoritative invisible clues for every owner.

    Args:
        literal_identity_masks_by_player: Literal domains on player and Stable
            Card axes at one Replay Boundary.
        card_owner: Owner seat for every Stable Card ID.
        effective_identity_mask_by_card: Invisible-clue domains from surviving
            Prompt/Finesse obligations.

    Returns:
        One owner-relative identity domain per Stable Card ID.
    """

    safe_owner = jnp.clip(card_owner, 0, MAX_PLAYERS - 1)
    card_axis = jnp.arange(MAX_CARDS, dtype=jnp.int32)
    literal_owner_domain = literal_identity_masks_by_player[
        safe_owner,
        card_axis,
    ]
    return jnp.where(
        effective_identity_mask_by_card != 0,
        effective_identity_mask_by_card,
        literal_owner_domain,
    )


def _canonical_play_connection_projection(
    *,
    focus_identity: jnp.ndarray,
    focus_card_id: jnp.ndarray,
    giver: jnp.ndarray,
    recipient: jnp.ndarray,
    num_players: jnp.ndarray,
    fireworks: jnp.ndarray,
    hand_card_ids: jnp.ndarray,
    card_in_hand: jnp.ndarray,
    card_owner: jnp.ndarray,
    card_slot: jnp.ndarray,
    already_gotten_by_card: jnp.ndarray,
    prompt_identity_domains: jnp.ndarray,
    finesse_identity_domains: jnp.ndarray,
    blocked_finesse_owner: jnp.ndarray,
) -> CanonicalPlayConnectionProjection:
    """Project canonical Level-1 connectors for each focused identity.

    The leading axis enumerates alternative focused identities. Prompt
    candidates use the prospective owner's clue/effective domain, Prompt has
    precedence, and a Finesse requires one qualifying owner strictly between
    giver and recipient.

    Args:
        focus_identity: Candidate focused identities on one leading axis.
        focus_card_id: Focused Stable Card ID aligned with ``focus_identity``.
        giver: Clue giver seat.
        recipient: Clue recipient aligned with ``focus_identity``.
        num_players: Active topology player count.
        fireworks: Next playable rank by color.
        hand_card_ids: Current hands on player and hand-slot axes.
        card_in_hand: In-hand membership by Stable Card ID.
        card_owner: Current owner by Stable Card ID.
        card_slot: Current hand slot by Stable Card ID.
        already_gotten_by_card: Canonical literal-plus-obligation state.
        prompt_identity_domains: Identity domain understood by each candidate
            card's owner.
        finesse_identity_domains: Identity domain visible to the clue source
            for each owner's finesse-position card.
        blocked_finesse_owner: Owners with an unresolved Finesse already.

    Returns:
        Shared prerequisite, Prompt, Finesse, and waiting-Play facts.
    """

    prerequisite_axis = jnp.arange(
        _MAX_PLAY_PREREQUISITES,
        dtype=jnp.int16,
    )
    card_axis = jnp.arange(MAX_CARDS, dtype=jnp.int16)
    owner_axis = jnp.arange(MAX_PLAYERS, dtype=jnp.int8)
    focus_color = focus_identity // 5
    focus_rank = focus_identity % 5
    playable_rank = fireworks[focus_color].astype(jnp.int16)
    prerequisite_count = jnp.maximum(
        focus_rank.astype(jnp.int16) - playable_rank,
        0,
    )
    prerequisite_needed = (
        prerequisite_axis[None, :] < prerequisite_count[:, None]
    )
    prerequisite_identities = (
        focus_color[:, None].astype(jnp.int16) * 5
        + playable_rank[:, None]
        + prerequisite_axis[None, :]
    )
    prerequisite_bits = jnp.left_shift(
        jnp.uint32(1),
        jnp.clip(
            prerequisite_identities,
            0,
            NUM_IDENTITIES - 1,
        ).astype(jnp.uint32),
    )
    prerequisite_possible = (
        prompt_identity_domains[None, None, :]
        & prerequisite_bits[:, :, None]
    ) != 0
    candidate_match = (
        prerequisite_needed[:, :, None]
        & already_gotten_by_card[None, None, :]
        & card_in_hand[None, None, :]
        & (card_owner[None, None, :] >= 0)
        & prerequisite_possible
        & (card_axis[None, None, :] != focus_card_id[:, None, None])
    )
    candidate_match = canonical_prefer_exact_identity_candidates(
        candidate_match,
        prompt_identity_domains,
        prerequisite_bits,
    )
    prompt_owner_has_candidate = jnp.any(
        candidate_match[:, :, None, :]
        & (
            card_owner[None, None, None, :]
            == owner_axis[None, None, :, None]
        ),
        axis=3,
    )
    prompt_owner_count = jnp.sum(
        prompt_owner_has_candidate,
        axis=2,
        dtype=jnp.int8,
    )
    prompt_owner = jnp.argmax(
        prompt_owner_has_candidate,
        axis=2,
    ).astype(jnp.int8)
    prompt_found = prompt_owner_count == 1
    selected_prompt_candidate = (
        candidate_match
        & prompt_found[:, :, None]
        & (
            card_owner[None, None, :]
            == prompt_owner[:, :, None]
        )
    )
    candidate_sort_key = jnp.where(
        selected_prompt_candidate,
        MAX_HAND_SIZE - 1 - card_slot[None, None, :],
        MAX_HAND_SIZE + card_axis[None, None, :],
    )
    candidate_card_ids = jnp.argsort(candidate_sort_key, axis=2)[
        :, :, :MAX_HAND_SIZE
    ].astype(jnp.int8)
    candidate_counts = jnp.sum(
        selected_prompt_candidate,
        axis=2,
        dtype=jnp.int8,
    )

    safe_hands = jnp.clip(hand_card_ids, 0, MAX_CARDS - 1)
    finesse_slot = select_finesse_position_slot(
        hand_card_ids >= 0,
        already_gotten_by_card[safe_hands],
    )
    finesse_card_by_owner = jnp.take_along_axis(
        hand_card_ids,
        jnp.clip(finesse_slot, 0, MAX_HAND_SIZE - 1)[:, None],
        axis=1,
    )[:, 0]
    safe_finesse_card = jnp.clip(
        finesse_card_by_owner,
        0,
        MAX_CARDS - 1,
    )
    qualifying_finesse_owner = canonical_finesse_qualifying_owner_mask(
        finesse_card_by_owner=finesse_card_by_owner[None, :],
        finesse_identity_mask_by_owner=(
            finesse_identity_domains[safe_finesse_card][None, :]
        ),
        prerequisite_identity=prerequisite_identities[:, 0],
        blocked_owner_mask=blocked_finesse_owner[None, :],
    )
    finesse_owner, finesse_established = canonical_finesse_owner(
        giver=giver,
        recipient=recipient,
        num_players=num_players,
        qualifying_owner_mask=qualifying_finesse_owner,
        prompt_candidate_exists=prompt_owner_count[:, 0] != 0,
    )
    finesse_card = finesse_card_by_owner[
        jnp.clip(finesse_owner, 0, MAX_PLAYERS - 1)
    ]
    finesse_found = (
        prerequisite_needed
        & (prerequisite_axis[None, :] == 0)
        & finesse_established[:, None]
    )
    candidate_slot_axis = jnp.arange(MAX_HAND_SIZE, dtype=jnp.int8)
    candidate_card_ids = jnp.where(
        finesse_found[:, :, None]
        & (candidate_slot_axis[None, None, :] == 0),
        finesse_card[:, None, None],
        candidate_card_ids,
    )
    candidate_counts = jnp.where(
        finesse_found,
        jnp.asarray(1, dtype=jnp.int8),
        candidate_counts,
    )
    candidate_card_ids = jnp.where(
        candidate_slot_axis[None, None, :] < candidate_counts[:, :, None],
        candidate_card_ids,
        jnp.asarray(-1, dtype=jnp.int8),
    )
    prerequisite_card_ids = jnp.where(
        prerequisite_needed & (candidate_counts > 0),
        candidate_card_ids[:, :, 0],
        jnp.asarray(MAX_CARDS, dtype=jnp.int8),
    )
    found = prompt_found | finesse_found
    waiting_play = (prerequisite_count > 0) & jnp.all(
        ~prerequisite_needed | found,
        axis=1,
    )
    return CanonicalPlayConnectionProjection(
        prerequisite_count=prerequisite_count,
        prerequisite_identities=prerequisite_identities,
        candidate_card_ids=candidate_card_ids,
        candidate_counts=candidate_counts,
        prerequisite_card_ids=prerequisite_card_ids,
        prompt_owner_count=prompt_owner_count,
        prompt_owner=prompt_owner,
        finesse_card_by_owner=finesse_card_by_owner,
        finesse_owner=finesse_owner,
        finesse_found=finesse_found,
        waiting_play=waiting_play,
        prompt_connection=waiting_play & (prompt_owner_count[:, 0] == 1),
        finesse_connection=waiting_play & finesse_found[:, 0],
    )


def _identity_lanes(
    identity_domain: jnp.ndarray,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Expand a clue-compatible domain into fixed singleton identity lanes.

    A color or rank clue can leave at most five possible identities. Padding
    remains structurally invalid instead of acquiring the first identity as a
    representative value.

    Args:
        identity_domain: Observer-safe Physical Card Identity domain.

    Returns:
        Lane validity, singleton identity indices, and singleton masks.
    """

    identity_axis = jnp.arange(NUM_IDENTITIES, dtype=jnp.int16)
    identity_bits = jnp.left_shift(
        jnp.uint32(1),
        identity_axis.astype(jnp.uint32),
    )
    possible = (identity_domain & identity_bits) != 0
    identity_count = jnp.sum(possible, dtype=jnp.int8)
    identities = jnp.nonzero(
        possible,
        size=_MAX_HISTORICAL_FOCUS_LANES,
        fill_value=0,
    )[0].astype(jnp.int16)
    lane_valid = (
        jnp.arange(_MAX_HISTORICAL_FOCUS_LANES, dtype=jnp.int8)
        < identity_count
    )
    identity_masks = jnp.where(
        lane_valid,
        jnp.left_shift(jnp.uint32(1), identities.astype(jnp.uint32)),
        jnp.uint32(0),
    )
    return lane_valid, identities, identity_masks


def _historical_new_side_card_source_mask(
    archive: ObserverReplayProjection,
    boundary: jnp.ndarray,
    current_cards: jnp.ndarray,
    card_valid: jnp.ndarray,
    disabled_source_transitions: jnp.ndarray,
    timeline: HistoricalSemanticTimeline,
) -> jnp.ndarray:
    """Return active source clues that newly touched each current side card."""

    source_count = timeline.focus_card_id.shape[0]
    source_slice = slice(0, source_count)
    transition_axis = jnp.arange(source_count, dtype=jnp.int16)
    clue = (
        (transition_axis < boundary)
        & ~disabled_source_transitions[source_slice]
        & (
            (
                archive.transition_action_kind[source_slice]
                == int(ActionKind.REVEAL_COLOR)
            )
            | (
                archive.transition_action_kind[source_slice]
                == int(ActionKind.REVEAL_RANK)
            )
        )
    )
    safe_current_cards = jnp.clip(current_cards, 0, MAX_CARDS - 1)
    return (
        clue[:, None]
        & card_valid[None, :]
        & archive.touched_card_mask[source_slice, safe_current_cards]
        & ~timeline.already_gotten_before[:source_count, safe_current_cards]
        & (timeline.focus_card_id[:, None] != current_cards[None, :])
    )


def _historical_side_good_touch_identity_masks(
    archive: ObserverReplayProjection,
    boundary: jnp.ndarray,
    card_notes: CardNotes,
    disabled_source_transitions: jnp.ndarray,
    timeline: HistoricalSemanticTimeline,
) -> jnp.ndarray:
    """Return source-faithful side-card Good Touch contributions.

    The returned axes are source transition and current hand slot. The tape
    owns the source-boundary GTP calculation; this materializer only filters
    those cached domains by current Card Notes and source retraction.
    """

    current_cards = card_notes.stable_card_id
    source_side_card = _historical_new_side_card_source_mask(
        archive,
        boundary,
        current_cards,
        card_notes.valid,
        disabled_source_transitions,
        timeline,
    )
    safe_current_cards = jnp.clip(current_cards, 0, MAX_CARDS - 1)
    cached_domains = timeline.good_touch_identity_mask_by_source_card[
        :, safe_current_cards
    ]
    return jnp.where(
        source_side_card,
        cached_domains & card_notes.candidate_identity_mask[None, :],
        jnp.uint32(0),
    )


@struct.dataclass
class CanonicalPlayConnectionProjection:
    """Phase-independent Prompt/Finesse connector facts for focused identities."""

    prerequisite_count: jnp.ndarray
    prerequisite_identities: jnp.ndarray
    candidate_card_ids: jnp.ndarray
    candidate_counts: jnp.ndarray
    prerequisite_card_ids: jnp.ndarray
    prompt_owner_count: jnp.ndarray
    prompt_owner: jnp.ndarray
    finesse_card_by_owner: jnp.ndarray
    finesse_owner: jnp.ndarray
    finesse_found: jnp.ndarray
    waiting_play: jnp.ndarray
    prompt_connection: jnp.ndarray
    finesse_connection: jnp.ndarray


@struct.dataclass
class HistoricalSemanticTimeline:
    """Canonical historical focus and effective-clue geometry."""

    focus_card_id: jnp.ndarray
    good_touch_identity_mask_by_source_card: jnp.ndarray
    literal_identity_mask_before: jnp.ndarray
    already_gotten_before: jnp.ndarray
    effective_identity_mask_before: jnp.ndarray
    blocked_finesse_owner_before: jnp.ndarray


@struct.dataclass
class HistoricalSourceFacts:
    """Source-boundary semantics for every historical clue transition."""

    active: jnp.ndarray
    play_established: jnp.ndarray
    good_touch_accepted: jnp.ndarray
    focus_card_id: jnp.ndarray
    focus_identity_mask: jnp.ndarray
    prerequisite_count: jnp.ndarray
    prerequisite_identities: jnp.ndarray
    prerequisite_kinds: jnp.ndarray
    prerequisite_owners: jnp.ndarray
    candidate_card_ids: jnp.ndarray
    candidate_counts: jnp.ndarray


@struct.dataclass
class HistoricalBoundaryProjection:
    """Surviving historical meanings projected at one Replay Boundary."""

    connection_supported: jnp.ndarray
    focus_identity_mask: jnp.ndarray
    current_prerequisite: jnp.ndarray
    obligation_valid: jnp.ndarray
    obligation_kind: jnp.ndarray
    obligation_owner: jnp.ndarray
    candidate_card_ids: jnp.ndarray
    candidate_count: jnp.ndarray
    current_candidate_index: jnp.ndarray
    current_candidate_card_id: jnp.ndarray
    current_candidate_card_ids_by_prerequisite: jnp.ndarray


@struct.dataclass
class HistoricalSemanticTape:
    """Root-independent historical chronology compiled through one boundary."""

    built_through_boundary: jnp.ndarray
    sources: HistoricalSourceFacts
    boundary_projections: HistoricalBoundaryProjection
    timeline: HistoricalSemanticTimeline


@struct.dataclass
class HistoricalSemanticReplay:
    """One boundary view shared by every historical semantic consumer."""

    result: HSMResult
    sources: HistoricalSourceFacts
    target: HistoricalBoundaryProjection
    timeline: HistoricalSemanticTimeline
    ready_play_source_by_card: jnp.ndarray


@struct.dataclass
class ProjectedBaseKnowledge:
    """Projected result paired with the replay facts used to derive it."""

    result: HSMResult
    historical_replay: HistoricalSemanticReplay


def _empty_historical_source_facts() -> HistoricalSourceFacts:
    """Return padding for one historical clue source."""

    return HistoricalSourceFacts(
        active=jnp.asarray(False),
        play_established=jnp.asarray(False),
        good_touch_accepted=jnp.asarray(False),
        focus_card_id=jnp.asarray(-1, dtype=jnp.int8),
        focus_identity_mask=jnp.asarray(0, dtype=jnp.uint32),
        prerequisite_count=jnp.asarray(0, dtype=jnp.int16),
        prerequisite_identities=jnp.full(
            (_MAX_PLAY_PREREQUISITES,),
            -1,
            dtype=jnp.int16,
        ),
        prerequisite_kinds=jnp.zeros(
            (_MAX_PLAY_PREREQUISITES,),
            dtype=jnp.uint8,
        ),
        prerequisite_owners=jnp.full(
            (_MAX_PLAY_PREREQUISITES,),
            -1,
            dtype=jnp.int8,
        ),
        candidate_card_ids=jnp.full(
            (_MAX_PLAY_PREREQUISITES, MAX_HAND_SIZE),
            -1,
            dtype=jnp.int8,
        ),
        candidate_counts=jnp.zeros(
            (_MAX_PLAY_PREREQUISITES,),
            dtype=jnp.int8,
        ),
    )


def _batch_historical_source_facts(
    source_capacity: int,
) -> HistoricalSourceFacts:
    """Return empty guarded lanes for every bounded clue transition."""

    return jax.tree.map(
        lambda value: jnp.broadcast_to(
            value,
            (
                source_capacity,
                _MAX_HISTORICAL_FOCUS_LANES,
            )
            + value.shape,
        ),
        _empty_historical_source_facts(),
    )


def _literal_gotten_by_boundary(
    archive: ObserverReplayProjection,
    transition_capacity: int,
) -> jnp.ndarray:
    """Return literal clue touches before every legal Replay Boundary."""

    touched_through_transition = (
        jnp.cumsum(
            archive.touched_card_mask[:transition_capacity].astype(jnp.int16),
            axis=0,
        )
        > 0
    )
    return jnp.concatenate(
        (
            jnp.zeros((1, MAX_CARDS), dtype=jnp.bool_),
            touched_through_transition,
        ),
        axis=0,
    )


def _literal_identity_masks_by_boundary_and_observer(
    archive: ObserverReplayProjection,
    transition_capacity: int,
) -> jnp.ndarray:
    """Vectorize every observer's literal domain at every Replay Boundary."""

    transition_slice = slice(0, transition_capacity)
    identity_axis = jnp.arange(NUM_IDENTITIES, dtype=jnp.int16)
    identity_bits = jnp.left_shift(
        jnp.uint32(1),
        identity_axis.astype(jnp.uint32),
    )
    event_matches_identity = jnp.where(
        archive.transition_clue_is_color[transition_slice, None],
        identity_axis[None, :]
        // 5
        == archive.transition_clue_value[transition_slice, None],
        identity_axis[None, :]
        % 5
        == archive.transition_clue_value[transition_slice, None],
    )
    event_identity_mask = jnp.bitwise_or.reduce(
        jnp.where(
            event_matches_identity,
            identity_bits[None, :],
            jnp.uint32(0),
        ),
        axis=1,
    )
    event_allowed_mask = jnp.where(
        archive.touched_card_mask[transition_slice],
        event_identity_mask[:, None],
        jnp.bitwise_xor(
            event_identity_mask,
            jnp.uint32(_FULL_IDENTITY_MASK),
        )[:, None],
    )
    card_axis = jnp.arange(MAX_CARDS, dtype=jnp.int8)
    card_was_in_hand = jnp.any(
        archive.hand_card_ids[transition_slice, :, :, None]
        == card_axis[None, None, None, :],
        axis=2,
    )
    player_axis = jnp.arange(MAX_PLAYERS, dtype=jnp.int8)
    clue = (
        (
            archive.transition_action_kind[transition_slice]
            == int(ActionKind.REVEAL_COLOR)
        )
        | (
            archive.transition_action_kind[transition_slice]
            == int(ActionKind.REVEAL_RANK)
        )
    )
    clue_to_observer = clue[:, None] & (
        archive.transition_target_player[transition_slice, None]
        == player_axis[None, :]
    )
    event_constraint = jnp.where(
        clue_to_observer[:, :, None] & card_was_in_hand,
        event_allowed_mask[:, None, :],
        jnp.uint32(_FULL_IDENTITY_MASK),
    )
    domains_through_transition = lax.associative_scan(
        jnp.bitwise_and,
        event_constraint,
        axis=0,
    )
    return jnp.concatenate(
        (
            jnp.full(
                (1, MAX_PLAYERS, MAX_CARDS),
                _FULL_IDENTITY_MASK,
                dtype=jnp.uint32,
            ),
            domains_through_transition,
        ),
        axis=0,
    )


def _successful_play_by_boundary(
    archive: ObserverReplayProjection,
    transition_capacity: int,
) -> jnp.ndarray:
    """Return successful-play membership before every Replay Boundary."""

    card_axis = jnp.arange(MAX_CARDS, dtype=jnp.int16)
    played_at_transition = archive.play_successful[:transition_capacity, None] & (
        archive.transition_card_id[:transition_capacity, None]
        == card_axis[None, :]
    )
    return jnp.concatenate(
        (
            jnp.zeros((1, MAX_CARDS), dtype=jnp.bool_),
            jnp.cumsum(played_at_transition.astype(jnp.int8), axis=0) > 0,
        ),
        axis=0,
    )


def _empty_historical_semantic_timeline(
    archive: ObserverReplayProjection,
) -> HistoricalSemanticTimeline:
    """Return the no-history geometry used by the boundary-zero executable."""

    return HistoricalSemanticTimeline(
        focus_card_id=archive.focus_card_id,
        good_touch_identity_mask_by_source_card=jnp.zeros(
            (MAX_TRANSITIONS, MAX_CARDS),
            dtype=jnp.uint32,
        ),
        literal_identity_mask_before=jnp.full(
            (MAX_BOUNDARIES, MAX_PLAYERS, MAX_CARDS),
            _FULL_IDENTITY_MASK,
            dtype=jnp.uint32,
        ),
        already_gotten_before=jnp.zeros(
            (MAX_BOUNDARIES, MAX_CARDS),
            dtype=jnp.bool_,
        ),
        effective_identity_mask_before=jnp.zeros(
            (MAX_BOUNDARIES, MAX_CARDS),
            dtype=jnp.uint32,
        ),
        blocked_finesse_owner_before=jnp.zeros(
            (MAX_BOUNDARIES, MAX_PLAYERS),
            dtype=jnp.bool_,
        ),
    )


def _project_historical_sources_at_boundary(
    archive: ObserverReplayProjection,
    boundary: jnp.ndarray,
    sources: HistoricalSourceFacts,
    literal_identity_masks: jnp.ndarray,
    successful_play_before: jnp.ndarray,
) -> HistoricalBoundaryProjection:
    """Advance and validate every accepted source at one Replay Boundary."""

    source_count = sources.active.shape[0]
    source_axis = jnp.arange(source_count, dtype=jnp.int16)
    prerequisite_axis = jnp.arange(
        _MAX_PLAY_PREREQUISITES,
        dtype=jnp.int16,
    )
    candidate_axis = jnp.arange(MAX_HAND_SIZE, dtype=jnp.int8)
    prerequisite_valid = (
        prerequisite_axis[None, None, :]
        < sources.prerequisite_count[:, :, None]
    )
    prerequisite_identity = sources.prerequisite_identities
    safe_prerequisite_identity = jnp.clip(
        prerequisite_identity,
        0,
        NUM_IDENTITIES - 1,
    )
    prerequisite_color = safe_prerequisite_identity // 5
    prerequisite_rank = safe_prerequisite_identity % 5
    prerequisite_fulfilled = (
        archive.fireworks[boundary, prerequisite_color] > prerequisite_rank
    )

    candidate_valid = (
        candidate_axis[None, None, None, :]
        < sources.candidate_counts[:, :, :, None]
    )
    candidate_cards = sources.candidate_card_ids
    safe_candidate_cards = jnp.clip(candidate_cards, 0, MAX_CARDS - 1)
    candidate_in_hand = (
        archive.card_zone[boundary, safe_candidate_cards] == int(CardZone.HAND)
    )
    candidate_identity_domain = archive.card_identity_mask[safe_candidate_cards]
    candidate_successful_play = successful_play_before[
        boundary,
        safe_candidate_cards,
    ]
    _, successful_nonmatching = canonical_successful_play_identity_outcome(
        candidate_successful_play,
        candidate_identity_domain,
        prerequisite_identity[:, :, :, None],
    )
    successful_nonmatching &= candidate_valid
    current_candidate_index_by_prerequisite = jnp.min(
        jnp.where(
            candidate_valid & ~successful_nonmatching,
            candidate_axis[None, None, None, :],
            MAX_HAND_SIZE,
        ),
        axis=3,
    )
    safe_candidate_index = jnp.clip(
        current_candidate_index_by_prerequisite,
        0,
        MAX_HAND_SIZE - 1,
    )
    current_candidate_exists = (
        current_candidate_index_by_prerequisite < sources.candidate_counts
    )
    current_candidate_by_prerequisite = jnp.take_along_axis(
        candidate_cards,
        safe_candidate_index[:, :, :, None],
        axis=3,
    )[:, :, :, 0]
    current_candidate_identity_domain = jnp.take_along_axis(
        candidate_identity_domain,
        safe_candidate_index[:, :, :, None],
        axis=3,
    )[:, :, :, 0]
    current_candidate_successful_play = jnp.take_along_axis(
        candidate_successful_play,
        safe_candidate_index[:, :, :, None],
        axis=3,
    )[:, :, :, 0]
    current_candidate_by_prerequisite = jnp.where(
        current_candidate_exists,
        current_candidate_by_prerequisite,
        jnp.int8(-1),
    )
    current_candidate_in_hand = jnp.take_along_axis(
        candidate_in_hand,
        safe_candidate_index[:, :, :, None],
        axis=3,
    )[:, :, :, 0] & current_candidate_exists
    safe_current_candidate = jnp.clip(
        current_candidate_by_prerequisite,
        0,
        MAX_CARDS - 1,
    )
    current_candidate_owner = archive.card_owner_seat[
        boundary,
        safe_current_candidate,
    ]
    safe_current_candidate_owner = jnp.clip(
        current_candidate_owner,
        0,
        MAX_PLAYERS - 1,
    )
    prerequisite_bits = jnp.left_shift(
        jnp.uint32(1),
        safe_prerequisite_identity.astype(jnp.uint32),
    )
    current_candidate_still_possible = (
        literal_identity_masks[
            boundary,
            safe_current_candidate_owner,
            safe_current_candidate,
        ]
        & prerequisite_bits
        != 0
    )
    current_candidate_supported = (
        current_candidate_in_hand
        & (current_candidate_owner == sources.prerequisite_owners)
        & current_candidate_still_possible
    )
    (
        current_candidate_played_correctly,
        _,
    ) = canonical_successful_play_identity_outcome(
        current_candidate_successful_play,
        current_candidate_identity_domain,
        prerequisite_identity,
    )
    current_candidate_played_correctly &= (
        current_candidate_exists & prerequisite_fulfilled
    )
    every_prerequisite_supported = jnp.all(
        ~prerequisite_valid
        | current_candidate_supported
        | current_candidate_played_correctly,
        axis=2,
    )
    safe_focus = jnp.clip(sources.focus_card_id, 0, MAX_CARDS - 1)
    focus_in_hand = (
        archive.card_zone[boundary, safe_focus] == int(CardZone.HAND)
    )
    raw_connection_supported = (
        sources.active
        & sources.play_established
        & sources.good_touch_accepted
        & (source_axis[:, None] < boundary)
        & focus_in_hand
        & every_prerequisite_supported
    )

    # A hidden focus may support several distinct connection meanings. Until
    # public response chronology distinguishes them, only a semantically
    # identical group can be projected as one concrete connection. A played
    # source candidate is lane-local evidence and admits exactly the meanings
    # that owned that response; this is what disambiguates a fulfilled Finesse
    # without choosing the focus's hidden physical identity.
    lane_count = _MAX_HISTORICAL_FOCUS_LANES
    grouped_possible = (
        sources.active
        & sources.play_established
        & sources.good_touch_accepted
    )
    grouped_supported = raw_connection_supported
    lane_axis = jnp.arange(lane_count, dtype=jnp.int8)
    first_supported_lane = jnp.min(
        jnp.where(grouped_supported, lane_axis[None, :], lane_count),
        axis=1,
    )
    safe_first_supported_lane = jnp.clip(
        first_supported_lane,
        0,
        lane_count - 1,
    )

    def matches_first_supported_lane(values: jnp.ndarray) -> jnp.ndarray:
        """Compare every source lane with its first surviving meaning."""

        grouped = values
        gather_index = safe_first_supported_lane.reshape(
            (source_count, 1) + (1,) * (grouped.ndim - 2)
        )
        gather_index = jnp.broadcast_to(
            gather_index,
            (source_count, 1) + grouped.shape[2:],
        )
        reference = jnp.take_along_axis(grouped, gather_index, axis=1)
        equal = grouped == reference
        if grouped.ndim > 2:
            equal = jnp.all(equal, axis=tuple(range(2, grouped.ndim)))
        return equal

    same_semantics = (
        matches_first_supported_lane(sources.prerequisite_count)
        & matches_first_supported_lane(sources.prerequisite_identities)
        & matches_first_supported_lane(sources.prerequisite_kinds)
        & matches_first_supported_lane(sources.prerequisite_owners)
        & matches_first_supported_lane(sources.candidate_card_ids)
        & matches_first_supported_lane(sources.candidate_counts)
    )
    every_possible_lane_supported = jnp.all(
        ~grouped_possible | grouped_supported,
        axis=1,
    )
    all_supported_semantics_equal = (
        jnp.any(grouped_possible, axis=1)
        & every_possible_lane_supported
        & jnp.all(~grouped_possible | same_semantics, axis=1)
    )
    response_observed = jnp.any(
        candidate_valid & candidate_successful_play,
        axis=(2, 3),
    )
    representative_lane = (
        lane_axis[None, :] == first_supported_lane[:, None]
    )
    selected_lane = grouped_supported & jnp.where(
        all_supported_semantics_equal[:, None],
        representative_lane,
        response_observed,
    )
    connection_supported = selected_lane
    grouped_focus_masks = sources.focus_identity_mask
    equivalent_focus_mask = jnp.bitwise_or.reduce(
        jnp.where(grouped_supported, grouped_focus_masks, jnp.uint32(0)),
        axis=1,
    )
    projected_focus_identity_mask = jnp.where(
        all_supported_semantics_equal[:, None] & representative_lane,
        equivalent_focus_mask[:, None],
        grouped_focus_masks,
    )
    projected_focus_identity_mask = jnp.where(
        connection_supported,
        projected_focus_identity_mask,
        jnp.uint32(0),
    )
    current_prerequisite = jnp.min(
        jnp.where(
            prerequisite_valid & ~prerequisite_fulfilled,
            prerequisite_axis[None, None, :],
            _MAX_PLAY_PREREQUISITES,
        ),
        axis=2,
    )
    safe_current_prerequisite = jnp.clip(
        current_prerequisite,
        0,
        _MAX_PLAY_PREREQUISITES - 1,
    )
    obligation_valid = connection_supported & (
        current_prerequisite < sources.prerequisite_count
    )
    obligation_kind = jnp.take_along_axis(
        sources.prerequisite_kinds,
        safe_current_prerequisite[:, :, None],
        axis=2,
    )[:, :, 0]
    obligation_owner = jnp.take_along_axis(
        sources.prerequisite_owners,
        safe_current_prerequisite[:, :, None],
        axis=2,
    )[:, :, 0]
    obligation_candidates = jnp.take_along_axis(
        sources.candidate_card_ids,
        safe_current_prerequisite[:, :, None, None],
        axis=2,
    )[:, :, 0]
    obligation_candidate_count = jnp.take_along_axis(
        sources.candidate_counts,
        safe_current_prerequisite[:, :, None],
        axis=2,
    )[:, :, 0]
    obligation_candidate_index = jnp.take_along_axis(
        current_candidate_index_by_prerequisite,
        safe_current_prerequisite[:, :, None],
        axis=2,
    )[:, :, 0]
    obligation_candidate_card = jnp.take_along_axis(
        current_candidate_by_prerequisite,
        safe_current_prerequisite[:, :, None],
        axis=2,
    )[:, :, 0]
    return HistoricalBoundaryProjection(
        connection_supported=connection_supported,
        focus_identity_mask=projected_focus_identity_mask,
        current_prerequisite=current_prerequisite,
        obligation_valid=obligation_valid,
        obligation_kind=obligation_kind,
        obligation_owner=obligation_owner,
        candidate_card_ids=obligation_candidates,
        candidate_count=obligation_candidate_count,
        current_candidate_index=obligation_candidate_index,
        current_candidate_card_id=obligation_candidate_card,
        current_candidate_card_ids_by_prerequisite=jnp.where(
            prerequisite_valid & current_candidate_exists,
            current_candidate_by_prerequisite,
            jnp.int8(-1),
        ),
    )


def _effective_geometry_from_projection(
    literal_gotten: jnp.ndarray,
    sources: HistoricalSourceFacts,
    projection: HistoricalBoundaryProjection,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Project only lane-independent obligations into hand geometry.

    Historical connection rows remain guarded by focused-identity lanes. The
    unguarded focus/chop/finesse-position timeline may consume an obligation
    only when every surviving meaning for its source agrees on the current
    Stable Card, kind, and identity. This prevents facts from incompatible
    lanes being existentially combined into a history no observer world owns.

    Args:
        literal_gotten: Literal clue-touch membership by Stable Card ID.
        sources: Guarded source-lane facts.
        projection: Lane-local survival state at one Replay Boundary.

    Returns:
        Canonical already-gotten membership, effective identity masks, and
        universally blocked Finesse-owner membership.
    """

    safe_prerequisite = jnp.clip(
        projection.current_prerequisite,
        0,
        _MAX_PLAY_PREREQUISITES - 1,
    )
    identity = jnp.take_along_axis(
        sources.prerequisite_identities,
        safe_prerequisite[:, :, None],
        axis=2,
    )[:, :, 0]
    identity_bits = jnp.left_shift(
        jnp.uint32(1),
        jnp.clip(identity, 0, NUM_IDENTITIES - 1).astype(jnp.uint32),
    )
    lane_count = _MAX_HISTORICAL_FOCUS_LANES
    source_count = sources.active.shape[0]
    selected = projection.connection_supported
    lane_axis = jnp.arange(lane_count, dtype=jnp.int8)
    first_selected_lane = jnp.min(
        jnp.where(selected, lane_axis[None, :], lane_count),
        axis=1,
    )
    safe_first_selected_lane = jnp.clip(
        first_selected_lane,
        0,
        lane_count - 1,
    )

    def selected_reference(values: jnp.ndarray) -> tuple[jnp.ndarray, jnp.ndarray]:
        grouped = values
        gather_index = safe_first_selected_lane.reshape(
            (source_count, 1) + (1,) * (grouped.ndim - 2)
        )
        gather_index = jnp.broadcast_to(
            gather_index,
            (source_count, 1) + grouped.shape[2:],
        )
        reference = jnp.take_along_axis(grouped, gather_index, axis=1)
        return grouped, reference[:, 0]

    grouped_obligation_valid, reference_obligation_valid = selected_reference(
        projection.obligation_valid
    )
    grouped_kind, reference_kind = selected_reference(projection.obligation_kind)
    grouped_owner, reference_owner = selected_reference(
        projection.obligation_owner
    )
    grouped_card, reference_card = selected_reference(
        projection.current_candidate_card_id
    )
    grouped_identity_bits, reference_identity_bit = selected_reference(identity_bits)
    lane_agrees = (
        grouped_obligation_valid
        & (grouped_kind == reference_kind[:, None])
        & (grouped_owner == reference_owner[:, None])
        & (grouped_card == reference_card[:, None])
        & (grouped_identity_bits == reference_identity_bit[:, None])
    )
    unconditional_obligation = (
        jnp.any(selected, axis=1)
        & reference_obligation_valid
        & jnp.all(~selected | lane_agrees, axis=1)
    )
    candidate_card_ids = jnp.full(
        (source_count, MAX_HAND_SIZE),
        -1,
        dtype=jnp.int8,
    ).at[:, 0].set(reference_card)
    already_gotten = canonical_already_gotten(
        literal_gotten,
        obligation_valid=unconditional_obligation,
        obligation_kind=reference_kind,
        obligation_candidate_card_ids=candidate_card_ids,
        obligation_current_candidate_index=jnp.zeros(
            (source_count,),
            dtype=jnp.int8,
        ),
    )
    card_axis = jnp.arange(MAX_CARDS, dtype=jnp.int16)
    effective_identity_mask = jnp.bitwise_or.reduce(
        jnp.where(
            unconditional_obligation[:, None]
            & (reference_card[:, None] == card_axis[None, :]),
            reference_identity_bit[:, None],
            jnp.uint32(0),
        ),
        axis=0,
    )
    player_axis = jnp.arange(MAX_PLAYERS, dtype=jnp.int8)
    blocked_finesse_owner = jnp.any(
        unconditional_obligation[:, None]
        & (reference_kind[:, None] == int(ObligationKind.FINESSE))
        & (reference_owner[:, None] == player_axis[None, :]),
        axis=0,
    )
    return already_gotten, effective_identity_mask, blocked_finesse_owner


@jit
def _project_historical_card_notes(
    archive: ObserverReplayProjection,
    request: HSMEvaluationRequest,
    card_notes: CardNotes,
    disabled_source_transitions: jnp.ndarray,
    semantic_actor: jnp.ndarray,
    replay: HistoricalSemanticReplay,
) -> CardNotes:
    """Replay accepted focused meanings onto the observer's current hand."""

    timeline = replay.timeline
    source_count = replay.sources.active.shape[0]
    source_slice = slice(0, source_count)
    transition_axis = jnp.arange(source_count, dtype=jnp.int16)
    past = transition_axis < request.target_boundary
    clue = (
        past
        & ~disabled_source_transitions[source_slice]
        & (
            (
                archive.transition_action_kind[source_slice]
                == int(ActionKind.REVEAL_COLOR)
            )
            | (
                archive.transition_action_kind[source_slice]
                == int(ActionKind.REVEAL_RANK)
            )
        )
    )
    targets = jnp.clip(
        archive.transition_target_player[source_slice],
        0,
        MAX_PLAYERS - 1,
    )
    hands = archive.hand_card_ids[transition_axis, targets]
    hand_valid = hands >= 0
    safe_hands = jnp.clip(hands, 0, MAX_CARDS - 1)

    previously_touched = timeline.already_gotten_before[
        transition_axis[:, None], safe_hands
    ]
    slot_axis = jnp.arange(MAX_HAND_SIZE, dtype=jnp.int8)
    chop_slot = select_chop_slot(hand_valid, previously_touched)
    source_focus = timeline.focus_card_id
    safe_focus = jnp.clip(source_focus, 0, MAX_CARDS - 1)
    focus_slot = archive.card_slot[transition_axis, safe_focus]
    focus_on_chop = (source_focus >= 0) & (focus_slot == chop_slot)

    identity_axis = jnp.arange(NUM_IDENTITIES, dtype=jnp.int16)
    colors = identity_axis // 5
    ranks = identity_axis % 5
    identity_bits = jnp.left_shift(jnp.uint32(1), identity_axis.astype(jnp.uint32))
    boundary_fireworks = archive.fireworks[transition_axis]
    identity_ready = boundary_fireworks[:, colors] == ranks[None, :]
    source_trash_identity_mask = canonical_trash_identity_mask(
        boundary_fireworks,
        archive.discard_counts[transition_axis],
    )
    remaining = _COPY_COUNTS[None, :].astype(jnp.int16) - archive.discard_counts[
        transition_axis
    ].astype(jnp.int16)
    critical = remaining == 1
    visible_hands = archive.hand_card_ids[transition_axis]
    visible_safe = jnp.clip(visible_hands, 0, MAX_CARDS - 1)
    visible_domains = archive.card_identity_mask[visible_safe]
    player_axis = jnp.arange(MAX_PLAYERS, dtype=jnp.int8)
    visible_to_giver = (visible_hands >= 0) & (
        player_axis[None, :, None]
        != archive.transition_actor[source_slice, None, None]
    )
    source_focus_domain = archive.card_identity_mask[
        jnp.clip(source_focus, 0, MAX_CARDS - 1)
    ]
    focus_can_be_identity = (
        source_focus_domain[:, None] & identity_bits[None, :]
    ) != 0
    matching_visible_copy = canonical_visible_copy_matches(
        visible_to_giver=visible_to_giver[:, None, :, :],
        visible_identity_domains=visible_domains[:, None, :, :],
        visible_card_ids=visible_hands[:, None, :, :],
        identity_bits=jnp.broadcast_to(
            identity_bits[None, :],
            (source_count, NUM_IDENTITIES),
        ),
        focus_card_id=source_focus[:, None],
        focus_can_be_identity=focus_can_be_identity,
    )
    visible_previously_touched = timeline.already_gotten_before[
        transition_axis[:, None, None], visible_safe
    ]
    ordinary_two_eligible = canonical_two_save_visible_copy_eligibility(
        matching_visible_copy,
        visible_hands,
        visible_previously_touched,
    )
    clue_matches_identity = jnp.where(
        archive.transition_clue_is_color[source_slice, None],
        colors[None, :]
        == archive.transition_clue_value[source_slice, None],
        ranks[None, :]
        == archive.transition_clue_value[source_slice, None],
    )
    save_meanings = canonical_focused_save_meanings(
        focus_on_chop=focus_on_chop[:, None],
        clue_is_color=archive.transition_clue_is_color[source_slice, None],
        clue_value=archive.transition_clue_value[source_slice, None],
        focus_rank=ranks[None, :],
        focus_ready=identity_ready,
        focus_critical=critical,
        focus_trash=(
            source_trash_identity_mask[:, None] & identity_bits[None, :]
        )
        != 0,
        focus_firework_rank=boundary_fireworks[:, colors],
        two_save_visible_copy_eligible=ordinary_two_eligible,
        clue_matches_focus=clue_matches_identity,
    )
    five_save = save_meanings.five_save
    two_save = save_meanings.two_save
    critical_save = save_meanings.critical_save
    source_play = (
        replay.sources.play_established
        & replay.sources.good_touch_accepted
        & replay.target.connection_supported
    )
    source_ready = source_play & (
        replay.target.current_prerequisite >= replay.sources.prerequisite_count
    )
    source_waiting = source_play & ~source_ready

    def source_identity_masks_by_transition(
        selected_source: jnp.ndarray,
    ) -> jnp.ndarray:
        """Merge guarded lane domains for their owning source clue."""

        return jnp.bitwise_or.reduce(
            jnp.where(
                selected_source,
                replay.target.focus_identity_mask,
                jnp.uint32(0),
            ),
            axis=1,
        )

    ready_bits = source_identity_masks_by_transition(source_ready)
    waiting_bits = source_identity_masks_by_transition(source_waiting)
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
        & (
            archive.transition_target_player[source_slice, None]
            == semantic_actor
        )
        & (source_focus[:, None] == current_cards[None, :])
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
    source_clue_identity_mask = jax.vmap(_clue_identity_mask)(
        jnp.clip(archive.transition_clue_value[source_slice], 0, 4),
        archive.transition_clue_is_color[source_slice],
    )
    focus_good_touch_bits, _ = canonical_gtp_identity_domain(
        source_clue_identity_mask,
        source_trash_identity_mask,
    )
    focus_good_touch_masks = collect(focus_good_touch_bits)
    source_side_good_touch = _historical_side_good_touch_identity_masks(
        archive,
        request.target_boundary,
        card_notes,
        disabled_source_transitions,
        timeline,
    )
    side_good_touch_masks = jnp.bitwise_or.reduce(
        source_side_good_touch,
        axis=0,
    )
    trash_bits = canonical_trash_identity_mask(
        archive.fireworks[request.target_boundary],
        archive.discard_counts[request.target_boundary],
    )
    trash_bits |= _known_duplicate_trash_identity_mask(
        archive,
        request.target_boundary,
        semantic_actor,
        card_notes.candidate_identity_mask,
        timeline.already_gotten_before[request.target_boundary],
    )
    return card_notes.replace(
        play_identity_mask=card_notes.play_identity_mask | play_masks,
        ready_play_identity_mask=(
            card_notes.ready_play_identity_mask | ready_masks
        ),
        waiting_play_identity_mask=(
            card_notes.waiting_play_identity_mask | waiting_masks
        ),
        five_save_identity_mask=card_notes.five_save_identity_mask | five_masks,
        two_save_identity_mask=card_notes.two_save_identity_mask | two_masks,
        critical_save_identity_mask=(
            card_notes.critical_save_identity_mask | critical_masks
        ),
        good_touch_identity_mask=(
            card_notes.good_touch_identity_mask
            | focus_good_touch_masks
            | side_good_touch_masks
        ),
        trash_identity_mask=card_notes.candidate_identity_mask & trash_bits,
    )


def _project_diagnostic_observer_card_notes(
    archive: ObserverReplayProjection,
    request: HSMEvaluationRequest,
    template: CardNotes,
    disabled_source_transitions: jnp.ndarray,
    replay: HistoricalSemanticReplay,
) -> CardNotes:
    """Build historical Card Notes for the diagnostic's outer observer.

    Action classification is interpreted by the historical actor, whereas the
    public diagnostic hand belongs to ``perspective_player``. Keeping this
    projection at the output boundary prevents either role from leaking into
    the other's semantic calculation.
    """

    observer = request.perspective_player.astype(jnp.int32)
    cards = archive.hand_card_ids[request.target_boundary, observer]
    valid = cards >= 0
    safe_cards = jnp.clip(cards, 0, MAX_CARDS - 1)
    empty_masks = jnp.zeros_like(template.candidate_identity_mask)
    notes = template.replace(
        valid=valid,
        stable_card_id=jnp.where(valid, cards, -1).astype(jnp.int8),
        candidate_identity_mask=jnp.where(
            valid,
            archive.card_identity_mask[safe_cards],
            jnp.uint32(0),
        ),
        play_identity_mask=empty_masks,
        ready_play_identity_mask=empty_masks,
        waiting_play_identity_mask=empty_masks,
        five_save_identity_mask=empty_masks,
        two_save_identity_mask=empty_masks,
        critical_save_identity_mask=empty_masks,
        prompt_identity_mask=empty_masks,
        finesse_identity_mask=empty_masks,
        good_touch_identity_mask=empty_masks,
        trash_identity_mask=empty_masks,
    )
    return _project_historical_card_notes(
        archive,
        request,
        notes,
        disabled_source_transitions,
        request.perspective_player,
        replay,
    )


@partial(jit, static_argnames=("include_history",))
def _project_candidate_clues(
    archive: ObserverReplayProjection,
    request: HSMEvaluationRequest,
    result: HSMResult,
    historical_replay: HistoricalSemanticReplay | None,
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
        assert historical_replay is not None
        already_gotten_by_card = historical_replay.timeline.already_gotten_before[
            request.target_boundary
        ]
        effective_identity_by_card = (
            historical_replay.timeline.effective_identity_mask_before[
                request.target_boundary
            ]
        )
        literal_by_player = (
            historical_replay.timeline.literal_identity_mask_before[
                request.target_boundary
            ]
        )
        historical_obligations = historical_replay.result.obligations
    else:
        already_gotten_by_card = jnp.zeros((MAX_CARDS,), dtype=jnp.bool_)
        effective_identity_by_card = jnp.zeros(
            (MAX_CARDS,),
            dtype=jnp.uint32,
        )
        literal_by_player = jnp.full(
            (MAX_PLAYERS, MAX_CARDS),
            _FULL_IDENTITY_MASK,
            dtype=jnp.uint32,
        )
        historical_obligations = result.obligations
    already_gotten = already_gotten_by_card[safe_cards] & card_valid
    newly_touched = touched & ~already_gotten
    slot_axis = jnp.arange(MAX_HAND_SIZE, dtype=jnp.int32)
    chop_slot = select_chop_slot(card_valid, already_gotten)
    has_chop = chop_slot < hand_size
    focus_slot = select_focus_slot(
        touched, already_gotten, card_valid, archive.hand_size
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
    card_in_hand = archive.card_zone[request.target_boundary] == int(CardZone.HAND)
    card_owner = archive.card_owner_seat[request.target_boundary]
    owner_relative_domains = _owner_relative_identity_domains(
        literal_by_player,
        card_owner,
        effective_identity_by_card,
    )
    source_domains = _source_observer_identity_domains(
        archive,
        request.target_boundary,
        acting_player,
        literal_by_player[acting_player],
        effective_identity_by_card,
    )
    owner_axis = jnp.arange(MAX_PLAYERS, dtype=jnp.int8)
    owner_has_unresolved_finesse = jnp.any(
        historical_obligations.valid[:, None]
        & (
            historical_obligations.kind[:, None]
            == int(ObligationKind.FINESSE)
        )
        & (historical_obligations.owner_player[:, None] == owner_axis[None, :]),
        axis=0,
    )
    connection_projection = _canonical_play_connection_projection(
        focus_identity=focus_identity,
        focus_card_id=focus_card_id,
        giver=acting_player,
        recipient=recipient,
        num_players=archive.num_players,
        fireworks=fireworks,
        hand_card_ids=archive.hand_card_ids[request.target_boundary],
        card_in_hand=card_in_hand,
        card_owner=card_owner,
        card_slot=archive.card_slot[request.target_boundary],
        already_gotten_by_card=already_gotten_by_card,
        prompt_identity_domains=owner_relative_domains,
        finesse_identity_domains=source_domains,
        blocked_finesse_owner=owner_has_unresolved_finesse,
    )
    prerequisite_count = connection_projection.prerequisite_count
    prerequisite_identity = connection_projection.prerequisite_identities
    prerequisite_card_ids = connection_projection.prerequisite_card_ids
    finesse_owner = connection_projection.finesse_owner
    waiting_play = connection_projection.waiting_play

    trash_identity_mask = canonical_trash_identity_mask(
        fireworks,
        archive.discard_counts[request.target_boundary],
    )
    focus_identity_bits = jnp.left_shift(
        jnp.uint32(1),
        focus_identity.astype(jnp.uint32),
    )
    remaining_copies = _COPY_COUNTS[focus_identity] - archive.discard_counts[
        request.target_boundary, focus_identity
    ].astype(jnp.uint8)
    critical = remaining_copies == 1

    visible_hands = archive.hand_card_ids[request.target_boundary]
    visible_safe = jnp.clip(visible_hands, 0, MAX_CARDS - 1)
    visible_domains = archive.card_identity_mask[visible_safe]
    visible_to_actor = (visible_hands >= 0) & (
        jnp.arange(archive.hand_card_ids.shape[1], dtype=jnp.int8)[:, None]
        != acting_player
    )
    matching_visible = canonical_visible_copy_matches(
        visible_to_giver=visible_to_actor[None, :, :],
        visible_identity_domains=visible_domains[None, :, :],
        visible_card_ids=visible_hands[None, :, :],
        identity_bits=focus_identity_bits,
        focus_card_id=focus_card_id,
        focus_can_be_identity=(
            archive.card_identity_mask[jnp.clip(focus_card_id, 0, MAX_CARDS - 1)]
            & focus_identity_bits
            != 0
        ),
    )
    visible_previously_touched = already_gotten_by_card[visible_safe] & (
        visible_hands >= 0
    )
    ordinary_two_eligible = canonical_two_save_visible_copy_eligibility(
        matching_visible,
        visible_hands,
        visible_previously_touched,
    )
    save_meanings = canonical_focused_save_meanings(
        focus_on_chop=focus_on_chop,
        clue_is_color=is_color,
        clue_value=clue_value,
        focus_rank=focus_rank,
        focus_ready=ready_play,
        focus_critical=critical,
        focus_trash=(trash_identity_mask & focus_identity_bits) != 0,
        focus_firework_rank=fireworks[focus_color],
        two_save_visible_copy_eligible=ordinary_two_eligible,
        clue_matches_focus=jnp.where(
            is_color,
            focus_color == clue_value,
            focus_rank == clue_value,
        ),
    )
    five_save = save_meanings.five_save
    two_save = save_meanings.two_save
    critical_save = save_meanings.critical_save
    prompt_owner_count = connection_projection.prompt_owner_count[:, 0]
    prompt_owner = connection_projection.prompt_owner[:, 0]
    prompt_connection = connection_projection.prompt_connection
    finesse_connection = connection_projection.finesse_connection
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
    source_post_clue_identity_mask = source_domains[safe_cards] & jnp.where(
        touched,
        candidate_identity_mask[:, None],
        jnp.bitwise_xor(candidate_identity_mask, jnp.uint32(_FULL_IDENTITY_MASK))[
            :, None
        ],
    )
    # Project the source's complete post-clue gotten/domain state once, then
    # preserve duplicate correlations as identity masks instead of choosing a
    # representative physical identity.
    card_axis = jnp.arange(MAX_CARDS, dtype=cards.dtype)
    target_card_match = (
        card_valid[:, :, None]
        & (cards[:, :, None] == card_axis[None, None, :])
    )
    target_domains_by_card = jnp.bitwise_or.reduce(
        jnp.where(
            target_card_match,
            source_post_clue_identity_mask[:, :, None],
            jnp.uint32(0),
        ),
        axis=1,
    )
    target_card_present = jnp.any(target_card_match, axis=1)
    source_post_clue_domains_by_card = jnp.where(
        target_card_present,
        target_domains_by_card,
        source_domains[None, :],
    )
    newly_gotten_by_card = jnp.any(
        target_card_match & touched[:, :, None],
        axis=1,
    )
    post_clue_gotten_by_card = (
        already_gotten_by_card[None, :] | newly_gotten_by_card
    )
    duplicate_identity_masks = canonical_gtp_unary_duplicate_identity_masks(
        source_identity_domains=source_post_clue_domains_by_card,
        outer_identity_domains=source_post_clue_domains_by_card,
        card_in_hand=jnp.broadcast_to(
            archive.card_zone[request.target_boundary] == int(CardZone.HAND),
            source_post_clue_domains_by_card.shape,
        ),
        card_owner=archive.card_owner_seat[request.target_boundary],
        already_gotten_after_clue=post_clue_gotten_by_card,
        candidate_card_ids=cards,
        giver=acting_player,
    )
    (
        actual_bad_touch,
        counterfactual_bad_touch_by_slot,
        good_touch_identity_domains,
        bad_touch_identity_domains,
    ) = canonical_gtp_payload(
        candidate_identity_mask=source_post_clue_identity_mask,
        newly_touched=newly_touched,
        duplicate_or_already_gotten_identity_mask=duplicate_identity_masks,
        trash_identity_mask=trash_identity_mask,
    )
    side_future_play = (
        (good_touch_identity_domains != 0)
        & (bad_touch_identity_domains == 0)
    )
    focus_bad_touch = jnp.any(
        focus_selector & counterfactual_bad_touch_by_slot,
        axis=1,
    )

    literal_recipient_mask = pre_clue_literal_mask
    known_trash = (
        card_valid
        & (literal_recipient_mask != 0)
        & (literal_recipient_mask & ~trash_identity_mask == 0)
    )
    recipient_has_known_trash = jnp.any(known_trash, axis=1)

    focus_newly_touched = jnp.any(focus_selector & newly_touched, axis=1)
    focus_known_trash = jnp.any(focus_selector & known_trash, axis=1)
    focus_already_gotten = already_gotten_by_card[
        jnp.clip(focus_card_id, 0, MAX_CARDS - 1)
    ]
    protective_meaning = (
        ready_play
        | prompt_connection
        | finesse_connection
        | five_save
        | two_save
        | critical_save
    )
    save_principle = canonical_save_principle(
        clue_valid=clue_valid,
        focus_on_chop=focus_on_chop,
        focus_newly_gotten=focus_newly_touched,
        focus_bad_touch=focus_bad_touch,
        focus_already_gotten=focus_already_gotten,
        focus_known_trash=focus_known_trash,
        recipient_has_known_trash=recipient_has_known_trash,
        protective_meaning=protective_meaning,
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
    good_touch_follow, good_touch_violation = canonical_gtp(
        clue_valid,
        actual_bad_touch,
    )
    save_follow = save_principle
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
    selected_prerequisites_internal = prerequisite_card_ids[connection_actions]
    selected_prerequisite_identity_internal = prerequisite_identity[
        connection_actions
    ]
    (
        selected_prerequisites,
        selected_prerequisite_identity_masks,
    ) = _pack_public_play_prerequisites(
        selected_prerequisites_internal,
        selected_prerequisite_identity_internal,
        selected_prerequisite_count,
    )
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
            connection_valid[:, None],
            selected_prerequisites,
            -1,
        ).astype(jnp.int8),
        prerequisite_identity_masks=jnp.where(
            connection_valid[:, None],
            selected_prerequisite_identity_masks,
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
    ordered_candidate_ids = connection_projection.candidate_card_ids[
        connection_actions, 0
    ]
    candidate_count = connection_projection.candidate_counts[
        connection_actions, 0
    ]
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
            selected_prerequisite_identity_masks[:, :1],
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
    historical_timeline: HistoricalSemanticTimeline,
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
    current_cards = result.card_notes.stable_card_id
    safe_cards = jnp.clip(current_cards, 0, MAX_CARDS - 1)
    if include_history:
        transition_count = historical_timeline.focus_card_id.shape[0]
        transition_slice = slice(0, transition_count)
        transition_axis = jnp.arange(transition_count, dtype=jnp.int16)
        already_gotten_by_card = historical_timeline.already_gotten_before[
            request.target_boundary
        ]
    else:
        already_gotten_by_card = jnp.zeros((MAX_CARDS,), dtype=jnp.bool_)
    trash_identity_mask = canonical_trash_identity_mask(
        archive.fireworks[request.target_boundary],
        archive.discard_counts[request.target_boundary],
    )
    trash_identity_mask |= _known_duplicate_trash_identity_mask(
        archive,
        request.target_boundary,
        semantic_actor,
        candidate_masks,
        already_gotten_by_card,
    )
    known_trash = _known_trash(
        candidate_masks, trash_identity_mask, result.card_notes.valid
    )

    chop_slot = select_chop_slot(
        result.card_notes.valid,
        already_gotten_by_card[safe_cards] | known_trash,
    )
    chop = result.card_notes.valid & (slot_axis == chop_slot)
    has_known_trash = jnp.any(known_trash)
    has_chop = chop_slot < archive.hand_size
    discard_target = jnp.where(has_known_trash, known_trash, chop & has_chop)

    if include_history:
        historical_hands = archive.hand_card_ids[
            transition_axis,
            jnp.clip(
                archive.transition_actor[transition_slice],
                0,
                MAX_PLAYERS - 1,
            ),
        ]
        historical_valid = historical_hands >= 0
        historical_safe_cards = jnp.clip(historical_hands, 0, MAX_CARDS - 1)
        # Historical chop and Trash use the same pre-action effective-clue
        # timeline as focus and Finesse Position.
        historical_touched = historical_timeline.already_gotten_before[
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
                historical_trash_identity_mask = canonical_trash_identity_mask(
                    archive.fireworks[index],
                    archive.discard_counts[index],
                )
                historical_trash_identity_mask |= _known_duplicate_trash_identity_mask(
                    archive,
                    index,
                    actor,
                    candidate_masks,
                    historical_timeline.already_gotten_before[index],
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
        historical_chop_slot = select_chop_slot(
            historical_valid,
            historical_touched | historical_known_trash,
        )
        historical_chop_card = jnp.take_along_axis(
            historical_hands,
            jnp.clip(historical_chop_slot, 0, MAX_HAND_SIZE - 1)[:, None],
            axis=1,
        )[:, 0]
        prior_chop_discard = (
            (transition_axis < request.target_boundary)
            & (
                archive.transition_action_kind[transition_slice]
                == int(ActionKind.DISCARD)
            )
            & (
                archive.transition_card_id[transition_slice]
                == historical_chop_card
            )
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


@partial(jit, static_argnames=("transition_capacity",))
def _compile_historical_semantic_tape(
    archive: ObserverReplayProjection,
    target_boundary: jnp.ndarray,
    disabled_source_transitions: jnp.ndarray,
    *,
    transition_capacity: int,
) -> HistoricalSemanticTape:
    """Compile root-independent historical semantics through one boundary.

    Args:
        archive: Privacy-safe replay view for the outer evaluation coordinate.
        target_boundary: Greatest Replay Boundary represented by the tape.
        disabled_source_transitions: Historical sources removed by universal
            violation proofs.
        transition_capacity: Static historical transition prefix represented
            by this compilation's semantic roots.

    Returns:
        Canonical sources, boundary projections, and effective-clue timeline.
    """

    transition_slice = slice(0, transition_capacity)
    boundary_capacity = transition_capacity + 1
    transition_axis = jnp.arange(transition_capacity, dtype=jnp.int16)
    past_clue = (transition_axis < target_boundary) & (
        (
            archive.transition_action_kind[transition_slice]
            == int(ActionKind.REVEAL_COLOR)
        )
        | (
            archive.transition_action_kind[transition_slice]
            == int(ActionKind.REVEAL_RANK)
        )
    )
    card_axis = jnp.arange(MAX_CARDS, dtype=jnp.int16)
    literal_identity_masks = _literal_identity_masks_by_boundary_and_observer(
        archive,
        transition_capacity,
    )
    successful_play_before = _successful_play_by_boundary(
        archive,
        transition_capacity,
    )

    def source_facts(
        source: jnp.ndarray,
        already_gotten_by_card: jnp.ndarray,
        effective_identity_mask_by_card: jnp.ndarray,
        blocked_finesse_owner: jnp.ndarray,
    ) -> tuple[HistoricalSourceFacts, jnp.ndarray]:
        target = jnp.clip(
            archive.transition_target_player[source],
            0,
            MAX_PLAYERS - 1,
        )
        target_hand = archive.hand_card_ids[source, target]
        target_hand_valid = target_hand >= 0
        safe_target_hand = jnp.clip(target_hand, 0, MAX_CARDS - 1)
        gotten_in_target_hand = (
            already_gotten_by_card[safe_target_hand] & target_hand_valid
        )
        touched_in_target_hand = (
            archive.touched_card_mask[source, safe_target_hand] & target_hand_valid
        )
        focus_slot = select_focus_slot(
            touched_in_target_hand,
            gotten_in_target_hand,
            target_hand_valid,
            archive.hand_size,
        )
        focus = target_hand[jnp.clip(focus_slot, 0, MAX_HAND_SIZE - 1)]
        safe_focus = jnp.clip(focus, 0, MAX_CARDS - 1)
        fireworks = archive.fireworks[source]
        in_hand = archive.card_zone[source] == int(CardZone.HAND)
        owner = archive.card_owner_seat[source]
        actor = archive.transition_actor[source]
        touched_before = already_gotten_by_card
        recipient_masks = literal_identity_masks[source, target]
        clue_mask = _clue_identity_mask(
            jnp.clip(archive.transition_clue_value[source], 0, 4),
            archive.transition_clue_is_color[source],
        )
        post_clue_masks = recipient_masks & jnp.where(
            archive.touched_card_mask[source],
            clue_mask,
            jnp.bitwise_xor(clue_mask, jnp.uint32(_FULL_IDENTITY_MASK)),
        )
        focus_domain = archive.card_identity_mask[safe_focus] & post_clue_masks[
            safe_focus
        ]
        lane_valid, identities, identity_masks = _identity_lanes(focus_domain)
        owner_relative_domains = _owner_relative_identity_domains(
            literal_identity_masks[source],
            owner,
            effective_identity_mask_by_card,
        )
        source_visible_domain = _source_observer_identity_domains(
            archive,
            source,
            actor,
            literal_identity_masks[source, actor],
            effective_identity_mask_by_card,
        )
        clue_restriction = jnp.where(
            archive.touched_card_mask[source],
            clue_mask,
            jnp.bitwise_xor(
                clue_mask,
                jnp.uint32(_FULL_IDENTITY_MASK),
            ),
        )
        recipient_hand_card = in_hand & (owner == target)
        source_post_clue_domain = source_visible_domain & jnp.where(
            recipient_hand_card,
            clue_restriction,
            jnp.uint32(_FULL_IDENTITY_MASK),
        )
        connection_projection = _canonical_play_connection_projection(
            focus_identity=identities,
            focus_card_id=jnp.broadcast_to(
                focus,
                (_MAX_HISTORICAL_FOCUS_LANES,),
            ),
            giver=actor,
            recipient=jnp.broadcast_to(
                target,
                (_MAX_HISTORICAL_FOCUS_LANES,),
            ),
            num_players=archive.num_players,
            fireworks=fireworks,
            hand_card_ids=archive.hand_card_ids[source],
            card_in_hand=in_hand,
            card_owner=owner,
            card_slot=archive.card_slot[source],
            already_gotten_by_card=touched_before,
            prompt_identity_domains=owner_relative_domains,
            finesse_identity_domains=source_visible_domain,
            blocked_finesse_owner=blocked_finesse_owner,
        )
        prerequisite_count = connection_projection.prerequisite_count
        prerequisite_identity = connection_projection.prerequisite_identities
        owner_count = connection_projection.prompt_owner_count
        prompt_owner = connection_projection.prompt_owner
        prompt_found = owner_count == 1
        finesse_owner = connection_projection.finesse_owner
        finesse_found = connection_projection.finesse_found
        selected_owner = jnp.where(
            prompt_found,
            prompt_owner,
            finesse_owner[:, None],
        )
        ordered_candidates = connection_projection.candidate_card_ids
        candidate_count = connection_projection.candidate_counts
        ready = prerequisite_count == 0
        waiting = connection_projection.waiting_play

        # Re-evaluate Good Touch at the source boundary. Physical focus identity
        # alone must not turn a clue rejected at action time into later Play
        # evidence, especially when the clue also newly touched an unsupported
        # side card.
        trash_identity_mask = canonical_trash_identity_mask(
            fireworks,
            archive.discard_counts[source],
        )
        newly_touched = archive.touched_card_mask[source] & ~touched_before
        post_clue_gotten = touched_before | newly_touched
        outer_observer = archive.perspective_player
        outer_domain = _source_observer_identity_domains(
            archive,
            source,
            outer_observer,
            literal_identity_masks[source, outer_observer],
            effective_identity_mask_by_card,
        )
        outer_post_clue_domain = outer_domain & jnp.where(
            recipient_hand_card,
            clue_restriction,
            jnp.uint32(_FULL_IDENTITY_MASK),
        )
        duplicate_identity_masks = canonical_gtp_unary_duplicate_identity_masks(
            source_identity_domains=source_post_clue_domain,
            outer_identity_domains=outer_post_clue_domain,
            card_in_hand=in_hand,
            card_owner=owner,
            already_gotten_after_clue=post_clue_gotten,
            candidate_card_ids=card_axis,
            giver=actor,
        )
        _, _, source_useful_domains, _ = canonical_gtp_payload(
            candidate_identity_mask=source_post_clue_domain,
            newly_touched=newly_touched,
            duplicate_or_already_gotten_identity_mask=duplicate_identity_masks,
            trash_identity_mask=trash_identity_mask,
        )
        # Replay retains every source with at least one Good Touch world. Exact
        # action licenses later partition these useful identity domains; doing
        # an existential projection here prevents an outer observer's mixed
        # domain from being mistaken for a universal historical violation.
        no_good_touch_world = jnp.any(
            newly_touched
            & (source_useful_domains == 0)
        )
        good_touch, _ = canonical_gtp(past_clue[source], no_good_touch_world)
        focus_useful_domain = source_useful_domains[safe_focus]
        focus_lane_is_good_touch = (
            focus_useful_domain & identity_masks
        ) != 0
        play_established = (
            past_clue[source]
            & (focus >= 0)
            & lane_valid
            & (ready | waiting)
        )
        good_touch_accepted = (
            past_clue[source]
            & lane_valid
            & good_touch
            & focus_lane_is_good_touch
        )

        prerequisite_kind = jnp.where(
            prompt_found,
            int(ObligationKind.PROMPT),
            int(ObligationKind.FINESSE),
        ).astype(jnp.uint8)
        prerequisite_valid = (
            jnp.arange(_MAX_PLAY_PREREQUISITES, dtype=jnp.int16)
            < prerequisite_count[:, None]
        )
        bounded_candidate_count = jnp.where(
            prerequisite_valid,
            candidate_count,
            jnp.asarray(0, dtype=candidate_count.dtype),
        )
        candidate_valid = (
            jnp.arange(MAX_HAND_SIZE, dtype=jnp.int8)[None, None, :]
            < bounded_candidate_count[:, :, None]
        )
        facts = HistoricalSourceFacts(
            active=past_clue[source] & lane_valid,
            play_established=play_established,
            good_touch_accepted=good_touch_accepted,
            focus_card_id=jnp.where(
                lane_valid,
                focus.astype(jnp.int8),
                jnp.int8(-1),
            ),
            focus_identity_mask=identity_masks,
            prerequisite_count=jnp.where(
                lane_valid,
                prerequisite_count,
                jnp.int16(0),
            ),
            prerequisite_identities=jnp.where(
                lane_valid[:, None] & prerequisite_valid,
                prerequisite_identity,
                jnp.int16(-1),
            ),
            prerequisite_kinds=jnp.where(
                lane_valid[:, None] & prerequisite_valid,
                prerequisite_kind,
                jnp.uint8(0),
            ),
            prerequisite_owners=jnp.where(
                lane_valid[:, None] & prerequisite_valid,
                selected_owner,
                jnp.int8(-1),
            ),
            candidate_card_ids=jnp.where(
                lane_valid[:, None, None] & candidate_valid,
                ordered_candidates,
                jnp.int8(-1),
            ),
            candidate_counts=jnp.where(
                lane_valid[:, None],
                bounded_candidate_count,
                jnp.int8(0),
            ),
        )
        source_good_touch_domains = jnp.where(
            newly_touched,
            source_useful_domains,
            jnp.uint32(0),
        )
        return facts, source_good_touch_domains

    empty_source_lanes = jax.tree.map(
        lambda value: jnp.broadcast_to(
            value,
            (_MAX_HISTORICAL_FOCUS_LANES,) + value.shape,
        ),
        _empty_historical_source_facts(),
    )
    empty_source_good_touch_domains = jnp.zeros(
        (MAX_CARDS,),
        dtype=jnp.uint32,
    )
    literal_gotten_before = _literal_gotten_by_boundary(
        archive,
        transition_capacity,
    )

    def compile_source(boundary, state):
        (
            sources,
            projections,
            gotten_before,
            effective_identity_before,
            blocked_finesse_owner_before,
            good_touch_domains_by_source_card,
        ) = state
        projection = _project_historical_sources_at_boundary(
            archive,
            boundary,
            sources,
            literal_identity_masks,
            successful_play_before,
        )
        (
            gotten,
            effective_identity,
            blocked_finesse_owner,
        ) = _effective_geometry_from_projection(
            literal_gotten_before[boundary],
            sources,
            projection,
        )
        gotten_before = gotten_before.at[boundary].set(gotten)
        effective_identity_before = effective_identity_before.at[boundary].set(
            effective_identity
        )
        blocked_finesse_owner_before = blocked_finesse_owner_before.at[
            boundary
        ].set(blocked_finesse_owner)
        projections = jax.tree.map(
            lambda values, value: values.at[boundary].set(value),
            projections,
            projection,
        )
        active_source = past_clue[boundary] & ~disabled_source_transitions[boundary]
        lanes, source_good_touch_domains = lax.cond(
            active_source,
            lambda _: source_facts(
                boundary,
                gotten,
                effective_identity,
                blocked_finesse_owner,
            ),
            lambda _: (
                empty_source_lanes,
                empty_source_good_touch_domains,
            ),
            operand=None,
        )
        sources = jax.tree.map(
            lambda values, value: values.at[boundary].set(value),
            sources,
            lanes,
        )
        good_touch_domains_by_source_card = (
            good_touch_domains_by_source_card.at[boundary].set(
                source_good_touch_domains
            )
        )
        return (
            sources,
            projections,
            gotten_before,
            effective_identity_before,
            blocked_finesse_owner_before,
            good_touch_domains_by_source_card,
        )

    empty_sources = _batch_historical_source_facts(transition_capacity)
    empty_projection = _project_historical_sources_at_boundary(
        archive,
        jnp.asarray(0, dtype=jnp.int16),
        empty_sources,
        literal_identity_masks,
        successful_play_before,
    )
    empty_projections = jax.tree.map(
        lambda value: jnp.broadcast_to(
            value,
            (boundary_capacity,) + value.shape,
        ),
        empty_projection,
    )
    (
        source_facts_by_transition,
        boundary_projections,
        already_gotten_before,
        effective_identity_before,
        blocked_finesse_owner_before,
        good_touch_domains_by_source_card,
    ) = lax.fori_loop(
        0,
        target_boundary.astype(jnp.int32),
        compile_source,
        (
            empty_sources,
            empty_projections,
            literal_gotten_before,
            jnp.zeros(
                (boundary_capacity, MAX_CARDS),
                dtype=jnp.uint32,
            ),
            jnp.zeros(
                (boundary_capacity, MAX_PLAYERS),
                dtype=jnp.bool_,
            ),
            jnp.zeros(
                (transition_capacity, MAX_CARDS),
                dtype=jnp.uint32,
            ),
        ),
    )
    target_projection = _project_historical_sources_at_boundary(
        archive,
        target_boundary,
        source_facts_by_transition,
        literal_identity_masks,
        successful_play_before,
    )
    (
        target_gotten,
        target_effective_identity,
        target_blocked_finesse_owner,
    ) = _effective_geometry_from_projection(
        literal_gotten_before[target_boundary],
        source_facts_by_transition,
        target_projection,
    )
    boundary_projections = jax.tree.map(
        lambda values, value: values.at[target_boundary].set(value),
        boundary_projections,
        target_projection,
    )
    already_gotten_before = already_gotten_before.at[target_boundary].set(
        target_gotten
    )
    effective_identity_before = effective_identity_before.at[target_boundary].set(
        target_effective_identity
    )
    blocked_finesse_owner_before = blocked_finesse_owner_before.at[
        target_boundary
    ].set(target_blocked_finesse_owner)
    grouped_active_sources = source_facts_by_transition.active
    grouped_source_focus = source_facts_by_transition.focus_card_id
    source_focus_by_transition = jnp.max(
        jnp.where(grouped_active_sources, grouped_source_focus, jnp.int8(-1)),
        axis=1,
    )
    canonical_focus = jnp.where(
        jnp.any(grouped_active_sources, axis=1),
        source_focus_by_transition,
        archive.focus_card_id[transition_slice],
    )
    timeline = HistoricalSemanticTimeline(
        focus_card_id=canonical_focus,
        good_touch_identity_mask_by_source_card=(
            good_touch_domains_by_source_card
        ),
        literal_identity_mask_before=literal_identity_masks,
        already_gotten_before=already_gotten_before,
        effective_identity_mask_before=effective_identity_before,
        blocked_finesse_owner_before=blocked_finesse_owner_before,
    )
    return HistoricalSemanticTape(
        built_through_boundary=target_boundary,
        sources=source_facts_by_transition,
        boundary_projections=boundary_projections,
        timeline=timeline,
    )


@jit
def _project_historical_connections_at_boundary(
    tape: HistoricalSemanticTape,
    boundary: jnp.ndarray,
    result: HSMResult,
) -> HistoricalSemanticReplay:
    """Materialize one boundary view from a compiled historical tape.

    Args:
        tape: Root-independent chronology compiled through the requested view.
        boundary: Replay Boundary to select.
        result: Seed result receiving historical connections and obligations.

    Returns:
        Boundary-specific historical semantics.
    """

    transition_capacity = tape.sources.active.shape[0]
    boundary_capacity = tape.boundary_projections.connection_supported.shape[0]
    lane_capacity = transition_capacity * _MAX_HISTORICAL_FOCUS_LANES
    safe_boundary = jnp.clip(boundary, 0, boundary_capacity - 1)
    boundary_available = (boundary >= 0) & (
        boundary <= tape.built_through_boundary
    )
    target_projection = jax.tree.map(
        lambda values: values[safe_boundary],
        tape.boundary_projections,
    )
    target_projection = target_projection.replace(
        connection_supported=(
            target_projection.connection_supported & boundary_available
        ),
        obligation_valid=target_projection.obligation_valid & boundary_available,
    )
    source_facts_by_transition = tape.sources
    timeline = tape.timeline
    transition_axis = jnp.arange(transition_capacity, dtype=jnp.int16)
    card_axis = jnp.arange(MAX_CARDS, dtype=jnp.int16)
    packed_sources = jax.tree.map(
        lambda values: values.reshape(
            (lane_capacity,) + values.shape[2:]
        ),
        source_facts_by_transition,
    )
    packed_target = jax.tree.map(
        lambda values: values.reshape(
            (lane_capacity,) + values.shape[2:]
        ),
        target_projection,
    )
    source_transition = jnp.broadcast_to(
        transition_axis[:, None],
        (transition_capacity, _MAX_HISTORICAL_FOCUS_LANES),
    ).reshape(lane_capacity)
    source_valid = packed_target.connection_supported
    source_focus = packed_sources.focus_card_id
    source_identity_mask = packed_target.focus_identity_mask
    source_prerequisite_count = packed_sources.prerequisite_count
    source_prerequisite_identities = (
        packed_sources.prerequisite_identities
    )
    source_obligation_valid = packed_target.obligation_valid
    source_obligation_kind = packed_target.obligation_kind
    source_obligation_owner = packed_target.obligation_owner
    source_ordered_candidates = packed_sources.candidate_card_ids
    source_candidate_count = packed_sources.candidate_counts
    source_prerequisite_cards = (
        packed_target.current_candidate_card_ids_by_prerequisite
    )
    source_active_candidate_index = packed_target.current_candidate_index
    source_current_prerequisite = packed_target.current_prerequisite
    source_indices = jnp.nonzero(source_valid, size=MAX_CONNECTIONS, fill_value=0)[0]
    source_count = jnp.sum(source_valid, dtype=jnp.int32)
    existing_count = jnp.sum(result.play_connections.valid, dtype=jnp.int32)
    connection_axis = jnp.arange(MAX_CONNECTIONS, dtype=jnp.int32)
    appended_axis = connection_axis - existing_count
    appended_valid = (appended_axis >= 0) & (appended_axis < source_count)
    safe_appended_axis = jnp.clip(appended_axis, 0, MAX_CONNECTIONS - 1)
    selected_source = source_indices[safe_appended_axis]
    selected_source_transition = source_transition[selected_source]
    selected_focus = source_focus[selected_source]
    selected_identity_mask = source_identity_mask[selected_source]
    selected_prerequisite_count = source_prerequisite_count[selected_source]
    selected_prerequisite_cards_internal = source_prerequisite_cards[
        selected_source
    ]
    selected_prerequisite_identities_internal = source_prerequisite_identities[
        selected_source
    ]
    (
        selected_prerequisite_cards,
        selected_prerequisite_identity_masks,
    ) = _pack_public_play_prerequisites(
        selected_prerequisite_cards_internal,
        selected_prerequisite_identities_internal,
        selected_prerequisite_count,
    )
    valid = result.play_connections.valid | appended_valid
    connections = result.play_connections.replace(
        valid=valid,
        source_transition_index=jnp.where(
            appended_valid,
            selected_source_transition,
            result.play_connections.source_transition_index,
        ).astype(jnp.int16),
        available_from_boundary=jnp.where(
            appended_valid,
            selected_source_transition + 1,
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
            appended_valid[:, None],
            selected_prerequisite_cards,
            result.play_connections.prerequisite_card_ids,
        ).astype(jnp.int8),
        prerequisite_identity_masks=jnp.where(
            appended_valid[:, None],
            selected_prerequisite_identity_masks,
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
    selected_obligation_transition = source_transition[
        selected_obligation_source
    ]
    selected_current_prerequisite = jnp.clip(
        source_current_prerequisite[selected_obligation_source],
        0,
        _MAX_PLAY_PREREQUISITES - 1,
    )
    selected_obligation_candidates = source_ordered_candidates[
        selected_obligation_source, selected_current_prerequisite
    ]
    selected_obligation_candidate_count = source_candidate_count[
        selected_obligation_source, selected_current_prerequisite
    ]
    selected_obligation_candidate_index = source_active_candidate_index[
        selected_obligation_source
    ]
    selected_obligation_identity = source_prerequisite_identities[
        selected_obligation_source,
        selected_current_prerequisite,
    ]
    selected_obligation_identity_mask = jnp.left_shift(
        jnp.uint32(1),
        jnp.clip(
            selected_obligation_identity,
            0,
            NUM_IDENTITIES - 1,
        ).astype(jnp.uint32),
    )
    obligation_valid = result.obligations.valid | appended_obligation_valid
    obligations = result.obligations.replace(
        valid=obligation_valid,
        source_transition_index=jnp.where(
            appended_obligation_valid,
            selected_obligation_transition,
            result.obligations.source_transition_index,
        ).astype(jnp.int16),
        available_from_boundary=jnp.where(
            appended_obligation_valid,
            selected_obligation_transition + 1,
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
            source_identity_mask[selected_obligation_source],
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
            selected_obligation_identity_mask[:, None],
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
    projected_result = result.replace(
        play_connections=connections,
        obligations=obligations,
        capacity_diagnostics=capacity,
    )
    grouped_source_valid = source_valid.reshape(
        transition_capacity,
        _MAX_HISTORICAL_FOCUS_LANES,
    )
    grouped_source_ready = (
        source_valid
        & (
            packed_target.current_prerequisite
            >= source_prerequisite_count
        )
    ).reshape(transition_capacity, _MAX_HISTORICAL_FOCUS_LANES)
    source_unconditionally_ready = jnp.any(
        grouped_source_valid,
        axis=1,
    ) & jnp.all(
        ~grouped_source_valid | grouped_source_ready,
        axis=1,
    )
    grouped_focus = source_focus.reshape(
        transition_capacity,
        _MAX_HISTORICAL_FOCUS_LANES,
    )
    ready_focus = jnp.max(
        jnp.where(grouped_source_ready, grouped_focus, jnp.int8(-1)),
        axis=1,
    )
    ready_play_source_by_card = jnp.min(
        jnp.where(
            source_unconditionally_ready[:, None]
            & (ready_focus[:, None] == card_axis[None, :]),
            transition_axis[:, None],
            jnp.int16(transition_capacity),
        ),
        axis=0,
    )
    ready_play_source_by_card = jnp.where(
        ready_play_source_by_card < transition_capacity,
        ready_play_source_by_card,
        jnp.int16(-1),
    )
    return HistoricalSemanticReplay(
        result=projected_result,
        sources=source_facts_by_transition,
        target=target_projection,
        timeline=timeline,
        ready_play_source_by_card=ready_play_source_by_card,
    )


@partial(jit, static_argnames=("transition_capacity",))
def _project_historical_connections(
    archive: ObserverReplayProjection,
    request: HSMEvaluationRequest,
    result: HSMResult,
    disabled_source_transitions: jnp.ndarray,
    *,
    transition_capacity: int,
) -> HistoricalSemanticReplay:
    """Compile chronology and materialize the request's target boundary."""

    tape = _compile_historical_semantic_tape(
        archive,
        request.target_boundary,
        disabled_source_transitions,
        transition_capacity=transition_capacity,
    )
    return _project_historical_connections_at_boundary(
        tape,
        request.target_boundary,
        result,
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
        root_focused_meaning_action_id: Canonical Action represented by each
            root-local focused-meaning row.
        root_focused_meaning_valid: Whether each root-local focused meaning is
            semantically possible.
        root_focused_meaning_physical_card_id: Stable Card whose exact identity
            controls each focused meaning, or -1 for unconditional meanings.
        root_focused_meaning_identity_mask: Physical Identity domain that
            activates each guarded focused meaning.
    """

    program: GuardedTemporalConstraintProgram
    roots: CompiledSemanticRootIndex
    root_legal_action_mask: jnp.ndarray
    root_source_transition_mask: jnp.ndarray
    root_focused_meaning_action_id: jnp.ndarray
    root_focused_meaning_valid: jnp.ndarray
    root_focused_meaning_physical_card_id: jnp.ndarray
    root_focused_meaning_identity_mask: jnp.ndarray
    clue_physical_semantics: "CompiledCluePhysicalSemantics"
    physical_semantics_within_capacity: jnp.ndarray


@struct.dataclass
class CompiledCluePhysicalSemantics:
    """Packed predicate IDs and guarded clue-package metadata by root."""

    focus_identity_mask: jnp.ndarray
    predicate_set_id: jnp.ndarray
    focus_card_id: jnp.ndarray
    finesse_valid: jnp.ndarray
    finesse_owner: jnp.ndarray
    finesse_card_id: jnp.ndarray
    finesse_prerequisite_count: jnp.ndarray
    finesse_prerequisite_card_ids: jnp.ndarray
    finesse_prerequisite_identity_masks: jnp.ndarray
    two_save_valid: jnp.ndarray
    save_principle_valid: jnp.ndarray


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
    candidate_axis = jnp.arange(MAX_HAND_SIZE, dtype=jnp.int8)
    current_candidate = (
        candidate_axis[None, :]
        == result.obligations.current_candidate_index[:, None]
    )
    grounded_candidate_masks = jnp.where(
        current_candidate,
        result.obligations.candidate_identity_masks & candidate_domains,
        result.obligations.candidate_identity_masks,
    )
    obligations = result.obligations.replace(
        focus_identity_mask=(
            result.obligations.focus_identity_mask & obligation_focus_domains
        ),
        # Earlier Prompt/Finesse candidates retain the invisible clue they
        # received from this source. Only the still-live candidate is a
        # physical activation predicate for the surviving obligation.
        candidate_identity_masks=grounded_candidate_masks,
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
    selected_license_capacity: int | None = None,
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
        selected_license_capacity=selected_license_capacity,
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
        selected_license_capacity=None,
    )


def _compile_multi_root_semantics(
    projection: ObserverReplayProjection,
    compilation: ChronologicalKnowledgeCompilation,
    request: HSMEvaluationRequest,
    *,
    boundary_zero: bool,
    selected_action_id: jnp.ndarray | None,
    selected_license_capacity: int | None,
) -> CompiledMultiRootSemantics:
    """Compile semantic rows for one static history class.

    Args:
        boundary_zero: Whether to compile only the Boundary-0 current root and
            omit historical-source construction.
        selected_action_id: Optional runtime action used only to compact
            current-root licenses. It never narrows base legal-action semantics.
        selected_license_capacity: Static proof bound for every license row
            belonging to one retained action.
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
    focused_meaning_shape = (
        opportunity_shape[-1],
        NUM_FOCUSED_MEANINGS,
    )
    duplicate_shape = (
        _CORRELATED_DUPLICATE_PREDICATE_COUNT,
        opportunity_shape[-1],
    )
    empty_ordinary_opportunities = ActionLicenseOpportunities(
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
        physical_predicate_set_count=jnp.zeros(
            opportunity_shape,
            dtype=jnp.int32,
        ),
        physical_predicate_set_handle=jnp.full(
            opportunity_shape + (MAX_HAND_SIZE,),
            -1,
            dtype=jnp.int32,
        ),
        physical_predicate_set_expected=jnp.ones(
            opportunity_shape + (MAX_HAND_SIZE,),
            dtype=jnp.bool_,
        ),
        focused_meaning_valid=jnp.zeros(focused_meaning_shape, dtype=jnp.bool_),
        focused_meaning_physical_card_id=jnp.full(
            focused_meaning_shape,
            -1,
            dtype=jnp.int32,
        ),
        focused_meaning_identity_mask=jnp.zeros(
            focused_meaning_shape,
            dtype=jnp.uint32,
        ),
    )
    empty_opportunities = RootActionLicenseOpportunities(
        ordinary=empty_ordinary_opportunities,
        correlated_good_touch_duplicates=CorrelatedGoodTouchDuplicateOpportunities(
            valid=jnp.zeros(duplicate_shape, dtype=jnp.bool_),
            new_card_id=jnp.full(duplicate_shape, -1, dtype=jnp.int32),
            gotten_card_id=jnp.full(duplicate_shape, -1, dtype=jnp.int32),
            identity_mask=jnp.zeros(duplicate_shape, dtype=jnp.uint32),
        ),
        clue_physical_semantics=(
            _empty_clue_physical_semantic_opportunities()
        ),
        guarded_clue_licenses=_empty_guarded_clue_license_opportunities(),
    )
    disabled_none = jnp.zeros((MAX_TRANSITIONS,), dtype=jnp.bool_)
    historical_semantic_tape = (
        None
        if boundary_zero
        else _compile_historical_semantic_tape(
            projection,
            request.target_boundary,
            disabled_none,
            transition_capacity=source_transition_count,
        )
    )

    def compile_root(root_id: jnp.ndarray) -> RootActionLicenseOpportunities:
        root_boundary = roots.root_boundary[root_id]
        root_actor = roots.historical_actor[root_id]
        root_valid = (
            roots.valid[root_id]
            & (root_boundary <= request.target_boundary)
            & (root_actor >= 0)
            & jnp.any(root_legal_action_mask[root_id])
        )

        def compile_valid(_: None) -> RootActionLicenseOpportunities:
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
                historical_semantic_tape=historical_semantic_tape,
            )
            return _compile_action_license_opportunities(
                projection,
                root_request,
                base.result,
                root_actor,
                base.historical_replay,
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
    ordinary_opportunities = root_opportunities.ordinary
    root_physical_opportunities = root_opportunities.clue_physical_semantics
    flat_physical_opportunities = PhysicalPredicateSetOpportunities(
        set_valid=root_physical_opportunities.set_opportunities.set_valid.reshape(-1),
        clauses=jax.tree.map(
            lambda value: value.reshape(
                (-1,) + value.shape[-2:]
                if value.ndim >= 4
                else (-1,) + value.shape[-1:]
            ),
            root_physical_opportunities.set_opportunities.clauses,
        ),
    )
    packed_physical_semantics = pack_physical_predicate_sets(
        compilation.program.physical_predicate_sets,
        flat_physical_opportunities,
    )
    root_physical_predicate_set_ids = (
        packed_physical_semantics.opportunity_set_id.reshape(
            root_count,
            _MAX_HISTORICAL_FOCUS_LANES,
            _PHYSICAL_SEMANTIC_VARIANT_COUNT,
        )
    )
    compiled_clue_physical_semantics = CompiledCluePhysicalSemantics(
        focus_identity_mask=root_physical_opportunities.focus_identity_mask,
        predicate_set_id=root_physical_predicate_set_ids,
        focus_card_id=root_physical_opportunities.focus_card_id,
        finesse_valid=root_physical_opportunities.finesse_valid,
        finesse_owner=root_physical_opportunities.finesse_owner,
        finesse_card_id=root_physical_opportunities.finesse_card_id,
        finesse_prerequisite_count=(
            root_physical_opportunities.finesse_prerequisite_count
        ),
        finesse_prerequisite_card_ids=(
            root_physical_opportunities.finesse_prerequisite_card_ids
        ),
        finesse_prerequisite_identity_masks=(
            root_physical_opportunities.finesse_prerequisite_identity_masks
        ),
        two_save_valid=root_physical_opportunities.two_save_valid,
        save_principle_valid=root_physical_opportunities.save_principle_valid,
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
        if selected_license_capacity is None:
            raise ValueError(
                "selected-action license compilation requires a valid row bound"
            )
        if selected_license_capacity <= 0:
            raise ValueError(
                "selected-action license compilation requires a valid row bound"
            )
        selected_license_bound = root_count * selected_license_capacity
        if license_capacity < selected_license_bound:
            raise ValueError(
                "selected-action license capacity cannot cover every semantic root"
            )
    if selected_action_id is not None:
        retained_action_by_root = jnp.where(
            historical_root,
            roots.accepted_action_id,
            selected_action_id,
        ).astype(jnp.int16)
        root_focused_meaning_action_id = retained_action_by_root[:, None]
        action_ids_by_root = retained_action_by_root[:, None]
    else:
        root_focused_meaning_action_id = jnp.broadcast_to(
            action_axis[None, :],
            (root_count, MAX_ACTIONS),
        )
        action_ids_by_root = jnp.broadcast_to(
            action_axis[None, :],
            (root_count, MAX_ACTIONS),
        )

    packed_licenses = _pack_action_license_opportunities(
        root_opportunities,
        action_license_template=compilation.program.action_licenses,
        root_boundaries=roots.root_boundary,
        action_ids_by_root=action_ids_by_root,
        source_by_transition=source_by_transition,
        physical_predicate_set_ids_by_root=(
            root_physical_predicate_set_ids.reshape(
                root_count,
                _ROOT_PHYSICAL_SEMANTIC_SET_COUNT,
            )
        ),
    )
    roots = roots.replace(
        license_start=packed_licenses.root_start,
        license_count=packed_licenses.root_count,
    )
    program = compilation.program.replace(
        action_licenses=packed_licenses.table,
        sources=sources,
        physical_predicate_sets=packed_physical_semantics.table,
    )
    return CompiledMultiRootSemantics(
        program=program,
        roots=roots,
        root_legal_action_mask=root_legal_action_mask,
        root_source_transition_mask=root_source_transition_mask,
        root_focused_meaning_action_id=root_focused_meaning_action_id,
        root_focused_meaning_valid=ordinary_opportunities.focused_meaning_valid,
        root_focused_meaning_physical_card_id=(
            ordinary_opportunities.focused_meaning_physical_card_id
        ),
        root_focused_meaning_identity_mask=(
            ordinary_opportunities.focused_meaning_identity_mask
        ),
        clue_physical_semantics=compiled_clue_physical_semantics,
        physical_semantics_within_capacity=(
            packed_physical_semantics.within_capacity
        ),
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
    physical_predicate_set_count: jnp.ndarray
    physical_predicate_set_handle: jnp.ndarray
    physical_predicate_set_expected: jnp.ndarray
    focused_meaning_valid: jnp.ndarray
    focused_meaning_physical_card_id: jnp.ndarray
    focused_meaning_identity_mask: jnp.ndarray


@struct.dataclass
class CluePhysicalSemanticOpportunities:
    """Canonical guarded meaning packages for one clue branch.

    The first axis is the five identities compatible with the literal clue.
    The second axis uses player seats for owner-specific Finesse uniqueness
    and one final slot for visible-copy 2-Save. Every valid package owns one
    physical predicate set and all downstream semantic rows reuse that set.
    """

    focus_identity_mask: jnp.ndarray
    set_opportunities: PhysicalPredicateSetOpportunities
    focus_card_id: jnp.ndarray
    finesse_valid: jnp.ndarray
    finesse_owner: jnp.ndarray
    finesse_card_id: jnp.ndarray
    finesse_prerequisite_count: jnp.ndarray
    finesse_prerequisite_card_ids: jnp.ndarray
    finesse_prerequisite_identity_masks: jnp.ndarray
    two_save_valid: jnp.ndarray
    save_principle_valid: jnp.ndarray


@struct.dataclass
class GuardedClueLicenseOpportunities:
    """Sparse classifier contributions owned by guarded clue packages."""

    valid: jnp.ndarray
    positive: jnp.ndarray
    kind: jnp.ndarray
    action_id: jnp.ndarray
    classifier_id: jnp.ndarray
    physical_predicate_set_count: jnp.ndarray
    physical_predicate_set_handle: jnp.ndarray
    physical_predicate_set_expected: jnp.ndarray


@struct.dataclass
class CorrelatedGoodTouchDuplicateOpportunities:
    """Observer-relative two-card Good Touch Violation clauses."""

    valid: jnp.ndarray
    new_card_id: jnp.ndarray
    gotten_card_id: jnp.ndarray
    identity_mask: jnp.ndarray


@struct.dataclass
class RootActionLicenseOpportunities:
    """Ordinary classifier rows plus sparse correlated Good Touch rows."""

    ordinary: ActionLicenseOpportunities
    correlated_good_touch_duplicates: CorrelatedGoodTouchDuplicateOpportunities
    clue_physical_semantics: CluePhysicalSemanticOpportunities
    guarded_clue_licenses: GuardedClueLicenseOpportunities


@struct.dataclass
class PackedActionLicenses:
    """Canonical action-license table and its root-local prefix slices."""

    table: ActionLicenseTable
    root_start: jnp.ndarray
    root_count: jnp.ndarray


def _pack_action_license_opportunities(
    opportunities: RootActionLicenseOpportunities,
    *,
    action_license_template: ActionLicenseTable,
    root_boundaries: jnp.ndarray,
    action_ids_by_root: jnp.ndarray,
    source_by_transition: jnp.ndarray,
    physical_predicate_set_ids_by_root: jnp.ndarray,
) -> PackedActionLicenses:
    """Materialize sparse clauses and pack them in root-major order.

    Ordinary classifier contributions and correlated Good Touch duplicate
    clauses use different bounded carriers. This representation boundary
    converts both carriers into the public Action License schema, resolves
    their chronological Source dependencies, and preserves one contiguous
    slice per semantic root.

    Args:
        opportunities: Root-major ordinary and correlated duplicate rows.
        action_license_template: Canonically padded destination table.
        root_boundaries: Replay Boundary owned by every root.
        action_ids_by_root: Canonical Action ID for each root/action column.
        source_by_transition: Source row indexed by Canonical Transition, or
            the null sentinel when that transition has no available Source.
        physical_predicate_set_ids_by_root: Packed physical-set row for each
            root-local guarded clue opportunity.

    Returns:
        Packed table plus the start and count of each root-local slice.

    Raises:
        ValueError: If the root/action axes disagree across the inputs.
    """

    ordinary = opportunities.ordinary
    duplicates = opportunities.correlated_good_touch_duplicates
    guarded = opportunities.guarded_clue_licenses
    root_count = ordinary.valid.shape[0]
    action_count = ordinary.valid.shape[3]
    if root_boundaries.shape != (root_count,):
        raise ValueError("root boundaries must align with opportunity roots")
    if action_ids_by_root.shape != (root_count, action_count):
        raise ValueError("root action IDs must align with opportunity actions")
    if duplicates.valid.shape[0] != root_count:
        raise ValueError("duplicate opportunities must align with ordinary roots")
    if duplicates.valid.shape[2] != action_count:
        raise ValueError("duplicate opportunities must align with ordinary actions")
    if guarded.valid.shape != (root_count, _GUARDED_CLUE_LICENSE_COUNT):
        raise ValueError("guarded clue licenses must align with semantic roots")
    if physical_predicate_set_ids_by_root.shape != (
        root_count,
        _ROOT_PHYSICAL_SEMANTIC_SET_COUNT,
    ):
        raise ValueError("physical predicate sets must align with semantic roots")

    duplicate_shape = duplicates.valid.shape
    classifier_axis = jnp.arange(NUM_CLASSIFIERS, dtype=jnp.int8)
    ordinary_classifiers = jnp.broadcast_to(
        classifier_axis[None, None, :, None],
        ordinary.valid.shape,
    )
    duplicate_classifiers = jnp.full(
        duplicate_shape,
        int(Classifier.GOOD_TOUCH),
        dtype=jnp.int8,
    )
    ordinary_actions = jnp.broadcast_to(
        action_ids_by_root[:, None, None, :],
        ordinary.valid.shape,
    )
    duplicate_actions = jnp.broadcast_to(
        action_ids_by_root[:, None, :],
        duplicate_shape,
    )

    def combine_root_rows(
        ordinary_rows: jnp.ndarray,
        duplicate_rows: jnp.ndarray,
        guarded_rows: jnp.ndarray,
    ) -> jnp.ndarray:
        """Join all sparse carriers without interleaving semantic roots."""

        trailing_shape = ordinary_rows.shape[4:]
        return jnp.concatenate(
            (
                ordinary_rows.reshape((root_count, -1) + trailing_shape),
                duplicate_rows.reshape((root_count, -1) + trailing_shape),
                guarded_rows.reshape((root_count, -1) + trailing_shape),
            ),
            axis=1,
        )

    duplicate_references = jnp.full(duplicate_shape, -1, dtype=jnp.int32)
    duplicate_required_sources = jnp.full(
        duplicate_shape + (MAX_HAND_SIZE,),
        -1,
        dtype=jnp.int16,
    )
    safe_physical_set_handle = jnp.clip(
        ordinary.physical_predicate_set_handle,
        0,
        _ROOT_PHYSICAL_SEMANTIC_SET_COUNT - 1,
    )
    root_physical_set_ids = jnp.broadcast_to(
        physical_predicate_set_ids_by_root[:, None, None, None, :],
        ordinary.physical_predicate_set_handle.shape[:-1]
        + (_ROOT_PHYSICAL_SEMANTIC_SET_COUNT,),
    )
    resolved_ordinary_physical_set_ids = jnp.take_along_axis(
        root_physical_set_ids,
        safe_physical_set_handle,
        axis=-1,
    )
    ordinary_physical_set_slot = (
        jnp.arange(MAX_HAND_SIZE, dtype=jnp.int32)
        < ordinary.physical_predicate_set_count[..., None]
    )
    ordinary_physical_sets_resolved = jnp.all(
        ~ordinary_physical_set_slot
        | (
            (ordinary.physical_predicate_set_handle >= 0)
            & (resolved_ordinary_physical_set_ids >= 0)
        ),
        axis=-1,
    )
    safe_guarded_physical_set_handle = jnp.clip(
        guarded.physical_predicate_set_handle,
        0,
        _ROOT_PHYSICAL_SEMANTIC_SET_COUNT - 1,
    )
    guarded_root_physical_set_ids = jnp.broadcast_to(
        physical_predicate_set_ids_by_root[:, None, :],
        guarded.physical_predicate_set_handle.shape[:-1]
        + (_ROOT_PHYSICAL_SEMANTIC_SET_COUNT,),
    )
    resolved_guarded_physical_set_ids = jnp.take_along_axis(
        guarded_root_physical_set_ids,
        safe_guarded_physical_set_handle,
        axis=-1,
    )
    guarded_physical_set_slot = (
        jnp.arange(MAX_HAND_SIZE, dtype=jnp.int32)
        < guarded.physical_predicate_set_count[..., None]
    )
    guarded_physical_sets_resolved = jnp.all(
        ~guarded_physical_set_slot
        | (
            (guarded.physical_predicate_set_handle >= 0)
            & (resolved_guarded_physical_set_ids >= 0)
        ),
        axis=-1,
    )
    guarded_references = jnp.full(guarded.valid.shape, -1, dtype=jnp.int32)
    guarded_required_sources = jnp.full(
        guarded.valid.shape + (MAX_HAND_SIZE,),
        -1,
        dtype=jnp.int16,
    )
    dense_valid = combine_root_rows(
        ordinary.valid,
        duplicates.valid,
        guarded.valid,
    )
    dense_positive = combine_root_rows(
        ordinary.positive,
        duplicates.valid,
        guarded.positive,
    )
    dense_kind = combine_root_rows(
        ordinary.kind,
        jnp.full(
            duplicate_shape,
            int(LicenseKind.VIOLATION),
            dtype=jnp.uint8,
        ),
        guarded.kind,
    )
    dense_decision_id = combine_root_rows(
        ordinary.decision_id,
        duplicate_references,
        guarded_references,
    )
    dense_guard_id = combine_root_rows(
        ordinary.guard_id,
        duplicate_references,
        guarded_references,
    )
    dense_source_transition = combine_root_rows(
        ordinary.source_transition_index,
        duplicate_references.astype(jnp.int16),
        guarded_references.astype(jnp.int16),
    )
    dense_required_count = combine_root_rows(
        ordinary.required_source_count,
        jnp.zeros(duplicate_shape, dtype=jnp.int32),
        jnp.zeros(guarded.valid.shape, dtype=jnp.int32),
    )
    dense_required_transitions = combine_root_rows(
        ordinary.required_source_transition_indices,
        duplicate_required_sources,
        guarded_required_sources,
    )
    dense_physical_predicate_count = combine_root_rows(
        ordinary.physical_predicate_count,
        jnp.where(duplicates.valid, 2, 0).astype(jnp.int32),
        jnp.zeros(guarded.valid.shape, dtype=jnp.int32),
    )
    duplicate_physical_card_ids = (
        jnp.full(
            duplicate_shape + (MAX_HAND_SIZE,),
            -1,
            dtype=jnp.int32,
        )
        .at[..., 0]
        .set(duplicates.new_card_id)
        .at[..., 1]
        .set(duplicates.gotten_card_id)
    )
    duplicate_physical_identity_masks = (
        jnp.zeros(
            duplicate_shape + (MAX_HAND_SIZE,),
            dtype=jnp.uint32,
        )
        .at[..., 0]
        .set(duplicates.identity_mask)
        .at[..., 1]
        .set(duplicates.identity_mask)
    )
    dense_physical_card_ids = combine_root_rows(
        ordinary.physical_card_ids,
        duplicate_physical_card_ids,
        jnp.full(
            guarded.valid.shape + (MAX_HAND_SIZE,),
            -1,
            dtype=jnp.int32,
        ),
    )
    dense_physical_identity_masks = combine_root_rows(
        ordinary.physical_identity_masks,
        duplicate_physical_identity_masks,
        jnp.zeros(
            guarded.valid.shape + (MAX_HAND_SIZE,),
            dtype=jnp.uint32,
        ),
    )
    dense_physical_predicate_set_count = combine_root_rows(
        ordinary.physical_predicate_set_count,
        jnp.zeros(duplicate_shape, dtype=jnp.int32),
        guarded.physical_predicate_set_count,
    )
    dense_physical_predicate_set_ids = combine_root_rows(
        jnp.where(
            ordinary_physical_set_slot,
            resolved_ordinary_physical_set_ids,
            -1,
        ),
        jnp.full(duplicate_shape + (MAX_HAND_SIZE,), -1, dtype=jnp.int32),
        jnp.where(
            guarded_physical_set_slot,
            resolved_guarded_physical_set_ids,
            -1,
        ),
    )
    dense_physical_predicate_set_expected = combine_root_rows(
        ordinary.physical_predicate_set_expected,
        jnp.ones(duplicate_shape + (MAX_HAND_SIZE,), dtype=jnp.bool_),
        guarded.physical_predicate_set_expected,
    )
    dense_classifiers = combine_root_rows(
        ordinary_classifiers,
        duplicate_classifiers,
        guarded.classifier_id,
    )
    dense_actions = combine_root_rows(
        ordinary_actions,
        duplicate_actions,
        guarded.action_id,
    )
    dense_root_ids = jnp.broadcast_to(
        jnp.arange(root_count, dtype=jnp.int16)[:, None],
        dense_valid.shape,
    )

    opportunity_source_transition = dense_source_transition.reshape(-1)
    safe_opportunity_source = jnp.clip(
        opportunity_source_transition,
        0,
        MAX_TRANSITIONS - 1,
    )
    opportunity_source_id = source_by_transition[safe_opportunity_source]
    source_dependency_resolved = (opportunity_source_transition < 0) | (
        (opportunity_source_transition < MAX_TRANSITIONS)
        & (opportunity_source_id >= 0)
    )
    opportunity_required_count = dense_required_count.reshape(-1)
    opportunity_required_transition = dense_required_transitions.reshape(
        -1,
        MAX_HAND_SIZE,
    )
    required_slot_axis = jnp.arange(MAX_HAND_SIZE, dtype=jnp.int32)
    required_slot = (
        required_slot_axis[None, :] < opportunity_required_count[:, None]
    )
    safe_required_transition = jnp.clip(
        opportunity_required_transition,
        0,
        MAX_TRANSITIONS - 1,
    )
    opportunity_required_source_ids = source_by_transition[
        safe_required_transition
    ]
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
    resolved_valid = (
        dense_valid.reshape(-1)
        & source_dependency_resolved
        & required_dependencies_resolved
        & combine_root_rows(
            ordinary_physical_sets_resolved,
            jnp.ones(duplicate_shape, dtype=jnp.bool_),
            guarded_physical_sets_resolved,
        ).reshape(-1)
    )
    license_count = jnp.sum(resolved_valid, dtype=jnp.int32)
    license_capacity = action_license_template.valid.size
    packed_indices = jnp.nonzero(
        resolved_valid,
        size=license_capacity,
        fill_value=0,
    )[0]
    license_axis = jnp.arange(license_capacity, dtype=jnp.int32)
    license_valid = license_axis < license_count
    packed_root_id = dense_root_ids.reshape(-1)[packed_indices]
    packed_source_transition = opportunity_source_transition[packed_indices]
    packed_source_id = opportunity_source_id[packed_indices]
    table = action_license_template.replace(
        count=license_count,
        valid=license_valid,
        positive=jnp.where(
            license_valid,
            dense_positive.reshape(-1)[packed_indices],
            False,
        ),
        root_boundary=jnp.where(
            license_valid,
            root_boundaries[packed_root_id],
            jnp.asarray(-1, dtype=jnp.int16),
        ),
        action_id=jnp.where(
            license_valid,
            dense_actions.reshape(-1)[packed_indices],
            jnp.asarray(-1, dtype=jnp.int16),
        ).astype(jnp.int8),
        classifier_id=jnp.where(
            license_valid,
            dense_classifiers.reshape(-1)[packed_indices],
            jnp.asarray(-1, dtype=jnp.int8),
        ),
        decision_id=jnp.where(
            license_valid,
            dense_decision_id.reshape(-1)[packed_indices],
            -1,
        ),
        guard_id=jnp.where(
            license_valid,
            dense_guard_id.reshape(-1)[packed_indices],
            -1,
        ),
        source_id=jnp.where(
            license_valid & (packed_source_transition >= 0),
            packed_source_id,
            -1,
        ),
        required_source_count=jnp.where(
            license_valid,
            opportunity_required_count[packed_indices],
            0,
        ),
        required_source_ids=jnp.where(
            license_valid[:, None]
            & (
                required_slot_axis[None, :]
                < opportunity_required_count[packed_indices, None]
            ),
            opportunity_required_source_ids[packed_indices],
            -1,
        ),
        physical_predicate_count=jnp.where(
            license_valid,
            dense_physical_predicate_count.reshape(-1)[packed_indices],
            0,
        ),
        physical_card_ids=jnp.where(
            license_valid[:, None],
            dense_physical_card_ids.reshape(-1, MAX_HAND_SIZE)[packed_indices],
            -1,
        ),
        physical_identity_masks=jnp.where(
            license_valid[:, None],
            dense_physical_identity_masks.reshape(-1, MAX_HAND_SIZE)[
                packed_indices
            ],
            jnp.uint32(0),
        ),
        physical_predicate_set_count=jnp.where(
            license_valid,
            dense_physical_predicate_set_count.reshape(-1)[packed_indices],
            0,
        ),
        physical_predicate_set_ids=jnp.where(
            license_valid[:, None],
            dense_physical_predicate_set_ids.reshape(-1, MAX_HAND_SIZE)[
                packed_indices
            ],
            -1,
        ),
        physical_predicate_set_expected=jnp.where(
            license_valid[:, None],
            dense_physical_predicate_set_expected.reshape(-1, MAX_HAND_SIZE)[
                packed_indices
            ],
            True,
        ),
        kind=jnp.where(
            license_valid,
            dense_kind.reshape(-1)[packed_indices],
            jnp.uint8(0),
        ),
    )
    resolved_by_root = resolved_valid.reshape(dense_valid.shape)
    root_license_count = jnp.sum(resolved_by_root, axis=1, dtype=jnp.int32)
    root_license_end = jnp.cumsum(root_license_count, dtype=jnp.int32)
    return PackedActionLicenses(
        table=table,
        root_start=root_license_end - root_license_count,
        root_count=root_license_count,
    )


def _empty_clue_physical_semantic_opportunities(
) -> CluePhysicalSemanticOpportunities:
    """Return canonical padding for one clue branch's guarded meanings."""

    set_count = _ROOT_PHYSICAL_SEMANTIC_SET_COUNT
    clause_shape = (set_count, MAX_PHYSICAL_PREDICATE_CLAUSES)
    atom_shape = clause_shape + (MAX_PHYSICAL_PREDICATE_ATOMS,)
    clauses = CanonicalSignedDNF(
        clause_valid=jnp.zeros(clause_shape, dtype=jnp.bool_),
        atom_valid=jnp.zeros(atom_shape, dtype=jnp.bool_),
        atom_card_id=jnp.full(atom_shape, -1, dtype=jnp.int32),
        atom_identity_mask=jnp.zeros(atom_shape, dtype=jnp.uint32),
        atom_is_match=jnp.ones(atom_shape, dtype=jnp.bool_),
    )
    return CluePhysicalSemanticOpportunities(
        focus_identity_mask=jnp.zeros(
            (_MAX_HISTORICAL_FOCUS_LANES,),
            dtype=jnp.uint32,
        ),
        set_opportunities=PhysicalPredicateSetOpportunities(
            set_valid=jnp.zeros((set_count,), dtype=jnp.bool_),
            clauses=clauses,
        ),
        focus_card_id=jnp.asarray(-1, dtype=jnp.int8),
        finesse_valid=jnp.zeros(
            (_MAX_HISTORICAL_FOCUS_LANES, MAX_PLAYERS),
            dtype=jnp.bool_,
        ),
        finesse_owner=jnp.full(
            (_MAX_HISTORICAL_FOCUS_LANES, MAX_PLAYERS),
            -1,
            dtype=jnp.int8,
        ),
        finesse_card_id=jnp.full(
            (_MAX_HISTORICAL_FOCUS_LANES, MAX_PLAYERS),
            -1,
            dtype=jnp.int8,
        ),
        finesse_prerequisite_count=jnp.zeros(
            (_MAX_HISTORICAL_FOCUS_LANES, MAX_PLAYERS),
            dtype=jnp.int8,
        ),
        finesse_prerequisite_card_ids=jnp.full(
            (
                _MAX_HISTORICAL_FOCUS_LANES,
                MAX_PLAYERS,
                _MAX_PLAY_PREREQUISITES,
            ),
            -1,
            dtype=jnp.int8,
        ),
        finesse_prerequisite_identity_masks=jnp.zeros(
            (
                _MAX_HISTORICAL_FOCUS_LANES,
                MAX_PLAYERS,
                _MAX_PLAY_PREREQUISITES,
            ),
            dtype=jnp.uint32,
        ),
        two_save_valid=jnp.zeros(
            (_MAX_HISTORICAL_FOCUS_LANES,),
            dtype=jnp.bool_,
        ),
        save_principle_valid=jnp.zeros(
            (
                _MAX_HISTORICAL_FOCUS_LANES,
                _PHYSICAL_SEMANTIC_VARIANT_COUNT,
            ),
            dtype=jnp.bool_,
        ),
    )


def _empty_guarded_clue_license_opportunities(
) -> GuardedClueLicenseOpportunities:
    """Return canonical padding for guarded clue classifier rows."""

    shape = (_GUARDED_CLUE_LICENSE_COUNT,)
    return GuardedClueLicenseOpportunities(
        valid=jnp.zeros(shape, dtype=jnp.bool_),
        positive=jnp.zeros(shape, dtype=jnp.bool_),
        kind=jnp.zeros(shape, dtype=jnp.uint8),
        action_id=jnp.full(shape, -1, dtype=jnp.int8),
        classifier_id=jnp.full(shape, -1, dtype=jnp.int8),
        physical_predicate_set_count=jnp.zeros(shape, dtype=jnp.int32),
        physical_predicate_set_handle=jnp.full(
            shape + (MAX_HAND_SIZE,),
            -1,
            dtype=jnp.int32,
        ),
        physical_predicate_set_expected=jnp.ones(
            shape + (MAX_HAND_SIZE,),
            dtype=jnp.bool_,
        ),
    )


def _giver_visible_hand_geometry(
    hand_card_ids: jnp.ndarray,
    giver: jnp.ndarray,
    already_gotten_by_card: jnp.ndarray,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Return the canonical twenty-card view visible to a clue giver.

    Args:
        hand_card_ids: Stable Cards on fixed player and hand-slot axes.
        giver: Seat giving the clue.
        already_gotten_by_card: Canonical gotten membership by Stable Card.

    Returns:
        Flattened non-giver Stable Cards and whether each is its owner's chop.
    """

    player_axis = jnp.arange(MAX_PLAYERS, dtype=jnp.int8)
    visible_players = jnp.nonzero(
        player_axis != giver,
        size=MAX_PLAYERS - 1,
        fill_value=0,
    )[0]
    visible_hands = hand_card_ids[visible_players]
    safe_visible_hands = jnp.clip(visible_hands, 0, MAX_CARDS - 1)
    visible_gotten = (visible_hands >= 0) & already_gotten_by_card[
        safe_visible_hands
    ]
    chop_slot = select_chop_slot(visible_hands >= 0, visible_gotten)
    chop_card = jnp.take_along_axis(
        visible_hands,
        jnp.clip(chop_slot, 0, MAX_HAND_SIZE - 1)[:, None],
        axis=1,
    )[:, 0]
    visible_is_chop = (visible_hands >= 0) & (
        visible_hands == chop_card[:, None]
    )
    return visible_hands.reshape(-1), visible_is_chop.reshape(-1)


def _compile_clue_physical_semantic_opportunities(
    *,
    active: jnp.ndarray,
    focus_card_id: jnp.ndarray,
    focus_identity_domain: jnp.ndarray,
    clue_identity_bits: jnp.ndarray,
    giver: jnp.ndarray,
    recipient: jnp.ndarray,
    num_players: jnp.ndarray,
    connection_projection: CanonicalPlayConnectionProjection,
    blocked_finesse_owner: jnp.ndarray,
    outer_identity_domains: jnp.ndarray,
    giver_visible_card_ids: jnp.ndarray,
    giver_visible_is_chop: jnp.ndarray,
    two_save_structural: jnp.ndarray,
) -> CluePhysicalSemanticOpportunities:
    """Compile guarded Finesse-owner and visible-copy 2-Save packages.

    Canonical meaning builders own the predicates. This adapter only selects
    the five identities named by the clue, adds the focused-card identity to
    owner-specific Finesse clauses, and lays every package onto the single
    compiler opportunity axis consumed by the physical-set packer.

    Args:
        active: Whether this is a visible historical clue branch.
        focus_card_id: Focused Stable Card.
        focus_identity_domain: Outer-observer identity domain of the focus.
        clue_identity_bits: Five singleton identities named by the clue.
        giver: Historical clue giver.
        recipient: Historical clue recipient.
        num_players: Active topology player count.
        connection_projection: Canonical connection facts for all identities.
        blocked_finesse_owner: Owners with surviving Finesse obligations.
        outer_identity_domains: Outer-observer domains by Stable Card.
        giver_visible_card_ids: Canonical non-giver visible-card axis.
        giver_visible_is_chop: Chop membership aligned with visible cards.
        two_save_structural: 2-Save truth excluding visible-copy eligibility.

    Returns:
        One canonical physical semantic opportunity carrier.
    """

    identity_axis = jnp.arange(NUM_IDENTITIES, dtype=jnp.int32)
    identity_bits = jnp.left_shift(jnp.uint32(1), identity_axis.astype(jnp.uint32))
    clue_lane_identity = jnp.argmax(
        (clue_identity_bits[:, None] & identity_bits[None, :]) != 0,
        axis=1,
    ).astype(jnp.int32)
    lane_bits = clue_identity_bits.astype(jnp.uint32)
    lane_focus_possible = (focus_identity_domain & lane_bits) != 0
    lane_prerequisite_count = connection_projection.prerequisite_count[
        clue_lane_identity
    ]
    lane_prerequisite_identities = connection_projection.prerequisite_identities[
        clue_lane_identity
    ]
    lane_prerequisite_bits = jnp.left_shift(
        jnp.uint32(1),
        jnp.clip(
            lane_prerequisite_identities,
            0,
            NUM_IDENTITIES - 1,
        ).astype(jnp.uint32),
    )
    lane_prompt_owner_count = connection_projection.prompt_owner_count[
        clue_lane_identity
    ]
    lane_candidate_counts = connection_projection.candidate_counts[
        clue_lane_identity
    ]
    lane_candidate_cards = connection_projection.candidate_card_ids[
        clue_lane_identity
    ]
    finesse_cards = jnp.broadcast_to(
        connection_projection.finesse_card_by_owner,
        (_MAX_HISTORICAL_FOCUS_LANES, MAX_PLAYERS),
    )
    first_prerequisite_bits = lane_prerequisite_bits[:, 0]
    finesse_projection = canonical_hidden_source_finesse_uniqueness(
        giver=giver,
        recipient=recipient,
        num_players=num_players,
        finesse_card_by_owner=finesse_cards,
        blocked_owner_mask=jnp.broadcast_to(
            blocked_finesse_owner,
            finesse_cards.shape,
        ),
        required_identity_mask=first_prerequisite_bits,
        prompt_candidate_exists=lane_prompt_owner_count[:, 0] != 0,
        outer_identity_domains=outer_identity_domains,
    )

    prerequisite_axis = jnp.arange(
        _MAX_PLAY_PREREQUISITES,
        dtype=jnp.int32,
    )
    later_prerequisite = (
        (prerequisite_axis[None, :] > 0)
        & (prerequisite_axis[None, :] < lane_prerequisite_count[:, None])
    )
    later_prompt_unique = jnp.all(
        ~later_prerequisite | (lane_candidate_counts == 1),
        axis=1,
    )
    finesse_valid = (
        active
        & lane_focus_possible[:, None]
        & (lane_prerequisite_count[:, None] > 0)
        & later_prompt_unique[:, None]
        & finesse_projection.possible_owner_mask
        & ~finesse_projection.proven_owner_mask
    )

    # Compact the owner-uniqueness clause before adding focus and later-Prompt
    # atoms. Canonical finesse clauses use at most one atom per player seat.
    owner_atom_valid = finesse_projection.clauses.atom_valid
    owner_atom_axis = jnp.arange(MAX_PHYSICAL_PREDICATE_ATOMS, dtype=jnp.int32)
    owner_atom_sort_key = jnp.where(
        owner_atom_valid,
        owner_atom_axis,
        MAX_PHYSICAL_PREDICATE_ATOMS + owner_atom_axis,
    )
    packed_owner_atom = jnp.argsort(owner_atom_sort_key, axis=-1, stable=True)[
        ..., :MAX_PLAYERS
    ]
    packed_owner_valid = jnp.take_along_axis(
        owner_atom_valid,
        packed_owner_atom,
        axis=-1,
    )
    packed_owner_cards = jnp.take_along_axis(
        finesse_projection.clauses.atom_card_id,
        packed_owner_atom,
        axis=-1,
    )
    packed_owner_masks = jnp.take_along_axis(
        finesse_projection.clauses.atom_identity_mask,
        packed_owner_atom,
        axis=-1,
    )
    packed_owner_matches = jnp.take_along_axis(
        finesse_projection.clauses.atom_is_match,
        packed_owner_atom,
        axis=-1,
    )

    owner_clause_shape = (
        _MAX_HISTORICAL_FOCUS_LANES,
        MAX_PLAYERS,
        MAX_PHYSICAL_PREDICATE_CLAUSES,
    )
    owner_atom_shape = owner_clause_shape + (MAX_PHYSICAL_PREDICATE_ATOMS,)
    owner_clause_valid = jnp.zeros(owner_clause_shape, dtype=jnp.bool_).at[
        :, :, 0
    ].set(finesse_valid)
    owner_atoms_valid = jnp.zeros(owner_atom_shape, dtype=jnp.bool_)
    owner_atom_cards = jnp.full(owner_atom_shape, -1, dtype=jnp.int32)
    owner_atom_masks = jnp.zeros(owner_atom_shape, dtype=jnp.uint32)
    owner_atom_matches = jnp.ones(owner_atom_shape, dtype=jnp.bool_)
    owner_atoms_valid = owner_atoms_valid.at[:, :, 0, 0].set(finesse_valid)
    owner_atom_cards = owner_atom_cards.at[:, :, 0, 0].set(focus_card_id)
    owner_atom_masks = owner_atom_masks.at[:, :, 0, 0].set(
        lane_bits[:, None]
    )
    owner_atoms_valid = owner_atoms_valid.at[
        :, :, 0, 1 : 1 + MAX_PLAYERS
    ].set(finesse_valid[..., None] & packed_owner_valid)
    owner_atom_cards = owner_atom_cards.at[
        :, :, 0, 1 : 1 + MAX_PLAYERS
    ].set(packed_owner_cards)
    owner_atom_masks = owner_atom_masks.at[
        :, :, 0, 1 : 1 + MAX_PLAYERS
    ].set(packed_owner_masks)
    owner_atom_matches = owner_atom_matches.at[
        :, :, 0, 1 : 1 + MAX_PLAYERS
    ].set(packed_owner_matches)

    later_atom_start = 1 + MAX_PLAYERS
    later_cards = lane_candidate_cards[:, 1:, 0]
    later_masks = lane_prerequisite_bits[:, 1:]
    later_valid = later_prerequisite[:, 1:] & (later_cards >= 0)
    owner_atoms_valid = owner_atoms_valid.at[
        :, :, 0, later_atom_start : later_atom_start + _MAX_PLAY_PREREQUISITES - 1
    ].set(finesse_valid[..., None] & later_valid[:, None, :])
    owner_atom_cards = owner_atom_cards.at[
        :, :, 0, later_atom_start : later_atom_start + _MAX_PLAY_PREREQUISITES - 1
    ].set(jnp.broadcast_to(later_cards[:, None, :], finesse_valid.shape + later_cards.shape[-1:]))
    owner_atom_masks = owner_atom_masks.at[
        :, :, 0, later_atom_start : later_atom_start + _MAX_PLAY_PREREQUISITES - 1
    ].set(jnp.broadcast_to(later_masks[:, None, :], finesse_valid.shape + later_masks.shape[-1:]))

    two_save_projection = canonical_two_save_visible_copy_dnf(
        focus_card_id=jnp.broadcast_to(
            focus_card_id,
            (_MAX_HISTORICAL_FOCUS_LANES,),
        ),
        identity_mask=lane_bits,
        giver_visible_card_ids=giver_visible_card_ids,
        giver_visible_is_chop=giver_visible_is_chop,
        outer_identity_domains=outer_identity_domains,
    )
    lane_two_save_structural = two_save_structural[clue_lane_identity]
    two_save_valid = (
        active
        & lane_focus_possible
        & lane_two_save_structural
        & two_save_projection.possible
        & ~two_save_projection.proven
    )

    clause_valid = jnp.zeros(
        (
            _MAX_HISTORICAL_FOCUS_LANES,
            _PHYSICAL_SEMANTIC_VARIANT_COUNT,
            MAX_PHYSICAL_PREDICATE_CLAUSES,
        ),
        dtype=jnp.bool_,
    )
    atom_valid = jnp.zeros(
        clause_valid.shape + (MAX_PHYSICAL_PREDICATE_ATOMS,),
        dtype=jnp.bool_,
    )
    atom_card_id = jnp.full(atom_valid.shape, -1, dtype=jnp.int32)
    atom_identity_mask = jnp.zeros(atom_valid.shape, dtype=jnp.uint32)
    atom_is_match = jnp.ones(atom_valid.shape, dtype=jnp.bool_)
    clause_valid = clause_valid.at[:, :MAX_PLAYERS].set(owner_clause_valid)
    atom_valid = atom_valid.at[:, :MAX_PLAYERS].set(owner_atoms_valid)
    atom_card_id = atom_card_id.at[:, :MAX_PLAYERS].set(owner_atom_cards)
    atom_identity_mask = atom_identity_mask.at[:, :MAX_PLAYERS].set(
        owner_atom_masks
    )
    atom_is_match = atom_is_match.at[:, :MAX_PLAYERS].set(owner_atom_matches)
    clause_valid = clause_valid.at[
        :, _TWO_SAVE_PHYSICAL_SEMANTIC_VARIANT
    ].set(two_save_projection.clauses.clause_valid & two_save_valid[:, None])
    atom_valid = atom_valid.at[
        :, _TWO_SAVE_PHYSICAL_SEMANTIC_VARIANT
    ].set(two_save_projection.clauses.atom_valid & two_save_valid[:, None, None])
    atom_card_id = atom_card_id.at[
        :, _TWO_SAVE_PHYSICAL_SEMANTIC_VARIANT
    ].set(two_save_projection.clauses.atom_card_id)
    atom_identity_mask = atom_identity_mask.at[
        :, _TWO_SAVE_PHYSICAL_SEMANTIC_VARIANT
    ].set(two_save_projection.clauses.atom_identity_mask)
    atom_is_match = atom_is_match.at[
        :, _TWO_SAVE_PHYSICAL_SEMANTIC_VARIANT
    ].set(two_save_projection.clauses.atom_is_match)

    finesse_prerequisite_cards = jnp.broadcast_to(
        lane_candidate_cards[:, :, 0][:, None, :],
        (
            _MAX_HISTORICAL_FOCUS_LANES,
            MAX_PLAYERS,
            _MAX_PLAY_PREREQUISITES,
        ),
    )
    finesse_prerequisite_cards = finesse_prerequisite_cards.at[:, :, 0].set(
        finesse_cards
    )
    finesse_prerequisite_masks = jnp.broadcast_to(
        lane_prerequisite_bits[:, None, :],
        finesse_prerequisite_cards.shape,
    )
    prerequisite_valid = prerequisite_axis[None, None, :] < (
        lane_prerequisite_count[:, None, None]
    )
    finesse_prerequisite_cards = jnp.where(
        finesse_valid[..., None] & prerequisite_valid,
        finesse_prerequisite_cards,
        -1,
    ).astype(jnp.int8)
    finesse_prerequisite_masks = jnp.where(
        finesse_valid[..., None] & prerequisite_valid,
        finesse_prerequisite_masks,
        jnp.uint32(0),
    )
    clauses = CanonicalSignedDNF(
        clause_valid=clause_valid.reshape(
            _ROOT_PHYSICAL_SEMANTIC_SET_COUNT,
            MAX_PHYSICAL_PREDICATE_CLAUSES,
        ),
        atom_valid=atom_valid.reshape(
            _ROOT_PHYSICAL_SEMANTIC_SET_COUNT,
            MAX_PHYSICAL_PREDICATE_CLAUSES,
            MAX_PHYSICAL_PREDICATE_ATOMS,
        ),
        atom_card_id=atom_card_id.reshape(
            _ROOT_PHYSICAL_SEMANTIC_SET_COUNT,
            MAX_PHYSICAL_PREDICATE_CLAUSES,
            MAX_PHYSICAL_PREDICATE_ATOMS,
        ),
        atom_identity_mask=atom_identity_mask.reshape(
            _ROOT_PHYSICAL_SEMANTIC_SET_COUNT,
            MAX_PHYSICAL_PREDICATE_CLAUSES,
            MAX_PHYSICAL_PREDICATE_ATOMS,
        ),
        atom_is_match=atom_is_match.reshape(
            _ROOT_PHYSICAL_SEMANTIC_SET_COUNT,
            MAX_PHYSICAL_PREDICATE_CLAUSES,
            MAX_PHYSICAL_PREDICATE_ATOMS,
        ),
    )
    set_valid = jnp.concatenate(
        (finesse_valid, two_save_valid[:, None]),
        axis=1,
    ).reshape(_ROOT_PHYSICAL_SEMANTIC_SET_COUNT)
    return CluePhysicalSemanticOpportunities(
        focus_identity_mask=lane_bits,
        set_opportunities=PhysicalPredicateSetOpportunities(
            set_valid=set_valid,
            clauses=clauses,
        ),
        focus_card_id=focus_card_id.astype(jnp.int8),
        finesse_valid=finesse_valid,
        finesse_owner=jnp.where(
            finesse_valid,
            jnp.arange(MAX_PLAYERS, dtype=jnp.int8)[None, :],
            -1,
        ),
        finesse_card_id=jnp.where(
            finesse_valid,
            finesse_cards,
            -1,
        ).astype(jnp.int8),
        finesse_prerequisite_count=jnp.where(
            finesse_valid,
            lane_prerequisite_count[:, None],
            0,
        ).astype(jnp.int8),
        finesse_prerequisite_card_ids=finesse_prerequisite_cards,
        finesse_prerequisite_identity_masks=finesse_prerequisite_masks,
        two_save_valid=two_save_valid,
        save_principle_valid=jnp.zeros(
            (
                _MAX_HISTORICAL_FOCUS_LANES,
                _PHYSICAL_SEMANTIC_VARIANT_COUNT,
            ),
            dtype=jnp.bool_,
        ),
    )


def _compile_guarded_clue_license_opportunities(
    *,
    clue_semantics: CluePhysicalSemanticOpportunities,
    action_id: jnp.ndarray,
    save_principle_by_lane: jnp.ndarray,
) -> GuardedClueLicenseOpportunities:
    """Compile classifier rows that share guarded clue predicate sets.

    Each package asserts focused-clue Follow and retracts the base projected
    Violation in exactly the same physical worlds. A third contribution
    asserts Save Principle when the canonical non-copy conditions hold.

    Args:
        clue_semantics: Guarded meaning packages for one root clue.
        action_id: Canonical clue action owned by the root.
        save_principle_by_lane: Save Principle truth when the guarded package
            supplies the protective focused meaning.

    Returns:
        Fixed sparse classifier contributions using local physical-set handles.
    """

    row_axis = jnp.arange(_GUARDED_CLUE_LICENSE_COUNT, dtype=jnp.int32)
    set_handle = row_axis // _GUARDED_CLUE_LICENSE_ROWS_PER_SET
    contribution = row_axis % _GUARDED_CLUE_LICENSE_ROWS_PER_SET
    lane = set_handle // _PHYSICAL_SEMANTIC_VARIANT_COUNT
    set_valid = clue_semantics.set_opportunities.set_valid[set_handle]
    save_row = contribution == 2
    valid = set_valid & (~save_row | save_principle_by_lane[lane])
    positive = contribution != 1
    return GuardedClueLicenseOpportunities(
        valid=valid,
        positive=positive,
        kind=jnp.where(
            contribution == 1,
            int(LicenseKind.VIOLATION),
            int(LicenseKind.FOLLOW),
        ).astype(jnp.uint8),
        action_id=jnp.where(valid, action_id, -1).astype(jnp.int8),
        classifier_id=jnp.where(
            valid,
            jnp.where(
                save_row,
                int(Classifier.SAVE_PRINCIPLE),
                int(Classifier.FOCUSED_CLUE),
            ),
            -1,
        ).astype(jnp.int8),
        physical_predicate_set_count=valid.astype(jnp.int32),
        physical_predicate_set_handle=(
            jnp.full(
                (_GUARDED_CLUE_LICENSE_COUNT, MAX_HAND_SIZE),
                -1,
                dtype=jnp.int32,
            )
            .at[:, 0]
            .set(jnp.where(valid, set_handle, -1))
        ),
        physical_predicate_set_expected=jnp.ones(
            (_GUARDED_CLUE_LICENSE_COUNT, MAX_HAND_SIZE),
            dtype=jnp.bool_,
        ),
    )


def _compile_boundary_zero_action_license_opportunities(
    result: HSMResult,
    *,
    retained_action_id: jnp.ndarray | None = None,
) -> RootActionLicenseOpportunities:
    """Compile current-root classifications without historical source logic."""

    classification = result.action_classification
    if retained_action_id is None:
        rule_follow = classification.rule_follow_mask
        rule_violation = classification.rule_violation_mask
        focused_meaning_valid = classification.focused_meaning_mask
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
        focused_meaning_valid = lax.dynamic_index_in_dim(
            classification.focused_meaning_mask,
            safe_retained_action,
            axis=0,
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
    duplicate_shape = (
        _CORRELATED_DUPLICATE_PREDICATE_COUNT,
        rule_follow.shape[1],
    )
    ordinary = ActionLicenseOpportunities(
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
        physical_predicate_set_count=jnp.zeros(shape, dtype=jnp.int32),
        physical_predicate_set_handle=jnp.full(
            shape + (MAX_HAND_SIZE,),
            -1,
            dtype=jnp.int32,
        ),
        physical_predicate_set_expected=jnp.ones(
            shape + (MAX_HAND_SIZE,),
            dtype=jnp.bool_,
        ),
        focused_meaning_valid=focused_meaning_valid,
        focused_meaning_physical_card_id=jnp.full(
            focused_meaning_valid.shape,
            -1,
            dtype=jnp.int32,
        ),
        focused_meaning_identity_mask=jnp.zeros(
            focused_meaning_valid.shape,
            dtype=jnp.uint32,
        ),
    )
    return RootActionLicenseOpportunities(
        ordinary=ordinary,
        correlated_good_touch_duplicates=CorrelatedGoodTouchDuplicateOpportunities(
            valid=jnp.zeros(duplicate_shape, dtype=jnp.bool_),
            new_card_id=jnp.full(duplicate_shape, -1, dtype=jnp.int32),
            gotten_card_id=jnp.full(duplicate_shape, -1, dtype=jnp.int32),
            identity_mask=jnp.zeros(duplicate_shape, dtype=jnp.uint32),
        ),
        clue_physical_semantics=(
            _empty_clue_physical_semantic_opportunities()
        ),
        guarded_clue_licenses=_empty_guarded_clue_license_opportunities(),
    )


def _compile_action_license_opportunities(
    archive: ObserverReplayProjection,
    request: HSMEvaluationRequest,
    result: HSMResult,
    acting_player: jnp.ndarray,
    historical_replay: HistoricalSemanticReplay,
    *,
    retained_action_id: jnp.ndarray | None = None,
) -> RootActionLicenseOpportunities:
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
    hand = archive.hand_card_ids[
        transition,
        archive.transition_target_player[transition].astype(jnp.int32),
    ]
    safe_hand = jnp.clip(hand, 0, MAX_CARDS - 1)
    safe_action = jnp.clip(action_id, 0, MAX_ACTIONS - 1)
    classification = result.action_classification
    projected_focus_slot = classification.clue_focus_slot[safe_action].astype(
        jnp.int32
    )
    literal_focus_card = archive.focus_card_id[transition].astype(jnp.int32)
    focus_card = jnp.where(
        projected_focus_slot >= 0,
        hand[jnp.clip(projected_focus_slot, 0, MAX_HAND_SIZE - 1)],
        literal_focus_card,
    ).astype(jnp.int32)
    safe_focus_card = jnp.clip(focus_card, 0, MAX_CARDS - 1)
    domain = archive.card_identity_mask[safe_focus_card]
    identity_axis = jnp.arange(NUM_IDENTITIES, dtype=jnp.int32)
    identity_bits = jnp.left_shift(jnp.uint32(1), identity_axis.astype(jnp.uint32))
    colors = identity_axis // 5
    ranks = identity_axis % 5
    fireworks = archive.fireworks[transition]
    ready = fireworks[colors] == ranks
    historical_timeline = historical_replay.timeline
    already_gotten_by_card = historical_timeline.already_gotten_before[transition]
    slot_axis = jnp.arange(MAX_HAND_SIZE, dtype=jnp.int32)
    chop_slot = select_chop_slot(
        hand >= 0,
        already_gotten_by_card[safe_hand],
    )
    focus_slot = archive.card_slot[transition, safe_focus_card].astype(jnp.int32)
    focus_on_chop = (focus_card >= 0) & (focus_slot == chop_slot)
    clue_value = archive.transition_clue_value[transition].astype(jnp.int32)
    is_color = archive.transition_clue_is_color[transition]
    trash_identity_mask = canonical_trash_identity_mask(
        fireworks,
        archive.discard_counts[transition],
    )
    remaining_copies = _COPY_COUNTS[identity_axis] - archive.discard_counts[
        transition, identity_axis
    ].astype(jnp.uint8)
    critical = remaining_copies == 1
    visible_hands = archive.hand_card_ids[transition]
    visible_safe = jnp.clip(visible_hands, 0, MAX_CARDS - 1)
    visible_domains = archive.card_identity_mask[visible_safe]
    visible_to_actor = (visible_hands >= 0) & (
        jnp.arange(MAX_PLAYERS, dtype=jnp.int8)[:, None] != acting_player
    )
    matching_visible = canonical_visible_copy_matches(
        visible_to_giver=visible_to_actor[None, :, :],
        visible_identity_domains=visible_domains[None, :, :],
        visible_card_ids=visible_hands[None, :, :],
        identity_bits=identity_bits,
        focus_card_id=jnp.broadcast_to(focus_card, (NUM_IDENTITIES,)),
        focus_can_be_identity=(domain & identity_bits) != 0,
    )
    visible_previously_touched = already_gotten_by_card[visible_safe] & (
        visible_hands >= 0
    )
    ordinary_two_eligible = canonical_two_save_visible_copy_eligibility(
        matching_visible,
        visible_hands,
        visible_previously_touched,
    )
    clue_matches_identity = jnp.where(
        is_color,
        colors == clue_value,
        ranks == clue_value,
    )
    save_meanings = canonical_focused_save_meanings(
        focus_on_chop=focus_on_chop,
        clue_is_color=is_color,
        clue_value=clue_value,
        focus_rank=ranks,
        focus_ready=ready,
        focus_critical=critical,
        focus_trash=(trash_identity_mask & identity_bits) != 0,
        focus_firework_rank=fireworks[colors],
        two_save_visible_copy_eligible=ordinary_two_eligible,
        clue_matches_focus=clue_matches_identity,
    )
    two_save_structural = canonical_focused_save_meanings(
        focus_on_chop=focus_on_chop,
        clue_is_color=is_color,
        clue_value=clue_value,
        focus_rank=ranks,
        focus_ready=ready,
        focus_critical=critical,
        focus_trash=(trash_identity_mask & identity_bits) != 0,
        focus_firework_rank=fireworks[colors],
        two_save_visible_copy_eligible=jnp.ones_like(
            ordinary_two_eligible,
            dtype=jnp.bool_,
        ),
        clue_matches_focus=clue_matches_identity,
    ).two_save
    five_save = save_meanings.five_save
    two_save = save_meanings.two_save
    critical_save = save_meanings.critical_save
    recipient = archive.transition_target_player[transition].astype(jnp.int32)
    effective_identity_masks = (
        historical_timeline.effective_identity_mask_before[transition]
    )
    literal_by_player = (
        historical_timeline.literal_identity_mask_before[transition]
    )
    owner_relative_domains = _owner_relative_identity_domains(
        literal_by_player,
        archive.card_owner_seat[transition],
        effective_identity_masks,
    )
    source_domains = _source_observer_identity_domains(
        archive,
        transition,
        acting_player,
        literal_by_player[acting_player],
        effective_identity_masks,
    )
    blocked_finesse_owner = (
        historical_timeline.blocked_finesse_owner_before[transition]
    )
    exact_connections = _canonical_play_connection_projection(
        focus_identity=identity_axis.astype(jnp.int16),
        focus_card_id=jnp.broadcast_to(focus_card, (NUM_IDENTITIES,)),
        giver=acting_player,
        recipient=jnp.broadcast_to(recipient, (NUM_IDENTITIES,)),
        num_players=archive.num_players,
        fireworks=fireworks,
        hand_card_ids=visible_hands,
        card_in_hand=(archive.card_zone[transition] == int(CardZone.HAND)),
        card_owner=archive.card_owner_seat[transition],
        card_slot=archive.card_slot[transition],
        already_gotten_by_card=already_gotten_by_card,
        prompt_identity_domains=owner_relative_domains,
        finesse_identity_domains=source_domains,
        blocked_finesse_owner=blocked_finesse_owner,
    )
    waiting_play = exact_connections.waiting_play

    literal_recipient_masks = literal_by_player[recipient]
    known_trash = (
        (hand >= 0)
        & (literal_recipient_masks[safe_hand] != 0)
        & ((literal_recipient_masks[safe_hand] & ~trash_identity_mask) == 0)
    )
    recipient_has_known_trash = jnp.any(known_trash)
    touched_now = (hand >= 0) & archive.touched_card_mask[transition, safe_hand]
    newly_touched = touched_now & ~already_gotten_by_card[safe_hand]
    side_new = newly_touched & (hand != focus_card)
    ready_source_by_card = historical_replay.ready_play_source_by_card
    clue_identity_mask = _clue_identity_mask(clue_value, is_color)
    clue_restriction = jnp.where(
        archive.touched_card_mask[transition],
        clue_identity_mask,
        jnp.bitwise_xor(clue_identity_mask, jnp.uint32(_FULL_IDENTITY_MASK)),
    )
    card_in_hand = archive.card_zone[transition] == int(CardZone.HAND)
    card_owner = archive.card_owner_seat[transition]
    recipient_hand_card = card_in_hand & (card_owner == recipient)
    source_post_clue_domains = source_domains & jnp.where(
        recipient_hand_card,
        clue_restriction,
        jnp.uint32(_FULL_IDENTITY_MASK),
    )
    outer_observer = request.perspective_player.astype(jnp.int32)
    outer_domains = _source_observer_identity_domains(
        archive,
        transition,
        outer_observer,
        literal_by_player[outer_observer],
        effective_identity_masks,
    )
    outer_post_clue_domains = outer_domains & jnp.where(
        recipient_hand_card,
        clue_restriction,
        jnp.uint32(_FULL_IDENTITY_MASK),
    )
    hand_domains = source_post_clue_domains[safe_hand]
    post_clue_gotten_by_card = (
        already_gotten_by_card | archive.touched_card_mask[transition]
    )
    clue_identity_lanes = canonical_clue_identity_bits(clue_value, is_color)
    duplicate_projection = canonical_gtp_duplicate_projection(
        source_identity_domains=source_post_clue_domains,
        outer_identity_domains=outer_post_clue_domains,
        card_in_hand=card_in_hand,
        card_owner=card_owner,
        already_gotten_after_clue=post_clue_gotten_by_card,
        newly_touched_by_card=(
            archive.touched_card_mask[transition] & ~already_gotten_by_card
        ),
        candidate_card_ids=hand,
        outer_hand_card_ids=archive.hand_card_ids[transition, outer_observer],
        clue_identity_bits=clue_identity_lanes,
        giver=acting_player,
        outer_observer=outer_observer,
    )
    _, _, hand_good_touch_masks, hand_bad_touch_masks = canonical_gtp_payload(
        candidate_identity_mask=hand_domains,
        newly_touched=newly_touched,
        duplicate_or_already_gotten_identity_mask=(
            duplicate_projection.unary_identity_mask
        ),
        trash_identity_mask=trash_identity_mask,
    )
    focus_good_touch_domain = hand_good_touch_masks[
        jnp.clip(focus_slot, 0, MAX_HAND_SIZE - 1)
    ]
    focus_bad_touch_domain = hand_bad_touch_masks[
        jnp.clip(focus_slot, 0, MAX_HAND_SIZE - 1)
    ]
    side_good_touch_masks = hand_good_touch_masks
    side_bad_touch_masks = hand_bad_touch_masks
    correlated_duplicate_valid = duplicate_projection.correlated_valid.reshape(
        (_CORRELATED_DUPLICATE_PREDICATE_COUNT,)
    )
    correlated_new_card_ids = (
        duplicate_projection.correlated_new_card_id.reshape(
            (_CORRELATED_DUPLICATE_PREDICATE_COUNT,)
        )
    )
    correlated_gotten_card_ids = (
        duplicate_projection.correlated_gotten_card_id.reshape(
            (_CORRELATED_DUPLICATE_PREDICATE_COUNT,)
        )
    )
    correlated_identity_masks = (
        duplicate_projection.correlated_identity_mask.reshape(
            (_CORRELATED_DUPLICATE_PREDICATE_COUNT,)
        )
    )

    active = (
        clue
        & hindsight_visible
        & (focus_card >= 0)
        & (action_id >= 0)
        & (acting_player == archive.transition_actor[transition])
    )
    giver_visible_cards, giver_visible_is_chop = _giver_visible_hand_geometry(
        visible_hands,
        acting_player,
        already_gotten_by_card,
    )
    clue_physical_semantics = _compile_clue_physical_semantic_opportunities(
        active=active,
        focus_card_id=focus_card,
        focus_identity_domain=domain,
        clue_identity_bits=clue_identity_lanes,
        giver=acting_player,
        recipient=recipient,
        num_players=archive.num_players,
        connection_projection=exact_connections,
        blocked_finesse_owner=blocked_finesse_owner,
        outer_identity_domains=outer_post_clue_domains,
        giver_visible_card_ids=giver_visible_cards,
        giver_visible_is_chop=giver_visible_is_chop,
        two_save_structural=two_save_structural,
    )
    guarded_two_save_identity_mask = jnp.bitwise_or.reduce(
        jnp.where(
            clue_physical_semantics.two_save_valid,
            clue_physical_semantics.focus_identity_mask,
            jnp.uint32(0),
        )
    )
    conditional_two_save = (
        guarded_two_save_identity_mask & identity_bits
    ) != 0
    two_save &= ~conditional_two_save
    peer_meaning = ready | waiting_play | five_save | two_save | critical_save
    follow_domain = domain & jnp.bitwise_or.reduce(
        jnp.where(peer_meaning, identity_bits, jnp.uint32(0))
    )
    violation_domain = domain & ~follow_domain
    if retained_action_id is None:
        rule_follow = classification.rule_follow_mask
        rule_violation = classification.rule_violation_mask
        focused_meaning_valid = classification.focused_meaning_mask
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
        focused_meaning_valid = lax.dynamic_index_in_dim(
            classification.focused_meaning_mask,
            safe_retained_action,
            axis=0,
            keepdims=True,
        )
        opportunity_action_id = jnp.asarray(0, dtype=jnp.int32)
        override_active = active & (safe_retained_action == safe_action)
        response_action_ids = jnp.reshape(safe_retained_action, (1,))
    focused_meaning_domains = jnp.stack(
        (
            domain
            & jnp.bitwise_or.reduce(
                jnp.where(ready | waiting_play, identity_bits, jnp.uint32(0))
            ),
            domain
            & jnp.bitwise_or.reduce(
                jnp.where(five_save, identity_bits, jnp.uint32(0))
            ),
            domain
            & jnp.bitwise_or.reduce(
                jnp.where(two_save, identity_bits, jnp.uint32(0))
            ),
            domain
            & jnp.bitwise_or.reduce(
                jnp.where(critical_save, identity_bits, jnp.uint32(0))
            ),
        )
    )
    focused_meaning_physical_card_id = jnp.full(
        focused_meaning_valid.shape,
        -1,
        dtype=jnp.int32,
    )
    focused_meaning_identity_mask = jnp.zeros(
        focused_meaning_valid.shape,
        dtype=jnp.uint32,
    )
    focused_meaning_valid = focused_meaning_valid.at[opportunity_action_id].set(
        jnp.where(
            override_active,
            focused_meaning_domains != 0,
            focused_meaning_valid[opportunity_action_id],
        )
    )
    focused_meaning_physical_card_id = (
        focused_meaning_physical_card_id.at[opportunity_action_id].set(
            jnp.where(
                override_active & (focused_meaning_domains != 0),
                focus_card,
                -1,
            )
        )
    )
    focused_meaning_identity_mask = focused_meaning_identity_mask.at[
        opportunity_action_id
    ].set(
        jnp.where(
            override_active,
            focused_meaning_domains,
            jnp.uint32(0),
        )
    )
    focus_newly_gotten = jnp.any(newly_touched & (hand == focus_card))
    focus_already_gotten = already_gotten_by_card[safe_focus_card]
    focus_known_trash = known_trash[
        jnp.clip(focus_slot, 0, MAX_HAND_SIZE - 1)
    ]
    focus_bad_touch_by_identity = (
        focus_bad_touch_domain & identity_bits
    ) != 0
    save_principle_by_identity = canonical_save_principle(
        clue_valid=active,
        focus_on_chop=focus_on_chop,
        focus_newly_gotten=focus_newly_gotten,
        focus_bad_touch=focus_bad_touch_by_identity,
        focus_already_gotten=focus_already_gotten,
        focus_known_trash=focus_known_trash,
        recipient_has_known_trash=recipient_has_known_trash,
        protective_meaning=peer_meaning,
    )
    guarded_save_principle_by_identity = canonical_save_principle(
        clue_valid=active,
        focus_on_chop=focus_on_chop,
        focus_newly_gotten=focus_newly_gotten,
        focus_bad_touch=focus_bad_touch_by_identity,
        focus_already_gotten=focus_already_gotten,
        focus_known_trash=focus_known_trash,
        recipient_has_known_trash=recipient_has_known_trash,
        protective_meaning=jnp.ones_like(peer_meaning, dtype=jnp.bool_),
    )
    guarded_save_principle_by_lane = jnp.any(
        ((
            clue_physical_semantics.focus_identity_mask[:, None]
            & identity_bits[None, :]
        ) != 0)
        & guarded_save_principle_by_identity[None, :],
        axis=1,
    )
    clue_physical_semantics = clue_physical_semantics.replace(
        save_principle_valid=(
            clue_physical_semantics.set_opportunities.set_valid.reshape(
                _MAX_HISTORICAL_FOCUS_LANES,
                _PHYSICAL_SEMANTIC_VARIANT_COUNT,
            )
            & guarded_save_principle_by_lane[:, None]
        )
    )
    guarded_clue_licenses = _compile_guarded_clue_license_opportunities(
        clue_semantics=clue_physical_semantics,
        action_id=action_id,
        save_principle_by_lane=guarded_save_principle_by_lane,
    )
    save_principle_domain = domain & jnp.bitwise_or.reduce(
        jnp.where(
            save_principle_by_identity,
            identity_bits,
            jnp.uint32(0),
        )
    )
    rule_override = jnp.zeros(rule_follow.shape, dtype=jnp.bool_)
    rule_override = rule_override.at[
        int(Classifier.FOCUSED_CLUE), opportunity_action_id
    ].set(override_active)
    rule_override = rule_override.at[
        int(Classifier.SAVE_PRINCIPLE), opportunity_action_id
    ].set(override_active)
    follow_predicate = jnp.zeros_like(rule_override, dtype=jnp.uint32)
    violation_predicate = jnp.zeros_like(rule_override, dtype=jnp.uint32)
    follow_predicate = follow_predicate.at[
        int(Classifier.FOCUSED_CLUE), opportunity_action_id
    ].set(jnp.where(override_active, follow_domain, jnp.uint32(0)))
    follow_predicate = follow_predicate.at[
        int(Classifier.SAVE_PRINCIPLE), opportunity_action_id
    ].set(jnp.where(override_active, save_principle_domain, jnp.uint32(0)))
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
        .set(focus_good_touch_domain)
        .at[jnp.where(side_new, side_positions, MAX_HAND_SIZE)]
        .set(side_good_touch_masks, mode="drop")
    )
    every_side_has_good_identity = jnp.all(
        ~side_new | (side_good_touch_masks != 0)
    )
    good_touch_clause_valid = (
        jnp.zeros((_LICENSE_CONTRIBUTION_COUNT,), dtype=jnp.bool_)
        .at[0]
        .set(
            active
            & (focus_good_touch_domain != 0)
            & every_side_has_good_identity
        )
        .at[1].set(active & (focus_bad_touch_domain != 0))
        .at[2 + slot_axis]
        .set(
            active
            & side_new
            & (focus_good_touch_domain != 0)
            & (side_bad_touch_masks != 0)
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
        focus_bad_touch_domain
    )
    good_touch_identity_masks = good_touch_identity_masks.at[2 + slot_axis, 0].set(
        focus_good_touch_domain
    )
    good_touch_identity_masks = good_touch_identity_masks.at[2 + slot_axis, 1].set(
        side_bad_touch_masks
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
    duplicate_shape = (
        _CORRELATED_DUPLICATE_PREDICATE_COUNT,
        follow_valid.shape[1],
    )
    duplicate_clause_valid = override_active & correlated_duplicate_valid
    good_touch_duplicate_valid = jnp.zeros(
        duplicate_shape,
        dtype=jnp.bool_,
    ).at[:, opportunity_action_id].set(duplicate_clause_valid)
    good_touch_duplicate_new_card_id = jnp.full(
        duplicate_shape,
        -1,
        dtype=jnp.int32,
    ).at[:, opportunity_action_id].set(
        jnp.where(duplicate_clause_valid, correlated_new_card_ids, -1)
    )
    good_touch_duplicate_gotten_card_id = jnp.full(
        duplicate_shape,
        -1,
        dtype=jnp.int32,
    ).at[
        :, opportunity_action_id
    ].set(jnp.where(duplicate_clause_valid, correlated_gotten_card_ids, -1))
    good_touch_duplicate_identity_mask = jnp.zeros(
        duplicate_shape,
        dtype=jnp.uint32,
    ).at[
        :, opportunity_action_id
    ].set(
        jnp.where(
            duplicate_clause_valid,
            correlated_identity_masks,
            jnp.uint32(0),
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
    # Licenses therefore retain only their semantic prerequisite prefix.
    connection_dependencies = jnp.where(
        prerequisite_valid & every_prerequisite_has_source[:, None],
        prerequisite_sources,
        jnp.int16(-1),
    )[:, :_MAX_PLAY_PREREQUISITES]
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
            (opportunity_action_count, _MAX_PLAY_PREREQUISITES),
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
        valid.shape + (_MAX_PLAY_PREREQUISITES,),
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
    return RootActionLicenseOpportunities(
        ordinary=ActionLicenseOpportunities(
            valid=valid,
            positive=positive,
            kind=jnp.broadcast_to(
                jnp.asarray(
                    (int(LicenseKind.FOLLOW),)
                    + (int(LicenseKind.VIOLATION),)
                    * (_LICENSE_CONTRIBUTION_COUNT - 1),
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
            physical_predicate_set_count=jnp.zeros(
                valid.shape,
                dtype=jnp.int32,
            ),
            physical_predicate_set_handle=jnp.full(
                valid.shape + (MAX_HAND_SIZE,),
                -1,
                dtype=jnp.int32,
            ),
            physical_predicate_set_expected=jnp.ones(
                valid.shape + (MAX_HAND_SIZE,),
                dtype=jnp.bool_,
            ),
            focused_meaning_valid=focused_meaning_valid,
            focused_meaning_physical_card_id=focused_meaning_physical_card_id,
            focused_meaning_identity_mask=focused_meaning_identity_mask,
        ),
        correlated_good_touch_duplicates=CorrelatedGoodTouchDuplicateOpportunities(
            valid=good_touch_duplicate_valid,
            new_card_id=good_touch_duplicate_new_card_id,
            gotten_card_id=good_touch_duplicate_gotten_card_id,
            identity_mask=good_touch_duplicate_identity_mask,
        ),
        clue_physical_semantics=clue_physical_semantics,
        guarded_clue_licenses=guarded_clue_licenses,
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
        physical_predicate_set_count=jnp.where(
            valid,
            licenses.physical_predicate_set_count[packed],
            0,
        ),
        physical_predicate_set_ids=jnp.where(
            valid[:, None],
            licenses.physical_predicate_set_ids[packed],
            -1,
        ),
        physical_predicate_set_expected=jnp.where(
            valid[:, None],
            licenses.physical_predicate_set_expected[packed],
            True,
        ),
        formula_id=jnp.where(valid, licenses.formula_id[packed], -1),
        formula_expected=jnp.where(
            valid,
            licenses.formula_expected[packed],
            True,
        ),
        kind=jnp.where(valid, licenses.kind[packed], 0).astype(jnp.uint8),
    )


def _compact_current_root_action_licenses(
    licenses: ActionLicenseTable,
    selected_rows: jnp.ndarray,
    *,
    capacity: int,
    physical_predicate_width: int,
) -> tuple[ActionLicenseTable, jnp.ndarray]:
    """Compact a proven current-root prefix and report whether every row fit."""

    selected_count = jnp.sum(selected_rows, dtype=jnp.int32)
    predicates_fit = jnp.all(
        ~selected_rows
        | (licenses.physical_predicate_count <= physical_predicate_width)
    )
    compacted = _compact_action_licenses(
        licenses,
        selected_rows,
        capacity=capacity,
        physical_predicate_width=physical_predicate_width,
    )
    return compacted, (selected_count <= capacity) & predicates_fit


def _compact_public_application_axis(
    outputs: OutputContributionTable,
    diagnosis_application_active: jnp.ndarray,
    diagnosis_valid: jnp.ndarray,
    evidence_boundary: jnp.ndarray,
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
        evidence_boundary: Replay Boundary after the last accepted transition.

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
        & (outputs.source_transition_index < evidence_boundary)
        & (outputs.application_provenance_id >= 0)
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


@struct.dataclass
class GuardedSemanticRowReferences:
    """Canonical semantic guard aligned with one fixed-capacity row table."""

    predicate_set_count: jnp.ndarray
    predicate_set_ids: jnp.ndarray
    predicate_set_expected: jnp.ndarray
    predicate_source_transition: jnp.ndarray
    formula_id: jnp.ndarray
    formula_expected: jnp.ndarray


@struct.dataclass
class GuardedResultSemanticReferences:
    """Canonical guards for compiler-augmented result relationships."""

    connections: GuardedSemanticRowReferences
    obligations: GuardedSemanticRowReferences


def _guarded_semantic_row_references(
    capacity: int,
    predicate_width: int = MAX_HAND_SIZE,
) -> GuardedSemanticRowReferences:
    """Return empty canonical guard storage for one semantic row table."""

    predicate_shape = (capacity, predicate_width)
    return GuardedSemanticRowReferences(
        predicate_set_count=jnp.zeros((capacity,), dtype=jnp.int32),
        predicate_set_ids=jnp.full(predicate_shape, -1, dtype=jnp.int32),
        predicate_set_expected=jnp.ones(predicate_shape, dtype=jnp.bool_),
        predicate_source_transition=jnp.full(
            predicate_shape,
            -1,
            dtype=jnp.int16,
        ),
        formula_id=jnp.full((capacity,), -1, dtype=jnp.int32),
        formula_expected=jnp.ones((capacity,), dtype=jnp.bool_),
    )


def _append_guarded_finesse_relationships(
    result: HSMResult,
    semantics: CompiledCluePhysicalSemantics,
    root_valid: jnp.ndarray,
    source_transition_by_root: jnp.ndarray,
) -> tuple[HSMResult, GuardedResultSemanticReferences]:
    """Append every root's owner-specific conditional Finesse relationship.

    Args:
        result: Base semantic projection for the selected root.
        semantics: Packed guarded clue metadata for every semantic root.
        root_valid: Semantic roots available at the selected Replay Boundary.
        source_transition_by_root: Canonical Transition owned by every root.

    Returns:
        Augmented result plus physical-set IDs aligned with added relationship
        rows. Overflow is all-or-nothing and marks result capacity invalid.
    """

    root_count = semantics.finesse_valid.shape[0]
    if root_valid.shape != (root_count,):
        raise ValueError("guarded Finesse root mask must align with semantics")
    if source_transition_by_root.shape != (root_count,):
        raise ValueError("guarded Finesse sources must align with semantics")

    alternative_valid = (
        semantics.finesse_valid & root_valid[:, None, None]
    ).reshape(-1)
    alternative_count = jnp.sum(alternative_valid, dtype=jnp.int32)
    connection_capacity = result.play_connections.valid.size
    obligation_capacity = result.obligations.valid.size
    existing_connection_count = jnp.sum(
        result.play_connections.valid,
        dtype=jnp.int32,
    )
    existing_obligation_count = jnp.sum(
        result.obligations.valid,
        dtype=jnp.int32,
    )
    within_capacity = (
        (existing_connection_count + alternative_count <= connection_capacity)
        & (existing_obligation_count + alternative_count <= obligation_capacity)
    )
    packed_alternative = jnp.nonzero(
        alternative_valid,
        size=connection_capacity,
        fill_value=0,
    )[0]
    alternative_axis = jnp.arange(connection_capacity, dtype=jnp.int32)
    append_valid = (
        within_capacity
        & (alternative_axis < alternative_count)
    )
    alternatives_per_root = _MAX_HISTORICAL_FOCUS_LANES * MAX_PLAYERS
    root_id = packed_alternative // alternatives_per_root
    root_alternative = packed_alternative % alternatives_per_root
    lane = root_alternative // MAX_PLAYERS
    owner = root_alternative % MAX_PLAYERS
    source_transition = source_transition_by_root[root_id]
    connection_row = existing_connection_count + alternative_axis
    obligation_row = existing_obligation_count + alternative_axis
    focus_identity_mask = semantics.focus_identity_mask[root_id, lane]
    prerequisite_count = semantics.finesse_prerequisite_count[
        root_id, lane, owner
    ]
    internal_prerequisite_cards = semantics.finesse_prerequisite_card_ids[
        root_id, lane, owner
    ]
    internal_prerequisite_masks = (
        semantics.finesse_prerequisite_identity_masks[root_id, lane, owner]
    )
    internal_prerequisite_identity = jnp.argmax(
        (
            internal_prerequisite_masks[..., None]
            & jnp.left_shift(
                jnp.uint32(1),
                jnp.arange(NUM_IDENTITIES, dtype=jnp.uint32),
            )[None, :]
        )
        != 0,
        axis=-1,
    ).astype(jnp.int16)
    prerequisite_cards, prerequisite_masks = _pack_public_play_prerequisites(
        internal_prerequisite_cards,
        internal_prerequisite_identity,
        prerequisite_count,
    )
    provenance_id = (
        source_transition.astype(jnp.int32) * connection_capacity
        + packed_alternative
    ).astype(jnp.int16)
    connections = result.play_connections.replace(
        valid=result.play_connections.valid.at[connection_row].set(
            append_valid,
            mode="drop",
        ),
        source_transition_index=(
            result.play_connections.source_transition_index.at[connection_row].set(
                jnp.where(append_valid, source_transition, -1).astype(jnp.int16),
                mode="drop",
            )
        ),
        available_from_boundary=(
            result.play_connections.available_from_boundary.at[connection_row].set(
                jnp.where(append_valid, source_transition + 1, -1).astype(jnp.int16),
                mode="drop",
            )
        ),
        provenance_id=result.play_connections.provenance_id.at[connection_row].set(
            jnp.where(append_valid, provenance_id, -1),
            mode="drop",
        ),
        focus_card_id=result.play_connections.focus_card_id.at[connection_row].set(
            jnp.where(
                append_valid,
                semantics.focus_card_id[root_id],
                -1,
            ).astype(jnp.int8),
            mode="drop",
        ),
        focus_identity_mask=(
            result.play_connections.focus_identity_mask.at[connection_row].set(
                jnp.where(append_valid, focus_identity_mask, jnp.uint32(0)),
                mode="drop",
            )
        ),
        prerequisite_count=(
            result.play_connections.prerequisite_count.at[connection_row].set(
                jnp.where(append_valid, prerequisite_count, 0).astype(jnp.int8),
                mode="drop",
            )
        ),
        prerequisite_card_ids=(
            result.play_connections.prerequisite_card_ids.at[connection_row].set(
                jnp.where(append_valid[:, None], prerequisite_cards, -1),
                mode="drop",
            )
        ),
        prerequisite_identity_masks=(
            result.play_connections.prerequisite_identity_masks.at[
                connection_row
            ].set(
                jnp.where(
                    append_valid[:, None],
                    prerequisite_masks,
                    jnp.uint32(0),
                ),
                mode="drop",
            )
        ),
    )
    candidate_card = semantics.finesse_card_id[root_id, lane, owner]
    candidate_identity_mask = internal_prerequisite_masks[:, 0]
    obligations = result.obligations.replace(
        valid=result.obligations.valid.at[obligation_row].set(
            append_valid,
            mode="drop",
        ),
        source_transition_index=(
            result.obligations.source_transition_index.at[obligation_row].set(
                jnp.where(append_valid, source_transition, -1).astype(jnp.int16),
                mode="drop",
            )
        ),
        available_from_boundary=(
            result.obligations.available_from_boundary.at[obligation_row].set(
                jnp.where(append_valid, source_transition + 1, -1).astype(jnp.int16),
                mode="drop",
            )
        ),
        provenance_id=result.obligations.provenance_id.at[obligation_row].set(
            jnp.where(append_valid, provenance_id, -1),
            mode="drop",
        ),
        kind=result.obligations.kind.at[obligation_row].set(
            jnp.where(append_valid, int(ObligationKind.FINESSE), 0).astype(jnp.uint8),
            mode="drop",
        ),
        owner_player=result.obligations.owner_player.at[obligation_row].set(
            jnp.where(
                append_valid,
                semantics.finesse_owner[root_id, lane, owner],
                -1,
            ).astype(jnp.int8),
            mode="drop",
        ),
        focus_card_id=result.obligations.focus_card_id.at[obligation_row].set(
            jnp.where(
                append_valid,
                semantics.focus_card_id[root_id],
                -1,
            ).astype(jnp.int8),
            mode="drop",
        ),
        focus_identity_mask=(
            result.obligations.focus_identity_mask.at[obligation_row].set(
                jnp.where(append_valid, focus_identity_mask, jnp.uint32(0)),
                mode="drop",
            )
        ),
        candidate_count=result.obligations.candidate_count.at[obligation_row].set(
            append_valid.astype(jnp.int8),
            mode="drop",
        ),
        current_candidate_index=(
            result.obligations.current_candidate_index.at[obligation_row].set(
                jnp.where(append_valid, 0, -1).astype(jnp.int8),
                mode="drop",
            )
        ),
        candidate_card_ids=(
            result.obligations.candidate_card_ids.at[obligation_row, 0].set(
                jnp.where(append_valid, candidate_card, -1).astype(jnp.int8),
                mode="drop",
            )
        ),
        candidate_identity_masks=(
            result.obligations.candidate_identity_masks.at[obligation_row, 0].set(
                jnp.where(
                    append_valid,
                    candidate_identity_mask,
                    jnp.uint32(0),
                ),
                mode="drop",
            )
        ),
    )
    set_id = semantics.predicate_set_id[root_id, lane, owner]
    connection_set_count = jnp.zeros(
        (connection_capacity,),
        dtype=jnp.int32,
    ).at[connection_row].set(append_valid.astype(jnp.int32), mode="drop")
    connection_set_ids = jnp.full(
        (connection_capacity, MAX_HAND_SIZE),
        -1,
        dtype=jnp.int32,
    ).at[connection_row, 0].set(
        jnp.where(append_valid, set_id, -1), mode="drop"
    )
    obligation_set_count = jnp.zeros(
        (obligation_capacity,),
        dtype=jnp.int32,
    ).at[obligation_row].set(append_valid.astype(jnp.int32), mode="drop")
    obligation_set_ids = jnp.full(
        (obligation_capacity, MAX_HAND_SIZE),
        -1,
        dtype=jnp.int32,
    ).at[obligation_row, 0].set(
        jnp.where(append_valid, set_id, -1), mode="drop"
    )
    capacity = result.capacity_diagnostics.replace(
        within_proven_capacity=(
            result.capacity_diagnostics.within_proven_capacity & within_capacity
        ),
        connection_count=(
            existing_connection_count + alternative_count
        ).astype(jnp.int8),
        obligation_count=(
            existing_obligation_count + alternative_count
        ).astype(jnp.int8),
    )
    connection_references = _guarded_semantic_row_references(
        connection_capacity
    )
    connection_references = connection_references.replace(
        predicate_set_count=connection_set_count,
        predicate_set_ids=connection_set_ids,
        predicate_source_transition=(
            connection_references.predicate_source_transition.at[
                connection_row, 0
            ].set(
                jnp.where(append_valid, source_transition, -1).astype(jnp.int16),
                mode="drop",
            )
        ),
    )
    obligation_references = _guarded_semantic_row_references(
        obligation_capacity
    )
    obligation_references = obligation_references.replace(
        predicate_set_count=obligation_set_count,
        predicate_set_ids=obligation_set_ids,
        predicate_source_transition=(
            obligation_references.predicate_source_transition.at[
                obligation_row, 0
            ].set(
                jnp.where(append_valid, source_transition, -1).astype(jnp.int16),
                mode="drop",
            )
        ),
    )
    return (
        result.replace(
            play_connections=connections,
            obligations=obligations,
            capacity_diagnostics=capacity,
        ),
        GuardedResultSemanticReferences(
            connections=connection_references,
            obligations=obligation_references,
        ),
    )


@struct.dataclass
class ConditionalEffectiveGeometry:
    """Surviving guarded obligations that can alter later hand geometry."""

    valid: jnp.ndarray
    obligation_row: jnp.ndarray
    candidate_card_id: jnp.ndarray
    candidate_identity_mask: jnp.ndarray
    owner_player: jnp.ndarray
    predicate_set_id: jnp.ndarray
    source_transition: jnp.ndarray
    within_capacity: jnp.ndarray


def _conditional_effective_geometry(
    archive: ObserverReplayProjection,
    request: HSMEvaluationRequest,
    result: HSMResult,
    references: GuardedResultSemanticReferences,
    disabled_source_transitions: jnp.ndarray,
) -> ConditionalEffectiveGeometry:
    """Pack guarded Prompt/Finesse candidates active before one boundary.

    The returned rows are the canonical conditional part of
    ``already_gotten(world, boundary)``. Every downstream geometry consumer
    uses these same candidate, physical-set, and Source coordinates.
    Overflow is explicit and publishes no partial prefix.
    """

    obligations = result.obligations
    safe_source = jnp.clip(
        obligations.source_transition_index,
        0,
        MAX_TRANSITIONS - 1,
    )
    safe_candidate_index = jnp.clip(
        obligations.current_candidate_index,
        0,
        MAX_HAND_SIZE - 1,
    )
    candidate_card = jnp.take_along_axis(
        obligations.candidate_card_ids,
        safe_candidate_index[:, None],
        axis=1,
    )[:, 0]
    candidate_identity_mask = jnp.take_along_axis(
        obligations.candidate_identity_masks,
        safe_candidate_index[:, None],
        axis=1,
    )[:, 0]
    safe_candidate = jnp.clip(candidate_card, 0, MAX_CARDS - 1)
    predicate_set_id = references.obligations.predicate_set_ids[:, 0]
    conditional = (
        obligations.valid
        & (obligations.source_transition_index >= 0)
        & (obligations.source_transition_index < request.target_boundary)
        & ~disabled_source_transitions[safe_source]
        & (references.obligations.predicate_set_count == 1)
        & references.obligations.predicate_set_expected[:, 0]
        & (predicate_set_id >= 0)
        & (candidate_card >= 0)
        & (
            archive.card_zone[request.target_boundary, safe_candidate]
            == int(CardZone.HAND)
        )
        & (
            archive.card_owner_seat[request.target_boundary, safe_candidate]
            == obligations.owner_player
        )
        & (
            archive.card_identity_mask[safe_candidate]
            & candidate_identity_mask
            != 0
        )
    )
    capacity = MAX_HAND_SIZE
    count = jnp.sum(conditional, dtype=jnp.int32)
    within_capacity = count <= capacity
    axis = jnp.arange(capacity, dtype=jnp.int32)
    packed_row = jnp.nonzero(
        conditional,
        size=capacity,
        fill_value=0,
    )[0]
    valid = within_capacity & (axis < count)
    return ConditionalEffectiveGeometry(
        valid=valid,
        obligation_row=packed_row,
        candidate_card_id=candidate_card[packed_row],
        candidate_identity_mask=candidate_identity_mask[packed_row],
        owner_player=obligations.owner_player[packed_row],
        predicate_set_id=predicate_set_id[packed_row],
        source_transition=obligations.source_transition_index[packed_row],
        within_capacity=within_capacity,
    )


def _append_conditional_ready_focus_connections(
    archive: ObserverReplayProjection,
    request: HSMEvaluationRequest,
    historical_replay: HistoricalSemanticReplay | None,
    result: HSMResult,
    references: GuardedResultSemanticReferences,
    conditions: ConditionalEffectiveGeometry,
) -> tuple[HSMResult, GuardedResultSemanticReferences]:
    """Fork a later Ready-Play focus around surviving guarded obligations.

    A guarded Prompt or Finesse candidate is an invisible clue only in worlds
    where its owning semantic package survives.  This materializer keeps the
    ordinary focus row for the false branch and appends the Ready-Play row
    selected when one such candidate is already gotten.  Both rows reuse the
    originating physical predicate set with opposite polarity.

    The general waiting-Play path is compiled by the canonical clue compiler;
    this helper handles the no-prerequisite focus fork without reconstructing
    Prompt or Finesse ownership.
    """

    if historical_replay is None:
        return result, references

    condition_valid = conditions.valid
    candidate_card = conditions.candidate_card_id
    condition_set_id = conditions.predicate_set_id
    condition_source_transition = conditions.source_transition

    action_axis = jnp.arange(MAX_ACTIONS, dtype=jnp.int32)
    hand_size = archive.hand_size.astype(jnp.int32)
    clue_start = 2 * hand_size
    color_span = 5 * (archive.num_players.astype(jnp.int32) - 1)
    clue_valid = (
        request.legal_action_mask
        & (action_axis >= clue_start)
        & (action_axis < request.noop_action_id.astype(jnp.int32))
        & ~archive.terminal[request.target_boundary]
    )
    is_color = action_axis < clue_start + color_span
    clue_local = jnp.where(
        is_color,
        action_axis - clue_start,
        action_axis - clue_start - color_span,
    )
    recipient_offset = clue_local // 5 + 1
    recipient = (
        archive.current_player[request.target_boundary].astype(jnp.int32)
        + recipient_offset
    ) % archive.num_players.astype(jnp.int32)
    clue_value = clue_local % 5
    cards = archive.hand_card_ids[request.target_boundary, recipient]
    card_valid = cards >= 0
    safe_cards = jnp.clip(cards, 0, MAX_CARDS - 1)
    identities = _representative_identity(archive, safe_cards)
    attributes = jnp.where(is_color[:, None], identities // 5, identities % 5)
    touched = card_valid & (attributes == clue_value[:, None]) & clue_valid[:, None]
    literal_or_unconditional_gotten = (
        historical_replay.timeline.already_gotten_before[
            request.target_boundary
        ]
    )
    conditional_card_in_action_hand = (
        candidate_card[:, None, None] == cards[None, :, :]
    )
    gotten_by_slot = (
        literal_or_unconditional_gotten[safe_cards][None, :, :]
        | conditional_card_in_action_hand
    ) & card_valid[None, :, :]
    focus_slot = select_focus_slot(
        touched[None, :, :],
        gotten_by_slot,
        card_valid[None, :, :],
        archive.hand_size,
    )
    safe_focus_slot = jnp.clip(focus_slot, 0, MAX_HAND_SIZE - 1)
    focus_card = jnp.take_along_axis(
        jnp.broadcast_to(cards[None, :, :], gotten_by_slot.shape),
        safe_focus_slot[..., None],
        axis=2,
    )[..., 0]
    focus_identity = jnp.take_along_axis(
        jnp.broadcast_to(identities[None, :, :], gotten_by_slot.shape),
        safe_focus_slot[..., None],
        axis=2,
    )[..., 0]
    ready = (
        archive.fireworks[
            request.target_boundary,
            focus_identity // 5,
        ]
        == focus_identity % 5
    )

    baseline_play = (
        clue_valid
        & result.action_classification.focused_meaning_mask[
            :, int(FocusedMeaning.PLAY)
        ]
    )
    baseline_connection_row_by_action = (
        jnp.cumsum(baseline_play.astype(jnp.int32)) - 1
    )
    safe_baseline_connection = jnp.clip(
        baseline_connection_row_by_action,
        0,
        result.play_connections.valid.size - 1,
    )
    baseline_focus = result.play_connections.focus_card_id[
        safe_baseline_connection
    ]
    changed_focus = (~baseline_play[None, :]) | (
        focus_card != baseline_focus[None, :]
    )
    alternative_valid = (
        condition_valid[:, None]
        & clue_valid[None, :]
        & ready
        & changed_focus
    )

    connection_capacity = result.play_connections.valid.size
    existing_connection_count = jnp.sum(
        result.play_connections.valid,
        dtype=jnp.int32,
    )
    alternative_count = jnp.sum(alternative_valid, dtype=jnp.int32)
    predicate_width = references.connections.predicate_set_ids.shape[1]
    negative_reference = alternative_valid & baseline_play[None, :]
    negative_match = (
        negative_reference[:, :, None]
        & (
            baseline_connection_row_by_action[None, :, None]
            == jnp.arange(connection_capacity, dtype=jnp.int32)[None, None, :]
        )
    ).reshape(-1, connection_capacity)
    negative_count = jnp.sum(negative_match, axis=0, dtype=jnp.int32)
    predicate_sets_fit = jnp.all(
        references.connections.predicate_set_count + negative_count
        <= predicate_width
    )
    within_capacity = (
        conditions.within_capacity
        & (existing_connection_count + alternative_count <= connection_capacity)
        & predicate_sets_fit
    )

    packed_alternative = jnp.nonzero(
        alternative_valid.reshape(-1),
        size=connection_capacity,
        fill_value=0,
    )[0]
    alternative_axis = jnp.arange(connection_capacity, dtype=jnp.int32)
    append_valid = within_capacity & (alternative_axis < alternative_count)
    selected_obligation = packed_alternative // MAX_ACTIONS
    selected_action = packed_alternative % MAX_ACTIONS
    selected_focus = focus_card[selected_obligation, selected_action]
    selected_identity = focus_identity[selected_obligation, selected_action]
    append_row = existing_connection_count + alternative_axis
    provenance_id = (
        request.target_boundary.astype(jnp.int32) * MAX_ACTIONS
        + selected_action
    ).astype(jnp.int16)
    connections = result.play_connections.replace(
        valid=result.play_connections.valid.at[append_row].set(
            append_valid,
            mode="drop",
        ),
        source_transition_index=(
            result.play_connections.source_transition_index.at[append_row].set(
                jnp.where(append_valid, request.target_boundary, -1).astype(jnp.int16),
                mode="drop",
            )
        ),
        available_from_boundary=(
            result.play_connections.available_from_boundary.at[append_row].set(
                jnp.where(append_valid, request.target_boundary + 1, -1).astype(
                    jnp.int16
                ),
                mode="drop",
            )
        ),
        provenance_id=result.play_connections.provenance_id.at[append_row].set(
            jnp.where(append_valid, provenance_id, -1),
            mode="drop",
        ),
        focus_card_id=result.play_connections.focus_card_id.at[append_row].set(
            jnp.where(append_valid, selected_focus, -1).astype(jnp.int8),
            mode="drop",
        ),
        focus_identity_mask=(
            result.play_connections.focus_identity_mask.at[append_row].set(
                jnp.where(
                    append_valid,
                    jnp.left_shift(
                        jnp.uint32(1),
                        selected_identity.astype(jnp.uint32),
                    ),
                    jnp.uint32(0),
                ),
                mode="drop",
            )
        ),
        prerequisite_count=result.play_connections.prerequisite_count.at[
            append_row
        ].set(jnp.int8(0), mode="drop"),
        prerequisite_card_ids=result.play_connections.prerequisite_card_ids.at[
            append_row
        ].set(jnp.int8(-1), mode="drop"),
        prerequisite_identity_masks=(
            result.play_connections.prerequisite_identity_masks.at[append_row].set(
                jnp.uint32(0),
                mode="drop",
            )
        ),
    )

    connection_set_count = references.connections.predicate_set_count.at[
        append_row
    ].set(append_valid.astype(jnp.int32), mode="drop")
    connection_set_ids = references.connections.predicate_set_ids.at[
        append_row, 0
    ].set(
        jnp.where(
            append_valid,
            condition_set_id[selected_obligation],
            -1,
        ),
        mode="drop",
    )
    connection_set_expected = references.connections.predicate_set_expected
    connection_predicate_source = (
        references.connections.predicate_source_transition.at[
            append_row, 0
        ].set(
            jnp.where(
                append_valid,
                condition_source_transition[selected_obligation],
                -1,
            ).astype(jnp.int16),
            mode="drop",
        )
    )

    negative_rank = jnp.cumsum(negative_match.astype(jnp.int32), axis=0) - 1
    negative_rows, negative_connections = jnp.nonzero(
        negative_match,
        size=connection_capacity * predicate_width,
        fill_value=0,
    )
    negative_axis = jnp.arange(connection_capacity * predicate_width)
    negative_total = jnp.sum(negative_match, dtype=jnp.int32)
    negative_valid = within_capacity & (negative_axis < negative_total)
    negative_obligation = negative_rows // MAX_ACTIONS
    negative_slot = (
        references.connections.predicate_set_count[negative_connections]
        + negative_rank[negative_rows, negative_connections]
    )
    connection_set_ids = connection_set_ids.at[
        jnp.where(negative_valid, negative_connections, connection_capacity),
        jnp.where(negative_valid, negative_slot, predicate_width),
    ].set(
        jnp.where(
            negative_valid,
            condition_set_id[negative_obligation],
            -1,
        ),
        mode="drop",
    )
    connection_set_expected = connection_set_expected.at[
        jnp.where(negative_valid, negative_connections, connection_capacity),
        jnp.where(negative_valid, negative_slot, predicate_width),
    ].set(False, mode="drop")
    connection_predicate_source = connection_predicate_source.at[
        jnp.where(negative_valid, negative_connections, connection_capacity),
        jnp.where(negative_valid, negative_slot, predicate_width),
    ].set(
        jnp.where(
            negative_valid,
            condition_source_transition[negative_obligation],
            -1,
        ).astype(jnp.int16),
        mode="drop",
    )
    connection_set_count = connection_set_count + jnp.where(
        within_capacity,
        negative_count,
        0,
    )
    capacity = result.capacity_diagnostics.replace(
        within_proven_capacity=(
            result.capacity_diagnostics.within_proven_capacity & within_capacity
        ),
        connection_count=(
            existing_connection_count + alternative_count
        ).astype(jnp.int8),
    )
    return (
        result.replace(
            play_connections=connections,
            capacity_diagnostics=capacity,
        ),
        references.replace(
            connections=references.connections.replace(
                predicate_set_count=connection_set_count,
                predicate_set_ids=connection_set_ids,
                predicate_set_expected=connection_set_expected,
                predicate_source_transition=connection_predicate_source,
            ),
        ),
    )


def _conditional_clue_classifications(
    archive: ObserverReplayProjection,
    request: HSMEvaluationRequest,
    historical_replay: HistoricalSemanticReplay,
    result: HSMResult,
    conditions: ConditionalEffectiveGeometry,
) -> ActionClassification:
    """Reproject clue rules under each canonical conditional gotten lane."""

    target_boundary = request.target_boundary

    def project_condition(
        condition: tuple[
            jnp.ndarray,
            jnp.ndarray,
            jnp.ndarray,
            jnp.ndarray,
            jnp.ndarray,
        ],
    ) -> ActionClassification:
        valid, obligation_row, candidate_card, candidate_mask, owner = condition
        safe_card = jnp.clip(candidate_card, 0, MAX_CARDS - 1)
        safe_owner = jnp.clip(owner, 0, MAX_PLAYERS - 1)

        def project(_: None) -> ActionClassification:
            timeline = historical_replay.timeline
            gotten = timeline.already_gotten_before.at[
                target_boundary,
                safe_card,
            ].set(True)
            effective_identity = timeline.effective_identity_mask_before.at[
                target_boundary,
                safe_card,
            ].set(
                timeline.effective_identity_mask_before[
                    target_boundary,
                    safe_card,
                ]
                | candidate_mask
            )
            blocked_owner = timeline.blocked_finesse_owner_before.at[
                target_boundary,
                safe_owner,
            ].set(True)
            conditional_obligation = jax.tree.map(
                lambda values: jnp.zeros_like(values).at[0].set(
                    values[obligation_row]
                ),
                result.obligations,
            )
            conditional_obligation = conditional_obligation.replace(
                valid=conditional_obligation.valid.at[0].set(True)
            )
            obligations = _append_valid_rows(
                historical_replay.result.obligations,
                conditional_obligation,
            )
            conditional_replay = historical_replay.replace(
                result=historical_replay.result.replace(obligations=obligations),
                timeline=timeline.replace(
                    already_gotten_before=gotten,
                    effective_identity_mask_before=effective_identity,
                    blocked_finesse_owner_before=blocked_owner,
                ),
            )
            return _project_candidate_clues(
                archive,
                request,
                result,
                conditional_replay,
            ).action_classification

        return lax.cond(
            valid,
            project,
            lambda _: result.action_classification,
            operand=None,
        )

    return jax.vmap(project_condition)(
        (
            conditions.valid,
            conditions.obligation_row,
            conditions.candidate_card_id,
            conditions.candidate_identity_mask,
            conditions.owner_player,
        )
    )


def _append_conditional_geometry_action_licenses(
    program: GuardedTemporalConstraintProgram,
    archive: ObserverReplayProjection,
    request: HSMEvaluationRequest,
    historical_replay: HistoricalSemanticReplay | None,
    result: HSMResult,
    conditions: ConditionalEffectiveGeometry,
    source_by_transition: jnp.ndarray,
) -> tuple[
    GuardedTemporalConstraintProgram,
    ActionClassification,
    jnp.ndarray,
]:
    """Apply conditional clue-geometry deltas to every classifier license.

    Ordinary licenses remain the false/source-inactive branch. When a guarded
    obligation survives, negative delta rows retract meanings that no longer
    hold and positive rows assert newly valid meanings. Both use the same
    physical predicate set and owning Source as the relationship projection.
    """

    if historical_replay is None:
        alternative = jax.tree.map(
            lambda value: jnp.broadcast_to(
                value,
                (conditions.valid.size,) + value.shape,
            ),
            result.action_classification,
        )
        return program, alternative, jnp.asarray(True, dtype=jnp.bool_)

    alternative = _conditional_clue_classifications(
        archive,
        request,
        historical_replay,
        result,
        conditions,
    )
    baseline = result.action_classification
    baseline_by_kind = jnp.stack(
        (baseline.rule_follow_mask, baseline.rule_violation_mask),
        axis=0,
    )
    alternative_by_kind = jnp.stack(
        (alternative.rule_follow_mask, alternative.rule_violation_mask),
        axis=1,
    )
    kind_count = 2
    condition_count = conditions.valid.size
    action_axis = jnp.arange(MAX_ACTIONS, dtype=jnp.int32)
    clue_action = (
        request.legal_action_mask
        & (action_axis >= 2 * archive.hand_size.astype(jnp.int32))
        & (action_axis < request.noop_action_id.astype(jnp.int32))
    )
    delta_shape = (condition_count, kind_count, NUM_CLASSIFIERS, MAX_ACTIONS)
    baseline_by_kind = jnp.broadcast_to(
        baseline_by_kind[None, ...],
        delta_shape,
    )
    delta_valid = (
        conditions.valid[:, None, None, None]
        & clue_action[None, None, None, :]
        & (alternative_by_kind != baseline_by_kind)
    )
    delta_count = jnp.sum(delta_valid, dtype=jnp.int32)
    licenses = program.action_licenses
    existing_count = jnp.sum(licenses.valid, dtype=jnp.int32)
    capacity = licenses.valid.size
    within_capacity = (
        conditions.within_capacity
        & (existing_count + delta_count <= capacity)
    )
    opportunity_count = delta_valid.size
    packed_delta = jnp.nonzero(
        delta_valid.reshape(-1),
        size=opportunity_count,
        fill_value=0,
    )[0]
    delta_axis = jnp.arange(opportunity_count, dtype=jnp.int32)
    append_valid = within_capacity & (delta_axis < delta_count)
    append_row = existing_count + delta_axis

    action_ids = jnp.broadcast_to(
        action_axis[None, None, None, :],
        delta_shape,
    ).reshape(-1)
    classifier_ids = jnp.broadcast_to(
        jnp.arange(NUM_CLASSIFIERS, dtype=jnp.int32)[None, None, :, None],
        delta_shape,
    ).reshape(-1)
    kind_values = jnp.broadcast_to(
        jnp.asarray(
            (int(LicenseKind.FOLLOW), int(LicenseKind.VIOLATION)),
            dtype=jnp.uint8,
        )[None, :, None, None],
        delta_shape,
    ).reshape(-1)
    condition_ids = jnp.broadcast_to(
        jnp.arange(condition_count, dtype=jnp.int32)[:, None, None, None],
        delta_shape,
    ).reshape(-1)
    selected_condition = condition_ids[packed_delta]
    selected_source_transition = conditions.source_transition[selected_condition]
    safe_source_transition = jnp.clip(
        selected_source_transition,
        0,
        MAX_TRANSITIONS - 1,
    )
    selected_source_id = source_by_transition[safe_source_transition]
    selected_set_id = conditions.predicate_set_id[selected_condition]
    selected_positive = alternative_by_kind.reshape(-1)[packed_delta]

    licenses = licenses.replace(
        count=jnp.where(
            within_capacity,
            existing_count + delta_count,
            existing_count,
        ),
        valid=licenses.valid.at[append_row].set(append_valid, mode="drop"),
        positive=licenses.positive.at[append_row].set(
            jnp.where(append_valid, selected_positive, False),
            mode="drop",
        ),
        root_boundary=licenses.root_boundary.at[append_row].set(
            jnp.where(append_valid, request.target_boundary, -1).astype(jnp.int16),
            mode="drop",
        ),
        action_id=licenses.action_id.at[append_row].set(
            jnp.where(append_valid, action_ids[packed_delta], -1).astype(jnp.int8),
            mode="drop",
        ),
        classifier_id=licenses.classifier_id.at[append_row].set(
            jnp.where(
                append_valid,
                classifier_ids[packed_delta],
                -1,
            ).astype(jnp.int8),
            mode="drop",
        ),
        decision_id=licenses.decision_id.at[append_row].set(-1, mode="drop"),
        guard_id=licenses.guard_id.at[append_row].set(-1, mode="drop"),
        source_id=licenses.source_id.at[append_row].set(
            jnp.where(append_valid, selected_source_id, -1),
            mode="drop",
        ),
        required_source_count=licenses.required_source_count.at[append_row].set(
            0,
            mode="drop",
        ),
        required_source_ids=licenses.required_source_ids.at[append_row].set(
            -1,
            mode="drop",
        ),
        physical_predicate_count=licenses.physical_predicate_count.at[
            append_row
        ].set(0, mode="drop"),
        physical_card_ids=licenses.physical_card_ids.at[append_row].set(
            -1,
            mode="drop",
        ),
        physical_identity_masks=licenses.physical_identity_masks.at[
            append_row
        ].set(jnp.uint32(0), mode="drop"),
        physical_predicate_set_count=licenses.physical_predicate_set_count.at[
            append_row
        ].set(append_valid.astype(jnp.int32), mode="drop"),
        physical_predicate_set_ids=licenses.physical_predicate_set_ids.at[
            append_row,
            0,
        ].set(jnp.where(append_valid, selected_set_id, -1), mode="drop"),
        physical_predicate_set_expected=(
            licenses.physical_predicate_set_expected.at[append_row].set(
                True,
                mode="drop",
            )
        ),
        formula_id=licenses.formula_id.at[append_row].set(-1, mode="drop"),
        formula_expected=licenses.formula_expected.at[append_row].set(
            True,
            mode="drop",
        ),
        kind=licenses.kind.at[append_row].set(
            jnp.where(append_valid, kind_values[packed_delta], 0).astype(jnp.uint8),
            mode="drop",
        ),
    )
    return program.replace(action_licenses=licenses), alternative, within_capacity


def _attach_source_linked_predicate_formulas(
    program: GuardedTemporalConstraintProgram,
    request: HSMEvaluationRequest,
    result: HSMResult,
    references: GuardedResultSemanticReferences,
    source_by_transition: jnp.ndarray,
) -> tuple[
    GuardedTemporalConstraintProgram,
    GuardedResultSemanticReferences,
    jnp.ndarray,
]:
    """Gate historical physical meanings by continued Source activity.

    Each unique historical condition owns one shared four-row formula package:
    Physical Set, Source Active, their conjunction, and its negation. Consumers
    with several signed conditions receive a short shared-AND chain. Current
    root packages keep their direct physical-set references because no Source
    row exists for an action that is still being classified.

    Overflow is all-or-nothing. The original predicate references remain in
    place, the formula table stays empty, and the returned capacity proof is
    false so no partially source-linked result can be published.
    """

    predicate_width = references.connections.predicate_set_ids.shape[1]
    consumer_set_ids = jnp.concatenate(
        (
            references.connections.predicate_set_ids,
            references.obligations.predicate_set_ids,
        ),
        axis=0,
    )
    consumer_expected = jnp.concatenate(
        (
            references.connections.predicate_set_expected,
            references.obligations.predicate_set_expected,
        ),
        axis=0,
    )
    consumer_source_transition = jnp.concatenate(
        (
            references.connections.predicate_source_transition,
            references.obligations.predicate_source_transition,
        ),
        axis=0,
    )
    consumer_count = jnp.concatenate(
        (
            references.connections.predicate_set_count,
            references.obligations.predicate_set_count,
        )
    )
    predicate_axis = jnp.arange(predicate_width, dtype=jnp.int32)
    active_slot = predicate_axis[None, :] < consumer_count[:, None]
    safe_source_transition = jnp.clip(
        consumer_source_transition,
        0,
        MAX_TRANSITIONS - 1,
    )
    consumer_source_id = source_by_transition[safe_source_transition]
    historical_slot = (
        active_slot
        & (consumer_set_ids >= 0)
        & (consumer_source_transition >= 0)
        & (consumer_source_transition < request.target_boundary)
        & (consumer_source_id >= 0)
    )

    set_capacity = program.physical_predicate_sets.valid.size
    flat_valid = historical_slot.reshape(-1)
    flat_set_id = consumer_set_ids.reshape(-1)
    flat_source_id = consumer_source_id.reshape(-1)
    flat_expected = consumer_expected.reshape(-1)
    pair_key = flat_source_id * set_capacity + flat_set_id
    pair_axis = jnp.arange(pair_key.size, dtype=jnp.int32)
    invalid_pair_key = set_capacity * program.sources.valid.size
    sorted_pair_position = jnp.argsort(
        jnp.where(flat_valid, pair_key, invalid_pair_key),
        stable=True,
    )
    sorted_pair_key = pair_key[sorted_pair_position]
    sorted_pair_valid = flat_valid[sorted_pair_position]
    unique_sorted_pair = sorted_pair_valid & (
        (pair_axis == 0)
        | (sorted_pair_key != jnp.roll(sorted_pair_key, 1))
    )
    pair_index_sorted = jnp.cumsum(
        unique_sorted_pair.astype(jnp.int32)
    ) - 1
    pair_index = jnp.full_like(pair_index_sorted, -1).at[
        sorted_pair_position
    ].set(pair_index_sorted)
    unique_pair_count = jnp.sum(unique_sorted_pair, dtype=jnp.int32)
    packed_unique_sorted_position = jnp.nonzero(
        unique_sorted_pair,
        size=pair_key.size,
        fill_value=0,
    )[0]
    packed_unique_pair = sorted_pair_position[
        packed_unique_sorted_position
    ]
    unique_pair_valid = pair_axis < unique_pair_count
    signed_literal_id = 4 * pair_index + jnp.where(flat_expected, 2, 3)
    signed_literal_id = jnp.where(flat_valid, signed_literal_id, -1).reshape(
        historical_slot.shape
    )

    literal_sort_key = jnp.where(
        historical_slot,
        predicate_axis[None, :],
        predicate_width + predicate_axis[None, :],
    )
    packed_literal_slot = jnp.argsort(literal_sort_key, axis=1, stable=True)
    packed_literal_id = jnp.take_along_axis(
        signed_literal_id,
        packed_literal_slot,
        axis=1,
    )
    historical_count = jnp.sum(historical_slot, axis=1, dtype=jnp.int32)
    operator_width = max(predicate_width - 1, 1)
    operator_stage = jnp.arange(operator_width, dtype=jnp.int32)
    operator_valid = operator_stage[None, :] < jnp.maximum(
        historical_count[:, None] - 1,
        0,
    )
    operator_rank = jnp.cumsum(operator_valid.reshape(-1).astype(jnp.int32)) - 1
    operator_count = jnp.sum(operator_valid, dtype=jnp.int32)
    package_row_count = 4 * unique_pair_count
    operator_row_id = (package_row_count + operator_rank).reshape(
        operator_valid.shape
    )
    safe_final_operator = jnp.clip(
        historical_count - 2,
        0,
        operator_width - 1,
    )
    final_operator_id = jnp.take_along_axis(
        operator_row_id,
        safe_final_operator[:, None],
        axis=1,
    )[:, 0]
    consumer_formula_id = jnp.where(
        historical_count == 1,
        packed_literal_id[:, 0],
        jnp.where(historical_count > 1, final_operator_id, -1),
    ).astype(jnp.int32)

    formulas = program.predicate_formulas
    required_formula_count = package_row_count + operator_count
    within_capacity = required_formula_count <= formulas.valid.size
    formula_axis = jnp.arange(formulas.valid.size, dtype=jnp.int32)
    published_formula_count = jnp.where(
        within_capacity,
        required_formula_count,
        0,
    )
    formula_valid = formula_axis < published_formula_count
    formula_kind = jnp.zeros_like(formulas.kind)
    formula_set_id = jnp.full_like(formulas.physical_predicate_set_id, -1)
    formula_source_id = jnp.full_like(formulas.source_id, -1)
    formula_left_id = jnp.full_like(formulas.left_id, -1)
    formula_right_id = jnp.full_like(formulas.right_id, -1)
    unique_index = jnp.arange(pair_key.size, dtype=jnp.int32)
    package_valid = within_capacity & unique_pair_valid
    package_base = 4 * unique_index
    selected_set_id = flat_set_id[packed_unique_pair]
    selected_source_id = flat_source_id[packed_unique_pair]
    formula_kind = formula_kind.at[package_base].set(
        jnp.where(
            package_valid,
            int(PredicateFormulaKind.PHYSICAL_SET),
            0,
        ).astype(jnp.uint8),
        mode="drop",
    )
    formula_set_id = formula_set_id.at[package_base].set(
        jnp.where(package_valid, selected_set_id, -1),
        mode="drop",
    )
    formula_kind = formula_kind.at[package_base + 1].set(
        jnp.where(
            package_valid,
            int(PredicateFormulaKind.SOURCE_ACTIVE),
            0,
        ).astype(jnp.uint8),
        mode="drop",
    )
    formula_source_id = formula_source_id.at[package_base + 1].set(
        jnp.where(package_valid, selected_source_id, -1),
        mode="drop",
    )
    formula_kind = formula_kind.at[package_base + 2].set(
        jnp.where(package_valid, int(PredicateFormulaKind.AND), 0).astype(
            jnp.uint8
        ),
        mode="drop",
    )
    formula_left_id = formula_left_id.at[package_base + 2].set(
        jnp.where(package_valid, package_base, -1),
        mode="drop",
    )
    formula_right_id = formula_right_id.at[package_base + 2].set(
        jnp.where(package_valid, package_base + 1, -1),
        mode="drop",
    )
    formula_kind = formula_kind.at[package_base + 3].set(
        jnp.where(package_valid, int(PredicateFormulaKind.NOT), 0).astype(
            jnp.uint8
        ),
        mode="drop",
    )
    formula_left_id = formula_left_id.at[package_base + 3].set(
        jnp.where(package_valid, package_base + 2, -1),
        mode="drop",
    )

    flat_operator_valid = within_capacity & operator_valid.reshape(-1)
    flat_operator_row = operator_row_id.reshape(-1)
    operator_destination = jnp.where(
        flat_operator_valid,
        flat_operator_row,
        formulas.valid.size,
    )
    flat_operator_stage = jnp.broadcast_to(
        operator_stage[None, :],
        operator_valid.shape,
    ).reshape(-1)
    flat_operator_consumer = jnp.broadcast_to(
        jnp.arange(consumer_set_ids.shape[0], dtype=jnp.int32)[:, None],
        operator_valid.shape,
    ).reshape(-1)
    operator_left = jnp.where(
        flat_operator_stage == 0,
        packed_literal_id[flat_operator_consumer, 0],
        flat_operator_row - 1,
    )
    operator_right = packed_literal_id[
        flat_operator_consumer,
        jnp.clip(flat_operator_stage + 1, 0, predicate_width - 1),
    ]
    formula_kind = formula_kind.at[operator_destination].set(
        jnp.where(
            flat_operator_valid,
            int(PredicateFormulaKind.AND),
            0,
        ).astype(jnp.uint8),
        mode="drop",
    )
    formula_left_id = formula_left_id.at[operator_destination].set(
        jnp.where(flat_operator_valid, operator_left, -1),
        mode="drop",
    )
    formula_right_id = formula_right_id.at[operator_destination].set(
        jnp.where(flat_operator_valid, operator_right, -1),
        mode="drop",
    )
    formula_table = formulas.replace(
        count=published_formula_count.astype(jnp.int32),
        valid=formula_valid,
        kind=formula_kind,
        physical_predicate_set_id=formula_set_id,
        source_id=formula_source_id,
        left_id=formula_left_id,
        right_id=formula_right_id,
    )

    connection_capacity = result.play_connections.valid.size
    connection_formula_id = consumer_formula_id[:connection_capacity]
    obligation_formula_id = consumer_formula_id[connection_capacity:]
    publish_formula = within_capacity & (consumer_formula_id >= 0)
    publish_slot = within_capacity & historical_slot
    retained_slot = active_slot & ~publish_slot
    retained_sort_key = jnp.where(
        retained_slot,
        predicate_axis[None, :],
        predicate_width + predicate_axis[None, :],
    )
    retained_order = jnp.argsort(retained_sort_key, axis=1, stable=True)
    retained_count = jnp.sum(retained_slot, axis=1, dtype=jnp.int32)
    retained_valid = predicate_axis[None, :] < retained_count[:, None]
    retained_set_ids = jnp.where(
        retained_valid,
        jnp.take_along_axis(consumer_set_ids, retained_order, axis=1),
        -1,
    )
    retained_set_expected = jnp.where(
        retained_valid,
        jnp.take_along_axis(consumer_expected, retained_order, axis=1),
        True,
    )
    retained_source_transition = jnp.where(
        retained_valid,
        jnp.take_along_axis(
            consumer_source_transition,
            retained_order,
            axis=1,
        ),
        -1,
    ).astype(jnp.int16)
    return (
        program.replace(predicate_formulas=formula_table),
        references.replace(
            connections=references.connections.replace(
                predicate_set_count=retained_count[:connection_capacity],
                predicate_set_ids=retained_set_ids[:connection_capacity],
                predicate_set_expected=(
                    retained_set_expected[:connection_capacity]
                ),
                predicate_source_transition=(
                    retained_source_transition[:connection_capacity]
                ),
                formula_id=jnp.where(
                    publish_formula[:connection_capacity],
                    connection_formula_id,
                    -1,
                ),
            ),
            obligations=references.obligations.replace(
                predicate_set_count=retained_count[connection_capacity:],
                predicate_set_ids=retained_set_ids[connection_capacity:],
                predicate_set_expected=(
                    retained_set_expected[connection_capacity:]
                ),
                predicate_source_transition=(
                    retained_source_transition[connection_capacity:]
                ),
                formula_id=jnp.where(
                    publish_formula[connection_capacity:],
                    obligation_formula_id,
                    -1,
                ),
            ),
        ),
        within_capacity,
    )


def _aggregate_projected_action_semantics(
    compiled: CompiledMultiRootSemantics,
    archive: ObserverReplayProjection,
    request: HSMEvaluationRequest,
    result: HSMResult,
    historical_replay: HistoricalSemanticReplay | None,
    *,
    materialize_diagnoses: bool,
    disabled_source_transitions: jnp.ndarray,
    correctness_capacities: CorrectnessCapacities,
    catalogue_actions: bool = False,
    selected_action_id: jnp.ndarray | None = None,
    current_license_capacity: int | None = None,
    current_physical_predicate_width: int | None = None,
    current_physical_predicate_set_capacity: int | None = None,
    selected_license_capacity: int | None = None,
    selected_physical_predicate_width: int | None = None,
    exact_solver=solve_exact_program,
) -> HSMExactFullDiagnosticComputation | HSMResult:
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
    target_root_matches = compiled.roots.valid & (
        compiled.roots.root_boundary == request.target_boundary
    )
    target_root_id = jnp.min(
        jnp.where(
            target_root_matches,
            jnp.arange(compiled.roots.valid.size, dtype=jnp.int32),
            compiled.roots.valid.size,
        )
    )
    safe_target_root_id = jnp.clip(
        target_root_id,
        0,
        compiled.roots.valid.size - 1,
    )
    focused_meaning_action_ids = compiled.root_focused_meaning_action_id[
        safe_target_root_id
    ].astype(jnp.int32)
    safe_focused_meaning_action_ids = jnp.clip(
        focused_meaning_action_ids,
        0,
        MAX_ACTIONS - 1,
    )
    target_root_exists = target_root_id < compiled.roots.valid.size
    guarded_relationship_root = compiled.roots.valid & (
        compiled.roots.root_boundary <= request.target_boundary
    )
    result, guarded_result_references = _append_guarded_finesse_relationships(
        result,
        compiled.clue_physical_semantics,
        guarded_relationship_root,
        compiled.roots.root_boundary,
    )
    conditional_geometry = _conditional_effective_geometry(
        archive,
        request,
        result,
        guarded_result_references,
        disabled_source_transitions,
    )
    result, guarded_result_references = (
        _append_conditional_ready_focus_connections(
            archive,
            request,
            historical_replay,
            result,
            guarded_result_references,
            conditional_geometry,
        )
    )
    classification = result.action_classification
    focused_meaning_valid = (
        jnp.zeros_like(classification.focused_meaning_mask)
        .at[safe_focused_meaning_action_ids]
        .max(
            compiled.root_focused_meaning_valid[safe_target_root_id]
            & target_root_exists,
            mode="drop",
        )
    )
    focused_meaning_physical_card_id = (
        jnp.full(
            classification.focused_meaning_mask.shape,
            -1,
            dtype=jnp.int32,
        )
        .at[safe_focused_meaning_action_ids]
        .set(
            compiled.root_focused_meaning_physical_card_id[safe_target_root_id],
            mode="drop",
        )
    )
    focused_meaning_identity_mask = (
        jnp.zeros(
            classification.focused_meaning_mask.shape,
            dtype=jnp.uint32,
        )
        .at[safe_focused_meaning_action_ids]
        .set(
            compiled.root_focused_meaning_identity_mask[safe_target_root_id],
            mode="drop",
        )
    )
    hindsight_target = request.target_boundary < request.evidence_boundary
    focused_meaning_source_transition = jnp.where(
        hindsight_target & focused_meaning_valid,
        request.target_boundary,
        jnp.asarray(-1, dtype=jnp.int16),
    )
    focused_meaning_provenance_id = jnp.where(
        hindsight_target & focused_meaning_valid,
        request.target_boundary.astype(jnp.int32) * MAX_ACTIONS
        + jnp.arange(MAX_ACTIONS, dtype=jnp.int32)[:, None],
        -1,
    )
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
    program, conditional_classification, conditional_geometry_licenses_fit = (
        _append_conditional_geometry_action_licenses(
            program,
            archive,
            request,
            historical_replay,
            result,
            conditional_geometry,
            source_by_transition,
        )
    )
    result = result.replace(
        capacity_diagnostics=result.capacity_diagnostics.replace(
            within_proven_capacity=(
                result.capacity_diagnostics.within_proven_capacity
                & conditional_geometry_licenses_fit
            )
        )
    )
    (
        program,
        guarded_result_references,
        predicate_formulas_within_capacity,
    ) = _attach_source_linked_predicate_formulas(
        program,
        request,
        result,
        guarded_result_references,
        source_by_transition,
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
    target_license_rows = program.action_licenses.valid & (
        program.action_licenses.root_boundary == request.target_boundary
    )
    compact_current_root = materialize_diagnoses
    compact_selected_action = not materialize_diagnoses and not catalogue_actions
    if compact_current_root:
        if (
            current_license_capacity is None
            or current_physical_predicate_width is None
            or current_physical_predicate_set_capacity is None
        ):
            raise ValueError(
                "full-diagnostic aggregation requires current-root license bounds"
            )
        licenses, current_root_licenses_fit = (
            _compact_current_root_action_licenses(
                program.action_licenses,
                target_license_rows,
                capacity=current_license_capacity,
                physical_predicate_width=current_physical_predicate_width,
            )
        )
    else:
        licenses = _compact_action_licenses(
            program.action_licenses,
            target_license_rows,
            capacity=(
                selected_license_capacity if compact_selected_action else None
            ),
            physical_predicate_width=(
                selected_physical_predicate_width
                if compact_selected_action
                else None
            ),
        )
        current_root_licenses_fit = jnp.asarray(True, dtype=jnp.bool_)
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
    # A guarded physical-semantic package already owns its complete condition.
    # Retaining the compiler's counterfactual clue-branch Guard here would add a
    # second optional axis and let derived geometry separate from its source.
    connection_guard_ids = jnp.where(
        (
            guarded_result_references.connections.predicate_set_count > 0
        )
        | (guarded_result_references.connections.formula_id >= 0),
        -1,
        connection_guard_ids,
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
        & result.play_connections.valid[None, :]
        & (
            result.obligations.source_transition_index[:, None]
            == result.play_connections.source_transition_index[None, :]
        )
        & (
            result.obligations.provenance_id[:, None]
            == result.play_connections.provenance_id[None, :]
        )
        & (
            result.obligations.focus_card_id[:, None]
            == result.play_connections.focus_card_id[None, :]
        )
        & (
            result.obligations.focus_identity_mask[:, None]
            == result.play_connections.focus_identity_mask[None, :]
        )
    )
    current_obligation = jnp.any(
        obligation_connection_match & current_connection[None, :],
        axis=1,
    )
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
    obligation_guard_ids = jnp.where(
        (
            guarded_result_references.obligations.predicate_set_count > 0
        )
        | (guarded_result_references.obligations.formula_id >= 0),
        -1,
        obligation_guard_ids,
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
    declared_prerequisite_slot = (
        result_prerequisite_axis[None, :]
        < result.play_connections.prerequisite_count[:, None]
    )
    # Chronological Prompt chains retain their full declared length even when
    # only a prefix currently has concrete card witnesses. The typed exact
    # package owns only materialized child rows; later unresolved stages stay
    # in the historical connection/obligation carrier until replay advances.
    result_prerequisite_slot = (
        declared_prerequisite_slot
        & (result.play_connections.prerequisite_card_ids >= 0)
        & (result.play_connections.prerequisite_card_ids < identity_decision_count)
        & (result.play_connections.prerequisite_identity_masks != 0)
    )
    historical_connection_opportunity = (
        result.play_connections.valid
        & (connection_source_ids >= 0)
        & (
            (
                result.play_connections.source_transition_index
                < request.target_boundary
            )
            | (connection_guard_ids >= 0)
            | (
                guarded_result_references.connections.predicate_set_count
                > 0
            )
            | (guarded_result_references.connections.formula_id >= 0)
        )
        & (result.play_connections.focus_card_id >= 0)
        & (result.play_connections.focus_card_id < identity_decision_count)
        & (result.play_connections.focus_identity_mask != 0)
        & (
            result.play_connections.prerequisite_count
            <= _MAX_PLAY_PREREQUISITES
        )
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
    obligation_connection_match_count = jnp.sum(
        obligation_connection_match,
        axis=1,
        dtype=jnp.int32,
    )
    matched_result_connection = jnp.argmax(
        obligation_connection_match,
        axis=1,
    )
    result_obligation_to_typed = jnp.where(
        result.obligations.valid & (obligation_connection_match_count == 1),
        result_connection_to_typed[matched_result_connection],
        -1,
    ).astype(jnp.int32)
    historical_obligation = result.obligations.valid & (
        result.obligations.source_transition_index < request.target_boundary
    )
    historical_connection = result.play_connections.valid & (
        result.play_connections.source_transition_index < request.target_boundary
    )
    historical_connections_mapped = jnp.all(
        ~historical_connection | (result_connection_to_typed >= 0)
    )
    historical_obligations_mapped = jnp.all(
        ~historical_obligation | (result_obligation_to_typed >= 0)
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
        & historical_connections_mapped
        & historical_obligations_mapped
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
    packed_connection_prerequisite_count = jnp.sum(
        result_prerequisite_slot,
        axis=1,
        dtype=jnp.int32,
    )[packed_result_connections]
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
        physical_predicate_set_count=jnp.where(
            typed_connection_valid,
            guarded_result_references.connections.predicate_set_count[
                packed_result_connections
            ],
            0,
        ).astype(jnp.int32),
        physical_predicate_set_ids=jnp.where(
            typed_connection_valid[:, None],
            guarded_result_references.connections.predicate_set_ids[
                packed_result_connections
            ],
            -1,
        ).astype(jnp.int32),
        physical_predicate_set_expected=jnp.where(
            typed_connection_valid[:, None],
            guarded_result_references.connections.predicate_set_expected[
                packed_result_connections
            ],
            True,
        ),
        formula_id=jnp.where(
            typed_connection_valid,
            guarded_result_references.connections.formula_id[
                packed_result_connections
            ],
            -1,
        ).astype(jnp.int32),
        formula_expected=jnp.where(
            typed_connection_valid,
            guarded_result_references.connections.formula_expected[
                packed_result_connections
            ],
            True,
        ),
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
            available=(classification.available | hindsight_target),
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
            & predicate_formulas_within_capacity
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

    historical_timeline = (
        historical_replay.timeline
        if historical_replay is not None
        else _empty_historical_semantic_timeline(archive)
    )
    if historical_replay is not None:
        result = result.replace(
            card_notes=_project_diagnostic_observer_card_notes(
                archive,
                request,
                result.card_notes,
                disabled_source_transitions,
                historical_replay,
            )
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
    safe_note_cards = jnp.clip(result.card_notes.stable_card_id, 0, MAX_CARDS - 1)
    side_good_touch_contributions = _historical_side_good_touch_identity_masks(
        archive,
        request.target_boundary,
        result.card_notes,
        disabled_source_transitions,
        historical_timeline,
    )
    historical_source_count = side_good_touch_contributions.shape[0]
    source_axis = jnp.arange(historical_source_count, dtype=jnp.int16)
    side_contribution_source_transition = jnp.min(
        jnp.where(
            side_good_touch_contributions != 0,
            source_axis[:, None],
            jnp.int16(historical_source_count),
        ),
        axis=0,
    )
    side_contribution_valid = (
        side_contribution_source_transition < historical_source_count
    )
    safe_side_source = jnp.clip(
        side_contribution_source_transition,
        0,
        historical_source_count - 1,
    )
    side_contribution_masks = jnp.take_along_axis(
        side_good_touch_contributions,
        safe_side_source[None, :],
        axis=0,
    )[0]
    side_note_slots = jnp.arange(MAX_HAND_SIZE, dtype=jnp.int32)
    side_contribution_cards = result.card_notes.stable_card_id
    side_contribution_source_ids = source_by_transition[safe_side_source]
    side_contribution_provenance_ids = (
        safe_side_source.astype(jnp.int32) * MAX_CARDS
        + jnp.clip(side_contribution_cards, 0, MAX_CARDS - 1)
    )
    note_source_transitions = jnp.full(note_masks.shape, -1, dtype=jnp.int16)
    note_source_ids = jnp.full(note_masks.shape, -1, dtype=jnp.int32)
    note_provenance_ids = jnp.full(note_masks.shape, -1, dtype=jnp.int32)
    note_physical_cards = jnp.broadcast_to(
        result.card_notes.stable_card_id[None, :],
        note_masks.shape,
    )
    note_slot_by_card = (
        jnp.full((MAX_CARDS,), MAX_HAND_SIZE, dtype=jnp.int32)
        .at[
            jnp.where(result.card_notes.valid, safe_note_cards, MAX_CARDS)
        ]
        .set(
            jnp.arange(MAX_HAND_SIZE, dtype=jnp.int32),
            mode="drop",
        )
    )
    focused_meaning_note_field = jnp.asarray((0, 3, 4, 5), dtype=jnp.int32)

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
    target_guarded_semantics = jax.tree.map(
        lambda value: value[safe_target_root_id],
        compiled.clue_physical_semantics,
    )
    guarded_set_valid = (
        target_guarded_semantics.predicate_set_id.reshape(-1) >= 0
    )
    guarded_set_axis = jnp.arange(
        _ROOT_PHYSICAL_SEMANTIC_SET_COUNT,
        dtype=jnp.int32,
    )
    guarded_lane = guarded_set_axis // _PHYSICAL_SEMANTIC_VARIANT_COUNT
    guarded_variant = guarded_set_axis % _PHYSICAL_SEMANTIC_VARIANT_COUNT
    guarded_finesse = jnp.concatenate(
        (
            target_guarded_semantics.finesse_valid,
            jnp.zeros(
                (_MAX_HISTORICAL_FOCUS_LANES, 1),
                dtype=jnp.bool_,
            ),
        ),
        axis=1,
    ).reshape(-1)
    guarded_two_save = (
        guarded_variant == _TWO_SAVE_PHYSICAL_SEMANTIC_VARIANT
    ) & jnp.repeat(
        target_guarded_semantics.two_save_valid,
        _PHYSICAL_SEMANTIC_VARIANT_COUNT,
    )
    guarded_save_principle = (
        target_guarded_semantics.save_principle_valid.reshape(-1)
    )
    guarded_output_slot = jnp.arange(4, dtype=jnp.int32)
    guarded_output_valid = guarded_set_valid[:, None] & jnp.stack(
        (
            guarded_finesse | guarded_two_save,
            guarded_finesse,
            guarded_finesse,
            guarded_save_principle,
        ),
        axis=1,
    )
    guarded_action_id = _accepted_transition_action_id(
        archive,
        request.target_boundary.astype(jnp.int32),
    ).astype(jnp.int32)
    guarded_output_is_meaning = guarded_output_slot[None, :] == 0
    guarded_output_kind = jnp.where(
        guarded_output_is_meaning,
        int(OutputKind.FOCUSED_MEANING),
        int(OutputKind.SEMANTIC_EVIDENCE),
    ).astype(jnp.uint8)
    guarded_output_auxiliary = jnp.where(
        guarded_output_is_meaning,
        jnp.where(
            guarded_finesse[:, None],
            int(FocusedMeaning.PLAY),
            int(FocusedMeaning.TWO_SAVE),
        ),
        jnp.where(
            guarded_output_slot[None, :] == 1,
            int(EvidenceFlag.PLAY_WAITING),
            jnp.where(
                guarded_output_slot[None, :] == 2,
                int(EvidenceFlag.PLAY_FINESSE),
                int(EvidenceFlag.SAVE_PRINCIPLE_APPLIED),
            ),
        ),
    ).astype(jnp.int32)
    guarded_output_identity_mask = jnp.where(
        guarded_output_is_meaning,
        target_guarded_semantics.focus_identity_mask[guarded_lane, None],
        jnp.uint32(0),
    )
    guarded_output_set_id = jnp.broadcast_to(
        target_guarded_semantics.predicate_set_id.reshape(-1)[:, None],
        guarded_output_valid.shape,
    )
    guarded_connection_match = (
        guarded_set_valid[:, None, None]
        & (
            guarded_result_references.connections.predicate_set_ids[None, :, :]
            == target_guarded_semantics.predicate_set_id.reshape(-1)[:, None, None]
        )
        & guarded_result_references.connections.predicate_set_expected[None, :, :]
        & (
            jnp.arange(MAX_HAND_SIZE, dtype=jnp.int32)[None, None, :]
            < guarded_result_references.connections.predicate_set_count[
                None, :, None
            ]
        )
        & (result_connection_to_typed[None, :, None] >= 0)
    )
    guarded_connection_match_count = jnp.sum(
        guarded_connection_match,
        axis=(1, 2),
        dtype=jnp.int32,
    )
    guarded_typed_connection_id = jnp.max(
        jnp.where(
            guarded_connection_match,
            result_connection_to_typed[None, :, None],
            -1,
        ),
        axis=(1, 2),
    )
    guarded_output_connection_id = jnp.broadcast_to(
        jnp.where(
            guarded_finesse & (guarded_connection_match_count == 1),
            guarded_typed_connection_id,
            -1,
        )[:, None],
        guarded_output_valid.shape,
    )
    output_valid_opportunities = jnp.concatenate(
        (
            side_contribution_valid.reshape(-1),
            note_output_valid.reshape(-1),
            connection_focus_valid,
            prerequisite_output_valid.reshape(-1),
            obligation_focus_valid,
            candidate_output_valid.reshape(-1),
            focused_meaning_valid.reshape(-1),
            classification.semantic_evidence_mask.reshape(-1),
            guarded_output_valid.reshape(-1),
        )
    )
    output_kind_opportunities = jnp.concatenate(
        (
            jnp.full(
                side_contribution_masks.size,
                int(OutputKind.CARD_NOTE),
                dtype=jnp.uint8,
            ),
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
            jnp.broadcast_to(
                guarded_output_kind,
                guarded_output_valid.shape,
            ).reshape(-1),
        )
    )
    output_target_opportunities = jnp.concatenate(
        (
            side_note_slots.reshape(-1),
            note_slots.reshape(-1),
            jnp.arange(result.play_connections.valid.size, dtype=jnp.int32),
            connection_rows.reshape(-1),
            jnp.arange(result.obligations.valid.size, dtype=jnp.int32),
            obligation_rows.reshape(-1),
            focused_actions.reshape(-1),
            evidence_actions.reshape(-1),
            jnp.full(
                guarded_output_valid.size,
                guarded_action_id,
                dtype=jnp.int32,
            ),
        )
    )
    output_auxiliary_opportunities = jnp.concatenate(
        (
            jnp.full(
                side_contribution_masks.size,
                8,
                dtype=jnp.int32,
            ),
            note_fields.reshape(-1),
            jnp.zeros(result.play_connections.valid.size, dtype=jnp.int32),
            (prerequisite_rows + 1).reshape(-1),
            jnp.zeros(result.obligations.valid.size, dtype=jnp.int32),
            (candidate_rows + 1).reshape(-1),
            focused_fields.reshape(-1),
            evidence_fields.reshape(-1),
            guarded_output_auxiliary.reshape(-1),
        )
    )
    output_mask_opportunities = jnp.concatenate(
        (
            side_contribution_masks.reshape(-1),
            note_masks.reshape(-1),
            result.play_connections.focus_identity_mask,
            result.play_connections.prerequisite_identity_masks.reshape(-1),
            result.obligations.focus_identity_mask,
            result.obligations.candidate_identity_masks.reshape(-1),
            focused_meaning_identity_mask.reshape(-1),
            jnp.zeros(classification.semantic_evidence_mask.size, dtype=jnp.uint32),
            guarded_output_identity_mask.reshape(-1),
        )
    ).astype(jnp.uint32)
    output_source_transition_opportunities = jnp.concatenate(
        (
            side_contribution_source_transition.astype(jnp.int16).reshape(-1),
            note_source_transitions.reshape(-1),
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
            focused_meaning_source_transition.reshape(-1),
            jnp.full(classification.semantic_evidence_mask.size, -1, dtype=jnp.int16),
            jnp.full(
                guarded_output_valid.size,
                request.target_boundary,
                dtype=jnp.int16,
            ),
        )
    )
    output_rule_opportunities = jnp.concatenate(
        (
            jnp.full(
                side_contribution_masks.size,
                int(HSMApplicationRule.CARD_NOTE),
                dtype=jnp.int16,
            ),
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
            jnp.where(
                guarded_output_is_meaning,
                int(HSMApplicationRule.FOCUSED_ACTION_MEANING),
                int(HSMApplicationRule.ACTION_SEMANTIC_EVIDENCE),
            ).astype(jnp.int16).repeat(
                _ROOT_PHYSICAL_SEMANTIC_SET_COUNT,
                axis=0,
            ).reshape(-1),
        )
    )
    output_meaning_opportunities = jnp.concatenate(
        (
            jnp.full(
                side_contribution_masks.size,
                int(HSMApplicationMeaning.GOOD_TOUCH_NOTE),
                dtype=jnp.int16,
            ),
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
            jnp.where(
                guarded_output_is_meaning,
                guarded_output_auxiliary
                + int(HSMApplicationMeaning.FOCUSED_PLAY),
                guarded_output_auxiliary
                + int(HSMApplicationMeaning.EVIDENCE_TEMPO),
            ).astype(jnp.int16).reshape(-1),
        )
    )
    output_subject_kind_opportunities = jnp.concatenate(
        (
            jnp.full(
                side_contribution_masks.size,
                int(HSMApplicationSubjectKind.STABLE_CARD),
                dtype=jnp.uint8,
            ),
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
            jnp.full(
                guarded_output_valid.size,
                int(HSMApplicationSubjectKind.CANONICAL_ACTION),
                dtype=jnp.uint8,
            ),
        )
    )
    output_subject_opportunities = jnp.concatenate(
        (
            side_contribution_cards.astype(jnp.int16).reshape(-1),
            result.card_notes.stable_card_id[note_slots].reshape(-1),
            result.play_connections.focus_card_id,
            result.play_connections.prerequisite_card_ids.reshape(-1),
            result.obligations.focus_card_id,
            result.obligations.candidate_card_ids.reshape(-1),
            focused_actions.astype(jnp.int16).reshape(-1),
            evidence_actions.astype(jnp.int16).reshape(-1),
            jnp.full(
                guarded_output_valid.size,
                guarded_action_id,
                dtype=jnp.int16,
            ),
        )
    )
    output_physical_card_opportunities = jnp.concatenate(
        (
            jnp.full(
                side_contribution_masks.size,
                -1,
                dtype=jnp.int16,
            ),
            note_physical_cards.reshape(-1),
            result.play_connections.focus_card_id,
            result.play_connections.prerequisite_card_ids.reshape(-1),
            result.obligations.focus_card_id,
            result.obligations.candidate_card_ids.reshape(-1),
            focused_meaning_physical_card_id.astype(jnp.int16).reshape(-1),
            jnp.full(classification.semantic_evidence_mask.size, -1, dtype=jnp.int16),
            jnp.broadcast_to(
                jnp.where(
                    guarded_output_is_meaning,
                    target_guarded_semantics.focus_card_id,
                    -1,
                ),
                guarded_output_valid.shape,
            ).astype(jnp.int16).reshape(-1),
        )
    )
    output_provenance_opportunities = jnp.concatenate(
        (
            side_contribution_provenance_ids.reshape(-1),
            note_provenance_ids.reshape(-1),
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
            focused_meaning_provenance_id.reshape(-1),
            jnp.full(classification.semantic_evidence_mask.size, -1, dtype=jnp.int32),
            jnp.full(
                guarded_output_valid.size,
                request.target_boundary.astype(jnp.int32) * MAX_ACTIONS
                + guarded_action_id,
                dtype=jnp.int32,
            ),
        )
    )
    output_source_opportunities = jnp.concatenate(
        (
            side_contribution_source_ids.reshape(-1),
            note_source_ids.reshape(-1),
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
            jnp.full(guarded_output_valid.size, -1, dtype=jnp.int32),
        )
    )
    output_guard_opportunities = jnp.concatenate(
        (
            jnp.full(
                side_contribution_masks.size,
                -1,
                dtype=jnp.int32,
            ),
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
            jnp.full(guarded_output_valid.size, -1, dtype=jnp.int32),
        )
    )
    output_connection_opportunities = jnp.concatenate(
        (
            jnp.full(side_contribution_masks.size, -1, dtype=jnp.int32),
            jnp.full(note_masks.size, -1, dtype=jnp.int32),
            result_connection_to_typed,
            jnp.broadcast_to(
                result_connection_to_typed[:, None],
                result.play_connections.prerequisite_identity_masks.shape,
            ).reshape(-1),
            result_obligation_to_typed,
            jnp.broadcast_to(
                result_obligation_to_typed[:, None],
                result.obligations.candidate_identity_masks.shape,
            ).reshape(-1),
            jnp.full(
                classification.focused_meaning_mask.size,
                -1,
                dtype=jnp.int32,
            ),
            jnp.full(
                classification.semantic_evidence_mask.size,
                -1,
                dtype=jnp.int32,
            ),
            guarded_output_connection_id.reshape(-1),
        )
    )
    output_predicate_set_count_opportunities = jnp.concatenate(
        (
            jnp.zeros(side_contribution_masks.size, dtype=jnp.int32),
            jnp.zeros(note_masks.size, dtype=jnp.int32),
            guarded_result_references.connections.predicate_set_count,
            jnp.broadcast_to(
                guarded_result_references.connections.predicate_set_count[:, None],
                result.play_connections.prerequisite_identity_masks.shape,
            ).reshape(-1),
            guarded_result_references.obligations.predicate_set_count,
            jnp.broadcast_to(
                guarded_result_references.obligations.predicate_set_count[:, None],
                result.obligations.candidate_identity_masks.shape,
            ).reshape(-1),
            jnp.zeros(
                classification.focused_meaning_mask.size,
                dtype=jnp.int32,
            ),
            jnp.zeros(
                classification.semantic_evidence_mask.size,
                dtype=jnp.int32,
            ),
            guarded_output_valid.reshape(-1).astype(jnp.int32),
        )
    )
    empty_output_predicate_sets = jnp.full(
        (side_contribution_masks.size + note_masks.size, MAX_HAND_SIZE),
        -1,
        dtype=jnp.int32,
    )
    guarded_output_predicate_sets = jnp.full(
        (guarded_output_valid.size, MAX_HAND_SIZE),
        -1,
        dtype=jnp.int32,
    ).at[:, 0].set(guarded_output_set_id.reshape(-1))
    output_predicate_set_id_opportunities = jnp.concatenate(
        (
            empty_output_predicate_sets,
            guarded_result_references.connections.predicate_set_ids,
            jnp.broadcast_to(
                guarded_result_references.connections.predicate_set_ids[
                    :, None, :
                ],
                result.play_connections.prerequisite_identity_masks.shape
                + (MAX_HAND_SIZE,),
            ).reshape(-1, MAX_HAND_SIZE),
            guarded_result_references.obligations.predicate_set_ids,
            jnp.broadcast_to(
                guarded_result_references.obligations.predicate_set_ids[
                    :, None, :
                ],
                result.obligations.candidate_identity_masks.shape
                + (MAX_HAND_SIZE,),
            ).reshape(-1, MAX_HAND_SIZE),
            jnp.full(
                (
                    classification.focused_meaning_mask.size
                    + classification.semantic_evidence_mask.size,
                    MAX_HAND_SIZE,
                ),
                -1,
                dtype=jnp.int32,
            ),
            guarded_output_predicate_sets,
        )
    )
    output_predicate_set_expected_opportunities = jnp.concatenate(
        (
            jnp.ones(empty_output_predicate_sets.shape, dtype=jnp.bool_),
            guarded_result_references.connections.predicate_set_expected,
            jnp.broadcast_to(
                guarded_result_references.connections.predicate_set_expected[
                    :, None, :
                ],
                result.play_connections.prerequisite_identity_masks.shape
                + (MAX_HAND_SIZE,),
            ).reshape(-1, MAX_HAND_SIZE),
            guarded_result_references.obligations.predicate_set_expected,
            jnp.broadcast_to(
                guarded_result_references.obligations.predicate_set_expected[
                    :, None, :
                ],
                result.obligations.candidate_identity_masks.shape
                + (MAX_HAND_SIZE,),
            ).reshape(-1, MAX_HAND_SIZE),
            jnp.ones(
                (
                    classification.focused_meaning_mask.size
                    + classification.semantic_evidence_mask.size
                    + guarded_output_valid.size,
                    MAX_HAND_SIZE,
                ),
                dtype=jnp.bool_,
            ),
        )
    )
    output_formula_id_opportunities = jnp.concatenate(
        (
            jnp.full(
                side_contribution_masks.size + note_masks.size,
                -1,
                dtype=jnp.int32,
            ),
            guarded_result_references.connections.formula_id,
            jnp.broadcast_to(
                guarded_result_references.connections.formula_id[:, None],
                result.play_connections.prerequisite_identity_masks.shape,
            ).reshape(-1),
            guarded_result_references.obligations.formula_id,
            jnp.broadcast_to(
                guarded_result_references.obligations.formula_id[:, None],
                result.obligations.candidate_identity_masks.shape,
            ).reshape(-1),
            jnp.full(
                (
                    classification.focused_meaning_mask.size
                    + classification.semantic_evidence_mask.size
                    + guarded_output_valid.size
                ),
                -1,
                dtype=jnp.int32,
            ),
        )
    )
    output_formula_expected_opportunities = jnp.concatenate(
        (
            jnp.ones(
                side_contribution_masks.size + note_masks.size,
                dtype=jnp.bool_,
            ),
            guarded_result_references.connections.formula_expected,
            jnp.broadcast_to(
                guarded_result_references.connections.formula_expected[:, None],
                result.play_connections.prerequisite_identity_masks.shape,
            ).reshape(-1),
            guarded_result_references.obligations.formula_expected,
            jnp.broadcast_to(
                guarded_result_references.obligations.formula_expected[:, None],
                result.obligations.candidate_identity_masks.shape,
            ).reshape(-1),
            jnp.ones(
                (
                    classification.focused_meaning_mask.size
                    + classification.semantic_evidence_mask.size
                    + guarded_output_valid.size
                ),
                dtype=jnp.bool_,
            ),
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
    packed_output_connection_ids = output_connection_opportunities[
        packed_output_ids
    ]
    packed_output_predicate_set_counts = output_predicate_set_count_opportunities[
        packed_output_ids
    ]
    packed_output_predicate_set_ids = output_predicate_set_id_opportunities[
        packed_output_ids
    ]
    packed_output_predicate_set_expected = (
        output_predicate_set_expected_opportunities[
        packed_output_ids
        ]
    )
    packed_output_formula_ids = output_formula_id_opportunities[packed_output_ids]
    packed_output_formula_expected = output_formula_expected_opportunities[
        packed_output_ids
    ]
    packed_output_kinds = output_kind_opportunities[packed_output_ids]
    packed_output_source_transitions = output_source_transition_opportunities[
        packed_output_ids
    ]
    current_package_payload = (
        (packed_output_source_transitions == request.target_boundary)
        & (
            (packed_output_kinds == int(OutputKind.PLAY_CONNECTION))
            | (packed_output_kinds == int(OutputKind.OBLIGATION))
        )
    )
    package_payload = current_package_payload | (
        packed_output_connection_ids >= 0
    )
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
            output_valid & ~package_payload,
            output_physical_card_opportunities[packed_output_ids],
            -1,
        ).astype(jnp.int32),
        connection_id=jnp.where(
            output_valid,
            packed_output_connection_ids,
            -1,
        ).astype(jnp.int32),
        physical_predicate_set_count=jnp.where(
            output_valid,
            packed_output_predicate_set_counts,
            0,
        ).astype(jnp.int32),
        physical_predicate_set_ids=jnp.where(
            output_valid[:, None],
            packed_output_predicate_set_ids,
            -1,
        ).astype(jnp.int32),
        physical_predicate_set_expected=jnp.where(
            output_valid[:, None],
            packed_output_predicate_set_expected,
            True,
        ),
        formula_id=jnp.where(
            output_valid,
            packed_output_formula_ids,
            -1,
        ).astype(jnp.int32),
        formula_expected=jnp.where(
            output_valid,
            packed_output_formula_expected,
            True,
        ),
        # Root-local hindsight domains are already the actor-relative result of
        # the canonical clue classifier. Their exact output is controlled only
        # by Stable Card identities; reattaching a counterfactual knowledge
        # Decision would let a meaning drift away from its connection package.
        identity_decision_id=jnp.where(
            output_valid
            & ~package_payload
            & ~(
                hindsight_target
                & (
                    output_source_transition_opportunities[packed_output_ids]
                    == request.target_boundary
                )
            )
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
    if materialize_diagnoses:
        exact_solver_arguments["physical_predicate_set_capacity"] = (
            current_physical_predicate_set_capacity
        )
    if catalogue_actions:
        exact_solver_arguments["legal_action_mask"] = request.legal_action_mask
    exact = exact_solver(exact_program, **exact_solver_arguments)
    # HSMResult retains every diagnosis-supported semantic row. Unanimous rows
    # are published separately through HSMConsensusProjection; classification
    # keeps its explicit universal-Follow/existential-Violation reducers.
    aggregate_output_active = exact.supported_output_active
    aggregate_output_identity_mask = exact.supported_output_identity_mask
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
            available=(
                classification.available
                | (request.target_boundary < request.evidence_boundary)
            ),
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
        focused_note_output = (
            signature_output_active
            & (exact_output_kind == int(OutputKind.FOCUSED_MEANING))
            & (outputs.physical_card_id >= 0)
        )
        focused_note_slot = note_slot_by_card[
            jnp.clip(outputs.physical_card_id, 0, MAX_CARDS - 1)
        ]
        focused_note_valid = focused_note_output & (
            focused_note_slot < MAX_HAND_SIZE
        )
        projected_focused_note_masks = (
            jnp.zeros_like(note_masks)
            .at[
                jnp.where(
                    focused_note_valid,
                    focused_meaning_note_field[
                        jnp.clip(
                            exact_output_auxiliary,
                            0,
                            NUM_FOCUSED_MEANINGS - 1,
                        )
                    ],
                    note_masks.shape[0],
                ),
                jnp.where(
                    focused_note_valid,
                    focused_note_slot,
                    note_masks.shape[1],
                ),
            ]
            .set(signature_output_identity_mask, mode="drop")
        )
        projected_note_masks |= projected_focused_note_masks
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
        semantic_evidence = semantic_evidence.at[
            :,
            int(EvidenceFlag.SAVE_PRINCIPLE_APPLIED),
        ].set(rule_follow_mask[int(Classifier.SAVE_PRINCIPLE)])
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
        & current_root_licenses_fit
        & predicate_formulas_within_capacity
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
        request.evidence_boundary,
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
    physical_guard_clauses = HSMExactPhysicalGuardClauses(
        count=exact.diagnoses.guard_clause_count,
        valid=clause_valid,
        identity_domain_mask=jnp.where(
            clause_valid[:, :, None],
            exact.diagnoses.guard_identity_domain,
            jnp.uint32(0),
        ),
    )
    diagnoses = HSMExactDiagnoses(
        count=exact.diagnoses.count,
        valid=diagnosis_valid,
        convention_applications=convention_applications,
        physical_guard_clauses=physical_guard_clauses,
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
    return HSMExactFullDiagnosticComputation(
        result=projected_result,
        diagnoses=diagnoses,
        consensus=consensus,
        capacity_exceeded=(
            exact.diagnoses.capacity_exceeded | application_capacity_exceeded
        ),
    )


def _append_valid_rows(prefix: Any, suffix: Any) -> Any:
    """Pack valid prefix rows before valid suffix rows without collisions."""

    prefix_count = jnp.sum(prefix.valid, dtype=jnp.int32)
    suffix_count = jnp.sum(suffix.valid, dtype=jnp.int32)
    row_axis = jnp.arange(prefix.valid.size, dtype=jnp.int32)
    prefix_rows = jnp.nonzero(
        prefix.valid,
        size=prefix.valid.size,
        fill_value=0,
    )[0]
    suffix_rows = jnp.nonzero(
        suffix.valid,
        size=suffix.valid.size,
        fill_value=0,
    )[0]
    prefix_row = prefix_rows[jnp.clip(row_axis, 0, prefix.valid.size - 1)]
    suffix_row = suffix_rows[
        jnp.clip(row_axis - prefix_count, 0, suffix.valid.size - 1)
    ]
    use_prefix = row_axis < prefix_count
    use_suffix = (row_axis >= prefix_count) & (
        row_axis < prefix_count + suffix_count
    )
    # A canonical carrier owns canonical padding on every invalid row. When
    # the prefix is full this row is never selected because the output is full.
    padding_row = jnp.argmax(~prefix.valid).astype(jnp.int32)

    def append_leaf(
        prefix_value: jnp.ndarray,
        suffix_value: jnp.ndarray,
    ) -> jnp.ndarray:
        trailing_singletons = (1,) * (prefix_value.ndim - 1)
        prefix_mask = use_prefix.reshape(
            (use_prefix.size,) + trailing_singletons
        )
        suffix_mask = use_suffix.reshape(
            (use_suffix.size,) + trailing_singletons
        )
        padding = jnp.broadcast_to(
            prefix_value[padding_row],
            prefix_value.shape,
        )
        return jnp.where(
            prefix_mask,
            prefix_value[prefix_row],
            jnp.where(suffix_mask, suffix_value[suffix_row], padding),
        )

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
    *,
    historical_semantic_tape: HistoricalSemanticTape | None = None,
) -> ProjectedBaseKnowledge:
    """Project one coordinate after applying shared Mistaken Actions.

    Args:
        projection: Privacy-safe replay view for the evaluation coordinate.
        request: Target/evidence boundaries and selected observer perspective.
        compilation: Transient program and observer-facing hand projection.
        disabled_source_transitions: Historical actions whose convention-derived
            semantics have been disabled by universal violation proofs.
        semantic_actor: Roster Player whose convention meaning is projected.
        historical_semantic_tape: Optional chronology compiled through the
            outer target boundary and reused by exact semantic roots.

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
    transition_capacity = max(compilation.roots.valid.shape[0] - 1, 1)
    historical_replay = (
        _project_historical_connections(
            archive,
            request,
            result,
            disabled_source_transitions,
            transition_capacity=transition_capacity,
        )
        if historical_semantic_tape is None
        else _project_historical_connections_at_boundary(
            historical_semantic_tape,
            request.target_boundary,
            result,
        )
    )
    historical_result = historical_replay.result
    historical_timeline = historical_replay.timeline
    historical_card_notes = _project_historical_card_notes(
        archive,
        request,
        historical_result.card_notes,
        disabled_source_transitions,
        semantic_actor,
        historical_replay,
    )
    historical_result = historical_result.replace(card_notes=historical_card_notes)
    result = result.replace(card_notes=historical_card_notes)
    result = lax.cond(
        jnp.any(legal_clue),
        lambda current: _project_candidate_clues(
            archive,
            request,
            current,
            historical_replay,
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
            historical_timeline,
        ),
        lambda current: current,
        result,
    )
    result = _apply_evidence_grounding(archive, request, result)
    return ProjectedBaseKnowledge(
        result=result,
        historical_replay=historical_replay,
    )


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
    result = _project_candidate_clues(
        archive,
        request,
        result,
        None,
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
        _empty_historical_semantic_timeline(archive),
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
        & summary.within_capacity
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
) -> tuple[MistakenActions, KnowledgeWorkCounts, jnp.ndarray]:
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
            jnp.ndarray,
        ],
    ) -> jnp.ndarray:
        iteration, _, changed, _, within_capacity = state
        return (
            (iteration < active_iteration_bound)
            & changed
            & within_capacity
        )

    def solve_pass(
        state: tuple[
            jnp.ndarray,
            MistakenActions,
            jnp.ndarray,
            KnowledgeWorkCounts,
            jnp.ndarray,
        ],
    ) -> tuple[
        jnp.ndarray,
        MistakenActions,
        jnp.ndarray,
        KnowledgeWorkCounts,
        jnp.ndarray,
    ]:
        iteration, mistaken, _, work, within_capacity = state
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
            within_capacity & summary.within_capacity,
        )

    _, resolved, _, work, within_capacity = lax.while_loop(
        continue_resolving,
        solve_pass,
        (
            jnp.asarray(0, dtype=jnp.int32),
            initial,
            (active_iteration_bound > 0) & historical_violation_possible,
            empty_knowledge_work_counts(),
            jnp.asarray(True, dtype=jnp.bool_),
        ),
    )
    return resolved, work, within_capacity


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
    current_license_capacity: int | None = None,
    current_physical_predicate_width: int | None = None,
    current_physical_predicate_set_capacity: int | None = None,
    selected_license_capacity: int | None = None,
    selected_physical_predicate_width: int | None = None,
) -> HSMExactFullDiagnosticComputation | HSMResult:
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
        current_license_capacity: Request-local current-root license rows
            retained by a full-diagnostic exact stage.
        current_physical_predicate_width: Physical predicate slots retained
            per current-root license.
        current_physical_predicate_set_capacity: Referenced physical-set rows
            retained by the full-diagnostic exact working set.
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
        historical_semantics_within_capacity = jnp.asarray(
            True,
            dtype=jnp.bool_,
        )
    else:
        (
            mistaken_actions,
            mistaken_work,
            historical_semantics_within_capacity,
        ) = _resolve_mistaken_actions(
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
        historical_replay = None
    else:
        base = _project_base_knowledge(
            projection,
            request,
            compilation,
            mistaken_actions.valid,
            semantic_actor,
        )
        result = base.result
        historical_replay = base.historical_replay
    result = result.replace(
        capacity_diagnostics=result.capacity_diagnostics.replace(
            within_proven_capacity=(
                result.capacity_diagnostics.within_proven_capacity
                & historical_semantics_within_capacity
            )
        )
    )
    aggregate = _aggregate_projected_action_semantics(
        multi_root,
        projection,
        request,
        result,
        historical_replay,
        materialize_diagnoses=materialize_diagnoses,
        catalogue_actions=catalogue_actions,
        disabled_source_transitions=mistaken_actions.valid,
        selected_action_id=selected_action_id,
        current_license_capacity=current_license_capacity,
        current_physical_predicate_width=current_physical_predicate_width,
        current_physical_predicate_set_capacity=(
            current_physical_predicate_set_capacity
        ),
        selected_license_capacity=selected_license_capacity,
        selected_physical_predicate_width=selected_physical_predicate_width,
        exact_solver=exact_solver,
        correctness_capacities=correctness_capacities,
    )
    if isinstance(aggregate, HSMExactFullDiagnosticComputation):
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


def _bounded_historical_multi_root_solver(
    solver: Callable[..., Any],
    *,
    num_players: int,
    hand_size: int,
) -> Callable[..., Any]:
    """Bind the one-action predicate domain shared by historical roots."""

    return partial(
        solver,
        license_row_capacity=root_action_license_count(
            num_players,
            hand_size,
        ),
        physical_predicate_width=hand_size,
        physical_predicate_set_capacity=(
            guarded_clue_physical_predicate_set_count(num_players)
        ),
    )


def project_compiled_full_diagnostic(
    projection: ObserverReplayProjection,
    request: HSMEvaluationRequest,
    compilation: ChronologicalKnowledgeCompilation,
    multi_root: CompiledMultiRootSemantics,
    manifest: CapacityManifest,
    *,
    current_license_capacity: int,
    current_physical_predicate_width: int,
    current_physical_predicate_set_capacity: int | None = None,
    exact_solver=solve_exact_program,
    multi_root_solver=solve_exact_multi_root,
) -> HSMExactFullDiagnosticComputation:
    """Project every correlated full-diagnostic row and universal consensus."""

    historical_multi_root_solver = _bounded_historical_multi_root_solver(
        multi_root_solver,
        num_players=manifest.topology.num_players,
        hand_size=manifest.topology.hand_size,
    )
    predicate_set_capacity = (
        multi_root.program.physical_predicate_sets.valid.size
        if current_physical_predicate_set_capacity is None
        else current_physical_predicate_set_capacity
    )
    computation = _project_compiled_knowledge(
        projection,
        request,
        compilation,
        multi_root,
        materialize_diagnoses=True,
        selected_action_id=None,
        exact_solver=exact_solver,
        multi_root_solver=historical_multi_root_solver,
        correctness_capacities=manifest.correctness,
        mistaken_iteration_bound=manifest.history.target_bound,
        current_license_capacity=current_license_capacity,
        current_physical_predicate_width=current_physical_predicate_width,
        current_physical_predicate_set_capacity=(
            predicate_set_capacity
        ),
    )
    assert isinstance(computation, HSMExactFullDiagnosticComputation)
    return computation


def project_boundary_zero_full_diagnostic(
    projection: ObserverReplayProjection,
    request: HSMEvaluationRequest,
    compilation: ChronologicalKnowledgeCompilation,
    multi_root: CompiledMultiRootSemantics,
    manifest: CapacityManifest,
    *,
    current_license_capacity: int,
    current_physical_predicate_width: int,
    current_physical_predicate_set_capacity: int | None = None,
    exact_solver=solve_exact_program,
) -> HSMExactFullDiagnosticComputation:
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

    predicate_set_capacity = (
        multi_root.program.physical_predicate_sets.valid.size
        if current_physical_predicate_set_capacity is None
        else current_physical_predicate_set_capacity
    )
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
        current_license_capacity=current_license_capacity,
        current_physical_predicate_width=current_physical_predicate_width,
        current_physical_predicate_set_capacity=(
            predicate_set_capacity
        ),
    )
    assert isinstance(computation, HSMExactFullDiagnosticComputation)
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

    selected_license_capacity = selected_action_license_count(
        manifest.topology.num_players,
        manifest.topology.hand_size,
    )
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

    selected_license_capacity = selected_action_license_count(
        manifest.topology.num_players,
        manifest.topology.hand_size,
    )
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
    historical_replay = _project_historical_connections(
        projection,
        request,
        empty_hsm_result(
            generation_id=projection.generation_id,
            request=request,
        ),
        result.mistaken_actions.valid,
        transition_capacity=max(compilation.roots.valid.shape[0] - 1, 1),
    )

    def annotate_player(coordinate):
        player, cards_valid, cards, masks = coordinate
        notes = seed_notes.replace(
            valid=cards_valid,
            stable_card_id=jnp.where(cards_valid, cards, jnp.int8(-1)),
            candidate_identity_mask=masks,
        )
        historical = historical_replay.result.replace(card_notes=notes)
        notes = _project_historical_card_notes(
            projection,
            request,
            historical.card_notes,
            result.mistaken_actions.valid,
            player,
            historical_replay,
        )
        historical = historical.replace(card_notes=notes)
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

    selected_license_capacity = selected_action_license_count(
        manifest.topology.num_players,
        manifest.topology.hand_size,
    )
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
