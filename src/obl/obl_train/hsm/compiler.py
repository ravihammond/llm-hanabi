"""Chronological observer-relative knowledge compilation for the HSM."""

from __future__ import annotations

from flax import struct
import jax.numpy as jnp
from jax import lax

from .archive import CardZone, HSMArchiveState
from .contract import (
    MAX_CARDS,
    MAX_HAND_SIZE,
    MAX_TRANSITIONS,
    NUM_IDENTITIES,
    STANDARD_IDENTITY_COPY_COUNTS,
    ActionKind,
    ExactStatus,
    HSMEvaluationRequest,
    HSMResult,
    empty_hsm_result,
)
from .manifests import ProgramTable, generate_shared_capacity_manifest
from .program import (
    CardinalityTable,
    DecisionKind,
    GuardedTemporalConstraintProgram,
    KnowledgeFrameTable,
    KnowledgeFrameKind,
    empty_constraint_program,
    validate_constraint_program,
)
from .solver import (
    initialize_solver_state,
    solve_knowledge_frame,
    solve_knowledge_queries,
    validate_query_dependencies,
)

_FULL_IDENTITY_MASK = (1 << NUM_IDENTITIES) - 1
_RANK_ZERO_IDENTITY_MASK = sum(1 << identity for identity in range(0, 25, 5))
_SHARED_MANIFEST = generate_shared_capacity_manifest()
_FRAME_KIND_COUNT = len(KnowledgeFrameKind)
_COPY_COUNTS = jnp.asarray(STANDARD_IDENTITY_COPY_COUNTS, dtype=jnp.uint8)


@struct.dataclass
class ChronologicalKnowledgeCompilation:
    """Transient guarded program and its current observer projection.

    Attributes:
        program: Fixed-shape guarded temporal constraints for the request.
        hand_valid: Valid slots in the selected observer's current hand.
        hand_card_ids: Stable Card IDs occupying those hand slots.
        candidate_identity_masks: Literal actor knowledge for those cards.
    """

    program: GuardedTemporalConstraintProgram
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
    archive: HSMArchiveState,
    evidence_boundary: jnp.ndarray,
    card_ids: jnp.ndarray,
) -> jnp.ndarray:
    """Accumulate evidence-bounded Grounded Repairs for Stable Cards."""

    applicable = archive.grounded_repair_valid[:, card_ids] & (
        jnp.arange(archive.grounded_repair_valid.shape[0], dtype=jnp.int16)[:, None]
        <= evidence_boundary
    )
    full = jnp.asarray(_FULL_IDENTITY_MASK, dtype=jnp.uint32)
    allowed = jnp.bitwise_and.reduce(
        jnp.where(
            applicable,
            archive.grounded_allowed_identity_mask[:, card_ids],
            full,
        ),
        axis=0,
    )
    excluded = jnp.bitwise_or.reduce(
        jnp.where(
            applicable,
            archive.grounded_excluded_identity_mask[:, card_ids],
            jnp.asarray(0, dtype=jnp.uint32),
        ),
        axis=0,
    )
    return allowed & ~excluded & full


def _compile_knowledge_frames(
    program: GuardedTemporalConstraintProgram,
    archive: HSMArchiveState,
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
    archive: HSMArchiveState,
    request: HSMEvaluationRequest,
) -> CardinalityTable:
    """Emit boundary-local standard-deck copy constraints."""

    capacity = _SHARED_MANIFEST.compiler.table_rows[ProgramTable.CARDINALITIES]
    axis = jnp.arange(capacity, dtype=jnp.int32)
    count = (request.target_boundary.astype(jnp.int32) + 1) * NUM_IDENTITIES
    valid = axis < count
    boundary = axis // NUM_IDENTITIES
    identity = axis % NUM_IDENTITIES
    card_count = jnp.sum(
        (archive.card_birth_boundary[None, :] >= 0)
        & (archive.card_birth_boundary[None, :] <= boundary[:, None]),
        axis=1,
        dtype=jnp.int32,
    )
    frame_id = _knowledge_frame_id(
        boundary,
        jnp.asarray(0, dtype=jnp.int32),
        archive.num_players,
        KnowledgeFrameKind.ONTIC,
    )
    member_ids = jnp.broadcast_to(
        jnp.arange(MAX_CARDS, dtype=jnp.int32),
        (capacity, MAX_CARDS),
    )
    member_ids = jnp.where(
        member_ids < card_count[:, None],
        member_ids,
        jnp.asarray(-1, dtype=jnp.int32),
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
    archive: HSMArchiveState,
    request: HSMEvaluationRequest,
) -> GuardedTemporalConstraintProgram:
    """Compile temporal Knowledge Frames and identity constraints."""

    program = empty_constraint_program(_SHARED_MANIFEST)
    frames = _compile_knowledge_frames(program, archive, request)
    frame_capacity = frames.valid.shape[0]

    restriction_capacity = _SHARED_MANIFEST.compiler.table_rows[
        ProgramTable.IDENTITY_RESTRICTIONS
    ]
    # Frame-major opportunities are compacted so unborn Stable Card IDs never
    # appear as valid program rows or reveal future card existence.
    opportunity_count = frame_capacity * MAX_CARDS
    opportunity_axis = jnp.arange(opportunity_count, dtype=jnp.int32)
    opportunity_frame = opportunity_axis // MAX_CARDS
    opportunity_card = opportunity_axis % MAX_CARDS
    opportunity_boundary = frames.boundary[opportunity_frame]
    born = archive.card_birth_boundary[opportunity_card]
    opportunity_valid = (
        frames.valid[opportunity_frame] & (born >= 0) & (born <= opportunity_boundary)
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
    physical_masks = jnp.left_shift(
        jnp.asarray(1, dtype=jnp.uint32),
        archive.card_identity[selected_cards].astype(jnp.uint32),
    )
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
    born_at_target = (archive.card_birth_boundary >= 0) & (
        archive.card_birth_boundary <= request.target_boundary
    )
    identity_decision_count = jnp.sum(born_at_target, dtype=jnp.int32)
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
    candidate_identity = archive.card_identity[packed_candidate_card]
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
    archive: HSMArchiveState,
    request: HSMEvaluationRequest,
) -> ChronologicalKnowledgeCompilation:
    """Compile the selected archive prefix into its observer-facing projection.

    This compiler milestone projects physical hand structure and literal clue
    knowledge. Convention interpretation and exact solving populate the
    remaining result axes in later phases.

    Args:
        archive: Fixed-shape chronological HSM Archive State.
        request: Target/evidence boundaries and selected observer perspective.

    Returns:
        The transient guarded program and current observer projection.
    """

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
        hand_valid=hand_valid,
        hand_card_ids=hand_card_ids,
        candidate_identity_masks=candidate_masks,
    )


def project_compiled_knowledge(
    archive: HSMArchiveState,
    request: HSMEvaluationRequest,
    compilation: ChronologicalKnowledgeCompilation,
) -> HSMResult:
    """Project compiled chronological knowledge into the public HSM Result.

    Args:
        archive: Fixed-shape chronological HSM Archive State.
        request: Target/evidence boundaries and selected observer perspective.
        compilation: Transient program and observer-facing hand projection.

    Returns:
        A fixed-shape HSM Result for the selected evaluation coordinate.
    """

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
    return result.replace(
        card_notes=card_notes,
        action_classification=classification,
        capacity_diagnostics=capacity,
    )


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
