"""Own bounded compilation records for chronological exact knowledge."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import jax.numpy as jnp
from flax import struct
from jax import jit

from ..replay.limits import (
    MAX_CARDS,
    MAX_HAND_SIZE,
    NUM_IDENTITIES,
    STANDARD_IDENTITY_COPY_COUNTS,
)
from ..replay.projection import HSMEvaluationRequest, ObserverReplayProjection
from .capacities import ProgramTable

if TYPE_CHECKING:
    from .capacities import RuntimeShape

from .executable import GuardedTemporalConstraintProgram
from .knowledge_schema import (
    CardinalityTable,
    KnowledgeFrameTable,
)
from .vocabulary import (
    DecisionKind,
    KnowledgeFrameKind,
)
from .program_initialization import empty_constraint_program

_FRAME_KIND_COUNT = len(KnowledgeFrameKind)
_COPY_COUNTS = jnp.asarray(STANDARD_IDENTITY_COPY_COUNTS, dtype=jnp.uint8)


@struct.dataclass
class CompiledSemanticRootIndex:
    """Coordinate-only index into one chronological guarded program.

    This structure owns no convention rules. It preserves the historical
    actor/action coordinate needed by the Mistaken fixed point. Behavioral
    owners attach their guards and Action Licenses directly to the executable
    program instead of adding rule-family schemas to this solver index.

    Attributes:
        valid: Replay Boundaries represented by the compilation.
        outer_observer: Unchanged possible-world observer for every root.
        root_boundary: Replay Boundary selected by each row.
        historical_actor: Acting Roster Player at each represented boundary.
        accepted_action_id: Accepted action for historical roots, otherwise -1.
        hand_valid: Valid historical-actor hand slots at each root.
        hand_card_ids: Stable Cards held by the historical actor at each root.
        candidate_identity_masks: Historical actor knowledge at each root.
    """

    valid: jnp.ndarray
    outer_observer: jnp.ndarray
    root_boundary: jnp.ndarray
    historical_actor: jnp.ndarray
    accepted_action_id: jnp.ndarray
    hand_valid: jnp.ndarray
    hand_card_ids: jnp.ndarray
    candidate_identity_masks: jnp.ndarray


def knowledge_frame_id(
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


def representative_identity(
    projection: ObserverReplayProjection,
    card_ids: jnp.ndarray,
) -> jnp.ndarray:
    """Return the lowest observer-possible identity as an indexing value."""

    safe_card_ids = jnp.clip(card_ids, 0, MAX_CARDS - 1)
    domains = projection.card_identity_mask[safe_card_ids]
    identity_axis = jnp.arange(NUM_IDENTITIES, dtype=jnp.uint32)
    identity_bits = jnp.left_shift(jnp.uint32(1), identity_axis)
    possible = (domains[..., None] & identity_bits) != 0
    return jnp.argmax(possible, axis=-1).astype(jnp.int16)


def _grounded_domains(
    archive: ObserverReplayProjection,
    evidence_boundary: jnp.ndarray,
    card_ids: jnp.ndarray,
) -> jnp.ndarray:
    """Return physical domains already pruned by Observer-Legal Evidence."""

    del evidence_boundary
    return archive.card_identity_mask[card_ids]


@jit
def apply_evidence_grounding(
    archive: ObserverReplayProjection,
    request: HSMEvaluationRequest,
    result: Any,
) -> Any:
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
        candidate_axis[None, :] == result.obligations.current_candidate_index[:, None]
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
    shape: RuntimeShape,
) -> KnowledgeFrameTable:
    """Enumerate every Knowledge Frame through the target boundary."""

    capacity = shape.compiler.table_rows[ProgramTable.KNOWLEDGE_FRAMES]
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
    shape: RuntimeShape,
) -> CardinalityTable:
    """Emit evidence-bounded standard-deck copy constraints."""

    capacity = shape.compiler.table_rows[ProgramTable.CARDINALITIES]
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
    frame_id = knowledge_frame_id(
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


def compile_guarded_program(
    archive: ObserverReplayProjection,
    request: HSMEvaluationRequest,
    shape: RuntimeShape,
) -> tuple[GuardedTemporalConstraintProgram, CompiledSemanticRootIndex]:
    """Compile temporal Knowledge Frames and identity constraints.

    Args:
        archive: Observer Replay Projection containing privacy-safe physical
            history through the evidence Replay Boundary.
        request: Target/evidence coordinates and current-root action contract.
        shape: Static capacities and history bounds selected for the request.

    Returns:
        The compiled constraint program and bounded semantic-root index.
    """
    program = empty_constraint_program(shape)
    root_count = shape.history.target_bound + 1
    frames = _compile_knowledge_frames(program, archive, request, shape)
    frame_work_count = frames.valid.shape[0]
    restriction_capacity = shape.compiler.table_rows[ProgramTable.IDENTITY_RESTRICTIONS]
    opportunity_count = frame_work_count * MAX_CARDS
    opportunity_axis = jnp.arange(opportunity_count, dtype=jnp.int32)
    opportunity_frame = opportunity_axis // MAX_CARDS
    opportunity_card = opportunity_axis % MAX_CARDS
    opportunity_boundary = frames.boundary[opportunity_frame]
    born = archive.card_birth_boundary[opportunity_card]
    physical_frame = frames.kind[opportunity_frame] == int(KnowledgeFrameKind.ONTIC)
    latest_relevant_boundary = jnp.where(
        physical_frame, request.evidence_boundary, opportunity_boundary
    )
    opportunity_valid = (
        frames.valid[opportunity_frame]
        & (born >= 0)
        & (born <= latest_relevant_boundary)
    )
    restriction_count = jnp.sum(opportunity_valid, dtype=jnp.int32)
    restriction_work_capacity = restriction_capacity
    selected = jnp.nonzero(
        opportunity_valid, size=restriction_work_capacity, fill_value=0
    )[0]
    selected_frames = opportunity_frame[selected]
    selected_cards = opportunity_card[selected]
    selected_boundaries = frames.boundary[selected_frames]
    selected_observers = frames.observer_player[selected_frames]
    selected_kinds = frames.kind[selected_frames]
    restriction_axis = jnp.arange(restriction_work_capacity, dtype=jnp.int32)
    restriction_valid = restriction_axis < restriction_count
    observer_domains = archive.observer_identity_mask_by_boundary[
        selected_boundaries,
        selected_observers,
        selected_cards,
    ]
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
    decision_capacity = shape.compiler.table_rows[ProgramTable.DECISIONS]
    decision_axis = jnp.arange(decision_capacity, dtype=jnp.int32)
    born_by_evidence = (archive.card_birth_boundary >= 0) & (
        archive.card_birth_boundary <= request.evidence_boundary
    )
    identity_decision_count = jnp.sum(born_by_evidence, dtype=jnp.int32)
    boundary_axis = jnp.arange(root_count, dtype=jnp.int32)
    accepted_action_ids = archive.transition_action_id[: root_count - 1]
    accepted_action_ids = jnp.concatenate(
        (accepted_action_ids, jnp.asarray([-1], dtype=jnp.int8))
    )
    decision_valid = decision_axis < identity_decision_count
    decision_cards = jnp.clip(decision_axis, 0, MAX_CARDS - 1)
    decision_domains = _grounded_domains(
        archive, request.evidence_boundary, decision_cards
    )
    decisions = program.decisions.replace(
        count=identity_decision_count,
        valid=decision_valid,
        kind=jnp.where(decision_valid, int(DecisionKind.IDENTITY), 0).astype(
            jnp.uint8
        ),
        domain_size=jnp.where(decision_valid, NUM_IDENTITIES, 0).astype(jnp.uint8),
        domain_mask=jnp.where(
            decision_valid,
            decision_domains,
            jnp.uint32(0),
        ),
    )
    cardinalities = _compile_copy_cardinalities(program, archive, request, shape)
    root_valid = boundary_axis <= request.target_boundary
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
        hand_valid=jnp.zeros((root_count, MAX_HAND_SIZE), dtype=jnp.bool_),
        hand_card_ids=jnp.full((root_count, MAX_HAND_SIZE), -1, dtype=jnp.int8),
        candidate_identity_masks=jnp.zeros(
            (root_count, MAX_HAND_SIZE), dtype=jnp.uint32
        ),
    )
    return (
        program.replace(
            decisions=decisions,
            knowledge_frames=frames,
            identity_restrictions=restrictions,
            cardinalities=cardinalities,
        ),
        root_index,
    )
