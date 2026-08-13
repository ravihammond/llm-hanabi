"""Own bounded compilation records for chronological exact knowledge."""

from __future__ import annotations

from typing import TYPE_CHECKING

import jax.numpy as jnp
from flax import struct
from jax import jit

from ..history.chronology import HistoricalSourceDependencies
from ..projections.semantic import HSMResult
from ..replay.limits import (
    MAX_ACTIONS,
    MAX_CARDS,
    MAX_HAND_SIZE,
    MAX_PLAYERS,
    NUM_IDENTITIES,
    STANDARD_IDENTITY_COPY_COUNTS,
)
from ..replay.projection import HSMEvaluationRequest, ObserverReplayProjection
from ..replay.state import ActionKind, CardZone
from .capacities import ProgramTable, license_contribution_count

if TYPE_CHECKING:
    from .capacities import RuntimeShape
    from ..rules.play_discard.current_actions import SelectedActionSemantics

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
from .state import SolverState

_FULL_IDENTITY_MASK = (1 << NUM_IDENTITIES) - 1
_RANK_ZERO_IDENTITY_MASK = sum(1 << identity for identity in range(0, 25, 5))
_FRAME_KIND_COUNT = len(KnowledgeFrameKind)
_COPY_COUNTS = jnp.asarray(STANDARD_IDENTITY_COPY_COUNTS, dtype=jnp.uint8)
_LICENSE_CONTRIBUTION_COUNT = license_contribution_count(MAX_HAND_SIZE)
_MAX_PLAY_PREREQUISITES = MAX_HAND_SIZE
_MAX_HISTORICAL_FOCUS_LANES = 5
_PHYSICAL_SEMANTIC_VARIANT_COUNT = MAX_PLAYERS + 1
from ..rules.relationships.projection import representative_identity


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
class SelectedKnowledgeProjection:
    """Width-one semantic state plus a retained current-action dependency.

    Attributes:
        semantics: Action-local facts required by the training hierarchy reducer.
        qualifying_clue_remains: Whether a non-Tempo focused clue still follows
            at this Replay Boundary and therefore vetoes an Early Game chop.
    """

    semantics: "SelectedActionSemantics"
    qualifying_clue_remains: jnp.ndarray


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
        historical_dependencies: Sole chronological Source relation used by
            every historical fixed-point pass.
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
    historical_dependencies: HistoricalSourceDependencies
    root_focused_meaning_action_id: jnp.ndarray
    root_focused_meaning_valid: jnp.ndarray
    root_focused_meaning_physical_card_id: jnp.ndarray
    root_focused_meaning_identity_mask: jnp.ndarray
    clue_physical_semantics: "CompiledCluePhysicalSemantics"
    physical_semantics_within_capacity: jnp.ndarray


@struct.dataclass
class CompiledCluePhysicalSemantics:
    """Packed predicate IDs and guarded clue-package metadata by root.

    Attributes:
        focus_identity_mask: Owned focus identity mask value; array axes, padding, and validity align with this record's documented fixed-shape contract.
        predicate_set_id: Owned predicate set id value; array axes, padding, and validity align with this record's documented fixed-shape contract.
        focus_card_id: Owned focus card id value; array axes, padding, and validity align with this record's documented fixed-shape contract.
        finesse_valid: Owned finesse valid value; array axes, padding, and validity align with this record's documented fixed-shape contract.
        finesse_owner: Owned finesse owner value; array axes, padding, and validity align with this record's documented fixed-shape contract.
        finesse_card_id: Owned finesse card id value; array axes, padding, and validity align with this record's documented fixed-shape contract.
        finesse_prerequisite_count: Owned finesse prerequisite count value; array axes, padding, and validity align with this record's documented fixed-shape contract.
        finesse_prerequisite_card_ids: Owned finesse prerequisite card ids value; array axes, padding, and validity align with this record's documented fixed-shape contract.
        finesse_prerequisite_identity_masks: Owned finesse prerequisite identity masks value; array axes, padding, and validity align with this record's documented fixed-shape contract.
        two_save_valid: Owned two save valid value; array axes, padding, and validity align with this record's documented fixed-shape contract.
        save_principle_valid: Owned save principle valid value; array axes, padding, and validity align with this record's documented fixed-shape contract.
    """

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


def build_clue_identity_mask(
    clue_value: jnp.ndarray, is_color: jnp.ndarray
) -> jnp.ndarray:
    """Return all Physical Card Identities named by one literal clue."""

    identities = jnp.arange(NUM_IDENTITIES, dtype=jnp.int8)
    attributes = jnp.where(is_color, identities // 5, identities % 5)
    matching_bits = jnp.left_shift(
        jnp.asarray(1, dtype=jnp.uint32), identities.astype(jnp.uint32)
    )
    return jnp.bitwise_or.reduce(
        jnp.where(attributes == clue_value, matching_bits, jnp.uint32(0))
    )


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
    literal_domains = archive.literal_identity_mask_before[
        selected_boundaries, selected_observers, selected_cards
    ]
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
    decision_capacity = shape.compiler.table_rows[ProgramTable.DECISIONS]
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
    boundary_axis = jnp.arange(root_count, dtype=jnp.int32)
    transition_axis = jnp.arange(max(root_count - 1, 0), dtype=jnp.int32)
    accepted_action_ids = archive.transition_action_id[: root_count - 1]
    accepted_action_ids = jnp.concatenate(
        (accepted_action_ids, jnp.asarray([-1], dtype=jnp.int8))
    )
    transition_is_clue = (
        archive.transition_action_kind[: root_count - 1] == int(ActionKind.REVEAL_COLOR)
    ) | (
        archive.transition_action_kind[: root_count - 1] == int(ActionKind.REVEAL_RANK)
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
    guard_capacity = shape.compiler.table_rows[ProgramTable.GUARDS]
    packed_root_actions = jnp.nonzero(
        root_action_valid.reshape(-1), size=guard_capacity, fill_value=0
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
        jnp.full((root_count, MAX_ACTIONS), -1, dtype=jnp.int32)
        .at[
            jnp.where(candidate_valid, candidate_boundaries, root_count),
            jnp.where(candidate_valid, candidate_actions, MAX_ACTIONS),
        ]
        .set(jnp.where(candidate_valid, candidate_axis, -1), mode="drop")
    )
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
        packed_boundary, candidate_recipient, candidate_slot
    ]
    candidate_opportunity_valid = (
        candidate_valid[candidate_index]
        & (candidate_slot < hand_size)
        & (candidate_card >= 0)
    )
    candidate_restriction_count = jnp.sum(candidate_opportunity_valid, dtype=jnp.int32)
    packed_candidates = jnp.nonzero(
        candidate_opportunity_valid, size=restriction_capacity, fill_value=0
    )[0]
    packed_candidate_index = candidate_index[packed_candidates]
    packed_candidate_boundary = packed_boundary[packed_candidates]
    packed_candidate_card = candidate_card[packed_candidates]
    packed_candidate_recipient = candidate_recipient[packed_candidates]
    packed_candidate_value = candidate_clue_value[packed_candidates]
    packed_candidate_is_color = color_action[packed_candidates]
    candidate_identity = representative_identity(archive, packed_candidate_card)
    candidate_attribute = jnp.where(
        packed_candidate_is_color, candidate_identity // 5, candidate_identity % 5
    )
    candidate_positive = jnp.where(
        packed_candidate_is_color,
        jnp.left_shift(jnp.uint32(31), (5 * packed_candidate_value).astype(jnp.uint32)),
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
    candidate_frame = knowledge_frame_id(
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
        clue_guard_id=clue_guard_id,
        license_start=jnp.zeros((root_count,), dtype=jnp.int32),
        license_count=jnp.zeros((root_count,), dtype=jnp.int32),
        hand_valid=jnp.zeros((root_count, MAX_HAND_SIZE), dtype=jnp.bool_),
        hand_card_ids=jnp.full((root_count, MAX_HAND_SIZE), -1, dtype=jnp.int8),
        candidate_identity_masks=jnp.zeros(
            (root_count, MAX_HAND_SIZE), dtype=jnp.uint32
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
