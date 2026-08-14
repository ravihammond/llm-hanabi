"""Own the guarded Counterfactual Post-Clue branch."""

from __future__ import annotations

import jax.numpy as jnp

from ...replay.limits import MAX_HAND_SIZE, MAX_TRANSITIONS, NUM_IDENTITIES
from ...replay.projection import HSMEvaluationRequest
from ...solver.executable import GuardedTemporalConstraintProgram
from ...solver.knowledge_plan import knowledge_frame_id
from ...solver.vocabulary import DecisionKind, KnowledgeFrameKind
from .context import ActionLocalClueContext

_FULL_IDENTITY_MASK = (1 << NUM_IDENTITIES) - 1


def append_clue_branch(
    program: GuardedTemporalConstraintProgram,
    *,
    request: HSMEvaluationRequest,
    num_players: jnp.ndarray,
    clue: ActionLocalClueContext,
    source_by_transition: jnp.ndarray,
) -> tuple[GuardedTemporalConstraintProgram, jnp.ndarray, jnp.ndarray]:
    """Append one clue Guard and its literal post-clue identity restrictions."""

    safe_transition = jnp.clip(request.target_boundary, 0, MAX_TRANSITIONS - 1)
    source_id = jnp.where(
        request.target_boundary < request.evidence_boundary,
        source_by_transition[safe_transition],
        -1,
    )
    decision_id = program.decisions.count.astype(jnp.int32)
    guard_id = program.guards.count.astype(jnp.int32)
    restriction_start = program.identity_restrictions.count.astype(jnp.int32)
    restriction_valid = clue.valid & clue.hand_valid
    restriction_count = jnp.sum(restriction_valid, dtype=jnp.int32)
    within_capacity = (
        clue.valid
        & (decision_id + 1 <= program.decisions.valid.size)
        & (guard_id + 1 <= program.guards.valid.size)
        & (
            restriction_start + restriction_count
            <= program.identity_restrictions.valid.size
        )
    )
    decision_target = jnp.where(
        within_capacity, decision_id, program.decisions.valid.size
    )
    guard_target = jnp.where(within_capacity, guard_id, program.guards.valid.size)
    decisions = program.decisions.replace(
        count=jnp.where(within_capacity, decision_id + 1, decision_id),
        valid=program.decisions.valid.at[decision_target].set(
            within_capacity, mode="drop"
        ),
        kind=program.decisions.kind.at[decision_target].set(
            jnp.where(within_capacity, int(DecisionKind.BRANCH), 0).astype(jnp.uint8),
            mode="drop",
        ),
        domain_size=program.decisions.domain_size.at[decision_target].set(
            jnp.where(within_capacity, 2, 0).astype(jnp.uint8), mode="drop"
        ),
        domain_mask=program.decisions.domain_mask.at[decision_target].set(
            jnp.where(within_capacity, jnp.uint32(3), jnp.uint32(0)), mode="drop"
        ),
        source_id=program.decisions.source_id.at[decision_target].set(
            jnp.where(within_capacity, source_id, -1), mode="drop"
        ),
    )
    guards = program.guards.replace(
        count=jnp.where(within_capacity, guard_id + 1, guard_id),
        valid=program.guards.valid.at[guard_target].set(within_capacity, mode="drop"),
        decision_id=program.guards.decision_id.at[guard_target].set(
            jnp.where(within_capacity, decision_id, -1), mode="drop"
        ),
        allowed_value_mask=program.guards.allowed_value_mask.at[guard_target].set(
            jnp.where(within_capacity, jnp.uint32(2), jnp.uint32(0)), mode="drop"
        ),
        source_id=program.guards.source_id.at[guard_target].set(
            jnp.where(within_capacity, source_id, -1), mode="drop"
        ),
    )

    slot_axis = jnp.arange(MAX_HAND_SIZE, dtype=jnp.int32)
    packed_slots = jnp.nonzero(
        restriction_valid,
        size=MAX_HAND_SIZE,
        fill_value=0,
    )[0]
    write = within_capacity & (slot_axis < restriction_count)
    destination = restriction_start + slot_axis
    target = jnp.where(write, destination, program.identity_restrictions.valid.size)
    selected_touched = clue.touched[packed_slots]
    allowed_identity_mask = jnp.where(
        selected_touched,
        clue.clue_identity_mask,
        jnp.bitwise_xor(clue.clue_identity_mask, jnp.uint32(_FULL_IDENTITY_MASK)),
    )
    frame_id = knowledge_frame_id(
        request.target_boundary,
        clue.recipient,
        num_players,
        KnowledgeFrameKind.COUNTERFACTUAL_POST_CLUE,
    )
    restrictions = program.identity_restrictions.replace(
        count=jnp.where(
            within_capacity,
            restriction_start + restriction_count,
            restriction_start,
        ),
        valid=program.identity_restrictions.valid.at[target].set(write, mode="drop"),
        frame_id=program.identity_restrictions.frame_id.at[target].set(
            jnp.where(write, frame_id, -1), mode="drop"
        ),
        card_id=program.identity_restrictions.card_id.at[target].set(
            jnp.where(write, clue.hand_card_ids[packed_slots], -1), mode="drop"
        ),
        guard_id=program.identity_restrictions.guard_id.at[target].set(
            jnp.where(write, guard_id, -1), mode="drop"
        ),
        evidence_id=program.identity_restrictions.evidence_id.at[target].set(
            -1, mode="drop"
        ),
        source_id=program.identity_restrictions.source_id.at[target].set(
            jnp.where(write, source_id, -1), mode="drop"
        ),
        allowed_identity_mask=(
            program.identity_restrictions.allowed_identity_mask.at[target].set(
                jnp.where(write, allowed_identity_mask, jnp.uint32(0)), mode="drop"
            )
        ),
    )
    return (
        program.replace(
            decisions=decisions,
            guards=guards,
            identity_restrictions=restrictions,
        ),
        jnp.where(within_capacity, guard_id, -1),
        within_capacity,
    )
