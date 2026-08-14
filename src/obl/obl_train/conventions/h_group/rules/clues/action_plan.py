"""Compile one clue meaning directly into the canonical executable plan."""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jax import lax

from ...replay.limits import MAX_HAND_SIZE
from ...replay.preparation import PreparedReplayBoundary
from ...replay.projection import HSMEvaluationRequest
from ...solver.executable import GuardedTemporalConstraintProgram
from ..relationships.schema import HistoricalSemanticReplay
from .branch import append_clue_branch
from .context import ActionLocalClueContext, prepare_clue_context
from .direct_play import direct_play_meaning
from .focused_saves import clue_identity_bits
from .good_touch import append_good_touch, known_trash_slots
from .licenses import append_focused_clue_licenses
from .mcvp import append_mcvp
from .outputs import append_direct_clue_outputs
from .physical import compile_clue_physical_semantics
from ..relationships.emission import append_clue_relationship_rows
from ..relationships.ownership import project_clue_play_connections
from .save_principle import append_save_principle
from .tempo import append_tempo


def _prepare_root_clue_contexts(
    boundary: PreparedReplayBoundary,
    request: HSMEvaluationRequest,
    acting_player: jnp.ndarray,
    historical_replay: HistoricalSemanticReplay,
    historical_clue_contexts: ActionLocalClueContext,
) -> ActionLocalClueContext:
    """Prepare every authority-legal clue context once for one semantic root."""

    archive = boundary.replay
    action_axis = jnp.arange(request.legal_action_mask.size, dtype=jnp.int32)

    def reuse_historical(_: None) -> ActionLocalClueContext:
        """Broadcast the context already prepared by chronological history."""

        context = jax.tree.map(
            lambda value: value[request.target_boundary],
            historical_clue_contexts,
        )
        contexts = jax.tree.map(
            lambda value: jnp.broadcast_to(
                value,
                (request.legal_action_mask.size,) + value.shape,
            ),
            context,
        )
        return contexts.replace(
            valid=(
                context.valid
                & request.legal_action_mask
                & (action_axis == context.action_id)
            )
        )

    def prepare_current(_: None) -> ActionLocalClueContext:
        """Prepare every authority-legal current clue exactly once."""

        already_gotten_by_card = historical_replay.timeline.already_gotten_before[
            request.target_boundary
        ]
        effective_identity_domains = (
            historical_replay.timeline.effective_identity_mask_before[
                request.target_boundary
            ]
        )
        clue_start = 2 * archive.hand_size.astype(jnp.int32)
        clue_valid = (
            request.legal_action_mask
            & (action_axis >= clue_start)
            & (action_axis < request.noop_action_id)
            & ~archive.terminal[request.target_boundary]
        )
        return jax.vmap(
            lambda action_id, active: prepare_clue_context(
                boundary,
                target_boundary=request.target_boundary,
                noop_action_id=request.noop_action_id,
                source_boundary=request.target_boundary,
                action_id=action_id,
                giver=acting_player,
                active=active,
                already_gotten_by_card=already_gotten_by_card,
                effective_identity_domains=effective_identity_domains,
            )
        )(action_axis, clue_valid)

    return lax.cond(
        request.target_boundary < request.evidence_boundary,
        reuse_historical,
        prepare_current,
        operand=None,
    )


def _append_action_local_clue(
    boundary: PreparedReplayBoundary,
    request: HSMEvaluationRequest,
    program: GuardedTemporalConstraintProgram,
    clue: ActionLocalClueContext,
    historical_replay: HistoricalSemanticReplay,
    source_by_transition: jnp.ndarray,
) -> tuple[GuardedTemporalConstraintProgram, jnp.ndarray]:
    """Calculate one clue meaning and append every owned canonical relation."""

    archive = boundary.replay
    transition = request.target_boundary.astype(jnp.int32)
    identity_bits = clue.identity_bits
    connection_projection, blocked_finesse_owner = project_clue_play_connections(
        boundary,
        request,
        historical_replay,
        clue,
    )
    connection_supported = (
        connection_projection.prompt_connection
        | connection_projection.finesse_connection
    )
    direct_play = direct_play_meaning(
        ready=clue.identity_ready,
        waiting=connection_projection.waiting_play,
        connection_supported=connection_supported,
    )

    trash_identity_mask = jnp.bitwise_or.reduce(
        jnp.where(
            boundary.actors.trash_identity_membership[transition],
            identity_bits,
            jnp.uint32(0),
        )
    )
    known_trash = known_trash_slots(
        clue.hand_card_ids,
        archive.literal_identity_mask_before[transition, clue.recipient],
        trash_identity_mask,
    )
    clue_identity_lanes = clue_identity_bits(clue.clue_value, clue.clue_is_color)
    (
        physical_predicate_sets,
        physical_predicate_set_ids,
        finesse_valid,
        guarded_two_save_valid,
        physical_within_capacity,
    ) = compile_clue_physical_semantics(
        table=program.physical_predicate_sets,
        active=clue.valid,
        focus_card_id=clue.focus_card_id,
        focus_identity_domain=clue.outer_focus_post_clue_identity_domain,
        clue_identity_bits=clue_identity_lanes,
        giver=clue.giver,
        recipient=clue.recipient,
        num_players=archive.num_players,
        connection_projection=connection_projection,
        blocked_finesse_owner=blocked_finesse_owner,
        outer_identity_domains=clue.outer_post_clue_identity_domains,
        giver_visible_card_ids=clue.giver_visible_card_ids,
        giver_visible_is_chop=clue.giver_visible_is_chop,
        two_save_structural=clue.identity_two_save_structural,
    )
    program = program.replace(physical_predicate_sets=physical_predicate_sets)

    guarded_two_save_mask = jnp.bitwise_or.reduce(
        jnp.where(
            guarded_two_save_valid,
            clue_identity_lanes,
            jnp.uint32(0),
        )
    )
    conditional_two_save = guarded_two_save_mask & identity_bits != 0
    ordinary_two_save = clue.identity_two_save & ~conditional_two_save
    peer_meaning = (
        direct_play.play
        | clue.identity_five_save
        | ordinary_two_save
        | clue.identity_critical_save
    )
    focus_identity = jnp.argmax(
        (clue.outer_focus_post_clue_identity_domain & identity_bits) != 0
    ).astype(jnp.int32)
    focus_connection = jax.tree.map(
        lambda value: value[focus_identity], connection_projection
    )
    selected_peer_meaning = peer_meaning[focus_identity]
    selected_play = direct_play.play[focus_identity]
    selected_connection = (
        focus_connection.prompt_connection | focus_connection.finesse_connection
    )

    program, focused_fit = append_focused_clue_licenses(
        program,
        request=request,
        clue=clue,
        peer_meaning_by_identity=peer_meaning,
        physical_predicate_set_ids=physical_predicate_set_ids,
    )
    program, good_touch_fit, hand_good_touch_masks, hand_bad_touch_masks = (
        append_good_touch(
            program,
            boundary=boundary,
            request=request,
            clue=clue,
            source_by_transition=source_by_transition,
            trash_identity_mask=trash_identity_mask,
            known_trash=known_trash,
            clue_identity_masks=clue_identity_lanes,
        )
    )
    safe_focus_slot = jnp.clip(clue.focus_slot, 0, MAX_HAND_SIZE - 1)
    program, save_fit = append_save_principle(
        program,
        request=request,
        clue=clue,
        source_by_transition=source_by_transition,
        peer_meaning_by_identity=peer_meaning,
        focus_bad_touch_domain=hand_bad_touch_masks[safe_focus_slot],
        known_trash=known_trash,
        physical_predicate_set_ids=physical_predicate_set_ids,
        physical_focus_identity_masks=clue_identity_lanes,
        focus_identity=focus_identity,
    )
    program, tempo, tempo_fit = append_tempo(
        program,
        request=request,
        clue=clue,
        source_by_transition=source_by_transition,
        selected_play=selected_play,
        selected_connection=selected_connection,
    )
    program, mcvp_fit = append_mcvp(
        program,
        request=request,
        clue=clue,
        known_trash=known_trash,
        hand_good_touch_masks=hand_good_touch_masks,
        hand_bad_touch_masks=hand_bad_touch_masks,
        selected_peer_meaning=selected_peer_meaning,
        selected_connection=selected_connection,
        tempo=tempo,
    )
    program, guard_id, branch_fit = append_clue_branch(
        program,
        request=request,
        num_players=archive.num_players,
        clue=clue,
        source_by_transition=source_by_transition,
    )
    program, relationships_fit = append_clue_relationship_rows(
        program,
        request=request,
        acting_player=clue.giver,
        outer_observer=archive.perspective_player,
        guard_id=guard_id,
        clue=clue,
        focused_play=selected_play,
        connection_projection=connection_projection,
        physical_predicate_set_ids=physical_predicate_set_ids,
        source_by_transition=source_by_transition,
    )
    program, outputs_fit = append_direct_clue_outputs(
        program,
        request=request,
        clue=clue,
        source_by_transition=source_by_transition,
        direct_play=direct_play,
        ordinary_two_save=ordinary_two_save,
        focus_identity=focus_identity,
        focus_connection=focus_connection,
        physical_predicate_set_ids=physical_predicate_set_ids,
        physical_focus_identity_masks=clue_identity_lanes,
        finesse_valid=finesse_valid,
        guarded_two_save_valid=guarded_two_save_valid,
    )
    return (
        program,
        physical_within_capacity
        & focused_fit
        & good_touch_fit
        & save_fit
        & tempo_fit
        & mcvp_fit
        & branch_fit
        & relationships_fit
        & outputs_fit,
    )


def compile_clue_action_plan(
    boundary: PreparedReplayBoundary,
    request: HSMEvaluationRequest,
    program: GuardedTemporalConstraintProgram,
    acting_player: jnp.ndarray,
    historical_replay: HistoricalSemanticReplay,
    historical_clue_contexts: ActionLocalClueContext,
    source_by_transition: jnp.ndarray,
    *,
    retained_action_id: jnp.ndarray | None = None,
) -> tuple[GuardedTemporalConstraintProgram, jnp.ndarray]:
    """Interpret current or historical clues and emit their canonical rows."""

    contexts = _prepare_root_clue_contexts(
        boundary,
        request,
        acting_player,
        historical_replay,
        historical_clue_contexts,
    )
    action_axis = jnp.arange(request.legal_action_mask.size, dtype=jnp.int32)
    retained = (
        contexts.valid
        if retained_action_id is None
        else contexts.valid & (action_axis == retained_action_id)
    )

    def emit_action(carry, action_id):
        """Append one valid clue action to the growing canonical Program."""

        current_program, all_within_capacity = carry

        def emit_valid(_: None):
            clue = jax.tree.map(lambda value: value[action_id], contexts)
            emitted_program, within_capacity = _append_action_local_clue(
                boundary,
                request,
                current_program,
                clue,
                historical_replay,
                source_by_transition,
            )
            return emitted_program, all_within_capacity & within_capacity

        return (
            lax.cond(
                retained[action_id],
                emit_valid,
                lambda _: (current_program, all_within_capacity),
                operand=None,
            ),
            None,
        )

    (program, within_capacity), _ = lax.scan(
        emit_action,
        (program, jnp.asarray(True, dtype=jnp.bool_)),
        action_axis,
    )
    return program, within_capacity
