"""Current-action compiler with activation-normalized capacity evidence."""

from __future__ import annotations

from typing import NamedTuple

from obl.obl_train.conventions.h_group.rules.clues.action_plan import (
    _append_action_local_clue,
    _prepare_root_clue_context,
)
from obl.obl_train.conventions.h_group.rules.play_discard.plan import (
    append_play_discard_action_plan,
)


class CurrentActionResult(NamedTuple):
    """Finalized protected-compatible plan and active-writer fit."""

    finalized: object
    current_complete_fit: object


def compile_current_action_with_fit(
    boundary, compilation, request, prepared, action_id
):
    """Compile one current candidate and retain exact active-writer fit."""

    source_view = prepared.source_view
    clue = _prepare_root_clue_context(
        boundary,
        request,
        boundary.actor,
        action_id,
        source_view.chronology.already_gotten_before[request.target_boundary],
        source_view.chronology.effective_identity_mask_before[
            request.target_boundary
        ],
    )
    plan, clue_fit = _append_action_local_clue(
        boundary,
        request,
        prepared.history.plan,
        clue,
        source_view.target,
        prepared.history.source_by_transition,
    )
    plan, play_fit = append_play_discard_action_plan(
        plan,
        boundary,
        request,
        source_view.relationships,
        compilation.candidate_identity_masks,
        prepared.early_game,
        action_id=action_id,
    )
    shared_fit = source_view.relationships.within_capacity & play_fit
    finalized = prepared.history.replace(
        plan=plan,
        within_capacity=(
            prepared.history.within_capacity & shared_fit & clue_fit
        ),
    )
    return CurrentActionResult(
        finalized,
        shared_fit & (~clue.valid | clue_fit),
    )
