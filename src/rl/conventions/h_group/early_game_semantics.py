# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Find actions that can block a Chop discard during Early Game.

Use final Follow classifications and Minimum Value to find alternatives to
discarding Chop. Availability is independent of the current game phase.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp

from rl.conventions.h_group import clue_analysis
from rl.conventions.h_group import good_touch_semantics
from rl.conventions.h_group import hsm_types
from rl.conventions.h_group import mask_reductions

if TYPE_CHECKING:
    from rl.conventions.h_group import semantic_model


def minimum_clue_value(
    pre: hsm_types.PreAction, analysis: clue_analysis.ClueAnalysis,
    projection: hsm_types.CluePromiseProjection,
) -> jax.Array:
    """Check whether a clue gets a new useful card or Finesse step.

    Find newly touched recipient cards that can be useful and are not known
    Trash. Also look for a Finesse step compatible with the giver's focus
    knowledge. Mark a valid clue as meeting Minimum Value when either succeeds.

    Args:
        pre: Flattened safe action inputs, one row per action interpretation.
        analysis: Canonical clue analysis after final promise conditioning.
        projection: The same validated interpretation groups used for advancement.

    Returns:
        Boolean [rows] Minimum Value facts. A clue qualifies through a newly
        touched useful non-Trash recipient card or an active Finesse
        prerequisite; the result does not independently classify Follow.
    """

    # Find newly touched recipient cards that can be useful and are not known Trash.
    geometry = good_touch_semantics.selected_clue_geometry(pre.view, pre)
    good_touch = analysis.good_touch
    useful = good_touch.useful_identity_masks[:, 1]
    # Completion's side consequences come from the accepted group, just as they
    # do for storage. Ordinary clues retain their independent value diagnostic.
    validated = mask_reductions.union(jnp.where(
        projection.valid[..., None], projection.touch_identity_masks, 0
    ), axis=1)
    useful = jnp.where(analysis.completion_focus_mask[:, None] != 0,
                       useful & validated, useful)
    newly_useful = (
        geometry.newly_touched
        & (useful != 0)
        & ~good_touch.known_trash_by_card
    )
    plan = analysis.connection_plan
    positions = jnp.arange(plan.prerequisite_kinds.shape[-1])
    remaining = positions < plan.prerequisite_count[..., None]
    # A recipient's hypothetical connection adds no new card when the giver
    # can already see that its focus identity is impossible.
    compatible = (
        plan.identity_mask & pre.focus_visible_identity_mask[:, None]
    ) != 0
    finesse = (
        (plan.valid & compatible)[..., None]
        & remaining
        & (plan.prerequisite_kinds == int(hsm_types.RouteKind.FINESSE))
    )
    return geometry.valid & (
        jnp.any(newly_useful, axis=-1) | jnp.any(finesse, axis=(1, 2))
    )


def actions_available(
    work: semantic_model.ClassificationWork,
) -> jax.Array:
    """Find following actions that can block an Early Game discard.

    Count all following plays and following clues meeting Minimum Value. The
    shared classifier has already resolved the actor's surviving interpretations.
    The opening gate changes only discards, so play and clue masks are final.

    Args:
        work: Canonical catalogue classifications before applying the Early Game
            gate.

    Returns:
        Boolean [games] indicating an available qualifying action.
    """

    # Count all following plays and following clues meeting Minimum Value.
    variant = work.variants
    kinds = variant.pre.action_kind.reshape(work.shape)[..., 0]
    play = kinds == int(hsm_types.ActionKind.PLAY)
    clue = kinds >= int(hsm_types.ActionKind.REVEAL_COLOR)
    eligible = play | (clue & work.minimum_value)
    return jnp.any(work.result.follows & eligible, axis=-1)
