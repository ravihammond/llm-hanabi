# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Find actions that can block a Chop discard during Early Game.

Use the completed action classifications to find ordinary plays and clues that
qualify as alternatives to discarding Chop. Check Minimum Value for clues and
keep Save availability separate from the actions that can block the discard.
"""

from __future__ import annotations

from typing import NamedTuple, TYPE_CHECKING

import jax
import jax.numpy as jnp

from obl.obl_train.conventions.h_group import action_projection
from obl.obl_train.conventions.h_group import clue_analysis
from obl.obl_train.conventions.h_group import good_touch_semantics
from obl.obl_train.conventions.h_group import hsm_types
from obl.obl_train.conventions.h_group import play_semantics
from obl.obl_train.conventions.h_group import rule_hierarchy

if TYPE_CHECKING:
    from obl.obl_train.conventions.h_group import semantic_model


class AlternativeMetrics(NamedTuple):
    """Record which alternative actions are available during Early Game.

    Keep one flag per game for an ordinary action that can block a Chop discard.
    Keep a separate flag for an available Save clue so it can be reported
    without blocking the discard.

    Attributes:
        qualifying_alternative: Whether a following ordinary action can block an
            Early Game chop.
        save_available: Whether an available following clue satisfies Save
            Principle.
    """

    qualifying_alternative: jax.Array
    save_available: jax.Array


def empty_alternative_metrics(batch_size: int) -> AlternativeMetrics:
    """Create empty Early Game alternative flags.

    Create a false flag for each game and use it for both alternative and Save
    availability. Return these empty results when the caller does not need to
    look for another action.

    Args:
        batch_size: Number of independent games.

    Returns:
        False availability flags for every game.
    """
    empty = jnp.zeros((batch_size,), dtype=jnp.bool_)
    return AlternativeMetrics(empty, empty)


def minimum_clue_value(
    pre: hsm_types.PreAction, analysis: clue_analysis.ClueAnalysis
) -> jax.Array:
    """Check whether a clue gets a new useful card or Finesse step.

    Find newly touched recipient cards that can be useful and are not known
    Trash. Also look for a Finesse step in the clue's valid connection plans.
    Mark a valid clue as meeting Minimum Value when either check succeeds.

    Args:
        pre: Flattened safe action inputs, one row per action interpretation.
        analysis: Canonical clue analysis before final promise conditioning.

    Returns:
        Boolean [rows] Minimum Value facts. A clue qualifies through a newly
        touched useful non-Trash recipient card or an active Finesse
        prerequisite; the result does not independently classify Follow.
    """
    geometry = good_touch_semantics.selected_clue_geometry(pre.view, pre)
    good_touch = analysis.good_touch
    newly_useful = (
        geometry.newly_touched
        & (good_touch.useful_identity_masks[:, 1] != 0)
        & ~good_touch.known_trash_by_card
    )
    plan = analysis.connection_plan
    positions = jnp.arange(plan.prerequisite_kinds.shape[-1])
    remaining = positions < plan.prerequisite_count[..., None]
    finesse = (
        plan.valid[..., None]
        & remaining
        & (plan.prerequisite_kinds == int(hsm_types.RouteKind.FINESSE))
    )
    return geometry.valid & (
        jnp.any(newly_useful, axis=-1) | jnp.any(finesse, axis=(1, 2))
    )


def summarize_alternatives(
    work: semantic_model.ClassificationWork,
) -> AlternativeMetrics:
    """Find following actions that can block an Early Game discard.

    Read the action classifications and combine the actor's surviving
    interpretations. Keep ordinary plays without Prompt or Finesse responses,
    and non-Save clues that meet Minimum Value. Report whether any of those
    actions follows, and report following Save clues separately.

    Args:
        work: Canonical catalogue classifications before applying the Early Game
            gate.

    Returns:
        AlternativeMetrics with [games] Boolean fields. Qualifying alternatives
        are ordinary plays without Prompt/Finesse response obligations, or
        non-Save clues meeting Minimum Value. Following Save clues are reported
        separately and cannot block the discard.
    """
    variant = work.variants
    active = rule_hierarchy.actor_variant_mask(variant.pre, work.shape)
    kinds = variant.pre.action_kind.reshape(work.shape)[..., 0]
    response_play = jnp.any(
        active & variant.response_play.reshape(work.shape), axis=-1
    )
    save = rule_hierarchy.all_actor_variants(
        variant.rule_follows[:, int(rule_hierarchy.RuleKind.SAVE_PRINCIPLE)],
        variant.pre,
        work.shape,
    )
    play = kinds == int(hsm_types.ActionKind.PLAY)
    clue = kinds >= int(hsm_types.ActionKind.REVEAL_COLOR)
    # An overlapping ordinary meaning cannot bypass the excluded action kind.
    eligible = (play & ~response_play) | (clue & work.minimum_value & ~save)
    follows = work.result.follows
    return AlternativeMetrics(
        jnp.any(follows & eligible, axis=-1),
        jnp.any(follows & clue & save, axis=-1),
    )


def finesse_available(views: hsm_types.SafeProjection) -> jax.Array:
    """Check whether the actor has a Finesse response to play.

    Put the current interpretations into rows and check their play-response
    priorities. Keep the actor's active interpretations and report whether any
    has a Finesse that is not overridden by a Prompt.

    Args:
        views: Native boundary views indexed by game and observer variant.

    Returns:
        Boolean [games] flags for an active actor interpretation with an
        actionable Finesse and no overriding Prompt in that interpretation.
    """
    boundary = action_projection.flatten_boundary_views(views)
    response = play_semantics.response_priority(
        boundary, views.subject_player.reshape(-1)
    )
    active = views.variant_active & (
        views.outer_observer == views.subject_player
    )
    return jnp.any(active & response.finesse.reshape(active.shape), axis=-1)
