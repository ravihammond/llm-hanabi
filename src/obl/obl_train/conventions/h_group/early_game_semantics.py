"""Early Game alternatives projected from canonical action classifications."""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple

import jax
import jax.numpy as jnp

from .action_projection import _flatten_boundary_views
from .clue_analysis import ClueAnalysis
from .good_touch_semantics import selected_clue_geometry
from .hierarchy import RuleKind, actor_variant_mask, all_actor_variants
from .play_semantics import response_priority
from .types import ActionKind, RouteKind, _PreAction, _SafeProjection

if TYPE_CHECKING:
    from .machine import _ClassificationWork


class AlternativeMetrics(NamedTuple):
    """Following ordinary alternatives and informational Save availability."""

    qualifying_alternative: jax.Array
    save_available: jax.Array


def empty_alternative_metrics(batch_size: int) -> AlternativeMetrics:
    """Return neutral metrics when no alternative inspection is required.

    Args:
        batch_size: Number of independent games.

    Returns:
        False availability flags for every game.
    """

    empty = jnp.zeros((batch_size,), dtype=jnp.bool_)
    return AlternativeMetrics(empty, empty)


def minimum_clue_value(pre: _PreAction, analysis: ClueAnalysis) -> jax.Array:
    """Project independent clue value before final promise conditioning.

    Args:
        pre: Flattened safe action inputs.
        analysis: Canonical clue analysis before promise conditioning.

    Returns:
        Minimum Value evidence for each action and observer variant.
    """

    geometry = selected_clue_geometry(pre.view, pre)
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
        & (plan.prerequisite_kinds == int(RouteKind.FINESSE))
    )
    return geometry.valid & (
        jnp.any(newly_useful, axis=-1) | jnp.any(finesse, axis=(1, 2))
    )


def summarize_alternatives(work: _ClassificationWork) -> AlternativeMetrics:
    """Filter whole following candidates before searching for an alternative.

    Args:
        work: Canonical classifications before applying the Early Game gate.

    Returns:
        Per-game ordinary-alternative and established Save availability.
    """

    variant = work.variants
    active = actor_variant_mask(variant.pre, work.shape)
    kinds = variant.pre.action_kind.reshape(work.shape)[..., 0]
    response_play = jnp.any(active & variant.response_play.reshape(work.shape), axis=-1)
    save = all_actor_variants(
        variant.rule_follows[:, int(RuleKind.SAVE_PRINCIPLE)],
        variant.pre,
        work.shape,
    )
    play = kinds == int(ActionKind.PLAY)
    clue = kinds >= int(ActionKind.REVEAL_COLOR)
    # An overlapping ordinary meaning cannot bypass the excluded action kind.
    eligible = (play & ~response_play) | (clue & work.minimum_value & ~save)
    follows = work.result.follows
    return AlternativeMetrics(
        jnp.any(follows & eligible, axis=-1),
        jnp.any(follows & clue & save, axis=-1),
    )


def finesse_available(views: _SafeProjection) -> jax.Array:
    """Report current Finesse readiness once for the native actor boundary.

    Args:
        views: Native boundary views indexed by game and observer variant.

    Returns:
        Whether an active actor interpretation has an actionable Finesse.
    """

    boundary = _flatten_boundary_views(views)
    response = response_priority(boundary, views.subject_player.reshape(-1))
    active = views.variant_active & (views.outer_observer == views.subject_player)
    return jnp.any(active & response.finesse.reshape(active.shape), axis=-1)
