# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Check new connection promises against the giver's pre-clue Good Touch."""

from __future__ import annotations

import jax
import jax.numpy as jnp

from rl.conventions.h_group import connection_semantics
from rl.conventions.h_group import clue_completion
from rl.conventions.h_group import good_touch_semantics
from rl.conventions.h_group import hsm_types
from rl.conventions.h_group import mask_reductions
from rl.conventions.h_group import trash_semantics


def _stage_promises(view, pre, plan):
    """Describe new useful promises without counting candidate alternatives twice.

    Args:
        view: Giver-relative card knowledge before the proposed clue.
        pre: Clue facts identifying its stable focus card.
        plan: Complete connection alternatives with their original candidates.

    Returns:
        New identity masks, candidate Trash masks, and focus-fallback flags,
        each shaped [rows, lanes, stages].
    """
    # Established Play and Prompt suppliers already belong to protected counts.
    cards = plan.candidate_card_ids
    rows = jnp.arange(cards.shape[0])[:, None, None, None]
    safe_cards = jnp.clip(cards, 0, hsm_types.MAX_CARDS - 1)
    required = plan.prerequisite_masks[..., None]
    supported = (view.subject_identity_masks[rows, safe_cards] & required) != 0
    present = (cards >= 0) & (
        jnp.arange(cards.shape[-1]) < plan.candidate_counts[..., None]
    )
    focus = cards == pre.focus_card_id[:, None, None, None]
    blind = (
        (plan.prerequisite_kinds == int(hsm_types.RouteKind.FINESSE))
        | (plan.prerequisite_kinds == int(hsm_types.RouteKind.CONDITIONAL_FINESSE))
    )
    newly_useful = (
        present & supported & ~focus & ~view.gotten[rows, safe_cards]
        & blind[..., None]
    )

    # A conditional window promises one supplier, not every candidate card.
    masks = jnp.where(
        jnp.any(newly_useful, axis=-1), plan.prerequisite_masks, jnp.uint32(0)
    )
    candidate_trash = trash_semantics.trash_identity_mask(view, cards)
    trash = mask_reductions.union(
        jnp.where(newly_useful, candidate_trash, jnp.uint32(0)), axis=-1
    )
    fallback = jnp.any(present & focus, axis=-1) & blind
    return masks, trash, fallback


def _safe_lane(values, literal_domains, new, existing_counts, completed):
    """Keep a complete connection's focus meanings that need no bad supplier.

    Args:
        values: Focus masks, new stage masks, Trash masks, and fallback flags.
        literal_domains: Literal side-touch identities shaped [rows, hand size].
        new: Newly useful literal side cards, shaped like literal_domains.
        existing_counts: Pre-clue protected-card counts shaped [rows, 25].
        completed: Focus identities whose explanation accounts for the side stack.

    Returns:
        Accepted focus identity masks, preserving the lower recipient fallback.
    """
    # Check each new stage once; its candidate cards remain mutually exclusive.
    focus, stage_masks, trash, fallback = values
    domains = jnp.concatenate((literal_domains, stage_masks), axis=-1)
    newly_useful = jnp.concatenate((new, stage_masks != 0), axis=-1)
    trash_masks = jnp.concatenate((jnp.zeros_like(literal_domains), trash), axis=-1)
    bad, _ = good_touch_semantics.useful_card_masks(
        domains, newly_useful, existing_counts, trash_masks
    )
    # Completion excuses a collision with a redundant side, never an unsafe
    # supplier or a duplicate of an independent promise or another stage.
    stage_bad, _ = good_touch_semantics.useful_card_masks(
        stage_masks, stage_masks != 0, existing_counts, trash
    )

    # A lower fallback promises only the focus itself, so it needs no extra supplier.
    bad_stage = bad[:, new.shape[-1]:] != 0
    self_supply = jnp.where(fallback, stage_masks, jnp.uint32(0))
    rejected = mask_reductions.union(
        jnp.where(bad_stage, focus[:, None] & ~self_supply & ~completed[:, None], 0)
        | jnp.where(stage_bad != 0, focus[:, None] & ~self_supply, 0),
        axis=-1,
    )
    return focus & ~rejected


def safe_focus_masks(
    view: hsm_types.SafeProjection,
    pre: hsm_types.PreAction,
    plan: connection_semantics.ConnectionPlan,
    context: good_touch_semantics.GoodTouchContext,
    good_touch: good_touch_semantics.GoodTouchProjection,
) -> jax.Array:
    """Keep complete connection meanings whose new promises obey Good Touch.

    Args:
        view: Observer-safe giver facts before the proposed clue.
        pre: Candidate clue facts for the same flattened rows.
        plan: Complete connection plans, retaining their candidate relationships.
        context: Shared pre-clue protected-card counts and giver knowledge.
        good_touch: Literal-touch evidence, including accepted Trash side cards.

    Returns:
        Accepted uint32 focus masks shaped [rows, lanes]. No candidate lists or
        persistent state are changed; existing matching still checks joint support.
    """
    # Share literal geometry and stage facts across the bounded focus alternatives.
    geometry = good_touch_semantics.selected_clue_geometry(view, pre)
    # A genuine prerequisite is below the focus; only its same-card fallback
    # can share the focus identity. Neither case introduces a duplicate focus.
    focused = jnp.arange(geometry.card_ids.shape[-1]) == geometry.focus_slot[:, None]
    literal_domains = jnp.where(focused, jnp.uint32(0), geometry.source_identity_masks)
    new = geometry.newly_touched & ~good_touch.known_trash_by_card & ~focused
    stages, trash, fallback = _stage_promises(view, pre, plan)
    completed = clue_completion.completed_focus_masks(view, pre, plan, geometry, context)
    values = (plan.identity_mask, stages, trash, fallback)
    accepted = jax.lax.map(
        lambda lane: _safe_lane(
            lane, literal_domains, new, context.existing_gotten_counts, completed
        ),
        jax.tree.map(lambda value: jnp.swapaxes(value, 0, 1), values),
    )
    return jnp.where(plan.valid, accepted.T, jnp.uint32(0))
