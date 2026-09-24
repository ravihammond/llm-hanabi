# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Schedule candidate actions over one shared boundary projection."""

from __future__ import annotations

import functools
from typing import TYPE_CHECKING, Callable

import jax
import jax.numpy as jnp

from rl.conventions.h_group import action_projection
from rl.conventions.h_group import hsm_types
from rl.conventions.h_group import identity_masks

if TYPE_CHECKING:
    from rl.conventions.h_group import (
        authority,
        game_topology,
        semantic_model,
    )


def _merge_variants(value: jax.Array, *, shape: tuple[int, int, int]) -> jax.Array:
    """Restore game, action, and variant ordering after the candidate loop.

    Args:
        value: Stacked action results with flattened game and variant rows.
        shape: Original game, action, and variant counts.

    Returns:
        Results flattened in the ordinary game/action/variant order.
    """
    # The loop prepends actions; move games back in front before flattening.
    games, actions, variants = shape
    expanded = value.reshape((actions, games, variants) + value.shape[2:])
    return jnp.swapaxes(expanded, 0, 1).reshape(
        (games * actions * variants,) + value.shape[2:]
    )


def _merge_action_axis(value: jax.Array) -> jax.Array:
    """Restore a game-by-action array from one-column action results.

    Args:
        value: Stacked results shaped [actions, games, 1].

    Returns:
        The same values shaped [games, actions].
    """
    # Remove the single-action column before restoring the game axis.
    return jnp.swapaxes(value[..., 0], 0, 1)


def _map_action_sets(work, *, packed):
    """Store action-specific Boolean sets compactly between candidate visits.

    Args:
        work: Ordinary classification work or its stacked candidate results.
        packed: Whether to pack sets for storage or restore their Boolean axes.

    Returns:
        Work with losslessly packed or unpacked meaning and touched-card sets.
    """
    # The loop carries packed sets; callers receive the ordinary Boolean lanes.
    transform = (
        identity_masks.pack_membership
        if packed
        else identity_masks.unpack_membership
    )
    analysis = work.variants.analysis
    fields = ("direct_play_lanes", "connection_lanes", "supported_focus_lanes")
    analysis = analysis.replace(
        **{name: transform(getattr(analysis, name)) for name in fields},
        save=jax.tree.map(transform, analysis.save),
    )
    # A clue's touched Stable Card IDs also form a set. Packing these fifty
    # flags avoids retaining a full card axis for every action and observer.
    pre = work.variants.pre
    touched = (
        jnp.packbits(pre.touched_card_mask, axis=-1, bitorder="little")
        if packed
        else jnp.unpackbits(
            pre.touched_card_mask,
            axis=-1,
            count=hsm_types.MAX_CARDS,
            bitorder="little",
        ).astype(jnp.bool_)
    )
    return work._replace(
        variants=work.variants._replace(
            analysis=analysis, pre=pre.replace(touched_card_mask=touched)
        )
    )


def _merge_work(work, views, shape, context):
    """Reassemble candidate results while retaining shared boundary facts.

    Args:
        work: Classification work stacked over the candidate action loop.
        views: Original boundary projection shared by all candidates.
        shape: Original game, action, and variant counts.
        context: Shared Good Touch, trash, and response-priority facts.

    Returns:
        Ordinary classification work in game/action/variant order.
    """
    # Only action-specific values need stacking; boundary arrays remain shared.
    work = _map_action_sets(work, packed=False)
    discard = work.discard._replace(
        known_trash=_merge_action_axis(work.discard.known_trash),
        chop=_merge_action_axis(work.discard.chop),
        trash_before_chop=_merge_action_axis(work.discard.trash_before_chop),
        known_trash_by_card=context.known_trash_by_card,
    )
    variants = jax.tree.map(
        functools.partial(_merge_variants, shape=shape), work.variants
    )
    variants = variants._replace(
        pre=variants.pre.replace(
            view=action_projection.action_views(
                views, context.clue_context, variants.pre.action_kind, shape[1]
            )
        )
    )
    return work._replace(
        views=views,
        variants=variants,
        shape=shape,
        result=jax.tree.map(_merge_action_axis, work.result),
        minimum_value=_merge_action_axis(work.minimum_value),
        discard=discard,
        actions_available=jnp.zeros((shape[0],), dtype=jnp.bool_),
        response=context.response,
    )


def _map_legal_candidates(classify_candidate, candidates):
    """Classify enabled columns while retaining inactive public result slots.

    Args:
        classify_candidate: Shared classifier returning packed action-local work.
        candidates: Action-major decoded facts, canonical IDs, and legality.

    Returns:
        Stacked packed work in the requested order, including disabled columns.
    """
    # Obtain the ordinary result shape without executing a second clue proof.
    template = jax.eval_shape(
        classify_candidate, jax.tree.map(lambda value: value[0], candidates)
    )
    disabled = jax.tree.map(
        lambda value: jnp.zeros(value.shape, value.dtype), template
    )

    def inspect(candidate):
        """Skip columns whose games are all excluded from public action evidence.

        Args:
            candidate: Decoded facts, canonical IDs, and legality for one column.

        Returns:
            Packed local work with inactive rows for wholly disabled columns.
        """
        # Inactive action rows contribute no facts. The merge restores shared
        # boundary reports, and public projection supplies absent-card sentinels.
        return jax.lax.cond(
            jnp.any(candidate[2]),
            lambda: classify_candidate(candidate),
            lambda: disabled,
        )

    return jax.lax.map(inspect, candidates)


def classify_actions(
    classify: Callable[..., semantic_model.ClassificationWork],
    views: hsm_types.SafeProjection,
    actions: authority.ActionFacts,
    action_ids: jax.Array,
    legal_mask: jax.Array,
    topology: game_topology.Topology,
    context: semantic_model._BoundaryFacts,
    *,
    actor_only: bool,
) -> semantic_model.ClassificationWork:
    """Classify each candidate once with bounded action-local temporaries.

    Args:
        classify: Shared projected-action classifier used by real selected steps.
        views: Already prepared boundary projection and owner witness bank.
        actions: Decoded candidate facts [games, actions].
        action_ids: Canonical IDs aligned with actions.
        legal_mask: Authority legality aligned with actions.
        topology: Static player and action geometry.
        context: Boundary facts prepared before the candidate loop.
        actor_only: Whether only the actor's classification is needed.

    Returns:
        Shared classification work, preserving candidate order and duplicates.
    """
    # Selected actions already have bounded width and need no candidate loop.
    if action_ids.shape[1] <= 1:
        return classify(
            views,
            actions,
            action_ids,
            legal_mask,
            topology,
            context,
            actor_only=actor_only,
        )

    def classify_candidate(candidate):
        """Classify one action per game against the unchanged shared boundary.

        Args:
            candidate: Decoded facts, canonical IDs, and legality for one column.

        Returns:
            The shared classifier's ordinary single-column work.
        """
        # Restore the column expected by the same selected-action classifier.
        facts, ids, legal = jax.tree.map(lambda value: value[:, None], candidate)
        work = classify(
            views, facts, ids, legal, topology, context,
            actor_only=actor_only,
        )
        # Both references describe the unchanged boundary. Restore them after
        # the action loop instead of stacking another copy for each candidate.
        work = work._replace(
            views=None,
            variants=work.variants._replace(
                pre=work.variants.pre.replace(view=None)
            ),
        )
        return _map_action_sets(work, packed=True)

    candidates = jax.tree.map(
        lambda value: jnp.moveaxis(value, 1, 0), (actions, action_ids, legal_mask)
    )
    work = _map_legal_candidates(classify_candidate, candidates)
    shape = action_ids.shape + (views.variant_active.shape[1],)
    return _merge_work(work, views, shape, context)
