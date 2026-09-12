"""Shared action preparation over one already-solved safe boundary."""

from __future__ import annotations

import jax
import jax.numpy as jnp

from .authority import _ActionFacts
from .clue_analysis import ClueAnalysis
from .clue_promises import MAX_SEMANTIC_GROUPS
from .clue_update import condition_clue_analysis, project_clue_promises
from .good_touch_semantics import GoodTouchContext, good_touch_context
from .hand_geometry import select_focus_slots
from .types import (
    IDENTITY_BITS,
    IDENTITY_COLORS,
    IDENTITY_RANKS,
    MAX_CARDS,
    _CluePromiseProjection,
    _GroundingContext,
    _PreAction,
    _SafeProjection,
)


def _flatten_views(views: _SafeProjection, action_width: int) -> _SafeProjection:
    """Broadcast only safe projections over the action axis."""

    grounding = views.grounding

    def empty(value: jax.Array) -> jax.Array:
        """Exclude matching buffers from action-wide view broadcasting."""

        return value[..., :0]

    views = views.replace(
        grounding=grounding.replace(
            owners=None,
            subject_domains=empty(grounding.subject_domains),
            subject_valid=empty(grounding.subject_valid),
            subject_capacities=empty(grounding.subject_capacities),
            subject_matching=empty(grounding.subject_matching),
            subject_promised=empty(grounding.subject_promised),
            subject_promise_capacities=empty(grounding.subject_promise_capacities),
            subject_promise_minimums=empty(grounding.subject_promise_minimums),
            observer_domains=empty(grounding.observer_domains),
            observer_valid=empty(grounding.observer_valid),
            observer_capacities=empty(grounding.observer_capacities),
            observer_matching=empty(grounding.observer_matching),
            observer_promised=empty(grounding.observer_promised),
            observer_promise_capacities=empty(grounding.observer_promise_capacities),
            observer_promise_minimums=empty(grounding.observer_promise_minimums),
            recipient_domains=empty(grounding.recipient_domains),
            recipient_valid=empty(grounding.recipient_valid),
            recipient_capacities=empty(grounding.recipient_capacities),
            recipient_matching=empty(grounding.recipient_matching),
            recipient_promised=empty(grounding.recipient_promised),
            recipient_promise_capacities=empty(grounding.recipient_promise_capacities),
            recipient_promise_minimums=empty(grounding.recipient_promise_minimums),
            stable_promised=empty(grounding.stable_promised),
        )
    )
    views = views.replace(effective_route_indices=empty(views.effective_route_indices))
    batch_size, variant_count = views.variant_active.shape

    def flatten(value: jax.Array) -> jax.Array:
        """Flatten game, action, and observer axes into independent rows."""

        expanded = jnp.broadcast_to(
            value[:, None], (batch_size, action_width) + value.shape[1:]
        )
        return expanded.reshape(
            (batch_size * action_width * variant_count,) + value.shape[2:]
        )

    return jax.tree.map(flatten, views)


def _action_variant_arrays(
    views: _SafeProjection, actions: _ActionFacts
) -> tuple[jax.Array, ...]:
    """Expand public action geometry over observer variants."""

    batch_size, action_width = actions.actor.shape
    variants = views.variant_active.shape[1]
    target_cards = jnp.broadcast_to(
        actions.target_card_ids[:, :, None, :],
        (batch_size, action_width, variants, actions.target_card_ids.shape[-1]),
    )
    safe_cards = jnp.clip(target_cards, 0, MAX_CARDS - 1)
    gotten = jnp.broadcast_to(
        views.gotten[:, None],
        (batch_size, action_width, variants, MAX_CARDS),
    )
    hand_gotten = jnp.take_along_axis(gotten, safe_cards, axis=3)
    touched = jnp.broadcast_to(actions.touched_slots[:, :, None, :], target_cards.shape)
    valid = target_cards >= 0
    batch = jnp.arange(batch_size)[:, None, None]
    variant = jnp.arange(variants)[None, None, :]
    target = jnp.clip(actions.target_player, 0, views.chop_slots.shape[-1] - 1)
    chop = views.chop_slots[batch, variant, target[..., None]]
    focus_slot = select_focus_slots(touched & valid, hand_gotten, chop)
    focus_card = jnp.take_along_axis(
        target_cards,
        jnp.clip(focus_slot, 0, target_cards.shape[-1] - 1)[..., None],
        axis=3,
    )[..., 0]
    focus_card = jnp.where(focus_slot >= 0, focus_card, -1).astype(jnp.int8)
    identity = jnp.broadcast_to(
        views.subject_identity_masks[:, None],
        (batch_size, action_width, variants, MAX_CARDS),
    )
    focus_mask = jnp.take_along_axis(
        identity, jnp.clip(focus_card, 0, MAX_CARDS - 1)[..., None], axis=3
    )[..., 0]
    matches = jnp.where(
        actions.clue_is_color[..., None],
        IDENTITY_COLORS[None, None, :] == actions.clue_value[..., None],
        IDENTITY_RANKS[None, None, :] == actions.clue_value[..., None],
    )
    clue_mask = jnp.bitwise_or.reduce(
        jnp.where(matches, IDENTITY_BITS, jnp.uint32(0)), axis=2
    )
    focus_mask &= clue_mask[:, :, None]
    return focus_card, jnp.where(focus_card >= 0, focus_mask, 0), focus_slot


def _build_pre(
    views: _SafeProjection,
    actions: _ActionFacts,
    legal_mask: jax.Array,
) -> _PreAction:
    """Build flattened action-and-variant safe semantic inputs."""

    batch_size, action_width = legal_mask.shape
    variants = views.variant_active.shape[1]
    flat_view = _flatten_views(views, action_width)
    focus_card, focus_mask, _ = _action_variant_arrays(views, actions)

    def expand(value: jax.Array) -> jax.Array:
        """Broadcast one public action fact to its observer rows."""

        shaped = jnp.broadcast_to(
            value[:, :, None], value.shape[:2] + (variants,) + value.shape[2:]
        )
        return shaped.reshape((batch_size * action_width * variants,) + value.shape[2:])

    touched = jnp.broadcast_to(
        actions.touched_card_mask[:, :, None, :],
        (batch_size, action_width, variants, MAX_CARDS),
    ).reshape(-1, MAX_CARDS)
    return _PreAction(
        flat_view,
        (legal_mask[:, :, None] & views.variant_active[:, None, :]).reshape(-1),
        expand(actions.actor),
        expand(actions.action_kind),
        expand(actions.card_id),
        expand(actions.target_player),
        expand(actions.clue_value),
        expand(actions.clue_is_color),
        touched,
        focus_card.reshape(-1),
        focus_mask.reshape(-1),
    )


def _boundary_pre(view: _SafeProjection, actor: jax.Array) -> _PreAction:
    """Build action-independent safe inputs for Early Game reduction."""

    batch_size = view.variant_active.shape[0]
    return _PreAction(
        view,
        view.variant_active,
        actor,
        jnp.full((batch_size,), -1, dtype=jnp.int8),
        jnp.full((batch_size,), -1, dtype=jnp.int8),
        jnp.full((batch_size,), -1, dtype=jnp.int8),
        jnp.full((batch_size,), -1, dtype=jnp.int8),
        jnp.zeros((batch_size,), dtype=jnp.bool_),
        jnp.zeros((batch_size, MAX_CARDS), dtype=jnp.bool_),
        jnp.full((batch_size,), -1, dtype=jnp.int8),
        jnp.zeros((batch_size,), dtype=jnp.uint32),
    )


def _flatten_boundary_views(views: _SafeProjection) -> _SafeProjection:
    """Flatten the native batch and variant axes without an action copy."""

    batch_size, variants = views.variant_active.shape
    views = views.replace(grounding=views.grounding.replace(owners=None))
    return jax.tree.map(
        lambda value: value.reshape((batch_size * variants,) + value.shape[2:]),
        views,
    )


def _condition_action_clues(
    views: _SafeProjection,
    pre: _PreAction,
    analysis: ClueAnalysis,
    action_shape: tuple[int, int],
    *,
    actor_only: bool = False,
) -> tuple[ClueAnalysis, _CluePromiseProjection]:
    """Condition clue meanings on actor trust and existing joint grounding.

    Args:
        views: Native boundary views retaining all modeled-owner witnesses.
        pre: Flattened legal action inputs and enabled observer variants.
        analysis: Unconditioned canonical clue meanings.
        action_shape: Game and requested-action dimensions.
        actor_only: Whether only actor rows are active and receiver children
            are unnecessary; legal clues therefore cannot split the observer.

    Returns:
        Conditioned meanings and their exact promise witnesses.
    """

    variant_limit = views.variant_active.shape[1]
    shape = action_shape + (variant_limit,)
    source = pre.active & (pre.view.outer_observer == pre.view.subject_player)
    source = source.reshape(shape)
    source_accepted = analysis.good_touch.source_accepted.reshape(shape)
    trusted = jnp.all(~source | source_accepted, axis=2) & jnp.any(source, axis=2)
    trusted = jnp.broadcast_to(trusted[..., None], shape).reshape(-1)

    grounding = action_grounding(views, pre, action_shape)
    clue_projection = project_clue_promises(
        pre,
        analysis,
        grounding,
        trusted,
        semantic_group_limit=1 if actor_only else MAX_SEMANTIC_GROUPS,
    )
    analysis = condition_clue_analysis(analysis, clue_projection)
    return analysis, clue_projection


def action_grounding(
    views: _SafeProjection, pre: _PreAction, action_shape: tuple[int, int]
) -> _GroundingContext:
    """Gather each action's recipient witness without solving again.

    Args:
        views: Native boundary views retaining all modeled-owner witnesses.
        pre: Flattened inputs identifying each action's recipient.
        action_shape: Game and requested-action dimensions.

    Returns:
        Grounding with action-specific recipient witnesses and flattened rows.

    Raises:
        ValueError: The native owner witness bank was already discarded.
    """

    variants = views.variant_active.shape[1]
    rows = action_shape[0] * action_shape[1] * variants

    def expand(value: jax.Array) -> jax.Array:
        """Broadcast an action-independent subject or observer witness."""
        expanded = jnp.broadcast_to(value[:, None], action_shape + value.shape[1:])
        return expanded.reshape((rows,) + value.shape[2:])

    grounding = jax.tree.map(expand, views.grounding.replace(owners=None))
    owners = views.grounding.owners
    if owners is None:
        raise ValueError("Action grounding requires the native owner witness bank")
    target = jnp.where(pre.target_player >= 0, pre.target_player, pre.actor)
    target = target.reshape(action_shape + (variants,))
    batch = jnp.arange(action_shape[0])[:, None, None]
    variant = jnp.arange(variants)[None, None, :]
    selected = {
        f"recipient_{name}": value[batch, variant, target].reshape(
            (rows,) + value.shape[3:]
        )
        for name, value in zip(owners._fields, owners)
    }
    return grounding.replace(**selected)


def boundary_context(views: _SafeProjection) -> GoodTouchContext:
    """Build expensive Good Touch context once for the prepared boundary.

    Args:
        views: Native boundary views indexed by game and observer variant.

    Returns:
        Reusable context with flattened game and observer rows.
    """

    boundary = _flatten_boundary_views(views)
    pre = _boundary_pre(boundary, views.subject_player.reshape(-1))
    return good_touch_context(
        boundary, pre, variant_count=views.variant_active.shape[1]
    )


def expand_action_context(
    context: GoodTouchContext, variant_shape: tuple[int, int], action_width: int
) -> GoodTouchContext:
    """Reuse native boundary context across requested actions.

    Args:
        context: Already-computed context with flattened boundary rows.
        variant_shape: Native game and observer-variant dimensions.
        action_width: Number of requested actions per game.

    Returns:
        Context broadcast over actions with flattened game/action/variant rows.
    """

    batch_size, variants = variant_shape

    def expand(value: jax.Array) -> jax.Array:
        """Broadcast one existing boundary value over the action axis."""
        native = value.reshape(variant_shape + value.shape[1:])
        expanded = jnp.broadcast_to(
            native[:, None], (batch_size, action_width) + native.shape[1:]
        )
        return expanded.reshape(
            (batch_size * action_width * variants,) + value.shape[1:]
        )

    return jax.tree.map(expand, context)
