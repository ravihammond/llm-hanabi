# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Certify observer finesse evidence without changing a modeled owner's beliefs."""

import jax.numpy as jnp

from rl.conventions.h_group import conditional_finesse
from rl.conventions.h_group import hsm_types
from rl.conventions.h_group import mask_reductions


def intersect_choice(previous, current, seen, feasible):
    """Retain only observations shared by every complete feasible explanation.

    Args:
        previous: Observations agreed by earlier feasible explanations.
        current: Independently certified observations from this explanation.
        seen: Whether any earlier complete explanation was feasible.
        feasible: Whether the current explanation has a complete witness.

    Returns:
        Updated certainty; an infeasible explanation contributes no evidence.
    """
    # The first witness initializes certainty; a feasible empty witness removes it.
    agreed = jnp.where(seen, previous & current, current)
    return jnp.where(feasible, agreed, previous)


def fold_preserves_certificates(state, plan, owner):
    """Check whether a live-prefix union leaves observer certificates fixed.

    Args:
        state: Scalar observer bank with original retained conditional windows.
        plan: Prepared membership and valid hidden-card position lookup.
        owner: Modeled owner seat for this complete query.

    Returns:
        Whether every certificate is independent of folded prefix outcomes.
    """
    # Non-self queries always emit zero. In a self query, candidates outside
    # the valid hidden frame have fixed physical support, including zero for
    # removed cards. Their complete windows therefore keep the same duties and
    # certificates across every prefix outcome and its union.
    cards, _, retained, pending = conditional_finesse.retained_window(state)
    positions = plan.frame_positions[jnp.clip(cards[0], 0, hsm_types.MAX_CARDS - 1)]
    hidden = (cards[0] >= 0) & (positions >= 0)
    active = plan.membership & pending[0]
    fixed = ~jnp.any(active[:, None] & retained[0] & hidden)
    return (owner != state.variant_outer[0, 0]) | fixed


def _certified_suppliers(state, cards, required, possible, established):
    """Identify visible suppliers whose earlier observer candidate cannot respond.

    Args:
        state: One complete explanation in the outer observer's own frame.
        cards: Original conditional supplier windows [R, W].
        required: Required identities [R].
        possible: Supported candidates in those windows [R, W].
        established: Independent retained finesse meanings on current hands.

    Returns:
        Original supplier IDs and certified identity masks on route coordinates.
    """
    # A unique visible supplier is evidence; competing visible suppliers are not.
    outer = state.variant_outer[0, 0]
    hidden = jnp.any(cards[..., None] == state.hand_card_ids[0, outer], axis=-1)
    visible = possible & ~hidden
    position = jnp.max(jnp.where(visible, jnp.arange(cards.shape[-1]), -1), axis=-1)
    supplier = conditional_finesse._window_card(cards, position)
    unique = jnp.sum(visible, axis=-1) == 1

    # Only the observer's own earlier uncertainty can be settled by their known
    # response reasoning. An independent duty or future stage keeps it unresolved.
    hidden_candidates = possible & hidden
    later = jnp.stack([
        conditional_finesse.has_later_supplier(possible, jnp.full(position.shape, i))
        for i in range(cards.shape[-1])
    ], axis=-1)
    duties = mask_reductions.lookup(
        state.hand_card_ids[0].reshape(-1), established.reshape(-1), cards
    ) != 0
    current = (
        conditional_finesse.retained_response_stage(state)[0] == state.route_cursor[0]
    )
    observer_can_defer = jnp.all(~hidden_candidates | (later & ~duties), axis=-1)
    observer_can_defer &= ~jnp.any(hidden_candidates, axis=-1) | current
    fallback = conditional_finesse.is_recipient_fallback(
        supplier, state.route_focus_card_id[0]
    )
    certain = unique & observer_can_defer & ~fallback
    return supplier, jnp.where(certain, required, jnp.uint32(0))


def choice_masks(state, grid, repaired, physical, selected, established, owner):
    """Certify finesse observations inside one complete outer/self explanation.

    Args:
        state: Original one-observer route bank.
        grid: Existing singleton assignment geometry, hiding the complete frame.
        repaired: Complete supported assignments for the selected explanation.
        physical: Visible physical identities outside the hidden frame.
        selected: Route memberships selected by this complete explanation.
        established: Independent retained finesse meanings on current hands.
        owner: Modeled owner of the existing matching query.

    Returns:
        Observer-certified identities [P, H], separate from owner meanings.
    """
    # Reuse the exact safe window lookup with only this explanation's routes.
    chosen = state.replace(route_variant_bits=selected[None].astype(jnp.uint32))
    cards, required, possible = conditional_finesse._supported_window(
        chosen, jnp.concatenate((grid.outer_cards, grid.owner_cards), axis=-1),
        grid.valid, repaired.identity_masks, physical, None,
    )
    # A separate conditional window can already establish an earlier duty.
    # Read that same-frame requirement rather than assuming only stored FINESSE
    # records protect a candidate from the observer's nonresponse reasoning.
    duty_cards, duty_masks = conditional_finesse._frame_required_card(
        possible, cards[:, None, None], required
    )
    fallback = conditional_finesse.is_recipient_fallback(
        duty_cards, state.route_focus_card_id[:, None, None]
    )
    duties = mask_reductions.lookup(
        duty_cards[0, 0, 0], jnp.where(fallback, 0, duty_masks)[0, 0, 0],
        state.hand_card_ids[0],
    )
    supplier, masks = _certified_suppliers(
        chosen, cards[0], required[0], possible[0, 0, 0], established[0, 0] | duties,
    )
    result = mask_reductions.lookup(supplier, masks, state.hand_card_ids[0])
    # Other modeled-owner queries cannot contribute their private conclusions.
    valid = repaired.feasible[0, 0, 0] & (owner == state.variant_outer[0, 0])
    return jnp.where(valid, result, jnp.uint32(0))


def profile_masks(views):
    """Intersect complete observation evidence across the observer's live variants.

    Args:
        views: Original boundary with optional observer observation masks.

    Returns:
        Established observations [B, P, H], empty when evidence is incomplete.
    """
    # Inactive rows are neutral, but absence of any live explanation proves nothing.
    shape = views.hand_card_ids.shape[:1] + views.hand_card_ids.shape[2:]
    if views.observation_masks is None:
        return jnp.zeros(shape, dtype=jnp.uint32)
    active = views.variant_active & (
        views.outer_observer == views.subject_player[:, :1]
    )
    agreed = jnp.bitwise_and.reduce(jnp.where(
        active[..., None, None], views.observation_masks,
        jnp.uint32(hsm_types.FULL_IDENTITY_MASK),
    ), axis=1)
    complete = jnp.any(active, axis=1) & ~jnp.any(views.capacity_overflow, axis=1)
    return jnp.where(complete[:, None, None], agreed, jnp.uint32(0))
