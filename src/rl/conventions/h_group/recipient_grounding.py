# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Prepare literal recipient knowledge from the shared owner witness bank.

Condition both touched and untouched hand slots before interpreting meanings.
Carry the repaired matching and complete hand support into promise validation
so classification and selected advancement do not repeat this preparation.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from rl.conventions.h_group import copy_grounding
from rl.conventions.h_group import hsm_types
from rl.conventions.h_group import query_frames
from rl.conventions.h_group import semantic_queries


def literal_observer_guards(
    pre: hsm_types.PreAction,
    grounding: hsm_types.GroundingContext,
    recipient: copy_grounding.GroundedDomains,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Return the outer observer's hand restrictions after the clue.

    Use the repaired recipient's first hand-sized block as the new guard when an
    active clue targets the outer observer, and use that assignment's
    feasibility. Return unrestricted guards and the existing observer
    feasibility for other rows, still requiring an active row.

    Args:
        pre: Selected-action and observer facts for N rows.
        grounding: Original observer and recipient witnesses before the clue.
        recipient: Joint recipient witness after complete literal conditioning.

    Returns:
        A tuple of packed observer guards [N, H], boolean literal feasibility
        [N], and boolean observer applicability [N]. Active receiver-observer
        rows use the conditioned first half of the joint witness. Other rows get
        unrestricted guards and retain original observer feasibility; inactive
        rows are infeasible.
    """
    # Only the recipient observer inherits the literal hand restriction.
    applies = (
        pre.active
        & (pre.action_kind >= int(hsm_types.ActionKind.REVEAL_COLOR))
        & (pre.target_player == pre.view.outer_observer)
    )
    hand_size = pre.view.hand_card_ids.shape[-1]
    # Equal owners share the same witness; a clue to another owner leaves the
    # observer-only frame unchanged.
    guards = jnp.where(
        applies[:, None],
        recipient.identity_masks[..., :hand_size],
        hsm_types.FULL_IDENTITY_MASK,
    )
    feasible = pre.active & jnp.where(
        applies, recipient.feasible, grounding.observer_feasible
    )
    return guards, feasible, applies


def _repair_literal_witness(pre, grounding, domains, applies):
    """Apply the existing conservative reuse rule for unchanged recipient facts.

    Args:
        pre: Active action facts and hand geometry for the current queries.
        grounding: Exact saved recipient support and matching constraints.
        domains: Recipient domains after any literal clue restriction.
        applies: Rows receiving an active literal clue restriction.

    Returns:
        Repaired recipient support with the ordinary deterministic matching.
    """
    # A non-clue leaves exact support unchanged. Preserve the existing
    # zero-minimum reuse gate here; relaxing it is a separate optimization.
    feasible = semantic_queries.ordinary_query_feasibility(
        grounding, applies, pre.active & grounding.recipient_feasible
    )
    reused = feasible & ~applies & jnp.all(
        grounding.recipient_promise_minimums == 0, axis=-1
    )
    problem = copy_grounding.GroundingProblem(
        domains, grounding.recipient_valid, grounding.recipient_capacities,
        grounding.recipient_promised, grounding.recipient_promise_capacities,
        grounding.recipient_promise_minimums, query_frames.publicly_useful_bits(
            grounding.program, grounding.query_coordinates
        ),
    )
    repaired = copy_grounding.repair_hand_frames(
        problem, feasible & ~reused, grounding.recipient_matching,
        self_frames=~jnp.any(grounding.recipient_valid[..., domains.shape[-1] // 2:], axis=-1),
    )

    # Disabled or infeasible rows retain the repair's zero and unmatched sentinels.
    return repaired._replace(
        identity_masks=jnp.where(
            reused[:, None], grounding.recipient_domains, repaired.identity_masks
        ),
        feasible=repaired.feasible | reused,
        matching=jnp.where(
            reused[:, None], grounding.recipient_matching, repaired.matching
        ),
    )


def prepare_literal_recipient(
    pre: hsm_types.PreAction,
    grounding: hsm_types.GroundingContext,
) -> tuple[copy_grounding.GroundedDomains, jax.Array, jax.Array]:
    """Apply the literal clue to the recipient's card assignment.

    Find the recipient's touched and untouched card restrictions and apply them
    to the appropriate half of the joint hand array for active clues.
    Repair the assignment under its existing copy and useful-card limits, then
    read the recipient's resulting hand possibilities.

    Args:
        pre: Selected-action facts for N flattened observer rows.
        grounding: Original joint recipient domains, matching, and copy/promise
            constraints with C = 2 * H assignment slots.

    Returns:
        A tuple containing repaired GroundedDomains for the joint [N, C] frame
        and packed recipient-hand support [N, H]. Active clues restrict
        the recipient half, or the first half when recipient equals observer;
        other actions add no literal restriction. Inactive rows are infeasible.
        The final Boolean array reports incomplete conditional traversal.
    """
    # Narrow the complete recipient hand in its existing owner frame.
    target = jnp.clip(
        pre.target_player.astype(jnp.int32),
        0,
        pre.view.hand_card_ids.shape[1] - 1,
    )
    hand_size = pre.view.hand_card_ids.shape[-1]
    restriction = pre.clue_evidence.literal_hand_restrictions[
        jnp.arange(pre.active.shape[0]), target
    ]
    same = pre.target_player == pre.view.outer_observer
    applies = pre.active & (
        pre.action_kind >= int(hsm_types.ActionKind.REVEAL_COLOR)
    )
    domains = grounding.recipient_domains
    first = domains[..., :hand_size] & jnp.where(
        (applies & same)[:, None], restriction, hsm_types.FULL_IDENTITY_MASK
    )
    second = domains[..., hand_size:] & jnp.where(
        (applies & ~same)[:, None], restriction, hsm_types.FULL_IDENTITY_MASK
    )
    domains = jnp.concatenate((first, second), axis=-1)
    # Repair changed clues while reusing complete witnesses for unchanged actions.
    repaired = _repair_literal_witness(pre, grounding, domains, applies)
    # Literal information must narrow complete retained explanations together.
    repaired, overflow = semantic_queries.repair_recipient(
        grounding, target, domains, applies, repaired
    )
    recipient = jnp.where(
        same[:, None],
        repaired.identity_masks[..., :hand_size],
        repaired.identity_masks[..., hand_size:],
    )
    return repaired, recipient, overflow


def interpretation_pre(
    pre: hsm_types.PreAction,
    recipient: copy_grounding.GroundedDomains,
    recipient_masks: jax.Array,
) -> hsm_types.PreAction:
    """Use the complete prepared recipient frame for interpreting the clue.

    Args:
        pre: Original giver evidence and canonical clue geometry.
        recipient: Repaired joint outer/recipient assignment.
        recipient_masks: Complete recipient-hand support from that assignment.

    Returns:
        Clue inputs with recipient-relative stable-card visibility. The original
        giver inputs remain available to the classifier without modification.
    """
    # Start with observer-safe visible hands, then hide both modeled hands.
    rows = jnp.arange(pre.active.shape[0], dtype=jnp.int32)
    hands = pre.view.hand_card_ids
    outer = jnp.clip(pre.view.outer_observer, 0, hands.shape[1] - 1)
    target = jnp.clip(pre.target_player, 0, hands.shape[1] - 1)
    second = jnp.where((outer != target)[:, None], hands[rows, target], -1)
    cards = jnp.concatenate((hands[rows, outer], second), axis=1)
    cards = jnp.where(cards >= 0, cards, hsm_types.MAX_CARDS)
    visible = pre.view.observer_identity_masks.at[rows[:, None], cards].set(
        recipient.identity_masks, mode="drop"
    )
    semantic = pre.view.semantic_identity_masks.at[rows, target].set(
        recipient_masks
    )
    view = pre.view.replace(
        subject_identity_masks=visible, semantic_identity_masks=semantic
    )
    focus = visible[
        rows, jnp.clip(pre.focus_card_id, 0, hsm_types.MAX_CARDS - 1)
    ]
    return pre.replace(view=view, focus_visible_identity_mask=focus)
