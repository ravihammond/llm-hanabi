"""Compile exact Play Connection prerequisites and Prompt ownership."""

from __future__ import annotations

import jax.numpy as jnp
from flax import struct

from ..contract import (
    MAX_CARDS,
    MAX_HAND_SIZE,
    MAX_PLAYERS,
    NUM_IDENTITIES,
)


@struct.dataclass
class PromptConnectionPlan:
    """Action-local prerequisite geometry and Prompt candidates.

    Every field has a leading focus-identity axis. Prerequisite fields add a
    fixed ``MAX_HAND_SIZE`` axis, and ``candidate_card_ids`` adds a final
    fixed candidate axis in visible left-to-right order. Structurally unused
    candidate entries contain ``-1``.

    Attributes:
        prerequisite_count: Number of lower same-color plays still required.
        prerequisite_identities: Ordered required Physical Card Identities.
        prerequisite_needed: Structurally active ordered prerequisite rows.
        candidate_card_ids: Candidate Stable Card IDs in left-to-right order.
        candidate_counts: Number of candidates for each prerequisite.
        prompt_owner_count: Number of supported owners for each prerequisite.
        prompt_owner: Unique owner when ``prompt_owner_count`` is one.
        prompt_found: Whether each prerequisite has one supported owner.
    """

    prerequisite_count: jnp.ndarray
    prerequisite_identities: jnp.ndarray
    prerequisite_needed: jnp.ndarray
    candidate_card_ids: jnp.ndarray
    candidate_counts: jnp.ndarray
    prompt_owner_count: jnp.ndarray
    prompt_owner: jnp.ndarray
    prompt_found: jnp.ndarray


def _prefer_exact_identity_candidates(
    candidate_match: jnp.ndarray,
    candidate_identity_domains: jnp.ndarray,
    required_identity_bits: jnp.ndarray,
) -> jnp.ndarray:
    """Prefer exact invisible-clue candidates over broad possible domains.

    The final axis of ``candidate_match`` and ``candidate_identity_domains``
    identifies Stable Card IDs. ``required_identity_bits`` supplies one
    singleton identity mask for every leading prerequisite row. When any
    eligible card has that exact domain, broad domains for the same row are
    excluded; otherwise the original possible-domain matches are preserved.

    Args:
        candidate_match: Eligible candidates with a final Stable Card axis.
        candidate_identity_domains: Identity masks on the Stable Card axis.
        required_identity_bits: Singleton masks aligned with every leading
            prerequisite axis.

    Returns:
        Candidate matches with the same shape as ``candidate_match``.
    """

    exact_match = candidate_match & (
        candidate_identity_domains == required_identity_bits[..., None]
    )
    return jnp.where(
        jnp.any(exact_match, axis=-1, keepdims=True),
        exact_match,
        candidate_match,
    )


def compile_prompt_connections(
    *,
    focus_identity: jnp.ndarray,
    focus_card_id: jnp.ndarray,
    fireworks: jnp.ndarray,
    card_in_hand: jnp.ndarray,
    card_owner: jnp.ndarray,
    card_slot: jnp.ndarray,
    literal_gotten_by_card: jnp.ndarray,
    prompt_identity_domains: jnp.ndarray,
) -> PromptConnectionPlan:
    """Compile ordered Play prerequisites and exact Prompt ownership.

    A Prompt prerequisite is supported only when at least one already-gotten,
    in-hand card can have the required identity. All candidates for one owner
    are retained in left-to-right hand order. Exactly one supported owner is
    required; zero owners fails the prerequisite and multiple owners remain
    ambiguous without a hidden-truth or ranking tie-breaker.

    Args:
        focus_identity: Candidate focused identities on one leading axis.
        focus_card_id: Focused Stable Card ID aligned with ``focus_identity``.
        fireworks: Next playable rank by color.
        card_in_hand: In-hand membership by Stable Card ID.
        card_owner: Current owner by Stable Card ID.
        card_slot: Current HSM Hand Slot by Stable Card ID.
        literal_gotten_by_card: Literal clue-touch membership by card. Deferred
            effective-gotten state must not establish Prompt ownership.
        prompt_identity_domains: Owner-relative identity domains by card.

    Returns:
        Fixed-shape connection geometry and Prompt ownership facts.
    """

    prerequisite_axis = jnp.arange(MAX_HAND_SIZE, dtype=jnp.int16)
    card_axis = jnp.arange(MAX_CARDS, dtype=jnp.int16)
    owner_axis = jnp.arange(MAX_PLAYERS, dtype=jnp.int8)
    focus_color = focus_identity // 5
    focus_rank = focus_identity % 5
    playable_rank = fireworks[focus_color].astype(jnp.int16)
    prerequisite_count = jnp.maximum(
        focus_rank.astype(jnp.int16) - playable_rank,
        0,
    )
    prerequisite_needed = (
        prerequisite_axis[None, :] < prerequisite_count[:, None]
    )
    prerequisite_identities = (
        focus_color[:, None].astype(jnp.int16) * 5
        + playable_rank[:, None]
        + prerequisite_axis[None, :]
    )
    prerequisite_bits = jnp.left_shift(
        jnp.uint32(1),
        jnp.clip(
            prerequisite_identities,
            0,
            NUM_IDENTITIES - 1,
        ).astype(jnp.uint32),
    )
    candidate_match = (
        prerequisite_needed[:, :, None]
        & literal_gotten_by_card[None, None, :]
        & card_in_hand[None, None, :]
        & (card_owner[None, None, :] >= 0)
        & (
            prompt_identity_domains[None, None, :]
            & prerequisite_bits[:, :, None]
            != 0
        )
        & (card_axis[None, None, :] != focus_card_id[:, None, None])
    )
    candidate_match = _prefer_exact_identity_candidates(
        candidate_match,
        prompt_identity_domains,
        prerequisite_bits,
    )
    prompt_owner_has_candidate = jnp.any(
        candidate_match[:, :, None, :]
        & (
            card_owner[None, None, None, :]
            == owner_axis[None, None, :, None]
        ),
        axis=3,
    )
    prompt_owner_count = jnp.sum(
        prompt_owner_has_candidate,
        axis=2,
        dtype=jnp.int8,
    )
    prompt_owner = jnp.argmax(prompt_owner_has_candidate, axis=2).astype(jnp.int8)
    prompt_found = prompt_owner_count == 1
    selected_candidate = (
        candidate_match
        & prompt_found[:, :, None]
        & (card_owner[None, None, :] == prompt_owner[:, :, None])
    )
    # HSM slot zero is the oldest/rightmost card, so descending slot order is
    # the owner's visible left-to-right candidate order.
    candidate_sort_key = jnp.where(
        selected_candidate,
        MAX_HAND_SIZE - 1 - card_slot[None, None, :],
        MAX_HAND_SIZE + card_axis[None, None, :],
    )
    candidate_card_ids = jnp.argsort(candidate_sort_key, axis=2)[
        :, :, :MAX_HAND_SIZE
    ].astype(jnp.int8)
    candidate_counts = jnp.sum(selected_candidate, axis=2, dtype=jnp.int8)
    candidate_card_ids = jnp.where(
        jnp.arange(MAX_HAND_SIZE, dtype=jnp.int8)[None, None, :]
        < candidate_counts[:, :, None],
        candidate_card_ids,
        jnp.asarray(-1, dtype=jnp.int8),
    )
    return PromptConnectionPlan(
        prerequisite_count=prerequisite_count,
        prerequisite_identities=prerequisite_identities,
        prerequisite_needed=prerequisite_needed,
        candidate_card_ids=candidate_card_ids,
        candidate_counts=candidate_counts,
        prompt_owner_count=prompt_owner_count,
        prompt_owner=prompt_owner,
        prompt_found=prompt_found,
    )
