# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Apply direct retained card meanings in their original record order."""

import jax
import jax.numpy as jnp

from rl.conventions.h_group import hsm_types
from rl.conventions.h_group import mask_reductions
from rl.conventions.h_group import route_state


def apply_active_records(memberships, apply_row, initial):
    """Visit each active original record once in ascending order.

    Args:
        memberships: Boolean memberships with the record axis last.
        apply_row: Function accepting an original row index and carried result.
        initial: Arbitrary fixed-shape result tree to update.

    Returns:
        The result after applying exactly the union of active record rows.
    """
    # Empty capacity has no row to trace, so return before building an indexer.
    capacity = memberships.shape[-1]
    if capacity == 0:
        return initial
    active = jnp.any(memberships, axis=tuple(range(memberships.ndim - 1)))
    count = jnp.sum(active, dtype=jnp.int32)
    padded = jnp.pad(active, (0, (-capacity) % 32)).reshape(-1, 32)
    bits = jnp.uint32(1) << jnp.arange(32, dtype=jnp.uint32)
    words = mask_reductions.union(jnp.where(padded, bits, jnp.uint32(0)), -1)
    word_indices = jnp.arange(words.size, dtype=jnp.int32)

    def apply_next(_, carry):
        """Consume the next set bit and apply its original record.

        Args:
            _: Unused active-record iteration index.
            carry: Remaining packed words and the accumulated result.

        Returns:
            The remaining words and result including this record.
        """
        # The exact active count guarantees a nonempty word on every visit.
        remaining, current = carry
        word_index = jnp.min(jnp.where(remaining != 0, word_indices, words.size))
        word = remaining[word_index]
        row = word_index * jnp.int32(32) + mask_reductions.first_set_bit(word)
        remaining = remaining.at[word_index].set(word & (word - jnp.uint32(1)))
        return remaining, apply_row(row, current)

    # Only small packed words join the existing carry; no row list exists.
    return jax.lax.fori_loop(0, count, apply_next, (words, initial))[1]


def empty_promises(
    state: hsm_types.HSMState, variant_limit: int
) -> hsm_types.PromiseProjection:
    """Create empty promise arrays for the current hands.

    Give each occupied card all possible identities and each absent slot an
    empty identity set. Start with no promised useful cards, note reasons, ready
    Plays, or required useful-copy counts, and repeat these arrays for the
    requested observer variants.

    Args:
        state: Current Stable Card IDs shaped [B, P, H].
        variant_limit: Number V of observer rows to allocate.

    Returns:
        A PromiseProjection with card fields [B, V, P, H], full domains for
        present cards, zero domains for absent cards, and no retained promises.
    """

    # Give each occupied card all possible identities and each absent slot an empty
    # identity set.
    shape = (
        state.hand_card_ids.shape[0],
        variant_limit,
    ) + state.hand_card_ids.shape[1:]
    live = jnp.broadcast_to(state.hand_card_ids[:, None] >= 0, shape)
    return hsm_types.PromiseProjection(
        local_masks=jnp.where(live, hsm_types.FULL_IDENTITY_MASK, jnp.uint32(0)),
        promised=jnp.zeros(shape, dtype=jnp.bool_),
        prompt_eligible_masks=jnp.full(
            shape, hsm_types.FULL_IDENTITY_MASK, dtype=jnp.uint32
        ),
        promise_minimums=jnp.zeros(
            shape[:2] + (hsm_types.NUM_IDENTITIES,), dtype=jnp.int8
        ),
        reason_masks=jnp.zeros(shape + (hsm_types.NUM_CARD_NOTES,), dtype=jnp.uint32),
        play_ready_masks=jnp.zeros(shape, dtype=jnp.uint32),
    )


def apply_records(
    projection: hsm_types.PromiseProjection,
    hand_card_ids: jax.Array,
    memberships: jax.Array,
    card_ids: jax.Array,
    identity_masks: jax.Array,
    reason_lanes: jax.Array,
    ready: jax.Array,
    omitted_card_ids: jax.Array | None = None,
    local_identity_masks: jax.Array | None = None,
) -> hsm_types.PromiseProjection:
    """Apply stored card meanings to the matching hand slots.

    Visit each record, find its card in the current hands, and apply it only to
    the observer variants listed in that record. Narrow the card's identities,
    add its note reasons, and mark ready Plays. Skip records for an omitted
    target card.

    Args:
        projection: Existing promise projection with hand fields [B, V, P, H].
        hand_card_ids: Current Stable Card IDs shaped [B, P, H].
        memberships: Applicable record memberships shaped [B, V, R].
        card_ids: Referenced Stable Card IDs shaped [B, R].
        identity_masks: Record identity restrictions shaped [B, R].
        reason_lanes: Boolean note-kind membership shaped [B, R, N].
        ready: Whether each record supplies immediate Play readiness, [B, R].
        omitted_card_ids: Optional Stable Card ID per game whose records are
            excluded from this projection.
        local_identity_masks: Optional grouped restrictions [B, V, R], leaving
            each record's own note identities separate.

    Returns:
        A new PromiseProjection with applicable domains intersected and promise,
        note, and ready masks accumulated; unrelated fields retain their values.
    """

    # Visit each record, find its card in the current hands, and apply it only to the
    # observer variants listed in that record.
    hands = hand_card_ids[:, None]

    def apply(
        index: int, current: hsm_types.PromiseProjection
    ) -> hsm_types.PromiseProjection:
        """Apply the current stored record to matching cards.

        Match the record's Stable Card ID to the hand arrays, leaving out the
        omitted target when supplied. For matching variants, intersect the
        allowed identities and add the useful-card flag, note reasons, and ready
        Play identities to the carried result.

        Args:
            index: Position in the ordered applicable-record list.
            current: Accumulated PromiseProjection on the captured hand
                coordinates.

        Returns:
            A new projection including this record's applicable identities and
            reasons.
        """

        # Match the record's Stable Card ID to the hand arrays, leaving out the omitted
        # target when supplied.
        row = index
        matches = hands == card_ids[:, row, None, None, None]
        if omitted_card_ids is not None:
            matches &= hands != omitted_card_ids[:, None, None, None]
        applies = memberships[:, :, row, None, None] & matches
        mask = identity_masks[:, row, None, None, None]
        restriction = (
            mask
            if local_identity_masks is None
            else local_identity_masks[:, :, row, None, None]
        )
        local = current.local_masks & jnp.where(
            applies, restriction, hsm_types.FULL_IDENTITY_MASK
        )
        contribution = jnp.where(
            applies[..., None] & reason_lanes[:, row, None, None, None, :],
            mask[..., None],
            jnp.uint32(0),
        )
        ready_mask = jnp.where(
            applies & ready[:, row, None, None, None], mask, jnp.uint32(0)
        )
        return hsm_types.PromiseProjection(
            local,
            current.promised | applies,
            current.prompt_eligible_masks,
            current.promise_minimums,
            current.reason_masks | contribution,
            current.play_ready_masks | ready_mask,
        )

    return apply_active_records(memberships, apply, projection)


def route_reason_lanes(kind: jax.Array, save_reasons: jax.Array) -> jax.Array:
    """Choose the card-note kinds named by each Route.

    Map Play, Prompt, and Finesse to their corresponding note kinds. For a Save,
    read its reason flags and select the five, two, or critical Save notes that
    those flags name.

    Args:
        kind: RouteKind values with arbitrary leading record coordinates.
        save_reasons: Packed Save reason flags on the same coordinates.

    Returns:
        Boolean membership with an appended CardNoteKind axis. Save records may
        contribute several Save lanes; unsupported kinds contribute no lanes.
    """

    # Map Play, Prompt, and Finesse to their corresponding note kinds.
    lanes = jnp.arange(hsm_types.NUM_CARD_NOTES, dtype=jnp.int8)
    note_kind = jnp.where(
        kind[..., None] == int(hsm_types.RouteKind.PLAY),
        lanes == int(hsm_types.CardNoteKind.PLAY),
        jnp.where(
            kind[..., None] == int(hsm_types.RouteKind.PROMPT),
            lanes == int(hsm_types.CardNoteKind.PROMPT),
            jnp.where(
                kind[..., None] == int(hsm_types.RouteKind.FINESSE),
                lanes == int(hsm_types.CardNoteKind.FINESSE),
                False,
            ),
        ),
    )
    save = kind[..., None] == int(hsm_types.RouteKind.SAVE)
    note_kind |= (
        save
        & (lanes == int(hsm_types.CardNoteKind.FIVE_SAVE))
        & (save_reasons[..., None] & hsm_types.SAVE_FIVE_FLAG != 0)
    )
    note_kind |= (
        save
        & (lanes == int(hsm_types.CardNoteKind.TWO_SAVE))
        & (save_reasons[..., None] & hsm_types.SAVE_TWO_FLAG != 0)
    )
    note_kind |= (
        save
        & (lanes == int(hsm_types.CardNoteKind.CRITICAL_SAVE))
        & (save_reasons[..., None] & hsm_types.SAVE_CRITICAL_FLAG != 0)
    )
    return note_kind


def route_focus_promises(
    state: hsm_types.HSMState,
    membership: jax.Array,
    projection: hsm_types.PromiseProjection,
    omitted_card_ids: jax.Array | None = None,
    local_identity_masks: jax.Array | None = None,
) -> hsm_types.PromiseProjection:
    """Add each Route's final meaning to its focus card.

    Read the final Play or Save kind and its reason flags, then apply the
    clue group's union to the focus in its listed variants, retaining each
    Route's separate note identities. Mark a Play as
    ready only when that Route has no remaining prerequisites.

    Args:
        state: Current focus cards, identity restrictions, and Route cursors.
        membership: Applicable Route memberships shaped [B, V, R].
        projection: Existing PromiseProjection with hand fields [B, V, P, H].
        omitted_card_ids: Optional Stable Card ID per game whose own notes to
            omit.
        local_identity_masks: Optional certified focus restrictions [B, V, R].

    Returns:
        A new projection with focus promises and reasons. Only a final Play
        whose prerequisites are complete contributes immediate Play readiness.
    """

    # Read the final Play or Save kind and its reason flags, then apply the clue group's
    # union to the focus in its listed variants, retaining each Route's separate note
    # identities.
    kind = state.route_final_kind & jnp.int8(hsm_types.ROUTE_KIND_MASK)
    waiting = state.route_cursor < state.route_prerequisite_count
    lanes = route_reason_lanes(kind, state.route_final_kind)
    if local_identity_masks is None:
        local_identity_masks = route_state.grouped_focus_masks(state, membership)
    return apply_records(
        projection,
        state.hand_card_ids,
        membership,
        state.route_focus_card_id,
        state.route_identity_mask,
        lanes,
        ~waiting & (kind == int(hsm_types.RouteKind.PLAY)),
        omitted_card_ids,
        local_identity_masks,
    )


def stage_candidate(state: hsm_types.HSMState, position: int) -> jax.Array:
    """Read the current candidate card for a prerequisite.

    Select the candidate list for the requested prerequisite position. Read each
    Route's saved candidate index, clip it to the list bounds, and return the
    card at that index.

    Args:
        state: Current Route candidate arrays and stored candidate indices.
        position: Scalar prerequisite index shared across Routes.

    Returns:
        Stable Card IDs shaped [B, R], with -1 when the selected stored slot is
        empty. This helper does not determine semantic candidate support.
    """

    # Select the candidate list for the requested prerequisite position.
    candidates = state.route_candidate_card_ids[:, :, position]
    index = state.route_candidate_indices[:, :, position]
    # Explicit clipping keeps every index valid, so missing-index fill is unnecessary.
    return jnp.take_along_axis(
        candidates,
        jnp.clip(index, 0, candidates.shape[2] - 1)[..., None],
        axis=2,
        mode="clip",
    )[..., 0]


def supplier_frame(
    state: hsm_types.HSMState,
    memberships: jax.Array,
    position: int,
    omitted_card_ids: jax.Array | None,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array | None]:
    """Gather the cards and remaining candidates for a prerequisite.

    Read the requested stage's candidate lists, counts, and current indices.
    Mark candidates that have not been passed over, repeat the current hands
    across observer variants, and repeat any omitted target ID on the same game
    and variant axes.

    Args:
        state: Current hands and Route candidates.
        memberships: Variant membership shaped [B, V, R], supplying variant
            width.
        position: Scalar prerequisite index shared across Routes.
        omitted_card_ids: Optional target Stable Card ID per game.

    Returns:
        A tuple (cards, retained, frame_cards, targets). Candidate IDs and
        retained flags are [B, R, H]; flattened hand IDs are [B, V, P*H];
        targets are [B, V], or None when no target is omitted.
    """

    # Read the requested stage's candidate lists, counts, and current indices.
    hands = state.hand_card_ids
    cards = state.route_candidate_card_ids[:, :, position]
    indices = state.route_candidate_indices[:, :, position]
    counts = state.route_candidate_counts[:, :, position]
    candidate_axis = jnp.arange(cards.shape[2], dtype=jnp.int8)
    omitted_targets = (
        None
        if omitted_card_ids is None
        else jnp.broadcast_to(omitted_card_ids[:, None], memberships.shape[:2])
    )
    frame_cards = jnp.broadcast_to(
        hands.reshape(hands.shape[0], 1, -1),
        (
            hands.shape[0],
            memberships.shape[1],
            hands.shape[1] * hands.shape[2],
        ),
    )

    retained = (candidate_axis >= indices[..., None]) & (
        candidate_axis < counts[..., None]
    )
    return cards, retained, frame_cards, omitted_targets
