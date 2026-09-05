"""Authoritative observer-relative promise and card-note projection."""

from __future__ import annotations

import jax
import jax.numpy as jnp

from .perspective_state import _variant_membership
from .promise_constraints import apply_prompt_group
from .route_state import card_owner_and_slot
from .types import (
    FULL_IDENTITY_MASK,
    MAX_CARDS,
    NUM_CARD_NOTES,
    NUM_IDENTITIES,
    ROUTE_KIND_MASK,
    SAVE_CRITICAL_FLAG,
    SAVE_FIVE_FLAG,
    SAVE_TWO_FLAG,
    CardNoteKind,
    HSMState,
    RouteKind,
    _CardNoteProjection,
    _PromiseProjection,
)


def gather_card_values(
    hand_card_ids: jax.Array,
    values: jax.Array,
    card_ids: jax.Array,
) -> jax.Array:
    """Gather owner/slot values for arbitrary Stable Card IDs."""

    owner, slot = card_owner_and_slot(hand_card_ids)
    batch = jnp.arange(values.shape[0], dtype=jnp.int32).reshape(
        (values.shape[0],) + (1,) * (card_ids.ndim - 1)
    )
    safe_cards = jnp.clip(card_ids, 0, MAX_CARDS - 1)
    selected_owner = owner[batch, safe_cards]
    selected_slot = slot[batch, safe_cards]
    gathered = values[
        batch,
        jnp.clip(selected_owner, 0, values.shape[1] - 1),
        jnp.clip(selected_slot, 0, values.shape[2] - 1),
    ]
    valid = (card_ids >= 0) & (selected_owner >= 0) & (selected_slot >= 0)
    valid = valid.reshape(valid.shape + (1,) * (gathered.ndim - valid.ndim))
    return jnp.where(valid, gathered, jnp.zeros((), gathered.dtype))


def _empty_promises(state: HSMState, variant_limit: int) -> _PromiseProjection:
    """Create neutral per-hand promise constraints."""

    shape = (state.hand_card_ids.shape[0], variant_limit) + state.hand_card_ids.shape[1:]
    live = jnp.broadcast_to(state.hand_card_ids[:, None] >= 0, shape)
    return _PromiseProjection(
        local_masks=jnp.where(live, FULL_IDENTITY_MASK, jnp.uint32(0)),
        promised=jnp.zeros(shape, dtype=jnp.bool_),
        prompt_eligible_masks=jnp.full(shape, FULL_IDENTITY_MASK, dtype=jnp.uint32),
        promise_minimums=jnp.zeros(
            shape[:2] + (NUM_IDENTITIES,), dtype=jnp.int8
        ),
        reason_masks=jnp.zeros(shape + (NUM_CARD_NOTES,), dtype=jnp.uint32),
        play_ready_masks=jnp.zeros(shape, dtype=jnp.uint32),
    )


def _apply_records(
    projection: _PromiseProjection,
    hand_card_ids: jax.Array,
    memberships: jax.Array,
    card_ids: jax.Array,
    identity_masks: jax.Array,
    reason_lanes: jax.Array,
    ready: jax.Array,
) -> _PromiseProjection:
    """Intersect constraints and OR reason masks for fixed-capacity records."""

    hands = hand_card_ids[:, None]

    def apply(row: int, current: _PromiseProjection) -> _PromiseProjection:
        matches = hands == card_ids[:, row, None, None, None]
        applies = memberships[:, :, row, None, None] & matches
        mask = identity_masks[:, row, None, None, None]
        local = current.local_masks & jnp.where(applies, mask, FULL_IDENTITY_MASK)
        contribution = jnp.where(
            applies[..., None] & reason_lanes[:, row, None, None, None, :],
            mask[..., None],
            jnp.uint32(0),
        )
        ready_mask = jnp.where(
            applies & ready[:, row, None, None, None], mask, jnp.uint32(0)
        )
        return _PromiseProjection(
            local,
            current.promised | applies,
            current.prompt_eligible_masks,
            current.promise_minimums,
            current.reason_masks | contribution,
            current.play_ready_masks | ready_mask,
        )

    return jax.lax.fori_loop(0, card_ids.shape[1], apply, projection)


def _route_reason_lanes(
    kind: jax.Array, save_reasons: jax.Array
) -> jax.Array:
    """Map compact Route kinds and flags onto public note lanes."""

    lanes = jnp.arange(NUM_CARD_NOTES, dtype=jnp.int8)
    note_kind = jnp.where(
        kind[..., None] == int(RouteKind.PLAY),
        lanes == int(CardNoteKind.PLAY),
        jnp.where(
            kind[..., None] == int(RouteKind.PROMPT),
            lanes == int(CardNoteKind.PROMPT),
            jnp.where(
                kind[..., None] == int(RouteKind.FINESSE),
                lanes == int(CardNoteKind.FINESSE),
                False,
            ),
        ),
    )
    save = kind[..., None] == int(RouteKind.SAVE)
    note_kind |= save & (lanes == int(CardNoteKind.FIVE_SAVE)) & (
        save_reasons[..., None] & SAVE_FIVE_FLAG != 0
    )
    note_kind |= save & (lanes == int(CardNoteKind.TWO_SAVE)) & (
        save_reasons[..., None] & SAVE_TWO_FLAG != 0
    )
    note_kind |= save & (lanes == int(CardNoteKind.CRITICAL_SAVE)) & (
        save_reasons[..., None] & SAVE_CRITICAL_FLAG != 0
    )
    return note_kind


def _route_focus_promises(
    state: HSMState,
    membership: jax.Array,
    projection: _PromiseProjection,
) -> _PromiseProjection:
    """Apply final Play and Save obligations, including waiting focus."""

    kind = state.route_final_kind & jnp.int8(ROUTE_KIND_MASK)
    waiting = state.route_cursor < state.route_prerequisite_count
    lanes = _route_reason_lanes(kind, state.route_final_kind)
    return _apply_records(
        projection,
        state.hand_card_ids,
        membership,
        state.route_focus_card_id,
        state.route_identity_mask,
        lanes,
        ~waiting & (kind == int(RouteKind.PLAY)),
    )


def _stage_candidate(state: HSMState, position: int) -> jax.Array:
    """Gather the currently retained candidate for one Route stage."""

    candidates = state.route_candidate_card_ids[:, :, position]
    index = state.route_candidate_indices[:, :, position]
    return jnp.take_along_axis(
        candidates,
        jnp.clip(index, 0, candidates.shape[2] - 1)[..., None],
        axis=2,
    )[..., 0]


def _apply_prompt_records(
    state: HSMState,
    memberships: jax.Array,
    stage_active: jax.Array,
    position: int,
    projection: _PromiseProjection,
) -> _PromiseProjection:
    """Compile ordered Prompt groups as packed eligibility and lower bounds."""

    hands = state.hand_card_ids
    cards = state.route_candidate_card_ids[:, :, position]
    indices = state.route_candidate_indices[:, :, position]
    counts = state.route_candidate_counts[:, :, position]
    candidate_axis = jnp.arange(cards.shape[2], dtype=jnp.int8)

    def apply(row: int, current: _PromiseProjection) -> _PromiseProjection:
        retained = (candidate_axis >= indices[:, row, None]) & (
            candidate_axis < counts[:, row, None]
        )
        frame_cards = jnp.broadcast_to(
            hands.reshape(hands.shape[0], 1, -1),
            (hands.shape[0], memberships.shape[1], hands.shape[1] * hands.shape[2]),
        )
        candidate_cards = jnp.broadcast_to(
            cards[:, row, None],
            (cards.shape[0], memberships.shape[1], cards.shape[2]),
        )
        candidate_valid = jnp.broadcast_to(retained[:, None], candidate_cards.shape)
        active = memberships[:, :, row] & stage_active[:, row, None]
        required = state.route_prerequisite_identity_masks[:, row, position]
        promised, eligible, minimums = apply_prompt_group(
            current.promised.reshape(frame_cards.shape),
            current.prompt_eligible_masks.reshape(frame_cards.shape),
            current.promise_minimums,
            frame_cards,
            candidate_cards,
            candidate_valid,
            jnp.broadcast_to(required[:, None], active.shape),
            active,
        )
        return current.replace(
            promised=promised.reshape(current.promised.shape),
            prompt_eligible_masks=eligible.reshape(
                current.prompt_eligible_masks.shape
            ),
            promise_minimums=minimums,
        )

    return jax.lax.fori_loop(0, cards.shape[1], apply, projection)


def _route_prerequisite_promises(
    state: HSMState,
    membership: jax.Array,
    projection: _PromiseProjection,
) -> _PromiseProjection:
    """Apply every remaining Finesse and Prompt Route prerequisite."""

    positions = jnp.arange(state.route_candidate_indices.shape[2], dtype=jnp.int8)

    def apply(position: int, current: _PromiseProjection) -> _PromiseProjection:
        remaining = (position >= state.route_cursor) & (
            position < state.route_prerequisite_count
        )
        kind = state.route_prerequisite_kinds[:, :, position]
        finesse = remaining & (kind == int(RouteKind.FINESSE))
        current_stage = position == state.route_cursor
        lanes = jnp.broadcast_to(
            jnp.arange(NUM_CARD_NOTES) == int(CardNoteKind.FINESSE),
            kind.shape + (NUM_CARD_NOTES,),
        )
        current = _apply_records(
            current,
            state.hand_card_ids,
            membership & finesse[:, None],
            _stage_candidate(state, position),
            state.route_prerequisite_identity_masks[:, :, position],
            lanes & current_stage[..., None],
            jnp.zeros_like(kind, dtype=jnp.bool_),
        )
        prompt = remaining & (kind == int(RouteKind.PROMPT))
        return _apply_prompt_records(state, membership, prompt, position, current)

    return jax.lax.fori_loop(0, positions.shape[0], apply, projection)


def compile_promises(state: HSMState, variant_limit: int) -> _PromiseProjection:
    """Compile every trusted Good-Touch fact and active Route exactly once."""

    projection = _empty_promises(state, variant_limit)
    fact_membership = _variant_membership(
        state.good_touch_variant_bits, variant_limit
    )
    fact_lanes = jnp.arange(NUM_CARD_NOTES) == int(CardNoteKind.GOOD_TOUCH)
    fact_lanes = jnp.broadcast_to(
        fact_lanes, state.good_touch_card_id.shape + (NUM_CARD_NOTES,)
    )
    projection = _apply_records(
        projection,
        state.hand_card_ids,
        fact_membership,
        state.good_touch_card_id,
        state.good_touch_identity_mask,
        fact_lanes,
        jnp.zeros_like(state.good_touch_card_id, dtype=jnp.bool_),
    )
    route_membership = _variant_membership(state.route_variant_bits, variant_limit)
    projection = _route_focus_promises(state, route_membership, projection)
    projection = _route_prerequisite_promises(
        state, route_membership, projection
    )
    return projection.replace(
        local_masks=projection.local_masks
        & jnp.where(
            projection.promised,
            projection.prompt_eligible_masks,
            FULL_IDENTITY_MASK,
        )
    )


def effective_route_indices(
    state: HSMState, semantic_identity_masks: jax.Array, variant_limit: int
) -> jax.Array:
    """Choose each variant's first remaining Prompt candidate supporting q."""

    batch_size, variants = semantic_identity_masks.shape[:2]
    route_count = state.route_variant_bits.shape[1]
    cursor = jnp.clip(
        state.route_cursor.astype(jnp.int32), 0, state.route_prerequisite_count.shape[1] - 1
    )
    cards = jnp.take_along_axis(
        state.route_candidate_card_ids, cursor[..., None, None], axis=2
    )[..., 0, :]
    stored = jnp.take_along_axis(
        state.route_candidate_indices, cursor[..., None], axis=2
    )[..., 0]
    count = jnp.take_along_axis(
        state.route_candidate_counts, cursor[..., None], axis=2
    )[..., 0]
    required = jnp.take_along_axis(
        state.route_prerequisite_identity_masks, cursor[..., None], axis=2
    )[..., 0]
    kind = jnp.take_along_axis(
        state.route_prerequisite_kinds, cursor[..., None], axis=2
    )[..., 0]
    flat_hands = jnp.broadcast_to(
        state.hand_card_ids[:, None], (batch_size, variants) + state.hand_card_ids.shape[1:]
    ).reshape(batch_size * variants, *state.hand_card_ids.shape[1:])
    flat_cards = jnp.broadcast_to(cards[:, None], (batch_size, variants, route_count, cards.shape[2]))
    support = gather_card_values(
        flat_hands,
        semantic_identity_masks.reshape(
            batch_size * variants, *semantic_identity_masks.shape[2:]
        ),
        flat_cards.reshape(batch_size * variants, route_count, cards.shape[2]),
    ).reshape(batch_size, variants, route_count, cards.shape[2])
    positions = jnp.arange(cards.shape[2], dtype=jnp.int8)
    valid = (positions >= stored[..., None]) & (positions < count[..., None])
    valid = valid[:, None] & ((support & required[:, None, :, None]) != 0)
    first = jnp.min(jnp.where(valid, positions, cards.shape[2]), axis=3)
    prompt = kind == int(RouteKind.PROMPT)
    return jnp.where(
        prompt[:, None] & (first < cards.shape[2]), first, stored[:, None]
    ).astype(jnp.int8)


def _prompt_reason_masks(
    state: HSMState, effective_indices: jax.Array, variant_limit: int
) -> jax.Array:
    """Attach Prompt meaning only to each variant's effective candidate."""

    batch_size, variants = effective_indices.shape[:2]
    cursor = jnp.clip(
        state.route_cursor.astype(jnp.int32), 0, state.route_prerequisite_count.shape[1] - 1
    )
    cards = jnp.take_along_axis(
        state.route_candidate_card_ids, cursor[..., None, None], axis=2
    )[..., 0, :]
    variant_cards = jnp.broadcast_to(
        cards[:, None], (batch_size, variants) + cards.shape[1:]
    )
    selected = jnp.take_along_axis(
        variant_cards,
        jnp.clip(effective_indices, 0, cards.shape[2] - 1)[..., None],
        axis=3,
    )[..., 0]
    required = jnp.take_along_axis(
        state.route_prerequisite_identity_masks, cursor[..., None], axis=2
    )[..., 0]
    kind = jnp.take_along_axis(
        state.route_prerequisite_kinds, cursor[..., None], axis=2
    )[..., 0]
    membership = _variant_membership(state.route_variant_bits, variant_limit)
    hands = state.hand_card_ids[:, None]
    result = jnp.zeros(
        (batch_size, variants) + state.hand_card_ids.shape[1:], dtype=jnp.uint32
    )

    def apply(row: int, current: jax.Array) -> jax.Array:
        active = membership[:, :, row] & (kind[:, row, None] == int(RouteKind.PROMPT))
        matches = hands == selected[:, :, row, None, None]
        return current | jnp.where(
            active[..., None, None] & matches,
            required[:, None, row, None, None],
            jnp.uint32(0),
        )

    return jax.lax.fori_loop(0, state.route_variant_bits.shape[1], apply, result)


def condition_card_notes(
    raw: _PromiseProjection,
    *,
    grounded_masks: jax.Array,
    semantic_identity_masks: jax.Array,
    trash_identity_masks: jax.Array,
    active: jax.Array,
    prompt_reason_masks: jax.Array | None = None,
    duplicate_identity_masks: jax.Array | None = None,
) -> _CardNoteProjection:
    """Condition raw meanings and derive card-specific Trash."""

    physical_trash = grounded_masks & trash_identity_masks[..., None]
    eligible = grounded_masks & raw.local_masks
    convention_trash = jnp.where(
        raw.promised,
        eligible & ~semantic_identity_masks & ~physical_trash,
        jnp.uint32(0),
    )
    if duplicate_identity_masks is not None:
        convention_trash |= grounded_masks & duplicate_identity_masks
    convention_enabled = active[..., None, None]
    reasons = jnp.where(
        convention_enabled,
        raw.reason_masks & semantic_identity_masks[..., None],
        jnp.uint32(0),
    )
    if prompt_reason_masks is not None:
        reasons = reasons.at[..., int(CardNoteKind.PROMPT)].set(
            reasons[..., int(CardNoteKind.PROMPT)]
            | (prompt_reason_masks & semantic_identity_masks)
        )
    reasons = reasons.at[..., int(CardNoteKind.GROUNDED)].set(grounded_masks)
    reasons = reasons.at[..., int(CardNoteKind.TRASH)].set(
        physical_trash
        | jnp.where(active[..., None], convention_trash, jnp.uint32(0))
    )
    return _CardNoteProjection(
        masks=reasons,
        play_ready=jnp.where(
            active[..., None],
            raw.play_ready_masks & semantic_identity_masks,
            jnp.uint32(0),
        ),
    )


def project_card_notes(
    state: HSMState,
    *,
    grounded_masks: jax.Array,
    semantic_identity_masks: jax.Array,
    trash_identity_masks: jax.Array,
    hand_card_ids: jax.Array,
    active: jax.Array,
    variant_limit: int,
) -> _CardNoteProjection:
    """Project notes directly for focused tests and narrow consumers."""

    del hand_card_ids
    raw = compile_promises(state, variant_limit)
    indices = effective_route_indices(state, semantic_identity_masks, variant_limit)
    return condition_card_notes(
        raw,
        grounded_masks=grounded_masks,
        semantic_identity_masks=semantic_identity_masks,
        trash_identity_masks=trash_identity_masks,
        active=active,
        prompt_reason_masks=_prompt_reason_masks(state, indices, variant_limit),
    )
