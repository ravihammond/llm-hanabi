"""Authoritative observer-relative promise and card-note projection."""

from __future__ import annotations

import jax
import jax.numpy as jnp

from .perspective_state import _variant_membership
from .promise_constraints import apply_supplier_group
from .route_projection import RouteProjection, project_routes
from .route_state import gather_card_values  # noqa: F401 - shared semantic re-export
from .route_state import remaining_prerequisites
from .trash_semantics import trash_masks
from .types import (
    FULL_IDENTITY_MASK,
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


def _empty_promises(state: HSMState, variant_limit: int) -> _PromiseProjection:
    """Create neutral per-hand promise constraints."""

    shape = (state.hand_card_ids.shape[0], variant_limit) + state.hand_card_ids.shape[
        1:
    ]
    live = jnp.broadcast_to(state.hand_card_ids[:, None] >= 0, shape)
    return _PromiseProjection(
        local_masks=jnp.where(live, FULL_IDENTITY_MASK, jnp.uint32(0)),
        promised=jnp.zeros(shape, dtype=jnp.bool_),
        prompt_eligible_masks=jnp.full(shape, FULL_IDENTITY_MASK, dtype=jnp.uint32),
        promise_minimums=jnp.zeros(shape[:2] + (NUM_IDENTITIES,), dtype=jnp.int8),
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
    omitted_card_ids: jax.Array | None = None,
) -> _PromiseProjection:
    """Intersect constraints and OR reason masks for fixed-capacity records."""

    hands = hand_card_ids[:, None]

    def apply(row: int, current: _PromiseProjection) -> _PromiseProjection:
        """Conjoin one retained record and collect its public note reasons."""

        matches = hands == card_ids[:, row, None, None, None]
        if omitted_card_ids is not None:
            matches &= hands != omitted_card_ids[:, None, None, None]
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


def _route_reason_lanes(kind: jax.Array, save_reasons: jax.Array) -> jax.Array:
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
    note_kind |= (
        save
        & (lanes == int(CardNoteKind.FIVE_SAVE))
        & (save_reasons[..., None] & SAVE_FIVE_FLAG != 0)
    )
    note_kind |= (
        save
        & (lanes == int(CardNoteKind.TWO_SAVE))
        & (save_reasons[..., None] & SAVE_TWO_FLAG != 0)
    )
    note_kind |= (
        save
        & (lanes == int(CardNoteKind.CRITICAL_SAVE))
        & (save_reasons[..., None] & SAVE_CRITICAL_FLAG != 0)
    )
    return note_kind


def _route_focus_promises(
    state: HSMState,
    membership: jax.Array,
    projection: _PromiseProjection,
    omitted_card_ids: jax.Array | None = None,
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
        omitted_card_ids,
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


def _apply_supplier_records(
    state: HSMState,
    memberships: jax.Array,
    stage_active: jax.Array,
    position: int,
    projection: _PromiseProjection,
    omitted_card_ids: jax.Array | None = None,
) -> _PromiseProjection:
    """Compile supplier groups as packed eligibility and lower bounds."""

    hands = state.hand_card_ids
    cards = state.route_candidate_card_ids[:, :, position]
    indices = state.route_candidate_indices[:, :, position]
    counts = state.route_candidate_counts[:, :, position]
    candidate_axis = jnp.arange(cards.shape[2], dtype=jnp.int8)

    def apply(row: int, current: _PromiseProjection) -> _PromiseProjection:
        """Conjoin one eligible supplier group without identifying a candidate."""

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
        promised, eligible, minimums, _ = apply_supplier_group(
            current.promised.reshape(frame_cards.shape),
            current.prompt_eligible_masks.reshape(frame_cards.shape),
            current.promise_minimums,
            frame_cards,
            candidate_cards,
            candidate_valid,
            jnp.broadcast_to(required[:, None], active.shape),
            active,
            kinds=state.route_prerequisite_kinds[:, row, position, None],
            omitted_card_ids=(
                None
                if omitted_card_ids is None
                else jnp.broadcast_to(omitted_card_ids[:, None], active.shape)
            ),
        )
        return current.replace(
            promised=promised.reshape(current.promised.shape),
            prompt_eligible_masks=eligible.reshape(current.prompt_eligible_masks.shape),
            promise_minimums=minimums,
        )

    return jax.lax.fori_loop(0, cards.shape[1], apply, projection)


def _route_prerequisite_promises(
    state: HSMState,
    membership: jax.Array,
    projection: _PromiseProjection,
    omitted_card_ids: jax.Array | None = None,
) -> _PromiseProjection:
    """Apply every remaining Finesse and eligible supplier prerequisite."""

    positions = jnp.arange(state.route_candidate_indices.shape[2], dtype=jnp.int8)

    def apply(position: int, current: _PromiseProjection) -> _PromiseProjection:
        """Apply Finesse records and shared supplier constraints at one stage."""

        remaining = remaining_prerequisites(state)[:, :, position]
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
            omitted_card_ids,
        )
        return _apply_supplier_records(
            state, membership, remaining, position, current, omitted_card_ids
        )

    return jax.lax.fori_loop(0, positions.shape[0], apply, projection)


def compile_promises(
    state: HSMState,
    variant_limit: int,
    omitted_card_ids: jax.Array | None = None,
) -> _PromiseProjection:
    """Compile trusted records, optionally omitting one card's own meanings."""

    projection = _empty_promises(state, variant_limit)
    fact_membership = _variant_membership(state.good_touch_variant_bits, variant_limit)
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
        omitted_card_ids,
    )
    route_membership = _variant_membership(state.route_variant_bits, variant_limit)
    projection = _route_focus_promises(
        state, route_membership, projection, omitted_card_ids
    )
    projection = _route_prerequisite_promises(
        state, route_membership, projection, omitted_card_ids
    )
    return projection.replace(
        local_masks=projection.local_masks
        & jnp.where(
            projection.promised,
            projection.prompt_eligible_masks,
            FULL_IDENTITY_MASK,
        )
    )


def condition_card_notes(
    raw: _PromiseProjection,
    *,
    grounded_masks: jax.Array,
    semantic_identity_masks: jax.Array,
    trash_identity_masks: jax.Array,
    active: jax.Array,
    routes: RouteProjection,
    redundancy_masks: tuple[jax.Array, jax.Array] | None = None,
) -> _CardNoteProjection:
    """Condition raw meanings and derive card-specific Trash."""

    possible, useful = (
        (jnp.zeros_like(grounded_masks), jnp.zeros_like(grounded_masks))
        if redundancy_masks is None
        else redundancy_masks
    )
    possible = jnp.where(active[..., None], possible, jnp.uint32(0))
    useful = jnp.where(active[..., None], useful, jnp.uint32(0))
    convention_enabled = active[..., None, None]
    reasons = jnp.where(
        convention_enabled,
        raw.reason_masks & semantic_identity_masks[..., None],
        jnp.uint32(0),
    )
    meanings = slice(int(CardNoteKind.PLAY), int(CardNoteKind.FINESSE) + 1)
    reasons = reasons.at[..., meanings].set(
        reasons[..., meanings]
        | jnp.where(
            convention_enabled,
            routes.meanings & semantic_identity_masks[..., None],
            jnp.uint32(0),
        )
    )
    reasons = reasons.at[..., int(CardNoteKind.GROUNDED)].set(grounded_masks)
    reasons = reasons.at[..., int(CardNoteKind.TRASH)].set(
        trash_masks(grounded_masks, trash_identity_masks[..., None], possible, useful)
    )
    return _CardNoteProjection(
        masks=reasons,
        ready_masks=jnp.where(
            convention_enabled,
            routes.ready_masks.at[..., 0].set(raw.play_ready_masks)
            & semantic_identity_masks[..., None],
            jnp.uint32(0),
        ),
        redundancy_possible_masks=possible,
        redundancy_useful_masks=useful,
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
    routes = project_routes(state, semantic_identity_masks)
    return condition_card_notes(
        raw,
        grounded_masks=grounded_masks,
        semantic_identity_masks=semantic_identity_masks,
        trash_identity_masks=trash_identity_masks,
        active=active,
        routes=routes,
    )
