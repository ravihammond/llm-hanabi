# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Read stored meanings and turn them into card notes.

Use compile_promises to collect the identity restrictions attached to cards,
then condition_card_notes to keep identities supported by the current card
assignments. project_card_notes does both steps when no separate duplicate
comparison is needed. Shapes use B games, V variants, P players, H hand slots, R
records, and N note kinds; state is unchanged.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from obl.obl_train.conventions.h_group import hsm_types
from obl.obl_train.conventions.h_group import observer_state
from obl.obl_train.conventions.h_group import promise_constraints
from obl.obl_train.conventions.h_group import route_projection
from obl.obl_train.conventions.h_group import route_state
from obl.obl_train.conventions.h_group import trash_semantics


def _empty_promises(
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
    shape = (
        state.hand_card_ids.shape[0],
        variant_limit,
    ) + state.hand_card_ids.shape[1:]
    live = jnp.broadcast_to(state.hand_card_ids[:, None] >= 0, shape)
    return hsm_types.PromiseProjection(
        local_masks=jnp.where(
            live, hsm_types.FULL_IDENTITY_MASK, jnp.uint32(0)
        ),
        promised=jnp.zeros(shape, dtype=jnp.bool_),
        prompt_eligible_masks=jnp.full(
            shape, hsm_types.FULL_IDENTITY_MASK, dtype=jnp.uint32
        ),
        promise_minimums=jnp.zeros(
            shape[:2] + (hsm_types.NUM_IDENTITIES,), dtype=jnp.int8
        ),
        reason_masks=jnp.zeros(
            shape + (hsm_types.NUM_CARD_NOTES,), dtype=jnp.uint32
        ),
        play_ready_masks=jnp.zeros(shape, dtype=jnp.uint32),
    )


def _apply_records(
    projection: hsm_types.PromiseProjection,
    hand_card_ids: jax.Array,
    memberships: jax.Array,
    card_ids: jax.Array,
    identity_masks: jax.Array,
    reason_lanes: jax.Array,
    ready: jax.Array,
    omitted_card_ids: jax.Array | None = None,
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

    Returns:
        A new PromiseProjection with applicable domains intersected and promise,
        note, and ready masks accumulated; unrelated fields retain their values.
    """
    hands = hand_card_ids[:, None]

    def apply(
        row: int, current: hsm_types.PromiseProjection
    ) -> hsm_types.PromiseProjection:
        """Apply the current stored record to matching cards.

        Match the record's Stable Card ID to the hand arrays, leaving out the
        omitted target when supplied. For matching variants, intersect the
        allowed identities and add the useful-card flag, note reasons, and ready
        Play identities to the carried result.

        Args:
            row: Scalar retained-record index.
            current: Accumulated PromiseProjection on the captured hand
                coordinates.

        Returns:
            A new projection including this record's applicable identities and
            reasons.
        """
        matches = hands == card_ids[:, row, None, None, None]
        if omitted_card_ids is not None:
            matches &= hands != omitted_card_ids[:, None, None, None]
        applies = memberships[:, :, row, None, None] & matches
        mask = identity_masks[:, row, None, None, None]
        local = current.local_masks & jnp.where(
            applies, mask, hsm_types.FULL_IDENTITY_MASK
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

    return jax.lax.fori_loop(0, card_ids.shape[1], apply, projection)


def _route_reason_lanes(kind: jax.Array, save_reasons: jax.Array) -> jax.Array:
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


def _route_focus_promises(
    state: hsm_types.HSMState,
    membership: jax.Array,
    projection: hsm_types.PromiseProjection,
    omitted_card_ids: jax.Array | None = None,
) -> hsm_types.PromiseProjection:
    """Add each Route's final meaning to its focus card.

    Read the final Play or Save kind and its reason flags, then apply the
    Route's identity mask to the focus in its listed variants. Mark a Play as
    ready only when that Route has no remaining prerequisites.

    Args:
        state: Current focus cards, identity restrictions, and Route cursors.
        membership: Applicable Route memberships shaped [B, V, R].
        projection: Existing PromiseProjection with hand fields [B, V, P, H].
        omitted_card_ids: Optional Stable Card ID per game whose own notes to
            omit.

    Returns:
        A new projection with focus promises and reasons. Only a final Play
        whose prerequisites are complete contributes immediate Play readiness.
    """
    kind = state.route_final_kind & jnp.int8(hsm_types.ROUTE_KIND_MASK)
    waiting = state.route_cursor < state.route_prerequisite_count
    lanes = _route_reason_lanes(kind, state.route_final_kind)
    return _apply_records(
        projection,
        state.hand_card_ids,
        membership,
        state.route_focus_card_id,
        state.route_identity_mask,
        lanes,
        ~waiting & (kind == int(hsm_types.RouteKind.PLAY)),
        omitted_card_ids,
    )


def _stage_candidate(state: hsm_types.HSMState, position: int) -> jax.Array:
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
    candidates = state.route_candidate_card_ids[:, :, position]
    index = state.route_candidate_indices[:, :, position]
    return jnp.take_along_axis(
        candidates,
        jnp.clip(index, 0, candidates.shape[2] - 1)[..., None],
        axis=2,
    )[..., 0]


def _supplier_frame(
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


def _apply_supplier_records(
    state: hsm_types.HSMState,
    memberships: jax.Array,
    stage_active: jax.Array,
    position: int,
    projection: hsm_types.PromiseProjection,
    omitted_card_ids: jax.Array | None = None,
) -> hsm_types.PromiseProjection:
    """Apply each Route's supplier requirement at one stage.

    Read the remaining candidates for the stage, then visit each stored Route.
    For its active observer memberships, apply the shared Prompt or established
    Play rule to the useful-card flags, eligible identities, and required copy
    counts.

    Args:
        state: Current Route prerequisite roles, candidates, and identities.
        memberships: Applicable Route memberships shaped [B, V, R].
        stage_active: Remaining-stage flags shaped [B, R].
        position: Scalar prerequisite index shared across Routes.
        projection: Existing PromiseProjection with hand fields [B, V, P, H].
        omitted_card_ids: Optional target Stable Card ID per game.

    Returns:
        A new projection with supplier promise flags, eligible identity masks,
        and lower bounds updated; candidate alternatives stay disjunctive.
    """
    cards, retained, frame_cards, omitted_targets = _supplier_frame(
        state, memberships, position, omitted_card_ids
    )

    def apply(
        row: int, current: hsm_types.PromiseProjection
    ) -> hsm_types.PromiseProjection:
        """Add one Route's supplier rule to the carried promises.

        Repeat this Route's remaining candidates across variants and select the
        memberships where its stage still applies. Call the shared supplier
        rule, then reshape the updated card flags and identity masks back to the
        hand layout.

        Args:
            row: Scalar stored-Route index.
            current: Accumulated PromiseProjection on the captured hand
                coordinates.

        Returns:
            A new projection with this group's promise, eligibility, and count
            bounds.
        """
        candidate_cards = jnp.broadcast_to(
            cards[:, row, None],
            (cards.shape[0], memberships.shape[1], cards.shape[2]),
        )
        candidate_valid = jnp.broadcast_to(
            retained[:, row, None], candidate_cards.shape
        )
        active = memberships[:, :, row] & stage_active[:, row, None]
        required = state.route_prerequisite_identity_masks[:, row, position]
        promised, eligible, minimums, _ = (
            promise_constraints.apply_supplier_group(
                current.promised.reshape(frame_cards.shape),
                current.prompt_eligible_masks.reshape(frame_cards.shape),
                current.promise_minimums,
                frame_cards,
                candidate_cards,
                candidate_valid,
                jnp.broadcast_to(required[:, None], active.shape),
                active,
                kinds=state.route_prerequisite_kinds[:, row, position, None],
                omitted_card_ids=omitted_targets,
            )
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
    state: hsm_types.HSMState,
    membership: jax.Array,
    projection: hsm_types.PromiseProjection,
    omitted_card_ids: jax.Array | None = None,
) -> hsm_types.PromiseProjection:
    """Add the requirements of every unfinished Route stage.

    Visit each prerequisite position. Apply a Finesse's required identities to
    its current candidate, showing a Finesse note only for the current stage.
    Then apply the Prompt or established Play supplier rules for the remaining
    stage.

    Args:
        state: Current Route cursors, candidates, identities, and roles.
        membership: Applicable Route memberships shaped [B, V, R].
        projection: Existing PromiseProjection with hand fields [B, V, P, H].
        omitted_card_ids: Optional target Stable Card ID per game.

    Returns:
        A new projection after every remaining prerequisite position. Waiting
        Finesse restrictions are retained, while Finesse note reasons require
        the current stage; supplier groups retain their disjunctive constraints.
    """
    positions = jnp.arange(
        state.route_candidate_indices.shape[2], dtype=jnp.int8
    )

    def apply(
        position: int, current: hsm_types.PromiseProjection
    ) -> hsm_types.PromiseProjection:
        """Apply Finesse and supplier rules for one prerequisite position.

        Find the Routes that still need this stage and read its kind. Add the
        Finesse card restriction and any current-stage Finesse note, then update
        the supplier groups for the same stage and return the new promise
        arrays.

        Args:
            position: Scalar prerequisite index visited by the fixed-bound loop.
            current: Accumulated PromiseProjection for the captured state.

        Returns:
            A new projection including applicable constraints at this position.
        """
        remaining = route_state.remaining_prerequisites(state)[:, :, position]
        kind = state.route_prerequisite_kinds[:, :, position]
        finesse = remaining & (kind == int(hsm_types.RouteKind.FINESSE))
        current_stage = position == state.route_cursor
        lanes = jnp.broadcast_to(
            jnp.arange(hsm_types.NUM_CARD_NOTES)
            == int(hsm_types.CardNoteKind.FINESSE),
            kind.shape + (hsm_types.NUM_CARD_NOTES,),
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
    state: hsm_types.HSMState,
    variant_limit: int,
    omitted_card_ids: jax.Array | None = None,
) -> hsm_types.PromiseProjection:
    """Collect the card restrictions from Good Touch facts and Routes.

    Start with empty promise arrays, apply the stored Good Touch records, then
    add Route focus and prerequisite meanings. Finally, restrict promised useful
    cards to their eligible supplier identities. The state and its stored
    records are not changed.

    Args:
        state: Current hands, Good Touch facts, Route memberships, and cursors.
        variant_limit: Number V of leading observer variants to include.
        omitted_card_ids: Optional Stable Card ID per game whose own meanings
            are omitted; negative IDs select no present target.

    Returns:
        A PromiseProjection with hand fields [B, V, P, H], note reasons [B, V,
        P, H, N], and useful-copy lower bounds [B, V, 25]. Omitting a target
        also removes a supplier-group lower bound containing that target while
        retaining other suppliers' usefulness. Guards are applied later.
    """
    projection = _empty_promises(state, variant_limit)
    fact_membership = observer_state.variant_membership(
        state.good_touch_variant_bits, variant_limit
    )
    fact_lanes = jnp.arange(hsm_types.NUM_CARD_NOTES) == int(
        hsm_types.CardNoteKind.GOOD_TOUCH
    )
    fact_lanes = jnp.broadcast_to(
        fact_lanes, state.good_touch_card_id.shape + (hsm_types.NUM_CARD_NOTES,)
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
    route_membership = observer_state.variant_membership(
        state.route_variant_bits, variant_limit
    )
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
            hsm_types.FULL_IDENTITY_MASK,
        )
    )


def _redundancy_support(
    grounded_masks: jax.Array,
    active: jax.Array,
    redundancy_masks: tuple[jax.Array, jax.Array] | None,
) -> tuple[jax.Array, jax.Array]:
    """Return duplicate-check support for active hand views.

    Use the supplied possible and useful identity masks, or make zero masks when
    no duplicate comparison was supplied. Clear both masks for inactive views
    before returning them to the card-note calculation.

    Args:
        grounded_masks: Grounded hand masks supplying output shape [B, V, P, H].
        active: Feasible convention-frame flags shaped [B, V, P].
        redundancy_masks: Optional (ordinary, useful) masks on hand coordinates.

    Returns:
        A tuple (ordinary, useful), with inactive frames zeroed. Missing
        comparison data supplies two all-zero masks and therefore adds no
        convention Trash.
    """
    possible, useful = (
        (jnp.zeros_like(grounded_masks), jnp.zeros_like(grounded_masks))
        if redundancy_masks is None
        else redundancy_masks
    )
    possible = jnp.where(active[..., None], possible, jnp.uint32(0))
    useful = jnp.where(active[..., None], useful, jnp.uint32(0))
    return possible, useful


def condition_card_notes(
    raw: hsm_types.PromiseProjection,
    *,
    grounded_masks: jax.Array,
    semantic_identity_masks: jax.Array,
    trash_identity_masks: jax.Array,
    active: jax.Array,
    routes: route_projection.RouteProjection,
    redundancy_masks: tuple[jax.Array, jax.Array] | None = None,
) -> hsm_types.CardNoteProjection:
    """Combine stored meanings with the card identities still possible.

    Keep each meaning only where its identity is supported, then add current
    Route meanings and the Grounded and Trash notes. Clear convention meanings
    and readiness for inactive views. Return note masks, ready
    Play/Prompt/Finesse masks, and the duplicate-check support.

    Args:
        raw: Compiled promises with hand fields [B, V, P, H].
        grounded_masks: Literal Grounded masks on those hand coordinates.
        semantic_identity_masks: Trusted support on the same coordinates.
        trash_identity_masks: Public Trash masks broadcastable to [B, V, P].
        active: Feasible convention-frame flags shaped [B, V, P].
        routes: Retained connection meanings and readiness for the same hands.
        redundancy_masks: Optional (ordinary, useful) comparison support, each
            [B, V, P, H], from target-omitted constraints.

    Returns:
        A CardNoteProjection with notes [B, V, P, H, N] and Play/Prompt/Finesse
        ready identities [B, V, P, H, 3]. Grounded and public Trash remain
        visible when convention frames are inactive; convention reasons are
        suppressed.
    """
    possible, useful = _redundancy_support(
        grounded_masks, active, redundancy_masks
    )
    convention_enabled = active[..., None, None]
    reasons = jnp.where(
        convention_enabled,
        raw.reason_masks & semantic_identity_masks[..., None],
        jnp.uint32(0),
    )
    meanings = slice(
        int(hsm_types.CardNoteKind.PLAY),
        int(hsm_types.CardNoteKind.FINESSE) + 1,
    )
    reasons = reasons.at[..., meanings].set(
        reasons[..., meanings]
        | jnp.where(
            convention_enabled,
            routes.meanings & semantic_identity_masks[..., None],
            jnp.uint32(0),
        )
    )
    reasons = reasons.at[..., int(hsm_types.CardNoteKind.GROUNDED)].set(
        grounded_masks
    )
    reasons = reasons.at[..., int(hsm_types.CardNoteKind.TRASH)].set(
        trash_semantics.trash_masks(
            grounded_masks, trash_identity_masks[..., None], possible, useful
        )
    )
    return hsm_types.CardNoteProjection(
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
    state: hsm_types.HSMState,
    *,
    grounded_masks: jax.Array,
    semantic_identity_masks: jax.Array,
    trash_identity_masks: jax.Array,
    hand_card_ids: jax.Array,
    active: jax.Array,
    variant_limit: int,
) -> hsm_types.CardNoteProjection:
    """Calculate card notes from state and current identity support.

    Read the stored promises, calculate the current Route meanings, and pass
    both to condition_card_notes. This wrapper does not run a separate duplicate
    comparison; the hand_card_ids argument is kept for callers but is not used.

    Args:
        state: Current hands, retained meanings, memberships, and Route cursors.
        grounded_masks: Literal hand masks shaped [B, V, P, H].
        semantic_identity_masks: Trusted hand masks with the same shape.
        trash_identity_masks: Public Trash masks broadcastable to [B, V, P].
        hand_card_ids: Compatibility argument; state.hand_card_ids supplies the
            actual coordinates and this argument is ignored.
        active: Feasible convention-frame flags shaped [B, V, P].
        variant_limit: Number V of leading observer variants represented by
            inputs.

    Returns:
        The CardNoteProjection from compiled promises and current Route support.
        No target-omitted comparison is supplied, so this wrapper adds no
        convention-dependent duplicate Trash.
    """
    del hand_card_ids  # Unused; retained for the existing call signature.
    raw = compile_promises(state, variant_limit)
    routes = route_projection.project_routes(state, semantic_identity_masks)
    return condition_card_notes(
        raw,
        grounded_masks=grounded_masks,
        semantic_identity_masks=semantic_identity_masks,
        trash_identity_masks=trash_identity_masks,
        active=active,
        routes=routes,
    )
