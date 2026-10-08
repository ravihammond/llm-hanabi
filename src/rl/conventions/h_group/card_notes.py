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

from rl.conventions.h_group import card_knowledge
from rl.conventions.h_group import hsm_types
from rl.conventions.h_group import promise_ledger
from rl.conventions.h_group import promise_records
from rl.conventions.h_group import route_projection
from rl.conventions.h_group import trash_semantics


def compile_promises(
    state: hsm_types.HSMState,
    variant_limit: int,
    omitted_card_ids: jax.Array | None = None,
    *,
    defer_conditional: bool = True,
    initial_promises: promise_ledger.PreparedPromises | None = None,
) -> hsm_types.PromiseProjection:
    """Collect stored card restrictions through the shared promise ledger.

    Args:
        state: Current hands, retained records, memberships, and Route cursors.
        variant_limit: Number of leading observer variants to include.
        omitted_card_ids: Optional Stable Card target per game.
        defer_conditional: Whether grouped prerequisites await complete choices.
        initial_promises: Optional original touch facts, supplier geometry, and
            certified choice restrictions from unchanged hands and Route records.

    Returns:
        Exact direct meanings and useful-copy constraints for this query.
    """
    # Ordinary and omitted queries share the same record interpretation.
    ledger = promise_ledger.build_ledger(
        state, variant_limit, defer_conditional=defer_conditional,
        initial_promises=initial_promises,
    )
    return promise_ledger.derive_promises(ledger, omitted_card_ids)


def retain_supported_focus_notes(state, projection, focus_masks):
    """Keep a focus meaning only when its own Route has a joint explanation.

    Args:
        state: Current stable focuses, final meanings, and Route cursors.
        projection: Compiled notes with hand coordinates [B, V, P, H].
        focus_masks: Route identities from each focus owner's frame [B, V, R].

    Returns:
        PromiseProjection with supported focus notes and immediate readiness.
    """
    # Save support and Play support stay separate even when their identities
    # overlap; one surviving branch cannot revive another branch's note.
    lanes = jnp.arange(hsm_types.NUM_CARD_NOTES)
    focus_lanes = (lanes == int(hsm_types.CardNoteKind.PLAY)) | (
        (lanes >= int(hsm_types.CardNoteKind.FIVE_SAVE))
        & (lanes <= int(hsm_types.CardNoteKind.CRITICAL_SAVE))
    )
    reasons = jnp.where(focus_lanes, jnp.uint32(0), projection.reason_masks)
    ready = jnp.zeros_like(projection.play_ready_masks)
    kind = state.route_final_kind & jnp.int8(hsm_types.ROUTE_KIND_MASK)
    note_lanes = promise_records.route_reason_lanes(kind, state.route_final_kind)
    positive = state.route_final_kind & hsm_types.ROUTE_IDENTITY_ONLY_FLAG == 0
    note_lanes &= positive[..., None]

    def collect(row, carry):
        """Add one independently supported focus meaning to its current slot.

        Args:
            row: Retained Route index.
            carry: Accumulated note masks and ready Play masks.

        Returns:
            Notes and readiness including this Route's own supported identities.
        """
        # Resolve the Stable Card ID afresh after hand compaction or draws.
        notes, playable = carry
        matches = state.hand_card_ids[:, None] == (
            state.route_focus_card_id[:, row, None, None, None]
        )
        masks = jnp.where(matches, focus_masks[:, :, row, None, None], jnp.uint32(0))
        notes |= jnp.where(note_lanes[:, row, None, None, None], masks[..., None], 0)
        complete = state.route_cursor[:, row] >= state.route_prerequisite_count[:, row]
        is_play = (kind[:, row] == int(hsm_types.RouteKind.PLAY)) & positive[:, row]
        playable |= jnp.where((complete & is_play)[:, None, None, None], masks, 0)
        return notes, playable

    # Unsupported focuses add no identities, including across observer holes.
    reasons, ready = promise_records.apply_active_records(
        focus_masks != 0, collect, (reasons, ready)
    )
    return projection.replace(reason_masks=reasons, play_ready_masks=ready)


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
        Duplicated identities.
    """

    # Use the supplied possible and useful identity masks, or make zero masks when no
    # duplicate comparison was supplied.
    possible, useful = (
        (jnp.zeros_like(grounded_masks), jnp.zeros_like(grounded_masks))
        if redundancy_masks is None
        else redundancy_masks
    )
    possible = jnp.where(active[..., None], possible, jnp.uint32(0))
    useful = jnp.where(active[..., None], useful, jnp.uint32(0))
    return possible, useful


def _supported_meanings(raw, routes, support, live, enabled):
    """Retain current meanings only where a compatible live identity supports them.

    Args:
        raw: Compiled direct convention meanings.
        routes: Supported retained Route meanings.
        support: Complete card identity possibilities.
        live: Publicly useful identities on hand coordinates.
        enabled: Feasible owner frames, broadcastable to card and note axes.

    Returns:
        Combined supported meanings before diagnostic categories are added.
    """
    # Direct records and Routes describe the same cards through different roles.
    reasons = jnp.where(enabled, raw.reason_masks & support[..., None], jnp.uint32(0))
    meanings = slice(int(hsm_types.CardNoteKind.PLAY), int(hsm_types.CardNoteKind.FINESSE) + 1)
    reasons = reasons.at[..., meanings].set(
        reasons[..., meanings]
        | jnp.where(enabled, routes.meanings & support[..., None], jnp.uint32(0))
    )
    # Historical identity remains retained even when its positive meaning expires.
    return reasons & live[..., None]


def _ready_responses(raw, routes, reasons, support, good_touch, playable):
    """Preserve response stages and add independently playable existing meanings.

    Args:
        raw: Supported focus meanings and their existing Play readiness.
        routes: Current Route readiness for Play, Prompt, and Finesse.
        reasons: Supported card meanings on hand and note coordinates.
        support: Complete retained card identities.
        good_touch: Legitimate useful identities in the same interpretation.
        playable: Public immediately playable identities, broadcastable to cards.

    Returns:
        Ready response masks with ordinary Play alternatives added where proved.
    """
    # A ready alternate copy keeps its existing Play meaning without acquiring
    # the Route's separate Prompt or Finesse obligation.
    playable = jnp.asarray(playable, jnp.uint32)
    independent = card_knowledge.known_playable(support, good_touch, playable)
    play = reasons[..., int(hsm_types.CardNoteKind.PLAY)] & playable
    return routes.ready_masks.at[..., 0].set(
        raw.play_ready_masks | jnp.where(independent, play, jnp.uint32(0))
    )


def condition_card_notes(
    raw: hsm_types.PromiseProjection,
    *,
    grounded_masks: jax.Array,
    semantic_identity_masks: jax.Array,
    trash_identity_masks: jax.Array,
    active: jax.Array,
    routes: route_projection.RouteProjection,
    redundancy_masks: tuple[jax.Array, jax.Array] | None = None,
    playable_identity_masks: jax.Array | int = 0,
    established_live: jax.Array | None = None,
) -> hsm_types.CardNoteProjection:
    """Combine stored meanings with the card identities still possible.

    Keep each meaning only where its identity is supported, then add current
    Route meanings and the Grounded, Trash, and Duplicated diagnostics. Filter
    Good Touch by current usefulness without changing retained evidence. Clear
    convention meanings and readiness for inactive views. Return note masks, ready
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
        playable_identity_masks: Public immediately playable identities,
            broadcastable to hand coordinates; zero adds no independent readiness.
        established_live: Optional strong live-role certificates [B, V, P, H]
            agreed across complete feasible choices, without changing identities.

    Returns:
        A CardNoteProjection with notes [B, V, P, H, N] and Play/Prompt/Finesse
        ready identities [B, V, P, H, 3]. Grounded and public Trash remain
        visible when convention frames are inactive; convention reasons are
        suppressed.
    """

    # Keep each meaning only where its identity is supported, then add current Route
    # meanings and the independent diagnostic categories.
    possible, useful = _redundancy_support(grounded_masks, active, redundancy_masks)
    convention_enabled = active[..., None, None]
    live = ~trash_identity_masks[..., None]
    reasons = _supported_meanings(
        raw, routes, semantic_identity_masks, live, convention_enabled
    )
    positive = reasons[..., int(hsm_types.CardNoteKind.GOOD_TOUCH)]
    trash, duplicated, good_touch = trash_semantics.identity_categories(
        grounded_masks, trash_identity_masks[..., None], possible, useful, positive
    )
    reasons = reasons.at[..., int(hsm_types.CardNoteKind.GROUNDED)].set(grounded_masks)
    reasons = reasons.at[..., int(hsm_types.CardNoteKind.TRASH)].set(trash)
    reasons = reasons.at[..., int(hsm_types.CardNoteKind.DUPLICATED)].set(duplicated)
    reasons = reasons.at[..., int(hsm_types.CardNoteKind.GOOD_TOUCH)].set(good_touch)
    # Keep focused readiness and recognize independently playable alternatives
    # without assigning a Play meaning to a card that never had one.
    ready = _ready_responses(
        raw, routes, reasons, semantic_identity_masks, good_touch, playable_identity_masks,
    )
    return hsm_types.CardNoteProjection(
        lanes=tuple(reasons[..., kind] for kind in range(hsm_types.NUM_CARD_NOTES)),
        ready_masks=jnp.where(
            convention_enabled, ready & (semantic_identity_masks & live)[..., None],
            jnp.uint32(0),
        ),
        redundancy_possible_masks=possible,
        redundancy_useful_masks=useful,
        supported_positive_masks=positive,
        established_live=(None if established_live is None else
                          established_live & active[..., None]),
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
    playable_identity_masks: jax.Array | int = 0,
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
        playable_identity_masks: Public immediately playable identities,
            broadcastable to hand coordinates; zero adds no independent readiness.

    Returns:
        The CardNoteProjection from compiled promises and current Route support.
        No target-omitted comparison is supplied, so this wrapper adds no
        convention-dependent Duplicated identities.
    """
    del hand_card_ids  # Unused; retained for the existing call signature.
    # Combine retained promises with the routes supported by today's identities.
    raw = compile_promises(state, variant_limit)
    routes = route_projection.project_routes(state, semantic_identity_masks)
    return condition_card_notes(
        raw,
        grounded_masks=grounded_masks,
        semantic_identity_masks=semantic_identity_masks,
        trash_identity_masks=trash_identity_masks,
        active=active,
        routes=routes,
        playable_identity_masks=playable_identity_masks,
    )
