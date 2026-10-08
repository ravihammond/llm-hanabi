# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Establish a waiting finesse when its owner supplies the prerequisite."""

import jax
import jax.numpy as jnp

from rl.conventions.h_group import batching
from rl.conventions.h_group import conditional_finesse
from rl.conventions.h_group import hsm_types
from rl.conventions.h_group import identity_masks
from rl.conventions.h_group import observer_state
from rl.conventions.h_group import route_constraints
from rl.conventions.h_group import route_state
from rl.conventions.h_group import route_store


def eligible_routes(state, views, pre, transition):
    """Find original Play prerequisites that can establish a waiting response.

    Args:
        state: Original retained routes and stable hands.
        views: Original observer-safe public boundary.
        pre: Selected action fields with one row per game.
        transition: Actual accepted event and revealed identity.

    Returns:
        Boolean original route flags [B, R], before observer-specific proof.
    """
    # The owner must actually supply this route's original established Play.
    cards = route_state.stage_values(state.route_candidate_card_ids, state.route_cursor)
    routes = route_state.current_routes(state, jnp.zeros(pre.actor.shape, jnp.int32))
    selected, matches, successful = route_state.response_event(
        routes.identity_mask[..., None], cards, pre.action_kind, pre.card_id, transition
    )
    selected &= route_state.stage_values(route_constraints.eligible(state), state.route_cursor)
    eligible = transition.accepted[:, None] & jnp.any(
        selected & matches & successful, axis=-1
    )
    eligible &= (routes.kind == int(hsm_types.RouteKind.PLAY))
    eligible &= routes.owner == pre.actor[:, None]

    # A current ready finesse cannot be excused by playing a different card.
    _, required, _, pending = conditional_finesse.retained_window(state)
    playable = identity_masks.playable_mask(views.public_fireworks[:, 0])
    future = conditional_finesse.retained_response_stage(state) > state.route_cursor
    return eligible & pending & future & ((required & ~playable[:, None]) != 0)


def actor_is_visible(state, frame_cards, played):
    """Certify that deferred supplier and played-card support cannot vary by outcome.

    Args:
        state: Scalar original bank with current Stable Card IDs.
        frame_cards: Valid hidden frame IDs, using -1 for unoccupied positions.
        played: Acting seat and original played card ID.

    Returns:
        Whether a valid actor holds the played card and every occupied actor card
        lies outside the hidden frame.
    """
    # A visible actor fixes both the supplied-card set and answered prerequisite.
    # Hidden competitors may still vary; absence of any competitor commutes with
    # union, so the existing per-outcome deferred certificate stays exact.
    actor, card_id = played
    hands = state.hand_card_ids[0]
    cards = hands[jnp.clip(actor, 0, hands.shape[0] - 1)]
    valid = (actor >= 0) & (actor < hands.shape[0])
    member = jnp.any((cards == card_id) & (cards >= 0))
    hidden = jnp.any(
        (cards[:, None] == frame_cards[None]) & (frame_cards[None] >= 0), axis=-1
    )
    return valid & member & ~jnp.any(hidden & (cards >= 0))


def choice_candidates(state, candidate_bits, played):
    """Certify a same-owner supplier within one complete safe explanation.

    Args:
        state: Original scalar observer bank.
        candidate_bits: Complete supported original positions [R, K].
        played: Acting seat and original prerequisite card ID.

    Returns:
        Original deferred candidate bits [R], empty for an unresolved choice.
    """
    # Candidate support comes from the same complete explanation as its focus.
    actor, card_id = played
    cards, _, _, _ = conditional_finesse.retained_window(state)
    cards = cards[0]
    stage = jnp.clip(
        conditional_finesse.retained_response_stage(state)[0],
        0, hsm_types.MAX_PREREQUISITES - 1,
    )
    positions = jnp.arange(cards.shape[-1])
    position_bits = jnp.left_shift(jnp.uint8(1), positions.astype(jnp.uint8))
    supported = (candidate_bits[jnp.arange(cards.shape[0]), stage, None]
                 & position_bits) != 0
    owners, _ = route_state.card_owner_and_slot(state.hand_card_ids)
    owner = owners[0, jnp.maximum(cards, 0)]
    supplied = supported & (cards >= 0) & (owner == actor) & (cards != card_id)
    supplied &= ~conditional_finesse.is_recipient_fallback(
        cards, state.route_focus_card_id[0, :, None]
    )
    position = jnp.max(jnp.where(supplied, positions, -1), axis=-1)

    # An earlier blocker or another visible supplier keeps the obligation open.
    # Later possibilities in the observer's hidden hand do not erase the owner's
    # established deferred duty after that owner supplies the prerequisite.
    hidden = owner == state.variant_outer[0, 0]
    competitor = supported & ~supplied & (~hidden | (positions < position[:, None]))
    certain = (jnp.sum(supplied, axis=-1) == 1) & ~jnp.any(competitor, axis=-1)
    cursor = jnp.clip(state.route_cursor[0], 0, hsm_types.MAX_PREREQUISITES - 1)
    current = route_state.stage_values(state.route_candidate_card_ids, state.route_cursor)[0]
    current_bits = candidate_bits[jnp.arange(cards.shape[0]), cursor, None]
    answered = jnp.any(
        (current == card_id) & ((current_bits & position_bits) != 0), axis=-1
    )
    return jnp.where(certain & answered, jnp.bitwise_or.reduce(
        jnp.where(supplied, position_bits, jnp.uint8(0)), axis=-1
    ), jnp.uint8(0))


def _established_memberships(original, current, parents, evidence, transition):
    """Associate original supplier proofs with surviving observer memberships.

    Args:
        original: Immutable bank whose connections supplied the proof.
        current: Bank after ordinary response and public lifecycle advancement.
        parents: Original observer parent for each surviving child.
        evidence: Original safe supplier bits [B, V, R].
        transition: Real resulting hand registry.

    Returns:
        Established memberships for each original candidate [B, R, W].
    """
    # Response splitting changes observer rows, so inherit the exact parent proof.
    inherited = evidence[jnp.arange(parents.shape[0])[:, None], parents]
    cards, _, _, pending = conditional_finesse.retained_window(original)
    positions = jnp.arange(cards.shape[-1], dtype=jnp.uint8)
    supported = (inherited[..., None] & jnp.left_shift(jnp.uint8(1), positions)) != 0
    membership = observer_state.variant_membership(
        current.route_variant_bits, parents.shape[1]
    )
    # Lifecycle keeps route provenance; cleared or replaced prescriptions cannot
    # borrow a proof merely because their storage row has the same number.
    same = (current.route_group_id == original.route_group_id) & (
        current.route_focus_card_id == original.route_focus_card_id
    ) & (current.route_identity_mask == original.route_identity_mask)
    present = jnp.any(
        cards[..., None, None] == transition.next_hand_card_ids[:, None, None],
        axis=(-2, -1),
    ) & (cards >= 0)
    bits = jnp.left_shift(jnp.uint32(1), jnp.arange(parents.shape[1], dtype=jnp.uint32))
    valid = supported & membership[..., None] & same[:, None, :, None]
    valid &= pending[:, None, :, None] & present[:, None]
    return jnp.bitwise_or.reduce(jnp.where(valid, bits[None, :, None, None], 0), axis=1)


def _insert_supplier(state, source, row, stage, position, memberships):
    """Insert one original supplier while preserving the complete connection.

    Args:
        state: Working bank with affected memberships already released.
        source: Immutable surviving routes before any rows were reclaimed.
        row: Original route to narrow.
        stage: Original deferred prerequisite indices [B].
        position: Original supplier position.
        memberships: Proven observer memberships [B].

    Returns:
        Bank with one narrowed connection inserted or an explicit overflow.
    """
    # Preserve candidate positions and progress; only excluded card IDs disappear.
    record = {
        name: values[:, row]
        for name, values in route_store._route_fields(source).items()
    }
    cards = record["route_candidate_card_ids"]
    batch = jnp.arange(cards.shape[0])
    window = cards[batch, stage]
    supplier = window[:, position]
    record["route_candidate_card_ids"] = cards.at[batch, stage].set(
        jnp.where(window == supplier[:, None], window, jnp.int8(-1))
    )
    # Certify only this proved stage within its original group and membership.
    # A non-Prompt stage needs no historical availability bound; preserve any
    # existing bound while marking a previously unfrozen relation explicitly.
    record["route_constraint_unavailable"] |= route_constraints.FROZEN
    shift = stage.astype(jnp.uint16) * 3
    start = record["route_candidate_indices"][batch, stage].astype(jnp.uint16)
    record["route_constraint_starts"] = (
        (record["route_constraint_starts"] & ~(jnp.uint16(7) << shift))
        | (start << shift)
        | (jnp.uint16(1) << (stage.astype(jnp.uint16) + 12))
    )
    record["route_variant_bits"] = memberships
    return route_store.insert_route(state, valid=memberships != 0, record=record)


def _establish(original, lifecycle, parents, evidence, overflow, transition):
    """Narrow proven deferred obligations atomically after public advancement.

    Args:
        original: Pre-action bank and connection provenance.
        lifecycle: Surviving bank after ordinary response advancement.
        parents: Response-child mapping to the original observer cohort.
        evidence: Complete safe candidate agreement [B, V, R].
        overflow: Incomplete deferred-proof flags [B, V].
        transition: Actual resulting hands and public event.

    Returns:
        Narrowed state, or unchanged lifecycle with sticky overflow on failure.
    """
    # Release all affected memberships before recycling any route storage.
    memberships = _established_memberships(
        original, lifecycle, parents, evidence, transition
    )
    failed = jnp.any(overflow, axis=1) | lifecycle.capacity_overflow
    memberships = jnp.where(failed[:, None, None], 0, memberships)
    retired = jnp.bitwise_or.reduce(memberships, axis=-1)
    remaining = lifecycle.route_variant_bits & ~retired
    working = route_store.clear_route_rows(
        lifecycle.replace(route_variant_bits=remaining), remaining == 0
    )
    stages = jnp.clip(
        conditional_finesse.retained_response_stage(original),
        0, hsm_types.MAX_PREREQUISITES - 1,
    )
    width = memberships.shape[-1]

    def insert(index, current):
        """Restore one proven original connection without reading recycled rows.

        Args:
            index: Flattened original route and candidate position.
            current: Working bank after previous insertions.

        Returns:
            Bank including this proven supplier's observer memberships.
        """
        # The source stays immutable even when insertion merges or reuses slots.
        row, position = index // width, index % width
        bits = memberships[:, row, position]
        return jax.lax.cond(
            jnp.any(bits != 0),
            lambda: _insert_supplier(
                current, lifecycle, row, stages[:, row], position, bits
            ),
            lambda: current,
        )

    changed = jax.lax.cond(
        jnp.any(retired != 0),
        lambda: jax.lax.fori_loop(0, memberships.shape[1] * width, insert, working),
        lambda: lifecycle,
    )
    failed |= changed.capacity_overflow
    return batching.select_lanes(failed, lifecycle, changed).replace(
        capacity_overflow=failed
    )


def establish(original, lifecycle, parents, evidence, overflow, transition):
    """Apply a proven deferred obligation without visiting unrelated turns.

    Args:
        original: Pre-action bank and connection provenance.
        lifecycle: Surviving bank after ordinary response advancement.
        parents: Response-child mapping to the original observer cohort.
        evidence: Complete safe candidate agreement [B, V, R].
        overflow: Incomplete deferred-proof flags [B, V].
        transition: Actual resulting hands and public event.

    Returns:
        Established routes or unchanged lifecycle with any proof failure retained.
    """
    # No candidate agreement means no memberships or records can change. Keep
    # failure evidence even when an incomplete traversal established nothing.
    unchanged = lifecycle.replace(
        capacity_overflow=lifecycle.capacity_overflow | jnp.any(overflow, axis=1)
    )
    return jax.lax.cond(
        jnp.any(evidence != 0),
        lambda: _establish(
            original, lifecycle, parents, evidence, overflow, transition
        ),
        lambda: unchanged,
    )
