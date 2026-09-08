"""Observer-relative play meanings and known-playable evidence."""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp

from .card_notes import gather_card_values
from .good_touch_semantics import GoodTouchContext
from .types import (
    IDENTITY_BITS,
    IDENTITY_COLORS,
    IDENTITY_RANKS,
    MAX_CARDS,
    NUM_IDENTITIES,
    CardNoteKind,
    RouteKind,
    _PreAction,
    _SafeProjection,
)


class PlayReasons(NamedTuple):
    """Independent reasons attached to one or more current cards."""

    known_playable: jax.Array
    direct: jax.Array
    prompt: jax.Array
    finesse: jax.Array
    good_touch_playable: jax.Array


class ResponsePriority(NamedTuple):
    """Current Prompt/Finesse obligations in one safe view."""

    prompt: jax.Array
    finesse: jax.Array


def _known_playable(view: _SafeProjection, masks: jax.Array) -> jax.Array:
    """Return whether every supported identity can play immediately."""

    supported = (masks[..., None] & IDENTITY_BITS) != 0
    playable = view.public_fireworks[:, IDENTITY_COLORS] == IDENTITY_RANKS
    playable = playable.reshape(
        (playable.shape[0],) + (1,) * (masks.ndim - 1) + (playable.shape[1],)
    )
    return jnp.any(supported, axis=-1) & jnp.all(~supported | playable, axis=-1)


def play_reasons(view: _SafeProjection, card_ids: jax.Array) -> PlayReasons:
    """Return belief- and convention-derived reasons for current cards."""

    beliefs = gather_card_values(
        view.hand_card_ids, view.semantic_identity_masks, card_ids
    )
    notes = gather_card_values(view.hand_card_ids, view.card_notes.masks, card_ids)
    ready = gather_card_values(
        view.hand_card_ids, view.card_notes.ready_masks, card_ids
    )
    return PlayReasons(
        known_playable=_known_playable(view, beliefs)
        & ((beliefs & notes[..., int(CardNoteKind.TRASH)]) == 0),
        direct=ready[..., 0] != 0,
        prompt=ready[..., 1] != 0,
        finesse=ready[..., 2] != 0,
        good_touch_playable=_known_playable(
            view, notes[..., int(CardNoteKind.GOOD_TOUCH)]
        ),
    )


def response_priority(view: _SafeProjection, actor: jax.Array) -> ResponsePriority:
    """Return the response required from each acting player."""

    rows = jnp.arange(actor.shape[0])
    ready = view.card_notes.ready_masks[rows, actor]
    prompt_lane = int(RouteKind.PROMPT) - int(RouteKind.PLAY)
    finesse_lane = int(RouteKind.FINESSE) - int(RouteKind.PLAY)
    prompt = jnp.any(ready[..., prompt_lane] != 0, axis=-1)
    finesse = ~prompt & jnp.any(ready[..., finesse_lane] != 0, axis=-1)
    return ResponsePriority(prompt, finesse)


def ordinary_play_supported(reasons: PlayReasons) -> jax.Array:
    """Return whether an ordinary play has an established justification."""

    return reasons.direct | reasons.good_touch_playable | reasons.known_playable


class EstablishedPlayProof(NamedTuple):
    """Owner guarantees and card eligibility for established Play dependencies."""

    ready: jax.Array
    retained: jax.Array
    retained_card_masks: jax.Array


def _owner_play_membership(
    summary: _SafeProjection,
    pre: _PreAction,
    context: GoodTouchContext,
    eligible: jax.Array,
) -> jax.Array:
    """Prove owner identity guarantees with a supplied card-identity eligibility."""

    hands = summary.hand_card_ids
    cards = hands.reshape(hands.shape[0], -1)
    batch = jnp.arange(cards.shape[0], dtype=jnp.int32)[:, None]
    safe_cards = jnp.clip(cards, 0, MAX_CARDS - 1)
    gotten = (cards >= 0) & summary.gotten[batch, safe_cards]
    domains = summary.subject_identity_masks[batch, safe_cards]
    membership = (domains[..., None] & IDENTITY_BITS) != 0
    exact = gotten[..., None] & eligible & (domains[..., None] == IDENTITY_BITS)
    exact = jnp.any(exact.reshape(hands.shape + (NUM_IDENTITIES,)), axis=2)
    owners = jnp.repeat(jnp.arange(hands.shape[1]), hands.shape[2])
    actor_cards = owners[None, :] == pre.actor[:, None]
    actor_options = gotten[..., None] & actor_cards[..., None] & membership
    required = (context.actor_required_identity_mask[:, None] & IDENTITY_BITS) != 0
    # Every possible hidden supplier must carry the relevant play evidence;
    # a single visible or independently identified card suffices otherwise.
    actor_proven = (
        required
        & jnp.any(actor_options, axis=1)
        & jnp.all(~actor_options | eligible, axis=1)
    )
    actor_owner = jnp.arange(hands.shape[1])[None, :] == pre.actor[:, None]
    return exact | (actor_owner[..., None] & actor_proven[:, None])


def established_play_membership(
    summary: _SafeProjection,
    pre: _PreAction,
    context: GoodTouchContext,
) -> EstablishedPlayProof:
    """Separate ready ordinary plays from established waiting Play meanings."""

    cards = summary.hand_card_ids.reshape(summary.hand_card_ids.shape[0], -1)
    ready = ordinary_play_supported(play_reasons(summary, cards))
    ready = jnp.broadcast_to(ready[..., None], ready.shape + (NUM_IDENTITIES,))
    notes = gather_card_values(summary.hand_card_ids, summary.card_notes.masks, cards)
    play_masks = notes[..., int(CardNoteKind.PLAY)]
    retained = ready | ((play_masks[..., None] & IDENTITY_BITS) != 0)
    return EstablishedPlayProof(
        ready=_owner_play_membership(summary, pre, context, ready),
        retained=_owner_play_membership(summary, pre, context, retained),
        retained_card_masks=jnp.bitwise_or.reduce(
            jnp.where(retained, IDENTITY_BITS, jnp.uint32(0)), axis=-1
        ).reshape(summary.hand_card_ids.shape),
    )


def established_two_play_lanes(
    summary: _SafeProjection,
    pre: _PreAction,
    context: GoodTouchContext,
) -> jax.Array:
    """Return rank-two identities with an established playable predecessor."""

    established = jnp.any(
        established_play_membership(summary, pre, context).ready, axis=1
    )
    ready_ones = (
        established
        & (IDENTITY_RANKS == 0)
        & (summary.public_fireworks[:, IDENTITY_COLORS] == 0)
    )
    predecessor_mask = jnp.bitwise_or.reduce(
        jnp.where(ready_ones, IDENTITY_BITS, jnp.uint32(0)), axis=1
    )
    successor_mask = predecessor_mask << jnp.uint32(1)
    return (successor_mask[:, None] & IDENTITY_BITS) != 0


def candidate_play_results(
    view: _SafeProjection, actor: jax.Array
) -> tuple[jax.Array, jax.Array]:
    """Classify every card play before observer-variant reduction."""

    batch = jnp.arange(view.early_game.shape[0], dtype=jnp.int32)
    safe_actor = jnp.clip(actor.astype(jnp.int32), 0, view.hand_card_ids.shape[1] - 1)
    cards = view.hand_card_ids[batch, safe_actor]
    reasons = play_reasons(view, cards)
    priority = response_priority(view, actor)
    valid = cards >= 0
    ordinary = ordinary_play_supported(reasons)
    play = valid & ordinary
    prompt = valid & priority.prompt[:, None] & reasons.prompt
    finesse = valid & priority.finesse[:, None] & reasons.finesse
    follows = jnp.stack((play, prompt, finesse), axis=2)
    supported = ordinary | reasons.prompt | reasons.finesse
    violations = valid & (
        ~supported
        | (priority.prompt[:, None] & ~reasons.prompt)
        | (priority.finesse[:, None] & ~reasons.finesse)
    )
    return follows, violations
