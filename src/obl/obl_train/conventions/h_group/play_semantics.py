"""Observer-relative play meanings and known-playable evidence."""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp

from .types import (
    IDENTITY_BITS,
    IDENTITY_COLORS,
    IDENTITY_RANKS,
    MAX_CARDS,
    MeaningKind,
    _SafeProjection,
)


class PlayReasons(NamedTuple):
    """Independent reasons attached to one or more current cards."""

    known_playable: jax.Array
    direct: jax.Array
    prompt: jax.Array
    finesse: jax.Array
    good_touch: jax.Array


class ResponsePriority(NamedTuple):
    """Current Prompt/Finesse obligations in one safe view."""

    prompt: jax.Array
    finesse: jax.Array


def _gather_cards(values: jax.Array, card_ids: jax.Array) -> jax.Array:
    """Gather Stable Card-indexed values for fixed-shape card IDs."""

    batch = jnp.arange(values.shape[0], dtype=jnp.int32).reshape(
        (values.shape[0],) + (1,) * (card_ids.ndim - 1)
    )
    return values[batch, jnp.clip(card_ids, 0, MAX_CARDS - 1)]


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

    beliefs = _gather_cards(view.belief_masks, card_ids)
    meanings = _gather_cards(view.meaning_masks, card_ids)
    return PlayReasons(
        known_playable=_known_playable(view, beliefs),
        direct=meanings[..., int(MeaningKind.PLAY_READY)] != 0,
        prompt=meanings[..., int(MeaningKind.PROMPT)] != 0,
        finesse=meanings[..., int(MeaningKind.FINESSE)] != 0,
        good_touch=meanings[..., int(MeaningKind.GOOD_TOUCH)] != 0,
    )


def response_priority(view: _SafeProjection) -> ResponsePriority:
    """Return the currently binding blind-response class."""

    hands = view.hand_card_ids
    meanings = _gather_cards(view.meaning_masks, hands)
    valid = hands >= 0
    prompt = jnp.any(valid & (meanings[..., int(MeaningKind.PROMPT)] != 0), axis=(1, 2))
    finesse = ~prompt & jnp.any(
        valid & (meanings[..., int(MeaningKind.FINESSE)] != 0), axis=(1, 2)
    )
    return ResponsePriority(prompt, finesse)


def candidate_play_results(
    view: _SafeProjection, actor: jax.Array
) -> tuple[jax.Array, jax.Array]:
    """Classify every card play before observer-variant reduction."""

    batch = jnp.arange(view.early_game.shape[0], dtype=jnp.int32)
    safe_actor = jnp.clip(actor.astype(jnp.int32), 0, view.hand_card_ids.shape[1] - 1)
    cards = view.hand_card_ids[batch, safe_actor]
    reasons = play_reasons(view, cards)
    priority = response_priority(view)
    valid = cards >= 0
    play = valid & (reasons.known_playable | reasons.direct)
    prompt = valid & priority.prompt[:, None] & reasons.prompt
    finesse = valid & priority.finesse[:, None] & reasons.finesse
    follows = jnp.stack((play, prompt, finesse), axis=2)
    supported = (
        reasons.known_playable | reasons.direct | reasons.prompt | reasons.finesse
    )
    violations = valid & (
        ~supported
        | (priority.prompt[:, None] & ~reasons.prompt)
        | (priority.finesse[:, None] & ~reasons.finesse)
    )
    return follows, violations
