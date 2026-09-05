"""Observer-relative play meanings and known-playable evidence."""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp

from .card_notes import gather_card_values
from .types import (
    IDENTITY_BITS,
    IDENTITY_COLORS,
    IDENTITY_RANKS,
    CardNoteKind,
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
    ready = gather_card_values(view.hand_card_ids, view.card_notes.play_ready, card_ids)
    return PlayReasons(
        known_playable=_known_playable(view, beliefs),
        direct=ready != 0,
        prompt=notes[..., int(CardNoteKind.PROMPT)] != 0,
        finesse=notes[..., int(CardNoteKind.FINESSE)] != 0,
        good_touch_playable=_known_playable(
            view, notes[..., int(CardNoteKind.GOOD_TOUCH)]
        ),
    )


def response_priority(view: _SafeProjection) -> ResponsePriority:
    """Return the currently binding blind-response class."""

    hands = view.hand_card_ids
    notes = view.card_notes.masks
    valid = hands >= 0
    prompt = jnp.any(valid & (notes[..., int(CardNoteKind.PROMPT)] != 0), axis=(1, 2))
    finesse = ~prompt & jnp.any(
        valid & (notes[..., int(CardNoteKind.FINESSE)] != 0), axis=(1, 2)
    )
    return ResponsePriority(prompt, finesse)


def ordinary_play_supported(reasons: PlayReasons) -> jax.Array:
    """Return whether an ordinary play has an established justification."""

    return reasons.direct | reasons.good_touch_playable | reasons.known_playable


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
