# Copyright (c) 2026 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Classify card actions from the actor's prepared knowledge and public board."""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp

from . import hsm_types, receiver_decisions
from .game_topology import Topology


class PlayFacts(NamedTuple):
    """Keep the original permission reasons beside their combined play verdict."""

    support: jax.Array
    known: jax.Array
    ordinary: jax.Array
    permission: jax.Array
    finesse: jax.Array
    prompt: jax.Array
    good_playable: jax.Array
    active: jax.Array
    focus_alternative: jax.Array
    incomplete: jax.Array | bool = False


def playable_mask(authority: object) -> jax.Array:
    """Pack the next unplayed rank of each unfinished public stack.

    Args:
        authority: Batched game authority with firework indicators [B, 5, 5].

    Returns:
        One uint32 playable-identity word for each game, shaped [B].
    """
    # Completed stacks contribute no identity. Clamp their unused shift so the
    # calculation never relies on an out-of-range bit for a finished color.
    heights = authority.fireworks.sum(axis=-1).astype(jnp.int32)
    identities = 5 * jnp.arange(5, dtype=jnp.int32) + jnp.minimum(heights, 4)
    words = jnp.left_shift(jnp.uint32(1), identities.astype(jnp.uint32))

    return jnp.sum(jnp.where(heights < 5, words, jnp.uint32(0)),
                   axis=-1, dtype=jnp.uint32)


def dead_mask(authority: object) -> jax.Array:
    """Pack played identities and ranks blocked by an exhausted prerequisite.

    Args:
        authority: Batched authority with public fireworks and discard pile.

    Returns:
        One uint32 permanently unusable identity word per game.
    """
    # An unplayed exhausted rank blocks itself and every later rank of its color.
    played = authority.fireworks.astype(jnp.bool_)
    discarded = authority.discard_pile.sum(axis=1).astype(jnp.int32)
    remaining = jnp.asarray([3, 2, 2, 2, 1]) - discarded
    exhausted = ~played & (remaining <= 0)
    blocked = jnp.cumsum(exhausted.astype(jnp.int32), axis=-1) > 0
    dead = (played | blocked).reshape((-1, hsm_types.NUM_IDENTITIES))
    bits = jnp.left_shift(jnp.uint32(1), jnp.arange(25, dtype=jnp.uint32))

    return jnp.sum(jnp.where(dead, bits, jnp.uint32(0)), axis=-1,
                   dtype=jnp.uint32)


def remaining_copies(authority: object) -> jax.Array:
    """Count unplayed, undiscarded physical copies of every identity.

    Args:
        authority: Batched public fireworks and discarded-card counts.

    Returns:
        Remaining standard-deck copies with shape [games, 25].
    """
    # These public counts do not reveal any observer's concealed cards.
    played = authority.fireworks.reshape((-1, 25)).astype(jnp.int32)
    discarded = authority.discard_pile.sum(axis=1).reshape((-1, 25))
    return jnp.asarray([3, 2, 2, 2, 1] * 5) - discarded.astype(jnp.int32) - played


class ActingHand(NamedTuple):
    """Share each observer's decisions for the current actor's hand."""

    cards: jax.Array
    positive: jax.Array
    decisions: receiver_decisions.DecisionFacts


def acting_hand(state, authority, *, own_only=False):
    """Read the acting hand once for all play and discard questions.

    Args:
        state: Prepared knowledge and positive clues before the action.
        authority: Public board and current actor.
        own_only: Whether only the actor will use the decisions.

    Returns:
        Original card IDs, positive clue flags and observer decisions.
    """
    # Other observers can disagree over which discard ends Early Game.
    # A play itself uses only the acting observer's row.
    games = jnp.arange(state.hand_card_ids.shape[0])
    actors = jnp.argmax(authority.cur_player_idx, axis=-1)
    observers = actors[:, None] if own_only else jnp.arange(state.early_game.shape[1])
    index = games[:, None], observers, actors[:, None]
    knowledge = jax.tree.map(lambda value: value[index], state.ready)
    cards = state.hand_card_ids[games, actors]
    positive = state.literal_positive[games[:, None], jnp.maximum(cards, 0)] & (cards >= 0)
    decisions = receiver_decisions.current(
        knowledge, dead_mask(authority), playable_mask(authority),
        remaining_copies(authority), clued=positive[:, None])
    return ActingHand(cards, positive, decisions)


def _play_permissions(state, authority, games, actors, slots, active, hand):
    """Combine ordinary knowledge with each card's original response permissions.

    Args:
        state: Original prepared semantic card facts.
        authority: Original public board.
        games: Broadcast game indices [B, 1].
        actors: Broadcast acting seats [B, 1].
        slots: Requested original hand slots [B, A].
        active: Publicly legal occupied play requests [B, A].
        hand: Optional shared decisions about the original acting hand.

    Returns:
        Permission, violation, and supported identity words for each request.
    """
    # Good Touch can justify a play while duplicated identity alternatives remain.
    if hand is None:
        hand = acting_hand(state, authority, own_only=True)
    readers = 0 if hand.decisions.support_masks.shape[1] == 1 else actors[:, 0]
    decisions = jax.tree.map(lambda value: value[games[:, 0], readers], hand.decisions)
    support = decisions.support_masks[games, slots]
    good = decisions.good_touch_masks[games, slots]
    ready = decisions.ready_masks[games, slots]
    raw = state.ready.support_masks[games, actors, actors, slots]
    positive = state.ready.good_touch_masks[games, actors, actors, slots]
    return play_reasons(
        raw, positive, support, good, ready[..., 0], ready[..., 1], ready[..., 2],
        decisions.incomplete[games, slots], decisions.focus_play_permission[games, slots],
        playable_mask(authority)[:, None], dead_mask(authority)[:, None], active)


def play_reasons(raw, positive, support, good, direct, prompt, finesse, incomplete,
                 focus_alternative, playable, dead, active):
    """Apply one set of response rules to hand slots or requested actions.

    Args:
        raw: Original independent possibilities.
        positive: Useful original touches.
        support: Receiver possibilities.
        good: Useful receiver touches.
        direct: Ready direct response identities.
        prompt: Ready Prompt identities.
        finesse: Ready Finesse identities.
        incomplete: Incomplete receiver readings.
        focus_alternative: Independent alternative play permissions.
        playable: Publicly playable identity mask.
        dead: Publicly unusable identities.
        active: Occupied and permitted action positions.

    Returns:
        Shared original play facts before operational failure checks.
    """
    # Check receiver permissions and independent knowledge separately.
    known = ((support != 0) & ((support & ~playable) == 0))
    known |= (good != 0) & ((good & ~playable) == 0)
    # An unresolved reading cannot identify a card. Independent old knowledge
    # still permits an ordinary play beside another card's response.
    independent = ((raw != 0) & ((raw & ~playable) == 0))
    independent |= (positive != 0) & ((positive & ~playable) == 0)
    uncertain = incomplete & ~independent
    known = (known & ~uncertain) | independent
    live = support & ~dead
    direct = (direct != 0) & (live != 0) & ((live & ~playable) == 0)
    ordinary = known | (direct & ~uncertain)

    # Each ready response grants its own permission without excluding the rest.
    prompt = prompt != 0
    finesse = finesse != 0
    permission = ordinary | prompt | finesse
    # A qualified alternative follows the clue without choosing its identity.
    permission |= focus_alternative
    good_playable = (good != 0) & ((good & ~playable) == 0)
    return PlayFacts(support, known, ordinary, permission,
                     finesse, prompt, good_playable, active,
                     focus_alternative, uncertain)


def prepare_plays(state, authority, action_ids, legal_mask, topology, *, hand=None):
    """Prepare original play reasons once for classification and inspection.

    Args:
        state: Original cached knowledge and stable-card positions.
        authority: Original public board and actor.
        action_ids: Requested canonical actions [B, A].
        legal_mask: Independent authority legality [B, A].
        topology: Fixed standard hand dimensions.
        hand: Optional shared decisions about the original acting hand.

    Returns:
        Shared PlayFacts with legal activity and independent rule reasons.
    """
    # The actor reasons about their concealed hand before any public reveal.
    games = jnp.arange(action_ids.shape[0])[:, None]
    actors = jnp.argmax(authority.cur_player_idx, axis=-1)[:, None]
    slots = jnp.clip(action_ids - topology.hand_size, 0, topology.hand_size - 1)
    occupied = state.hand_card_ids[games, actors, slots] >= 0
    is_play = ((action_ids >= topology.hand_size)
               & (action_ids < 2 * topology.hand_size))
    active = (legal_mask.astype(jnp.bool_) & is_play & occupied
              & ~authority.terminal[:, None].astype(jnp.bool_))
    return _play_permissions(state, authority, games, actors, slots, active, hand)


def classify_prepared_plays(state, facts):
    """Apply operational failure gates to already prepared play permissions.

    Args:
        state: Original calculation and capacity flags.
        facts: Shared original play facts for the requested action columns.

    Returns:
        Narrow HSMClassification arrays [B, A].
    """
    # Empty evidence is unresolved; an illegal request remains simply inactive.
    overflow = facts.active & state.capacity_overflow[:, None]
    unresolved = facts.active & (state.unresolved[:, None] | (facts.support == 0)
                                 | facts.incomplete)
    resolved = facts.active & ~overflow & ~unresolved
    return hsm_types.HSMClassification(resolved & facts.permission,
        resolved & ~facts.permission, overflow, unresolved)


def classify_plays(state, authority, action_ids, legal_mask, topology):
    """Classify requested plays from the same original reasons used by inspection.

    Args:
        state: Prepared tracker state matching the authority boundary.
        authority: Original public authority, never used for hidden identities.
        action_ids: Requested canonical IDs [B, A].
        legal_mask: Independent authority legality [B, A].
        topology: Fixed standard game geometry.

    Returns:
        Requested play classifications with other action kinds inactive.
    """
    # Training consumes the small verdict; inspection can also keep its reasons.
    facts = prepare_plays(state, authority, action_ids, legal_mask, topology)
    return classify_prepared_plays(state, facts)
