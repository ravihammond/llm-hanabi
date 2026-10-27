"""Apply discard priorities and the observer's original Early Game boundary."""

from typing import NamedTuple

import jax
import jax.numpy as jnp

from . import card_rules, hsm_types, receiver_decisions


class DiscardFacts(NamedTuple):
    """Share each observer's expendability and priorities for the acting hand."""

    support: jax.Array
    known: jax.Array
    chop: jax.Array
    priority: jax.Array
    occupied: jax.Array
    incomplete: jax.Array | bool = False


class DiscardActionFacts(NamedTuple):
    """Share the original discard reasons without combining their rule columns."""

    known: jax.Array
    chop: jax.Array
    priority: jax.Array
    early: jax.Array
    required: jax.Array
    active: jax.Array
    support: jax.Array
    incomplete: jax.Array | bool = False


def _contained(words, allowed):
    """Require nonempty possibilities entirely covered by expendable identities.

    Args:
        words: Supported identity words.
        allowed: Broadcastable expendable identity words.

    Returns:
        Boolean subset proofs with empty failed domains excluded.
    """
    # Missing support is an incomplete calculation, never permission to discard.
    return (words != 0) & ((words & ~allowed) == 0)


def actor_facts(state, authority):
    """Prepare all observers' discard facts about the original acting hand.

    Args:
        state: Original stable-card ledger and cached card knowledge.
        authority: Public board and current actor, before any action.

    Returns:
        Compact facts with game, observer and acting-hand axes.
    """
    # Every observer shares the same literal Chop but may disagree about whether
    # it is expendable. That difference controls their own Early Game lifetime.
    games = jnp.arange(state.hand_card_ids.shape[0])
    actors = jnp.argmax(authority.cur_player_idx, axis=-1)
    observers = jnp.arange(state.early_game.shape[1])
    acting = jax.tree.map(lambda value: value[games[:, None], observers, actors[:, None]],
                          state.ready)
    decisions = receiver_decisions.current(
        acting, card_rules.dead_mask(authority), card_rules.playable_mask(authority),
        card_rules.remaining_copies(authority))
    support = decisions.support_masks
    duplicate = decisions.duplicated_masks
    cards = state.hand_card_ids[games, actors]
    occupied = cards >= 0
    positive = state.literal_positive[games[:, None], jnp.maximum(cards, 0)]
    slots = jnp.arange(cards.shape[-1])
    first = jnp.min(jnp.where(occupied & ~positive, slots, cards.shape[-1]), axis=-1)
    chop = (slots == first[:, None]) & occupied
    dead = card_rules.dead_mask(authority)[:, None, None]
    trash = _contained(support, dead) & occupied[:, None]
    known = _contained(support, dead | duplicate) & occupied[:, None]

    # Duplicates have independent permission. Ordinary public Trash keeps its
    # original order, and Chop is available only when no public Trash remains.
    first_trash = jnp.min(jnp.where(trash, slots, cards.shape[-1]), axis=-1)
    priority = (known & ~trash) | (trash & (slots == first_trash[..., None]))
    priority |= chop[:, None] & ~jnp.any(trash, axis=-1)[..., None]
    uncertain = jnp.any(decisions.incomplete, -1) | decisions.priority_incomplete
    return DiscardFacts(support, known, chop, priority, occupied, uncertain)


def _active(authority, actions, legal, occupied, topology):
    """Identify legal occupied discard requests on a live public boundary.

    Args:
        authority: Original authority with public tokens and terminal flags.
        actions: Canonical requested action IDs [B, A].
        legal: Original authority legality [B, A].
        occupied: Whether each requested position holds an original card.
        topology: Static hand dimensions.

    Returns:
        Boolean active discard flags [B, A].
    """
    # Token availability is public; no physical card identity enters this rule.
    tokens = authority.info_tokens.sum(axis=-1)
    return (legal & occupied & (actions >= 0) & (actions < topology.hand_size)
            & ~authority.terminal[:, None] & (tokens[:, None] < 8))


def needs_alternatives(state, authority, action_ids, legal, topology):
    """Ask Early Game's alternative question only for relevant requested discards.

    Args:
        state: Original observer-specific phase and card facts.
        authority: Original public authority.
        action_ids: Requested action IDs [B, A].
        legal: Original authority legality [B, A].
        topology: Static hand and player dimensions.

    Returns:
        Boolean request flags requiring the shared alternative calculation.
    """
    # A known expendable card or a different hand position never needs clues.
    facts = actor_facts(state, authority)
    games = jnp.arange(action_ids.shape[0])[:, None]
    actors = jnp.argmax(authority.cur_player_idx, axis=-1)[:, None]
    slots = jnp.clip(action_ids, 0, topology.hand_size - 1)
    active = _active(authority, action_ids, legal, facts.occupied[games, slots], topology)
    return (active & state.early_game[games, actors] & facts.chop[games, slots]
            & ~facts.known[games, actors, slots])


def prepare_discards(state, authority, action_ids, legal, topology):
    """Prepare original discard reasons once for either result consumer.

    Args:
        state: Original cached knowledge and observer Early Game flags.
        authority: Original public board and acting seat.
        action_ids: Requested canonical IDs [B, A].
        legal: Independent authority legality for those requests.
        topology: Static hand dimensions.

    Returns:
        Shared discard facts before applying alternative-action existence.
    """
    # Original owner knowledge, literal Chop and response priority stay separate.
    facts = actor_facts(state, authority)
    games = jnp.arange(action_ids.shape[0])[:, None]
    actors = jnp.argmax(authority.cur_player_idx, axis=-1)[:, None]
    slots = jnp.clip(action_ids, 0, topology.hand_size - 1)
    known = facts.known[games, actors, slots]
    chop = facts.chop[games, slots]
    early = state.early_game[games, actors] & chop & ~known
    priority = facts.priority[games, actors, slots]
    required = jnp.any(state.ready.ready_masks[
        games[:, 0], actors[:, 0], actors[:, 0], :, 2] != 0, axis=-1)
    active = _active(authority, action_ids, legal, facts.occupied[games, slots], topology)
    return DiscardActionFacts(known, chop, priority, early, required[:, None],
                              active, facts.support[games, actors, slots],
                              facts.incomplete[games, actors])


def classify_prepared_discards(state, facts, available, incomplete):
    """Combine prepared discard reasons with the one shared availability answer.

    Args:
        state: Original operational capacity and calculation flags.
        facts: Original prepared discard reasons [B, A].
        available: Certified alternative existence [B].
        incomplete: Unresolved alternative existence [B].

    Returns:
        Narrow classifications preserving the original rule hierarchy.
    """
    # A known expendable card bypasses the Early Game veto, not Finesse priority.
    violation = ~facts.priority | facts.required | (facts.early & available[:, None])
    overflow = facts.active & state.capacity_overflow[:, None]
    unresolved = facts.active & (state.unresolved[:, None] | (facts.support == 0)
                                 | (facts.early & incomplete[:, None])
                                 | (facts.incomplete & ~facts.required))
    resolved = facts.active & ~overflow & ~unresolved
    return hsm_types.HSMClassification(
        resolved & ~violation & (facts.known | facts.chop), resolved & violation,
        overflow, unresolved)


def classify_discards(state, authority, action_ids, legal, available,
                      incomplete, topology):
    """Judge requested discards using original reasons and shared alternatives.

    Args:
        state: Original prepared tracker state.
        authority: Original public authority.
        action_ids: Requested canonical IDs [B, A].
        legal: Independent authority legality [B, A].
        available: Certified permitted alternative existence [B].
        incomplete: Unresolved alternative existence [B].
        topology: Static hand and player dimensions.

    Returns:
        Narrow discard classifications with other action kinds inactive.
    """
    # Both result consumers read the same prepared reasons and precedence.
    facts = prepare_discards(state, authority, action_ids, legal, topology)
    return classify_prepared_discards(state, facts, available, incomplete)


def end_early_game(state, authority, action_ids, legal, topology):
    """End each observer's Early Game after a real nonexpendable Chop discard.

    Args:
        state: Original observer knowledge and retained phase flags.
        authority: Public state before revealing the discarded card.
        action_ids: Selected canonical IDs [B].
        legal: Authority legality [B].
        topology: Static hand dimensions.

    Returns:
        Observer-specific next phase flags [B, O].
    """
    # Compliance does not gate this public transition. Read expendability before
    # the reveal, because the revealed identity cannot explain the old decision.
    facts = actor_facts(state, authority)
    games = jnp.arange(action_ids.shape[0])
    slots = jnp.clip(action_ids, 0, topology.hand_size - 1)
    active = _active(authority, action_ids[:, None], legal[:, None],
                     facts.occupied[games, slots, None], topology)[:, 0]
    ending = active & facts.chop[games, slots]
    known = facts.known[games[:, None], jnp.arange(state.early_game.shape[1]), slots[:, None]]
    return state.early_game & ~(ending[:, None] & ~known & ~facts.incomplete)
