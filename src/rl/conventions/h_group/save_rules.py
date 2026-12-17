# Copyright (c) 2026 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Admit named protection separately from Play response prescriptions."""

from typing import NamedTuple

import jax
import jax.numpy as jnp

from . import duplicates, hsm_types, provenance, records


class SaveResult(NamedTuple):
    """Keep factual Save alternatives beside their active named meaning masks."""

    routes: hsm_types.SaveRoutes
    masks: jax.Array
    pending_masks: jax.Array
    receiver_blocked_masks: jax.Array | None = None


def _collective_predecessors(facts, original_ready, source, ready, other, ones):
    """Use an original owned cohort only when its possible suppliers can play.

    Args:
        facts: Original card membership and giver coordinates.
        original_ready: Pre-clue facts containing independently required cohorts.
        source: Card identity readers with the giver's original support restored.
        ready: Playability proved from original support or Good Touch.
        other: Occupied cards excluding the requested focus.
        ones: Rank-one identity word.

    Returns:
        Guaranteed original rank-one predecessors with no unready contributor.
    """
    # A cohort can establish a one without identifying which original holds it.
    # Every possible protected contributor must already be able to play; a new
    # clue's narrower identities cannot supply that missing permission.
    owned = other & facts.gotten & (facts.owners == facts.giver[..., None])
    playable = provenance.union(jnp.where(owned & ready, source & ones, 0), -1)
    waiting = provenance.union(jnp.where(owned & ~ready, source & ones, 0), -1)
    required = jnp.take_along_axis(
        original_ready.required_masks, facts.giver[..., None], axis=-1)[..., 0]
    return required & playable & ~waiting & ones


def _blockers_from_sources(facts, original_ready, chop_slots, source):
    """Find Two Save exclusions in one already masked reader's card words.

    Args:
        facts: Original permissions and conditioned readers [B, R, cards].
        original_ready: Facts before any prospective response pass [B, R, P, H].
        chop_slots: Original literal Chop positions [B, P], or H if absent.
        source: Identity words available to the requested reader [B, R, cards].

    Returns:
        Identity words [B, R] blocked by an original independent card.
    """
    # Visibility changes the identity words, never the original Chop positions
    # or the requirement that a predecessor already had play permission.
    singleton = duplicates.singleton(source)
    positions = jnp.arange(facts.cards.shape[-1])
    other = (facts.cards >= 0) & (positions != facts.focus[..., None])
    games = jnp.arange(facts.cards.shape[0])[:, None, None]
    chop = chop_slots[games, facts.owners]
    hand = original_ready.support_masks.shape[-1]
    off_chop = positions % hand != chop
    copies = provenance.union(jnp.where(other & singleton & off_chop, source, 0), -1)

    # A hypothetical pass cannot manufacture the predecessor's old readiness.
    support = original_ready.support_masks.reshape(facts.cards.shape)
    good = original_ready.good_touch_masks.reshape(facts.cards.shape)
    playable = facts.playable[..., None]
    ready = (support != 0) & ((support & ~playable) == 0)
    ready |= (good != 0) & ((good & ~playable) == 0)
    ones = jnp.uint32(sum(1 << (5 * color) for color in range(5)))
    # An ordinary Play chain can leave the receiver unsure of the rank while
    # both readers see the ready One. An optional Prompt or Finesse still
    # needs a response, so its lower fallback cannot certify a predecessor.
    focus = original_ready.focus_plays
    ordinary = (original_ready.support_masks & ~original_ready.role_masks[..., 0]) == 0
    ordinary &= focus.waiting_masks == 0
    original_play = jnp.where(ordinary, focus.ready_masks & ~focus.blocked_masks, 0)
    outside = (facts.owners != facts.giver[..., None]) & (facts.owners != facts.target[..., None])
    visible = source & facts.visible & facts.sources
    witnessed = outside & ((visible & original_play.reshape(source.shape)) != 0)
    before = other & singleton & facts.gotten & (ready | witnessed)
    predecessors = provenance.union(jnp.where(before, source & ones, 0), -1)
    predecessors |= _collective_predecessors(
        facts, original_ready, source, ready, other, ones)

    return copies | (predecessors << jnp.uint32(1))


def _two_blockers(facts, original_ready, chop_slots):
    """Find original giver exclusions without borrowing recipient visibility.

    Args:
        facts: Original permissions and conditioned readers [B, R, cards].
        original_ready: Pre-clue permissions for those same observers.
        chop_slots: Original literal Chop positions [B, P], or H if absent.

    Returns:
        Two Save identities excluded by the original giver's information.
    """
    # Preserve the factual rule's established reader choices exactly. Rejected
    # receiver readings use the same predicate with their own prepared words.
    source = jnp.where(facts.owners == facts.giver[..., None], facts.support,
                       jnp.where(facts.owners == facts.target[..., None],
                                 facts.conditioned, facts.conditioned_sources))
    return _blockers_from_sources(facts, original_ready, chop_slots, source)


def _routes(fives, twos, critical):
    """Pack the clue's admitted Save identities with their separate named kinds.

    Args:
        fives: Five Save identity words [B, R].
        twos: Two Save identity words [B, R].
        critical: Critical Save identity words [B, R].

    Returns:
        Stage-free SaveRoutes and their combined identity word.
    """
    # Each actual clue contains at most five identities. The Save classes are
    # exclusive per identity, so retaining all of them needs just five slots.
    masks = fives | twos | critical
    identities = jnp.arange(hsm_types.NUM_IDENTITIES, dtype=jnp.int32)
    allowed = (masks[..., None] & (jnp.uint32(1) << identities)) != 0
    selected = jnp.sort(jnp.where(allowed, identities, 25), axis=-1)[..., :5]
    alive = selected < 25
    selected = jnp.where(alive, selected, -1)
    words = jnp.left_shift(jnp.uint32(1), jnp.maximum(selected, 0).astype(jnp.uint32))
    kinds = jnp.where((fives[..., None] & words) != 0, 3,
                      jnp.where((twos[..., None] & words) != 0, 4, 5))
    kinds = jnp.where(alive, kinds, 0).astype(jnp.uint8)

    return records.make_save_routes(selected, kinds, alive), masks


def build(candidate_masks, clue, facts, original_ready, chop_slots, remaining,
          *, receiver_sources=None):
    """Admit all named Saves from shared eligibility and original source facts.

    Args:
        candidate_masks: Useful, unplayable Chop identities [B, R] that meet
            the public prerequisites of a named Save.
        clue: Public clue kind and value, with one actual clue per game.
        facts: Original and conditioned connection readers [B, R, ...].
        original_ready: Pre-pass permissions for the same observers [B, R, ...].
        chop_slots: Original literal Chop positions for every owner [B, P].
        remaining: Public unplayed, undiscarded physical copies [B, 25].
        receiver_sources: Optional prepared recipient-reader words [B, R, cards]
            used only to qualify rejected receiver interpretations.

    Returns:
        All admitted Five, Two and Critical Save alternatives, with no pending
        heuristic questions. The shared connection builder retains existing Play
        dependencies while excluding new responses for these saved identities.
    """
    # The common producer already required Chop and a useful future identity.
    # Distinguish public classes before checking their original source facts.
    identities = jnp.arange(hsm_types.NUM_IDENTITIES)
    bits = jnp.left_shift(jnp.uint32(1), identities.astype(jnp.uint32))
    rank = identities % 5
    rank_five = (clue.kind == 1) & (clue.value == 4)
    fives = candidate_masks & jnp.where(rank_five[:, None],
        provenance.union(jnp.where(rank == 4, bits, 0), -1), 0)
    critical_bits = provenance.union(jnp.where((rank != 4) & (remaining == 1), bits, 0), -1)
    critical = candidate_masks & critical_bits[:, None]

    # Two Save reserves an untouched pair only when no independent off-Chop
    # copy or originally playable protected predecessor already supplies it.
    rank_two = (clue.kind == 1) & (clue.value == 1)
    available = (rank == 1) & (remaining[:, None] == 2)
    available &= facts.heights[..., identities // 5] == 0
    twos = candidate_masks & provenance.union(jnp.where(available, bits, 0), -1)
    twos &= jnp.where(rank_two[:, None], ~_two_blockers(facts, original_ready, chop_slots), 0)
    routes, masks = _routes(fives, twos, critical)

    # Keep recipient exclusions outside the original verdict and route bank.
    # Admission applies them only when the giver's clue was not accepted.
    receiver_blocked = None
    if receiver_sources is not None:
        receiver_blocked = _blockers_from_sources(
            facts, original_ready, chop_slots, receiver_sources)
    return SaveResult(routes, masks, jnp.zeros_like(masks), receiver_blocked)
