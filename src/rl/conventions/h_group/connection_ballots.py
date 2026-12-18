# Copyright (c) 2026 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Choose the four original suppliers without revisiting each card at each step."""

from typing import NamedTuple

import jax
import jax.numpy as jnp

from . import connection_timing, workers


class Votes(NamedTuple):
    """Keep each question as a word of current card positions."""

    eligible: jax.Array
    sources: jax.Array
    witness: jax.Array
    independent: jax.Array
    finesse: jax.Array
    original: jax.Array
    permission: jax.Array
    retained: jax.Array
    compatible: jax.Array
    ordinary: jax.Array
    frontier: jax.Array
    collective: jax.Array
    visible: jax.Array


class Table(NamedTuple):
    """Keep one bit per card, with adjacent cards belonging to the same owner."""

    starts: jax.Array
    seats: jax.Array
    own: jax.Array
    target: jax.Array
    external: jax.Array
    present: jax.Array
    conditional: jax.Array
    useful: jax.Array


class Supplier(NamedTuple):
    """Separate original response geometry from the giver's own certificate.

    Clued suppliers compete on current-card membership. Once the rule has
    chosen a window, its candidates become the original IDs in response order.
    """

    role: jax.Array
    candidates: jax.Array
    conditional: jax.Array
    owner_count: jax.Array
    independent: jax.Array
    giver_valid: jax.Array
    possible_owners: jax.Array
    inferred: jax.Array
    structural_possible: jax.Array | bool = False


def pack(*flags):
    """Collect every answer about the same hand in one reduction.

    Args:
        *flags: Parallel tests with one Boolean per current physical position.

    Returns:
        One card membership word per test, in the original question order.
    """
    # Every predicate tests the same physical slots. Keeping their reductions
    # together avoids building a separate question-by-card array for each rank.
    bits = jnp.uint32(1) << jnp.arange(flags[0].size, dtype=jnp.uint32)
    words = tuple(jnp.where(selected, bits, 0) for selected in flags)

    def combine(left, right):
        """Combine disjoint positions independently for each test."""
        # No position can change owners while reading this original hand.
        return tuple(x | y for x, y in zip(left, right, strict=True))

    return jax.lax.reduce(words, (jnp.uint32(0),) * len(words), combine, (0,))


def prepare(facts):
    """Record immutable hand positions and original conditions for one clue."""
    # A low bit marks each hand. Multiplying by the hand mask fills exactly
    # that block, regardless of the number of players at this table.
    players = facts.required.size
    hand = facts.cards.size // players
    full = jnp.uint32((1 << hand) - 1)
    starts = jnp.uint32(sum(1 << i for i in range(0, facts.cards.size, hand)))
    seats = jnp.uint32(1) << jnp.arange(players, dtype=jnp.uint32) * jnp.uint32(hand)
    present, conditional, useful = pack(
        facts.cards >= 0, facts.conditions, facts.useful_copy_guaranteed)
    return Table(starts, seats, seats[facts.observer] * full, seats[facts.target] * full,
                 facts.observer != facts.giver, present, conditional, useful)


def _owners(table, cards, hand):
    """Fold one or more cards of a hand into its first bit."""
    # Combine pairs and then groups of four. Five-card hands add their last
    # card separately so a neighbouring hand cannot contribute a vote.
    pairs = cards | (cards >> jnp.uint32(1))
    joined = pairs | (pairs >> jnp.uint32(2))
    if hand == 5:
        joined |= cards >> jnp.uint32(4)
    return joined & table.starts


def _single(bits):
    """Recognise an unambiguous supplier."""
    # A singleton disappears after clearing the first set bit.
    return (bits != 0) & ((bits & (bits - jnp.uint32(1))) == 0)


def _fallback(table, votes, eligible, established, hand):
    """Keep a compatible original duty when direct recognition is unavailable."""
    # An older hidden Prompt remains intact when there is a useful copy the
    # observer cannot already explain by a retained Play.
    compatible = eligible & votes.compatible
    useful = compatible & table.own & table.useful & ~votes.retained
    preserve = table.external & (useful != 0)
    hidden = table.target | jnp.where(preserve, jnp.uint32(0), table.own)
    choices = compatible & (established | (hidden & votes.retained))
    owners = _owners(table, choices, hand)
    unique = _single(owners)
    selected = choices & ((owners & -owners) * jnp.uint32((1 << hand) - 1))
    inferred = unique & table.external & ((owners & table.own) != 0)
    inferred &= ((owners & table.target) == 0) & ((choices & established) == 0)
    return selected, unique, inferred


def _direct(table, votes, eligible, established, hand):
    """Prefer existing protected Plays and preserve ambiguous shared copies."""
    # Each hand contributes at most one vote, even if several cards qualify.
    possible = _owners(table, eligible, hand)
    proven = _owners(table, eligible & votes.witness, hand) | (votes.collective & possible)
    old = eligible & (established | (votes.independent & votes.finesse))
    guaranteed = old & votes.independent
    ordinary = _owners(table, guaranteed, hand) & ~votes.collective
    ordinary |= votes.collective & ~_owners(table, eligible & ~old, hand)
    ordinary &= proven
    preferred = jnp.where(ordinary != 0, ordinary, proven)

    # Multiple hands can jointly supply a rank only with bounded guarantees.
    selected = preferred * jnp.uint32((1 << hand) - 1)
    copies = guaranteed & selected
    shared = jax.lax.population_count(_owners(table, copies, hand)) > 1
    shared &= jax.lax.population_count(copies) <= hand
    chosen = jnp.where(ordinary != 0, old, eligible) & selected
    basis = jnp.where((votes.collective & preferred) != 0, eligible, guaranteed) & selected
    independent = (ordinary != 0) & ((basis & table.conditional) == 0)
    independent = jnp.where(shared, (copies & ~table.conditional) != 0, independent)
    resolved = shared | _single(preferred)
    role = jnp.where(shared | (ordinary != 0), 1, 2)
    count = jax.lax.population_count(proven).astype(jnp.int32)
    return resolved, jnp.where(shared, copies, chosen), role, independent, count, possible, old


def choose(table, votes, established, committed, hand):
    """Resolve one original response using only previously recorded votes."""
    # Committed cards are withheld only if an actual replacement exists.
    available = votes.eligible & ~committed
    eligible = jnp.where((available & votes.sources) != 0, available, votes.eligible)
    direct, cards, role, independent, count, possible, old = _direct(
        table, votes, eligible, established, hand)
    fallback, unique, inferred = _fallback(table, votes, eligible, established, hand)

    # A hidden existing Play precedes a new Prompt. An otherwise compatible
    # retained duty has priority over a mere inference about the observer.
    play = (old & table.own) != 0
    hidden = jnp.where(play, old, eligible) & table.own
    infer = table.external & (hidden != 0) & (count == 0) & (play | ~unique)
    alternative = jnp.where(infer, jnp.where(play, 1, 2), unique.astype(jnp.int32))
    role = jnp.where(direct, role, alternative)
    cards = jnp.where(direct, cards, jnp.where(infer, hidden, fallback))
    return Supplier(role, cards, jnp.bool_(False), count, direct & independent,
                    direct | infer, possible, ~direct & (infer | inferred),
                    (possible != 0) | (role != 0))


def expand(table, cards, supplier):
    """Return original card IDs newest first after all four stages are final."""
    # Positions carry the original newest-first ordering regardless of the
    # card ID. Extract the highest bit first, leaving empty padding untouched.
    remaining = supplier.candidates
    positions = []
    for _ in range(5):
        index = jnp.int32(31) - jax.lax.clz(remaining).astype(jnp.int32)
        positions.append(index)
        remaining &= ~(jnp.uint32(1) << index.astype(jnp.uint32))
    positions = jnp.stack(positions, -1)
    identifiers = jnp.where(positions >= 0, cards[jnp.maximum(positions, 0)], -1)
    owners = (supplier.possible_owners[..., None] & table.seats) != 0
    return supplier._replace(candidates=identifiers, possible_owners=owners)


def _record(supplier, certified):
    """Keep the response and its owner alternatives in two independent words."""
    # Standard Hanabi holds at most twenty cards. The remaining bits preserve
    # the selected role, all five possible owner counts and the evidence flags.
    word = supplier.candidates | (supplier.role.astype(jnp.uint32) << 20)
    word |= supplier.owner_count.astype(jnp.uint32) << 22
    word |= supplier.independent.astype(jnp.uint32) << 25
    word |= supplier.giver_valid.astype(jnp.uint32) << 26
    word |= supplier.inferred.astype(jnp.uint32) << 27
    word |= certified.astype(jnp.uint32) << 28
    return word, supplier.possible_owners


def _read(words, possible):
    """Restore ordinary suppliers after the ordered prefix has finished."""
    # Clued alternatives are never conditional. Blind windows are chosen later.
    role = ((words >> 20) & 3).astype(jnp.int32)
    candidates = words & ((1 << 20) - 1)
    count = ((words >> 22) & 7).astype(jnp.int32)
    independent = (words & (1 << 25)) != 0
    valid = (words & (1 << 26)) != 0
    inferred = (words & (1 << 27)) != 0
    certified = (words & (1 << 28)) != 0
    supplier = Supplier(role, candidates, jnp.zeros_like(independent), count,
                        independent, valid, possible, inferred, (possible != 0) | (role != 0))
    return supplier, certified


def stages(facts, table, votes, active, saved):
    """Advance only the ordinary prefix, commitments and previous certificates.

    Args:
        facts: Original knowledge of one observer.
        table: Fixed visibility and ownership of all current cards.
        votes: Original candidate and permission words for each rank.
        active: Prerequisites needed for the current focus.
        saved: Whether an admitted Save can extend an ordinary prefix.

    Returns:
        Ordered suppliers, refinement, timing cutoffs and stage certificates.
    """
    # Every vote was taken on the unmodified table. Just the selected
    # permission, commitments and prefix status can change between stages.
    players = facts.required.size
    hand = facts.cards.size // players

    def advance(carry, values):
        """Use a previous Save refinement only after an ordinary response."""
        # Earlier accepted ranks may make later ordinary Plays available.
        ordinary, refined, independent, committed = carry
        vote, needed = values
        allowed = jnp.where(refined, ~jnp.uint32(0), table.target)
        additional = jnp.where(saved & ordinary, vote.permission & allowed, jnp.uint32(0))
        supplier = choose(table, vote, vote.original | additional, committed, hand)
        member = supplier.candidates & table.present

        # A new response cannot create its own permission. Independent
        # prerequisites alone permit using the hypothetical stack frontier.
        established = jnp.where(independent, vote.frontier, vote.ordinary)
        basis = member & vote.independent
        certified = (supplier.role != 0) & ((member & ~established) == 0)
        certified &= (basis != 0) & ((basis & table.conditional) == 0)
        replaceable = supplier.inferred & (supplier.role == 1) & ~certified & vote.visible
        commit = needed & (supplier.role != 0) & _single(supplier.candidates) & ~replaceable
        committed |= jnp.where(commit, member, jnp.uint32(0))
        independent &= ~needed | supplier.independent | certified
        new = ((member & additional & table.target) != 0) & ((member & vote.original) == 0)
        refined |= needed & (supplier.role == 1) & new
        ordinary &= ~needed | (supplier.role == 1)
        return (ordinary, refined, independent, committed), _record(supplier, certified)

    initial = (jnp.bool_(True), jnp.bool_(False), jnp.bool_(True), jnp.uint32(0))
    (_, refined, _, _), records = jax.lax.scan(
        advance, initial, (votes, active), unroll=workers.parallel_tiles())
    suppliers, certified = _read(*records)

    # All cutoffs can be read together once the original responses are fixed.
    positions = _owners(table, suppliers.candidates & table.present, hand)
    owners = (positions[:, None] & table.seats) != 0
    distances = connection_timing.turns_to_receiver(jnp.arange(players), facts.target, players)
    cutoff = jnp.min(jnp.where(owners, distances, players + 1), -1)
    return expand(table, facts.cards, suppliers), refined, jnp.where(cutoff <= players, cutoff, 0), certified
