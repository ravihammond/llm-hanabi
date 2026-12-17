"""Close adjustable card domains while retaining fixed visible donor facts."""

from typing import NamedTuple

import jax
import jax.numpy as jnp

from . import duplicates, provenance, support_rules, workers


class Geometry(NamedTuple):
    """Hold compact adjustable positions and shared fixed-copy premises."""

    indices: jax.Array
    valid: jax.Array
    hidden: jax.Array
    strong: jax.Array
    capacity_words: jax.Array
    external_once: jax.Array
    external_twice: jax.Array
    external: jax.Array
    dead: jax.Array


def prepare(indices, cards, support, strong, hidden, capacity, dead):
    """Prepare fixed visible suppliers once before closing ten alternatives.

    Args:
        indices: Adjustable current positions, padded with the card-count
            sentinel C.
        cards: Current stable card IDs [C], with -1 for empty hand slots.
        support: Current shared identity words [C] before this local deduction.
        strong: Whether each card carries an independently mandatory useful
            promise.
        hidden: Whether each current card is concealed in this observer/owner
            scope.
        capacity: Remaining standard-deck physical copies per identity [25], at
            most three.
        dead: Packed identities made permanently unusable by public progress.

    Returns:
        Shared compact geometry containing capacities and fixed visible donor
        summaries.
    """

    # Prepare fixed visible facts once; only concealed domains change between
    # alternatives.
    valid = indices < cards.shape[0]
    safe = jnp.minimum(indices, cards.shape[0] - 1)
    inside = jnp.any(jnp.arange(cards.shape[0])[:, None] == indices[None], -1)
    external = ~inside & (cards >= 0)
    donors = jnp.where(
        external & strong & duplicates.singleton(support), support & ~dead, 0
    )
    once, twice = support_rules._repeated_donors(donors)
    identities = jnp.uint32(1) << jnp.arange(25, dtype=jnp.uint32)
    capacities = jnp.stack(
        [
            provenance.union(
                jnp.where(
                    capacity <= 0 if count == 0 else capacity == count,
                    identities,
                    0,
                ),
                0,
            )
            for count in range(4)
        ]
    )
    return Geometry(
        indices,
        valid,
        hidden[safe] & valid,
        strong[safe] & valid,
        capacities,
        once,
        twice,
        external,
        dead,
    )


def _singleton(word, eligible):
    """Return a card's sole identity when it qualifies as a donor.

    Args:
        word: Candidate identities of a single card or an array of cards.
        eligible: Cards participating in the current deduction.

    Returns:
        Singleton words, with zero for every other card.
    """
    # A certain identity can contribute one copy. An uncertain card cannot.
    return jnp.where(eligible & duplicates.singleton(word), word, 0)


def _count(words, hidden, capacity_words):
    """Apply exact ordinary exhaustion only to adjustable concealed cards.

    Args:
        words: Mutable identity words at the prepared adjustable positions.
        hidden: Concealed cards participating in the physical count.
        capacity_words: Identity words for each remaining physical count.

    Returns:
        Words after count exhaustion, preserving each old word if narrowing
        would empty it.
    """

    # Singleton donors remove exhausted choices without turning an ordinary
    # count into a contradiction.
    donors = jax.tree.map(_singleton, words, hidden)
    one, two, three, _ = support_rules._donor_thresholds(donors)
    zero, first, second, third = capacity_words
    ordinary = zero | (first & one) | (second & two) | (third & three)

    def narrow(word, concealed):
        """Keep the last alternative when ordinary exhaustion would empty it."""
        # A removed singleton would become empty and is restored here too.
        proposed = word & ~ordinary
        return jnp.where(concealed & (proposed != 0), proposed, word)

    return jax.tree.map(narrow, words, hidden)


def _strong(words, possible, strong, geometry):
    """Include fixed visible donors and detect their useful-copy conflicts.

    Args:
        words: Mutable identity words at the prepared adjustable positions.
        possible: Whether this original alternative remains compatible with its
            readers.
        strong: Cards that carry a useful-copy promise.
        geometry: Shared adjustable positions, capacity words and fixed visible
            donor facts.

    Returns:
        Words after useful-copy exclusion and compatibility including visible
        donor conflicts.
    """

    # Combine hidden and visible promises before deciding whether a useful copy
    # was spent twice.
    def useful(word, promised):
        """Count only a promised singleton whose identity remains useful."""
        # Check certainty before removing dead alternatives from the word.
        return _singleton(word, promised) & ~geometry.dead

    donors = jax.tree.map(useful, words, strong)
    once, twice = support_rules._repeated_donors(donors)
    repeated = twice | geometry.external_twice | (once & geometry.external_once)
    all_donors = once | geometry.external_once

    def exclude(word, donor, promised):
        """Keep a card's own promise unless another card needs it as well."""
        # A repeat can refute the entire lane, so keep an empty result here.
        remove = (all_donors & ~donor) | repeated
        return jnp.where(promised, word & ~remove, word)

    words = jax.tree.map(exclude, words, donors, strong)
    # A fixed visible singleton can only be retained or refuted. Refutation
    # makes the lane impossible before any of its domains can be consumed.
    possible &= (repeated & geometry.external_once) == 0
    return words, possible


def close_words(words, possible, geometry):
    """Run four physical and useful-copy passes on the adjustable cards.

    Args:
        words: Compact identity words after the original stage restrictions.
        possible: Whether the alternative remains compatible with its readers.
        geometry: Shared adjustable positions, capacities and visible donors.

    Returns:
        Updated adjustable words and the remaining compatibility flag.
    """
    # Keep every game and alternative batched. Only the short card axis is
    # split on GPU, allowing adjacent deductions to share scalar expressions.
    hidden, strong = geometry.hidden, geometry.strong
    split = workers.parallel_tiles() and words.shape[0] > 0
    if split:
        words, hidden, strong = tuple(words), tuple(hidden), tuple(strong)

    def propagate(_, current):
        """Preserve the original physical-then-useful pass order.

        Args:
            _: Unused fixed-pass index; all four passes still execute.
            current: The prior pass's compact words and compatibility flag.

        Returns:
            The next concealed words and compatibility flag.
        """

        # Apply physical exhaustion before useful-copy exclusion in this fixed
        # pass.
        words, valid = current
        counted = _count(words, hidden, geometry.capacity_words)
        return _strong(counted, valid, strong, geometry)

    # Both lane layouts use this exact sequence. On GPU expose all four passes
    # to the compiler so it can fuse adjacent work inside each clue group.
    words, possible = jax.lax.fori_loop(
        0, 4, propagate, (words, possible), unroll=split)
    return (jnp.stack(words) if split else words), possible


def close(domains, possible, certified, cards, geometry):
    """Run all four original deductions with only adjustable domains carried.

    Args:
        domains: Current identity words for this one alternative [C].
        possible: Whether this original alternative remains compatible with its
            readers.
        certified: Whether this alternative has sufficient local supplier
            certificates.
        cards: Current stable card IDs [C], with -1 for empty hand slots.
        geometry: Shared adjustable positions, capacity words and fixed visible
            donor facts.

    Returns:
        Full-card domains, compatibility and certificate flags after all four
        local passes.
    """
    # Carry adjustable words through every pass and publish them back into their
    # original positions.
    safe = jnp.minimum(geometry.indices, cards.shape[0] - 1)
    words = jnp.where(geometry.valid, domains[safe], 0)
    possible &= jnp.all(~geometry.external | (domains != 0))
    words, possible = close_words(words, possible, geometry)
    domains = domains.at[geometry.indices].set(words, mode="drop")
    possible &= jnp.all((cards < 0) | (domains != 0))
    return domains, possible, certified & possible
