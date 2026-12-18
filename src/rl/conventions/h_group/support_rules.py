"""Share bounded physical-count and useful-copy propagation rules."""

import math

import jax
import jax.numpy as jnp

from . import duplicates, prompt_waits, provenance


def _combine_donors(donors, width, merge):
    """Join card contributions with the same rule in either storage layout.

    Args:
        donors: Identity words in a card array or a tuple of individual cards.
        width: Packed counter words carried for each group of donors.
        merge: Associative count or useful-copy operation for two groups.

    Returns:
        Packed counters after joining all donor cards once.
    """
    # A full scope uses an ordinary card-axis reduction. Each donor starts
    # with its identity word in the low bits and no repeats or carries.
    if not isinstance(donors, tuple):
        blank = jnp.zeros_like(donors)
        zero = jnp.asarray(0, donors.dtype)
        values = (donors,) + (blank,) * (width - 1)
        return jax.lax.reduce(values, (zero,) * width, merge, (0,))

    # Short concealed hands already have separate words. Trace the same
    # balanced reduction without stacking and splitting them on every pass.
    empty = (jnp.uint32(0),) * (width - 1)
    level = [(word, *empty) for word in donors]
    while len(level) > 1:
        pairs = zip(level[::2], level[1::2])
        reduced = [merge(left, right) for left, right in pairs]
        if len(level) % 2:
            reduced.append(level[-1])
        level = reduced
    return level[0]


def _add_counts(left, right):
    """Add physical copy counts for all identities in three packed words.

    Args:
        left: Low bit, pair bit and four-or-more flag for one set of cards.
        right: Matching packed counts for another disjoint set of cards.

    Returns:
        Counts modulo four and a flag for every count that reached four.
    """
    # Each identity has its own binary counter. A pair of ones carries into
    # twos, and a second carry permanently records that four was reached.
    low, pairs, full = left
    other_low, other_pairs, other_full = right
    carry = low & other_low
    different = pairs ^ other_pairs
    overflow = (pairs & other_pairs) | (different & carry)
    return low ^ other_low, different ^ carry, full | other_full | overflow


def _donor_thresholds(donors):
    """Return packed identity words with at least one to four singleton donors.

    Args:
        donors: Packed identity words for singleton donors, with zero for other
            cards.

    Returns:
        Four packed words for identities supplied at least one, two, three and
        four times.
    """

    # A card contributes either zero or one. One associative reduction keeps
    # the original card axis intact, even when a hand has empty slots.
    low, pairs, four = _combine_donors(donors, 3, _add_counts)
    two = pairs | four
    return low | two, two, four | (low & pairs), four


def _merge_donors(left, right):
    """Combine two groups of promises and remember repeated identities.

    Args:
        left: Identities supplied once or more and twice or more on one side.
        right: The corresponding words on the other side.

    Returns:
        Identity words for at least one and at least two promises overall.
    """
    # A repeat already occurred on one side or appears once on each side.
    first, repeated = left
    other, other_repeated = right
    return first | other, repeated | other_repeated | (first & other)


def _repeated_donors(donors):
    """Return identities supplied at least once and at least twice.

    Args:
        donors: Packed identity words for singleton donors, with zero for other
            cards.

    Returns:
        Packed words for identities supplied at least once and at least twice.
    """

    # Each card starts with no repeats. Let XLA join whole sets directly
    # without padding or slicing the card axis at each level.
    return _combine_donors(donors, 2, _merge_donors)


def _copy_counts(donors):
    """Count all physical identities with one sum across the current cards.

    Args:
        donors: Identity words for the cards in one scope.

    Returns:
        Integer counts in the same order as physical capacities.
    """
    # Within a rank each colour starts five bits after the last. A scope has
    # at most twenty cards, so even contradictory promises cannot carry from
    # one colour to the next. The five sums retain all 25 independent counts.
    ranks = jnp.arange(5, dtype=jnp.uint32)
    units = (donors[:, None] >> ranks) & jnp.uint32(prompt_waits.ONES)
    packed = jnp.sum(units, axis=0)
    shifts = jnp.uint32(5) * ranks[:, None]
    return ((packed >> shifts) & jnp.uint32(31)).ravel().astype(jnp.int32)


def _join_evidence(changed, donors, evidence, targets=None):
    """Fold donor groups into each card's evidence as they are read.

    Args:
        changed: Identities to explain or consider excluding for each card.
        donors: Qualified identity masks for the original positions.
        evidence: Stable dependency words associated with each donor.
        targets: Stable target bits if the donor must be independent.

    Returns:
        Dependencies from every matching donor and their exclusions.
    """
    # Freeze the entire source snapshot for a sweep. Four parallel columns
    # suffice to process a hand at a time without a 20 by 20 reader table.
    width = math.gcd(4, donors.size)
    shape = (changed.size, width)
    low = high = excluded = jnp.zeros(shape, dtype=jnp.uint32)
    for begin in range(0, donors.size, width):
        slots = slice(begin, begin + width)
        first, second = evidence[slots, 0], evidence[slots, 1]
        removed = changed[:, None] & donors[slots]
        relevant = removed != 0

        # A pending duty has to be independent of this particular card.
        # Keep the veto local so it can never suppress a different witness.
        if targets is not None:
            overlap = (targets[:, 0, None] & first) | (targets[:, 1, None] & second)
            relevant &= overlap == 0
            excluded |= jnp.where(relevant, removed, 0)
        low |= jnp.where(relevant, first, 0)
        high |= jnp.where(relevant, second, 0)

    # Union is associative, including when two cards named the same identity.
    proof = provenance.union(jnp.stack((low, high), axis=1), -1)
    return proof, provenance.union(excluded, -1)


def proof_for_changes(changed, donor_masks, dependencies):
    """Join exactly the donor evidence used by each removed identity.

    Args:
        changed: Identity bits removed from each current card domain [C].
        donor_masks: Packed identities supplied by each independent donor [C].
        dependencies: Original reader dependency pairs [C, 2] for the supplied
            words.

    Returns:
        Reader dependency pairs containing exactly donors of the removed
        identities.
    """

    # The sweep already decided which identities to remove from each card.
    return _join_evidence(changed, donor_masks, dependencies)[0]


def count_sweep(support, dependencies, hidden, capacity):
    """Remove identities whose physical copies are already forced elsewhere.

    Args:
        support: Current shared identity words [C] before this local deduction.
        dependencies: Original reader dependency pairs [C, 2] for the supplied
            words.
        hidden: Whether each current card is concealed in this observer/owner
            scope.
        capacity: Remaining standard-deck physical copies per identity [25], at
            most three.

    Returns:
        Narrowed identity words and their accumulated original-reader
        dependencies.
    """

    # All recipients read the same previous pass, so card order cannot matter.
    bits = jnp.left_shift(jnp.uint32(1), jnp.arange(25, dtype=jnp.uint32))
    donors = jnp.where(hidden & duplicates.singleton(support), support, 0)
    exhausted = (capacity <= 3) & (_copy_counts(donors) >= capacity)
    ordinary = provenance.union(jnp.where(exhausted, bits, 0), 0)
    # A singleton either survives or becomes empty and is restored below.
    # Only non-singletons can change, so own-donor subtraction is unnecessary.
    proposed = support & ~ordinary
    changed = jnp.where(hidden & (proposed != 0), support ^ proposed, 0)
    proof = proof_for_changes(changed, donors, dependencies)
    return support & ~changed, dependencies | proof


def strong_sweep(support, dependencies, strong, dead, bits):
    """Apply accepted useful-copy uniqueness without conflating dead copies.

    Args:
        support: Current shared identity words [C] before this local deduction.
        dependencies: Original reader dependency pairs [C, 2] for the supplied
            words.
        strong: Whether each card carries an independently mandatory useful
            promise.
        dead: Packed identities made permanently unusable by public progress.
        bits: Two-word stable-card membership for every current position [C, 2].

    Returns:
        Identity words after useful-copy exclusion and the evidence for each
        change.
    """

    # A dead alternative can still be the card's actual identity. Only an
    # independently certain live identity can spend another useful copy.
    live = support & ~dead
    donors = jnp.where(strong & duplicates.singleton(support), live, 0)
    identities = jnp.uint32(1) << jnp.arange(25, dtype=jnp.uint32)
    one = provenance.union(donors, 0)
    two = provenance.union(jnp.where(_copy_counts(donors) >= 2, identities, 0), 0)
    remove = (one & ~donors) | two
    proposed = support & ~remove
    # Two mandatory useful cards cannot both spend the same live copy. Keep
    # the empty result so the enclosing local scope reports that contradiction.
    changed = jnp.where(strong, support ^ proposed, 0)
    proof = proof_for_changes(changed, donors, dependencies | bits)
    return support & ~changed, dependencies | proof


def refine_useful_alternatives(support, proof, donors, evidence, strong, dead, bits):
    """Prefer distinct live alternatives for independent useful promises.

    Args:
        support: Current identity words for every card in this reader scope.
        proof: Dependencies behind those identity words.
        donors: Separately qualified useful identity words, or zero.
        evidence: Original source and reader dependencies for each donor.
        strong: Cards carrying independently admitted useful promises.
        dead: Publicly unusable identity word.
        bits: Stable original-card membership for every current position.

    Returns:
        Refined support and dependencies, preserving the last live alternative.
    """
    # A source cannot use its target as evidence or donate to itself. This is
    # useful-copy reasoning; it never changes ordinary physical Grounded facts.
    eligible = jnp.where(strong, support, 0)
    learned, excluded = _join_evidence(eligible, donors, evidence, bits)

    # Consider all reservations together before accepting any of them. Exact
    # duplicates and cards left with only Trash keep their original identities.
    refine = ((support & ~excluded) & ~dead) != 0
    excluded = jnp.where(refine, excluded, 0)
    learned = jnp.where(refine[:, None], learned, 0)
    return support & ~excluded, proof | learned


def advance(support, dependencies, strong, hidden, capacity, dead, bits):
    """Apply one shared physical-count pass followed by useful-copy exclusion.

    Args:
        support: Current shared identity words [C] before this local deduction.
        dependencies: Original reader dependency pairs [C, 2] for the supplied
            words.
        strong: Whether each card carries an independently mandatory useful
            promise.
        hidden: Whether each current card is concealed in this observer/owner
            scope.
        capacity: Remaining standard-deck physical copies per identity [25], at
            most three.
        dead: Packed identities made permanently unusable by public progress.
        bits: Two-word stable-card membership for every current position [C, 2].

    Returns:
        Updated support words and dependencies after the fixed pair of
        deductions.
    """

    # Local lane views and whole scopes use exactly the same propagation order.
    support, dependencies = count_sweep(support, dependencies, hidden, capacity)
    return strong_sweep(support, dependencies, strong, dead, bits)
