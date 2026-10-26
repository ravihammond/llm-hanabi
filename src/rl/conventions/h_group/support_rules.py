"""Share bounded physical-count and useful-copy propagation rules."""

import jax
import jax.numpy as jnp

from . import duplicates, provenance


def _donor_thresholds(donors):
    """Return packed identity words with at least one to four singleton donors.

    Args:
        donors: Packed identity words for singleton donors, with zero for other
            cards.

    Returns:
        Four packed words for identities supplied at least one, two, three and
        four times.
    """

    # Count each identity in parallel, carrying pairs of unit bits into the next
    # weight.
    if donors.shape[0] == 0:
        return (jnp.uint32(0),) * 4
    # A full adder preserves each identity count as low + 2 * carry. Compress
    # only the unit plane: the remaining problem needs one/two carry thresholds,
    # not a complete binary population count or four saturated words per node.
    low, carries = donors, []
    while low.shape[0] > 2:
        triples = low.shape[0] // 3
        a, b, c = low[: 3 * triples].reshape((triples, 3)).T
        different = a ^ b
        carries.append((a & b) | (different & c))
        low = jnp.concatenate((different ^ c, low[3 * triples :]))
    if low.shape[0] == 2:
        parity = low[0] ^ low[1]
        carries.append((low[0] & low[1])[None])
    else:
        parity = low[0]
    if not carries:
        return parity, jnp.uint32(0), jnp.uint32(0), jnp.uint32(0)
    two, four = _repeated_donors(jnp.concatenate(carries))
    return parity | two, two, four | (parity & two), four


def _repeated_donors(donors):
    """Return identities supplied at least once and at least twice.

    Args:
        donors: Packed identity words for singleton donors, with zero for other
            cards.

    Returns:
        Packed words for identities supplied at least once and at least twice.
    """

    # Join adjacent donor sets while remembering identities that occur on both
    # sides.
    size = 1 << (donors.shape[0] - 1).bit_length()
    one = jnp.pad(donors, (0, size - donors.shape[0]))
    two = jnp.zeros_like(one)
    while one.shape[0] > 1:
        a, b = one[::2], one[1::2]
        two = two[::2] | two[1::2] | (a & b)
        one = a | b
    return one[0], two[0]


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

    # A donor contributes exactly when its identity is among the removed bits.
    # Reading this incidence directly avoids constructing the identity axis
    # twice.
    contributes = (changed[:, None] & donor_masks[None]) != 0
    return provenance.union(
        jnp.where(contributes[..., None], dependencies[None], 0), 1
    )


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
    one, two, three, _ = _donor_thresholds(donors)
    zero = provenance.union(jnp.where(capacity <= 0, bits, 0), 0)
    first = provenance.union(jnp.where(capacity == 1, bits, 0), 0)
    second = provenance.union(jnp.where(capacity == 2, bits, 0), 0)
    third = provenance.union(jnp.where(capacity == 3, bits, 0), 0)
    ordinary = zero | (first & one) | (second & two) | (third & three)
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
    one, two = _repeated_donors(donors)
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
    independent = ~provenance.intersects(evidence[None], bits[:, None])
    removed = support[:, None] & donors[None]
    contributes = strong[:, None] & independent & (removed != 0)
    excluded = provenance.union(jnp.where(contributes, removed, 0), 1)

    # Consider all reservations together before accepting any of them. Exact
    # duplicates and cards left with only Trash keep their original identities.
    refine = ((support & ~excluded) & ~dead) != 0
    contributes &= refine[:, None]
    excluded = jnp.where(refine, excluded, 0)
    learned = provenance.union(
        jnp.where(contributes[..., None], evidence[None], 0), 1)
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
