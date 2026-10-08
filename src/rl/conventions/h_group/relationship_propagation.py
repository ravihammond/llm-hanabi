"""Propagate compact identity relationships with fixed work and no hand trials.

Every pass reads one immutable set of domains and intersects independently
proved consequences. Four passes need not reach a fixed point: unresolved
records remain stored, and failing to derive a consequence is never a rejection.
The only truth-table axis contains the 32 occurrence subsets of five slots.
"""

import jax
import jax.numpy as jnp

from rl.conventions.h_group import hsm_types
from rl.conventions.h_group import identity_relationships as records


PASSES = 4
_TILE = 8
_FULL = hsm_types.FULL_IDENTITY_MASK


def _members(record, cards):
    """Locate retained Stable Card members in the supplied current slots.

    Args:
        record: Four packed relationship words.
        cards: Stable Card IDs, with negative absent slots.

    Returns:
        Boolean membership flags on the original slot coordinates.
    """
    # Metadata shares the high word, so mask it before looking above card 31.
    bits = jnp.uint32(1) << (jnp.maximum(cards, 0).astype(jnp.uint32) % 32)
    sources = jnp.where(cards < 32, record[0], record[1] & records._SOURCE_HIGH_MASK)
    return (cards >= 0) & ((sources & bits) != 0)


def _occurrences(record, cards, members):
    """Map fixed slot subsets to the record's ascending Stable Card order.

    Args:
        record: Packed original cohort and operator.
        cards: At most five observer card IDs.
        members: Present cohort membership in those slots.

    Returns:
        Slot occurrence flags and the corresponding five-bit table coordinates.
    """
    # Hand movement changes slots but never the original truth-table ordering.
    subsets = jnp.arange(32, dtype=jnp.uint32)
    choices = (subsets[:, None] & (jnp.uint32(1) << jnp.arange(cards.size))) != 0
    bits = jnp.uint32(1) << (jnp.maximum(cards, 0).astype(jnp.uint32) % 32)
    low = jnp.where(cards >= 32, record[0], record[0] & (bits - 1))
    high = jnp.where(cards >= 32, record[1] & records._SOURCE_HIGH_MASK & (bits - 1), 0)
    rank = jax.lax.population_count(low) + jax.lax.population_count(high)
    positions = jnp.where(members, jnp.uint32(1) << rank, 0)
    indices = jnp.bitwise_or.reduce(jnp.where(choices, positions, 0), axis=-1)
    return choices, indices


def _unary_support(domains, members, choices, identity, allowed):
    """Project one identity-occurrence condition without assigning full hands.

    Args:
        domains: Current packed identity masks on observer slots.
        members: Slots belonging to this condition.
        choices: The 32 fixed slot occurrence patterns.
        identity: Required identity index.
        allowed: Permitted occurrence patterns from the original record.

    Returns:
        Supported domains and whether any local occurrence pattern remains.
    """
    # A slot either has this identity or one of its other original identities.
    bit = jnp.uint32(1) << identity
    matching = (domains & bit) != 0
    different = (domains & ~bit) != 0
    compatible = jnp.where(choices, matching, different)
    allowed &= jnp.all(~members | compatible, axis=-1)
    yes = jnp.any(allowed[:, None] & choices, axis=0)
    no = jnp.any(allowed[:, None] & ~choices, axis=0)
    support = jnp.where(yes, bit, 0) | jnp.where(no, domains & ~bit, 0)
    return jnp.where(members, domains & support, domains), jnp.any(allowed)


def _coverage(record, cards, domains, visible_cards, visible_masks, identity):
    """Force the last possible supplier unless an original visible one suffices.

    Args:
        record: Shared coverage record retaining the complete source cohort.
        cards: Observer's current Stable Card IDs.
        domains: Observer's current identity domains.
        visible_cards: Other visible current card IDs, never the observer's hand.
        visible_masks: Matching singleton physical identities.
        identity: Required identity index.

    Returns:
        Necessary domain restrictions and local feasibility.
    """
    # Visibility may satisfy this query, but must not delete the stored clause.
    bit = jnp.uint32(1) << identity
    visible = jnp.any(_members(record, visible_cards) & ((visible_masks & bit) != 0))
    possible = _members(record, cards) & ((domains & bit) != 0)
    count = jnp.sum(possible)
    force = ~visible & (count == 1) & possible
    return jnp.where(force, domains & bit, domains), visible | (count > 0)


def _equality(domains, members):
    """Keep identities that every member of an equality cohort can hold.

    Args:
        domains: Current observer domains.
        members: Equality cohort slots.

    Returns:
        Intersected domains and local feasibility.
    """
    # Empty cohorts impose no restriction; nonmembers never contribute a mask.
    common = jnp.bitwise_and.reduce(jnp.where(members, domains, _FULL))
    return jnp.where(members, domains & common, domains), common != 0


def _exclusion(domains, members, payload):
    """Remove the opposite identity only after one NAND side becomes certain.

    Args:
        domains: Current observer domains.
        members: Original exclusion cohort.
        payload: Packed unordered identity pair.

    Returns:
        Sound domain restrictions and local feasibility.
    """
    # Possibility alone cannot choose which side of the exclusion will hold.
    first, second = records._pair_identities(payload)
    left, right = jnp.uint32(1) << first, jnp.uint32(1) << second
    left_known = jnp.any(members & (domains == left))
    right_known = jnp.any(members & (domains == right))
    forbidden = jnp.where(left_known, right, 0) | jnp.where(right_known, left, 0)
    result = jnp.where(members, domains & ~forbidden, domains)
    return result, ~jnp.any(members & (result == 0))


def _count_support(record, domains, members, choices, indices):
    """Propagate the record's four compact count-and-exclusion descriptors.

    Args:
        record: Encoded conjunction of at most four count limits.
        domains: Original domains for this simultaneous pass.
        members: Original cohort on current slots.
        choices: Fixed slot occurrence flags.
        indices: Corresponding original-cohort occurrence indices.

    Returns:
        Intersection of each descriptor's consequences and local feasibility.
    """
    # Each descriptor reads the same domains; later passes compose consequences.
    labels, limits, excluded = records._bundle_fields(record)

    def include(index, carry):
        """Intersect one descriptor while ignoring its unused sentinel.

        Args:
            index: Fixed descriptor position from zero through three.
            carry: Previously accumulated masks and local feasibility.

        Returns:
            Consequences including this descriptor if it is occupied.
        """
        # A padding label contributes no restriction even when its quota is zero.
        allowed = (jax.lax.population_count(indices) <= limits[index])
        allowed &= (indices & excluded[index]) == 0
        masks, feasible = _unary_support(domains, members, choices, labels[index], allowed)
        active = labels[index] < hsm_types.NUM_IDENTITIES
        return carry[0] & jnp.where(active, masks, _FULL), carry[1] & (~active | feasible)

    return jax.lax.fori_loop(0, 4, include, (domains, jnp.asarray(True)))


def _record_support(record, cards, domains, observer, visible_cards, visible_masks):
    """Read one existing record without changing another observer's evidence.

    Args:
        record: Four original packed words.
        cards: Current observer card IDs.
        domains: Current observer identity masks.
        observer: Absolute observing seat.
        visible_cards: Card IDs visible to that observer.
        visible_masks: Their actual identity masks.

    Returns:
        Necessary restrictions and local feasibility, neutral for inactive rows.
    """
    # Record type determines a fixed local operator, never a branch search.
    payload, owner, kind = records._decode_metadata(record[1])
    members = _members(record, cards)
    choices, indices = _occurrences(record, cards, members)
    unary = lambda: _unary_support(domains, members, choices, payload,
                                   ((record[2] >> indices) & 1) != 0)
    operations = (
        lambda: (domains, jnp.asarray(True)), unary,
        lambda: _equality(domains, members),
        lambda: _exclusion(domains, members, payload),
        lambda: _count_support(record, domains, members, choices, indices),
        lambda: _coverage(record, cards, domains, visible_cards, visible_masks, payload),
    )
    masks, feasible = jax.lax.switch(kind.astype(jnp.int32), operations)
    active = (kind != 0) & ((owner == observer) | (kind == records._SHARED_COVERAGE))
    return jnp.where(active, masks, domains), ~active | feasible


def propagate(words, cards, domains, observer, visible_cards, visible_masks, *, passes=PASSES):
    """Run fixed simultaneous passes over an observer's compact relationships.

    Args:
        words: Original relationship records shaped [R, 4].
        cards: At most five observer Stable Card IDs, with -1 for empty slots.
        domains: Packed identity domains for those slots.
        observer: Absolute observing seat.
        visible_cards: Other visible current card IDs; hide the observer's IDs.
        visible_masks: Corresponding physical identities.
        passes: Static pass budget, normally four.

    Returns:
        Narrowed domains and a proved local-feasibility flag. True does not
        certify global satisfiability; false is a proved contradiction.
    """
    # Eight-record tiles bound scratch independently of the retained bank width.
    count = words.shape[0]
    padded = jnp.pad(words, ((0, (-count) % _TILE), (0, 0)))

    def sweep(_, carry):
        """Read one immutable domain snapshot and combine proved consequences.

        Args:
            _: Fixed pass ordinal.
            carry: Prior domains and local feasibility.

        Returns:
            Domains restricted only by this pass's proved consequences.
        """
        # Every tile reads this same snapshot, making record order immaterial.
        original, feasible = carry

        def tile(index, result):
            """Intersect a fixed record tile without a record-by-world tensor.

            Args:
                index: Fixed eight-record tile ordinal.
                result: Masks and feasibility accumulated from earlier tiles.

            Returns:
                The intersection of the independent record consequences.
            """
            # Only this tile's local occurrence patterns occupy scratch space.
            rows = jax.lax.dynamic_slice_in_dim(padded, index * _TILE, _TILE)
            masks, valid = jax.vmap(lambda row: _record_support(
                row, cards, original, observer, visible_cards, visible_masks))(rows)
            return result[0] & jnp.bitwise_and.reduce(masks, axis=0), result[1] & jnp.all(valid)

        return jax.lax.fori_loop(0, (count + _TILE - 1) // _TILE, tile, (original, feasible))

    feasible = jnp.all((cards < 0) | (domains != 0))
    if count == 0:
        return domains, feasible
    masks, feasible = jax.lax.fori_loop(0, passes, sweep, (domains, feasible))
    return masks, feasible & jnp.all((cards < 0) | (masks != 0))
