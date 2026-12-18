# Copyright (c) 2026 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Test independent supplier capacity for all identities in parallel."""

import jax
import jax.numpy as jnp

from . import duplicates, provenance, support_rules


def _members(labels, proof, cards):
    """Transpose an identity's stable readers onto their current slots.

    Args:
        labels: One bit for each possible identity.
        proof: Two-word original dependencies by identity.
        cards: Original stable bits for the concealed hands.

    Returns:
        Identities using each concealed card as a proof member.
    """
    # A target cannot borrow its own contribution. Other contributors
    # still occupy physical slots even when several are part of one proof.
    overlap = provenance.intersects(proof[:, None], cards)
    return provenance.union(jnp.where(overlap, labels[:, None], 0), 0)


def _sum_four(words):
    """Count four disjoint cards by identity in three binary planes."""
    # The shared saturation bit is exact when summing only four cards.
    return support_rules._combine_donors(words, 3, support_rules._add_counts)


def _sum_eight(words):
    """Count eight disjoint cards without expanding any identity axis."""
    # Each bit names an identity. A binary carry never crosses identities.
    first = _sum_four(words[:4])
    second = _sum_four(words[4:])
    high = jnp.uint32(0)
    result = []
    for a, b in zip(first, second):
        result.append(a ^ b ^ high)
        high = (a & b) | ((a ^ b) & high)
    return *result, high


def _starved(slots, units, total):
    """Identify demands exceeding the total stock of an equal-domain group.

    Args:
        slots: One eligibility word per physical member of every group.
        units: Low two bits of this target's other charged copies.
        total: Physical stock after the target's own claim per group.

    Returns:
        Identity words for which the remaining domain cannot fit all claims.
    """
    # Any identity requiring four other copies already failed the single
    # identity check. For the rest the sum fits in four bits (8 + 3).
    count = _sum_eight(tuple(slots))
    carry = blocked = jnp.uint32(0)
    for index, value in enumerate(count):
        extra = units[index] if index < 2 else jnp.uint32(0)
        digit = value ^ extra ^ carry
        carry = (value & extra) | ((value ^ extra) & carry)

        # Higher bits decide the comparison. Equal digits preserve the
        # decision made by all less significant digits so far.
        zero = (total & (1 << index)) == 0
        blocked = jnp.where(zero, digit | blocked, digit & blocked)
    return jnp.where(total < 0, jnp.uint32(0xffffffff), jnp.where(total >= 16, 0, blocked))


def _limits(capacity, labels):
    """Group identities by the maximum number of copies they can afford."""
    # Negative physical stock never qualifies, even for an absent target.
    return tuple(provenance.union(jnp.where(capacity < i, labels, 0), 0) for i in range(5))


def _blocked(physical, committed, limits, owner):
    """Compare both lower bounds to the same stock after this target."""
    # Each threshold says that at least this many copies must be available.
    # Only a concealed target costs an additional copy of its own.
    x, y, full = committed
    a, b, occupied = physical
    blocked = jnp.where(owner, limits[1], limits[0]) | full | occupied
    thresholds = x | y | a | b, y | b, (x & y) | (a & b)
    for i, demand in enumerate(thresholds, start=1):
        blocked |= demand & jnp.where(owner, limits[i + 1], limits[i])
    return blocked


def _target(supply, physical, borrowed, held, owner, domains, exact, total, limits):
    """Apply the supplier, physical and repeated-domain bounds to a target.

    Args:
        supply: Independent hidden supply words, one per hidden slot.
        physical: Independent physical occupants for this target.
        borrowed: Claims through independent group or side certificates.
        held: Claims already using each hidden slot as an original witness.
        owner: Whether the target itself costs a hidden copy.
        domains: Physical support words, including repeated domains.
        exact: Singleton identity words at occupied positions.
        total: Physical stock for each entire domain.
        limits: Exact per-identity stock comparisons.

    Returns:
        Useful hidden witnesses and the identities which lack physical room.
    """
    # A supplier and an independent extra occupant cannot be charged twice.
    # A group or side adds a single charge only where there is no supplier.
    donated = provenance.union(supply, 0)
    eligible = jnp.where(physical, ~(held | supply), 0)
    charged = supply | (eligible & exact)
    charged = (*tuple(charged), borrowed & ~donated)
    occupied = tuple(jnp.where(physical, exact, 0))
    combine = support_rules._combine_donors
    committed = combine(charged, 3, support_rules._add_counts)
    ordinary = combine(occupied, 3, support_rules._add_counts)
    blocked = _blocked(ordinary, committed, limits, owner)

    # Each unresolved domain is checked once for all of its identities.
    # Overlapping lower bounds only veto. They never add to one another.
    same = (domains[:, None] == domains) & ~duplicates.singleton(domains)
    slots = jnp.where(same, eligible[:, None], 0)
    shortage = _starved(slots, committed, total - owner.astype(jnp.int32))
    blocked |= provenance.union(domains & shortage, 0)
    return donated | borrowed, blocked


def project(support, ground, proof, bits_by_card, hidden, capacity, dead,
            sources, evidence, required, cohort, reserved, reservations, frame):
    """Use fixed masked hand positions after resolving visible sources.

    Args:
        support: Semantic words for all physical positions.
        ground: Permitted physical words for those same positions.
        proof: Original dependencies of each semantic word.
        bits_by_card: Pairs naming stable cards for the current board.
        hidden: Concealed and occupied positions.
        capacity: Remaining hidden stock by identity.
        dead: Publicly unusable identity word.
        sources: Qualified original supplier words.
        evidence: Original dependency pairs for those suppliers.
        required: Identities guaranteed by a shared cohort.
        cohort: Shared cohort evidence per identity.
        reserved: Identities guaranteed by a group or side.
        reservations: Selected proof pairs per reserved identity.
        frame: Concealed hand positions, owner first, plus validity.

    Returns:
        Grounded duplicate identity words per owner position.
    """
    # Visible supplies read every card. Only the concealed hands can spend
    # stock or claim another target's physical or collective evidence.
    slots, valid = frame
    cards = bits_by_card[slots]
    targets = cards[:4]
    independent = ~provenance.intersects(targets[:, None], evidence | bits_by_card)
    visible = provenance.union(jnp.where(independent & ~hidden, sources, 0), -1)
    supply = jnp.where(independent[:, slots] & valid, sources[slots], 0)
    physical = ~provenance.intersects(targets[:, None], proof[slots] | cards)
    physical &= valid

    # Transpose the two selected proof tables once, before the target axis.
    labels = jnp.uint32(1) << jnp.arange(25, dtype=jnp.uint32)
    members = _members(labels, cohort, cards)
    helpers = _members(labels, reservations, cards)
    group = required & ~members[:4]
    side = reserved & ~helpers[:4]
    used = (group[:, None] & members) | (side[:, None] & helpers)

    domains = support[slots]
    exact = jnp.where(duplicates.singleton(domains), domains, 0)
    total = jnp.sum(jnp.where((domains[:, None] & labels) != 0, capacity, 0), axis=-1)
    bounds = _limits(capacity, labels)
    query = jax.vmap(_target, in_axes=(0, 0, 0, 0, 0, None, None, None, None))
    donated, blocked = query(supply, physical, group | side, used, valid[:4],
                             domains, exact, total, bounds)
    return (visible | donated) & ground[slots[:4]] & ~dead & ~blocked
