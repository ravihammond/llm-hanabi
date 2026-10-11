# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Solve identity occurrences and cross-identity restrictions exactly.

Packed words retain complete occupied-card subsets until support or feasibility
is known. Independent frames use the separate grounding_cuts calculation.
"""

from __future__ import annotations

import functools
from typing import NamedTuple
import jax
from jax import lax
import jax.numpy as jnp

from rl.conventions.h_group import grounding_batches
from rl.conventions.h_group import hsm_types
from rl.conventions.h_group import mask_reductions
from rl.conventions.h_group import occurrence_counters


_DISJOINT_LOW_BITS = tuple(
    sum(1 << used for used in range(32) if not used & selected)
    for selected in range(32)
)


def _pack_occurrence_flags(flags):
    """Pack one Boolean flag per slot subset into uint32 words.

    Args:
        flags: Boolean flags for a power-of-two number of slot subsets.

    Returns:
        Packed words with unused high positions cleared.
    """
    # Small hands share one word; larger joint frames retain consecutive words.
    padding = (-flags.size) % 32
    flags = jnp.pad(flags, (0, padding)).reshape(-1, 32)
    bits = jnp.uint32(1) << jnp.arange(32, dtype=jnp.uint32)
    return mask_reductions.union(jnp.where(flags, bits, jnp.uint32(0)), axis=1)


def _occurrence_flags(words, subsets):
    """Read packed occurrence membership at supplied subset coordinates.

    Args:
        words: Packed membership words for one identity or reachable-set bank.
        subsets: Unsigned slot-subset coordinates.

    Returns:
        Boolean membership on the supplied coordinates.
    """
    # Each ordinal chooses its word and then the bit within that word.
    return ((words[subsets >> 5] >> (subsets & 31)) & jnp.uint32(1)) != 0


def _prepare_occurrence_constraints(
    domains, valid, capacities, promised, upper, minimums, live, occurrences,
):
    """Intersect identity occurrences with domains and both copy-count bounds.

    Args:
        domains: Packed identity domains for at most ten slots.
        valid: Occupied-slot flags.
        capacities: Physical upper counts for 25 identities.
        promised: Strong-evidence flags on slots.
        upper: Useful upper counts for 25 identities.
        minimums: Useful lower counts for 25 identities.
        live: Packed publicly useful identities.
        occurrences: Allowed slot subsets, packed as [25, words].

    Returns:
        Complete allowed occurrence bank and the occupied-slot bitset.
    """
    # Copy bounds depend on an identity's complete occurrence, not one card alone.
    subsets = jnp.arange(1 << domains.size, dtype=jnp.uint32)
    card_bits = jnp.uint32(1) << jnp.arange(domains.size, dtype=jnp.uint32)
    present = mask_reductions.union(jnp.where(valid, card_bits, jnp.uint32(0)))
    strong = mask_reductions.union(jnp.where(valid & promised, card_bits, jnp.uint32(0)))
    physical_counts = lax.population_count(subsets).astype(jnp.int32)
    strong_counts = lax.population_count(subsets & strong).astype(jnp.int32)

    def prepare(identity, allowed):
        """Complete one identity's local occurrence restrictions.

        Args:
            identity: Identity index in the fixed 25-identity sweep.
            allowed: Packed restrictions prepared for preceding identities.

        Returns:
            Restrictions including this identity's exact eligible subsets.
        """
        # A subset may contain only occupied cards that permit this identity.
        bit = hsm_types.IDENTITY_BITS[identity]
        eligible = valid & ((domains & bit) != 0)
        eligible_bits = mask_reductions.union(jnp.where(eligible, card_bits, 0))
        charged = jnp.where((live & bit) != 0, strong_counts, 0)
        fits = ((subsets & ~eligible_bits) == 0) & (physical_counts <= capacities[identity])
        fits &= (minimums[identity] <= charged) & (charged <= upper[identity])
        fits &= _occurrence_flags(occurrences[identity], subsets)
        return allowed.at[identity].set(_pack_occurrence_flags(fits))

    allowed = lax.fori_loop(0, hsm_types.NUM_IDENTITIES, prepare, jnp.zeros_like(occurrences))
    return allowed, present


def _shift_disjoint_subsets(words, selected):
    """Add a selected occurrence to every disjoint reachable slot subset.

    Args:
        words: Packed reachable slot subsets.
        selected: One unsigned slot-subset ordinal to add.

    Returns:
        Packed unions with the selected occurrence, excluding overlapping sets.
    """
    # Disjointness splits between five low card bits and the remaining word bits.
    positions = jnp.arange(words.size, dtype=jnp.uint32)
    low, high = selected & 31, selected >> 5
    mask = jnp.asarray(_DISJOINT_LOW_BITS, dtype=jnp.uint32)[low]
    available = jnp.where((positions & high) == 0, words & mask, jnp.uint32(0))

    # Adding disjoint subsets is an integer shift, including carries across words.
    source = positions.astype(jnp.int32) - high.astype(jnp.int32)
    left = jnp.where(source >= 0, available[jnp.clip(source, 0, words.size - 1)], 0)
    right = jnp.where(source > 0, available[jnp.clip(source - 1, 0, words.size - 1)], 0)
    shifted = left << low
    return shifted | jnp.where(low != 0, right >> (jnp.uint32(32) - low), jnp.uint32(0))


def _extend_occurrence_reach(reachable, allowed, card_count):
    """Advance packed reachability through one identity's allowed occurrences.

    Args:
        reachable: Reachable used-slot subsets before this identity.
        allowed: Packed allowed occurrences of this identity.
        card_count: Static number of frame slots, at most ten.

    Returns:
        Reachable used-slot subsets after assigning this identity.
    """
    # A word-sized tile bounds work without decoding hands or complete paths.
    offsets = jnp.arange(min(32, 1 << card_count), dtype=jnp.uint32)

    def include(word, result):
        """Union one word-sized tile of disjoint local occurrences.

        Args:
            word: Word coordinate in the fixed occurrence bank.
            result: Reachable unions contributed by earlier occurrences.

        Returns:
            Reachability including every allowed occurrence in this tile.
        """
        # Each tile holds at most 32 by 32 words, independent of game count.
        # An inactive mapped neighbour may receive the word-bank end sentinel.
        word = jnp.minimum(word, allowed.size - 1)
        subsets = word.astype(jnp.uint32) * 32 + offsets
        enabled = _occurrence_flags(allowed, subsets)
        extended = jax.vmap(_shift_disjoint_subsets, in_axes=(None, 0))(reachable, subsets)
        added = mask_reductions.union(jnp.where(enabled[:, None], extended, 0), axis=0)
        return result | added

    return grounding_batches.fold_word_tiles(
        include, allowed, jnp.zeros_like(reachable),
    )


def _occurrence_reach_bank(allowed, card_count, *, reverse=False, terminal_only=False):
    """Build packed prefix or suffix reachability over the fixed identity order.

    Args:
        allowed: Packed allowed occurrences by identity.
        card_count: Static frame width.
        reverse: Whether to store suffix rather than prefix reachability.
        terminal_only: Whether only the completed sweep's boundary is needed.

    Returns:
        All twenty-six boundaries, or one row containing the final boundary.
    """
    # Every complete assignment partitions occupied slots among the 25 identities.
    boundaries = 1 if terminal_only else hsm_types.NUM_IDENTITIES + 1
    bank = jnp.zeros((boundaries, allowed.shape[1]), jnp.uint32)
    start = hsm_types.NUM_IDENTITIES if reverse and not terminal_only else 0
    bank = bank.at[start, 0].set(jnp.uint32(1))

    def advance(position, result):
        """Add one identity to the selected end of the reachability bank.

        Args:
            position: Position in the fixed forward or backward sweep.
            result: Reachability at boundaries already visited.

        Returns:
            The same bank including the next complete boundary.
        """
        # Forward and backward passes use the same disjoint-subset operation.
        identity = hsm_types.NUM_IDENTITIES - 1 - position if reverse else position
        source, target = (identity + 1, identity) if reverse else (identity, identity + 1)
        if terminal_only:
            source = target = 0
        reached = _extend_occurrence_reach(result[source], allowed[identity], card_count)
        return result.at[target].set(reached)

    return lax.fori_loop(0, hsm_types.NUM_IDENTITIES, advance, bank)


def _complement_occurrence_words(words, occupied):
    """Index a suffix bank by the complement of each occupied-slot subset.

    Args:
        words: Packed suffix reachability.
        occupied: Bitset of occupied positions whose assignments must be covered.

    Returns:
        Words whose subset-R bit reads the original subset-(occupied XOR R) bit.
    """
    # Complementing subset coordinates permutes words and their low five bits.
    positions = jnp.arange(words.size, dtype=jnp.uint32)
    result = words[positions ^ (occupied >> 5)]
    for bit, mask in ((1, 0x55555555), (2, 0x33333333), (4, 0x0F0F0F0F),
                      (8, 0x00FF00FF), (16, 0x0000FFFF)):
        low = jnp.uint32(mask)
        swapped = ((result & low) << bit) | ((result & ~low) >> bit)
        result = jnp.where((occupied & bit) != 0, swapped, result)
    return result


def _supported_occurrence_bank(allowed, prefixes, suffixes, occupied, card_count):
    """Keep exactly the local occurrences with a complete compatible extension.

    Args:
        allowed: Locally allowed packed occurrences for every identity.
        prefixes: Packed prefix reachability at each identity boundary.
        suffixes: Packed suffix reachability at each identity boundary.
        occupied: Positions that a complete assignment must cover.
        card_count: Static number of frame positions.

    Returns:
        Packed supported occurrences, retaining correlations until projection.
    """
    # Prefix plus occurrence must match the complementary suffix exactly.
    offsets = jnp.arange(min(32, 1 << card_count), dtype=jnp.uint32)

    def project(identity, result):
        """Project one identity against its complete prefix and suffix banks.

        Args:
            identity: Identity whose occurrence support is requested.
            result: Supported occurrence rows already completed.

        Returns:
            The bank including this identity's exact supported subsets.
        """
        # Every successful intersection witnesses all remaining card assignments.
        complement = _complement_occurrence_words(suffixes[identity + 1], occupied)

        def inspect(word, supported):
            """Check a bounded occurrence tile against both complete boundaries.

            Args:
                word: Word coordinate in this identity's occurrence bank.
                supported: Packed supported occurrences already checked.

            Returns:
                Supported occurrences including this complete word-sized tile.
            """
            # Packed intersections replace enumeration of matching prefix paths.
            # Keep an inactive neighbour's sentinel gather within its own bank.
            word = jnp.minimum(word, allowed.shape[1] - 1)
            subsets = word.astype(jnp.uint32) * 32 + offsets
            reached = jax.vmap(_shift_disjoint_subsets, in_axes=(None, 0))(
                prefixes[identity], subsets
            )
            fits = _occurrence_flags(allowed[identity], subsets)
            fits &= jnp.any((reached & complement[None, :]) != 0, axis=1)
            return supported.at[word].set(_pack_occurrence_flags(fits)[0])

        supported = grounding_batches.fold_word_tiles(
            inspect, allowed[identity], jnp.zeros_like(allowed[identity]),
        )
        return result.at[identity].set(supported)

    return lax.fori_loop(0, hsm_types.NUM_IDENTITIES, project, jnp.zeros_like(allowed))


def _occurrence_witness(allowed, suffixes, occupied, card_count, feasible):
    """Choose one complete witness through suffix-supported local occurrences.

    Args:
        allowed: Packed local occurrence constraints.
        suffixes: Exact suffix reachability after each identity.
        occupied: Complete occupied-slot bitset.
        card_count: Static number of frame positions.
        feasible: Whether a complete assignment exists and is requested.

    Returns:
        Int8 identity per occupied card, or -1 for absent or infeasible cards.
    """
    # Each selected occurrence has a complete suffix, so no choice is reconsidered.
    subsets = jnp.arange(1 << card_count, dtype=jnp.uint32)
    card_bits = jnp.uint32(1) << jnp.arange(card_count, dtype=jnp.uint32)

    def choose(identity, carry):
        """Commit one occurrence that leaves a feasible complete suffix.

        Args:
            identity: Identity currently being assigned.
            carry: Already occupied positions and the witness built so far.

        Returns:
            Used positions and witness after this identity's committed occurrence.
        """
        # Complete suffix membership rules out every locally misleading choice.
        used, matching = carry
        remaining = occupied ^ (used | subsets)
        possible = _occurrence_flags(allowed[identity], subsets) & ((subsets & used) == 0)
        possible &= _occurrence_flags(suffixes[identity + 1], remaining)
        selected = jnp.argmax(possible).astype(jnp.uint32)
        selected = jnp.where(feasible, selected, jnp.uint32(0))
        matching = jnp.where((selected & card_bits) != 0, identity.astype(jnp.int8), matching)
        return used | selected, matching

    empty = jnp.full((card_count,), -1, dtype=jnp.int8)
    count = jnp.where(feasible, hsm_types.NUM_IDENTITIES, 0)
    return lax.fori_loop(0, count, choose, (jnp.uint32(0), empty))[1]


def _project_occurrence_cards(supported, promised, upper, live, card_count):
    """Project card support and promotion from complete supported occurrences.

    Args:
        supported: Packed occurrences with complete assignment witnesses.
        promised: Original strong-evidence flags by card.
        upper: Useful-copy upper capacities.
        live: Packed publicly useful identities.
        card_count: Static number of frame slots.

    Returns:
        Ordinary identity masks and duplicate identity masks by card.
    """
    # Promotion changes only the queried identity's useful load in an existing witness.
    subsets = jnp.arange(1 << card_count, dtype=jnp.uint32)
    card_bits = jnp.uint32(1) << jnp.arange(card_count, dtype=jnp.uint32)
    contains = (subsets[:, None] & card_bits[None, :]) != 0
    strong = mask_reductions.union(jnp.where(promised, card_bits, jnp.uint32(0)))
    loads = lax.population_count(subsets & strong).astype(jnp.int32)

    def project(identity, result):
        """Add one identity's ordinary and additional-useful-copy support.

        Args:
            identity: Identity being projected from its complete occurrences.
            result: Ordinary and duplicate masks accumulated for each card.

        Returns:
            Updated ordinary and duplicate support by card.
        """
        # Existing minima already hold in every supported original occurrence.
        possible = _occurrence_flags(supported[identity], subsets)
        bit = hsm_types.IDENTITY_BITS[identity]
        ordinary = jnp.any(possible[:, None] & contains, axis=0)
        room = ((live & bit) == 0) | (loads < upper[identity])
        promotion = jnp.any((possible & room)[:, None] & contains, axis=0)
        masks, duplicates = result
        return (
            masks | jnp.where(ordinary, bit, jnp.uint32(0)),
            duplicates | jnp.where(ordinary & ~promotion & ~promised, bit, jnp.uint32(0)),
        )

    empty = jnp.zeros((card_count,), dtype=jnp.uint32)
    return lax.fori_loop(0, hsm_types.NUM_IDENTITIES, project, (empty, empty))


def _local_occurrence_support(allowed, occupied, width, capacities, promised, upper,
                              minimums, live, duplicate, recover_matching, feasibility_only):
    """Project identity-local relationships and optionally recover one assignment.

    Args:
        allowed: Complete packed occurrence restrictions for this exact frame.
        occupied: Bitset of present card positions.
        width: Static number of numerical card positions.
        capacities: Physical copy limits by identity.
        promised: Strong useful-copy flags by position.
        upper: Useful-copy ceilings by identity.
        minimums: Required useful copies by identity.
        live: Publicly useful identities.
        duplicate: Whether duplicate masks are requested.
        recover_matching: Whether the caller needs a complete assignment.
        feasibility_only: Whether to stop after the forward feasibility sweep.

    Returns:
        Feasibility alone, or exact support, feasibility, duplicates and assignment.
    """
    # A Boolean question needs only the final boundary, not the path history
    # required to identify each card's supported identities afterward.
    prefixes = _occurrence_reach_bank(allowed, width, terminal_only=feasibility_only)
    bounds = jnp.all(
        (capacities >= 0) & (upper >= 0) & (minimums >= 0)
        & (minimums <= capacities) & (minimums <= upper)
    )
    feasible = bounds & _occurrence_flags(prefixes[-1], occupied)
    if feasibility_only:
        return feasible
    suffixes = _occurrence_reach_bank(allowed, width, reverse=True)
    supported = _supported_occurrence_bank(allowed, prefixes, suffixes, occupied, width)
    supported = jnp.where(feasible, supported, jnp.uint32(0))
    support, duplicates = _project_occurrence_cards(supported, promised, upper, live, width)
    # A whole support-only family never needs to build the witness walk.
    matching = jnp.full((width,), -1, jnp.int8)
    if recover_matching is not None:
        matching = _occurrence_witness(
            allowed, suffixes, occupied, width, feasible & recover_matching,
        )
    return support, feasible, duplicates if duplicate else None, matching


def occurrence_identity_support(
    domains, valid, capacities, promised, promise_capacities, promise_minimums,
    publicly_useful_bits, occurrence_masks, *, project_duplicate_trash=False,
    incompatibilities=None, counters=None, recover_matching=True, feasibility_only=False,
):
    """Compose occurrence factors and optional pair exclusions exactly.

    Args:
        domains: Packed card domains [N], with N <= 10.
        valid: Occupied-card flags [N].
        capacities: Physical upper counts [25].
        promised: Strong-evidence flags [N].
        promise_capacities: Useful upper counts [25].
        promise_minimums: Useful lower counts [25].
        publicly_useful_bits: Packed publicly live identities.
        occurrence_masks: Packed allowed occurrence subsets [25, ceil(2**N/32)].
        project_duplicate_trash: Whether to return additional-useful-copy duplication.
        incompatibilities: Optional observer pair exclusions [H, H, 25]. Entry
            [x, y, j] packs identities forbidden at y when x has identity j.
            Observer positions precede at most five actor positions. Incident
            occupied observer domains must contain at most five identities;
            callers must report unsupported domains as a contract failure.
        counters: Optional four-factor observer descriptor. The pair bank must
            supply observer geometry, even when all its entries are zero.
        recover_matching: Whether to construct an assignment alongside support.
            Unrequested witness selection is skipped in both occurrence families.
            None omits that machinery entirely for a support-only consumer.
        feasibility_only: Whether to publish only complete frame feasibility.

    Returns:
        Ordinary masks, scalar feasibility, optional duplicate masks, and an
        int8 complete witness. Failed frames publish zero masks and -1 identities.
        A feasibility-only request returns that Boolean without card-level results.

    Raises:
        ValueError: Frame, occurrence-bank, or observer/actor geometry is invalid.
    """
    # Retain whole occurrence relations throughout both fixed identity sweeps.
    width = domains.size
    words = ((1 << width) + 31) // 32
    if width > 10 or occurrence_masks.shape != (hsm_types.NUM_IDENTITIES, words):
        raise ValueError("Occurrence grounding requires at most ten slots and [25, words] masks.")
    if counters is not None and incompatibilities is None:
        raise ValueError("Occurrence counters require an observer-shaped pair bank.")
    allowed, occupied = _prepare_occurrence_constraints(
        domains, valid, capacities, promised, promise_capacities, promise_minimums,
        publicly_useful_bits, occurrence_masks,
    )
    local = functools.partial(
        _local_occurrence_support, allowed, occupied, width, capacities, promised,
        promise_capacities, promise_minimums, publicly_useful_bits,
        project_duplicate_trash, recover_matching, feasibility_only,
    )
    if incompatibilities is None:
        return local()
    counted = (False if counters is None else
               jnp.any((counters.positions != 0) | (counters.budgets < 0)))
    coupled = jnp.any(incompatibilities != 0) | counted
    empty_masks = jnp.zeros(domains.shape, jnp.uint32)
    empty = (empty_masks, jnp.bool_(False),
             empty_masks if project_duplicate_trash else None,
             jnp.full(domains.shape, -1, jnp.int8))
    if feasibility_only:
        empty = jnp.bool_(False)
    # Keep unused families out of their neighbours' active tile lists.
    # The local solver still receives the original complete occurrence facts.
    cross_allowed = jnp.where(
        coupled, allowed, jnp.zeros_like(allowed).at[:, 0].set(jnp.uint32(1)),
    )
    cross = functools.partial(
        _cross_identity_support, domains, valid, capacities, promised, promise_capacities,
        promise_minimums, publicly_useful_bits, cross_allowed, occupied, incompatibilities,
        project_duplicate_trash, counters, recover_matching, feasibility_only,
    )
    # Keep each family dormant when no parallel game needs its calculation.
    independent = grounding_batches.run_if_needed(~coupled, local, empty)
    return grounding_batches.run_if_needed(coupled, cross, independent)


def useful_copy_charge(strong, identities, publicly_useful_bits):
    """Decide whether assigned identities reserve a useful copy.

    Args:
        strong: Strong evidence flags on broadcast-compatible coordinates.
        identities: Assigned identity indices on those coordinates.
        publicly_useful_bits: Packed publicly live identities for this frame.

    Returns:
        Boolean charges for strong assignments whose identities remain useful.
    """
    # A dead identity still occupies its physical copy, but no useful copy.
    identity_bits = jnp.left_shift(jnp.uint32(1), identities.astype(jnp.uint32))
    return strong & ((publicly_useful_bits & identity_bits) != 0)


_CROSS_EMPTY = (1 << 32) - 1
_CROSS_FIELDS = (1 << 25) - 1
_CROSS_BLOCKED = 1 << 31
_CROSS_TILE = 32
_CROSS_SUBSET_OFFSET = hsm_types.NUM_IDENTITIES + 1


class _CrossContext(NamedTuple):
    """Keep local coordinates, exclusion additions, and blocked transition flags.

    The fields buffer stores twenty-six remaining-identity suffix masks followed
    by unused-slot masks indexed by the occupied observer subset.
    """

    effects: jax.Array
    fields: jax.Array
    incident: jax.Array
    counters: occurrence_counters.Context | None


def incompatibility_domains_supported(domains, valid, incompatibilities):
    """Check the explicit domain premise of bounded cross-identity grounding.

    Args:
        domains: Packed frame domains, with observer positions first.
        valid: Occupied frame positions.
        incompatibilities: Directed pair rows shaped [H, H, 25], H <= 5.

    Returns:
        Scalar validity of the five-value premise on occupied incident cards.
        Callers must distinguish a false result from logical infeasibility.

    Raises:
        ValueError: Observer or actor geometry exceeds five positions.
    """
    width = incompatibilities.shape[0]
    if (incompatibilities.shape != (width, width, 25) or width > 5
            or not 0 <= domains.size - width <= 5):
        raise ValueError("Cross-identity grounding needs at most five observer and actor slots.")
    occupied = valid[:width]
    pairs = jnp.where(occupied[:, None, None] & occupied[None, :, None],
                      incompatibilities, jnp.uint32(0))
    incident = jnp.any(pairs != 0, axis=(1, 2)) | jnp.any(pairs != 0, axis=(0, 2))
    return jnp.all(~incident | (lax.population_count(domains[:width]) <= 5))


@functools.lru_cache(maxsize=6)
def _cross_geometry(width):
    """Build bounded subset geometry, independent of identities or query facts.

    Args:
        width: Static number of observer positions, at most five.

    Returns:
        Candidate source rows, added subsets, target subsets, state subsets,
        and per-subset state-bank offsets as immutable Python tuples.
    """
    owners, selected, targets, states, starts = [], [], [], [], [0]
    for used in range(1 << width):
        count = used.bit_count()
        capacity = min(5 ** count, 31 ** (width - count))
        for ordinal in range(capacity):
            owner = starts[-1] + ordinal
            states.append(used)
            for added in range(1 << width):
                if not added & used:
                    owners.append(owner)
                    selected.append(added)
                    targets.append(used | added)
        starts.append(starts[-1] + capacity)
    return tuple(map(tuple, (owners, selected, targets, states, starts)))


def _cross_local_values(domains, incident):
    """Assign fixed local bit coordinates to each incident card's identities.

    Args:
        domains: Observer domains already checked against the five-value bound.
        incident: Cards constrained by pair exclusions or retained counters.

    Returns:
        Global singleton identity bits shaped [H, 5], padded with zeros.
    """
    remaining = jnp.where(incident, domains, jnp.uint32(0))
    values = jnp.zeros((domains.size, 5), jnp.uint32)
    for coordinate in range(5):
        bit = remaining & (jnp.uint32(0) - remaining)
        values = values.at[:, coordinate].set(bit)
        remaining &= ~bit
    return values


def _cross_identity_effect(identity, values, pairs, subsets):
    """Prepare one identity's residual exclusions and within-occurrence checks.

    Args:
        identity: Global identity index.
        values: Fixed local coordinates, as global singleton bits [H, 5].
        pairs: Observer incompatibility rows [H, H, 25].
        subsets: Every observer occurrence subset.

    Returns:
        Packed exclusion additions and forbidden same-identity occurrences.
    """
    width = values.shape[0]
    shifts = jnp.arange(width, dtype=jnp.uint32) * 5
    coordinates = jnp.uint32(1) << jnp.arange(5, dtype=jnp.uint32)
    indexes = jnp.minimum(lax.population_count(values - jnp.uint32(1)), 24)
    bit = jnp.uint32(1) << identity.astype(jnp.uint32)
    # A source's outgoing exclusions and its neighbours' incoming exclusions
    # describe the same pair table. Read every source together instead of
    # compiling a separate indexed calculation for each of the five positions.
    forward = (pairs[:, :, identity, None] & values[None]) != 0
    reverse_rows = jnp.take_along_axis(pairs, indexes[:, None, :], axis=2)
    reverse = ((jnp.swapaxes(reverse_rows, 0, 1) & bit) != 0) & (values[None] != 0)
    fields = mask_reductions.union(jnp.where(forward | reverse, coordinates, 0), -1)
    packed = mask_reductions.union(fields << shifts, -1)
    positions = jnp.uint32(1) << jnp.arange(width, dtype=jnp.uint32)
    included = (subsets[:, None] & positions) != 0
    additions = mask_reductions.union(jnp.where(included, packed, jnp.uint32(0)), -1)

    # A same-identity occurrence is forbidden if any included source excludes
    # another included card. No result combines different identities or games.
    forbidden = (pairs[:, :, identity] & bit) != 0
    neighbors = mask_reductions.union(jnp.where(forbidden, positions, 0), -1)
    blocked = jnp.any(included & ((subsets[:, None] & neighbors) != 0), axis=-1)
    return additions, blocked


def _prepare_cross_context(domains, valid, pairs, counters=None):
    """Normalize pair constraints into fixed five-bit fields for each card.

    Args:
        domains: Packed frame domains with observer positions first.
        valid: Occupied frame positions.
        pairs: Pairwise exclusion rows [H, H, 25].
        counters: Optional distinct-identity upper bounds on observer positions.

    Returns:
        Fixed context used by both forward and reverse frontier transitions.
    """
    width = pairs.shape[0]
    occupied = valid[:width]
    pairs = jnp.where(occupied[:, None, None] & occupied[None, :, None], pairs, 0)
    incident = jnp.any(pairs != 0, (1, 2)) | jnp.any(pairs != 0, (0, 2))
    supported = incompatibility_domains_supported(domains, valid, pairs)
    if counters is not None:
        counters, counted, forbidden, supported_counts = occurrence_counters.normalize(counters, occupied)
        incident |= counted
        supported &= supported_counts & jnp.all(~incident | (lax.population_count(domains[:width]) <= 5))
    values = _cross_local_values(jnp.where(supported, domains[:width], 0), incident)
    subsets = jnp.arange(1 << width, dtype=jnp.uint32)
    identities = jnp.arange(25, dtype=jnp.int32)
    additions, blocked = jax.vmap(_cross_identity_effect, (0, None, None, None))(
        identities, values, pairs, subsets
    )
    if counters is not None:
        blocked |= (forbidden[:, None] & subsets[None]) != 0
        counters = occurrence_counters.prepare(counters, values, incident, supported)
    # The five observer fields occupy only bits zero through twenty-four. Keep
    # blocking in bit thirty-one so every nested traversal carries one table.
    effects = additions | jnp.where(blocked, jnp.uint32(_CROSS_BLOCKED), jnp.uint32(0))
    shifts = jnp.arange(width, dtype=jnp.uint32) * 5
    coordinates = jnp.uint32(1) << jnp.arange(5, dtype=jnp.uint32)
    identity_bits = jnp.uint32(1) << identities.astype(jnp.uint32)
    fields = mask_reductions.union(jnp.where(
        values[None, :, :] == identity_bits[:, None, None], coordinates, 0
    ), -1)
    identity_fields = mask_reductions.union(fields << shifts, -1)
    remaining = lax.associative_scan(jnp.bitwise_or, identity_fields, reverse=True)
    remaining = jnp.concatenate((remaining, jnp.zeros((1,), jnp.uint32)))
    unused = (subsets[:, None] & (jnp.uint32(1) << jnp.arange(width))) == 0
    unused_fields = mask_reductions.union(jnp.where(unused, jnp.uint32(31) << shifts, 0), -1)
    # Both immutable mask families share one pointer through nested traversals.
    fields = jnp.concatenate((remaining, unused_fields))
    return _CrossContext(effects, fields, incident, counters)


def _cross_transition(keys, selected, targets, identity, context):
    """Advance and normalize a tile of exact forbidden-mask signatures.

    Args:
        keys: Parent keys encoding used observer slots and residual exclusions.
        selected: Added observer occurrences.
        targets: Resulting used observer subsets.
        identity: Current global identity index.
        context: Fixed local-coordinate transition facts.

    Returns:
        Canonical destination keys, with an explicit inactive sentinel.
    """
    used = jnp.where(keys != jnp.uint32(_CROSS_EMPTY), keys >> jnp.uint32(25), 0)
    fields = keys & jnp.uint32(_CROSS_FIELDS) & context.fields[_CROSS_SUBSET_OFFSET + used]
    selected_fields = ~context.fields[_CROSS_SUBSET_OFFSET + selected] & jnp.uint32(_CROSS_FIELDS)
    effect = context.effects[identity, selected]
    remaining = context.fields[identity + 1]
    # Each local coordinate names one identity, so adjacent suffixes isolate it.
    identity_fields = context.fields[identity] ^ remaining
    fits = (fields & selected_fields & identity_fields) == 0
    fits &= ((effect & jnp.uint32(_CROSS_BLOCKED)) == 0) & (keys != jnp.uint32(_CROSS_EMPTY))
    if context.counters is not None:
        codes, permitted, active = occurrence_counters.advance(
            keys, used, selected, identity, context.counters, context.incident.size
        )
        fits &= permitted
    # Blocking is an edge predicate, never part of the destination signature.
    fields |= effect & jnp.uint32(_CROSS_FIELDS)
    fields &= context.fields[_CROSS_SUBSET_OFFSET + targets] & remaining
    if context.counters is not None:
        fields = occurrence_counters.normalize_fields(
            fields, targets, remaining, context.fields[5 * (identity // 5 + 1)],
            codes, active, context.incident, context.counters,
        )
    shifts = jnp.arange(context.incident.size, dtype=jnp.uint32) * 5
    available = ((remaining & ~fields[..., None]) >> shifts) & jnp.uint32(31)
    unused = (targets[..., None] & (jnp.uint32(1) << jnp.arange(shifts.size))) == 0
    fits &= jnp.all(~unused | ~context.incident | (available != 0), axis=-1)
    if context.counters is not None:
        fields = occurrence_counters.pack_fields(
            fields, targets, codes, context.counters, context.incident.size
        )
    result = (targets << jnp.uint32(25)) | fields
    return jnp.where(fits, result, jnp.uint32(_CROSS_EMPTY))


def _cross_arrays(width):
    """Materialize fixed candidate geometry padded to complete small tiles.

    Args:
        width: Static observer width.

    Returns:
        Padded candidate owners, occurrences, destinations, state subsets, and
        state-bank offsets. Padding owners point beyond the state bank.
    """
    owners, selected, targets, states, starts = _cross_geometry(width)
    padding = (-len(owners)) % _CROSS_TILE
    return (
        jnp.asarray(owners + (len(states),) * padding, jnp.int32),
        jnp.asarray(selected + (0,) * padding, jnp.uint32),
        jnp.asarray(targets + (0,) * padding, jnp.uint32),
        jnp.asarray(states, jnp.uint32), jnp.asarray(starts, jnp.int32),
    )


def _cross_tile(keys, context, geometry, identity, tile):
    """Recompute one structural transition tile from a forward key bank.

    Args:
        keys: Forward source keys.
        context: Fixed transition context.
        geometry: Padded structural candidate arrays.
        identity: Current identity index.
        tile: Candidate tile index.

    Returns:
        Source rows, selected observer occurrences, and destination keys.
    """
    indexes = tile * _CROSS_TILE + jnp.arange(_CROSS_TILE)
    owners, selected, targets = (array[indexes] for array in geometry[:3])
    source = keys[jnp.minimum(owners, keys.size - 1)]
    source = jnp.where(owners < keys.size, source, jnp.uint32(_CROSS_EMPTY))
    return owners, selected, _cross_transition(source, selected, targets, identity, context)


def _cross_forward_words(reachable, selected, allowed, width, actor_width):
    """Compose all actor occurrences into each candidate's packed reach word.

    Args:
        reachable: Parent actor-subset words for one candidate tile.
        selected: Observer occurrences in the same tile.
        allowed: Complete local occurrence restrictions for this identity.
        width: Observer position count.
        actor_width: Actor position count, at most five.

    Returns:
        Destination actor-subset words, unioned over every allowed occurrence.
    """
    # With no second hand, only its empty subset exists. A Boolean records the
    # same complete prefix without allocating a packed word for that one bit.
    if actor_width == 0:
        return reachable & _occurrence_flags(allowed, selected)
    masks = jnp.asarray(_DISJOINT_LOW_BITS, jnp.uint32)

    def include(actor, result):
        """Add an actor occurrence after applying its complete local factor."""
        actor = actor.astype(jnp.uint32)
        fits = _occurrence_flags(allowed, selected | (actor << width))
        shifted = (reachable & masks[actor]) << actor
        return result | jnp.where(fits, shifted, jnp.uint32(0))

    return lax.fori_loop(0, 1 << actor_width, include, jnp.zeros_like(reachable))


@functools.lru_cache(maxsize=6)
def _cross_bucket_geometry(width):
    """Group every structural source row by its destination observer subset.

    Args:
        width: Static observer width, at most five.

    Returns:
        Concatenated source rows padded per bucket, bucket offsets, the largest
        proper-subset bucket size, each tile's destination subset, and the
        traversal order that completes larger destination subsets first.
    """
    # A destination reads only its own source subset and smaller subsets.
    # Finish larger destinations first so their source rows can be reused safely.
    states = _cross_geometry(width)[3]
    owners, offsets, targets = [], [0], []
    for target in range(1 << width):
        bucket = [row for row, used in enumerate(states) if not used & ~target]
        owners.extend(bucket + [len(states)] * ((-len(bucket)) % _CROSS_TILE))
        offsets.append(len(owners))
        targets.extend([target] * ((offsets[-1] - offsets[-2]) // _CROSS_TILE))
    largest = max((right - left for left, right in zip(offsets[:-2], offsets[1:-1])),
                  default=_CROSS_TILE)
    order = tuple(tile for target in reversed(range(1 << width))
                  for tile in range(offsets[target] // _CROSS_TILE,
                                    offsets[target + 1] // _CROSS_TILE))
    return tuple(owners), tuple(offsets), largest, tuple(targets), order


def _cross_compact_bucket(keys, words, capacity):
    """Deduplicate one destination subset into its bounded local row buffer.

    Args:
        keys: All candidate keys for one proper destination subset.
        words: Candidate actor-subset reachability words.
        capacity: Proven maximum canonical rows in any one observer subset.

    Returns:
        Sorted unique keys and unioned actor words, padded with empty rows.
    """
    # The capacity bounds apply to distinct live keys, never the candidate list.
    keys = jnp.where(words != 0, keys, jnp.uint32(_CROSS_EMPTY))
    # Padding also clears any old rows that this layer no longer reaches.
    compact_keys = jnp.full((capacity,), _CROSS_EMPTY, jnp.uint32)
    compact_words = jnp.zeros((capacity,), words.dtype)

    # Four or fewer observer slots have at most 31 canonical rows per bucket.
    # Sorting is cheaper for those small banks; this is a static geometry choice.
    if capacity <= 31:
        keys, words = lax.sort_key_val(keys, words)

        def include(index, carry):
            """Accumulate one sorted run in its canonical destination row.

            Args:
                index: Next live candidate in the sorted input.
                carry: Current run, destination, and bounded output banks.

            Returns:
                Updated run and outputs, retaining the union of every equal key.
            """
            # One small loop body replaces the expanded prefix-scan instructions.
            slot, previous, combined, output_keys, output_words = carry
            fresh = keys[index] != previous
            slot += fresh.astype(jnp.int32)
            combined = jnp.where(fresh, words[index], combined | words[index])
            return (slot, keys[index], combined,
                    output_keys.at[slot].set(keys[index]),
                    output_words.at[slot].set(combined))

        initial = (jnp.int32(-1), jnp.uint32(_CROSS_EMPTY), jnp.zeros((), words.dtype),
                   compact_keys, compact_words)
        count = jnp.count_nonzero(keys != jnp.uint32(_CROSS_EMPTY))
        return lax.fori_loop(0, count, include, initial)[-2:]

    def merge(carry):
        """Consume one complete equal-key group in ascending canonical order.

        Args:
            carry: Destination slot, next key and the bounded output banks.

        Returns:
            Outputs including this whole group and the next strictly larger key.
        """
        # Merge every candidate for this key at once. Duplicate rows never need
        # to be sorted or visited individually in the larger five-slot bank.
        slot, key, output_keys, output_words = carry
        combined = mask_reductions.union(jnp.where(keys == key, words, jnp.zeros((), words.dtype)))
        following = jnp.min(jnp.where(keys > key, keys, jnp.uint32(_CROSS_EMPTY)))
        return (slot + 1, following, output_keys.at[slot].set(key),
                output_words.at[slot].set(combined))

    # Each step selects a strictly larger key or the sentinel. The same proved
    # distinct-key capacity bounds this traversal; no candidate is truncated.
    initial = (jnp.int32(0), jnp.min(keys), compact_keys, compact_words)
    return lax.while_loop(lambda carry: carry[1] != jnp.uint32(_CROSS_EMPTY), merge, initial)[-2:]


def _cross_bucket_tile(tile, target, *, keys, words, allowed, context, geometry,
                       bucket_owners, identity, actor_width):
    """Compose one complete source tile for a fixed destination subset.

    Args:
        tile: Source-tile position in the concatenated destination buckets.
        target: Destination observer subset.
        keys: Current canonical key bank.
        words: Current actor-subset reachability bank.
        allowed: Complete local occurrence restrictions for this identity.
        context: Fixed transition context.
        geometry: Original structural geometry, including source subsets.
        bucket_owners: Concatenated padded source rows for every destination.
        identity: Current global identity index.
        actor_width: Number of actor slots.

    Returns:
        Canonical destination keys and reached actor words for this source tile.
    """
    # Padding uses safe gather addresses but contributes no reachable source.
    owners = bucket_owners[tile * _CROSS_TILE + jnp.arange(_CROSS_TILE)]
    safe = jnp.minimum(owners, keys.size - 1)
    source_words = jnp.where(owners < keys.size, words[safe], jnp.zeros((), words.dtype))

    def compose():
        """Use the original exact transition on each structurally valid source."""
        # The added observer slots are precisely the destination minus its source.
        source = jnp.where(owners < keys.size, keys[safe], jnp.uint32(_CROSS_EMPTY))
        selected = target.astype(jnp.uint32) ^ geometry[3][safe]
        destinations = _cross_transition(source, selected, target.astype(jnp.uint32),
                                         identity, context)
        reached = _cross_forward_words(source_words, selected, allowed,
                                       context.incident.size, actor_width)
        return destinations, jnp.where(
            destinations != jnp.uint32(_CROSS_EMPTY), reached, jnp.zeros((), words.dtype)
        )

    empty = (jnp.full((_CROSS_TILE,), _CROSS_EMPTY, jnp.uint32),
             jnp.zeros((_CROSS_TILE,), words.dtype))
    # Preserve a real branch across the outer game map instead of composing
    # every empty tile and discarding its result afterward.
    return grounding_batches.run_if_needed(jnp.any(source_words != 0), compose, empty)


def _cross_bucket_step(position, carry, *, compose, offsets, targets, order, starts, empty):
    """Consume a tile before replacing its completed destination source rows.

    Args:
        position: Index in the descending destination-bucket traversal.
        carry: Reused layer banks, proper-bucket candidates, and full-bucket word.
        compose: Original exact transition and actor composition for one tile.
        offsets: Original padded source offsets delimiting destination buckets.
        targets: Destination subset for each original source tile.
        order: Original tile indices, with larger destination subsets first.
        starts: Proven canonical bank offsets for observer subsets.
        empty: Empty proper-bucket candidate arrays reused after compaction.

    Returns:
        Reused banks and staging buffers after this original source tile.
    """
    # Earlier destinations are larger, so this tile never reads their replaced rows.
    banks, candidates, full_word = carry
    # A mapped neighbour may have finished its list. Its sentinel reads a safe
    # tile but cannot finish a bucket or request an unnecessary compaction.
    active = position < order.size
    tile = order[jnp.where(active, position, 0)]
    target = targets[tile]
    destinations, reached = compose(tile, target, keys=banks[0], words=banks[1])
    finished = active & ((tile + 1) * _CROSS_TILE == offsets[target + 1])

    def complete_full():
        """Retain the original full-subset source until its final tile is read."""
        # Its own source may occur in the last tile. Accumulate separately until
        # then, and replace the original word rather than retaining its old bits.
        word = full_word | mask_reductions.union(reached)
        key = jnp.where(word != 0, target.astype(jnp.uint32) << 25, jnp.uint32(_CROSS_EMPTY))
        updated = lax.cond(
            finished,
            lambda: (banks[0].at[-1].set(key), banks[1].at[-1].set(word)),
            lambda: banks,
        )
        return updated, candidates, word

    def retain_proper():
        """Read every original source before replacing a proper destination."""
        # Staging keeps same-bucket source rows intact throughout composition.
        start = tile * _CROSS_TILE - offsets[target]
        updated = (lax.dynamic_update_slice(candidates[0], destinations, (start,)),
                   lax.dynamic_update_slice(candidates[1], reached, (start,)))

        # The geometry already proves every destination's canonical row capacity.
        boundaries = _cross_geometry((starts.size - 1).bit_length() - 1)[-1]
        capacity = max(right - left for left, right in zip(boundaries, boundaries[1:]))
        absent = (jnp.full((capacity,), _CROSS_EMPTY, jnp.uint32),
                  jnp.zeros((capacity,), banks[1].dtype))
        compact = grounding_batches.run_if_needed(
            finished & jnp.any(updated[1] != 0),
            lambda: _cross_compact_bucket(*updated, capacity), absent,
        )
        # Keep full banks outside the completion branch. An unfinished tile has
        # only dropped writes; a finished tile replaces its entire original range.
        destination = starts[target] + jnp.arange(capacity)
        destination = jnp.where(
            finished & (destination < starts[target + 1]), destination, banks[0].size
        )
        next_banks = (banks[0].at[destination].set(compact[0], mode="drop"),
                      banks[1].at[destination].set(compact[1], mode="drop"))
        next_candidates = jax.tree.map(
            lambda cleared, staged: jnp.where(finished, cleared, staged), empty, updated
        )
        return next_banks, next_candidates, full_word

    return lax.cond(target == starts.size - 2, complete_full, retain_proper)


def _cross_active_tiles(words, allowed, width, owners, targets, order, offsets, geometry):
    """Keep possibly useful source tiles and every destination's final cleanup.

    Args:
        words: Original source reachability before this identity is assigned.
        allowed: Complete local occurrence restrictions for this identity.
        width: Number of observer positions.
        owners: Padded source rows grouped by destination subset.
        targets: Destination observer subset for each original source tile.
        order: Original traversal positions, completing larger subsets first.
        offsets: Padded source offsets delimiting each destination bucket.
        geometry: Original subset geometry, including each source's used cards.

    Returns:
        Boolean work flags in the original descending destination order.
    """
    # Forget actor coordinates only for scheduling. The actual transition still
    # checks the complete occurrence, pair exclusions, counters and actor prefix.
    word = mask_reductions.union(allowed)
    shifts = jnp.arange(0, 32, 1 << width, dtype=jnp.uint32)
    observer = mask_reductions.union(word >> shifts) & jnp.uint32((1 << (1 << width)) - 1)

    def include(tile, active):
        """Record whether one original source tile might extend a valid prefix.

        Args:
            tile: Original structural source-tile index.
            active: Work flags prepared for preceding tiles.

        Returns:
            Flags including this tile's conservative reachability check.
        """
        # Read the same small source window used by the numerical transition.
        selected_owners = owners[tile * _CROSS_TILE + jnp.arange(_CROSS_TILE)]
        safe = jnp.minimum(selected_owners, words.size - 1)
        selected = targets[tile].astype(jnp.uint32) ^ geometry[3][safe]
        reachable = (selected_owners < words.size) & (words[safe] != 0)
        reachable &= ((observer >> selected) & jnp.uint32(1)) != 0
        return active.at[tile].set(jnp.any(reachable))

    active = lax.fori_loop(0, targets.size, include, jnp.zeros(targets.shape, jnp.bool_))
    # Even an empty destination must clear its previous rows before the next
    # identity. Keeping its last tile also resets the shared staging buffers.
    finished = (jnp.arange(targets.size) + 1) * _CROSS_TILE == offsets[targets + 1]
    return (active | finished)[order]


def _cross_advance(identity, keys, words, allowed, context, geometry, actor_width):
    """Replace one layer in descending subsets after their source reads finish.

    Args:
        identity: Identity being assigned.
        keys: Previous canonical keys.
        words: Previous actor-subset reachability words.
        allowed: Complete local occurrence restrictions for this identity.
        context: Fixed transition context.
        geometry: Structural subset geometry.
        actor_width: Number of actor slots.

    Returns:
        Complete next-layer canonical keys and reachability words.
    """
    owners, offsets, capacity, targets, order = _cross_bucket_geometry(context.incident.size)
    compose = functools.partial(
        _cross_bucket_tile, allowed=allowed, context=context,
        geometry=geometry, bucket_owners=jnp.asarray(owners, jnp.int32),
        identity=identity, actor_width=actor_width,
    )
    empty = (jnp.full((capacity,), _CROSS_EMPTY, jnp.uint32),
             jnp.zeros((capacity,), words.dtype))
    # Within each bucket, preserve the original tile order and canonical sort.
    # No smaller destination needs source rows from an already completed subset.
    step = functools.partial(
        _cross_bucket_step, compose=compose, offsets=jnp.asarray(offsets, jnp.int32),
        targets=jnp.asarray(targets, jnp.int32), order=jnp.asarray(order, jnp.int32),
        starts=geometry[-1], empty=empty,
    )
    # Skipped tiles have neither a reachable compatible source nor a bucket to
    # finish. Their empty staging positions cannot change canonical compaction.
    active = _cross_active_tiles(
        words, allowed, context.incident.size, jnp.asarray(owners, jnp.int32),
        jnp.asarray(targets, jnp.int32), jnp.asarray(order, jnp.int32),
        jnp.asarray(offsets, jnp.int32), geometry,
    )
    active &= ~_cross_empty_identity(allowed, context, identity)
    return grounding_batches.fold_active_rows(
        step, active, ((keys, words), empty, jnp.zeros((), words.dtype)),
    )[0]


def _cross_if_reachable(tile, carry, *, forward, geometry, update):
    """Avoid composing transitions whose entire source tile is unreachable.

    Args:
        tile: Structural transition tile index within its fixed loop bound.
        carry: Complete accumulated result, unchanged for an unreachable tile.
        forward: Exact forward actor-subset reachability at this boundary.
        geometry: Fixed source indices for every structural transition.
        update: Existing exact transition operation for one tile.

    Returns:
        Updated result if at least one source has a complete prefix witness.
    """
    # No suffix can complete a nonexistent prefix. The guard removes no possible
    # assignment and does not introduce a work cap or alter the fixed loop bound.
    indexes = tile * _CROSS_TILE + jnp.arange(_CROSS_TILE)
    owners = geometry[0][indexes]
    sources = forward[jnp.minimum(owners, forward.size - 1)]
    active = jnp.any((owners < forward.size) & (sources != 0))
    return grounding_batches.run_if_needed(active, lambda: update(tile, carry), carry)


def _cross_initial_boundary(count, reachability_dtype):
    """Construct the unique empty-prefix key and its empty actor subset.

    Args:
        count: Proven number of canonical state-bank rows.
        reachability_dtype: Boolean for an absent second hand, uint32 otherwise.

    Returns:
        Exact keys and reachable actor words before the first identity.
    """
    # Before assigning identities, only the empty observer and actor subsets exist.
    return (jnp.full((count,), _CROSS_EMPTY, jnp.uint32).at[0].set(0),
            jnp.zeros((count,), reachability_dtype).at[0].set(True))


def _cross_forward_banks(allowed, context, geometry, actor_width, *, keep_checkpoints=True):
    """Retain two interior graph checkpoints and a separate final boundary.

    Args:
        allowed: Complete local occurrence bank for all identities.
        context: Fixed transition context.
        geometry: Structural subset geometry.
        actor_width: Actor position count.
        keep_checkpoints: Whether detailed answers will need reverse reconstruction.

    Returns:
        Key and actor-word checkpoints at boundaries 5 and 15, plus
        the boundary-25 pair. Unrequested checkpoint banks have zero rows.
    """
    # Boundary zero is known and boundary 25 is consumed before reverse recovery.
    # Rebuild boundaries 10 and 20 from the nearest retained pair during reverse.
    count = geometry[3].size
    checkpoints = 2 if keep_checkpoints else 0
    reachability_dtype = jnp.bool_ if actor_width == 0 else jnp.uint32
    keys = jnp.full((checkpoints, count), _CROSS_EMPTY, jnp.uint32)
    words = jnp.zeros((checkpoints, count), reachability_dtype)

    def advance(block, banks):
        """Advance five exact layers and retain only their final boundary."""
        keys, words, boundary = banks
        # The carry contains only the current boundary, not the block's history.

        def step(layer, boundary):
            """Advance one original identity within the fixed five-step block."""
            # Keep the loop bound static while its global identity changes.
            return _cross_forward_step(
                block * 5 + layer, boundary, allowed=allowed, context=context,
                geometry=geometry, actor_width=actor_width,
            )

        next_keys, next_words = lax.fori_loop(
            0, 5, step, boundary
        )
        if not keep_checkpoints:
            return keys, words, (next_keys, next_words)
        # Only blocks zero and two save boundaries five and fifteen. Other
        # boundaries remain in the carry; their out-of-range writes are dropped.
        saved = jnp.where(block % 2 == 0, block // 2, keys.shape[0])
        return (keys.at[saved].set(next_keys, mode="drop"),
                words.at[saved].set(next_words, mode="drop"), (next_keys, next_words))

    initial = _cross_initial_boundary(count, reachability_dtype)
    return lax.fori_loop(0, 5, advance, (keys, words, initial))


def _cross_forward_step(identity, boundary, *, allowed, context, geometry, actor_width):
    """Advance one boundary while preserving the exact empty-identity shortcut.

    Args:
        identity: Global identity index.
        boundary: Canonical keys and actor-subset reachability for the prefix.
        allowed: Complete local occurrence bank for all identities.
        context: Fixed transition context.
        geometry: Structural subset geometry.
        actor_width: Actor position count.

    Returns:
        Canonical keys and reachability after this identity.
    """
    # The shared transition skips empty identities without copying the banks
    # through a separate conditional result during initial or rebuilt traversal.
    keys, words = boundary
    return _cross_advance(
        identity, keys, words, allowed[identity], context, geometry, actor_width
    )


def _cross_rebuild_block(first_identity, boundary, allowed, context, geometry,
                         actor_width, *, warmup=0):
    """Reconstruct a local block, warming its starting checkpoint when needed.

    Args:
        first_identity: First global identity in this five-identity block.
        boundary: Saved canonical keys and reachability before any warmup.
        allowed: Complete local occurrence bank for all identities.
        context: Fixed transition context.
        geometry: Structural subset geometry.
        actor_width: Actor position count.
        warmup: Five for blocks two and four, zero otherwise; set by block index.

    Returns:
        Six exact key banks and the five source reachability banks for this block.
    """
    # Canonical sorting reproduces the original graph vertices without history.
    keys = jnp.full((6, boundary[0].size), _CROSS_EMPTY, jnp.uint32).at[0].set(boundary[0])
    # Reverse transitions inspect source reachability, never the final word row.
    words = jnp.zeros((5, boundary[1].size), boundary[1].dtype).at[0].set(boundary[1])

    def advance(position, banks):
        """Warm the starting row or save one ordinary reconstructed boundary."""
        # Warmup repeatedly replaces row zero. Once complete, that row is the
        # exact block start and the usual six-boundary layout is populated.
        keys, words = banks
        layer = jnp.maximum(position - warmup, 0)
        destination = jnp.maximum(position - warmup + 1, 0)
        next_keys, next_words = _cross_forward_step(
            first_identity - warmup + position, (keys[layer], words[layer]), allowed=allowed,
            context=context, geometry=geometry, actor_width=actor_width,
        )
        # Only the final key row is needed; the last forward word remains unused.
        return (keys.at[destination].set(next_keys),
                words.at[destination].set(next_words, mode="drop"))

    # The schedule has five or ten steps per block, independent of game contents.
    return lax.fori_loop(0, warmup + 5, advance, (keys, words))


def _cross_empty_identity(allowed, context, identity):
    """Recognize an identity whose only legal occurrence changes no signature.

    Args:
        allowed: Complete occurrence restrictions for this identity.
        context: Original local coordinates and exclusion effects.
        identity: Current identity index.

    Returns:
        Whether the sole transition is an unconditional identity on every state.
    """
    # Empty occurrence alone is insufficient: removing a forbidden local value
    # could merge signatures or empty a remaining card. Require no local field.
    only_empty = (allowed[0] == jnp.uint32(1)) & jnp.all(allowed[1:] == 0)
    unchanged = context.fields[identity] == context.fields[identity + 1]
    if context.counters is not None:
        # Resetting color presence can merge graph vertices even with no new cards.
        unchanged &= ~(context.counters.has_colors & (identity % 5 == 4))
    return only_empty & unchanged


def _cross_lookup(keys, words, sought, starts):
    """Look up destination words in the saved forward canonical key bank.

    Args:
        keys: Keys sorted within fixed observer-subset buckets.
        words: Values associated with those keys.
        sought: Destination keys for one transition tile.
        starts: Fixed bucket offsets.

    Returns:
        Exact matching words, or zero for keys absent from the forward graph.
    """
    # All candidates share seven exact search steps. Keep one loop body instead
    # of copying the indexed lookup and its bounds checks into every step.
    used = jnp.where(sought != jnp.uint32(_CROSS_EMPTY), sought >> 25, 0)
    start = starts[used]
    size = starts[used + 1] - start

    def narrow(_, bounds):
        """Retain the half-interval that can still contain each requested key.

        Args:
            _: Fixed search-step ordinal.
            bounds: Current lower and exclusive upper bounds for each candidate.

        Returns:
            Updated bounds, unchanged for intervals that have already closed.
        """
        # A closed interval stays closed; missing keys still reach the same slot.
        low, high = bounds
        middle = (low + high) // 2
        value = keys[start + jnp.minimum(middle, size - 1)]
        before = value < sought
        return (
            jnp.where((low < high) & before, middle + 1, low),
            jnp.where((low < high) & ~before, middle, high),
        )

    low, _ = lax.fori_loop(0, 7, narrow, (jnp.zeros_like(start), size))
    position = start + jnp.minimum(low, size - 1)
    found = (
        (low < size)
        & (keys[position] == sought)
        & (sought != jnp.uint32(_CROSS_EMPTY))
    )
    return jnp.where(found, words[position], jnp.zeros((), words.dtype))


def _cross_witness_edge(actor, destinations, edges, target):
    """Choose the first reachable edge extending the already selected suffix.

    Args:
        actor: Current identity's occurrence in the other hidden hand.
        destinations: Canonical destination keys for this structural tile.
        edges: Forward and backward compatible source-subset words.
        target: Exact destination key and actor subset for the requested witness.

    Returns:
        First compatible tile row, its actor occurrence, and whether it exists.
    """
    # The first true row keeps the original deterministic traversal order.
    previous = target[1] ^ actor
    possible = ((actor & target[1]) == actor) & (destinations == target[0])
    possible &= (edges & (jnp.uint32(1) << previous)) != 0
    row = jnp.argmax(possible)
    found = possible[row]
    return row, jnp.where(found, actor, jnp.uint32(0)), found


def _cross_reverse_occurrences(source, selected, destinations, backward, allowed,
                               width, actor_width, target, supported, recover_matching):
    """Recover supported edges and one incoming witness edge from a tile.

    Args:
        source: Forward-reachable actor-subset words at candidate sources.
        selected: Candidate observer occurrences.
        destinations: Candidate canonical destination keys.
        backward: Backward-live actor-subset words at candidate destinations.
        allowed: This identity's complete local occurrence restrictions.
        width: Observer width.
        actor_width: Actor width.
        target: Exact destination key and actor subset for the single witness.
        supported: Supported occurrence words accumulated from earlier tiles.
        recover_matching: Whether this tile still needs its first witness edge.

    Returns:
        Backward source words, supported occurrence words, chosen tile row,
        chosen actor occurrence, and whether a witness edge was found.
    """
    masks = jnp.asarray(_DISJOINT_LOW_BITS, jnp.uint32)
    empty = (jnp.zeros_like(source), supported, jnp.int32(0), jnp.uint32(0), jnp.bool_(False))

    def include(actor, carry):
        """Map destination subset bits back across one actor occurrence.

        Args:
            actor: This identity's candidate subset in the other hidden hand.
            carry: Accumulated support and any first selected witness edge.

        Returns:
            Support from every compatible edge and the optional witness choice.
        """
        reached, support, chosen, chosen_actor, found = carry
        actor = actor.astype(jnp.uint32)
        occurrence = selected | (actor << width)
        fits = _occurrence_flags(allowed, occurrence)
        # Disjoint subsets satisfy U union A = U + A, so this shift maps back.
        edges = source & backward if actor_width == 0 else source & masks[actor] & (backward >> actor)
        edges = jnp.where(fits, edges, jnp.zeros((), source.dtype))
        word = mask_reductions.union(jnp.where(edges != 0, jnp.uint32(1) << (occurrence & 31), 0))
        index = (actor << width) >> 5
        support = support.at[index].set(support[index] | word)
        # Support needs every edge; a requested witness needs only the first.
        choice = grounding_batches.run_if_needed(
            None if recover_matching is None else recover_matching & ~found,
            lambda: _cross_witness_edge(actor, destinations, edges, target),
            (chosen, chosen_actor, found),
        )
        return reached | edges, support, *choice

    if actor_width == 0:
        return include(jnp.uint32(0), empty)
    return lax.fori_loop(0, 1 << actor_width, include, empty)


def _cross_union_sources(backward, owners, values):
    """Union a tile's backward words into its ordered source rows.

    Args:
        backward: Source-layer co-reachability accumulated from earlier tiles.
        owners: Nondecreasing source rows, including out-of-range padding.
        values: New backward words for each structural candidate.

    Returns:
        Updated source co-reachability without repeated-index scatter races.
    """
    def include(index, result):
        """Merge one incoming edge into the accumulated source word.

        Args:
            index: Edge position in the bounded source tile.
            result: Source words accumulated through the preceding edge.

        Returns:
            Source words including this edge, with padding discarded.
        """
        # Sequential writes see earlier values even when source rows repeat.
        owner = owners[index]
        previous = result[jnp.minimum(owner, result.size - 1)]
        return result.at[owner].set(previous | values[index], mode="drop")

    return lax.fori_loop(0, owners.size, include, backward)


def _cross_reverse_tile(tile, carry, *, identity, keys, forward, next_keys,
                        next_backward, allowed, context, geometry, actor_width, target,
                        recover_matching):
    """Accumulate one reverse tile and retain its first exact witness edge.

    Args:
        tile: Structural candidate tile index.
        carry: Source backward bank, occurrence support, and witness choice.
        identity: Current global identity index.
        keys: Forward source keys.
        forward: Forward source actor-subset words.
        next_keys: Saved canonical destination keys.
        next_backward: Destination co-reachability words.
        allowed: This identity's complete local occurrence restrictions.
        context: Fixed transition context.
        geometry: Structural subset geometry.
        actor_width: Actor slot count.
        target: Exact destination key and actor subset for the witness.
        recover_matching: Whether this question requests an assignment.

    Returns:
        The accumulated support, backward words, and one incoming witness edge.
    """
    backward, supported, chosen_key, chosen_actor, chosen_occurrence, found = carry
    owners, selected, destinations = _cross_tile(keys, context, geometry, identity, tile)
    safe_owners = jnp.minimum(owners, keys.size - 1)
    source = jnp.where(owners < keys.size, forward[safe_owners], jnp.zeros((), forward.dtype))
    suffix = _cross_lookup(next_keys, next_backward, destinations, geometry[-1])
    values, supported, row, actor, available = _cross_reverse_occurrences(
        source, selected, destinations, suffix, allowed, context.incident.size,
        actor_width, target, supported,
        None if recover_matching is None else recover_matching & ~found,
    )
    backward = _cross_union_sources(backward, owners, values)
    if recover_matching is None:
        return backward, supported, chosen_key, chosen_actor, chosen_occurrence, found
    choose = ~found & available
    return (
        backward, supported, jnp.where(choose, keys[safe_owners[row]], chosen_key),
        jnp.where(choose, target[1] ^ actor, chosen_actor),
        jnp.where(choose, selected[row] | (actor << context.incident.size), chosen_occurrence),
        found | available,
    )


def _cross_assign_reverse_layer(identity, layer, carry, *, keys, forward, allowed, context,
                         geometry, actor_width, card_bits, recover_matching):
    """Recover all occurrences and extend one witness through an identity.

    Args:
        identity: Global identity index.
        layer: Source boundary index in the rebuilt local block.
        carry: Current backward bank, supported bank, target, and witness.
        keys: Rebuilt local canonical key banks.
        forward: Rebuilt local actor-subset banks.
        allowed: Complete local occurrence constraints.
        context: Fixed transition context.
        geometry: Structural subset geometry.
        actor_width: Actor position count.
        card_bits: One positional bit for each frame card.
        recover_matching: Whether the question requests a complete assignment.

    Returns:
        Reverse state advanced to the preceding identity boundary.
    """
    # Local graph coordinates differ from the identity's original global index.
    next_backward, supported, target_key, target_actor, matching = carry
    empty = (jnp.zeros_like(next_backward), jnp.zeros_like(allowed[identity]),
             jnp.uint32(0), jnp.uint32(0), jnp.uint32(0), jnp.bool_(False))
    include = functools.partial(
        _cross_reverse_tile, identity=identity, keys=keys[layer],
        forward=forward[layer], next_keys=keys[layer + 1],
        next_backward=next_backward, allowed=allowed[identity], context=context,
        geometry=geometry, actor_width=actor_width, target=(target_key, target_actor),
        recover_matching=recover_matching,
    )
    include = functools.partial(
        _cross_if_reachable, forward=forward[layer], geometry=geometry, update=include,
    )
    backward, row, chosen_key, chosen_actor, occurrence, found = lax.fori_loop(
        0, geometry[0].size // _CROSS_TILE, include, empty
    )
    if recover_matching is None:
        return backward, supported.at[identity].set(row), target_key, target_actor, matching
    matching = jnp.where(found & ((occurrence & card_bits) != 0), identity.astype(jnp.int8), matching)
    return backward, supported.at[identity].set(row), chosen_key, chosen_actor, matching


def _cross_reverse_layer(position, carry, *, first_identity, keys, forward, allowed, context,
                         geometry, actor_width, card_bits, recover_matching):
    """Reuse unchanged graph vertices when an identity has no possible cards.

    Args:
        position: Reverse sweep index.
        carry: Current backward bank, supported bank, target, and witness.
        first_identity: First global identity in the rebuilt block.
        keys: Rebuilt local forward signature banks.
        forward: Rebuilt local forward actor-subset banks.
        allowed: Complete local occurrence constraints.
        context: Fixed signature transition context.
        geometry: Fixed transition geometry.
        actor_width: Actor slot count.
        card_bits: Positional bits for witness construction.
        recover_matching: Whether the question requests a complete assignment.

    Returns:
        Reverse state advanced through either the unchanged or full transition.
    """
    # Walk backward within the reconstructed block while retaining global facts.
    layer = 4 - position
    identity = first_identity + layer
    backward, supported, target_key, target_actor, matching = carry
    row = jnp.zeros_like(allowed[identity]).at[0].set(jnp.any(backward != 0))
    unchanged = (backward, supported.at[identity].set(row), target_key, target_actor, matching)
    # Required color resets still take the full reverse walk. Other unchanged
    # edges keep their own game's carry without starting that calculation.
    return grounding_batches.run_if_needed(
        ~_cross_empty_identity(allowed[identity], context, identity),
        lambda: _cross_assign_reverse_layer(
            identity, layer, carry, keys=keys, forward=forward, allowed=allowed, context=context,
            geometry=geometry, actor_width=actor_width, card_bits=card_bits,
            recover_matching=recover_matching,
        ),
        unchanged,
    )


def _cross_reverse_block(position, carry, *, keys, forward, allowed, context,
                         geometry, actor_width, card_bits, recover_matching):
    """Rebuild and consume one block without retaining other local histories.

    Args:
        position: Reverse block index, zero for the final block.
        carry: Backward reachability, support, witness target, and matching.
        keys: Two interior canonical key checkpoints at boundaries 5 and 15.
        forward: Two interior actor-subset reachability checkpoints.
        allowed: Complete local occurrence constraints.
        context: Fixed transition context.
        geometry: Structural subset geometry.
        actor_width: Actor position count.
        card_bits: Positional bits used to construct the witness.
        recover_matching: Whether the question requests a complete assignment.

    Returns:
        Reverse state at this block's starting checkpoint.
    """
    # Finish each block before reusing the same six-layer reconstruction buffer.
    block = 4 - position
    initial_keys, initial_words = _cross_initial_boundary(keys.shape[1], forward.dtype)
    checkpoint = jnp.clip((block - 1) // 2, 0, keys.shape[0] - 1)
    boundary = (jnp.where(block == 0, initial_keys, keys[checkpoint]),
                jnp.where(block == 0, initial_words, forward[checkpoint]))
    # Even noninitial blocks warm five identities from boundary five or fifteen.
    # The existing reconstruction callsite still executes only five or ten steps.
    warmup = jnp.where((block > 0) & (block % 2 == 0), jnp.int32(5), jnp.int32(0))
    local_keys, local_forward = _cross_rebuild_block(
        block * 5, boundary, allowed, context, geometry, actor_width, warmup=warmup,
    )
    step = functools.partial(
        _cross_reverse_layer, first_identity=block * 5, keys=local_keys,
        forward=local_forward, allowed=allowed, context=context, geometry=geometry,
        actor_width=actor_width, card_bits=card_bits,
        recover_matching=recover_matching,
    )
    return lax.fori_loop(0, 5, step, carry)


def _cross_final_match(terminal, occupied, width):
    """Identify complete paths after all identities and counter resets.

    Args:
        terminal: Final canonical keys and reachable actor subsets.
        occupied: All present observer and actor positions.
        width: Number of observer positions packed into each graph key.

    Returns:
        The complete observer key, actor subset, reverse boundary and feasibility.
    """
    # Only a path assigning every occupied card can answer the complete question.
    target_key = (occupied & ((1 << width) - 1)) << jnp.uint32(25)
    target_actor = occupied >> width
    target_bit = (jnp.uint32(1) << target_actor).astype(terminal[1].dtype)
    final = terminal[0] == target_key
    feasible = jnp.any(final & ((terminal[1] & target_bit) != 0))
    return target_key, target_actor, jnp.where(final, target_bit, jnp.zeros_like(target_bit)), feasible


def _cross_supported_occurrences(allowed, occupied, context, geometry, keys, forward,
                                 terminal, card_count, recover_matching):
    """Recover supported complete occurrences and any requested witness.

    Args:
        allowed: Exact local occurrence bank.
        occupied: Complete occupied frame subset.
        context: Fixed transition context.
        geometry: Structural subset geometry.
        keys: Forward canonical keys at two interior checkpoints.
        forward: Forward actor-subset words at the same checkpoints.
        terminal: Final boundary pair consumed before reverse reconstruction.
        card_count: Static total frame width.
        recover_matching: Whether to select a complete path during the support walk.

    Returns:
        Supported occurrence bank, complete matching, and scalar feasibility.
    """
    width = context.incident.size
    target_key, target_actor, backward, feasible = _cross_final_match(terminal, occupied, width)
    card_bits = jnp.uint32(1) << jnp.arange(card_count, dtype=jnp.uint32)
    matching = jnp.full((card_count,), -1, jnp.int8)
    initial = (backward, jnp.zeros_like(allowed), target_key, target_actor, matching)
    # The witness target and backward frontier carry intact between blocks.
    step = functools.partial(_cross_reverse_block, keys=keys, forward=forward, allowed=allowed,
                             context=context, geometry=geometry, actor_width=card_count - width,
                             card_bits=card_bits, recover_matching=recover_matching)
    _, supported, _, _, matching = lax.fori_loop(0, 5, step, initial)
    return supported, matching, feasible


def _cross_identity_support(domains, valid, capacities, promised, upper, minimums,
                            live, allowed, occupied, incompatibilities, duplicate,
                            counters=None, recover_matching=True, feasibility_only=False):
    """Compose pair exclusions with the shared exact local occurrence factors.

    Args:
        domains: Packed frame domains.
        valid: Occupied frame positions.
        capacities: Physical upper bounds.
        promised: Useful-copy supplier flags.
        upper: Useful-copy upper bounds.
        minimums: Original supplier lower bounds.
        live: Publicly useful identity bits.
        allowed: Already prepared exact local occurrence constraints.
        occupied: Complete occupied subset.
        incompatibilities: Observer pair rows [H, H, 25].
        duplicate: Whether additional-useful-copy duplicate masks are requested.
        counters: Optional normalized distinct-identity counter factors.
        recover_matching: Whether to select a complete assignment during the reverse walk.
        feasibility_only: Whether the forward terminal match is the only result.

    Returns:
        Supported identities, feasibility, optional duplicates, and a witness.
        Unsupported domain premises publish failure, never truncated support.
        A feasibility-only request returns that Boolean without reverse recovery.
    """
    supported_domains = incompatibility_domains_supported(domains, valid, incompatibilities)
    context = _prepare_cross_context(domains, valid, incompatibilities, counters)
    if context.counters is not None:
        supported_domains &= context.counters.supported
    supported_domains &= jnp.all(
        (capacities >= 0) & (upper >= 0) & (minimums >= 0)
        & (minimums <= capacities) & (minimums <= upper)
    )
    geometry = _cross_arrays(incompatibilities.shape[0])
    keys, forward, terminal = _cross_forward_banks(
        allowed, context, geometry, domains.size - incompatibilities.shape[0],
        keep_checkpoints=not feasibility_only,
    )
    if feasibility_only:
        return supported_domains & _cross_final_match(terminal, occupied, context.incident.size)[-1]
    supported, matching, feasible = _cross_supported_occurrences(
        allowed, occupied, context, geometry, keys, forward, terminal, domains.size,
        recover_matching,
    )
    feasible &= supported_domains
    supported = jnp.where(feasible, supported, jnp.uint32(0))
    support, duplicates = _project_occurrence_cards(supported, promised, upper, live, domains.size)
    if recover_matching is not None:
        matching = jnp.where(feasible & valid & recover_matching, matching, jnp.int8(-1))
    return support, feasible, duplicates if duplicate else None, matching
