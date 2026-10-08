# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Retain identity relationships independently of temporary positive roles.

A coverage clause requires an original supplier; equality relates two cards.
NAND forbids a cohort from supplying both of two identities. A generic unary
truth table preserves every allowed occurrence subset of up to five original
cards, including coverage, copy limits, and independent-supplier absence.
Four uint32 words hold fifty Stable Card bits, a nine-bit identity payload,
a five-bit combined owner/kind code, and either an occurrence truth table or
four quota-and-exclusion descriptors sharing the original source cohort.
Shared coverage uses the same words to preserve an original supplier cohort
across hands, before a query specializes its visible and hidden cards. Its
certified public condition applies to every observer; its owner is an allocation
coordinate. Other relationship kinds retain their observer-local meaning.
Zero code means unused; an active false table means contradiction.
A card can leave only once, so each removed card has one slot for each other
observer. Callers choose one complete relation for each insertion coordinate.

Reconstruct temporary occurrence factors for the existing joint grounding
calculation. These records neither promise a useful copy nor create a Prompt.
NANDs compile separately into binary incompatibility matrices for the shared
solver; occurrence factors alone do not enforce them. These operators do not
implement the complete trusted-action predicate.
"""

import jax
import jax.numpy as jnp

from rl.conventions.h_group import hsm_types
from rl.conventions.h_group import mask_reductions


_SOURCE_HIGH_MASK = jnp.uint32((1 << 18) - 1)
_IDENTITY_SHIFT = 18
_OWNER_KIND_SHIFT = 27
_OCCURRENCE = 1
_PAIR_EQUAL = 2
_NAND = 3
_COUNT_BUNDLE = 4
_SHARED_COVERAGE = 5
_SHARED_COVERAGE_CODE = 21


def _decode_metadata(high):
    """Read the identity payload and owning observer without changing sources.

    Args:
        high: High words with arbitrary leading dimensions.

    Returns:
        Nine-bit payload, observer seats, and kinds; unused words have kind zero.
    """
    code = high >> _OWNER_KIND_SHIFT
    offset = jnp.maximum(code, jnp.uint32(1)) - jnp.uint32(1)
    shared = code >= _SHARED_COVERAGE_CODE
    return (
        (high >> _IDENTITY_SHIFT) & jnp.uint32(511),
        jnp.where(shared, code - _SHARED_COVERAGE_CODE, offset >> 2),
        jnp.where(shared, _SHARED_COVERAGE,
                  jnp.where(code != 0, (offset & jnp.uint32(3)) + jnp.uint32(1), 0)),
    )


def _encode_high(sources, payload, owner, kind):
    """Pack source bits and metadata into one high word.

    Args:
        sources: Original high source bits, possibly carrying old metadata.
        payload: Singleton identity or unordered-pair code.
        owner: Receiving observer seats.
        kind: Relationship kinds, zero for unused words.

    Returns:
        Packed uint32 high words with the requested metadata.
    """
    code = jnp.where(kind != 0, jnp.uint32(4) * owner + kind, jnp.uint32(0))
    # Five previously unused codes preserve every existing operator's bytes.
    code = jnp.where(kind == _SHARED_COVERAGE, _SHARED_COVERAGE_CODE + owner, code)
    return (sources & _SOURCE_HIGH_MASK) | (payload << _IDENTITY_SHIFT) | (
        code << _OWNER_KIND_SHIFT
    )


def _pair_identities(payload):
    """Decode one of the 300 unordered distinct-identity pairs.

    Args:
        payload: Pair indices encoded as j*(j-1)/2+i for 0<=i<j<25.

    Returns:
        Smaller and larger identity indices, with the original leading shape.
    """
    # Find the last triangular boundary without expanding every record across
    # all twenty-four boundaries. Five fixed steps cover the whole identity set.
    upper = jnp.zeros_like(payload)
    for step in (16, 8, 4, 2, 1):
        proposed = upper + jnp.uint32(step)
        boundary = proposed * (proposed - jnp.uint32(1)) // jnp.uint32(2)
        allowed = (proposed < hsm_types.NUM_IDENTITIES) & (boundary <= payload)
        upper = jnp.where(allowed, proposed, upper)
    return payload - upper * (upper - jnp.uint32(1)) // jnp.uint32(2), upper


def empty_relationships(batch_size, num_players):
    """Allocate one clause slot per physical removal and receiving observer.

    Args:
        batch_size: Number of independent games.
        num_players: Number of physical seats in each game.

    Returns:
        Empty uint32 words shaped [B, 50 * (P - 1), 4].
    """
    # Physical card IDs supply permanent insertion coordinates without a search.
    capacity = hsm_types.MAX_CARDS * (num_players - 1)
    return jnp.zeros((batch_size, capacity, 4), dtype=jnp.uint32)


def observer_bits(state):
    """Pack the observer seats whose retained clauses require joint repair.

    Args:
        state: Persistent or scalar-query relationship bank.

    Returns:
        Uint32 [B] applicable observers, including active contradictions and
        public shared clauses applying to every physical seat.
    """
    # A certified public clause also constrains the original discarder when
    # modeling another hand. Its recipient coordinate cannot limit query scope.
    # Keep empty unsatisfied clauses active with that same public scope.
    _, owners, kind = _decode_metadata(state.relation_words[..., 1])
    active = kind != 0
    all_seats = jnp.uint32((1 << state.hand_card_ids.shape[1]) - 1)
    memberships = jnp.where(
        kind == _SHARED_COVERAGE, all_seats, jnp.uint32(1) << owners
    )
    return mask_reductions.union(jnp.where(active, memberships, 0), -1)


def has_observer_relations(state, observer):
    """Find active clauses applicable to one observer in each game.

    Args:
        state: Persistent or scalar-query relationship bank.
        observer: Observer seats shaped [B].

    Returns:
        Boolean [B] indicating retained clauses, including contradictions.
    """
    # Shared membership bits keep owner tests independent of record count.
    bit = jnp.uint32(1) << jnp.maximum(observer, 0).astype(jnp.uint32)
    return (observer >= 0) & ((observer_bits(state) & bit) != 0)


def has_relations(state):
    """Find clauses used by any retained interpretation in each game.

    Args:
        state: Relationship bank and currently retained observer seats.

    Returns:
        Boolean [B] requiring relation-aware grounding.
    """
    # Query banks retain all clauses but select only one observer's variants.
    observers = state.variant_outer
    bits = jnp.uint32(1) << jnp.maximum(observers, 0).astype(jnp.uint32)
    return jnp.any((observers >= 0) & ((observer_bits(state)[:, None] & bits) != 0), -1)


def _relationship_words(state, identities, sources, kind):
    """Encode one own-hand relationship for each receiving observer.

    Args:
        state: Current stable hand IDs.
        identities: Singleton masks, or two-bit masks for NAND, shaped [B].
        sources: Selected original own-hand suppliers shaped [B, P, H].
        kind: Static relationship kind shared by this insertion.

    Returns:
        Packed clauses [B, P, 4], with empty truth and extension words.
    """
    # Stable bits follow original cards, never the slots occupied by future draws.
    cards = state.hand_card_ids.astype(jnp.int32)
    bits = jnp.uint32(1) << (jnp.maximum(cards, 0).astype(jnp.uint32) % 32)
    active = sources & (cards >= 0)
    low = mask_reductions.union(jnp.where(active & (cards < 32), bits, 0), -1)
    high = mask_reductions.union(jnp.where(active & (cards >= 32), bits, 0), -1)
    identity = jax.lax.population_count(identities - jnp.uint32(1))
    if kind == _NAND:
        first = identities & (jnp.uint32(0) - identities)
        lower = jax.lax.population_count(first - jnp.uint32(1))
        upper = jax.lax.population_count((identities ^ first) - jnp.uint32(1))
        identity = upper * (upper - jnp.uint32(1)) // jnp.uint32(2) + lower
    observers = jnp.arange(cards.shape[1], dtype=jnp.uint32)
    high = _encode_high(high, identity[:, None], observers[None], jnp.uint32(kind))
    return jnp.stack((low, high, jnp.zeros_like(low), jnp.zeros_like(low)), axis=-1)


def insert_coverage(state, removed_card_id, actor, identities, sources, enabled, *, shared=False):
    """Retain a trusted removal's original source clauses atomically.

    Args:
        state: Original state before the real card removal.
        removed_card_id: Original stable target IDs shaped [B].
        actor: Acting seats shaped [B].
        identities: Required singleton identity masks shaped [B].
        sources: Original source candidates on physical hand slots, [B, P, H].
        enabled: Proven clause applicability shaped [B, P].
        shared: Whether the caller has proved one public condition on the full
            original source cohort. Every observer may then use it in modeled
            queries. Cross-hand sources alone do not establish this premise.

    Returns:
        State with complete clauses, or unchanged clauses and sticky overflow
        if a synthetic short bank or conflicting insertion cannot hold them.
    """
    # Own-hand tables retain their established encoding. Shared coverage keeps
    # the entire original cohort so later actor queries can change visibility.
    kind = _SHARED_COVERAGE if shared else _OCCURRENCE
    words = _relationship_words(state, identities, sources, kind)
    if shared:
        low = mask_reductions.union(words[..., 0], -1)
        high = mask_reductions.union(words[..., 1] & _SOURCE_HIGH_MASK, -1)
        metadata = words[..., 1] & ~_SOURCE_HIGH_MASK
        words = words.at[..., 0].set(low[:, None])
        words = words.at[..., 1].set(metadata | high[:, None])
    else:
        count = jnp.sum(sources & (state.hand_card_ids >= 0), axis=-1)
        truth = _meaningful_truth_bits(count) & ~jnp.uint32(1)
        words = words.at[..., 2].set(truth)
    return _insert_words(state, removed_card_id, actor, words, enabled)


def insert_equality(state, removed_card_id, actor, sources, enabled):
    """Retain equality of exactly two original cards without a positive role.

    Args:
        state: Original state before the real card removal.
        removed_card_id: Original discarded target IDs shaped [B].
        actor: Acting seats shaped [B].
        sources: Two original own-hand members per enabled observer, [B, P, H].
        enabled: Proven equality applicability shaped [B, P].

    Returns:
        State with complete pair equalities, or unchanged records and overflow
        if an enabled pair is malformed or cannot fit atomically.
    """
    # Equality has no selected identity until a member is publicly revealed.
    # Larger cohorts need different reveal semantics and cannot use this tag.
    valid_sources = sources & (state.hand_card_ids >= 0)
    malformed = jnp.any(enabled & (jnp.sum(valid_sources, axis=-1) != 2), axis=-1)
    retained = _insert_relationship(
        state, removed_card_id, actor, jnp.ones_like(actor, dtype=jnp.uint32),
        valid_sources, enabled & ~malformed[:, None], _PAIR_EQUAL,
    )
    return retained.replace(capacity_overflow=retained.capacity_overflow | malformed)


def insert_nand(state, removed_card_id, actor, identities, sources, enabled):
    """Forbid an original cohort from covering both indicated identities.

    Args:
        state: Original state before the real removal.
        removed_card_id: Original discarded target IDs [B].
        actor: Acting seats [B].
        identities: Exactly two identity bits per game [B].
        sources: Original own-hand cohorts [B, P, H].
        enabled: Proven relation applicability [B, P].

    Returns:
        State with atomic NAND records, or unchanged records and sticky overflow
        for malformed identity pairs or allocation failure. Small cohorts are
        tautologies and allocate nothing.
    """
    valid_sources = sources & (state.hand_card_ids >= 0)
    enabled &= jnp.arange(sources.shape[1])[None] != actor[:, None]
    enabled &= removed_card_id[:, None] >= 0
    invalid = (jax.lax.population_count(identities) != 2)
    invalid |= (identities & ~hsm_types.FULL_IDENTITY_MASK) != 0
    malformed = jnp.any(enabled, axis=-1) & invalid
    enabled &= (jnp.sum(valid_sources, axis=-1) >= 2) & ~malformed[:, None]
    retained = _insert_relationship(
        state, removed_card_id, actor, identities, valid_sources, enabled, _NAND
    )
    return retained.replace(capacity_overflow=retained.capacity_overflow | malformed)


def insert_count_limit(
    state, removed_card_id, actor, identities, sources, limits, enabled, *,
    excluded_sources=None,
):
    """Bound occurrences and exclude designated original suppliers together.

    Args:
        state: Original hand registry and compact relationship bank.
        removed_card_id: Original event targets [B]. Negative IDs disable insertion.
        actor: Acting seats [B].
        identities: Singleton uint32 identity masks [B].
        sources: Selected original own-hand members [B, P, H].
        limits: Integer upper bounds [B, P]; negative means contradiction.
        enabled: Proven applicability for receiving observers [B, P].
        excluded_sources: Optional original source flags [B, P, H] that must
            not hold the identity, independent of the total count allowance.
            Enabled exclusions outside the declared cohort are malformed.

    Returns:
        State with complete count limits, or unchanged records and sticky
        overflow for malformed inputs, invalid coordinates, or conflicts.
        Only a completely unrestricted occurrence table allocates nothing.
    """
    # The legacy API requires one actual singleton, not a padding identity.
    excluded = jnp.zeros_like(sources) if excluded_sources is None else excluded_sources
    return _insert_count_factors(
        state, removed_card_id, actor, identities[:, None], sources,
        limits[..., None], enabled, excluded[..., None], single=True,
    )


def insert_count_limits(
    state, removed_card_id, actor, identities, sources, limits, enabled, *, excluded_sources=None,
):
    """Retain up to four complete unary requirements in one event coordinate.

    Args:
        state: Original registry and four-word relationship bank.
        removed_card_id: Original event targets [B]; negative IDs disable insertion.
        actor: Acting seats [B].
        identities: Distinct singleton identity masks or zero padding [B, 4].
        sources: Common original own-hand cohort [B, P, H].
        limits: Signed upper counts [B, P, 4]; negative means contradiction.
        enabled: Applicable receiving observers [B, P].
        excluded_sources: Optional independent forbidden sources [B, P, H, 4].
            None keeps physical count bounds alone. Padding identities must have
            no exclusions; active exclusions must be sources.

    Returns:
        Atomically updated state, or unchanged records and sticky overflow for
        malformed inputs, duplicate identities, or conflicting coordinates.

    Raises:
        ValueError: Input axes do not match the four-factor bundle contract.
    """
    # A bundle is one conjunction and is never published a factor at a time.
    batch, players, hand = state.hand_card_ids.shape
    if excluded_sources is None:
        excluded_sources = jnp.zeros((batch, players, hand, 4), dtype=jnp.bool_)
    expected = ((batch,), (batch,), (batch, 4), (batch, players, hand),
                (batch, players, 4), (batch, players), (batch, players, hand, 4))
    inputs = (removed_card_id, actor, identities, sources, limits, enabled, excluded_sources)
    if any(value.shape != shape for value, shape in zip(inputs, expected)):
        raise ValueError("Count bundles require exactly four aligned identity, quota, and exclusion lanes.")
    return _insert_count_factors(
        state, removed_card_id, actor, identities, sources, limits, enabled,
        excluded_sources, single=False,
    )


def _insert_count_factors(state, removed_card_id, actor, identities, sources,
                          limits, enabled, excluded, *, single):
    """Validate common sources before publishing a unary table or a bundle.

    Args:
        state: Original registry and relationship bank.
        removed_card_id: Original event targets [B].
        actor: Acting seats [B].
        identities: Singleton masks [B, K], with padding allowed only for bundles.
        sources: Common original cohorts [B, P, H].
        limits: Signed quotas [B, P, K].
        enabled: Receiving observer applicability [B, P].
        excluded: Forbidden source flags [B, P, H, K].
        single: Whether to preserve the legacy single-table representation.

    Returns:
        State with complete records or per-game atomic overflow.
    """
    # Validate requested predicates before dropping tautologies or padding.
    players = state.hand_card_ids.shape[1]
    enabled &= jnp.arange(players)[None] != actor[:, None]
    enabled &= removed_card_id[:, None] >= 0
    active = identities != 0
    invalid = (jax.lax.population_count(identities) != 1) & (active | single)
    invalid |= (identities & ~hsm_types.FULL_IDENTITY_MASK) != 0
    duplicate = (identities[..., :, None] == identities[..., None, :]) & active[..., :, None]
    duplicate &= ~jnp.eye(identities.shape[-1], dtype=jnp.bool_)
    invalid = jnp.any(invalid, axis=-1) | jnp.any(duplicate, axis=(-2, -1))
    invalid |= (actor < 0) | (actor >= players) | (removed_card_id >= hsm_types.MAX_CARDS)
    bad_sources = jnp.any(sources & (state.hand_card_ids >= hsm_types.MAX_CARDS), axis=-1)
    valid_sources = sources & (state.hand_card_ids >= 0)
    bad_sources |= jnp.sum(valid_sources, axis=-1) > 5
    malformed = jnp.any(enabled & (invalid[:, None] | bad_sources), axis=-1)
    outside = excluded & (~valid_sources[..., None] | ~active[:, None, None])
    malformed |= jnp.any(enabled & jnp.any(outside, axis=(-2, -1)), axis=-1)
    if single:
        words = _count_limit_words(state, identities[:, 0], valid_sources, limits[..., 0], excluded[..., 0])
        enabled &= words[..., 2] != _meaningful_truth_bits(jnp.sum(valid_sources, axis=-1))
    else:
        words = _count_bundle_words(state, identities, valid_sources, limits, excluded)
        enabled &= (words[..., 1] >> _OWNER_KIND_SHIFT) != 0
    enabled &= ~malformed[:, None]
    retained = _insert_words(state, removed_card_id, actor, words, enabled)
    return retained.replace(capacity_overflow=retained.capacity_overflow | malformed)


def _meaningful_truth_bits(count):
    """Select exactly the truth entries for an original cohort's arity.

    Args:
        count: Number of source cards, at most five, on arbitrary leading axes.

    Returns:
        Uint32 masks with the lowest 2**count bits set.
    """
    # A right shift also handles five cards without shifting a one past bit 31.
    entries = jnp.left_shift(jnp.uint32(1), count.astype(jnp.uint32))
    return jnp.uint32(0xFFFFFFFF) >> (jnp.uint32(32) - entries)


def _source_order_bits(state, sources):
    """Name each source position in ascending original Stable Card ID order.

    Args:
        state: Current original hand registry.
        sources: Selected occupied source positions [B, P, H].

    Returns:
        One occurrence-coordinate bit per source, zero for other hand slots.
    """
    # Hand movement cannot reorder a retained truth table's original coordinates.
    cards = state.hand_card_ids.astype(jnp.int32)
    earlier = cards[..., None, :] < cards[..., :, None]
    ranks = jnp.sum(earlier & sources[..., None, :], axis=-1).astype(jnp.uint32)
    return jnp.where(sources, jnp.uint32(1) << ranks, jnp.uint32(0))


def _count_limit_words(state, identities, sources, limits, excluded_sources):
    """Encode the complete count and independent-source occurrence predicate.

    Args:
        state: Original Stable Card IDs.
        identities: Singleton identity masks [B].
        sources: Original cohorts [B, P, H].
        limits: Signed upper bounds [B, P].
        excluded_sources: Optional source positions forbidden to hold the identity.

    Returns:
        Four-word records containing the exact allowed source subsets.
    """
    # Both clauses describe one identity, so their conjunction is one small table.
    words = _relationship_words(state, identities, sources, _OCCURRENCE)
    excluded = jnp.zeros_like(sources) if excluded_sources is None else excluded_sources
    forbidden = mask_reductions.union(jnp.where(
        excluded, _source_order_bits(state, sources), jnp.uint32(0)
    ), -1)
    subsets = jnp.arange(32, dtype=jnp.uint32)
    allowed = jax.lax.population_count(subsets).astype(jnp.int32) <= limits[..., None]
    allowed &= (subsets & forbidden[..., None]) == 0
    truth = mask_reductions.union(jnp.where(allowed, jnp.uint32(1) << subsets, 0), -1)
    truth &= _meaningful_truth_bits(jnp.sum(sources, axis=-1))
    return words.at[..., 2].set(truth)


def _count_bundle_words(state, identities, sources, limits, excluded):
    """Encode required identities against one ascending-ID source cohort.

    Args:
        state: Original Stable Card registry.
        identities: Singleton masks or padding [B, 4].
        sources: Occupied original cohorts [B, P, H].
        limits: Signed quotas [B, P, 4].
        excluded: Original forbidden source positions [B, P, H, 4].

    Returns:
        Canonical four-word conjunctions, including true and false predicates.
    """
    # The original source bitmap is shared by every descriptor in this event.
    words = _relationship_words(state, jnp.ones_like(identities[:, 0]), sources, _COUNT_BUNDLE)
    forbidden = mask_reductions.union(jnp.where(
        excluded, _source_order_bits(state, sources)[..., None], jnp.uint32(0)
    ), -2)
    labels = jnp.where(identities != 0, jax.lax.population_count(identities - 1), 31)
    owners = jnp.arange(sources.shape[1], dtype=jnp.uint32)[None]
    return _pack_bundle(words[..., 0], words[..., 1] & _SOURCE_HIGH_MASK, owners,
                        labels[:, None], limits, forbidden)


def _pack_bundle(low, source_high, owners, labels, limits, excluded):
    """Normalize four count descriptors and pack one complete conjunction.

    Args:
        low: Common low Stable-ID source bits.
        source_high: Common high source bits without metadata.
        owners: Broadcastable receiving observer seats.
        labels: Identity indices or sentinel 31, on a final four-factor axis.
        limits: Signed count bounds matching the descriptor axes.
        excluded: Five-bit source-position exclusions for each descriptor.

    Returns:
        Canonical four-word records with tautologies retired and false active.
    """
    # Identity occupies the high five bits of each 16-bit lane so sorting the
    # lanes also orders identities and puts unused descriptors last.
    count = jax.lax.population_count(low) + jax.lax.population_count(source_high)
    active = labels < hsm_types.NUM_IDENTITIES
    false = jnp.any(active & (limits < 0), axis=-1)
    maximum = count[..., None].astype(jnp.int32) - jax.lax.population_count(excluded).astype(jnp.int32)
    quotas = jnp.clip(limits, 0, maximum).astype(jnp.uint32)
    excluded = jnp.where(quotas == 0, jnp.uint32(0), excluded)
    active &= (excluded != 0) | (quotas < count[..., None])
    descriptors = jnp.where(active, (labels << 11) | (quotas << 8) | excluded, jnp.uint32(31 << 11))
    descriptors = jnp.sort(descriptors, axis=-1)
    high = _encode_high(source_high, jnp.uint32(0), owners, jnp.uint32(_COUNT_BUNDLE))
    words = jnp.stack((low, high, descriptors[..., 0] | (descriptors[..., 1] << 16),
                       descriptors[..., 2] | (descriptors[..., 3] << 16)), axis=-1)
    contradiction = jnp.stack((jnp.zeros_like(low),
        _encode_high(jnp.zeros_like(low), jnp.uint32(0), owners, jnp.uint32(_OCCURRENCE)),
        jnp.zeros_like(low), jnp.zeros_like(low)), axis=-1)
    words = jnp.where(jnp.any(active, axis=-1)[..., None], words, jnp.uint32(0))
    return jnp.where(false[..., None], contradiction, words)


def _bundle_fields(words):
    """Decode four aligned descriptor lanes without a truth-table expansion.

    Args:
        words: Four-word relationship records with arbitrary leading axes.

    Returns:
        Identity labels, signed quotas, and exclusion masks on a final axis four.
    """
    # Each uint32 holds two independent lanes; old record kinds ignore them.
    lanes = jnp.stack((words[..., 2], words[..., 2] >> 16,
                       words[..., 3], words[..., 3] >> 16), axis=-1)
    return (lanes >> 11) & 31, ((lanes >> 8) & 7).astype(jnp.int32), lanes & 31


def _insert_relationship(state, removed_card_id, actor, identities, sources, enabled, kind):
    """Publish one complete relationship per removal and observer atomically.

    Args:
        state: Original state and compact record bank.
        removed_card_id: Original physical target IDs shaped [B].
        actor: Acting seats shaped [B].
        identities: Singleton coverage or paired NAND masks; ignored for equality.
        sources: Original own-hand members shaped [B, P, H].
        enabled: Applicable receiving observers shaped [B, P].
        kind: Static relationship tag for the complete insertion.

    Returns:
        Updated state, retaining all prior records on any allocation failure.
    """
    # All operators publish complete encoded records through the same allocator.
    words = _relationship_words(state, identities, sources, kind)
    return _insert_words(state, removed_card_id, actor, words, enabled)


def _canonical_occurrence_words(words):
    """Give equivalent false unary factors one stable retained encoding.

    Args:
        words: Complete four-word records on arbitrary leading dimensions.

    Returns:
        Records with false unary factors encoded without identity or sources.
    """
    # False remains active evidence, but its discarded coordinates carry no fact.
    high = words[..., 1]
    _, _, kind = _decode_metadata(high)
    false = (kind == _OCCURRENCE) & (words[..., 2] == 0)
    low = jnp.where(false, jnp.uint32(0), words[..., 0])
    high = jnp.where(false, high & jnp.uint32(0xF8000000), high)
    extension = jnp.where(false, jnp.uint32(0), words[..., 3])
    return jnp.stack((low, high, words[..., 2], extension), axis=-1)


def _insert_words(state, removed_card_id, actor, words, enabled):
    """Publish complete encoded relationships with per-game atomic failure.

    Args:
        state: Original compact record bank.
        removed_card_id: Event target IDs [B].
        actor: Acting seats [B].
        words: Complete relationship records [B, P, 4].
        enabled: Applicable receiving observers [B, P].

    Returns:
        Updated state, retaining every previous record if an insertion fails.
    """
    # Skip the actor when mapping observers into each removed card's fixed block.
    players = state.hand_card_ids.shape[1]
    observers = jnp.arange(players)[None]
    positions = removed_card_id[:, None].astype(jnp.int32) * (players - 1)
    positions += observers - (observers > actor[:, None])
    enabled &= (observers != actor[:, None]) & (removed_card_id[:, None] >= 0)
    capacity = state.relation_words.shape[1]
    # No destination exists in an empty bank. Only an attempted insertion fails;
    # unrelated lanes retain their original state and overflow flag.
    if capacity == 0:
        return state.replace(
            capacity_overflow=state.capacity_overflow | jnp.any(enabled, axis=1)
        )
    words = _canonical_occurrence_words(words)
    batch = jnp.arange(positions.shape[0])[:, None]
    previous = state.relation_words[batch, jnp.clip(positions, 0, capacity - 1)]
    occupied = (previous[..., 1] >> _OWNER_KIND_SHIFT) != 0
    conflict = occupied & jnp.any(previous != words, axis=-1)
    failed = jnp.any(enabled & ((positions >= capacity) | conflict), axis=1)

    # A failed lane publishes no partial relationship or support.
    destinations = jnp.where(enabled & ~failed[:, None], positions, capacity)
    retained = state.relation_words.at[batch, destinations].set(words, mode="drop")
    return state.replace(
        relation_words=retained, capacity_overflow=state.capacity_overflow | failed
    )


def condition_revealed(state, transition):
    """Condition clauses on a real reveal before its stable card leaves the hand.

    Args:
        state: Current clauses, including any newly learned removal evidence.
        transition: Accepted public removal and its revealed identity.

    Returns:
        State with satisfied clauses removed and other source sets shortened.
        Equality becomes singleton coverage; a matched NAND becomes exclusion.
        Unary tables and count bundles condition the exact revealed occurrence.
    """
    # Condition original Stable Card IDs before compaction. Fresh draws never
    # inherit a removed member's positive or negative relationship.
    cards = transition.removed_card_id.astype(jnp.int32)
    bit = jnp.uint32(1) << (jnp.maximum(cards, 0).astype(jnp.uint32) % 32)
    low, high = state.relation_words[..., 0], state.relation_words[..., 1]
    # Count original earlier IDs before deleting this source coordinate.
    before_low = jnp.where(cards[:, None] >= 32, low, low & (bit[:, None] - 1))
    before_high = jnp.where(
        cards[:, None] >= 32, high & _SOURCE_HIGH_MASK & (bit[:, None] - 1), 0
    )
    rank = jax.lax.population_count(before_low) + jax.lax.population_count(before_high)
    sources = jnp.where(cards[:, None] < 32, low, high & _SOURCE_HIGH_MASK)
    present = (sources & bit[:, None]) != 0
    present &= (transition.accepted & (cards >= 0) & (transition.revealed_identity >= 0))[:, None]
    low &= ~jnp.where(present & (cards[:, None] < 32), bit[:, None], 0)
    source_high = (high & _SOURCE_HIGH_MASK) & ~jnp.where(
        present & (cards[:, None] >= 32), bit[:, None], 0
    )
    revealed = jnp.maximum(transition.revealed_identity, 0).astype(jnp.uint32)
    words = _condition_members(
        low, source_high, high, state.relation_words[..., 2],
        present, revealed[:, None], rank,
    )
    _, _, kind = _decode_metadata(high)
    bundled = _condition_bundle(
        low, source_high, state.relation_words, present, revealed[:, None], rank
    )
    words = jnp.where((kind == _COUNT_BUNDLE)[..., None], bundled, words)
    shared = _condition_shared_coverage(
        low, source_high, high, present, revealed[:, None]
    )
    words = jnp.where((kind == _SHARED_COVERAGE)[..., None], shared, words)
    return state.replace(relation_words=words)


def _condition_shared_coverage(low, source_high, original_high, present, revealed):
    """Keep an original supplier clause until a public reveal settles it.

    Args:
        low: Low source bits after deleting the accepted revealed member.
        source_high: Corresponding high source bits without metadata.
        original_high: Original identity, observer, and operator metadata.
        present: Whether this event revealed a member of the original cohort.
        revealed: Public identity indices broadcast over the records.

    Returns:
        Original-cohort clauses with matching reveals satisfied. An exhausted
        unmatched cohort remains an active contradiction.
    """
    # Visibility alone cannot retire evidence: another modeled actor may not
    # see that card. Only an accepted public matching reveal settles the clause.
    payload, owner, kind = _decode_metadata(original_high)
    high = _encode_high(source_high, payload, owner, kind)
    words = jnp.stack((low, high, jnp.zeros_like(low), jnp.zeros_like(low)), -1)
    return jnp.where((present & (payload == revealed))[..., None], jnp.uint32(0), words)


def _condition_bundle(low, source_high, words, present, revealed, rank):
    """Cofactor every required identity before deleting one common source.

    Args:
        low: Surviving low source bits.
        source_high: Surviving high source bits without metadata.
        words: Original complete records.
        present: Accepted reveal belonging to the original cohort.
        revealed: Public identity indices matching record leading axes.
        rank: Removed member's original ascending-ID source position.

    Returns:
        Four-word conjunctions, unchanged when no original member was revealed.
    """
    # One reveal changes only its identity's quota but removes the same position
    # from every historical exclusion mask. A matching excluded source is false.
    labels, limits, excluded = _bundle_fields(words)
    position = jnp.minimum(rank, jnp.uint32(4))[..., None]
    matched = present[..., None] & (labels == revealed[..., None])
    prohibited = ((excluded >> position) & 1) != 0
    limits -= matched.astype(jnp.int32)
    limits = jnp.where(matched & prohibited, -1, limits)
    shortened = (excluded & ((jnp.uint32(1) << position) - 1)) | (
        (excluded >> (position + 1)) << position
    )
    excluded = jnp.where(present[..., None], shortened, excluded)
    _, owners, _ = _decode_metadata(words[..., 1])
    conditioned = _pack_bundle(low, source_high, owners, labels, limits, excluded)
    return jnp.where(present[..., None], conditioned, words)


def _condition_truth(truth, rank, matched):
    """Cofactor one occurrence coordinate without expanding its truth entries.

    Args:
        truth: Packed original truth words.
        rank: Removed source's original ascending-ID position.
        matched: Whether the reveal holds the record's identity.

    Returns:
        Packed truth words with the chosen coordinate conditioned and removed.
    """
    # Select the requested half of each block, then close its alternating gaps.
    masks = jnp.asarray([0x55555555, 0x33333333, 0x0F0F0F0F, 0x00FF00FF, 0x0000FFFF], jnp.uint32)
    rank = jnp.minimum(rank, jnp.uint32(4))
    shift = matched.astype(jnp.uint32) * (jnp.uint32(1) << rank)
    result = (truth >> shift) & masks[rank]
    for stage in range(4):
        joined = (result | (result >> (1 << stage))) & masks[stage + 1]
        result = jnp.where(rank <= stage, joined, result)
    return result


def _condition_members(low, source_high, original_high, truth, present, revealed, rank):
    """Condition relation metadata after removing an accepted revealed member.

    Args:
        low: Surviving low source bits.
        source_high: Surviving high source bits without metadata.
        original_high: Original metadata words.
        truth: Original occurrence truth words.
        present: Accepted reveals belonging to these original cohorts.
        revealed: Broadcastable public identity indices.
        rank: Removed source's coordinate in the original truth table.

    Returns:
        Conditioned four-word records preserving all active contradictions.
    """
    # Unary factors condition either a matching or unrelated revealed identity.
    payload, owner, kind = _decode_metadata(original_high)
    conditioned = _condition_truth(truth, rank, payload == revealed)
    truth = jnp.where(present & (kind == _OCCURRENCE), conditioned, truth)
    first, second = _pair_identities(payload)
    matched = present & (kind == _NAND) & ((revealed == first) | (revealed == second))
    equality = present & (kind == _PAIR_EQUAL)
    payload = jnp.where(matched, jnp.where(revealed == first, second, first), payload)
    payload = jnp.where(equality, revealed, payload)
    count = jax.lax.population_count(low) + jax.lax.population_count(source_high)
    meaningful = _meaningful_truth_bits(count)
    truth = jnp.where(matched, jnp.uint32(1), truth)
    truth = jnp.where(equality, meaningful & ~jnp.uint32(1), truth)
    kind = jnp.where(matched | equality, jnp.uint32(_OCCURRENCE), kind)
    truth &= meaningful

    # All-true factors retire; an all-false factor stays active with no sources.
    satisfied = present & (
        ((kind == _NAND) & (count < 2)) | ((kind == _OCCURRENCE) & (truth == meaningful))
    )
    high = _encode_high(source_high, payload, owner, kind)
    words = _canonical_occurrence_words(jnp.stack((low, high, truth, jnp.zeros_like(low)), axis=-1))
    return jnp.where(satisfied[..., None], jnp.uint32(0), words)


def _occurrence_coordinates(low, high, cards, valid, subsets):
    """Map observer-slot patterns to a retained source table's coordinates.

    Args:
        low: Original low Stable Card source bits.
        high: Original high source bits and metadata.
        cards: Current observer Stable Card IDs, at most five.
        valid: Present observer positions.
        subsets: The thirty-two observer-slot patterns.

    Returns:
        Source membership in observer-slot order and compressed table indices.
    """
    # Count lower original IDs rather than assuming the query's slots are sorted.
    bits = jnp.uint32(1) << (jnp.maximum(cards, 0).astype(jnp.uint32) % 32)
    members = valid & (cards >= 0)
    members &= (jnp.where(cards < 32, low, high & _SOURCE_HIGH_MASK) & bits) != 0
    before_low = jnp.where(cards >= 32, low, low & (bits - 1))
    before_high = jnp.where(cards >= 32, high & _SOURCE_HIGH_MASK & (bits - 1), 0)
    ranks = jax.lax.population_count(before_low) + jax.lax.population_count(before_high)
    ordered = jnp.where(members, jnp.uint32(1) << ranks, jnp.uint32(0))
    positions = jnp.uint32(1) << jnp.arange(cards.size, dtype=jnp.uint32)

    def include(card, indices):
        """Add one present source's truth-table coordinate.

        Args:
            card: Current observer-slot position.
            indices: Compressed indices for the thirty-two slot patterns.

        Returns:
            Indices including this slot's original source coordinate.
        """
        # Only a present source can contribute a bit to the original relation.
        return indices | jnp.where((subsets & positions[card]) != 0, ordered[card], 0)

    required = mask_reductions.union(jnp.where(members, positions, 0))
    indices = jax.lax.fori_loop(0, cards.size, include, jnp.zeros_like(subsets))
    return required, indices


def occurrence_factors(state, grid, physical):
    """Compile public and observer-local relationships into occurrence factors.

    Args:
        state: Scalar query bank with its original observer in variant zero.
        grid: Outer-first assignment frame shaped [1, 1, 1, N].
        physical: Exact hand identities [1, P, H], read only outside the frame.

    Returns:
        Packed allowed occurrence subsets shaped [25, ceil(2**N / 32)].
        Unary tables and shared coverage restrict one identity; equality
        restricts all of them.
        NAND records require binary_incompatibilities in the same solver query.
    """
    # Own-hand tables use thirty-two patterns. Shared clauses also retain cards
    # outside this observer's hand, and use the complete valid query geometry.
    cards = grid.outer_cards.reshape(-1)
    valid = grid.valid.reshape(-1)[:cards.size]
    subsets = jnp.arange(32, dtype=jnp.uint32)
    frame_subsets = 1 << grid.valid.size
    words = (frame_subsets + 31) // 32
    factors = jnp.full((hsm_types.NUM_IDENTITIES, words), jnp.uint32(0xFFFFFFFF))
    # An empty bank contributes no restriction. Return before tracing a body
    # that would index a nonexistent record even when its loop has zero trips.
    if state.relation_words.shape[1] == 0:
        return factors
    word_bits = jnp.uint32(1) << jnp.arange(32, dtype=jnp.uint32)

    def include(index, accumulated):
        """Intersect one clause's allowed occurrences with earlier evidence.

        Args:
            index: Fixed retained-record position.
            accumulated: Current packed identity-occurrence factors.

        Returns:
            Factors including this observer's next active relationship.
        """
        # Owner-slot choices cannot change an observer-only occurrence factor.
        # Pack its thirty-two patterns once and reuse the word across the frame.
        record = state.relation_words[0, index]
        low, high, truth = record[:3]
        payload, owner, kind = _decode_metadata(high)
        equality = kind == _PAIR_EQUAL
        unary = kind == _OCCURRENCE
        active = (unary | equality) & (owner == state.variant_outer[0, 0])
        required, indices = _occurrence_coordinates(low, high, cards, valid, subsets)
        intersection = subsets & required
        allowed = jnp.where(
            equality, (intersection == 0) | (intersection == required),
            ((truth >> indices) & jnp.uint32(1)) != 0,
        )
        allowed |= ~active | (subsets >= frame_subsets)
        packed = mask_reductions.union(jnp.where(allowed, word_bits, 0))
        identity = jnp.where(unary, payload, jnp.uint32(0)).astype(jnp.int32)
        covered = accumulated.at[identity].set(accumulated[identity] & packed)
        covered = jnp.where(equality, accumulated & packed, covered)
        covered = _include_bundle(record, indices, subsets, frame_subsets,
                                  (kind == _COUNT_BUNDLE) & (owner == state.variant_outer[0, 0]), covered)
        # Shared clauses were certified from public event premises. Read them
        # even when this bank belongs to the event's original discarder.
        shared = kind == _SHARED_COVERAGE
        return jax.lax.cond(
            shared, lambda: _include_shared_coverage(record, state, grid, physical, covered),
            lambda: covered,
        )

    # Ordinary histories need no occurrence reconstruction until a clause exists.
    return jax.lax.cond(
        has_relations(state)[0],
        lambda: jax.lax.fori_loop(0, state.relation_words.shape[1], include, factors),
        lambda: factors,
    )


def _include_shared_coverage(record, state, grid, physical, factors):
    """Compile an original supplier clause for this query's actual hidden hands.

    Args:
        record: Four-word clause retaining original Stable Card sources.
        state: Selected observer bank and current hand registry.
        grid: Query geometry with outer-first card positions.
        physical: Exact current hands, usable only outside valid frame positions.
        factors: Previously accumulated packed identity-occurrence constraints.

    Returns:
        Factors requiring a hidden source unless a visible original source
        already supplies the identity. Stored evidence remains unchanged.
    """
    low, high = record[:2]
    identity, _, _ = _decode_metadata(high)
    cards = jnp.concatenate((grid.outer_cards, grid.owner_cards), -1).reshape(-1)
    valid = grid.valid.reshape(-1)
    present = state.hand_card_ids.reshape(-1)

    # Both valid hidden halves remain uncertain. In SELF frames the duplicate
    # owner half is invalid and cannot conceal a genuinely visible other hand.
    hidden = jnp.any((present[:, None] == cards) & valid, axis=-1)
    stable_bits = jnp.uint32(1) << (jnp.maximum(present, 0).astype(jnp.uint32) % 32)
    sources = (present >= 0) & ((jnp.where(present < 32, low, high & _SOURCE_HIGH_MASK) & stable_bits) != 0)
    supplied = jnp.any(sources & ~hidden & ((physical.reshape(-1) & (jnp.uint32(1) << identity)) != 0))
    in_frame = jnp.any((cards[:, None] == present) & sources, axis=-1) & valid
    positions = jnp.uint32(1) << jnp.arange(cards.size, dtype=jnp.uint32)
    required = mask_reductions.union(jnp.where(in_frame, positions, 0))
    subsets = jnp.arange(factors.shape[-1] * 32, dtype=jnp.uint32)
    allowed = supplied | ((subsets & required) != 0) | (subsets >= (1 << cards.size))
    bits = jnp.uint32(1) << jnp.arange(32, dtype=jnp.uint32)
    packed = mask_reductions.union(jnp.where(allowed.reshape(-1, 32), bits, 0), -1)
    return factors.at[identity].set(factors[identity] & packed)


def _include_bundle(record, indices, subsets, frame_subsets, active, accumulated):
    """Intersect a complete count bundle using one reusable occurrence word.

    Args:
        record: Original four-word record.
        indices: Source-coordinate subsets for the thirty-two observer patterns.
        subsets: Observer-slot pattern ordinals.
        frame_subsets: Number of full frame patterns, including any actor slots.
        active: Whether this record is this observer's count bundle.
        accumulated: Existing packed factors by identity.

    Returns:
        Factors conjoined with every active descriptor of this event.
    """
    # The four bounded visits share the coordinate map and never enumerate hands.
    def include(position, factors):
        """Conjoin one descriptor while treating padding as the identity factor.

        Args:
            position: Descriptor lane from zero through three.
            factors: Already accumulated identity occurrence words.

        Returns:
            Factors including this lane's quota and independent exclusions.
        """
        # Descriptor identities occupy the high five bits of each 16-bit lane.
        lane = record[2 + position // 2] >> (16 * (position % 2))
        identity, quota, excluded = (lane >> 11) & 31, (lane >> 8) & 7, lane & 31
        allowed = (jax.lax.population_count(indices) <= quota) & ((indices & excluded) == 0)
        allowed |= (identity == 31) | (subsets >= frame_subsets)
        packed = mask_reductions.union(jnp.where(allowed, jnp.uint32(1) << subsets, 0))
        identity = jnp.minimum(identity, jnp.uint32(24)).astype(jnp.int32)
        return factors.at[identity].set(factors[identity] & packed)

    return jax.lax.cond(active, lambda: jax.lax.fori_loop(0, 4, include, accumulated), lambda: accumulated)


def binary_incompatibilities(state, grid):
    """Compile the selected observer's NAND cohorts into pairwise exclusions.

    Args:
        state: Scalar query bank retaining its original observer in variant zero.
        grid: Outer-first assignment frame with H observer positions.

    Returns:
        Uint32 [H, H, 25] rows. Entry [x, y, i] gives forbidden identities for
        neighbor y when original observer card x has identity i. Actor slots
        contribute no matrix entries. Conjoin this with occurrence_factors.
    """
    # Distribution of NOT(any i AND any j) gives every cross-identity card pair;
    # a card cannot itself hold both identities, so diagonal pairs are tautologies.
    cards = grid.outer_cards.reshape(-1)
    valid = grid.valid.reshape(-1)[:cards.size]
    matrices = jnp.zeros((cards.size, cards.size, hsm_types.NUM_IDENTITIES), jnp.uint32)
    if state.relation_words.shape[1] == 0:
        return matrices
    _, owners, kinds = _decode_metadata(state.relation_words[0, :, 1])
    active = (kinds == _NAND) & (owners == state.variant_outer[0, 0])

    def include(index, accumulated):
        """Union one complete original NAND's binary implications.

        Args:
            index: Original record position.
            accumulated: Incompatibility rows from prior NAND records.

        Returns:
            Rows preserving every forbidden pair from this record as well.
        """
        return accumulated | _nand_rows(
            state.relation_words[0, index], cards, valid, active[index]
        )

    return jax.lax.cond(
        jnp.any(active),
        lambda: jax.lax.fori_loop(0, state.relation_words.shape[1], include, matrices),
        lambda: matrices,
    )


def _nand_rows(words, cards, valid, active):
    """Expand a same-cohort NAND into both orientations of each card pair.

    Args:
        words: Four-word original record, with unused trailing words for NAND.
        cards: Current observer Stable Card IDs [H].
        valid: Present observer positions [H].
        active: Whether this is an applicable NAND in the selected observer.

    Returns:
        Uint32 [H, H, 25] forbidden-neighbor identity words.
    """
    low, high = words[:2]
    payload, _, _ = _decode_metadata(high)
    first, second = _pair_identities(payload)
    bits = jnp.uint32(1) << (jnp.maximum(cards, 0).astype(jnp.uint32) % 32)
    members = (jnp.where(cards < 32, low, high & _SOURCE_HIGH_MASK) & bits) != 0
    members &= valid & (cards >= 0)
    pairs = members[:, None] & members[None, :] & ~jnp.eye(cards.size, dtype=jnp.bool_)
    identities = jnp.arange(hsm_types.NUM_IDENTITIES, dtype=jnp.uint32)
    rows = jnp.where(identities == first, jnp.uint32(1) << second, jnp.uint32(0))
    rows |= jnp.where(identities == second, jnp.uint32(1) << first, jnp.uint32(0))
    return jnp.where((active & pairs)[..., None], rows, jnp.uint32(0))
