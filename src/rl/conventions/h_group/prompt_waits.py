# Copyright (c) 2026 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Keep original outside plays beside bounded ordered Prompt attempts."""

from typing import NamedTuple

import jax
import jax.numpy as jnp

from . import hsm_types, provenance, storage

ONES = sum(1 << (5 * color) for color in range(5))
FIVES = ONES << 4


class WaitGeometry(NamedTuple):
    """Locate the shared original suppliers without choosing an interpretation.

    Attributes:
        positions: Current source positions, with zero for missing originals.
        present: Whether each original source remains in a current hand.
        source_masks: Frozen independently guaranteed source identities.
        source_proof: Original identity and permission dependencies and readers.
    """

    positions: jax.Array
    present: jax.Array
    source_masks: jax.Array
    source_proof: jax.Array


class CurrentSources(NamedTuple):
    """Hold eligible singleton witnesses in current hand order."""

    masks: jax.Array


def align_sources(waits, lookup, focus):
    """Move original certificates to current hand positions once per clue.

    Args:
        waits: Frozen proofs and original supplier labels for one group.
        lookup: One plus the current hand position of each original card.
        focus: Original focus whose own evidence cannot supply this Prompt.

    Returns:
        Independent sources aligned with current support and all original readers.
    """
    # A reveal can remove an original supplier. Its replacement has a fresh
    # stable ID and cannot inherit a witness, even in the same physical slot.
    cards, masks, proof = storage.read_sources(waits)
    index = lookup[jnp.maximum(cards, 0)]
    dependent = provenance.intersects(proof, provenance.card_bits(focus))
    valid = (cards >= 0) & (cards != focus) & (index > 0) & ~dependent
    positions = jnp.where(valid, index - 1, cards.size)

    # Each original can occupy just one current position. Preserve the whole
    # original reader set separately, even for suppliers that have departed.
    current = jnp.zeros_like(masks).at[positions].set(masks, mode="drop")
    return CurrentSources(current), provenance.union(proof, axis=0)


def _available_sources(sources, support, proof, focus, public_playable):
    """Validate current evidence and the complete lower prefix of each colour.

    Args:
        sources: Singleton witnesses in the current support order.
        support: Identities allowed by the current reader.
        proof: Current reader dependencies in the same order.
        focus: Stable ID that cannot supply its own proof.
        public_playable: Next ranks on actual public stacks.

    Returns:
        All certified predecessor identities that are still unplayed.
    """
    # Only current support and proof can change across successive readings.
    dependent = provenance.intersects(proof, provenance.card_bits(focus))
    supplied = provenance.union(jnp.where(dependent, 0, sources.masks & support), -1)
    played = played_mask(public_playable)

    # Each five-bit colour has four possible predecessor ranks. Adding one
    # clears its consecutive low ones and stops at its first missing rank.
    # The unused Five absorbs the carry before it reaches another colour.
    available = (supplied | played) & ~jnp.uint32(FIVES)
    carry = available + jnp.uint32(ONES)
    prefix = (available & ~carry) | (carry & jnp.uint32(FIVES))
    return supplied & prefix & ~played


def empty(prefix, card_count):
    """Allocate one empty supplier ledger and its original attempt words.

    Args:
        prefix: Leading game, observer and optional clue-group dimensions.
        card_count: Number of original hand positions in the public frame.

    Returns:
        Empty wait evidence with the existing route, stage and candidate bounds.
    """
    # All alternatives share the same originals; only their needed words vary.
    sources = tuple(prefix) + (card_count,)
    attempts = tuple(prefix) + (
        hsm_types.MAX_PLAY_ROUTES, hsm_types.MAX_STAGES,
        hsm_types.MAX_CANDIDATES)
    return hsm_types.PromptWaits(
        card_ids=jnp.full(sources, -1, jnp.int8),
        source_masks=jnp.zeros(sources, jnp.uint32),
        source_proof=jnp.zeros(sources + (2,), jnp.uint32),
        required_masks=jnp.zeros(attempts, jnp.uint32))


def prepare(waits, cards, lookup=None):
    """Locate immutable wait suppliers through the shared original-card lookup.

    Args:
        waits: One original clue's shared wait evidence.
        cards: Current stable card IDs, with minus one for empty positions.
        lookup: Existing stable-ID lookup, or None for a native component call.

    Returns:
        Shared source geometry without convention-dependent validity decisions.
    """
    # A replacement draw has another ID and cannot inherit the old certificate.
    if lookup is None:
        from . import record_geometry

        lookup = record_geometry.current_positions(cards)
    original = waits.card_ids
    indexed = lookup[jnp.maximum(original, 0)]
    present = (original >= 0) & (indexed > 0)
    return WaitGeometry(
        jnp.maximum(indexed - 1, 0), present, waits.source_masks,
        waits.source_proof | provenance.card_bits(original))


def completed_prefix(words):
    """Include every lower rank implied by successful plays of these identities.

    Args:
        words: Identity words describing real or hypothetical successful plays.

    Returns:
        Those identities and all lower ranks in each affected colour.
    """
    # A successful Yellow Two accounts for Yellow One without copying its chain.
    words = jnp.asarray(words, jnp.uint32)
    words |= (words & ~jnp.uint32(ONES)) >> jnp.uint32(1)
    lower_two = jnp.uint32(ONES | (ONES << 1))
    words |= (words & ~lower_two) >> jnp.uint32(2)
    return words | ((words & jnp.uint32(FIVES)) >> jnp.uint32(4))


def played_mask(public_playable):
    """Read successful public stack progress without treating exhaustion as play.

    Args:
        public_playable: The actual next playable identity in each colour.

    Returns:
        Identities already played on the public stacks.
    """
    # A finished colour has no next rank; all five of its ranks were played.
    next_ranks = jnp.asarray(public_playable, jnp.uint32)
    prefix = completed_prefix(next_ranks)
    colors = (prefix & jnp.uint32(ONES)) * jnp.uint32(31)
    finished = jnp.uint32(hsm_types.FULL_IDENTITY_MASK) & ~colors
    return (prefix & ~next_ranks) | finished


def covered_sources(masks, played):
    """Keep helpers whose lower ranks are already covered by original evidence.

    Args:
        masks: Independently eligible original helper words on the final axis.
        played: Successfully played public ranks, excluding exhausted copies.

    Returns:
        The same helper words with uncovered higher ranks removed.
    """
    # A missing Yellow One invalidates both Yellow Two and Yellow Three at once.
    # Checking each whole prefix avoids following earlier connection records.
    available = provenance.union(masks, -1) | played
    lower = completed_prefix(masks) & ~masks
    return jnp.where((lower & ~available[..., None]) == 0, masks, 0)


def allowed(geometry, support, proof, focus, public_playable):
    """Validate the shared original source ledger once before reading its lanes.

    Args:
        geometry: Prepared original source positions and frozen proof packets.
        support: Current scope identity words before this clue's local pin.
        proof: Dependencies behind those current scope identity words.
        focus: Stable ID of this clue's original focus.
        public_playable: Actual public playable identities, without future ranks.

    Returns:
        Identity word supplied by surviving independent original certificates.
    """
    # Validate before conditioning the focus so the new clue cannot prove itself.
    if geometry is None:
        return jnp.uint32(0)
    if isinstance(geometry, CurrentSources):
        return _available_sources(geometry, support, proof, focus, public_playable)
    positions = geometry.positions
    masks = geometry.source_masks
    footprint = geometry.source_proof | proof[positions]
    valid = geometry.present & ((support[positions] & masks) != 0)
    independent = ~provenance.intersects(footprint, provenance.card_bits(focus))
    valid &= independent

    # Completed ranks need no future certificate and cannot revive a spent card.
    played = played_mask(public_playable)
    covered = covered_sources(jnp.where(valid, masks, jnp.uint32(0)), played)
    return provenance.union(covered & ~played, -1)


def _outside_predecessors(words, required, available):
    """Name direct predecessors of otherwise unsafe incidental identities.

    Args:
        words: Complete candidate domain before ordered-prefix narrowing.
        required: Identity required by the original Prompt stage.
        available: Public ranks plus this interpretation's established prefix.

    Returns:
        Predecessor identities outside the required card's own colour.
    """
    # Never repair an out-of-order card in the colour this Prompt must supply.
    same_color = (completed_prefix(required) & jnp.uint32(ONES)) * jnp.uint32(31)
    incidental = words & ~(available | same_color | jnp.uint32(ONES))
    return incidental >> jnp.uint32(1)


def _safe_words(words, required, available, waits):
    """Share possible incidental replies while keeping future progress hypothetical.

    Args:
        words: Complete candidate identity word before this attempt.
        required: Original Prompt stage identity.
        available: Previously justified hypothetical playable frontier.
        waits: Independently certified outside predecessors used by this attempt.

    Returns:
        Preserved candidate words and the frontier after any necessary wait.
    """
    # An uncertain card retains both its current reply and its delayed reading.
    enabled = (waits & ~jnp.uint32(FIVES)) << jnp.uint32(1)
    safe = words & (available | required | enabled)
    certain = (safe != 0) & ((safe & (safe - jnp.uint32(1))) == 0)
    certain &= (safe & enabled) != 0
    spent = jnp.where(certain, completed_prefix(waits), jnp.uint32(0))
    return safe, (available & ~spent) | enabled


def admit(words, required, available, sources):
    """Record only outside waits backed by independently established old sources.

    Args:
        words: Complete original supplier-reader domain for this attempt.
        required: Required identity of the original Prompt stage.
        available: Public ranks and the already checked original prefix.
        sources: Independently qualified old ordinary source identities.

    Returns:
        Safe candidate words, hypothetical frontier and retained predecessor word.
    """
    # This is a fixed identity-word lookup, never a new supplier-chain search.
    waits = _outside_predecessors(words, required, available) & sources
    safe, future = _safe_words(words, required, available, waits)
    return safe, future, waits


def _wait_replies(required, recorded):
    """Expand sixteen stored predecessor bits directly into twenty-five replies."""
    # The compact ledger stores four ranks of the other four colours. First
    # space the rank fields, then insert the stage's own absent colour.
    words = recorded.astype(jnp.uint32)
    words = (words & 0xFF) | ((words & 0xFF00) << 2)
    words = (words & 0x3C0F) | ((words & 0x3C0F0) << 1)
    words <<= jnp.uint32(1)
    identity = 31 - jax.lax.clz(jnp.maximum(required, jnp.uint32(1)))
    below = (jnp.uint32(1) << ((identity // 5) * 5)) - 1
    return (words & below) | ((words & ~below) << 5)


def permissions(required, recorded, sources):
    """Resolve all retained predecessor grants before ordered replies begin."""
    # A wait in the supplier's own colour cannot repair that response.
    # A Five has no successor. Defer playability and the candidate's domain
    # until its actual attempt, after earlier attempts have narrowed aliases.
    colors = (completed_prefix(required) & jnp.uint32(ONES)) * jnp.uint32(31)
    if recorded.dtype == jnp.uint16:
        replies = _wait_replies(required, recorded)
    else:
        replies = (recorded & ~jnp.uint32(FIVES)) << jnp.uint32(1)
    replies &= ~colors
    allowed = sources << jnp.uint32(1)
    return replies & allowed, replies & ~allowed


def respond(words, required, available, granted, blocked):
    """Apply prepared permissions to this exact ordered attempt."""
    # A blocked reply is harmless once an earlier attempt made it playable.
    # Offers outside the surviving domain cannot extend a hypothetical rank.
    valid = (words & blocked & ~available) == 0
    usable = words & granted
    safe = words & (available | required | usable)
    certain = (safe & (safe - jnp.uint32(1))) == 0
    consume = certain & ((usable & ~available) != 0)

    # For a single rank, multiplying by 31 fills five consecutive bits.
    # The sole Five among them identifies the start of this rank's colour.
    # Subtracting its One fills exactly the lower ranks, excluding the reply.
    top = (safe * jnp.uint32(31)) & jnp.uint32(FIVES)
    spent = safe - (top >> jnp.uint32(4))
    future = (available & ~jnp.where(consume, spent, 0)) | usable
    return safe, future, valid & (safe != 0)


def attempt(words, required, available, recorded_mask, sources):
    """Recheck one original wait without manufacturing a narrower safe identity.

    Args:
        words: Complete candidate domain before this prefix attempt.
        required: Identity required by this original Prompt stage.
        available: Public ranks and previously justified hypothetical progress.
        recorded_mask: Outside predecessors retained for this original attempt.
        sources: Currently valid original source identities for this clue.

    Returns:
        Preserved words, hypothetical frontier and original-wait validity.
    """
    # Standalone attempts use the same grants as the shared stage readers.
    recorded = jnp.asarray(recorded_mask, jnp.uint32)
    granted, blocked = permissions(required, recorded, sources)
    return respond(words, required, available, granted, blocked)


def stage(geometry, index):
    """Read one prepared stage's attempt words and its shared valid-source word.

    Args:
        geometry: Existing route geometry, or None for an ordinary native route.
        index: Original prerequisite stage index.

    Returns:
        Per-attempt retained waits, or None, followed by eligible source words.
    """
    # Original components with no outside wait keep their existing empty input.
    if geometry is None or geometry.wait_masks is None:
        return None, jnp.uint32(0)
    attempts = geometry.wait_masks[index]
    if attempts.dtype == jnp.uint16:
        # A prepared five-player window holds four compact colour nibbles.
        # Keep the dropped suit out of both future ranks and retained waits.
        suit = geometry.words[index] >> 28
        attempts = storage.expand(suit, attempts)
    return attempts, geometry.wait_sources
