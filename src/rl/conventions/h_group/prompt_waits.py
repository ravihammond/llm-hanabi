# Copyright (c) 2026 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Keep original outside plays beside bounded ordered Prompt attempts."""

from typing import NamedTuple

import jax
import jax.numpy as jnp

from . import hsm_types, provenance

ONES = sum(1 << (5 * color) for color in range(5))
FIVES = ONES << 4
# Fold constant complements before tracing, including inside Triton kernels.
NOT_FIVES = FIVES ^ 0xFFFFFFFF
NOT_ONES = ONES ^ 0xFFFFFFFF
ABOVE_TWO = (ONES | (ONES << 1)) ^ 0xFFFFFFFF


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


def pack_source(card, position, focus, dependent, masks):
    """Keep each eligible original source and its current position in one word.

    Args:
        card: Stable ID of each original outside supplier.
        position: Current position plus one, or zero for a departed card.
        focus: Stable ID of the original clue focus.
        dependent: Whether the frozen source proof already uses that focus.
        masks: Original supplier identity words.

    Returns:
        Twenty-five identity bits and a five-bit safe gather position.
    """
    # A missing card or an original proof that names the focus can never
    # become eligible in another numerical reading of this same boundary.
    valid = (card >= 0) & (position > 0) & (card != focus) & ~dependent
    packed = (masks << jnp.uint32(5)) | (position - 1).astype(jnp.uint32)
    return jnp.where(valid, packed, jnp.uint32(0))


def original_sources(geometry, source, focus):
    """Read original helper positions and masks independent of a clue focus.

    Args:
        geometry: The original helper records or their packed GPU words.
        source: Requested original supplier indices.
        focus: Two stable membership words for this original focus.

    Returns:
        Safe positions and masks ready for the current support checks.
    """
    # The general geometry carries the complete unfiltered historical proof.
    # The indexed GPU bank performed this check when locating the original.
    if isinstance(geometry, WaitGeometry):
        low = geometry.source_proof[(*source, 0)] & focus[0]
        high = geometry.source_proof[(*source, 1)] & focus[1]
        valid = geometry.present[source] & ((low | high) == 0)
        masks = jnp.where(valid, geometry.source_masks[source], 0)
        return geometry.positions[source], masks
    words = geometry[source]
    return (words & jnp.uint32(31)).astype(jnp.int32), words >> jnp.uint32(5)


def completed_prefix(words):
    """Include every lower rank implied by successful plays of these identities.

    Args:
        words: Identity words describing real or hypothetical successful plays.

    Returns:
        Those identities and all lower ranks in each affected colour.
    """
    # A successful Yellow Two accounts for Yellow One without copying its chain.
    words = jnp.asarray(words, jnp.uint32)
    words |= (words & jnp.uint32(NOT_ONES)) >> jnp.uint32(1)
    words |= (words & jnp.uint32(ABOVE_TWO)) >> jnp.uint32(2)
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


def covered_sources(masks, played, combine=provenance.union):
    """Keep helpers whose lower ranks are already covered by original evidence.

    Args:
        masks: Independently eligible original helper words on the final axis.
        played: Successfully played public ranks, excluding exhausted copies.
        combine: Identity union for the current device or register layout.

    Returns:
        The same helper words with uncovered higher ranks removed.
    """
    # A missing Yellow One invalidates both Yellow Two and Yellow Three at once.
    # Checking each whole prefix avoids following earlier connection records.
    available = combine(masks, masks.ndim - 1) | played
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
    focus_bits = provenance.card_bits(focus)
    origin = focus_bits[..., 0], focus_bits[..., 1]
    positions, masks = original_sources(geometry, (Ellipsis,), origin)
    # Current support and evidence can change between two numerical sweeps.
    valid = (support[positions] & masks) != 0
    valid &= ~provenance.intersects(proof[positions], focus_bits)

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
    enabled = (waits & jnp.uint32(NOT_FIVES)) << jnp.uint32(1)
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
    # Restore just this candidate's recorded wait. Every owner and supplier
    # uses this same operation, including a dense chronological fallback.
    if getattr(recorded_mask, "dtype", None) == jnp.uint16:
        from . import storage
        recorded_mask = storage.decode(required, recorded_mask)

    # A lost Yellow One cannot turn an ambiguous Yellow/Green Two into Green Two.
    needed = _outside_predecessors(words, required, available) & recorded_mask
    valid = (needed & ~sources) == 0
    safe, future = _safe_words(words, required, available, needed & sources)
    return safe, future, valid & (safe != 0)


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
    return geometry.wait_masks[index], geometry.wait_sources
