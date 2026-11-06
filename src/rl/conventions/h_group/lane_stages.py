"""Carry only concealed domains through an original lane's four stages."""

from typing import NamedTuple

import jax
import jax.numpy as jnp

from . import duplicates, prompt_waits

FIVES = sum(1 << (5 * color + 4) for color in range(5))


class Geometry(NamedTuple):
    """Map physical slots into the bounded adjustable-domain workspace."""

    indices: jax.Array
    valid: jax.Array
    slots: jax.Array
    external: jax.Array


def prepare(indices, cards):
    """Build one shared inverse mapping from static scope visibility.

    Args:
        indices: Adjustable current positions [2H], padded with the card-count
            sentinel C.
        cards: Current stable card IDs [C], with -1 for empty hand slots.

    Returns:
        A concealed-workspace position map with explicit validity and fixed
        external positions.
    """

    # Give every adjustable card a local slot and leave visible cards outside
    # that workspace.
    valid = indices < cards.shape[0]
    slots = jnp.full(cards.shape, indices.shape[0], jnp.int32)
    slots = slots.at[indices].set(jnp.arange(indices.shape[0]), mode="drop")
    return Geometry(
        indices, valid, slots, (slots == indices.shape[0]) & (cards >= 0)
    )


def _read(words, positions, support, geometry):
    """Read mutable concealed words or immutable visible singleton words.

    Args:
        words: Mutable identity words at the prepared adjustable positions.
        positions: Current positions of the stage's original candidates, in
            response order.
        support: Current shared identity words [C] before this local deduction.
        geometry: Shared inverse current-position map for the concealed
            workspace.

    Returns:
        Identity words for the requested positions from the appropriate mutable
        or fixed reader.
    """

    # Hidden cards read their current lane word; visible cards keep the shared
    # fixed word.
    slots = geometry.slots[positions]
    return jnp.where(
        slots < words.shape[0],
        words[jnp.minimum(slots, words.shape[0] - 1)],
        support[positions],
    )


def _prompt(
    words, positions, valid, mask, playable, enabled, support, geometry,
    wait_masks=None, wait_sources=0,
):
    """Retain original attempts while publishing only concealed changes.

    Args:
        words: Mutable identity words at the prepared adjustable positions.
        positions: Current positions of the stage's original candidates, in
            response order.
        valid: Flags for surviving enabled original candidates in that response
            order.
        mask: Packed identity requirement of the original prerequisite stage.
        playable: Packed identities currently available for a safe response.
        enabled: Whether this stage currently requires the ordered Prompt
            attempt.
        support: Current shared identity words [C] before this local deduction.
        geometry: Shared inverse current-position map for the concealed
            workspace.
        wait_masks: Outside predecessors permitted for these original attempts.
        wait_sources: Current independently established outside identities.

    Returns:
        Restricted hidden words, advanced playable identities and prefix
        compatibility.
    """

    # Carry only attempted words while keeping the original Prompt order and
    # aliases intact.
    initial = _read(words, positions, support, geometry)
    supplier = valid & ((initial & mask) != 0)

    def visit(index, current):
        """Respect original attempts, aliases and incidental rank advances.

        Args:
            index: Original candidate-attempt index in the retained response
                window.
            current: Attempt words, pending flag, available identities and
                compatibility.

        Returns:
            Candidate words, pending flag, available identities and prefix
            compatibility.
        """

        # A safe incidental response can change the identities available to the
        # next attempt.
        candidates, pending, available, possible = current
        attempt = enabled & pending & valid[index]
        wait = jnp.uint32(0) if wait_masks is None else wait_masks[index]
        safe, future, wait_valid = prompt_waits.attempt(
            candidates[index], mask, available, wait, wait_sources)
        candidates = jnp.where(
            attempt & (positions == positions[index]), safe, candidates
        )
        possible &= ~attempt | ((safe != 0) & wait_valid)
        found = (safe & mask) != 0
        remaining = jnp.where(
            duplicates.singleton(safe), future & ~safe, future
        )
        advanced = remaining | ((safe & ~jnp.uint32(FIVES)) << jnp.uint32(1))
        later = jnp.any(supplier & (jnp.arange(positions.shape[0]) > index))
        available = jnp.where(attempt & (~found | later), advanced, available)
        return candidates, pending & ~(attempt & found), available, possible

    result = jax.lax.fori_loop(
        0,
        positions.shape[0],
        visit,
        (initial, jnp.bool_(True), playable, jnp.bool_(True)),
    )
    # Any visible restriction either retains its singleton or makes possible
    # false. A failed lane cannot donate a domain, role or certificate.
    destinations = (
        geometry.slots[positions, None] == jnp.arange(words.shape[0])[None]
    )
    restrictions = jnp.where(
        destinations, result[0][:, None], jnp.uint32(0xFFFFFFFF)
    )
    words &= jax.lax.reduce(
        restrictions, jnp.uint32(0xFFFFFFFF), jax.lax.bitwise_and, (0,)
    )
    return words, result[2], result[3]


def _discharged(route, stage, revealed, mask):
    """Recognize only an enabled original supplier's public completion.

    Args:
        route: One retained Play alternative with its original ordered response
            stages.
        stage: Original prerequisite-stage index, from zero through three.
        revealed: Public identity ledger indexed by stable card ID [50].
        mask: Packed identity requirement of the original prerequisite stage.

    Returns:
        Whether a recorded original answer or retired public match completes
        this stage.
    """

    # Only an enabled original can discharge the relationship; a replacement
    # copy cannot.
    original = route.candidate_ids[stage]
    enabled = (
        (route.candidate_enabled[stage] >> jnp.arange(original.shape[0])) & 1
    ) != 0
    discharged = route.done[stage] & (route.fulfilled_by[stage] >= 0)
    discharged &= jnp.any((original == route.fulfilled_by[stage]) & enabled)
    identity = revealed[jnp.maximum(original, 0)]
    public_word = jnp.uint32(1) << jnp.maximum(identity, 0).astype(jnp.uint32)
    original_match = (
        enabled
        & (original >= 0)
        & (identity >= 0)
        & ((public_word & mask) != 0)
    )
    return discharged | (
        route.done[stage] & route.stage_retired[stage] & jnp.any(original_match)
    )


def _stage(
    route,
    stage,
    cards,
    revealed,
    support,
    lookup,
    geometry,
    current,
    candidate_geometry=None,
):
    """Apply one original stage without carrying fixed visible domains.

    Args:
        route: One retained Play alternative with its original ordered response
            stages.
        stage: Original prerequisite-stage index, from zero through three.
        cards: Current stable card IDs [C], with -1 for empty hand slots.
        revealed: Public identity ledger indexed by stable card ID [50].
        support: Current shared identity words [C] before this local deduction.
        lookup: Optional stable-ID-to-position-plus-one table; zero means
            absent.
        geometry: Shared inverse current-position map for the concealed
            workspace.
        current: Hidden words, compatibility, certification, consumption and
            playable fields.
        candidate_geometry: Optional prepared positions and completion flags for
            this route.

    Returns:
        Updated hidden words, compatibility, certificate, consumption and
        playable fields.
    """

    # Read this original stage using mutable hidden words and the same fixed
    # visible readers.
    from . import support_lanes

    words, possible, certified, consumed, playable = current
    mask = route.stage_identity_masks[stage]
    active = route.stage_roles[stage] != 0
    positions, valid = support_lanes.candidate_positions(
        route, stage, cards, consumed, lookup, candidate_geometry
    )
    prompt = active & (route.stage_roles[stage] == 2)
    prompt &= ~route.done[stage] & ~route.stage_retired[stage]
    words, playable, prefix_possible = _prompt(
        words, positions, valid, mask, playable, prompt, support, geometry,
        *prompt_waits.stage(candidate_geometry, stage),
    )
    valid &= (_read(words, positions, support, geometry) & mask) != 0
    discharged = (
        _discharged(route, stage, revealed, mask)
        if candidate_geometry is None
        else ((candidate_geometry.flags[stage] >> jnp.uint8(6)) & 1) != 0
    )
    count = valid.sum()
    first = positions[jnp.argmax(valid)]
    certain = (count == 1) & ~route.conditional[stage]
    narrow = active & ~discharged & certain
    words &= jnp.where(
        narrow & (geometry.indices == first), mask, jnp.uint32(0xFFFFFFFF)
    )
    possible &= ~active | (prefix_possible & (discharged | (count > 0)))
    certified &= ~active | discharged | certain
    consuming = (
        active
        & (count > 0)
        & ((_read(words, first, support, geometry) & ~mask) == 0)
    )
    consumed |= (jnp.arange(cards.shape[0]) == first) & consuming
    playable = (playable & ~mask) | (
        (mask & ~jnp.uint32(FIVES)) << jnp.uint32(1)
    )
    return words, possible, certified, consumed, playable


def focus_words(
    identity,
    alive,
    focus_id,
    cards,
    revealed,
    support,
    geometry,
    original_geometry=None,
):
    """Condition the original focus directly inside the adjustable domain frame.

    Args:
        identity: This alternative's original focus identity, or -1 when unused.
        alive: Whether public evidence still permits this original alternative.
        focus_id: Original focus stable card ID, or -1 for an unused group.
        cards: Current stable card IDs [C], with -1 for empty hand slots.
        revealed: Public identity ledger indexed by stable card ID [50].
        support: Current shared identity words [C] before this local deduction.
        geometry: Shared inverse current-position map for the concealed
            workspace.
        original_geometry: Optional immutable focus, candidate and reader
            geometry for this group.

    Returns:
        Hidden focus-conditioned words and compatibility with this original
        meaning.
    """

    # Use the present focus when available and its public reveal after it leaves
    # the hand.
    from . import record_geometry

    if original_geometry is None:
        here = (cards == focus_id) & (focus_id >= 0)
        position = jnp.where(here.any(), jnp.argmax(here), -1)
        public = revealed[jnp.maximum(focus_id, 0)]
        public_word = jnp.uint32(1) << jnp.where(
            public >= 0, public, 25
        ).astype(jnp.uint32)
        domain = jnp.where(
            position >= 0, support[jnp.maximum(position, 0)], public_word
        )
    else:
        position = original_geometry.focus_position
        domain = record_geometry.focus_domain(original_geometry, support)
    bit = jnp.uint32(1) << jnp.maximum(identity, 0).astype(jnp.uint32)
    possible = alive & (identity >= 0) & ((domain & bit) != 0)
    safe = jnp.minimum(geometry.indices, cards.shape[0] - 1)
    words = jnp.where(geometry.valid, support[safe], 0)
    words &= jnp.where(
        geometry.indices == position, bit, jnp.uint32(0xFFFFFFFF)
    )
    possible &= jnp.all(~geometry.external | (support != 0))
    return words, possible


def restrict_words(
    route,
    focus_id,
    cards,
    revealed,
    support,
    playable,
    lookup,
    geometry,
    original_geometry=None,
    candidate_geometry=None,
):
    """Retain all four original stages without materializing visible lane words.

    Args:
        route: One retained Play alternative with its original ordered response
            stages.
        focus_id: Original focus stable card ID, or -1 for an unused group.
        cards: Current stable card IDs [C], with -1 for empty hand slots.
        revealed: Public identity ledger indexed by stable card ID [50].
        support: Current shared identity words [C] before this local deduction.
        playable: Packed identities currently available for a safe response.
        lookup: Optional stable-ID-to-position-plus-one table; zero means
            absent.
        geometry: Shared inverse current-position map for the concealed
            workspace.
        original_geometry: Optional immutable focus, candidate and reader
            geometry for this group.
        candidate_geometry: Optional prepared positions and completion flags for
            this route.

    Returns:
        A compact lane view after focus conditioning and all four original
        stages.
    """

    # Keep the hidden words compact until the consumer is ready to combine
    # alternatives.
    from . import support_lanes

    words, possible = focus_words(
        route.identities,
        route.alive,
        focus_id,
        cards,
        revealed,
        support,
        geometry,
        original_geometry,
    )
    initial = (
        words,
        possible,
        jnp.bool_(True),
        jnp.zeros_like(cards, jnp.bool_),
        playable,
    )

    def stage(index, current):
        """Keep all four original stages and their unchanged predecessor order.

        Args:
            index: Original prerequisite-stage index, from zero through three.
            current: Hidden words, compatibility, certification, consumption and
                playable fields.

        Returns:
            The next hidden domains, flags, consumption map and playable word.
        """

        # Advance one original stage without changing its predecessor order.
        return _stage(
            route,
            index,
            cards,
            revealed,
            support,
            lookup,
            geometry,
            current,
            candidate_geometry,
        )

    words, possible, certified, _, _ = jax.lax.fori_loop(0, 4, stage, initial)
    return support_lanes.LaneView(words, possible, certified)


def restrict(
    route,
    focus_id,
    cards,
    revealed,
    support,
    playable,
    lookup,
    geometry,
    original_geometry=None,
    candidate_geometry=None,
):
    """Return exact viable lane domains from a concealed-only stage carry.

    Args:
        route: One retained Play alternative with its original ordered response
            stages.
        focus_id: Original focus stable card ID, or -1 for an unused group.
        cards: Current stable card IDs [C], with -1 for empty hand slots.
        revealed: Public identity ledger indexed by stable card ID [50].
        support: Current shared identity words [C] before this local deduction.
        playable: Packed identities currently available for a safe response.
        lookup: Optional stable-ID-to-position-plus-one table; zero means
            absent.
        geometry: Shared inverse current-position map for the concealed
            workspace.
        original_geometry: Optional immutable focus, candidate and reader
            geometry for this group.
        candidate_geometry: Optional prepared positions and completion flags for
            this route.

    Returns:
        A full-card lane view with exact viable domains and unchanged
        compatibility flags.
    """

    # Use the compact stage carry while preserving the existing full-card result
    # interface.
    from . import support_lanes

    domains, possible = support_lanes._focus_identity(
        route.identities,
        route.alive,
        focus_id,
        cards,
        revealed,
        support,
        original_geometry,
    )
    safe = jnp.minimum(geometry.indices, cards.shape[0] - 1)
    words = jnp.where(geometry.valid, domains[safe], 0)
    possible &= jnp.all(~geometry.external | (domains != 0))
    initial = (
        words,
        possible,
        jnp.bool_(True),
        jnp.zeros_like(cards, jnp.bool_),
        playable,
    )

    def stage(index, current):
        """Keep all four original stages and their unchanged predecessor order.

        Args:
            index: Original prerequisite-stage index, from zero through three.
            current: Hidden words, compatibility, certification, consumption and
                playable fields.

        Returns:
            The next hidden domains, flags, consumption map and playable word.
        """

        # Each stage receives the current lane state from the stage immediately
        # before it.
        return _stage(
            route,
            index,
            cards,
            revealed,
            support,
            lookup,
            geometry,
            current,
            candidate_geometry,
        )

    words, possible, certified, _, _ = jax.lax.fori_loop(0, 4, stage, initial)
    domains = support.at[geometry.indices].set(words, mode="drop")
    return support_lanes.LaneView(domains, possible, certified)
