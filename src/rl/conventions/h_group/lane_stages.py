"""Carry only concealed domains through an original lane's four stages."""

from typing import NamedTuple

import jax
import jax.numpy as jnp

from . import duplicates, prompt_waits, provenance, record_geometry, workers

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


def _restrict_slots(words, slots, restricted):
    """Intersect each hidden slot with all of its original candidate words.

    Args:
        words: Hidden card domains before this stage.
        slots: Hidden slot per candidate, or a sentinel for visible cards.
        restricted: Candidate domains after Prompt and supplier restrictions.

    Returns:
        Concealed card domains after applying every matching restriction.
    """
    # The GPU can combine a few candidate masks in one elementwise operation.
    # The sentinel matches no concealed slot, so visible words remain fixed.
    indices = jnp.arange(words.shape[0])
    identity = jnp.uint32(0xFFFFFFFF)
    if workers.parallel_tiles():
        for index in range(slots.size):
            words &= jnp.where(indices == slots[index], restricted[index], identity)
        return words

    # Keep the same intersections on the CPU's candidate axis.
    changes = jnp.where(slots[:, None] == indices, restricted[:, None], identity)
    return words & jax.lax.reduce(changes, identity, jax.lax.bitwise_and, (0,))


def _project(words, slots, card_bits, initial, candidates, first, mask, narrow):
    """Publish concealed restrictions and identify the card used by the stage.

    Args:
        words: Concealed identity words before this stage.
        slots: Concealed slot per candidate, with visible positions past the end.
        card_bits: One current-position bit per candidate.
        initial: Original candidate domains read before the Prompt.
        candidates: Domains after applying the ordered safe replies.
        first: Flags selecting the earliest surviving original supplier.
        mask: Required identities for this stage.
        narrow: Whether a unique supplier must take the required identity.

    Returns:
        Updated concealed domains and the consumed position bit, or zero.
    """
    # Prompt restrictions preserve every required bit. Apply the final forced
    # narrowing to that same candidate before writing to its concealed slot.
    restricted = jnp.where(first & narrow, candidates & mask, candidates)
    words = _restrict_slots(words, slots, restricted)

    # Every alias of the first supplier has seen the same safe replies. We
    # already have its final word here. Visible cards keep their original word.
    final = jnp.where(slots < words.shape[0], restricted, initial)
    used = first & ((final & ~mask) == 0)
    return words, provenance.union(jnp.where(used, card_bits, 0), 0)


def _prompt(initial, positions, valid, mask, playable, enabled,
            wait_masks=None, wait_sources=0):
    """Keep the ordered Prompt restrictions in their original candidate slots.

    Args:
        initial: Original candidate domains read before the Prompt.
        positions: Current positions of the stage's original candidates, in
            response order.
        valid: Flags for surviving enabled original candidates in that response
            order.
        mask: Packed identity requirement of the original prerequisite stage.
        playable: Packed identities currently available for a safe response.
        enabled: Whether this stage currently requires the ordered Prompt
            attempt.
        wait_masks: Outside predecessors permitted for these original attempts.
        wait_sources: Current independently established outside identities.

    Returns:
        Candidate words, advanced playable identities, prefix compatibility,
        the supplier word and flags selecting its first original position.
    """

    # A safe attempt always preserves the required bits, even for aliases.
    # Mark suppliers once in response order before narrowing incidental ranks.
    bits = jnp.uint32(1) << jnp.arange(positions.shape[0], dtype=jnp.uint32)
    supplier = valid & ((initial & mask) != 0)
    suppliers = jnp.sum(jnp.where(supplier, bits, 0), dtype=jnp.uint32)

    # Visit through the first supplier. An attempted reply advances the stack
    # unless it is the sole supplier and no later original can need its rank.
    prefix = (suppliers & (bits - jnp.uint32(1))) == 0
    attempted = enabled & valid & prefix
    advances = attempted & (suppliers != bits)

    def visit(index, current):
        """Respect original attempts, aliases and incidental rank advances.

        Args:
            index: Original candidate-attempt index in the retained response
                window.
            current: Attempt words, available identities and compatibility.

        Returns:
            Candidate words, available identities and prefix compatibility.
        """

        # A safe incidental response can change the identities available to the
        # next attempt.
        candidates, available, possible = current
        attempt = attempted[index]
        wait = jnp.uint32(0) if wait_masks is None else wait_masks[index]
        safe, future, wait_valid = prompt_waits.attempt(
            candidates[index], mask, available, wait, wait_sources)

        def restrict_alias(position, word):
            """Keep every original occurrence of this same card in agreement."""
            # A repeated card must see the earlier reply on its next attempt.
            return jnp.where(attempt & (position == positions[index]), safe, word)

        candidates = jax.tree.map(restrict_alias, positions, candidates)
        possible &= ~attempt | wait_valid
        remaining = jnp.where(
            duplicates.singleton(safe), future & ~safe, future
        )
        advanced = remaining | ((safe & ~jnp.uint32(FIVES)) << jnp.uint32(1))
        available = jnp.where(advances[index], advanced, available)
        return candidates, available, possible

    # Trace the short GPU window with fixed offsets so each reply reads a
    # known candidate. The CPU shares one copy of the same transition.
    # Each GPU attempt updates a few individual words. Keep them separate
    # until all later aliases have read the earlier restrictions.
    if workers.parallel_tiles():
        attempts = range(positions.size)
        positions = tuple(positions[i] for i in attempts)
        result = (tuple(initial[i] for i in attempts), playable, jnp.bool_(True))
        for index in range(len(positions)):
            result = visit(index, result)
        result = (jnp.stack(result[0]), result[1], result[2])
    else:
        result = (initial, playable, jnp.bool_(True))
        result = jax.lax.fori_loop(0, positions.shape[0], visit, result)
    return (*result, suppliers, supplier & prefix)


def _discharged(route, stage, revealed, mask):
    """Read this stage's completion through the shared record classification.

    Args:
        route: One retained Play alternative with its original ordered response
            stages.
        stage: Original prerequisite-stage index, from zero through three.
        revealed: Public identity ledger indexed by stable card ID [50].
        mask: Packed identity requirement of the original prerequisite stage.

    Returns:
        Whether original completion or a proven correction releases this stage.
    """

    # Pass only this stage; a scalar reader need not revisit the other stages.
    return record_geometry.stage_discharged(
        route.candidate_ids[stage], route.candidate_enabled[stage],
        route.done[stage], route.fulfilled_by[stage], route.stage_retired[stage],
        mask, revealed)


def _prepare_windows(support, geometry, candidates):
    """Index every original candidate once before the first response.

    Args:
        support: Identity words for all current cards.
        geometry: Map from each physical position to its concealed slot.
        candidates: Prepared original windows shared by all four stages.

    Returns:
        A visible word and concealed slot in each candidate record.
    """
    # A visible word stays fixed. Concealed positions instead read the
    # current stage carry, so their low 25 bits start empty.
    slots = geometry.slots.astype(jnp.uint32)
    visible = jnp.where(slots < geometry.indices.size, 0, support)
    records = (slots << jnp.uint32(25)) | visible
    return records[candidates.positions.astype(jnp.int32)]


def _read_window(records, words):
    """Select each current concealed word without another indexed gather.

    Args:
        records: Original candidates in this stage's response order.
        words: Concealed identities after any earlier stage restrictions.

    Returns:
        Concealed slot or visible sentinel, and current candidate identities.
    """
    # Each concealed position has exactly one writer. A visible sentinel
    # matches none and therefore keeps the original physical word.
    slots = (records >> jnp.uint32(25)).astype(jnp.int32)
    domains = records & jnp.uint32((1 << 25) - 1)
    for slot in range(words.size):
        domains |= jnp.where(slots == slot, words[slot], 0)
    return slots, domains


def _stage(
    route,
    stage,
    cards,
    revealed,
    support,
    lookup,
    geometry,
    current,
    candidate_geometry=None, *, focus_id, windows=None,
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
        focus_id: Stable ID of the original clue focus.
        windows: Optional original visible words and concealed slot addresses.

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
    # Read the original membership first. All current hand positions fit in
    # one word, so only the candidates need to check earlier consumption.
    positions, valid = support_lanes.candidate_positions(
        route, stage, cards, jnp.zeros_like(cards, jnp.bool_), lookup,
        candidate_geometry, focus_id=focus_id)
    card_bits = jnp.uint32(1) << positions.astype(jnp.uint32)
    valid &= (card_bits & consumed) == 0
    if windows is None:
        slots = geometry.slots[positions]
        initial = jnp.where(
            slots < words.shape[0], words[jnp.minimum(slots, words.shape[0] - 1)],
            support[positions])
    else:
        slots, initial = _read_window(windows[stage], words)

    # Keep the first original supplier even if a second position aliases it.
    prompt = (route.stage_roles[stage] == 2) & ~route.done[stage]
    prompt &= ~route.stage_retired[stage]
    candidates, playable, prefix_possible, suppliers, first = _prompt(
        initial, positions, valid, mask, playable, prompt,
        *prompt_waits.stage(candidate_geometry, stage),
    )
    discharged = (
        _discharged(route, stage, revealed, mask)
        if candidate_geometry is None
        else ((candidate_geometry.flags[stage] >> jnp.uint8(6)) & 1) != 0
    )
    certain = duplicates.singleton(suppliers) & ~route.conditional[stage]
    words, used = _project(
        words, slots, card_bits, initial, candidates, first, mask,
        active & ~discharged & certain)
    consumed |= jnp.where(active, used, jnp.uint32(0))
    possible &= ~active | (prefix_possible & (discharged | (suppliers != 0)))
    certified &= ~active | discharged | certain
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
        jnp.uint32(0),
        playable,
    )
    windows = None
    if candidate_geometry is not None and workers.parallel_tiles():
        windows = _prepare_windows(support, geometry, candidate_geometry)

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
            focus_id=focus_id,
            windows=windows,
        )

    words, possible, certified, _, _ = jax.lax.fori_loop(
        0, 4, stage, initial, unroll=workers.parallel_tiles())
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
        jnp.uint32(0),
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
            focus_id=focus_id,
        )

    words, possible, certified, _, _ = jax.lax.fori_loop(
        0, 4, stage, initial, unroll=workers.parallel_tiles())
    domains = support.at[geometry.indices].set(words, mode="drop")
    return support_lanes.LaneView(domains, possible, certified)
