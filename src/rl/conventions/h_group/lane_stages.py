"""Carry only concealed domains through an original lane's four stages."""

from typing import NamedTuple

import jax
import jax.numpy as jnp

from . import record_geometry, stage_slots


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


def _windows(route, focus, cards, revealed, lookup):
    """Prepare an original window for callers without a shared group bank.

    Args:
        route: The original Play alternative, including all five candidates.
        focus: Stable ID of the original focus.
        cards: Stable IDs at the current physical positions.
        revealed: Public identities by original card.
        lookup: Optional precomputed current positions plus one.

    Returns:
        The same ordered response geometry prepared for a single alternative.
    """
    from . import support_lanes

    # The group compiler expects an alternative axis. Its two membership
    # reductions are unused here and disappear from the compiled program.
    if lookup is None:
        lookup = support_lanes.current_positions(cards)
    routes = jax.tree.map(lambda value: value[None], route)
    positions, flags, _, _ = record_geometry._stage_geometry(
        routes, focus, revealed, lookup, route.candidate_ids.shape[-1])
    return record_geometry.RouteGeometry(positions[0], flags[0])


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

    # A prepared group and an individual component use the same slots.
    # Every standard layout fits at most twenty physical plus ten hidden
    # addresses. Never wrap a new topology into an existing card's bit.
    if geometry.indices.size + support.size > 32:
        raise ValueError("response slot addresses must fit one membership word")
    if candidate_geometry is None:
        candidate_geometry = _windows(route, focus_id, cards, revealed, lookup)
    words, possible = focus_words(
        route.identities, route.alive, focus_id, cards, revealed, support,
        geometry, original_geometry)
    initial = (words, possible, jnp.bool_(True), jnp.uint32(0), playable)
    return stage_slots.run(route, support, geometry, candidate_geometry, initial)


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

    # Only this consumer requests the full hand. Scatter the mutable
    # domains back once and leave every visible card at its original word.
    result = restrict_words(
        route, focus_id, cards, revealed, support, playable, lookup,
        geometry, original_geometry, candidate_geometry)
    domains = support.at[geometry.indices].set(result.domains, mode="drop")
    return result._replace(domains=domains)
