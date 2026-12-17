"""Project original local alternatives without combining independent clues."""

from typing import NamedTuple

import jax
import jax.numpy as jnp

from . import (
    duplicates,
    lane_closure,
    lane_stages,
    prompt_waits,
    provenance,
    record_geometry,
    support_rules,
)

FIVES = sum(1 << (5 * color + 4) for color in range(5))


class LaneView(NamedTuple):
    """Keep necessary lane domains distinct from sufficient local certificates."""

    domains: jax.Array
    possible: jax.Array
    certified: jax.Array


def export_view(local, support, focus, evidence_allowed):
    """Retain possible focus meanings without publishing assumed connectors.

    Args:
        local: Closed Play-then-Save lanes after testing their assumptions.
        support: Shared identity words before this group's local deductions.
        focus: Current focus membership in the same full or compact card frame.
        evidence_allowed: Permission for each Play lane to establish evidence.

    Returns:
        Compatible focus meanings with only justified nonfocus consequences.
    """
    # First test each interpretation with its assumptions. Once that test has
    # finished, an unqualified reading keeps its focus but returns the other
    # cards to the knowledge they had before this clue was considered.
    save_count = local.possible.shape[0] - evidence_allowed.shape[0]
    allowed = jnp.concatenate((evidence_allowed, jnp.ones(save_count, jnp.bool_)))
    domains = jnp.where(
        allowed[:, None] | focus[None], local.domains, support[None]
    )
    return LaneView(domains, local.possible, local.certified & allowed)


def current_positions(cards):
    """Index current slots by stable card ID, with zero denoting absence.

    Args:
        cards: Current stable card IDs [C], with -1 for empty hand slots.

    Returns:
        A 50-entry table of current position plus one; zero denotes an absent
        original.
    """

    # Stable IDs are unique and restricted to 0..49. Padding scatters outside
    # the table and cannot overwrite the first occupied card's position.
    return record_geometry.current_positions(cards)


def candidate_positions(
    route, stage, cards, consumed, lookup=None, geometry=None, *, focus_id
):
    """Locate surviving original candidates without admitting replacement cards.

    Args:
        route: One retained Play alternative with its original ordered response
            stages.
        stage: Original prerequisite-stage index, from zero through three.
        cards: Current stable card IDs [C], with -1 for empty hand slots.
        consumed: Current-card flags for originals already used by earlier
            stages.
        lookup: Optional stable-ID-to-position-plus-one table; zero means
            absent.
        geometry: Optional prepared candidate positions and completion flags for
            this route.
        focus_id: Stable ID of the original clue focus.

    Returns:
        Current candidate positions and identity-supporting membership after
        original presence, response policy and consumption checks.
    """

    # Original position, enabled membership and current occupancy all matter.
    if geometry is not None:
        positions, valid = record_geometry.candidates(geometry, stage, consumed)
        retry = (geometry.flags[stage] & record_geometry.FOCUS_FALLBACK_FLAG) != 0
    else:
        original = route.candidate_ids[stage]
        if lookup is None:
            lookup = current_positions(cards)
        indexed = lookup[jnp.maximum(original, 0)]
        positions = jnp.maximum(indexed - 1, 0)
        order = jnp.arange(original.shape[0])
        enabled = ((route.candidate_enabled[stage] >> order) & 1) != 0
        valid = enabled & (original >= 0) & (indexed > 0) & ~consumed[positions]
        retry = record_geometry.has_enabled_focus_fallback(
            original, route.candidate_enabled[stage], route.stage_roles[stage],
            route.conditional[stage], focus_id)

    # Only a lower focus fallback keeps earlier suppliers in identity reasoning.
    # Other conditional windows still follow their original response cursor.
    cursor = jnp.where(retry, 0, route.cursor[stage])
    return positions, record_geometry.response_membership(valid, cursor)


def advance_prefix_ranks(playable, safe):
    """Retain the ranks that one possible safe original response can enable.

    Args:
        playable: Packed identities currently available for a safe response.
        safe: The attempted original card's nonempty safe identity word.

    Returns:
        The packed playable word after this original safe attempt.
    """

    # A certain response consumes its old rank. An uncertain response retains
    # alternatives while making each possible next rank available to the reader.
    remaining = jnp.where(
        duplicates.singleton(safe), playable & ~safe, playable
    )
    return remaining | ((safe & jnp.uint32(prompt_waits.NOT_FIVES)) << jnp.uint32(1))


def _prompt_prefix(domains, positions, valid, mask, playable, enabled,
                   wait_masks=None, wait_sources=0):
    """Constrain each certainly attempted original Prompt to a safe response.

    Args:
        domains: Current identity words for this one alternative [C].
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
        Restricted card domains, advanced playable identities and prefix
        compatibility.
    """

    # Visit the original attempts in order and keep every alias of one card in
    # agreement.
    supplier = valid & ((domains[positions] & mask) != 0)

    # Stop at the first card that could supply the stage; later cards may defer.
    def visit(index, current):
        """Read one original attempt in its retained chronological order.

        Args:
            index: Original candidate-attempt index in the retained response
                window.
            current: Attempt words, pending flag, available identities and
                compatibility.

        Returns:
            Attempt words, pending flag, available identities and prefix
            compatibility.
        """

        # An earlier-stage supplier was removed from valid before this prefix.
        words, pending, available, possible = current
        attempt = enabled & pending & valid[index]
        wait = jnp.uint32(0) if wait_masks is None else wait_masks[index]
        safe, future, wait_valid = prompt_waits.attempt(
            words[index], mask, available, wait, wait_sources)
        words = jnp.where(
            attempt & (positions == positions[index]), safe, words
        )
        possible &= ~attempt | ((safe != 0) & wait_valid)
        found = (safe & mask) != 0
        advanced = advance_prefix_ranks(future, safe)
        # An ambiguous first card may be a safe incidental play when a later
        # original can supply the required rank. Retain those possible advances
        # without choosing or multiplying complete interpretations.
        later = jnp.any(supplier & (jnp.arange(positions.shape[0]) > index))
        available = jnp.where(attempt & (~found | later), advanced, available)
        return words, pending & ~(attempt & found), available, possible

    result = jax.lax.fori_loop(
        0,
        positions.shape[0],
        visit,
        (domains[positions], jnp.bool_(True), playable, jnp.bool_(True)),
    )
    # Earlier safe attempts can advance another colour before the required
    # supplier. Carry that same available-rank word into the next stage.
    # Every update only narrows a word, and duplicate aliases were updated
    # together in visit. Meet those sparse writes without an indexed scatter.
    destinations = positions[:, None] == jnp.arange(domains.shape[0])[None]
    restrictions = jnp.where(
        destinations, result[0][:, None], jnp.uint32(0xFFFFFFFF)
    )
    narrowed = jax.lax.reduce(
        restrictions, jnp.uint32(0xFFFFFFFF), jax.lax.bitwise_and, (0,)
    )
    return domains & narrowed, result[2], result[3]


def _stage(route, stage, cards, revealed, current, lookup=None, geometry=None,
           *, focus_id):
    """Meet one original supplier disjunction and retain its ordered progress.

    Args:
        route: One retained Play alternative with its original ordered response
            stages.
        stage: Original prerequisite-stage index, from zero through three.
        cards: Current stable card IDs [C], with -1 for empty hand slots.
        revealed: Public identity ledger indexed by stable card ID [50].
        current: Domains, compatibility, certification, consumption and playable
            fields.
        lookup: Optional stable-ID-to-position-plus-one table; zero means
            absent.
        geometry: Optional prepared candidate positions and completion flags for
            this route.
        focus_id: Stable ID of the original clue focus.

    Returns:
        Updated domains, compatibility, certificate flag, consumed cards and
        playable word.
    """

    # Public completion normally retains the original supplier requirement.
    # A proved correction releases it without certifying an original supplier.
    domains, possible, certified, consumed, playable = current
    mask = route.stage_identity_masks[stage]
    active = route.stage_roles[stage] != 0
    positions, valid = candidate_positions(
        route, stage, cards, consumed, lookup, geometry, focus_id=focus_id
    )
    prompt = active & (route.stage_roles[stage] == 2)
    prompt &= ~route.done[stage] & ~route.stage_retired[stage]
    domains, playable, prefix_possible = _prompt_prefix(
        domains, positions, valid, mask, playable, prompt,
        *prompt_waits.stage(geometry, stage),
    )
    valid &= (domains[positions] & mask) != 0
    # Another copy can have completed the public rank first. Revealing the
    # matching original later preserves this possible meaning without treating
    # a failed play as trusted evidence or granting its draw the old membership.
    discharged = (
        record_geometry.discharged(route, revealed)[stage]
        if geometry is None
        else ((geometry.flags[stage] >> jnp.uint8(6)) & 1) != 0
    )
    count = valid.sum()
    first = positions[jnp.argmax(valid)]
    certain = (count == 1) & ~route.conditional[stage]
    narrow = active & ~discharged & certain
    selected = jnp.arange(domains.shape[0]) == first
    domains &= jnp.where(narrow & selected, mask, jnp.uint32(0xFFFFFFFF))
    possible &= ~active | (prefix_possible & (discharged | (count > 0)))
    certified &= ~active | discharged | certain
    consuming = active & (count > 0) & ((domains[first] & ~mask) == 0)
    consumed |= selected & consuming
    playable = (playable & ~mask) | (
        (mask & ~jnp.uint32(FIVES)) << jnp.uint32(1)
    )
    return domains, possible, certified, consumed, playable


def _focus_identity(
    identity, alive, focus_id, cards, revealed, support, geometry=None
):
    """Condition one original focus using a current domain or public reveal.

    Args:
        identity: This alternative's original focus identity, or -1 when unused.
        alive: Whether public evidence still permits this original alternative.
        focus_id: Original focus stable card ID, or -1 for an unused group.
        cards: Current stable card IDs [C], with -1 for empty hand slots.
        revealed: Public identity ledger indexed by stable card ID [50].
        support: Current shared identity words [C] before this local deduction.
        geometry: Optional immutable group geometry and complete original-reader
            metadata.

    Returns:
        Focus-conditioned domains and compatibility with this original focus
        identity.
    """

    # A public removed focus can still select its original retained
    # relationship.
    bit = jnp.left_shift(
        jnp.uint32(1), jnp.maximum(identity, 0).astype(jnp.uint32)
    )
    if geometry is None:
        focus = (cards == focus_id) & (focus_id >= 0)
        public = revealed[jnp.maximum(focus_id, 0)]
        public_bit = jnp.left_shift(
            jnp.uint32(1), jnp.where(public >= 0, public, 25).astype(jnp.uint32)
        )
        domain = jnp.where(
            focus.any(),
            provenance.union(jnp.where(focus, support, 0), 0),
            public_bit,
        )
    else:
        focus = record_geometry.focus_mask(geometry, cards)
        domain = record_geometry.focus_domain(geometry, support)
    possible = alive & (identity >= 0) & ((domain & bit) != 0)
    domains = jnp.where(focus, support & bit, support)
    return domains, possible


def _close_domains(
    domains, possible, certified, cards, proof, strong, hidden, capacity, dead
):
    """Apply the same bounded physical and useful closure to Play and Save.

    Args:
        domains: Current identity words for this one alternative [C].
        possible: Whether this original alternative remains compatible with its
            readers.
        certified: Whether this alternative has sufficient local supplier
            certificates.
        cards: Current stable card IDs [C], with -1 for empty hand slots.
        proof: Original reader dependency pairs [C, 2] for the supplied words.
        strong: Whether each card carries an independently mandatory useful
            promise.
        hidden: Whether each current card is concealed in this observer/owner
            scope.
        capacity: Remaining standard-deck physical copies per identity [25], at
            most three.
        dead: Packed identities made permanently unusable by public progress.

    Returns:
        A lane view after all four count/useful passes and occupied-card
        consistency checks.
    """

    # The focus interpretation shares its consequences through four fixed
    # passes.
    bits = provenance.card_bits(cards)

    def propagate(_, current):
        """Share the same count and useful implications as the enclosing scope.

        Args:
            _: Unused fixed-pass index; all four passes still execute.
            current: The prior pass's card domains and original-reader
                dependencies.

        Returns:
            The next card domains and original-reader dependencies after one
            fixed pass.
        """

        # Save alternatives use this closure without inventing supplier stages.
        return support_rules.advance(
            *current, strong, hidden, capacity, dead, bits
        )

    domains, _ = jax.lax.fori_loop(0, 4, propagate, (domains, proof))
    possible &= jnp.all((cards < 0) | (domains != 0))
    return LaneView(domains, possible, certified & possible)


def _play_restrictions(
    route,
    focus_id,
    cards,
    revealed,
    support,
    playable,
    lookup=None,
    geometry=None,
    candidate_geometry=None,
):
    """Read one Play focus and its original stages before shared closure.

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
        geometry: Optional immutable group geometry and complete original-reader
            metadata.
        candidate_geometry: Optional prepared positions and completion flags for
            this route.

    Returns:
        A lane view after focus conditioning and all four ordered stages.
    """

    # Play first conditions its focus, then consumes its original stage order.
    domains, possible = _focus_identity(
        route.identities,
        route.alive,
        focus_id,
        cards,
        revealed,
        support,
        geometry,
    )
    initial = (
        domains,
        possible,
        jnp.bool_(True),
        jnp.zeros_like(cards, jnp.bool_),
        playable,
    )

    def advance_stage(index, current):
        """Respect the original predecessor order within this one lane.

        Args:
            index: Original prerequisite-stage index, from zero through three.
            current: Domains, compatibility, certification, consumption and
                playable fields.

        Returns:
            The next domains, flags, consumption map and playable word.
        """

        # Separate stages never form combinations with any other clue's lanes.
        return _stage(
            route, index, cards, revealed, current, lookup, candidate_geometry,
            focus_id=focus_id,
        )

    domains, possible, certified, _, _ = jax.lax.fori_loop(
        0, 4, advance_stage, initial
    )
    return LaneView(domains, possible, certified)


def _save_restrictions(save, focus_id, cards, revealed, support, geometry=None):
    """Condition one Save focus before the same shared domain closure.

    Args:
        save: One retained stage-free Save alternative.
        focus_id: Original focus stable card ID, or -1 for an unused group.
        cards: Current stable card IDs [C], with -1 for empty hand slots.
        revealed: Public identity ledger indexed by stable card ID [50].
        support: Current shared identity words [C] before this local deduction.
        geometry: Optional immutable group geometry and complete original-reader
            metadata.

    Returns:
        A stage-free Save lane with its original focus condition.
    """

    # Retirement removes the named duty while the original identity remains.
    domains, possible = _focus_identity(
        save.identities,
        save.alive,
        focus_id,
        cards,
        revealed,
        support,
        geometry,
    )
    return LaneView(domains, possible, jnp.bool_(True))


# Scope propagation and both role projections read exactly these local lanes.
# Reuse their trace while each caller supplies its own original scope evidence.
@jax.jit
def group_views(routes, saves, focus_id, card_ids, revealed, support,
                dependencies, strong, hidden, capacity, dead, playable,
                lookup=None,
                closure_indices=None, geometry=None, closure_geometry=None):
    """Close every Play and Save alternative through one shared loop body.

    Args:
        routes: The original group's five retained Play alternatives.
        saves: The original group's five retained stage-free Save alternatives.
        focus_id: Original focus stable card ID, or -1 for an unused group.
        card_ids: Current stable card IDs [C], with -1 for empty hand slots.
        revealed: Public identity ledger indexed by stable card ID [50].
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
        playable: Packed identities currently available for a safe response.
        lookup: Optional stable-ID-to-position-plus-one table; zero means
            absent.
        closure_indices: Optional adjustable positions; C pads unused concealed
            slots.
        geometry: Optional immutable group geometry and complete original-reader
            metadata.
        closure_geometry: Optional shared capacities and fixed visible donors
            for this scope.

    Returns:
        Ten lane views in Play-then-Save order, with domains, compatibility and
        certificates.
    """

    # Play keeps its ordered supplier stages, while Save only pins its focus.
    # Their independent restrictions meet before the identical closure is
    # traced.
    if lookup is None and geometry is None:
        lookup = current_positions(card_ids)
    route_geometry = None if geometry is None else geometry.routes
    if closure_indices is None:
        play = jax.vmap(_play_restrictions, in_axes=(0,) + (None,) * 7 + (0,))(
            routes, focus_id, card_ids, revealed, support, playable, lookup,
            geometry, route_geometry)
    else:
        stages = lane_stages.prepare(closure_indices, card_ids)
        play = jax.vmap(
            lane_stages.restrict, in_axes=(0,) + (None,) * 8 + (0,))(
            routes, focus_id, card_ids, revealed, support, playable, lookup,
            stages, geometry, route_geometry)
    save = jax.vmap(_save_restrictions, in_axes=(0,) + (None,) * 5)(
        saves, focus_id, card_ids, revealed, support, geometry)

    def append(play_field, save_field):
        """Keep the original Play-then-Save order for one lane field.

        Args:
            play_field: One lane-view field for the five original Play
                alternatives.
            save_field: The corresponding lane-view field for the five Save
                alternatives.

        Returns:
            The field with all Play rows followed by all Save rows.
        """

        # Concatenating alternatives never combines independent clue groups.
        return jnp.concatenate((play_field, save_field), axis=0)

    provisional = jax.tree.map(append, play, save)
    if closure_indices is None:
        closure_indices = jnp.arange(card_ids.shape[0])
    if closure_geometry is None:
        closure_geometry = lane_closure.prepare(
            closure_indices, card_ids, support,
                                                strong, hidden, capacity, dead)
    result = jax.vmap(lane_closure.close, in_axes=(0, 0, 0, None, None))(
        provisional.domains, provisional.possible, provisional.certified,
        card_ids, closure_geometry)
    return export_view(
        LaneView(*result), support, (card_ids == focus_id) & (focus_id >= 0),
        routes.evidence_allowed,
    )
