"""Project original local alternatives without combining independent clues."""

from typing import NamedTuple

import jax
import jax.numpy as jnp

from . import duplicates, provenance, support_rules

FIVES = sum(1 << (5 * color + 4) for color in range(5))


class LaneView(NamedTuple):
    """Keep necessary lane domains distinct from sufficient local certificates."""

    domains: jax.Array
    possible: jax.Array
    certified: jax.Array


def candidate_positions(route, stage, cards, consumed):
    """Locate surviving original candidates without admitting replacement cards."""
    # Original position, enabled membership and current occupancy all matter.
    original = route.candidate_ids[stage]
    membership = (original[:, None] == cards) & (original[:, None] >= 0)
    positions = jnp.argmax(membership, axis=-1)
    order = jnp.arange(original.shape[0])
    enabled = ((route.candidate_enabled[stage] >> order) & 1) != 0
    valid = enabled & (order >= route.cursor[stage]) & membership.any(-1)
    return positions, valid & ~consumed[positions]


def advance_prefix_ranks(playable, safe):
    """Retain the ranks that one possible safe original response can enable.

    Args:
        playable: Ranks available before this original response.
        safe: Identities that this original response can safely play.

    Returns:
        Possible next ranks without choosing a concealed card identity.
    """
    # A certain response consumes its old rank. An uncertain response retains
    # alternatives while making each possible next rank available to the reader.
    remaining = jnp.where(duplicates.singleton(safe), playable & ~safe, playable)
    return remaining | ((safe & ~jnp.uint32(FIVES)) << jnp.uint32(1))


def _prompt_prefix(domains, positions, valid, mask, playable, enabled):
    """Constrain each certainly attempted original Prompt to a safe response."""
    supplier = valid & ((domains[positions] & mask) != 0)
    # Stop at the first card that could supply the stage; later cards may defer.
    def visit(index, current):
        """Read one original attempt in its retained chronological order."""
        # An earlier-stage supplier was removed from valid before this prefix.
        words, pending, available, possible = current
        card = positions[index]
        attempt = enabled & pending & valid[index]
        safe = words[card] & (available | mask)
        words = words.at[card].set(jnp.where(attempt, safe, words[card]))
        possible &= ~attempt | (safe != 0)
        found = (safe & mask) != 0
        advanced = advance_prefix_ranks(available, safe)
        # An ambiguous first card may be a safe incidental play when a later
        # original can supply the required rank. Retain those possible advances
        # without choosing or multiplying complete interpretations.
        later = jnp.any(supplier & (jnp.arange(positions.shape[0]) > index))
        available = jnp.where(attempt & (~found | later), advanced, available)
        return words, pending & ~(attempt & found), available, possible

    result = jax.lax.fori_loop(
        0, positions.shape[0], visit, (domains, jnp.bool_(True), playable, jnp.bool_(True)))
    # Earlier safe attempts can advance another colour before the required
    # supplier. Carry that same available-rank word into the next stage.
    return result[0], result[2], result[3]


def _stage(route, stage, cards, revealed, current):
    """Meet one original supplier disjunction and retain its ordered progress.

    Args:
        route: One retained Play alternative with its original supplier stages.
        stage: Original stage index being read in chronological order.
        cards: Current stable card IDs in this observer's numerical scope.
        revealed: Public identity ledger indexed by original stable card ID.
        current: Domains, compatibility, certificate, consumed cards and playability.

    Returns:
        Those same working fields after applying this one original stage.
    """
    # Public completion still needs an original supplier certificate. A removed
    # original can supply that certificate through its actual public identity.
    domains, possible, certified, consumed, playable = current
    mask = route.stage_identity_masks[stage]
    active = route.stage_roles[stage] != 0
    positions, valid = candidate_positions(route, stage, cards, consumed)
    prompt = active & (route.stage_roles[stage] == 2)
    prompt &= ~route.done[stage] & ~route.stage_retired[stage]
    domains, playable, prefix_possible = _prompt_prefix(
        domains, positions, valid, mask, playable, prompt)
    valid &= (domains[positions] & mask) != 0
    original = route.candidate_ids[stage]
    discharged = route.done[stage] & (route.fulfilled_by[stage] >= 0)
    enabled = ((route.candidate_enabled[stage] >> jnp.arange(original.shape[0])) & 1) != 0
    discharged &= jnp.any((original == route.fulfilled_by[stage]) & enabled)
    identity = revealed[jnp.maximum(original, 0)]
    public_word = jnp.left_shift(jnp.uint32(1), jnp.maximum(identity, 0).astype(jnp.uint32))
    original_match = enabled & (original >= 0) & (identity >= 0)
    original_match &= (public_word & mask) != 0
    # Another copy can have completed the public rank first. Revealing the
    # matching original later preserves this possible meaning without treating
    # a failed play as trusted evidence or granting its draw the old membership.
    discharged |= route.done[stage] & route.stage_retired[stage] & jnp.any(original_match)
    count = valid.sum()
    first = positions[jnp.argmax(valid)]
    certain = (count == 1) & ~route.conditional[stage]
    narrow = active & ~discharged & certain
    domains = domains.at[first].set(jnp.where(narrow, domains[first] & mask, domains[first]))
    possible &= ~active | (prefix_possible & (discharged | (count > 0)))
    certified &= ~active | discharged | certain
    consumed = consumed.at[first].set(
        consumed[first] | (active & (count > 0) & ((domains[first] & ~mask) == 0)))
    playable = (playable & ~mask) | ((mask & ~jnp.uint32(FIVES)) << jnp.uint32(1))
    return domains, possible, certified, consumed, playable


def _focus_identity(identity, alive, focus_id, cards, revealed, support):
    """Condition one original focus using a current domain or public reveal.

    Args:
        identity: This alternative's original focus identity.
        alive: Whether public evidence still permits the alternative.
        focus_id: Original stable focus ID.
        cards: Current stable card IDs, with padding marked minus one.
        revealed: Publicly revealed identity ledger.
        support: Shared current-card possibilities.

    Returns:
        Focus-conditioned domains and compatibility with the original identity.
    """
    # A public removed focus can still select its original retained relationship.
    bit = jnp.left_shift(jnp.uint32(1), jnp.maximum(identity, 0).astype(jnp.uint32))
    focus = (cards == focus_id) & (focus_id >= 0)
    public = revealed[jnp.maximum(focus_id, 0)]
    public_bit = jnp.left_shift(jnp.uint32(1), jnp.where(public >= 0, public, 25).astype(jnp.uint32))
    domain = jnp.where(focus.any(), provenance.union(jnp.where(focus, support, 0), 0), public_bit)
    possible = alive & (identity >= 0) & ((domain & bit) != 0)
    domains = jnp.where(focus, support & bit, support)
    return domains, possible


def _close_domains(domains, possible, certified, cards, proof, strong,
                   hidden, capacity, dead):
    """Apply the same bounded physical and useful closure to Play and Save.

    Args:
        domains: Domains after this alternative's original restrictions.
        possible: Compatibility established by its original predicates.
        certified: Whether those predicates have a direct local certificate.
        cards: Current stable IDs.
        proof: Shared contextual dependencies.
        strong: Mandatory useful-card flags.
        hidden: Cards concealed within this numerical frame.
        capacity: Hidden physical-copy capacities.
        dead: Publicly dead identities.

    Returns:
        Necessary lane domains and nonempty compatibility flags.
    """
    # The focus interpretation shares its consequences through four fixed passes.
    bits = provenance.card_bits(cards)

    def propagate(_, current):
        """Share the same count and useful implications as the enclosing scope."""
        # Save alternatives use this closure without inventing supplier stages.
        return support_rules.advance(*current, strong, hidden, capacity, dead, bits)

    domains, _ = jax.lax.fori_loop(0, 4, propagate, (domains, proof))
    possible &= jnp.all((cards < 0) | (domains != 0))
    return LaneView(domains, possible, certified & possible)


def _play_restrictions(route, focus_id, cards, revealed, support, playable):
    """Read one Play focus and its original stages before shared closure.

    Args:
        route: One original Play alternative and its retained stage progress.
        focus_id: Original stable focus ID.
        cards: Current stable IDs, with padding marked minus one.
        revealed: Publicly revealed identity ledger.
        support: Shared current-card possibilities.
        playable: Current publicly playable identities.

    Returns:
        Provisional lane domains, compatibility and direct stage certification.
    """
    # Play first conditions its focus, then consumes its original stage order.
    domains, possible = _focus_identity(
        route.identities, route.alive, focus_id, cards, revealed, support)
    initial = domains, possible, jnp.bool_(True), jnp.zeros_like(cards, jnp.bool_), playable

    def advance_stage(index, current):
        """Respect the original predecessor order within this one lane."""
        # Separate stages never form combinations with any other clue's lanes.
        return _stage(route, index, cards, revealed, current)

    domains, possible, certified, _, _ = jax.lax.fori_loop(0, 4, advance_stage, initial)
    return LaneView(domains, possible, certified)


def _save_restrictions(save, focus_id, cards, revealed, support):
    """Condition one Save focus before the same shared domain closure.

    Args:
        save: One original stage-free Save alternative.
        focus_id: Original stable focus ID.
        cards: Current stable IDs, with padding marked minus one.
        revealed: Publicly revealed identity ledger.
        support: Shared current-card possibilities.

    Returns:
        Provisional lane domains and compatibility without supplier duties.
    """
    # Retirement removes the named duty while the original identity remains.
    domains, possible = _focus_identity(
        save.identities, save.alive, focus_id, cards, revealed, support)
    return LaneView(domains, possible, jnp.bool_(True))


# Scope propagation and both role projections read exactly these local lanes.
# Reuse their trace while each caller supplies its own original scope evidence.
@jax.jit
def group_views(routes, saves, focus_id, card_ids, revealed, support,
                dependencies, strong, hidden, capacity, dead, playable):
    """Close every Play and Save alternative through one shared loop body.

    Args:
        routes: One original group's PlayRoutes with five padded alternatives.
        saves: The same group's five padded stage-free Save alternatives.
        focus_id: Original stable focus card ID.
        card_ids: Current stable cards [C], with empty slots marked minus one.
        revealed: Public identity ledger [50].
        support: Shared semantic domains before selecting a lane [C].
        dependencies: Original contextual evidence [C, 2].
        strong: Mandatory useful-card flags [C].
        hidden: Observer/owner concealed-card flags [C].
        capacity: Remaining hidden physical copies [25].
        dead: Publicly dead identity word.
        playable: Current playable identity word.

    Returns:
        Necessary domains [10, C], compatibility [10], and certificates [10],
        with the five Play alternatives followed by the five Save alternatives.
    """
    # Play keeps its ordered supplier stages, while Save only pins its focus.
    # Their independent restrictions meet before the identical closure is traced.
    play = jax.vmap(_play_restrictions, in_axes=(0,) + (None,) * 5)(
        routes, focus_id, card_ids, revealed, support, playable)
    save = jax.vmap(_save_restrictions, in_axes=(0,) + (None,) * 4)(
        saves, focus_id, card_ids, revealed, support)

    def append(play_field, save_field):
        """Keep the original Play-then-Save order for one lane field.

        Args:
            play_field: Five Play values for this field.
            save_field: Five Save values for the same field.

        Returns:
            The ten original alternatives with all trailing axes preserved.
        """
        # Concatenating alternatives never combines independent clue groups.
        return jnp.concatenate((play_field, save_field), axis=0)

    provisional = jax.tree.map(append, play, save)
    axes = (0, 0, 0) + (None,) * 6
    return jax.vmap(_close_domains, in_axes=axes)(
        provisional.domains, provisional.possible, provisional.certified,
        card_ids, dependencies, strong, hidden, capacity, dead)
