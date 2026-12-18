# Copyright (c) 2026 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Read visible Finesses through their original response windows.

The default profile certifies sources with their physical reader footprints.
Inspection instead retains visible annotations while prerequisites wait. Neither
profile reads an observer's hidden faces or uses named roles as proof inputs.
"""

from typing import NamedTuple

import jax
import jax.numpy as jnp

from . import clue_sources, duplicates, provenance, scope_records, storage


class OriginalWindow(NamedTuple):
    """Keep original attempt geometry separate from reasons candidates failed."""

    positions: jax.Array
    membership: jax.Array
    compatible: jax.Array
    readers: jax.Array
    dependencies: jax.Array


def _windows(route, support, proof, scope):
    """Read every original response window using the observer's SELF premises.

    Args:
        route: One original focus alternative with four stages.
        support: Current SELF card support [C].
        proof: Dependencies of those shared domains [C, 2].
        scope: SELF inputs containing stable IDs and permitted visible identities.

    Returns:
        Original positions, compatible candidates and reader evidence per stage.
    """
    # A removed card or disabled original never becomes a replacement candidate.
    original = route.candidate_ids
    membership = (original[..., None] == scope.cards) & (original[..., None] >= 0)
    positions = jnp.argmax(membership, axis=-1)
    order = jnp.arange(original.shape[-1])
    enabled = ((route.candidate_enabled[..., None] >> order) & 1) != 0
    present = enabled & (order >= route.cursor[..., None]) & membership.any(-1)

    # SELF hides only the observer. Every visible attempted card contributes its
    # reader bit, even when its identity excludes it from this response window.
    domains = jnp.where(scope.hidden, support, scope.ground)[positions]
    compatible = present & ((domains & route.stage_identity_masks[..., None]) != 0)
    readers = provenance.union(jnp.where(
        (present & ~scope.hidden[positions])[..., None], scope.bits[positions], 0), 1)
    dependencies = provenance.union(jnp.where(
        (present & ~compatible)[..., None], proof[positions], 0), 1)

    return OriginalWindow(positions, membership, compatible, readers, dependencies)


def _lane_duties(route, focus, support, proof, scope):
    """Find hidden original Finesse duties that prevent a deferral argument.

    Args:
        route: One original focus alternative.
        focus: Stable focus card ID.
        support: Current SELF support [C].
        proof: Shared dependencies [C, 2].
        scope: Original SELF reader inputs.

    Returns:
        Boolean current-card flags for hidden independently blocking duties.
    """
    # An earlier conditional hidden card may defer to a later visible supplier;
    # an explicit duty or a final hidden alternative cannot use that argument.
    window = _windows(route, support, proof, scope)
    visible = window.compatible & ~scope.hidden[window.positions]
    order = jnp.arange(window.compatible.shape[-1])
    later = (order[None, :] > order[:, None]) & visible[:, None, :]
    later_visible = jnp.any(later, axis=-1)
    active = (route.stage_roles == 3) & ~route.done & ~route.stage_retired
    # A merely possible reading cannot block another original's deferral.
    active &= route.evidence_allowed
    hidden = window.compatible & scope.hidden[window.positions]
    hidden &= route.candidate_ids != focus
    duty = active[..., None] & hidden & (~route.conditional[..., None] | ~later_visible)

    return jnp.any(window.membership & duty[..., None], axis=(0, 1))


def _focus_domain(focus, support, scope, physical_reader):
    """Read a present focus without substituting a departed card's reveal.

    Args:
        focus: Original focus stable ID.
        support: Current SELF support [C].
        scope: Original SELF inputs.
        physical_reader: Whether visible focus reads use their actual identity.

    Returns:
        Focus domain and the footprint of a permitted visible focus read.
    """
    # Observation proofs require a current focus. Ordinary historical supplier
    # certificates separately support removed focuses through the reveal ledger.
    current = (scope.cards == focus) & (focus >= 0)
    visible = current & ~scope.hidden
    words = jnp.where(physical_reader & ~scope.hidden, scope.ground, support)
    domain = provenance.union(jnp.where(current, words, 0), 0)
    readers = provenance.union(jnp.where(visible[:, None], scope.bits, 0), 0)

    return domain, readers


def _finesse_orders(bank, game, observer, diagnostics):
    """Keep groups that can supply a blocker or a visible Finesse.

    Args:
        bank: Original clue records for the batch.
        game: Current game index.
        observer: Current observer seat.
        diagnostics: Whether to include waiting Finesses for inspection.

    Returns:
        Chronological orders for blockers and visible observations.
    """
    # Only a pending Finesse with evidence permission can supply either fact.
    # Keep its whole group so sibling readings and Saves retain their vetoes.
    routes = storage.read_routes(bank.play_routes)
    index = game, observer
    pending = (routes.stage_roles[index] == 3) & ~routes.done[index]
    pending &= ~routes.stage_retired[index]
    eligible = routes.alive[index] & routes.evidence_allowed[index]
    accepted = bank.accepted[index]
    count = bank.count[game]
    active = accepted & jnp.any(eligible & pending.any(-1), axis=-1)
    order = scope_records.group_order(count, active)
    if diagnostics:
        return None, order

    # An unconditional duty can block deferral, but only a conditional window
    # can establish the visible supplier reached by that deferral.
    conditional = (pending & routes.conditional[index]).any(-1)
    visible = accepted & jnp.any(eligible & conditional, axis=-1)
    return order, scope_records.group_order(count, visible)


def _blocking_duties(support, proof, bank, game, observer, scope, order):
    """Collect established hidden blockers before observing any new source.

    Args:
        support: Shared SELF support [C].
        proof: Shared dependencies [C, 2].
        bank: Original clue records for the batch.
        game: Current game index.
        observer: Current observer seat.
        scope: Original SELF premises.
        order: Chronological groups containing an eligible Finesse.

    Returns:
        Boolean current-card flags accumulated across accepted original groups.
    """
    # Independent groups can establish duties separately; no group product is
    # needed to learn that one hidden responder cannot simply defer its play.
    def add(index, duties):
        """Join one group's currently compatible hidden response duties."""
        # Duty compatibility uses shared focus support, as in the original rule.
        routes, _, focus, accepted = scope_records.group_at(bank, game, observer, index)
        domain, _ = _focus_domain(focus, support, scope, False)
        compatible = accepted & routes.alive & ((routes.identity_masks & domain) != 0)
        rows = jax.vmap(_lane_duties, in_axes=(0,) + (None,) * 4)(
            routes, focus, support, proof, scope)
        return duties | jnp.any(rows & compatible[:, None], axis=0)

    return scope_records.visit_groups(
        bank.count[game], order, add, jnp.zeros_like(scope.cards, jnp.bool_))


def _lane_observation(route, focus, support, proof, duties, scope):
    """Prove one uniquely visible supplier behind deferrable hidden originals.

    Args:
        route: One original focus alternative.
        focus: Original focus stable card ID.
        support: Shared SELF support [C].
        proof: Shared domain dependencies [C, 2].
        duties: Independent hidden duties that prevent deferral [C].
        scope: Original SELF inputs and reader footprints.

    Returns:
        SourceProofs for this alternative's first pending conditional Finesse.
    """
    # Select the original first conditional Finesse; future stages cannot borrow
    # a hidden deferral while an earlier prerequisite still awaits a response.
    window = _windows(route, support, proof, scope)
    pending = (route.stage_roles != 0) & ~route.done & ~route.stage_retired
    conditional = pending & (route.stage_roles == 3) & route.conditional
    stage = jnp.argmax(conditional)
    current = jnp.argmax(pending)
    compatible = window.compatible[stage]
    positions = window.positions[stage]
    visible = compatible & ~scope.hidden[positions]
    supplier_position = jnp.argmax(visible)
    supplier = positions[supplier_position]
    hidden = compatible & scope.hidden[positions]
    earlier = jnp.arange(compatible.shape[0]) < supplier_position
    can_defer = jnp.all(~hidden | (earlier & ~duties[positions]))
    mask = route.stage_identity_masks[stage]
    allowed = (conditional.any() & duplicates.singleton(mask) & (visible.sum() == 1)
               & (scope.cards[supplier] != focus) & can_defer
               & (~hidden.any() | (stage == current)))

    # Target dependencies and physical readers serve different later checks.
    selected = (jnp.arange(scope.cards.shape[0]) == supplier) & allowed
    dependency = window.dependencies[stage] | provenance.card_bits(focus)
    # A visible later supplier relies on the earlier hidden originals deferring.
    # Retain those original IDs so that none can prove its own duplication
    # through the conditional supplier that depends on its nonresponse.
    dependency |= provenance.union(jnp.where(
        (hidden & earlier)[:, None], scope.bits[positions], 0), 0)
    return clue_sources.SourceProofs(
        jnp.where(selected, mask, jnp.uint32(0)),
        jnp.where(selected[:, None], dependency, jnp.uint32(0)),
        jnp.where(selected[:, None], window.readers[stage], jnp.uint32(0)),
        jnp.zeros_like(selected))


def _lane_annotations(route, focus, support, proof, scope):
    """Describe visible original Finesses without granting a response.

    Args:
        route: One retained original focus interpretation and its stages.
        focus: Original stable focus ID, never a blind annotation target.
        support: Current SELF support [C].
        proof: Shared domain dependencies [C, 2].
        scope: Original SELF inputs, hiding the observer's own cards.

    Returns:
        Visible Finesse identity words [C], including waiting stages.
    """
    # The existing windows already locate every pending original. A visible
    # focus counts against uniqueness, so a lower reading cannot mark its twin.
    window = _windows(route, support, proof, scope)
    visible = window.compatible & ~scope.hidden[window.positions]
    pending = (route.stage_roles != 0) & ~route.done & ~route.stage_retired
    # A later match cannot preserve a connection whose prerequisite has vanished.
    connected = jnp.all(~pending | window.compatible.any(-1))
    eligible = pending & (route.stage_roles == 3) & connected
    eligible &= duplicates.singleton(route.stage_identity_masks)
    eligible &= visible.sum(-1) == 1
    selected = visible & eligible[:, None]

    # Only visible cards receive identities. Waiting affects readiness elsewhere,
    # not whether an original connection remains in the observer's notebook.
    targets = jnp.any(window.membership & selected[..., None], axis=1)
    targets &= scope.cards != focus
    return provenance.union(
        jnp.where(targets, route.stage_identity_masks[:, None], 0), 0)


def _group_observations(routes, saves, focus, support, proof, duties, scope,
                        *, diagnostics=False):
    """Read visible annotations or certify an agreed original supplier.

    Args:
        routes: All original Play alternatives of one clue.
        saves: Stage-free Save alternatives belonging to that same clue.
        focus: Original stable focus ID.
        support: Shared SELF card support [C].
        proof: Shared dependencies [C, 2].
        duties: Independent hidden response duties [C], or None for inspection.
        scope: Original SELF inputs.
        diagnostics: Static inspection profile without source-proof permissions.

    Returns:
        Visible annotation words, or unanimous certificates with provenance.
    """
    # Read the focus under the same observer-safe original window as suppliers.
    domain, focus_readers = _focus_domain(focus, support, scope, True)
    compatible = routes.alive & ((routes.identity_masks & domain) != 0)
    if diagnostics:
        # Inspection keeps each qualified interpretation without claiming that
        # every sibling reading promises the same supplier. No proof is exported.
        rows = jax.vmap(_lane_annotations, in_axes=(0,) + (None,) * 4)(
            routes, focus, support, proof, scope)
        masks = provenance.union(jnp.where(
            (compatible & routes.evidence_allowed)[:, None], rows, 0), 0)
        return clue_sources.empty(scope.cards.shape[0])._replace(masks=masks)

    rows = jax.vmap(_lane_observation, in_axes=(0,) + (None,) * 5)(
        routes, focus, support, proof, duties, scope)
    # Observed certificates use the same permission as ordinary suppliers;
    # an unqualified route remains a counterexample in the shared reduction.
    rows = clue_sources.withhold_unqualified(rows, routes.evidence_allowed)
    result = clue_sources.intersect_lanes(rows, compatible)

    # A compatible Save supplies no response prescription. Its empty proof is
    # a real counterexample without constructing synthetic supplier stages.
    result = clue_sources.without_save_counterexample(result, saves, domain)

    return result._replace(readers=result.readers | focus_readers)


def collect(support, proof, bank, game, observer, scope, *, diagnostics=False):
    """Collect original visible Finesses in the requested SELF profile.

    Args:
        support: Final shared SELF support [C].
        proof: Dependencies of that support [C, 2].
        bank: Original clue records for the whole batch.
        game: Current game index.
        observer: Current observer seat.
        scope: SELF premises hiding exactly this observer's current hand.
        diagnostics: Static inspection profile retaining waiting annotations.

    Returns:
        SourceProofs whose masks carry annotations in inspection mode. Otherwise
        the packet certifies sources subject to the recipient's reader barrier.
    """
    # Freeze blockers first; one newly observed source cannot justify another
    # hidden deferral during this same pass through original clue groups.
    # Inspection needs no deferral proof and skips that existing traversal.
    blockers, observations = _finesse_orders(bank, game, observer, diagnostics)
    duties = None
    if not diagnostics:
        duties = _blocking_duties(
            support, proof, bank, game, observer, scope, blockers)

    def add(index, previous):
        """Retain the latest original group's visible observation.

        Args:
            index: Current chronological original clue group.
            previous: Collected annotations or strict supplier certificates.

        Returns:
            Updated observations in the same current-card geometry.
        """
        # This preserves original group order; independent proof preference is
        # applied later when ordinary and observed source channels are combined.
        routes, saves, focus, accepted = scope_records.group_at(bank, game, observer, index)
        candidate = _group_observations(
            routes, saves, focus, support, proof, duties, scope,
            diagnostics=diagnostics)
        take = accepted & (candidate.masks != 0)
        return clue_sources.SourceProofs(
            jnp.where(take, candidate.masks, previous.masks),
            jnp.where(take[:, None], candidate.dependencies, previous.dependencies),
            jnp.where(take[:, None], candidate.readers, previous.readers),
            jnp.where(take, candidate.established, previous.established))

    return scope_records.visit_groups(
        bank.count[game], observations, add, clue_sources.empty(scope.cards.shape[0]))
