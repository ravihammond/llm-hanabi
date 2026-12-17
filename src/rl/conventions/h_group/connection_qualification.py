# Copyright (c) 2026 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Separate possible receiver readings from established connecting evidence."""

import jax
import jax.numpy as jnp

from . import provenance, workers


def current_finesse_masks(facts):
    """Read original Finesse duties available on the actual public stacks.

    Args:
        facts: Original named roles, public playability and response conditions.

    Returns:
        Current nondeferred Finesse identity words for each original card.
    """
    # Keep the old duty separate from identity evidence. Its caller must still
    # establish the matching source before reusing or reserving that identity.
    return jnp.where(facts.conditions, jnp.uint32(0),
                     facts.roles[:, 2] & facts.playable)


def _recipient_promises(facts, lanes):
    """Reserve recipient identities used by Prompts or reused Finesses.

    Args:
        facts: Original card protection and recipient ownership.
        lanes: Five complete routes after their existing safety checks.

    Returns:
        One reserved identity word for each route.
    """
    # Only an older recipient card can reserve an identity against a new focus.
    older = facts.gotten & (facts.cards >= 0) & (facts.owners == facts.target)
    older &= jnp.arange(facts.cards.size) != facts.focus
    member = lanes.candidates[..., None] == facts.cards
    present = (lanes.candidates >= 0) & jnp.any(member, axis=-1)
    recipient = jnp.any(member & older, axis=-1)
    owned = jnp.any(present, axis=-1) & jnp.all(~present | recipient, axis=-1)
    # A reused Finesse keeps its reservation, but an ordinary Play introduces
    # none. Every selected original must carry that same prior Finesse duty.
    named = (current_finesse_masks(facts) & lanes.masks[..., None, None]) != 0
    finesse_members = jnp.any(member & named, axis=-1)
    reused = (lanes.roles == 1) & jnp.all(~present | finesse_members, axis=-1)
    supplying = ((lanes.roles == 2) | reused) & ~lanes.conditional & owned
    return provenance.union(jnp.where(supplying, lanes.masks, 0), axis=-1)


def _retain(facts, lanes, eligible, promises, reserved, protected):
    """Honor higher routes without letting a hypothesis erase its premises.

    Args:
        facts: Original focus protection.
        lanes: Five safe routes in increasing focus identity order.
        eligible: Routes admitted to this priority pass.
        promises: Recipient identity reservations per route.
        reserved: Reservations already established by the source pass.
        protected: Source focus identities that this pass must preserve.

    Returns:
        Retained route flags and the accumulated recipient reservations.
    """
    # Established retouches keep their independent permissions. Only recognized
    # fresh routes can reserve another card's identity against a lower focus.
    bits = jnp.uint32(1) << lanes.identity.astype(jnp.uint32)
    reserve = lanes.giver_valid & ~facts.gotten[facts.focus]
    promises = jnp.where(reserve, promises, 0)

    def retain(current, values):
        """Apply one original descending-priority decision.

        Args:
            current: Identities reserved by previously retained routes.
            values: This route's focus bit, eligibility and recipient promise.

        Returns:
            Updated reservations and whether this route survives.
        """
        # A route must respect earlier reservations and preserve every source
        # identity that justifies admitting hypotheses in this pass.
        bit, valid, promise = values
        keep = valid & ((bit & current) == 0) & ((promise & protected) == 0)
        return current | jnp.where(keep, promise, 0), keep

    # Both passes retain the existing fixed five-route ordering. A rejected
    # route contributes no reservation to either its peers or the later pass.
    values = (bits[::-1], eligible[::-1], promises[::-1])
    reserved, retained = jax.lax.scan(
        retain, reserved, values, unroll=workers.parallel_tiles())
    return retained[::-1], reserved


def _supported_prefixes(lanes, sources):
    """Compare every assumed stage with each applicable actual-focus prefix.

    Args:
        lanes: Existing routes, including their temporary assumption flags.
        sources: Retained Play explanations of the observer-visible focus.

    Returns:
        Per-route proof that every newly inferred Prompt has a shared prefix.
    """
    # Identity overlap alone cannot transfer a response proof. Earlier stages
    # consume original cards, so their complete ordered windows must also agree.
    same = lanes.masks[:, None, :] == lanes.masks[None, :, :]
    same &= lanes.roles[:, None, :] == lanes.roles[None, :, :]
    same &= lanes.conditional[:, None, :] == lanes.conditional[None, :, :]
    same &= jnp.all(lanes.candidates[:, None] == lanes.candidates[None, :], axis=-1)
    if lanes.wait_masks is not None:
        # A shared response order also needs the same outside justification.
        same &= jnp.all(lanes.wait_masks[:, None] == lanes.wait_masks[None, :], -1)
    prefixes = jnp.cumsum(~same, axis=-1) == 0
    supported = jnp.all(~sources[None, :, None] | prefixes, axis=1)
    assumed = jnp.broadcast_to(lanes.assumed, lanes.roles.shape)
    return jnp.any(sources) & jnp.all(~assumed | supported, axis=-1)


def _assumptions_follow_established_plays(lanes):
    """Allow a new hidden promise only after established prerequisite Plays.

    Args:
        lanes: Original routes after ordered safety checks remove assumptions
            already supported by prior useful-copy promises.

    Returns:
        Which routes introduce no new promise beyond an unresolved earlier link.
    """
    # The receiver might see the next connecting card in this observer's hand.
    # That uncertainty cannot manufacture another useful card later in a chain
    # that first depends on an unresolved reading of an earlier clue.
    unresolved = (lanes.roles != 0) & ~jnp.asarray(lanes.independent, jnp.bool_)
    earlier = jnp.cumsum(unresolved, axis=-1) - unresolved
    return jnp.all(~jnp.asarray(lanes.assumed, jnp.bool_) | (earlier == 0), axis=-1)


def _observed(facts, lanes, saved_masks, promises):
    """Qualify an external observer's hypotheses against retained sources.

    Args:
        facts: Original observer, giver and receiver frame.
        lanes: Five existing Play routes after all ordinary safety checks.
        saved_masks: Independently admitted Save identities for this same frame.
        promises: Original recipient reservations for these existing routes.

    Returns:
        Compatible receiver routes with separately qualified evidence flags.
    """
    # The actual visible focus explains the event without becoming a direct
    # restriction on the recipient's hidden alternatives.
    visible = facts.visible[facts.focus]
    bits = jnp.uint32(1) << lanes.identity.astype(jnp.uint32)
    actual = (bits & visible) != 0
    assumed = jnp.broadcast_to(lanes.assumed, lanes.roles.shape)
    source = ~jnp.any(assumed, axis=-1) | actual
    retained, reserved = _retain(
        facts, lanes, lanes.valid & source, promises, jnp.uint32(0), jnp.uint32(0))

    # Save is an alternative explanation of the same observed focus. Its lack
    # of response duties prevents exporting a newly assumed Prompt to another
    # hypothetical focus, while the actual Play and Save themselves remain.
    supported = _supported_prefixes(lanes, retained & actual)
    supported &= (saved_masks & visible) == 0
    hypotheses = lanes.valid & ~source
    hypotheses &= supported | _assumptions_follow_established_plays(lanes)
    protected = provenance.union(jnp.where(retained, bits, 0), axis=0)
    # A receiver may see a hidden connector that this observer cannot certify.
    # Such a reading stays possible but reserves nothing against other routes.
    promises = jnp.where(supported, promises, jnp.uint32(0))
    accepted, _ = _retain(facts, lanes, hypotheses, promises, reserved, protected)
    return lanes._replace(valid=retained | accepted,
                          evidence_allowed=retained | (accepted & supported))


def qualify(facts, lanes, saved_masks):
    """Retain receiver readings while qualifying their connecting assumptions.

    Args:
        facts: Original observer, giver and receiver frame.
        lanes: Five existing Play routes after all ordinary safety checks.
        saved_masks: Independently admitted Save identities for this same frame.

    Returns:
        Compatible routes and separate permission to establish their connectors.
    """
    # Both observer paths use the same original recipient reservations; only
    # external observers need the additional observed-action qualification.
    promises = _recipient_promises(facts, lanes)

    def observed():
        """Check the existing external explanations without rebuilding routes.

        Returns:
            Possible receiver routes with evidence qualified by actual sources.
        """
        # Reuse the prepared routes and Saves without another connection pass.
        return _observed(facts, lanes, saved_masks, promises)

    def original():
        """Keep the giver and receiver's original single priority pass.

        Returns:
            Routes retained by the shared recipient-supplier priority rule.
        """
        # SELF and giver permissions use their own original information frame.
        retained, _ = _retain(
            facts, lanes, lanes.valid, promises, jnp.uint32(0), jnp.uint32(0))
        return lanes._replace(valid=retained, evidence_allowed=retained)

    # SELF and giver keep the original priority result. Their concealed focus
    # never supplies an observed identity to the external qualification branch.
    external = (facts.observer != facts.giver) & (facts.observer != facts.target)
    return jax.lax.cond(external, observed, original)
