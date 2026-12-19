"""Retain independent original supplier certificates and their reader evidence."""

import jax
import jax.numpy as jnp

from . import duplicates, provenance, record_geometry, supplier_fold
from . import supplier_windows, support_rules
from .supplier_fold import SourceProofs


def empty(cards):
    """Allocate an empty certificate for each current card slot.

    Args:
        cards: Card count or the complete shape of the batched card mask.

    Returns:
        Empty identity, dependency, reader and establishment fields for each
        slot.
    """
    # No absent proof may narrow an identity or establish a useful source.
    masks = jnp.zeros(cards, jnp.uint32)
    evidence = jnp.zeros(masks.shape + (2,), jnp.uint32)
    return SourceProofs(masks, evidence, evidence, jnp.zeros(cards, jnp.bool_))


def observer_hand(sources, observers, hand):
    """Select the observer's current hand from a certificate or permission mask.

    Args:
        sources: Source fields or an eligibility mask with the same card axis.
        observers: Observer seats for the selected scopes.
        hand: Physical slots in one hand.

    Returns:
        Every field aligned to just the selected hand.
    """
    # The same address names the observer's own card in SELF and the outer
    # card when a foreign owner reads it. Every field names that exact card.
    slots = observers[..., None] * hand + jnp.arange(hand)

    def gather(value):
        """Move both words of a proof with the card they describe."""
        # An identity or established flag has no trailing pair dimension.
        index = slots if value.ndim == slots.ndim else slots[..., None]
        return jnp.take_along_axis(value, index, axis=observers.ndim)

    return jax.tree.map(gather, sources)


def choose(previous, candidate, require_same=True):
    """Keep an independent proof with fewer dependencies for the same identity.

    Args:
        previous: Earlier source packets, including their original reader
            evidence.
        candidate: New source packets considered after the earlier evidence.
        require_same: Require equal identity claims before replacing an
            existing packet.

    Returns:
        Selected complete packets, retaining earlier evidence on equal costs.
    """
    # Different original identity claims never become an invented intersection.
    old_size = jax.lax.population_count(previous.dependencies).sum(-1)
    new_size = jax.lax.population_count(candidate.dependencies).sum(-1)
    same = (previous.masks == candidate.masks) | ~jnp.bool_(require_same)
    better = (previous.masks == 0) | (same & (new_size < old_size))
    take = (candidate.masks != 0) & better
    return SourceProofs(
        jnp.where(take, candidate.masks, previous.masks),
        jnp.where(
            take[..., None], candidate.dependencies, previous.dependencies
        ),
        jnp.where(take[..., None], candidate.readers, previous.readers),
        jnp.where(take, candidate.established, previous.established),
    )


def _focus_evidence(focus, cards, hidden, proof, geometry, active_only):
    """Retain the original focus and every premise used to read its meaning.

    Args:
        focus: Original stable focus ID.
        cards: Current stable card IDs.
        hidden: Cards concealed in this reader scope.
        proof: Dependencies behind current supported identities.
        geometry: Prepared original focus geometry.
        active_only: Include transitive evidence for useful-copy exclusions.

    Returns:
        Current focus membership, hidden dependencies, and visible readers.
    """
    # A visible focus supplies a reader; a concealed focus supplies a premise.
    here = record_geometry.focus_mask(geometry, cards)
    visible = jnp.any(here & ~hidden)
    original = provenance.card_bits(focus)
    dependency = jnp.where(visible, jnp.uint32(0), original)
    if active_only:
        # Choosing a concealed meaning also reads the facts that narrowed it.
        dependency |= provenance.union(
            jnp.where((here & hidden)[:, None], proof, 0), 0
        )
    return here, dependency, jnp.where(visible, original, jnp.uint32(0))


def group_proofs(
    routes, saves, focus, cards, revealed, raw, support, ground, proof,
    hidden, owned, original_proof, playable, lookup=None, geometry=None,
    active_only=False, targets=None,
):
    """Require the same supplier identity in every compatible focus alternative.

    Args:
        routes: Original Play alternatives and their unchanged response
            progress.
        saves: Separate original Save alternatives for the same clue group.
        focus: Stable ID of the original focus, or -1 for an unused record.
        cards: Current stable card IDs [C], with -1 for empty hand slots.
        revealed: Public identity indices by stable card ID [50], or -1 if
            unknown.
        raw: Original unary identity restrictions before contextual deductions
            [C].
        support: Shared supported identity words for the current card slots
            [C].
        ground: Ordinary grounded identity words for this original scope [C].
        proof: Dependencies of the current identity words [C, 2].
        hidden: Flags for the two concealed hands in this reader scope [C].
        owned: Flags for cards held by the modeled owner [C].
        original_proof: Dependencies of the original unary restrictions [C, 2].
        playable: Public identity word for ranks currently available to play.
        lookup: Optional stable-ID lookup storing current position plus one.
        geometry: Optional prepared positions and flags for this original
            record.
        active_only: Return a separate proof pool for current useful duties.
        targets: Concealed positions when ordinary proofs are read locally.

    Returns:
        Supplier packets shared by all compatible original meanings.
    """
    # Outer-hidden cards retain unary reader rules; only the modeled owner uses
    # complete contextual support when identifying an original candidate.
    readers = jnp.where(hidden, jnp.where(owned, support, raw), ground)
    if geometry is None:
        # Component callers can supply raw routes. Prepare their complete
        # original windows once, just as the shared history does.
        if lookup is None:
            lookup = record_geometry.current_positions(cards)
        geometry = record_geometry.prepare_group(routes, focus, cards, revealed, lookup)
    focus_here, dependency, visible_reader = _focus_evidence(
        focus, cards, hidden, proof, geometry, active_only
    )
    focus_domain = record_geometry.focus_domain(geometry, readers)
    compatible = routes.alive & ((routes.identity_masks & focus_domain) != 0)
    geometry = record_geometry.with_wait_sources(
        geometry, support, proof, focus, playable)
    results = supplier_windows.collect(
        routes, geometry.routes, cards, readers, proof, hidden, dependency,
        visible_reader, raw & ground, original_proof, playable, active_only, targets)

    # Unqualified readings cannot prove anything but still have a veto.
    agreed = supplier_fold.agreed(results, compatible, routes.evidence_allowed)
    result = without_save_counterexample(agreed, saves, focus_domain)
    # A departed focus cannot impose a useful obligation on a surviving card.
    if active_only:
        result = result._replace(masks=jnp.where(focus_here.any(), result.masks, 0))
    return result


def exclude_active_copies(support, proof, sources, strong, dead, bits):
    """Apply independent duties and retained promises to useful alternatives.

    Args:
        support: Current identity words for the cards in this reader scope.
        proof: Original dependencies behind those words.
        sources: Separate certificates for active, unanimous response duties.
        strong: Cards independently required to be useful.
        dead: Publicly exhausted or already played identities.
        bits: Stable original-card membership bits.

    Returns:
        Nonempty live refinements and the source evidence behind each exclusion.
    """
    # An identity certificate alone is not a useful promise. These packets came
    # from active duties, and the source must actually have that exact identity.
    certain = duplicates.singleton(sources.masks) & (support == sources.masks)
    donors = jnp.where(certain, sources.masks & ~dead, 0)
    footprint = sources.dependencies | sources.readers | proof | bits

    # A separate strong touch can promise one useful identity beside historical
    # Trash. It reserves that useful option without identifying its physical card
    # or granting a new Play role. A retired focus without that promise cannot.
    live = support & ~dead
    mixed = strong & duplicates.singleton(live) & ((support & dead) != 0)
    donors |= jnp.where(mixed, live, 0)
    footprint = jnp.where(mixed[:, None], proof | bits, footprint)

    # A pending duty shares the useful-copy rule with independent touch promises:
    # it can refine alternatives without erasing an exact duplicate or its duty.
    return support_rules.refine_useful_alternatives(
        support, proof, donors, footprint, strong, dead, bits)


def without_save_counterexample(proofs, saves, focus_domain):
    """Require every compatible original meaning to certify the same supplier.

    Args:
        proofs: Supplier certificates agreed by compatible Play alternatives.
        saves: This same clue's original Save alternatives.
        focus_domain: Focus possibilities under this certificate's own reader.

    Returns:
        Certificates cleared when a compatible Save supplies no such promise.
    """
    # A Save is a real alternative with an empty supplier proof, not a new stage.
    counterexample = jnp.any(
        saves.alive & ((saves.identity_masks & focus_domain) != 0)
    )
    return proofs._replace(
        masks=jnp.where(counterexample, 0, proofs.masks),
        established=proofs.established & ~counterexample,
    )


def apply(support, proof, sources):
    """Apply only inhabited original identity restrictions to a working scope.

    Args:
        support: Shared supported identity words for the current card slots
            [C].
        proof: Dependencies of the current identity words [C, 2].
        sources: Independent supplier certificates admitted in this scope.

    Returns:
        Supported card words and dependencies after independent certification.
    """
    # Keep the proof even when another deduction already made its identity clear.
    narrowed = support & sources.masks
    change = (sources.masks != 0) & (narrowed != 0) & (narrowed != support)
    return (
        jnp.where(change, narrowed, support),
        proof | jnp.where(change[:, None], sources.dependencies, 0),
    )
