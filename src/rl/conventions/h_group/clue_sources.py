"""Retain independent original supplier certificates and their reader evidence."""

from typing import NamedTuple

import jax
import jax.numpy as jnp

from . import duplicates, provenance, support_lanes


class SourceProofs(NamedTuple):
    """Keep identity restrictions, target dependencies and visibility separate."""

    masks: jax.Array
    dependencies: jax.Array
    readers: jax.Array
    established: jax.Array


def empty(cards):
    """Allocate an empty certificate for each current card slot."""
    # No absent proof may narrow an identity or establish a useful source.
    return SourceProofs(jnp.zeros(cards, jnp.uint32),
                        jnp.zeros((cards, 2), jnp.uint32),
                        jnp.zeros((cards, 2), jnp.uint32),
                        jnp.zeros(cards, jnp.bool_))


def choose(previous, candidate, require_same=True):
    """Keep an independent proof with fewer dependencies for the same identity."""
    # Different original identity claims never become an invented intersection.
    old_size = jax.lax.population_count(previous.dependencies).sum(-1)
    new_size = jax.lax.population_count(candidate.dependencies).sum(-1)
    same = (previous.masks == candidate.masks) | ~jnp.bool_(require_same)
    better = (previous.masks == 0) | (same & (new_size < old_size))
    take = (candidate.masks != 0) & better
    return SourceProofs(jnp.where(take, candidate.masks, previous.masks),
                        jnp.where(take[..., None], candidate.dependencies, previous.dependencies),
                        jnp.where(take[..., None], candidate.readers, previous.readers),
                        jnp.where(take, candidate.established, previous.established))


def _lane(route, cards, domains, proof, visible, focus_dependency, focus_reader):
    """Certify a supplier when only one original candidate remains compatible."""
    # Candidate removal uses the original reader's domains, not a lane's own pin.
    bits = provenance.card_bits(cards)

    def stage(index, current):
        """Read one original stage while retaining the reasons others failed."""
        # A fulfilled original discharges its relation; an external copy does not.
        positions, present = support_lanes.candidate_positions(
            route, index, cards, jnp.zeros_like(cards, jnp.bool_))
        mask = route.stage_identity_masks[index]
        compatible = present & ((domains[positions] & mask) != 0)
        discharged = route.done[index] & (route.fulfilled_by[index] >= 0)
        enabled = ((route.candidate_enabled[index] >> jnp.arange(5)) & 1) != 0
        discharged &= jnp.any((route.candidate_ids[index] == route.fulfilled_by[index]) & enabled)
        unique = (route.stage_roles[index] != 0) & ~discharged & (compatible.sum() == 1)
        # A retired hypothesis cannot learn which old candidate it needed from
        # later clues. Keep an identity already resolved in its original window.
        remaining = route.candidate_enabled[index] >> route.cursor[index]
        unresolved = route.conditional[index] & route.stage_retired[index]
        unique &= ~unresolved | duplicates.singleton(remaining)
        card = positions[jnp.argmax(compatible)]
        dependency = focus_dependency | provenance.union(
            jnp.where((present & ~compatible)[:, None], proof[positions], 0), 0)
        readers = focus_reader | provenance.union(
            jnp.where((present & visible[positions])[:, None], bits[positions], 0), 0)
        established = (route.stage_roles[index] == 1) | (route.stage_roles[index] == 2)
        return SourceProofs(current.masks.at[card].set(jnp.where(unique, mask, current.masks[card])),
                            current.dependencies.at[card].set(jnp.where(unique, dependency, current.dependencies[card])),
                            current.readers.at[card].set(jnp.where(unique, readers, current.readers[card])),
                            current.established.at[card].set(jnp.where(unique, established, current.established[card])))

    return jax.lax.fori_loop(0, 4, stage, empty(cards.shape[0]))


def _prompt_stage(route, index, cards, original, original_proof, visible,
                  focus_reader, current):
    """Certify a forced Prompt before later original attempts add dependencies.

    Args:
        route: One original Play alternative and its ordered stages.
        index: Stage currently being read.
        cards: Current stable card IDs.
        original: Original unary words intersected with ordinary pair grounding.
        original_proof: Dependencies of those stored unary restrictions.
        visible: Cards visible outside both concealed hands.
        focus_reader: Permitted physical read of the original focus, if any.
        current: Sources, consumed cards, preceding evidence and playable word.

    Returns:
        The same progress record after this original stage.
    """
    # Earlier certificates are copied before the later window joins their proof.
    sources, consumed, dependency, playable = current
    positions, valid = support_lanes.candidate_positions(route, index, cards, consumed)
    mask = route.stage_identity_masks[index]
    active = (route.stage_roles[index] != 0) & ~route.done[index] & ~route.stage_retired[index]
    prompt = active & (route.stage_roles[index] == 2)
    bits = provenance.card_bits(cards)
    compatible = valid & ((original[positions] & mask) != 0)

    def attempt(position, progress):
        """Stop at the first compatible or unsafe original attempt."""
        # Later attempts cannot become dependencies of an already forced card.
        proofs, used, evidence, readers, pending, available = progress
        card = positions[position]
        trying = prompt & pending & valid[position]
        readers |= jnp.where(trying & visible[card], bits[card], 0)
        safe = original[card] & (available | mask)
        proof = evidence | original_proof[card] | bits[card]
        found = (safe & mask) != 0
        certain = trying & found & duplicates.singleton(safe) & (safe == mask)
        proofs = SourceProofs(
            proofs.masks.at[card].set(jnp.where(certain, mask, proofs.masks[card])),
            proofs.dependencies.at[card].set(jnp.where(certain, proof, proofs.dependencies[card])),
            proofs.readers.at[card].set(jnp.where(certain, readers, proofs.readers[card])),
            proofs.established.at[card].set(proofs.established[card] | certain))
        used = used.at[card].set(used[card] | certain)
        evidence = jnp.where(trying & (safe != 0) & ~found, proof, evidence)
        later = jnp.any(compatible & (jnp.arange(5) > position))
        advanced = support_lanes.advance_prefix_ranks(available, safe)
        available = jnp.where(trying & (~found | later), advanced, available)
        pending &= ~(trying & ((safe == 0) | found))
        return proofs, used, evidence, readers, pending, available

    initial = sources, consumed, dependency, focus_reader, jnp.bool_(True), playable
    sources, consumed, dependency, _, _, playable = jax.lax.fori_loop(0, 5, attempt, initial)
    window = provenance.union(jnp.where(valid[:, None], bits[positions], 0), 0)
    dependency = jnp.where(active, dependency | window, current[2])
    advanced = (playable & ~mask) | ((mask & ~jnp.uint32(support_lanes.FIVES)) << jnp.uint32(1))
    return sources, consumed, dependency, jnp.where(active, advanced, playable)


def _prompt_sources(route, cards, original, original_proof, visible,
                    focus_dependency, focus_reader, playable):
    """Read independent Prompt prefixes from original premises in stage order.

    Args:
        route: One original Play alternative.
        cards: Current stable IDs.
        original: Stored unary restrictions met with ordinary pair grounding.
        original_proof: Dependencies of the stored restrictions.
        visible: Permitted physical reader flags.
        focus_dependency: Hidden original focus membership, if needed.
        focus_reader: Permitted visible original focus membership, if needed.
        playable: Public playable identities before any original stage.

    Returns:
        Established singleton supplier certificates with their prefix evidence.
    """
    # Keep source certificates separate from domains narrowed by the whole group.
    initial = (empty(cards.shape[0]), jnp.zeros_like(cards, jnp.bool_),
               focus_dependency, playable)

    def stage(index, current):
        """Carry earlier original responses into only the next stage's proof."""
        # No later stage mutates a certificate that an earlier prefix produced.
        return _prompt_stage(route, index, cards, original, original_proof,
                              visible, focus_reader, current)

    return jax.lax.fori_loop(0, 4, stage, initial)[0]


def group_proofs(routes, saves, focus, cards, revealed, raw, support, ground,
                 proof, hidden, owned, original_proof, playable):
    """Require the same supplier identity in every compatible focus alternative."""
    # Outer-hidden cards retain unary reader rules; only the modeled owner uses
    # complete contextual support when identifying an original candidate.
    readers = jnp.where(hidden, jnp.where(owned, support, raw), ground)
    focus_here = (cards == focus) & (focus >= 0)
    focus_visible = jnp.any(focus_here & ~hidden)
    original = provenance.card_bits(focus)
    dependency = jnp.where(focus_visible, jnp.uint32(0), original)
    visible_reader = jnp.where(focus_visible, original, jnp.uint32(0))
    revealed_id = revealed[jnp.maximum(focus, 0)]
    public = jnp.left_shift(jnp.uint32(1), jnp.where(revealed_id >= 0, revealed_id, 25).astype(jnp.uint32))
    focus_domain = jnp.where(focus_here.any(), provenance.union(jnp.where(focus_here, readers, 0), 0), public)
    compatible = routes.alive & ((routes.identity_masks & focus_domain) != 0)
    results = jax.vmap(_lane, in_axes=(0,) + (None,) * 6)(
        routes, cards, readers, proof, ~hidden, dependency, visible_reader)
    prefixes = jax.vmap(_prompt_sources, in_axes=(0,) + (None,) * 7)(
        routes, cards, raw & ground, original_proof, ~hidden,
        dependency, visible_reader, playable)
    results = choose(results, prefixes, require_same=False)
    return without_save_counterexample(intersect_lanes(results, compatible), saves, focus_domain)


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
    counterexample = jnp.any(saves.alive & ((saves.identity_masks & focus_domain) != 0))
    return proofs._replace(masks=jnp.where(counterexample, 0, proofs.masks),
                           established=proofs.established & ~counterexample)


def intersect_lanes(results, compatible):
    """Require the same original-card certificate in every compatible lane."""
    # This reduction is shared by ordinary and independently observed suppliers.
    masks = results.masks[jnp.argmax(compatible)]
    unanimous = compatible.any() & jnp.all(~compatible[:, None] | (results.masks == masks[None]), 0)
    masks = jnp.where(unanimous, masks, 0)
    dependencies = provenance.union(jnp.where(compatible[:, None, None], results.dependencies, 0), 0)
    observed = provenance.union(jnp.where(compatible[:, None, None], results.readers, 0), 0)
    established = jnp.all(~compatible[:, None] | results.established, 0)
    return SourceProofs(masks, dependencies, observed, established)


def apply(support, proof, sources):
    """Apply only inhabited original identity restrictions to a working scope."""
    # Keep the proof even when another deduction already made its identity clear.
    narrowed = support & sources.masks
    change = (sources.masks != 0) & (narrowed != 0) & (narrowed != support)
    return (jnp.where(change, narrowed, support),
            proof | jnp.where(change[:, None], sources.dependencies, 0))
