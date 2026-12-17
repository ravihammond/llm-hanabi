"""Retain independent original supplier certificates and their reader evidence."""

from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp

from . import (
    duplicates, hsm_types, prompt_waits, provenance, record_geometry,
    support_lanes, support_rules, workers,
)


class SourceProofs(NamedTuple):
    """Keep identity restrictions, target dependencies and visibility separate.

    Attributes:
        masks: Identity words for each current card, or one sparse certificate.
        dependencies: Two-word evidence sets supporting the identity claim.
        readers: Two-word sets recording permitted visible-card reads.
        established: Whether the evidence establishes a usable supplier.
    """

    masks: jax.Array
    dependencies: jax.Array
    readers: jax.Array
    established: jax.Array


def empty(cards):
    """Allocate an empty certificate for each current card slot.

    Args:
        cards: Number of current card slots in the scope.

    Returns:
        Empty identity, dependency, reader and establishment fields for each
        slot.
    """
    # No absent proof may narrow an identity or establish a useful source.
    return SourceProofs(
        jnp.zeros(cards, jnp.uint32),
        jnp.zeros((cards, 2), jnp.uint32),
        jnp.zeros((cards, 2), jnp.uint32),
        jnp.zeros(cards, jnp.bool_),
    )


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


def withhold_unqualified(proofs, evidence_allowed):
    """Clear hypothetical supplier packets before checking shared evidence.

    Args:
        proofs: Complete supplier packets beginning with the original lane axes.
        evidence_allowed: Whether each original lane may establish evidence.

    Returns:
        Whole packets with unqualified lanes replaced by empty evidence.
    """
    # Keep the lane itself available to the caller's universal check. Its empty
    # packet prevents a possible interpretation from proving a shared supplier.
    def clear(value):
        """Apply the same original permission to one packet field.

        Args:
            value: Identity words, proof words, or establishment flags.

        Returns:
            The field with unqualified lanes cleared across all trailing axes.
        """
        # Identity and its provenance leave together, so a detached certificate
        # cannot revive a claim after the associated word has been withheld.
        shape = evidence_allowed.shape + (1,) * (
            value.ndim - evidence_allowed.ndim)
        return jnp.where(evidence_allowed.reshape(shape), value, jnp.zeros_like(value))

    return jax.tree.map(clear, proofs)


def _scatter_sources(cards, indices, sources):
    """Materialize sparse stage certificates with explicit last-stage priority.

    Args:
        cards: Number of current card slots in the scope.
        indices: One selected current-card position per stage, or -1 for no
            packet.
        sources: Aligned scalar certificate fields for the original stages.

    Returns:
        Card-sized packets copied from the last qualifying original stage.
    """
    # A gather by the latest qualifying stage makes repeated suppliers fully
    # deterministic, without duplicate-index scatter behavior.
    matched = indices[:, None] == jnp.arange(cards)[None]
    stage = jnp.max(
        jnp.where(matched, jnp.arange(indices.shape[0])[:, None], -1), 0
    )
    selected = jnp.maximum(stage, 0)
    return SourceProofs(
        jnp.where(stage >= 0, sources.masks[selected], 0),
        jnp.where((stage >= 0)[:, None], sources.dependencies[selected], 0),
        jnp.where((stage >= 0)[:, None], sources.readers[selected], 0),
        (stage >= 0) & sources.established[selected],
    )


def _lane_stage(
    index,
    route,
    cards,
    domains,
    proof,
    visible,
    focus_dependency,
    focus_reader,
    lookup,
    geometry=None,
    active_only=False,
    *,
    focus_id,
):
    """Calculate one independent original-stage certificate as a scalar packet.

    Args:
        index: Original stage index from zero through three.
        route: One original Play alternative and its ordered response stages.
        cards: Current stable card IDs [C], with -1 for empty hand slots.
        domains: Current identity words for each card in this original reader
            scope.
        proof: Dependencies of the current identity words [C, 2].
        visible: Flags for cards visible outside both concealed hands [C].
        focus_dependency: Two-word original focus evidence required by a hidden
            reader.
        focus_reader: Two-word original focus membership read through public
            visibility.
        lookup: Optional stable-ID lookup storing current position plus one.
        geometry: Optional candidate geometry for this one Play alternative.
        active_only: Require a current useful response duty.
        focus_id: Stable ID of the original clue focus.

    Returns:
        The selected card position or -1, followed by its scalar source packet.
    """
    # Read immutable stage premises before choosing the one surviving original.
    positions, present = support_lanes.candidate_positions(
        route, index, cards, jnp.zeros_like(cards, jnp.bool_), lookup, geometry,
        focus_id=focus_id,
    )
    mask = route.stage_identity_masks[index]
    compatible = present & ((domains[positions] & mask) != 0)
    discharged = (
        record_geometry.answered(route)[index]
        if geometry is None
        else ((geometry.flags[index] >> jnp.uint8(5)) & 1) != 0
    )
    unique = (
        (route.stage_roles[index] != 0) & ~discharged & (compatible.sum() == 1)
    )
    membership = route.candidate_enabled[index] & hsm_types.CANDIDATE_MEMBERSHIP_MASK
    remaining = membership >> route.cursor[index]
    unresolved = route.conditional[index] & route.stage_retired[index]
    unique &= ~unresolved | duplicates.singleton(remaining)
    if active_only:
        # Identity evidence survives retirement, but a useful obligation does
        # not. The inactive lane remains a counterexample in the reduction.
        unique &= ~route.retired & ~route.done[index] & ~route.stage_retired[index]
    card = positions[jnp.argmax(compatible)]
    dependency = focus_dependency | provenance.union(
        jnp.where((present & ~compatible)[:, None], proof[positions], 0), 0
    )
    bits = provenance.card_bits(cards)
    readers = focus_reader | provenance.union(
        jnp.where((present & visible[positions])[:, None], bits[positions], 0),
        0,
    )
    established = (route.stage_roles[index] == 1) | (
        route.stage_roles[index] == 2
    )
    return jnp.where(unique, card, -1), SourceProofs(
        mask, dependency, readers, established
    )


def _lane(
    route,
    cards,
    domains,
    proof,
    visible,
    focus_dependency,
    focus_reader,
    lookup=None,
    geometry=None,
    active_only=False,
    *,
    focus_id,
):
    """Project four independent stage certificates without full-card loop carry.

    Args:
        route: One original Play alternative and its ordered response stages.
        cards: Current stable card IDs [C], with -1 for empty hand slots.
        domains: Current identity words for each card in this original reader
            scope.
        proof: Dependencies of the current identity words [C, 2].
        visible: Flags for cards visible outside both concealed hands [C].
        focus_dependency: Two-word original focus evidence required by a hidden
            reader.
        focus_reader: Two-word original focus membership read through public
            visibility.
        lookup: Optional stable-ID lookup storing current position plus one.
        geometry: Optional candidate geometry for this one Play alternative.
        active_only: Restrict certificates to current useful response duties.
        focus_id: Stable ID of the original clue focus.

    Returns:
        Card-sized source packets with the original last-stage overwrite order.
    """
    # Stages share their input reader; only the final overwrite order couples
    # them.
    if lookup is None and geometry is None:
        lookup = support_lanes.current_positions(cards)
    stage = partial(_lane_stage, active_only=active_only, focus_id=focus_id)
    indices, sources = jax.vmap(stage, in_axes=(0,) + (None,) * 9)(
        jnp.arange(4),
        route,
        cards,
        domains,
        proof,
        visible,
        focus_dependency,
        focus_reader,
        lookup,
        geometry,
    )
    return _scatter_sources(cards.shape[0], indices, sources)


def _sparse_prompt_attempt(
    position,
    progress,
    positions,
    valid,
    mask,
    prompt,
    original,
    original_proof,
    visible,
    bits,
    compatible,
    wait_masks=None,
    wait_sources=0,
):
    """Carry only one optional certificate through the ordered attempt prefix.

    Args:
        position: Position of this attempt in the original ordered window.
        progress: Selected packet, evidence, readers, pending flag and
            available ranks.
        positions: Safe current positions of the ordered original candidates.
        valid: Original candidates eligible before this stage begins.
        mask: Identity word required by the current original stage.
        prompt: Whether this stage currently permits ordered Prompt attempts.
        original: Original unary identity words intersected with ordinary
            grounding.
        original_proof: Dependencies of the original unary restrictions [C, 2].
        visible: Flags for cards visible outside both concealed hands [C].
        bits: Two-word stable-card membership for each current position [C, 2].
        compatible: Eligible original candidates whose reader words fit the
            stage.
        wait_masks: Original outside predecessors for these Prompt attempts.
        wait_sources: Current independently established outside identities.

    Returns:
        Updated optional packet and ordered prefix state for the next attempt.
    """
    # Each original attempt either stops the prefix or passes its evidence on.
    selected, sources, evidence, readers, pending, available = progress
    card = positions[position]
    trying = prompt & pending & valid[position]
    readers |= jnp.where(trying & visible[card], bits[card], 0)
    wait = jnp.uint32(0) if wait_masks is None else wait_masks[position]
    safe, future, wait_valid = prompt_waits.attempt(
        original[card], mask, available, wait, wait_sources)
    safe = jnp.where(wait_valid, safe, jnp.uint32(0))
    proof = evidence | original_proof[card] | bits[card]
    found = (safe & mask) != 0
    certain = trying & found & duplicates.singleton(safe) & (safe == mask)
    selected = jnp.where(certain, card, selected)
    sources = SourceProofs(
        jnp.where(certain, mask, sources.masks),
        jnp.where(certain, proof, sources.dependencies),
        jnp.where(certain, readers, sources.readers),
        sources.established | certain,
    )
    evidence = jnp.where(trying & (safe != 0) & ~found, proof, evidence)
    later = jnp.any(compatible & (jnp.arange(compatible.shape[0]) > position))
    advanced = support_lanes.advance_prefix_ranks(future, safe)
    available = jnp.where(trying & (~found | later), advanced, available)
    pending &= ~(trying & ((safe == 0) | found))
    return selected, sources, evidence, readers, pending, available


def _sparse_prompt_stage(
    route, index, cards, original, original_proof, visible, focus_reader,
    current, lookup, geometry=None, *, focus_id,
):
    """Return the stage's one possible certificate plus ordered prefix state.

    Args:
        route: One original Play alternative and its ordered response stages.
        index: Original stage index from zero through three.
        cards: Current stable card IDs [C], with -1 for empty hand slots.
        original: Original unary identity words intersected with ordinary
            grounding.
        original_proof: Dependencies of the original unary restrictions [C, 2].
        visible: Flags for cards visible outside both concealed hands [C].
        focus_reader: Two-word original focus membership read through public
            visibility.
        current: Consumed cards, preceding dependencies and available playable
            ranks.
        lookup: Optional stable-ID lookup storing current position plus one.
        geometry: Optional candidate geometry for this one Play alternative.
        focus_id: Stable ID of the original clue focus.

    Returns:
        Next-stage carry and this stage's optional position/certificate pair.
    """
    # Freeze this window before attempts, then pass its evidence to the next
    # stage.
    consumed, dependency, playable = current
    positions, valid = support_lanes.candidate_positions(
        route, index, cards, consumed, lookup, geometry, focus_id=focus_id,
    )
    mask = route.stage_identity_masks[index]
    active = (
        (route.stage_roles[index] != 0)
        & ~route.done[index]
        & ~route.stage_retired[index]
    )
    prompt = active & (route.stage_roles[index] == 2)
    bits = provenance.card_bits(cards)
    compatible = valid & ((original[positions] & mask) != 0)
    zero = jnp.zeros(2, jnp.uint32)
    initial = (
        -1,
        SourceProofs(jnp.uint32(0), zero, zero, jnp.bool_(False)),
        dependency,
        focus_reader,
        jnp.bool_(True),
        playable,
    )

    def attempt(position, progress):
        """Retain the same original response order with a scalar proof packet.

        Args:
            position: Position of this attempt in the original ordered window.
            progress: Current optional certificate and its ordered prefix evidence.

        Returns:
            The next attempt's optional packet and ordered prefix state.
        """
        # Each attempt reads the same original window in its unchanged response
        # order.
        return _sparse_prompt_attempt(
            position, progress, positions, valid, mask, prompt, original,
            original_proof, visible, bits, compatible,
            *prompt_waits.stage(geometry, index),
        )

    # The window has at most five candidates. Keep their original order while
    # avoiding a separate GPU loop for each stage of each prior clue.
    selected, sources, dependency, _, _, playable = jax.lax.fori_loop(
        0, positions.shape[0], attempt, initial, unroll=workers.parallel_tiles()
    )
    consumed |= jnp.arange(cards.shape[0]) == selected
    window = provenance.union(jnp.where(valid[:, None], bits[positions], 0), 0)
    dependency = jnp.where(active, dependency | window, current[1])
    advanced = (playable & ~mask) | (
        (mask & ~jnp.uint32(support_lanes.FIVES)) << jnp.uint32(1)
    )
    carry = consumed, dependency, jnp.where(active, advanced, playable)
    return carry, (selected, sources)


def _prompt_sources(
    route, cards, original, original_proof, visible, focus_dependency,
    focus_reader, playable, lookup, geometry, compatible, *, focus_id,
):
    """Materialize certificates through the last eligible original Prompt.

    Args:
        route: One original Play alternative and its ordered response stages.
        cards: Current stable card IDs [C], with -1 for empty hand slots.
        original: Original unary identity words intersected with ordinary
            grounding.
        original_proof: Dependencies of the original unary restrictions [C, 2].
        visible: Flags for cards visible outside both concealed hands [C].
        focus_dependency: Two-word original focus evidence required by a hidden
            reader.
        focus_reader: Two-word original focus membership read through public
            visibility.
        playable: Public identity word for ranks currently available to play.
        lookup: Optional stable-ID lookup storing current position plus one.
        geometry: Optional candidate geometry for this one Play alternative.
        compatible: Whether this alternative fits the current focus reader.
        focus_id: Stable ID of the original clue focus.

    Returns:
        Card-sized Prompt certificates with their original prefix dependencies.
    """
    # A prefix can publish evidence only at an open Prompt with an original
    # attempt. Retain every earlier stage because it can change that attempt.
    prompt = (route.stage_roles == 2) & ~route.done & ~route.stage_retired
    if geometry is not None:
        prompt &= (geometry.flags & hsm_types.CANDIDATE_MEMBERSHIP_MASK) != 0
    prompt &= compatible & route.evidence_allowed
    stages = prompt.shape[0]
    stop = jnp.max(jnp.where(prompt, jnp.arange(stages) + 1, 0))
    initial = jnp.zeros_like(cards, jnp.bool_), focus_dependency, playable
    if workers.parallel_tiles():
        # Each original stage reads the preceding prefix. Keep just its
        # one possible output in a fixed slot, without a dynamic loop carry.
        prefix = initial
        rows = []
        for index in range(stages):
            prefix, (selected, packet) = _sparse_prompt_stage(
                route, index, cards, original, original_proof, visible,
                focus_reader, prefix, lookup, geometry, focus_id=focus_id)
            rows.append((jnp.where(index < stop, selected, -1), packet))
        indices, sources = jax.tree.map(lambda *values: jnp.stack(values), *rows)
        return _scatter_sources(cards.shape[0], indices, sources)

    unused = jnp.full(stages, -1, jnp.int32)

    def stage(index, current):
        """Keep supplier consumption and evidence in original predecessor order.

        Args:
            index: Original stage index from zero through three.
            current: Prefix state, selected positions and scalar certificates.

        Returns:
            The new prefix and the sparse certificates collected so far.
        """
        # The next original stage inherits only earlier consumption and prefix
        # evidence.
        prefix, indices, sources = current
        prefix, (selected, packet) = _sparse_prompt_stage(
            route, index, cards, original, original_proof, visible, focus_reader,
            prefix, lookup, geometry, focus_id=focus_id)

        # Each stage writes only its own slot. Later stages keep their original
        # priority even when they name a card selected earlier.
        store = partial(jax.lax.dynamic_update_index_in_dim, index=index, axis=0)
        indices = store(indices, selected.astype(indices.dtype))
        sources = jax.tree.map(store, sources, packet)
        return prefix, indices, sources

    _, indices, sources = jax.lax.fori_loop(
        0, stop, stage, (initial, unused, empty(stages)))
    return _scatter_sources(cards.shape[0], indices, sources)


def _focus_evidence(focus, cards, hidden, proof, geometry, active_only):
    """Retain the original focus and every premise used to read its meaning.

    Args:
        focus: Original stable focus ID.
        cards: Current stable card IDs.
        hidden: Cards concealed in this reader scope.
        proof: Dependencies behind current supported identities.
        geometry: Optional prepared original focus geometry.
        active_only: Include transitive evidence for useful-copy exclusions.

    Returns:
        Current focus membership, hidden dependencies, and visible readers.
    """
    # A visible focus supplies a reader; a concealed focus supplies a premise.
    here = ((cards == focus) & (focus >= 0) if geometry is None
            else record_geometry.focus_mask(geometry, cards))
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
    active_only=False,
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

    Returns:
        Supplier packets shared by all compatible original meanings.
    """
    # Outer-hidden cards retain unary reader rules; only the modeled owner uses
    # complete contextual support when identifying an original candidate.
    readers = jnp.where(hidden, jnp.where(owned, support, raw), ground)
    focus_here, dependency, visible_reader = _focus_evidence(
        focus, cards, hidden, proof, geometry, active_only
    )
    if geometry is None:
        revealed_id = revealed[jnp.maximum(focus, 0)]
        public = jnp.left_shift(
            jnp.uint32(1),
            jnp.where(revealed_id >= 0, revealed_id, 25).astype(jnp.uint32),
        )
        focus_domain = jnp.where(
            focus_here.any(),
            provenance.union(jnp.where(focus_here, readers, 0), 0),
            public,
        )
    else:
        focus_domain = record_geometry.focus_domain(geometry, readers)
    compatible = routes.alive & ((routes.identity_masks & focus_domain) != 0)
    if lookup is None and geometry is None:
        lookup = support_lanes.current_positions(cards)
    geometry = record_geometry.with_wait_sources(
        geometry, support, proof, focus, playable)
    route_geometry = None if geometry is None else geometry.routes
    lane = partial(_lane, active_only=active_only, focus_id=focus)
    results = jax.vmap(lane, in_axes=(0,) + (None,) * 7 + (0,))(
        routes, cards, readers, proof, ~hidden, dependency, visible_reader,
        lookup, route_geometry,
    )
    if not active_only:
        prompt = partial(_prompt_sources, focus_id=focus)
        prefixes = jax.vmap(prompt, in_axes=(0,) + (None,) * 8 + (0, 0))(
            routes, cards, raw & ground, original_proof, ~hidden, dependency,
            visible_reader, playable, lookup, route_geometry, compatible,
        )
        results = choose(results, prefixes, require_same=False)
    # Both certificate producers obey the same admission permission. Keep all
    # possible alternatives in the reduction, including their empty packets.
    results = withhold_unqualified(results, routes.evidence_allowed)
    result = without_save_counterexample(
        intersect_lanes(results, compatible), saves, focus_domain
    )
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


def intersect_lanes(results, compatible):
    """Require the same original-card certificate in every compatible lane.

    Args:
        results: Complete certificate fields for each original Play
            alternative.
        compatible: Original Play alternatives compatible with the focus
            reader.

    Returns:
        Unanimous identity packets with all required dependencies and readers.
    """
    # This reduction is shared by ordinary and independently observed suppliers.
    masks = results.masks[jnp.argmax(compatible)]
    unanimous = compatible.any() & jnp.all(
        ~compatible[:, None] | (results.masks == masks[None]), 0
    )
    masks = jnp.where(unanimous, masks, 0)
    dependencies = provenance.union(
        jnp.where(compatible[:, None, None], results.dependencies, 0), 0
    )
    observed = provenance.union(
        jnp.where(compatible[:, None, None], results.readers, 0), 0
    )
    established = jnp.all(~compatible[:, None] | results.established, 0)
    return SourceProofs(masks, dependencies, observed, established)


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
