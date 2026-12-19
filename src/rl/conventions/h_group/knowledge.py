# Copyright (c) 2026 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Prepare direct-clue knowledge once at each public game boundary.

The working scopes are temporary. Only compact owner-hand facts leave this
module; literal possibilities, useful permissions and named roles stay distinct.
"""

import functools
from typing import NamedTuple

import jax
import jax.numpy as jnp

from . import authority as authority_tools
from . import (
    card_rules,
    duplicates,
    hsm_types,
    literal,
    matching,
    provenance,
    workers,
    clue_sources,
    observed_sources,
    observer_scopes,
    preview_history,
    record_geometry,
    requested_owner,
    role_projection,
    scope_records,
    scope_recovery,
    scope_wave,
    storage,
)


class KnowledgeResult(NamedTuple):
    """Separate prepared card facts from operational inference failure."""

    ready: hsm_types.ReadyFacts
    unresolved: jax.Array


class BaseFacts(NamedTuple):
    """Hold original accepted unary facts before contextual deductions."""

    raw: jax.Array
    positive: jax.Array
    belief: jax.Array
    strong: jax.Array
    dependencies: jax.Array
    retained: jax.Array
    risk: jax.Array | None = None


class PreparedContext(NamedTuple):
    """Keep scope banks, original SELF stages and their fixed count evidence."""

    physical: literal.LiteralSupport
    base: BaseFacts
    inputs: scope_records.ScopeInputs
    support: jax.Array
    dependencies: jax.Array
    sources: clue_sources.SourceProofs | None
    self_support: jax.Array
    self_dependencies: jax.Array
    self_sources: clue_sources.SourceProofs
    self_count_sources: clue_sources.SourceProofs
    feasible: jax.Array
    observer_ids: jax.Array
    simplified: jax.Array
    geometry: record_geometry.GroupGeometry | None = None
    concealed: preview_history._Hand | None = None


def _add_group(base, group, cards, bits):
    """Meet one accepted focus and touch record with its original current cards.

    Args:
        base: Unary facts accumulated from earlier original clue groups.
        group: Accepted focus, touch, promise, and dependency fields for one
            group.
        cards: Stable IDs of the current cards, with -1 for absent slots.
        bits: Two-word membership bitsets for those current Stable Card IDs.

    Returns:
        Updated unary facts, useful promises, dependencies, and retention
        flags.
    """
    # Stable IDs keep a replacement card outside its predecessor's promises.
    accepted, focus, meanings, active, touched, masks, strength, evidence, beliefs = (
        group
    )
    focus_here = (cards[:, None, :] == focus[..., None]) & accepted[..., None]
    focus_here &= (focus >= 0)[..., None] & (meanings != 0)[..., None]
    permitted = jnp.where(
        focus_here, meanings[..., None], hsm_types.FULL_IDENTITY_MASK
    )
    touched_here = cards[:, None, :, None] == touched[:, None, None, :]
    touched_here &= (touched[:, None, None, :] >= 0) & accepted[
        :, :, None, None
    ]
    # Receiver beliefs survive exceptions that withhold a physical restriction.
    belief = base.belief | provenance.union(
        jnp.where(touched_here, beliefs[:, :, None, :], 0), -1)
    touched_here &= masks[:, :, None, :] != 0
    # An extra touch cannot overturn earlier knowledge or its own valid focus.
    # Admit its restriction, useful promise and proof together, or none of them.
    touched_here &= (
        masks[:, :, None, :] & (base.raw & permitted)[..., None]
    ) != 0
    touch = provenance.union(
        jnp.where(touched_here, masks[:, :, None, :], 0), -1
    )
    touch_proof = provenance.union(
        jnp.where(touched_here[..., None], evidence[:, :, None, :, :], 0), -2
    )
    permitted &= jnp.where(touch != 0, touch, hsm_types.FULL_IDENTITY_MASK)
    focus_active = jnp.where(focus_here, active[..., None], jnp.uint32(0))
    # A touch can restrict identities without declaring any identity useful.
    # Each original card has one touch slot, so its strength stays unambiguous.
    touch_strength = jnp.max(
        jnp.where(touched_here, strength[:, :, None, :], 0), axis=-1
    )
    positive_touch = jnp.where(touch_strength != 0, touch, 0)
    useful = base.positive | positive_touch | focus_active
    # A retired identity remains possible without promising a useful supplier.
    # Require every remaining focus meaning to retain that useful obligation.
    allowed = base.raw & permitted
    focus_strong = (allowed != 0) & ((allowed & ~focus_active) == 0)
    strong_touch = touch_strength == 2
    evidence = base.dependencies | touch_proof
    evidence |= jnp.where(
        ((touch != 0) | focus_here)[..., None], bits[:, None], 0
    )
    retained = base.retained | jnp.any(focus_here | (touch != 0), axis=-1)
    return BaseFacts(
        allowed, useful, belief, base.strong | strong_touch | focus_strong,
        evidence, retained,
    )


def _base_facts(state, observer_ids, geometry=None, ground=None):
    """Read original clue records in order without borrowing projected notes.

    Args:
        state: Tracker state containing current card IDs and original clue
            records.
        observer_ids: Actual observer seats for the local observer columns.
        geometry: Optional prepared original stages for the same seats.
        ground: Actual physical frames for the initial change certificate.

    Returns:
        Original unary facts for every requested observer and current card.
    """
    # Public literals are shared; each observer admits their own clue meanings.
    cards = state.hand_card_ids.reshape((state.hand_card_ids.shape[0], -1))
    batch, observers = observer_ids.shape
    games = jnp.arange(batch)[:, None]
    raw = state.literal_masks[games, jnp.maximum(cards, 0)]
    raw = jnp.where(cards >= 0, raw, jnp.uint32(0))
    raw = jnp.broadcast_to(raw[:, None], (batch, observers, cards.shape[-1]))
    zeros = jnp.zeros_like(raw)
    base = BaseFacts(
        raw, zeros,
        zeros,
        zeros != 0,
        jnp.zeros(raw.shape + (2,), jnp.uint32),
        jnp.zeros((batch, observers), jnp.bool_),
    )
    clues = state.clues
    bits = provenance.card_bits(cards)
    present_bits = provenance.union(bits, -2)
    if geometry is not None:
        from . import unary_kernel
        packed = storage.packed(clues) and cards.shape[-1] == 20
        if packed and isinstance(geometry, record_geometry.PackedGroups):
            return unary_kernel.apply(base, cards, bits, observer_ids, clues, geometry.table,
                                      geometry.focus_position, ground)

        retained = observer_scopes.live_relations(geometry, clues, observer_ids, present_bits)
        base = base._replace(retained=retained)
        if packed:
            return unary_kernel.apply(base, cards, bits, observer_ids, clues)

    # Standalone and uncompressed records keep their original per-group view.
    fields = [
        clues.accepted,
        clues.focus_card_ids,
        clues.focus_masks,
        clues.active_focus_masks,
        clues.touch_masks,
        clues.touch_strength,
        clues.touch_dependencies,
        clues.touch_belief_masks,
    ]
    rows = [jnp.moveaxis(value[games, observer_ids], 2, 0) for value in fields]
    rows.insert(4, jnp.moveaxis(clues.touched_card_ids, 1, 0))

    def add(index, current):
        """Retain one original group's independent unary consequences.

        Args:
            index: Chronological original clue-group position.
            current: Unary facts accumulated from the preceding clue groups.

        Returns:
            Unary facts with any surviving original supplier relation retained.
        """
        # A rejected clue changes the literal ledger but has no accepted row.
        result = _add_group(
            current, tuple(value[index] for value in rows), cards, bits
        )
        if geometry is not None:
            return result
        relation = _retained_relations(clues, index, present_bits, observer_ids)
        return result._replace(retained=result.retained | relation)

    count = jnp.minimum(jnp.max(clues.count), 64)
    return jax.lax.fori_loop(0, count, add, base)


def _retained_relations(bank, group, present_bits, observer_ids):
    """Keep original supplier relations even after their focus leaves the hand.

    Args:
        bank: Original accepted clue records and response stages.
        group: Current original clue index.
        present_bits: Two membership words for each game's current cards [B, 2].
        observer_ids: Actual observer seats for these working columns [B, O].

    Returns:
        Whether an accepted original relation still has a held supplier [B, O].
    """
    # Only a public answer by an enabled original member discharges its
    # relation.
    games = jnp.arange(present_bits.shape[0])[:, None]
    index = (games, observer_ids, group)
    routes = storage.unpack_routes(select_inputs(bank.play_routes, index))
    original = routes.candidate_ids
    positions = jnp.arange(original.shape[-1])
    enabled = ((routes.candidate_enabled[..., None] >> positions) & 1) != 0
    # Read the shared membership words instead of comparing every candidate
    # with every current card. Padding has no bit and draws have fresh bits.
    present = (
        provenance.intersects(
            provenance.card_bits(original),
            present_bits[:, None, None, None, None, :],
        )
        & enabled
    )
    answered = routes.fulfilled_by
    discharged = routes.done & (answered >= 0)
    discharged &= jnp.any((original == answered[..., None]) & enabled, -1)
    relation = routes.alive[..., None] & ~discharged
    relation &= routes.stage_roles != 0
    retained = jnp.any(present & relation[..., None], axis=(-3, -2, -1))
    return retained & bank.accepted[index]


def _scoped_ground(state, authority, physical_frames, observer_ids):
    """Read concealed possibilities and visible identities in their own scopes.

    Args:
        state: Tracker state containing current card IDs and original clue
            records.
        authority: Matching physical authority for the same games and boundary.
        physical_frames: Already solved concealed owner/observer hand pairs.
        observer_ids: Actual observer seats for the local observer columns.

    Returns:
        Grounded identity words with separate observer and owner scopes.
    """
    # Both concealed hand halves were solved together, even for one observer.
    batch, players, hand = state.hand_card_ids.shape
    physical = authority_tools.pack_identities(authority.player_hands)
    seats = jnp.arange(players)[None, None, None, :, None]
    observer = observer_ids[:, :, None, None, None]
    owner = jnp.arange(players)[None, None, :, None, None]
    shape = (batch, observer_ids.shape[1], players, players, hand)
    ground = jnp.broadcast_to(physical[:, None, None], shape)
    ground = jnp.where(
        seats == observer, physical_frames.observer_masks[..., None, :], ground
    )
    ground = jnp.where(
        seats == owner, physical_frames.grounded_masks[..., None, :], ground
    )
    return ground.reshape(shape[:3] + (players * hand,))


def map_scopes(
    operation, support, proof, inputs, bank, games, observers, geometry=None
):
    """Run homogeneous scope operations while gathering only their own records.

    Args:
        operation: Existing scalar scope calculation to apply to each queued
            owner.
        support: Current convention-supported identity words for each scope
            card.
        proof: Original-card dependencies behind the current support words.
        inputs: Immutable card, literal, ownership, and capacity premises.
        bank: Immutable original clue records for the current games.
        games: Game indices aligned with the queued scopes.
        observers: Actual observer seats aligned with the queued scopes.
        geometry: Optional prepared original-card positions and route metadata.

    Returns:
        Operation results restored to the original scope axes.
    """
    # Bank fields remain shared; only the small numerical scope enters a tile.
    prefix = support.shape[:-1]
    if (operation in (scope_records.advance, scope_records.advance_counted)
            and scope_wave.enabled(bank, geometry)):
        return scope_wave.advance(
            support, proof, inputs, bank, games, observers, geometry,
            counted=operation is scope_records.advance_counted)
    if operation is scope_records.advance and len(prefix) == 3:
        return observer_scopes.map_owners(
            operation, support, proof, inputs, bank, games, observers, geometry
        )
    arguments = (support, proof, games, observers, *inputs)
    queued = [
        value.reshape((-1,) + value.shape[len(prefix) :]) for value in arguments
    ]

    def operate(words, evidence, game, observer, *values):
        """Gather the original record reader for this particular queued scope.

        Args:
            words: Current identity words in the declared scope or queue layout.
            evidence: Original-card dependencies aligned with the current
                support.
            game: Original game index for this worker.
            observer: Actual observer seat whose original records this worker
                reads.
            *values: Aligned fields used to reconstruct this scope's immutable
                premises.

        Returns:
            The scalar operation result for this original reader scope.
        """
        # Every group is fetched inside its bounded loop instead of copied per
        # job.
        scope = scope_records.ScopeInputs(*values)
        if operation in (scope_records.advance, scope_records.advance_counted):
            return operation(
                words,
                evidence,
                bank,
                game,
                observer,
                scope,
                closure_indices=_closure_indices(scope, bank),
                geometry=geometry,
            )
        return operation(words, evidence, bank, game, observer, scope)

    def restore(value):
        """Restore observer and owner dimensions after worker padding is removed.

        Args:
            value: One flattened operation-result field.

        Returns:
            One result field with its original observer and owner axes.
        """
        # Full scope arrays stay temporary and never become persistent card
        # facts.
        return value.reshape(prefix + value.shape[1:])

    return jax.tree.map(restore, workers.map_jobs(operate, *queued))


def _closure_indices(scope, bank):
    """Select at most two concealed hands using only declared scope geometry.

    Args:
        scope: Immutable premises for this modeled owner and observer.
        bank: Immutable original clue records for the current games.

    Returns:
        At most two hands of positions, padded with the card-count sentinel.
    """
    # The declared hidden mask names every mutable card. Missing slots use the
    # card-count sentinel so later writes cannot change an unrelated card.
    hand = scope.cards.shape[0] // bank.accepted.shape[1]
    return jnp.nonzero(
        scope.hidden, size=2 * hand, fill_value=scope.cards.shape[0]
    )[0]


def select_inputs(inputs, index):
    """Select identical numerical scopes from every immutable premise field.

    Args:
        inputs: Immutable card, literal, ownership, and capacity premises.
        index: Shared index tuple selecting the same scopes in every field.

    Returns:
        The same input record restricted to the requested scope coordinates.
    """

    # Using one index tuple keeps cards, hidden masks and capacities aligned.
    def select(value):
        """Apply the same original scope selection to one declared field.

        Args:
            value: One immutable input field with arbitrary trailing dimensions.

        Returns:
            This field at the shared scope coordinates.
        """
        # The fields may have different trailing card, identity or evidence
        # axes.
        return value[index]

    return jax.tree.map(select, inputs)


class SelfImport(NamedTuple):
    """Keep the hidden hand and its possible circular exclusions for one scope."""

    outer: jax.Array
    donors: jax.Array
    identities: jax.Array


def prepare_self_import(scope, own_ground, merge=provenance.union):
    """Identify visible useful copies concealed by the modeled owner.

    Args:
        scope: Immutable premises for the foreign calculation.
        own_ground: Physical domains from the observer's own view.
        merge: Bitwise union in the current execution context.

    Returns:
        Original donor cards and eligible exclusions shared by all four rounds
        and the final physical match.
    """
    # A visible useful copy can rule out another strong card in SELF. Hiding
    # its owner removes that premise only if the owner can see an alternative.
    original = own_ground & scope.raw
    concealed = scope.ground & scope.raw
    donor = scope.owned & scope.strong & duplicates.singleton(original)
    donor &= (original & concealed & ~scope.dead[..., None]) != 0
    donor &= (concealed & ~original) != 0
    copies = merge(jnp.where(donor, original, 0), donor.ndim - 1)
    donors = merge(jnp.where(donor[..., None], scope.bits, 0), donor.ndim - 1)

    # Only an independently playable card can supply an alternative without
    # borrowing a Prompt or using the very exclusion we are testing.
    outer = scope.hidden & ~scope.owned
    ordinary = (scope.ground & ~scope.playable[..., None]) == 0
    eligible = outer & scope.strong & ordinary
    identities = jnp.where(eligible, original & copies[..., None], 0)
    return SelfImport(outer, donors, identities)


def import_self(support, proof, own, own_proof, imports):
    """Carry this stage's SELF knowledge into each foreign hidden outer hand.

    Args:
        support: Current convention-supported identity words for each scope
            card.
        proof: Original-card dependencies behind the current support words.
        own: SELF support produced for the corresponding observer and stage.
        own_proof: Dependencies from the same SELF stage as its support.
        imports: Eligible donor exclusions from the same immutable premises.

    Returns:
        Narrowed foreign support and its accumulated SELF dependencies.
    """
    # Withhold just the exclusion that used the concealed original. Meeting
    # this with the foreign word preserves its own independent deductions.
    dependent = provenance.intersects(own_proof, imports.donors[..., None, :])
    allowed = own | jnp.where(dependent, imports.identities, 0)
    allowed = jnp.where(imports.outer, allowed, hsm_types.FULL_IDENTITY_MASK)
    narrowed = support & allowed
    imported = jnp.where((narrowed != support)[..., None], own_proof, 0)
    return narrowed, proof | imported


def empty_sources(shape):
    """Allocate a private empty source pool matching a complete scope layout.

    Args:
        shape: Scope array dimensions before any worker flattening.

    Returns:
        Zero identity, dependency, reader, and establishment source fields.
    """
    # Each source keeps identity, target dependency and reader geometry
    # separately.
    return clue_sources.SourceProofs(
        jnp.zeros(shape, jnp.uint32),
        jnp.zeros(shape + (2,), jnp.uint32),
        jnp.zeros(shape + (2,), jnp.uint32),
        jnp.zeros(shape, jnp.bool_),
    )


def _put_scopes(previous, index, values):
    """Update the same temporary scope coordinates in every deduction field.

    Args:
        previous: Deduction inputs before the selected scopes are updated.
        index: Shared coordinates of the scopes to replace.
        values: Replacement deductions for precisely those coordinates.

    Returns:
        Deduction fields with only the selected scope coordinates replaced.
    """

    # No source metadata can drift away from the card mask it certifies.
    def replace(old, new):
        """Write one aligned field while retaining every other scope.

        Args:
            old: One original source field.
            new: Its replacement values at the selected coordinates.

        Returns:
            One source field containing the selected replacement values.
        """
        # JAX arrays remain immutable outside this returned working record.
        return old.at[index].set(new)

    return jax.tree.map(replace, previous, values)


def _count_source_dependencies(scope):
    """Keep visible premises behind ordinary count-identified SELF sources.

    Args:
        scope: Original SELF inputs, with visible singleton card possibilities.

    Returns:
        Original semantic evidence plus ordinary count-source reader
        dependencies.
    """
    # Restore public copies before visible hands consumed them. A literal or
    # public-only singleton needs no extra reader; an ordinary count donor does.
    visible = ~scope.hidden & (scope.cards >= 0)
    identities = jnp.uint32(1) << jnp.arange(25, dtype=jnp.uint32)
    visible_counts = jnp.sum(
        visible[..., None] & ((scope.ground[..., None] & identities) != 0),
        axis=-2,
        dtype=jnp.int32,
    )
    public_available = provenance.union(
        jnp.where(scope.capacity + visible_counts > 0, identities, 0), -1
    )
    public_word = scope.raw & public_available[..., None]
    independent = duplicates.singleton(public_word)
    useful_source = scope.strong & (
        (scope.positive & scope.raw & scope.ground) != 0
    )
    local_available = provenance.union(
        jnp.where(scope.capacity > 0, identities, 0), -1
    )
    local_word = scope.raw & local_available[..., None]
    direct_count = duplicates.singleton(local_word)
    excluded = scope.raw & ~local_word
    relevant = (excluded[..., :, None] & scope.ground[..., None, :]) != 0
    relevant = jnp.where(direct_count[..., None], relevant, True)
    readers = provenance.union(
        jnp.where(
            (relevant & visible[..., None, :])[..., None],
            scope.bits[..., None, :, :],
            0,
        ),
        -2,
    )

    # Keep the tracker's existing independently admitted useful-source policy
    # and its original semantic dependencies. These are separate certificates
    # from an otherwise unqualified card identified only by ordinary counts.
    # Simple exhausted-copy deductions read only the excluded identities.
    # Other matching deductions conservatively retain every visible original.
    # An ordinary donor cannot certify a foreign target used by its count proof.
    proof = scope.original_dependencies | scope.bits
    return proof | jnp.where(
        (independent | useful_source)[..., None], 0, readers
    )


def self_count_sources(inputs):
    """Prepare ordinary SELF certificates once from immutable scope premises.

    Args:
        inputs: Original SELF scope inputs, shared by all four deduction stages.

    Returns:
        Count-identified original suppliers with their complete reader evidence.
    """
    # These sources read original domains and physical counts. Later semantic
    # rounds cannot change those premises, so they reuse this private packet.
    original = inputs.raw & inputs.ground
    known = inputs.owned & duplicates.singleton(original)
    proof = _count_source_dependencies(inputs)
    return clue_sources.SourceProofs(
        jnp.where(known, original, 0),
        proof,
        jnp.zeros_like(proof),
        jnp.zeros_like(known),
    )


def import_self_sources(previous, own, owned, ordinary):
    """Copy this SELF stage's sources and its prepared ordinary certificates.

    Args:
        previous: Existing foreign-reader supplier certificates.
        own: Supplier certificates established by this exact SELF stage.
        owned: Positions belonging to the original SELF hand.
        ordinary: Immutable count-source packet prepared before the four stages.

    Returns:
        Foreign certificates after the original ordered source choices.
    """
    # Established supplier evidence can cross scopes; numerical narrowing alone
    # does not become an original supplier promise.
    established = owned & own.established
    imported = clue_sources.SourceProofs(
        jnp.where(established, own.masks, 0),
        own.dependencies,
        own.readers,
        own.established,
    )
    previous = clue_sources.choose(previous, imported, require_same=False)
    return clue_sources.choose(previous, ordinary, require_same=False)


def scope_indices(observer_ids, players):
    """Separate local observer columns from the actual seats they represent.

    Args:
        observer_ids: Actual observer seats for the local observer columns.
        players: Static number of players in the game.

    Returns:
        Separate index tuples for SELF and clockwise foreign owners.
    """
    # SELF is the actual observer seat; the other P-1 owners keep clockwise
    # order.
    games, columns = jnp.indices(observer_ids.shape)
    own = (games, columns, observer_ids)
    foreign = (observer_ids[..., None] + 1 + jnp.arange(players - 1)) % players
    return own, (games[..., None], columns[..., None], foreign)


def _advance_scopes(current, inputs, bank, games, observers, physical, geometry,
                    active=None):
    """Advance independent SELF or foreign scopes from their frozen inputs.

    Args:
        current: Support, proof, source certificates and simplification flags.
        inputs: Original premises for the same owner rows.
        bank: Clue records for the full batch.
        games: Original game indices for these rows.
        observers: Public seats of the corresponding observers.
        physical: Whether each game's physical frames are feasible.
        geometry: Prepared original-card positions and route operands.
        active: Observers still changing, or None for the first SELF step.

    Returns:
        Updated scope fields after one chronological deduction and recovery.
    """
    # An observer at a fixed point no longer needs to walk the clue history.
    # The caller keeps the previous state of every such observer intact.
    support, proof, sources, simplified = current
    if scope_wave.enabled(bank, geometry):
        words, evidence, candidate = scope_wave.advance(
            support, proof, inputs, bank, games, observers, geometry, active=active)
    elif active is None or not workers.parallel_tiles():
        words, evidence, candidate = map_scopes(
            scope_records.advance, support, proof, inputs, bank, games, observers, geometry)
    else:
        bank = bank.replace(accepted=bank.accepted & active.any(-1)[..., None])
        words, evidence, candidate = observer_scopes.advance_needed(
            map_scopes, active, support, proof, inputs, bank, games, observers, geometry)
    chosen = clue_sources.choose(sources, candidate, require_same=False)
    return scope_recovery.stage(
        words, evidence, chosen, inputs, simplified, physical)


def _import_stage(current, own_index, foreign, owned, imports, ordinary_sources):
    """Freeze each observer's SELF result before advancing the foreign owners.

    Args:
        current: State with SELF one round ahead of foreign scopes.
        own_index: Actual observer's own scope coordinates.
        foreign: Scope coordinates of the other owners in clockwise order.
        owned: Original card positions in the observer's own hand.
        imports: Per-owner donor exclusions from the immutable premises.
        ordinary_sources: Original count certificates shared by all owners.

    Returns:
        The foreign inputs for the same round as the current SELF result.
    """
    # A foreign deduction sees this SELF result and its recovery decision.
    # Any later change to SELF must wait for the following foreign round.
    own, own_proof, own_sources, withdrawn = select_inputs(current, own_index)
    words, proof, sources, simplified = select_inputs(current, foreign)
    words, proof = import_self(
        words, proof, own[:, :, None], own_proof[:, :, None], imports)
    sources = import_self_sources(
        sources, select_inputs(own_sources, (slice(None), slice(None), None)),
        owned[:, :, None], scope_recovery.clear_sources(
            ordinary_sources, withdrawn[..., None]))
    return words, proof, sources, simplified | withdrawn[..., None]


def _semantic_scope(support, proof, indices, valid, capacity):
    """Answer every hidden-card identity with one ordinary shared matching.

    Args:
        support: Current convention-supported identity words for each scope
            card.
        proof: Original-card dependencies behind the current support words.
        indices: Current-card positions included in each hidden-hand frame.
        valid: Whether each frame position names an occupied concealed card.
        capacity: Remaining physical copies for each of the 25 identities.

    Returns:
        Matched scope support, its dependencies, and physical feasibility.
    """
    # Visible cards already contributed to capacity and must not be fitted
    # again.
    domains = support[indices]
    result = matching.support(domains, valid, capacity)
    all_proofs = provenance.union(
        jnp.where(valid[:, None], proof[indices], 0), axis=0
    )
    changed = valid & (result.masks != domains)
    evidence = proof[indices] | jnp.where(changed[:, None], all_proofs[None], 0)
    output = jnp.where(valid, indices, support.shape[0])
    support = support.at[output].set(result.masks, mode="drop")
    proof = proof.at[output].set(evidence, mode="drop")
    return support, proof, result.feasible


def _semantic_geometry(shape, hidden, observer_ids):
    """Gather only original hidden hands into the fixed numerical frame.

    Args:
        shape: Scope array dimensions before any worker flattening.
        hidden: Occupied cards concealed from the observer or modeled owner.
        observer_ids: Actual observer seats for the local observer columns.

    Returns:
        Two-hand positions and validity flags for each numerical frame.
    """
    # The graph receives only two hands, regardless of the full-card workspace.
    players = shape[2]
    hand = shape[-1] // players
    positions = jnp.arange(players)[:, None] * hand + jnp.arange(hand)
    first = jnp.broadcast_to(positions[None, None], shape[:-1] + (hand,))
    second = jnp.broadcast_to(positions[observer_ids][:, :, None], first.shape)
    indices = jnp.concatenate((first, second), axis=-1)
    valid = jnp.take_along_axis(hidden, indices, axis=-1)
    diagonal = (
        observer_ids[..., None, None]
        == jnp.arange(players)[None, None, :, None]
    )
    valid = valid.at[..., hand:].set(valid[..., hand:] & ~diagonal)
    return indices, valid


def _match_jobs(support, proof, indices, valid, capacity):
    """Run one exact matching per queued scope and restore its scope axes.

    Args:
        support: Current convention-supported identity words for each scope
            card.
        proof: Original-card dependencies behind the current support words.
        indices: Current-card positions included in each hidden-hand frame.
        valid: Whether each frame position names an occupied concealed card.
        capacity: Remaining physical copies for each of the 25 identities.

    Returns:
        Matched support, dependencies, and feasibility on the original axes.
    """
    # These jobs reuse the same bounded graph worker as ordinary literal frames.
    shape, hidden_size = support.shape, indices.shape[-1]
    result = workers.map_jobs(
        _semantic_scope,
        support.reshape((-1, shape[-1])),
        proof.reshape((-1, shape[-1], 2)),
        indices.reshape((-1, hidden_size)),
        valid.reshape((-1, hidden_size)),
        capacity.reshape((-1, 25)),
    )
    return (
        result[0].reshape(shape),
        result[1].reshape(shape + (2,)),
        result[2].reshape(shape[:-1]),
    )


def _semantic_jobs(support, proof, inputs, observer_ids, simplified, physical, imports):
    """Match SELF before matching foreign scopes with its resulting knowledge.

    Args:
        support: Current convention-supported identity words for each scope
            card.
        proof: Original-card dependencies behind the current support words.
        inputs: Immutable scope premises and existing Grounded support.
        observer_ids: Actual observer seats for the local observer columns.
        simplified: Scope decisions retained through the four deduction passes.
        physical: Whether each game's physical frames are possible.
        imports: Same foreign donor exclusions used during deduction.

    Returns:
        Support, dependencies, feasibility and simplifications after matching.
    """
    # This final barrier uses exactly P graphs per observer, without re-solving.
    if workers.parallel_tiles() and support.shape[1:] == (5, 5, 20):
        from . import semantic_kernel
        return semantic_kernel.apply(support, proof, inputs, observer_ids,
                                     simplified, physical, imports)

    players = support.shape[2]
    own_index, foreign = scope_indices(observer_ids, players)
    indices, valid = _semantic_geometry(support.shape, inputs.hidden, observer_ids)
    own, own_proof, own_feasible = _match_jobs(
        support[own_index],
        proof[own_index],
        indices[own_index],
        valid[own_index],
        inputs.capacity[own_index],
    )
    own, own_proof, _, own_simplified = scope_recovery.stage(
        own, own_proof, None, select_inputs(inputs, own_index),
        simplified[own_index], physical, ~own_feasible)
    simplified = scope_recovery.close(
        simplified.at[own_index].set(own_simplified), observer_ids)
    support = support.at[own_index].set(own)
    proof = proof.at[own_index].set(own_proof)
    words, evidence, _, _ = scope_recovery.stage(
        support[foreign], proof[foreign], None, select_inputs(inputs, foreign),
        simplified[foreign], physical)
    words, evidence = import_self(
        words, evidence, own[:, :, None], own_proof[:, :, None], imports)
    words, evidence, foreign_feasible = _match_jobs(
        words, evidence, indices[foreign], valid[foreign], inputs.capacity[foreign]
    )
    words, evidence, _, foreign_simplified = scope_recovery.stage(
        words, evidence, None, select_inputs(inputs, foreign),
        simplified[foreign], physical, ~foreign_feasible)
    support = support.at[foreign].set(words)
    proof = proof.at[foreign].set(evidence)
    feasible = jnp.ones(support.shape[:-1], jnp.bool_)
    feasible = feasible.at[own_index].set(own_feasible)
    feasible = feasible.at[foreign].set(foreign_feasible)
    return support, proof, feasible, simplified.at[foreign].set(foreign_simplified)


def _owner_hands(words, hand):
    """Extract each modeled owner's slots from temporary complete-card scopes.

    Args:
        words: Current identity words in the declared scope or queue layout.
        hand: Static number of card slots in one player hand.

    Returns:
        Identity words restricted to each modeled owner's own slots.
    """
    # Full working scopes are discarded after this compact projection.
    if words.shape[-1] == hand:
        return words
    players = words.shape[2]
    indices = jnp.arange(players)[:, None] * hand + jnp.arange(hand)
    return jnp.take_along_axis(words, indices[None, None], axis=-1)


def expand_inputs(inputs):
    """Align shared physical premises with the requested observer scopes.

    Args:
        inputs: Raw premises with singleton axes for the fields shared by
            owners or observers in a physical game.

    Returns:
        The same fields in numerical reader order.
    """
    # Only the three leading frame axes change. Every trailing card and
    # proof dimension stays exactly as supplied by its original producer.
    frames = inputs.ground.shape[:3]
    return jax.tree.map(lambda field: jnp.broadcast_to(field, frames + field.shape[3:]), inputs)


def working_inputs(state, authority, base, ground, physical, observer_ids, *, shared=False):
    """Prepare the immutable per-scope premises shared by every worker phase.

    Args:
        state: Tracker state containing current card IDs and original clue
            records.
        authority: Matching physical authority for the same games and boundary.
        base: Original unary identity facts, promises, and dependencies.
        ground: Permitted physical identities for every reader scope.
        physical: Solved physical frames and their remaining-copy capacities.
        observer_ids: Actual observer seats for the local observer columns.
        shared: Whether to leave shared axes narrow until game selection.

    Returns:
        Aligned immutable inputs for every observer and modeled owner.
    """
    # All physical identities have already passed through the concealed-pair
    # mask.
    batch, _, players, cards_count = ground.shape
    hand = cards_count // players
    cards = state.hand_card_ids.reshape((batch, cards_count))
    seats = jnp.repeat(jnp.arange(players), hand)
    owners = jnp.arange(players)[None, None, :, None]
    observers = observer_ids[:, :, None, None]
    hidden = (seats == owners) | (seats == observers)
    hidden &= cards[:, None, None] >= 0
    owned = seats == owners
    dead = card_rules.dead_mask(authority)
    playable = card_rules.playable_mask(authority)
    values = scope_records.ScopeInputs(
        cards[:, None, None],
        state.revealed_identities[:, None, None],
        base.raw[:, :, None],
        ground,
        base.positive[:, :, None],
        base.strong[:, :, None],
        base.dependencies[:, :, None],
        hidden,
        owned,
        physical.capacities,
        dead[:, None, None],
        playable[:, None, None],
        provenance.card_bits(cards)[:, None, None],
    )
    if shared:
        # This static seat map still needs a game axis for sparse indexing.
        return values._replace(owned=jnp.broadcast_to(owned, (batch, *owned.shape[1:])))
    return expand_inputs(values)


def validate_context(context, *, matched=False):
    """Simplify contradictory scopes before dependent owners consume them.

    Args:
        context: Completed ordinary or conditioned temporary reader scopes.
        matched: Whether the packed matching pass already checked visible hands.

    Returns:
        Physically usable scopes with inconsistent convention claims withdrawn.
    """
    # Ordinary and conditioned calculations share the same recovery policy.
    return scope_recovery.validate(context, matched=matched)


def packed_rounds(bank, geometry):
    """Check that each GPU program can read all five physical observers.

    Args:
        bank: Ledger containing the original games, before candidate gathering.
        geometry: Prepared positions and rule inputs for those same games.

    Returns:
        Whether the complete five-player GPU layout is available.
    """
    # Actor-only geometry can carry a single local column. The shared GPU
    # kernels address all five columns by the observer's actual seat.
    return (storage.packed(bank) and scope_wave.enabled(bank, geometry)
            and geometry.focus_position.shape == bank.accepted.shape
            and geometry.routes.positions.shape[-3:] == (5, 4, 4)
            and geometry.waits is not None and geometry.routes.wait_masks is not None)


def _deduction_rounds(state, inputs, observer_ids, geometry, support, proof,
                      physical_valid, needed=None, query=None, risk=None):
    """Advance all four rounds while preserving each original SELF result.

    Args:
        state: Immutable original game records.
        inputs: Card and count premises for each scope.
        observer_ids: Actual seat of each observer in the current profile.
        geometry: Prepared positions for the original clue bank.
        support: Initial identity words for each observer and owner.
        proof: Dependencies behind the initial identity words.
        physical_valid: Whether each game's physical frames are feasible.
        needed: Requested original scopes in a prospective clue queue.

    Returns:
        Final scope state, four SELF snapshots, ordinary sources and imports.
    """
    # Every round has the same observer and owner layout. Build the import
    # indices and the original count certificates once for the entire scan.
    own_index, foreign = scope_indices(observer_ids, support.shape[2])
    bank = state.clues
    if needed is None and requested_owner.all_hands(support, geometry) and packed_rounds(bank, geometry):
        from . import round_kernel
        return round_kernel.advance(
            inputs, geometry, support, proof, physical_valid, bank, own_index, foreign, query, risk)

    own_inputs = select_inputs(inputs, own_index)
    imports = prepare_self_import(select_inputs(inputs, foreign), own_inputs.ground[:, :, None])
    # Partial preparations must preserve each unrequested owner's old facts.
    games, _, _ = jnp.indices(support.shape[:-1])
    observers = jnp.broadcast_to(observer_ids[..., None], support.shape[:-1])
    ordinary_sources = self_count_sources(own_inputs)
    foreign_sources = select_inputs(
        ordinary_sources, (slice(None), slice(None), None))

    initial = (support, proof, empty_sources(support.shape),
               jnp.zeros(support.shape[:-1], bool))
    active = jnp.ones_like(initial[3]) if needed is None else needed
    live = active[own_index]
    own_bank = bank.replace(accepted=bank.accepted & live[..., None])
    first = _advance_scopes(select_inputs(initial, own_index), own_inputs, own_bank,
        games[own_index], observers[own_index], physical_valid, geometry)
    first = workers.select_lanes(live, first, select_inputs(initial, own_index))
    changed = live & ~first[3] & (first[0] != support[own_index]).any(-1)
    started = _put_scopes(initial, own_index, first)
    active = active.at[own_index].set(changed)

    def overlap(carry, number):
        """Overlap the next SELF update with this round's foreign owners.

        Args:
            carry: Separate live masks and exact previous owner facts.
            number: Zero-based round, with no further SELF on the last one.

        Returns:
            Updated scopes and the immutable snapshot for this round.
        """
        # Importing from the frozen stage lets all readers run as one queue.
        current, active = carry
        queued = _import_stage(
            current, own_index, foreign, own_inputs.owned, imports, foreign_sources)
        incoming = _put_scopes(current, foreign, queued)
        advance = active.at[own_index].set(active[own_index] & (number < 3))
        updated = _advance_scopes(incoming, inputs, bank, games, observers,
                                  physical_valid, geometry, advance)
        updated = workers.select_lanes(advance, updated, current)
        changed = ~updated[3] & (updated[0] != incoming[0]).any(-1)
        # These owners read the previous SELF snapshot. Its change flag
        # determines whether they still need to import a fresh hand.
        next_active = changed.at[foreign].set(changed[foreign] | active[own_index][..., None])
        return (updated, advance & next_active), select_inputs(current[:3], own_index)

    (current, _), stages = jax.lax.scan(overlap, (started, active), jnp.arange(4))
    return current, stages, ordinary_sources, imports


def _actor_pairs(physical, authority, topology, actor_mask):
    """Apply the actor-only physical failure gate to shared discard rows.

    Args:
        physical: Original literal support for all unordered hand pairs.
        authority: Public board identifying each acting player.
        topology: Standard game geometry.
        actor_mask: Discard jobs, or None when every observer is needed.

    Returns:
        The same identity words with feasibility restricted to consumed pairs.
    """
    # A discard question would only have solved the acting player's pairs.
    # A failure in an unrelated padded pair cannot invalidate that game.
    if actor_mask is None:
        return physical
    actors = jnp.argmax(authority.cur_player_idx, axis=-1)
    pairs, _ = literal._pair_geometry(topology.num_players)
    related = jnp.any(pairs[None] == actors[:, None, None], axis=-1)
    padding = actor_mask[:, None] & ~related
    return physical._replace(feasible=physical.feasible | padding)


# Selected clues and the next boundary reuse this compiled preparation body.
# Only immutable geometry is static; every game's evidence remains an input.
@functools.partial(jax.jit, static_argnames=("topology", "project_pass"), inline=False)
def prepare_context(state, authority, topology, observer_ids=None, *, actor_mask=None,
                    changes=None, history=None, project_pass=None, previous=None, query=None):
    """Prepare original temporary scopes and four immutable SELF stages once.

    Args:
        state: Original records and literal ledger.
        authority: Matching public authority before candidate conditioning.
        topology: Fixed standard player and hand geometry.
        observer_ids: None for all seats in canonical order, or actual actor
            seats shaped [B, 1]. Other observer profiles are unsupported.
        actor_mask: Games using only the actor row in a shared full batch.
        changes: Observer changes and requested games for committed previews.
        history: Previous training donors for shared full-observer previews.
        project_pass: Optional projection for changed permissions at the scope width.
        previous: Optional stable cards and grounded bounds before the last event.
        index: Previous clue positions and changes to original responses.

    Returns:
        Shared scopes with all four original SELF stages. When project_pass
        is requested with donor history, also return updated decisions.
    """
    # Candidate consumers reuse this bank instead of projecting another report.
    if observer_ids is None:
        observer_ids = jnp.broadcast_to(
            jnp.arange(topology.num_players), state.hand_card_ids.shape[:2])
        prior = None if changes is None else (state.ready.grounded_masks, state.unresolved)
        physical = getattr(history, "physical", None)
        if physical is None:
            # This is the first request on this physical boundary.
            physical = literal.prepare(
                authority, state.hand_card_ids, state.literal_masks, prior=prior, previous=previous)
        physical = _actor_pairs(physical, authority, topology, actor_mask)
    else:
        if observer_ids.shape[1] != 1:
            raise ValueError("an explicit observer profile must contain one actor")
        physical = literal.prepare_observers(
            authority, state.hand_card_ids, state.literal_masks, observer_ids)
    geometry = record_geometry.prepare(state, observer_ids, history, changes)
    ground = _scoped_ground(state, authority, physical, observer_ids)
    base = _base_facts(state, observer_ids, geometry if workers.parallel_tiles() else None, ground)
    inputs = working_inputs(state, authority, base, ground, physical, observer_ids, shared=True)

    def derive(state, physical, base, inputs, geometry, observer_ids):
        """Run the full original deduction on the selected game rows.

        Args:
            state: Current immutable records and committed facts.
            physical: Solved physical frames for these games.
            base: Unary facts after any prospective response.
            inputs: Grounded and original numerical premises.
            geometry: Prepared original group positions.
            observer_ids: Physical seats of each reader.

        Returns:
            Validated owner hands, proofs and SELF stages.
        """
        # A sparse refresh must derive every owner of its selected games.
        # Without history, keep the existing per-owner preparation policy.
        inputs = requested_owner.premises(inputs, query)
        support, proof = inputs.ground & inputs.raw, inputs.original_dependencies
        physical_valid = jnp.all(physical.feasible, -1)
        needed = None
        if changes is not None and history is None:
            needed = observer_scopes.needed_owners(
                changes, state, _owner_hands(support, topology.hand_size),
                observer_ids, jnp.argmax(authority.cur_player_idx, -1), physical_valid,
                geometry, base.retained)
        final, stages, ordinary_sources, imports = _deduction_rounds(
            state, inputs, observer_ids, geometry, support, proof, physical_valid, needed, query, base.risk)
        return _settle_context(state, physical, base, inputs, geometry, observer_ids, needed,
                               final, stages, ordinary_sources, imports, physical_valid)

    data = state, physical, base, inputs, geometry, observer_ids
    if history is None or changes is None:
        return derive(*data)
    return preview_history.refresh(history, authority.cur_player_idx, changes, data, derive, project_pass)


def _settle_context(state, physical, base, inputs, geometry, observer_ids, needed,
                    final, stages, ordinary_sources, imports, physical_valid):
    """Apply the last semantic match using the correct withdrawal policy."""
    # Complete packed hands already have every donor and physical result.
    if needed is None and requested_owner.all_hands(final[0], geometry) and packed_rounds(state.clues, geometry):
        from . import semantic_kernel
        result = semantic_kernel.settle(final, inputs, observer_ids, physical_valid, imports, base.retained)
        return PreparedContext(physical, base, inputs, *result[:3], *stages, ordinary_sources,
                               result.feasible, observer_ids, result.simplified, geometry)
    words, evidence, sources, simplified = final
    words, evidence, feasible, simplified = _semantic_jobs(
        words, evidence, inputs, observer_ids, simplified, physical_valid, imports)
    support, proof = inputs.ground & inputs.raw, inputs.original_dependencies
    retained = base.retained[:, :, None, None]
    if needed is not None:
        # The original giver and every changed owner keep a full packet.
        retained &= needed[..., None]
        simplified = jnp.where(needed, simplified, state.ready.simplified)
        feasible |= ~needed
        sources = scope_recovery.clear_sources(sources, ~needed)
    words = jnp.where(retained, words, support)
    evidence = jnp.where(retained[..., None], evidence, proof)
    context = PreparedContext(physical, base, inputs, words, evidence, sources,
                              *stages, ordinary_sources, feasible, observer_ids,
                              simplified, geometry)
    return validate_context(context, matched=False)


def supplier_words(inputs, sources, words):
    """Restrict only outer cards with an independent source certificate.

    Args:
        inputs: Concealed and owned slots with original card bits.
        sources: Established suppliers and their reader dependencies.
        words: Candidate identity domains at these same slots.

    Returns:
        Admissible supplier domains for every requested reader.
    """
    # No source may prove itself using the very hand it would constrain.
    concealed = provenance.union(
        jnp.where(inputs.owned[..., None], inputs.bits, 0), -2
    )
    safe = sources.established & ~provenance.intersects(
        sources.readers, concealed[..., None, :]
    )
    outer = inputs.hidden & ~inputs.owned
    words &= jnp.where(
        outer & safe, sources.masks, jnp.uint32(hsm_types.FULL_IDENTITY_MASK)
    )
    return words


def supplier_readers(context):
    """Expose giver-scoped card readers while keeping current windows separate.

    Args:
        context: Prepared original support, sources, and observer-specific
            premises.

    Returns:
        Permitted reader words indexed by game, observer, hand, slot, owner.
    """
    # With retained evidence, admission reads the prepared semantic traversal.
    inputs, sources = context.inputs, context.sources
    words = jnp.where(
        context.base.retained[:, :, None, None],
        context.support,
        inputs.raw & inputs.ground,
    )
    words = supplier_words(inputs, sources, words)
    batch, observers, players, cards = words.shape
    return words.reshape(
        (batch, observers, players, players, cards // players)
    ).transpose(0, 1, 3, 4, 2)


def _cohort_scope(support, proof, indices, valid, scope):
    """Certify only mandatory live sources within this scope's two hidden hands.

    Args:
        support: Current convention-supported identity words for each scope
            card.
        proof: Original-card dependencies behind the current support words.
        indices: Current-card positions included in each hidden-hand frame.
        valid: Whether each frame position names an occupied concealed card.
        scope: Immutable premises for this modeled owner and observer.

    Returns:
        Collective useful-copy requirements and their original dependencies.
    """
    # The outer hand keeps original unary evidence, rather than imported SELF
    # facts.
    domains = jnp.where(scope.owned, support, scope.raw & scope.ground)
    dependencies = jnp.where(scope.owned[:, None], proof, scope.original_dependencies)
    useful = scope.strong & (domains != 0) & ((domains & scope.dead) == 0)
    return matching.required(
        domains[indices], valid & useful[indices], scope.cards[indices],
        dependencies[indices], frame=workers.parallel_tiles() and scope.cards.size == 20 and indices.size == 8)


def _cohort_jobs(context, frame):
    """Run one exact collective calculation per independently prepared scope.

    Args:
        context: Prepared original support, sources, and observer-specific
            premises.
        frame: Positions and occupied slots in the two concealed hands.

    Returns:
        Collective certificates restored to the original independent scopes.
    """
    # Direct readers need no intermediate eight-card gathers or proof tables.
    if workers.parallel_tiles() and requested_owner.all_hands(context.support, context.geometry):
        from . import matching_kernel
        return matching_kernel.cohorts(context)

    # All identities share the matching and residual graph of their original
    # cohort.
    shape = context.support.shape
    prefix = shape[:-1]
    arrays = (context.support, context.dependencies, *frame, *context.inputs)
    queued = [value.reshape((-1,) + value.shape[len(prefix):]) for value in arrays]

    def calculate(support, proof, positions, occupied, *premises):
        """Qualify the source cards before asking the one shared cohort graph.

        Args:
            support: Current convention-supported identity words for each scope
                card.
            proof: Original-card dependencies behind the current support words.
            positions: Current-card positions in the two concealed hands.
            occupied: Whether each selected position is valid for this scope.
            *premises: The immutable ScopeInputs fields for this original
                reader.

        Returns:
            The collective requirement packet for this qualified scope.
        """
        # Failed strong promises retain explicit infeasibility for the caller.
        return _cohort_scope(support, proof, positions, occupied,
                             scope_records.ScopeInputs(*premises))

    def restore(value):
        """Restore the original independent scope axes on compact graph results.

        Args:
            value: One flattened collective-result field.

        Returns:
            One collective field restored to its original scope coordinates.
        """
        # Cohorts retain only 25 pairs of evidence words, never possible hands.
        return value.reshape(prefix + value.shape[1:])

    return jax.tree.map(restore, workers.map_jobs(calculate, *queued))


def _owned_requirements(context, cohorts):
    """Return useful identities whose entire cohort belongs to the owner."""
    # Compact GPU certificates classified their original members at source.
    if cohorts.members.ndim == cohorts.mask.ndim:
        return cohorts.members
    owned = provenance.union(jnp.where(
        context.inputs.owned[..., None], context.inputs.bits, 0), -2)
    only_owned = jnp.all((cohorts.members & ~owned[..., None, :]) == 0, -1)
    bits = jnp.left_shift(jnp.uint32(1), jnp.arange(25, dtype=jnp.uint32))
    return cohorts.mask & provenance.union(jnp.where(only_owned, bits, 0), -1)


def _source_projections(
    context, frame, cohorts, sources, reserved_mask, reserved_dependencies, packed,
    publication=(), order=None,
):
    """Reduce shared suppliers only for each modeled owner's requested cards.

    Args:
        context: Completed observer/owner support and original reader premises.
        frame: The same concealed positions and validity used for the cohort.
        packed: Whether the compact five-player GPU program is available.
        cohorts: Shared mandatory useful-copy certificates for these scopes.
        sources: Independently qualified original and observed suppliers.
        reserved_mask: Combined side/group coverage from the existing law loop.
        reserved_dependencies: Winning original reader pairs [25, 2] per scope.
        publication: Raw roles, responses and withheld scopes for a final hand.
        order: Optional physical owner addresses needed by a selected action.

    Returns:
        Duplicate identity words or all compact hand facts when requested.
    """
    # Foreign cards remain sources, but only this owner's answers leave a scope.
    shape = context.support.shape
    prefix = shape[:-1]
    hand = shape[-1] // shape[2]
    owners = jnp.broadcast_to(jnp.arange(shape[2]), prefix)
    args = (
        context.support, context.dependencies, owners,
        (jnp.broadcast_to(context.base.belief[:, :, None], shape) if order is None
         else context.base.belief[:, :, None]),
        *frame, *context.inputs, *sources,
        cohorts.mask, cohorts.dependencies,
        reserved_mask, reserved_dependencies, *publication,
    )
    queued = [value.reshape((-1,) + value.shape[len(prefix):]) for value in args]

    def project(support, proof, owner, touch_marked, slots, valid, *values):
        """Read one scope's qualified original sources and collective evidence.

        Args:
            support: Current semantic identity words for all original cards.
            proof: Original dependencies behind those semantic words.
            owner: Modeled owner whose hand needs duplicate answers.
            touch_marked: Accepted beliefs used for visible and useful words.
            slots: Concealed positions in the original hand coordinates.
            valid: Occupied slots with a single copy of the observer's hand.
            *values: Aligned premises, suppliers and already merged
                reservations.

        Returns:
            Duplicate words or the final hand in this owner's current order.
        """
        # The trailing certificate records remain separate from role
        # permissions.
        inputs = scope_records.ScopeInputs(*values[:13])
        sources = clue_sources.SourceProofs(*values[13:17])
        publish = ()
        if publication:
            roles, ready, members, withheld = values[21:]
            publish = (roles, ready, touch_marked, inputs.positive, inputs.strong,
                       inputs.playable, members, withheld)
        return duplicates.project(
            support, inputs.raw, inputs.ground, inputs.positive, inputs.strong,
            proof, inputs.bits, inputs.hidden, inputs.owned, inputs.capacity,
            inputs.dead, sources.masks, sources.dependencies, *values[17:21],
            target_indices=owner[..., None] * hand + jnp.arange(hand),
            touch_marked=touch_marked != 0, frame=(slots, valid),
            packed=packed, publication=publish, order=order,
        )

    # Read requested rows without gathering the entire proof.
    result = workers.map_jobs(project, *queued) if order is None else project(*queued)
    return jax.tree.map(lambda value: value.reshape(prefix + value.shape[1:]), result)


def observed_self(context, bank, *, diagnostics=False):
    """Read original SELF observations without importing them into owner scopes.

    Args:
        context: Already prepared original observer contexts.
        bank: Immutable retained original clue groups.
        diagnostics: Static inspection request for visible waiting annotations.

    Returns:
        SELF Finesse words [B, O, C]; the default includes source provenance.
    """
    # Knowledge preparation keeps strict proofs by default. Inspection opts into
    # visible annotations through the same SELF scope and recovery barrier.
    index, _ = scope_indices(context.observer_ids, context.support.shape[2])
    own = select_inputs(context.inputs, index)
    games, _ = jnp.indices(context.observer_ids.shape)
    observers = context.observer_ids
    if (not diagnostics and storage.packed(bank) and context.geometry is not None
            and context.geometry.stage_plan is not None
            and requested_owner.all_hands(context.support, context.geometry)):
        from . import observation_kernel

        sources = observation_kernel.collect(
            context.support[index], context.dependencies[index], own, bank,
            observers, context.geometry)
    else:
        sources = map_scopes(
            functools.partial(observed_sources.collect, diagnostics=diagnostics),
            context.support[index], context.dependencies[index], own, bank, games, observers)
    return scope_recovery.clear_sources(sources, scope_recovery.withheld(context)[index])


def _observed_jobs(context, bank):
    """Import observed blind certificates only into scopes their readers permit.

    Args:
        context: Prepared original support, sources, and observer-specific
            premises.
        bank: Immutable original clue records for the current games.

    Returns:
        Existing sources combined with permitted observed certificates.
    """
    # Observation is established in SELF before any modeled-owner import occurs.
    if (storage.packed(bank) and requested_owner.all_hands(context.support, context.geometry)
            and isinstance(context.geometry, record_geometry.PackedGroups)):
        from . import observation_kernel

        return observation_kernel.project(context, bank, scope_recovery.withheld(context))
    observed = observed_self(context, bank)
    observed = select_inputs(observed, (slice(None), slice(None), None))
    concealed = provenance.union(
        jnp.where(context.inputs.owned[..., None], context.inputs.bits, 0), -2
    )
    safe = ~provenance.intersects(observed.readers, concealed[..., None, :])
    observed = observed._replace(masks=jnp.where(safe, observed.masks, 0))
    sources = clue_sources.choose(context.sources, observed, require_same=False)
    return scope_recovery.clear_sources(sources, scope_recovery.withheld(context))


def _role_jobs(
    context,
    bank,
    *,
    diagnostics=False,
    include_guarantees=False,
    owner_only=False,
    include_receivers=False,
    visible_sources=None, query=None,
):
    """Read original group laws with only the static output profile requested.

    Args:
        context: Completed temporary support and original reader scopes.
        bank: Immutable original clue groups.
        diagnostics: Static request for display meanings and full condition
            pairs.
        include_guarantees: Static request for final knowledge's supplier
            packet.

        owner_only: Whether the numerical output needs only each owner hand.
        include_receivers: Append accepted alternative permissions and receiver beliefs.
        visible_sources: Optional final source words and dependencies used only
            to qualify shared guarantees against existing visible copies.

    Returns:
        Three role fields, optional supplier fields, and optional alternative
        permissions followed by the separate receiver overlay.
    """
    # Original records are shared across all modeled owners of one observer.
    projected = observer_scopes.project(
        context, bank, diagnostics=diagnostics, include_guarantees=include_guarantees,
        owner_only=owner_only, include_receivers=include_receivers,
        visible_sources=visible_sources, query=query)
    if query is not None:
        return projected
    withheld = scope_recovery.withheld(context)
    factual = projected[:-1] if include_receivers else projected
    factual = jax.tree.map(
        lambda value: scope_recovery.clear(value, withheld), factual)
    if not include_receivers:
        return factual
    # Rejected beliefs read Grounded, but accepted side reservations depend on
    # the current semantic calculation and leave with its other conclusions.
    receiver = projected[-1].replace(
        side_exclusions=scope_recovery.clear(projected[-1].side_exclusions, withheld))
    return factual + (receiver,)


def project_diagnostics(context, bank):
    """Read display witnesses and pairs from already prepared original scopes.

    Args:
        context: Shared original-boundary contexts for requested observers.
        bank: Immutable retained clue groups from that same boundary.

    Returns:
        Diagnostic roles, diagnostic responses and target/blocker identity
        words.
    """
    # No physical matching, cohort calculation, or duplicate reduction occurs
    # here; inspection borrows the boundary's cached card facts for those
    # fields.
    return _role_jobs(context, bank, diagnostics=True)


def _visible_sources(context, sources):
    """Share final source evidence beside physically visible accepted touches.

    Args:
        context: Prepared owner scopes with original accepted touch history.
        sources: Final observed source words and their existing dependencies.

    Returns:
        Source words and dependencies for visible-copy guarantee qualification.
    """
    # The duplicate consumer already recognizes a visible marked card's face.
    # Its own original ID is the only reader needed for that physical witness.
    marked = ~context.inputs.hidden & (context.base.belief[:, :, None] != 0)
    masks = jnp.where(marked, context.inputs.ground, sources.masks)
    dependencies = jnp.where(
        marked[..., None], context.inputs.bits, sources.dependencies)
    return masks, dependencies


# Prospective and next-boundary projection share this compilation boundary.
# Keeping it separate avoids retracing the same source and role reductions.
@functools.partial(jax.jit, static_argnames=("topology",), inline=False)
def project_ready(context, bank, topology, query=None):
    """Project compact facts from a context that has already been prepared.

    Args:
        context: Shared full-observer or actor-only temporary scopes.
        bank: Original accepted observer clue records.
        topology: Static standard player and hand geometry.

    Returns:
        KnowledgeResult with compact facts and explicit calculation failure.
    """
    # A recovery can replace the evidence without moving a single card. Keep
    # one concealed frame for both the collective and duplicate-copy counts.
    frame = (_semantic_geometry(context.support.shape, context.inputs.hidden, context.observer_ids)
             if query is None else (context.inputs.hidden, context.observer_ids[..., None]))
    cohorts = _cohort_jobs(context, frame)
    context = scope_recovery.repair(context, ~cohorts.feasible)
    if query is None:
        cohorts = scope_recovery.clear_sources(cohorts, context.simplified)
    sources = _observed_jobs(context, bank)
    query = requested_owner.addresses(query)
    visible = _visible_sources(context, sources) if query is None else (
        context.base.belief[:, :, None], sources.masks, sources.dependencies)
    roles, ready, conditions, reserved_mask, reserved_dependencies, focus_plays, receiver = _role_jobs(
        context, bank, include_guarantees=True, owner_only=True, include_receivers=True,
        visible_sources=visible, query=query)
    # The four duplicates, retirement, and independent readiness all use the
    # same target identities. The compact path reads them once per owner.
    packed = storage.packed(bank)
    complete = (packed and requested_owner.all_hands(context.support, context.geometry)
                and cohorts.members.ndim == cohorts.mask.ndim)
    publish = (roles, ready, cohorts.members, scope_recovery.withheld(context)) if complete else ()
    answers = _source_projections(context, frame, cohorts, sources, reserved_mask,
                                  reserved_dependencies, packed, publish, query)
    if complete:
        support, good, duplicate, role_words, ready_words, strong, required = answers
        selected = (support, good, duplicate, conditions)
        guaranteed = strong != 0
    else:
        duplicate = answers
        support = _owner_hands(context.support, topology.hand_size)
        positive = _owner_hands(context.inputs.positive, topology.hand_size)
        # Belief words classify the owner's possibilities without entering any
        # matching premise or creating a mandatory useful-copy certificate.
        positive |= context.base.belief.reshape(support.shape)
        good = support & positive & ~context.inputs.dead[..., None] & ~duplicate
        # Retirement and ordinary readiness are pointwise. Select the consumed hand
        # before applying them instead of building answers for every foreign card.
        role_words, ready_words = role_projection.finish(
            roles, ready, support, good, context.inputs.playable[..., None],
            context.inputs.dead[..., None])
        withheld = scope_recovery.withheld(context)
        permitted = ~withheld
        # Independent source packets can outlive a failed support calculation.
        # Publish no semantic permission from that scope; literal Grounded stays.
        selected = [support] + [scope_recovery.clear(value, withheld)
                               for value in (good, duplicate, conditions)]
        # Receiver beliefs cannot establish this independent useful-copy promise.
        guaranteed = scope_recovery.clear(
            _owner_hands(context.inputs.strong, topology.hand_size), withheld)
        role_words = jnp.where(permitted[..., None, None], role_words, 0)
        ready_words = jnp.where(permitted[..., None, None], ready_words, 0)
        required = _owned_requirements(context, cohorts)
        required = jnp.where(permitted, required, 0)
    facts = hsm_types.ReadyFacts(context.physical.grounded_masks, *selected[:3],
                                role_words, ready_words, selected[3], guaranteed, required,
                                context.simplified, focus_plays, receiver=receiver)
    failed = jnp.any(~context.physical.feasible, -1)
    return KnowledgeResult(facts, failed)


def prepare_ready(state, authority, topology, *, capture=False, previous=None, index=None, query=None):
    """Prepare and project the next complete ready boundary exactly once.

    Args:
        state: Original literal ledger and accepted observer clue records.
        authority: Matching batched physical authority.
        topology: Static standard player and hand dimensions.
        capture: Whether the training loop will consume next-turn donor inputs.
        previous: Optional stable cards and grounded bounds before the last event.

    Returns:
        Ready facts and failure flags, optionally paired with preview donors.
    """

    # Each game expands into P squared observer-owner scopes. Gather a bounded
    # game tile before that expansion, then retain only its compact card facts.
    def prepare_tile(current, physical, prior, earlier, query):
        """Prepare every observer in one tile after its real public event.

        Args:
            current: Original tracker states for this bounded game tile.
            physical: Corresponding physical authorities after the selected
                events.
            prior: Grounded bounds for these same games before the event.
            earlier: Original reader permissions for this tile.

        Returns:
            Ready facts, inference-failure flags and any requested donor inputs.
        """
        # Four SELF/foreign rounds and original group order stay inside the
        # unchanged producer; neighboring games never exchange evidence.
        context = prepare_context(current, physical, topology, previous=prior, history=earlier, query=query)
        projected = project_ready(context, current.clues, topology, query)
        if not capture:
            return projected
        giver = jnp.argmax(physical.cur_player_idx, -1)
        from . import donor_handoff
        # Only the packed training step can consume an ephemeral donor.
        batch = state.hand_card_ids.shape[0]
        return projected, donor_handoff.save(context, giver, storage.packed(current.clues), query, batch)

    width = 128 // (topology.num_players**2)
    return workers.map_batches(prepare_tile, state, authority, previous, index, query, width=width)
