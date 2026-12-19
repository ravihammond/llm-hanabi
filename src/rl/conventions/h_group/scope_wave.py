"""Run ordered clue joins and independent proofs for one whole game batch.

Each owner keeps its original observer and game coordinates. Only the small
numerical premises move. The compact path reserves room for both supplier
passes before applying a clue. If any bound fails, the full chronological
walk starts from exactly the same counted premises.
"""

from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp

from . import clue_sources, duplicates, hsm_types, projection_batch, record_geometry
from . import scope_records, support_rules, workers


# These sizes only determine when to use the compact GPU layout. They put
# no limit on the clues, owners or proofs considered by either calculation.
_PROOFS_PER_READER = 6


class Reader(NamedTuple):
    """Keep the owner premises beside their original bank coordinates."""

    support: jax.Array
    proof: jax.Array
    scope: scope_records.ScopeInputs
    game: jax.Array
    observer: jax.Array
    indices: jax.Array


def enabled(bank, geometry):
    """Select complete prepared GPU banks for the parallel owner calculation.

    Args:
        bank: Retained clues with the original observer and group dimensions.
        geometry: Optional prepared group operands.

    Returns:
        Whether two membership words cover each complete retained history.
    """
    # Small component calls without the shared geometry keep their own layout.
    return (workers.parallel_tiles() and geometry is not None
            and geometry.readings is not None and geometry.program is not None
            and bank.accepted.shape[-1] in (40, 44, 64))


def closure_indices(scope, bank):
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


def _plan(bank, geometry, counted, support, proof, scope, game, observer, active):
    """Bound the entire remaining work for a single owner in this phase.

    Args:
        bank: Original records shared by the full game batch.
        geometry: Prepared observer records with no replicated owner axis.
        counted: Whether the count sweep was already applied.
        support: Initial owner identity words.
        proof: Original reader dependencies of those words.
        scope: Immutable premises of this reader.
        game: Actual physical game.
        observer: Actual reader seat.
        active: Whether this reader still needs its current stage.

    Returns:
        Counted reader, chronological order, candidate proof bits and activity.
    """
    # Ordinary rounds pay for the initial count once. A conditioned round
    # already ran the same rules before comparing its inputs to the last one.
    if not counted:
        support, proof = support_rules.advance(
            support, proof, scope.strong, scope.hidden, scope.capacity,
            scope.dead, scope.bits)
    indices = closure_indices(scope, bank)
    reader = Reader(support, proof, scope, game, observer, indices)
    order, facts, _ = scope_records._group_orders(
        bank, game, observer, geometry, support, scope, indices)
    closure = scope_records._closure_geometry(support, scope, indices)
    settled = scope_records._settled(support, closure)
    joins = jnp.where(settled, order.uncertain, order.usable).any()

    # A join can remove a counterexample before ordinary certification.
    # Applying that certificate can do so again for a useful duty. Neither
    # step adds focus identities, and every duty is also a potential source.
    focus = scope_records.supplier_focus(facts.groups, scope, support)
    available = (focus & facts.groups.readings.sources) != 0
    potential = facts.accepted & available
    possible = focus & facts.groups.readings.possible
    unanimous = (possible & ~facts.groups.readings.sources) == 0
    needs = joins | (potential & unanimous).any()

    # A mixed promise can still refine another strong card without a clue.
    live = support & ~scope.dead
    mixed = scope.strong & duplicates.singleton(live) & ((support & scope.dead) != 0)
    targets = scope.strong & (live != 0) & ~duplicates.singleton(live)
    keep, _ = scope_records.group_order(facts.count, potential & active & needs)
    # Visible singleton conflicts end in a withdrawal. Avoid making any
    # stability assertion for such rows, even in physically invalid games.
    occupied = jnp.all((scope.cards < 0) | (support != 0))
    selected = active & (needs | (mixed.any() & targets.any()))
    return (reader, order, keep, selected), settled & occupied


def _join(bank, geometry, reader, order):
    """Finish the one dependent chronological walk for a participating owner.

    Args:
        bank: Original records shared by all owners.
        geometry: Prepared positions and stage flags.
        reader: Counted owner and original coordinates.
        order: Original groups that can still narrow this reader.

    Returns:
        The same reader after all ordered clues and their proof updates.
    """
    # Every group must see the preceding group's restrictions and evidence.
    support, proof = scope_records.join_clues(
        reader.support, reader.proof, bank, reader.game, reader.observer,
        reader.scope, reader.indices, geometry, order=order)
    return reader._replace(support=support, proof=proof)


def _packet(bank, geometry, duties, reader, index, *, concealed=False):
    """Read an independent supplier packet at its exact evidence barrier.

    Args:
        bank: Original retained clues.
        geometry: Prepared original group positions.
        duties: Whether these are active useful duties.
        reader: Exact support and evidence before the requested proof pass.
        index: Original chronological group index.
        concealed: Keep just the two hidden hands for ordinary proof selection.

    Returns:
        One independent candidate with ineligible claims suppressed.
    """
    # Recheck every veto against the current support, including compatible
    # Saves. Packing only selected a superset of the actual candidates.
    words, proof, scope, game, observer, _ = reader
    group = record_geometry.group_at(geometry, game, observer, index)
    facts = scope_records._ProofReaders(
        bank.count[game], bank.accepted[game, observer, index], group)
    keep = scope_records._proof_eligible(facts, scope, words, duties)
    result = scope_records.group_sources(
        bank, geometry, duties, words, proof, scope, game, observer, index,
        targets=reader.indices if concealed else None)
    return result._replace(masks=jnp.where(keep, result.masks, 0))


def _choose(packets, begin, count):
    """Reduce one owner's independent certificates in original tie order.

    Args:
        packets: Packed packets for every active original group in the batch.
        begin: Position of this reader's first group.
        count: Number of candidate groups for this reader.

    Returns:
        Original chosen masks with the same dependencies and permissions.
    """
    # The first nonempty claim fixes the identity for each card. Only later
    # proofs of that exact identity can win by naming fewer original readers.
    offsets = jnp.arange(_PROOFS_PER_READER)
    valid = offsets < count
    rows = jnp.where(valid, begin + offsets, 0)
    masks = jnp.where(valid[:, None], packets.masks[rows], 0)
    cards = jnp.arange(masks.shape[-1])
    first = masks[jnp.argmax(masks != 0, axis=0), cards]
    costs = jax.lax.population_count(packets.dependencies[rows]).sum(-1)
    # Two dependency words can contain at most 64 set bits.
    best = jnp.argmin(jnp.where(masks == first, costs, 65), axis=0)
    chosen = rows[best]
    present = first != 0

    # Empty cards retain the original all-zero certificate. Other fields
    # come from the same winning packet, never from unrelated alternatives.
    return clue_sources.SourceProofs(
        first, jnp.where(present[:, None], packets.dependencies[chosen, cards], 0),
        jnp.where(present[:, None], packets.readers[chosen, cards], 0),
        present & packets.established[chosen, cards])


def _restore(packets, indices, width):
    """Return the chosen hidden claims to their unique current positions."""
    # Empty positions use the out-of-bounds sentinel and cannot write a proof.
    def restore(values):
        """Restore one packet field without changing its evidence width."""
        # Every valid hidden card is present once in the ordered index.
        return jnp.zeros((width,) + values.shape[1:], values.dtype).at[indices].set(
            values, mode="drop")
    return jax.tree.map(restore, packets)


def _certify(bank, geometry, readers, owners, groups, begins, counts, duties,
             concealed=False):
    """Run all independent owner and group proofs at one barrier together.

    Args:
        bank: Shared original retained clues.
        geometry: Prepared observer positions and permissions.
        readers: Current numerical premises of every selected owner.
        owners: Packed reader coordinate per eligible original group.
        groups: Original group index for each proof.
        begins: First group position for each reader.
        counts: Number of group positions for each reader.
        duties: Whether to require a live useful obligation.
        concealed: Request ordinary votes only for the hidden assignments.

    Returns:
        Complete source certificates in selected owner order.
    """
    # Every candidate sees precisely these frozen words. No proof sees a
    # partially chosen certificate from another original group.
    selected = jax.tree.map(lambda field: field[owners], readers)
    read = partial(_packet, bank, geometry, duties, concealed=concealed)
    packets = jax.vmap(read)(selected, groups)
    chosen = jax.vmap(partial(_choose, packets))(begins, counts)
    if concealed:
        # Only ordinary proofs are local. Active duties still need every
        # visible supplier for the same independent useful-copy exclusions.
        restore = partial(_restore, width=readers.support.shape[-1])
        return jax.vmap(restore)(chosen, readers.indices)
    return chosen


def _proofs(bank, geometry, readers, keep, counts, capacity, concealed=False):
    """Reuse the same packed group coordinates across both supplier phases.

    Args:
        bank: Shared original retained clues.
        geometry: Prepared observer geometry and original stage flags.
        readers: Selected owners after every chronological join.
        keep: Two words of all potential proof groups per selected owner.
        counts: Sizes of those original group sets.
        capacity: Proven upper bound on this batch's potential proof groups.
        concealed: Request ordinary votes only for the hidden assignments.

    Returns:
        Current domains, dependencies and ordinary supplier certificates.
    """
    # The group positions stay fixed. Their evidence changes once between
    # the ordinary and active-only calculations, preserving the original order.
    begins = jnp.cumsum(counts) - counts
    flat = projection_batch._locations(keep, begins, capacity)
    owners, groups = flat >> 6, flat & 63
    certify = partial(_certify, bank, geometry)
    sources = certify(readers, owners, groups, begins, counts, False, concealed)
    words, proof = jax.vmap(clue_sources.apply)(readers.support, readers.proof, sources)
    updated = readers._replace(support=words, proof=proof)
    duties = certify(updated, owners, groups, begins, counts, True)
    scope = readers.scope
    words, proof = jax.vmap(clue_sources.exclude_active_copies)(
        words, proof, duties, scope.strong, scope.dead, scope.bits)
    return words, proof, sources


def _empty(readers):
    """Preserve the counted rows and return no new supplier evidence.

    Args:
        readers: Counted support words and dependencies.

    Returns:
        The original counted rows and empty certificates in the same layout.
    """
    # This frame contains no new proof. Older certificates are combined by
    # the caller after the current stage has finished.
    words = readers.support
    packet = clue_sources.empty(words.shape[-1])
    sources = jax.tree.map(
        lambda field: jnp.broadcast_to(field, (words.shape[0],) + field.shape), packet)
    return words, readers.proof, sources


def _pack(bank, geometry, plan, counts, width, capacity, concealed=False):
    """Gather active owners once and return every result in its original row.

    Args:
        bank: Original retained clues shared across owners.
        geometry: Group geometry shared by every modeled owner.
        plan: Counted readers, orders, proof groups and active flags.
        counts: Number of proof groups per original reader.
        width: Space for every participating owner in the batch.
        capacity: Space for every possible proof at both barriers.
        concealed: Request ordinary votes only for the hidden assignments.

    Returns:
        Updated support, proof and certificates for all original readers.
    """
    # Only the small numerical rows move. Every retained clue and original
    # reader remains in its one physical game, addressed by original index.
    readers, order, keep, active = plan
    ranks = jnp.cumsum(active, dtype=jnp.int32) - 1
    ids = jnp.arange(active.size, dtype=jnp.int32)
    slots = jnp.where(active, ranks, width + ids)
    selected = jnp.zeros(width, jnp.int32)
    selected = selected.at[slots].set(ids, mode="drop", unique_indices=True)
    valid = jnp.arange(width) < active.sum()
    current = jax.tree.map(lambda field: field[selected], readers)
    order = jax.tree.map(lambda field: jnp.where(valid[:, None], field[selected], 0), order)
    current = jax.vmap(partial(_join, bank, geometry))(current, order)
    keep = jnp.where(valid[:, None], keep[selected], 0)
    counts = jnp.where(valid, counts[selected], 0)
    result = _proofs(bank, geometry, current, keep, counts, capacity, concealed)

    # A skipped reader keeps its count sweep and no new evidence. An active
    # reader takes all fields from exactly its own original result.
    restored = jax.tree.map(lambda field: field[jnp.maximum(ranks, 0)], result)
    return workers.select_lanes(active, restored, _empty(readers))


def _dense(bank, geometry, readers):
    """Use the unchanged complete post-count walk for a dense batch.

    Args:
        bank: Original retained clue bank.
        geometry: Prepared positions and stage permissions.
        readers: Counted rows for all participants in the batch.

    Returns:
        The same domains, proof and independent certificates as usual.
    """
    def finish(reader):
        """Finish the original calculation after exactly one count sweep.

        Args:
            reader: One owner with the same initial count as the compact path.

        Returns:
            Final owner support, dependencies and supplier packet.
        """
        # Dense batches have neither a per-owner nor a group-count limit.
        return scope_records.advance_counted(
            reader.support, reader.proof, bank, reader.game, reader.observer,
            reader.scope, reader.indices, geometry)

    return jax.vmap(finish)(readers)


def advance(support, proof, inputs, bank, games, observers, geometry, *,
            counted=False, active=None, progress=False, concealed=False):
    """Choose one complete deduction layout for all physical games together.

    Args:
        support: Current owner support on the caller's original axes.
        proof: Reader dependencies for those same words.
        inputs: Immutable scope premises.
        bank: Original retained clue bank.
        games: Physical game for each owner row.
        observers: Actual observer seat of each reader.
        geometry: Prepared positions and original group permissions.
        counted: Whether a conditioning step already ran the count sweep.
        active: Optional owner mask from the pipelined SELF and foreign rounds.
        progress: Also report whether another pass can produce new evidence.
        concealed: Request ordinary votes only for the hidden assignments.

    Returns:
        Support, proof and new supplier sources in the original layout.
    """
    # Flatten just the small owner fields and run every ordinary count once.
    shape = support.shape[:-1]
    if active is None:
        active = jnp.ones(shape, jnp.bool_)
    fields = support, proof, inputs, games, observers, active
    flat = jax.tree.map(lambda value: value.reshape((-1,) + value.shape[len(shape):]), fields)
    prepare = partial(_plan, bank, geometry, counted)
    plan, stable = jax.vmap(prepare)(*flat)
    readers, _, keep, selected = plan
    counts = jax.lax.population_count(keep).sum(-1, dtype=jnp.int32)
    # Reserve a third of the owner rows and a fifth as many group rows.
    # These are allocation choices, checked against actual counts below.
    width = (selected.size + 2) // 3
    capacity = (selected.size + 4) // 5
    fits = (selected.sum() <= width) & (counts.sum() <= capacity)
    fits &= counts.max() <= _PROOFS_PER_READER

    # No partial prefix executes before the decision. An unusually dense
    # batch uses the complete walk once, keeping its original shape and order.
    compact = partial(_pack, bank, geometry, plan, counts, width, capacity, concealed)
    result = jax.lax.cond(fits, compact, partial(_dense, bank, geometry, readers))
    # A pure count change may already be closed. If the later walks
    # returned the same words and evidence they received, another walk
    # can only offer the same certificates. The caller still imports
    # each newer SELF result before retiring a dependent owner.
    if progress:
        unchanged = (result[0] == readers.support).all(-1)
        unchanged &= (result[1] == readers.proof).all((-1, -2))
        result = (*result, ~(stable & unchanged))
    return jax.tree.map(lambda value: value.reshape(shape + value.shape[1:]), result)


def advance_needed(advance_scopes, current, inputs, bank, games, observers,
                   physical, geometry, active, *, width=None, donor=None):
    """Visit the needed owners once, keeping each original observer and game.

    Args:
        advance_scopes: Common count, history and recovery calculation.
        current: Support, evidence, supplier certificates and withdrawals.
        inputs: Card and capacity premises for each owner.
        bank: Shared original clues.
        games: Physical game index for each owner.
        observers: Seat reading each owner.
        physical: Physical feasibility per game.
        geometry: Original response windows and permissions.
        active: Owners requiring local deduction at this barrier.
        width: Optional compact capacity for a selected clue calculation.
        donor: Optional frozen SELF packet per game and observer to offer
            before advancing the changing owners.

    Returns:
        Updated owner fields and a revisit flag at each active address.
        The caller keeps its incoming state at every inactive address.
    """
    # The first SELF step always fits. Later steps use the very same layout
    # when only a few readers still depend on a changed hand or proof.
    def complete():
        """Keep every original row if the short queue is too small."""
        # A dense wave never pays for a separate compact calculation.
        args = current, inputs, bank, games, observers, physical, geometry, active
        if donor is None:
            return advance_scopes(*args)

        # SELF has no owner axis. Share its frozen result with every owner.
        offered = jax.tree.map(lambda field: field[:, :, None], donor)
        return advance_scopes(*args, offered)

    if not enabled(bank, geometry):
        return complete()

    if width is None:
        width = active.size // active.shape[-1]
    count = active.sum(dtype=jnp.int32)

    def short():
        """Gather the changing owners and recover their original addresses."""
        # Each live row has a unique rank. Padding can read any valid row
        # since the caller accepts only updates for the ranked readers.
        live = active.ravel()
        ranks = jnp.cumsum(live, dtype=jnp.int32) - 1
        ids = jnp.arange(active.size, dtype=jnp.int32)
        labels = jnp.where(live, ranks, width + ids)
        slots = jnp.zeros(width, jnp.int32).at[labels].set(
            ids, mode="drop", unique_indices=True)

        def gather(value):
            """Use the original scope axes for every reader field."""
            # The card or count axes come after all three reader axes.
            return value.reshape((-1,) + value.shape[active.ndim:])[slots]

        def observer(value):
            """Load the original SELF result, which may serve several owners."""
            # The owner is the innermost scope axis. Dropping its index
            # preserves the local observer column even on a partial request.
            first = slots // active.shape[-1]
            return value.reshape((-1,) + value.shape[2:])[first]

        offers = () if donor is None else (jax.tree.map(observer, donor),)
        fields = current, inputs, games, observers
        packed, premises, rows, seats = jax.tree.map(gather, fields)
        args = packed, premises, bank, rows, seats, physical[rows], geometry
        update = advance_scopes(*args, jnp.arange(width) < count, *offers)
        positions = jnp.maximum(ranks, 0).reshape(active.shape)
        return jax.tree.map(lambda field: field[positions], update)

    return jax.lax.cond(count <= width, short, complete)
