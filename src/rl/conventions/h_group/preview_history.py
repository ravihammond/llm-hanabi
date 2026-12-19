# Copyright (c) 2026 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Keep the parts of a committed boundary that the next clue can borrow."""

from typing import NamedTuple

from flax import struct
import jax
import jax.numpy as jnp

from . import pallas_backend
from . import clue_sources, provenance


class _Hand(NamedTuple):
    """Keep one concealed hand's words, proofs and independent certificates."""

    support: jax.Array
    dependencies: jax.Array
    sources: clue_sources.SourceProofs


class PreviewHistory(NamedTuple):
    """Carry only the consumed slices, with games first in every field.

    Attributes:
        giver: Physical seat expected to act next in each game.
        valid: Whether a complete physical preparation supplied this row.
        support: Final ordinary owner hands before the last cohort decision.
        dependencies: The proof behind each of those owner cards.
        concealed: Each observer's own hand in the expected giver's frame.
        stages: Each observer's own hand after each of the four SELF rounds.
        feasible: Original semantic feasibility by observer and owner.
        simplified: Original withdrawals before final cohort simplification.
        count_masks: Physical count certificates for each observer's own cards.
        count_proofs: Dependencies of those original count certificates.
        indexed: Optional permission and stage views of this same boundary.
    """

    giver: jax.Array
    valid: jax.Array
    support: jax.Array
    dependencies: jax.Array
    concealed: _Hand
    stages: _Hand
    feasible: jax.Array
    simplified: jax.Array
    count_masks: jax.Array
    count_proofs: jax.Array
    indexed: object = None
    physical: object = None


def _empty_hand(shape):
    """Allocate empty hand words and their corresponding proof fields.

    Args:
        shape: Game, observer and slot dimensions with any intervening rounds.

    Returns:
        An empty hand with the same leaf types as a later capture.
    """
    # Every identity and both sets of original-card dependencies start empty.
    words = jnp.zeros(shape, jnp.uint32)
    proof = jnp.zeros(shape + (2,), jnp.uint32)
    sources = clue_sources.SourceProofs(words, proof, proof, jnp.zeros(shape, bool))
    return _Hand(words, proof, sources)


def empty(batch, players, hand):
    """Start a training batch without borrowing results from another game.

    Args:
        batch: Number of parallel games.
        players: Number of physical seats per game.
        hand: Number of positions in each player's hand.

    Returns:
        An invalid history for each game until its first complete preparation.
    """
    # The first preview takes the existing ordinary path. Later captures have
    # identical shapes, so the training carry needs no change of structure.
    scopes = (batch, players, players)
    return PreviewHistory(
        jnp.full(batch, -1, jnp.int32), jnp.zeros(batch, bool),
        jnp.zeros(scopes + (hand,), jnp.uint32),
        jnp.zeros(scopes + (hand, 2), jnp.uint32),
        _empty_hand((batch, players, hand)), _empty_hand((batch, players, 4, hand)),
        jnp.zeros(scopes, bool), jnp.zeros(scopes, bool),
        jnp.zeros((batch, players, hand), jnp.uint32),
        jnp.zeros((batch, players, hand, 2), jnp.uint32))


def _indices(observers, giver, players, hand):
    """Locate every original hand used by a later preview.

    Args:
        observers: Physical observer seats for each game and local column.
        giver: Expected actor of each game, in physical seat order.
        players: Number of modeled owners.
        hand: Number of slots per hand.

    Returns:
        Index tuples for the owner hands, concealed observer and SELF history.
    """
    # Permission evidence belongs to each modeled owner. Only the observer's
    # own cards can also need the giver's concealed identity and its proof.
    slots = jnp.arange(hand)
    owners = jnp.arange(players)[:, None]
    owned = (slice(None), slice(None), owners, owners * hand + slots)
    games, columns = jnp.indices(observers.shape)
    rows = games[..., None], columns[..., None]
    cards = observers[..., None] * hand + slots
    concealed = (*rows, giver.reshape((-1, 1, 1)), cards)
    # An original SELF round can only be imported on these same outer cards.
    return owned, concealed, (slice(None), *rows, cards)


def _move_hand(source, target, read, write, withdrawn=None, ground=None):
    """Transport an owner hand and withdraw all evidence as one operation.

    Args:
        source: Earlier support, dependencies and independent certificates.
        target: Corresponding output hand.
        read: Original slot or chronological coordinates.
        write: Destination coordinates.
        withdrawn: Whether the present owner no longer has semantic support.
        ground: Its literal hand when simplified.
    """
    # The complete identity stays available even when all proofs are withdrawn.
    def move(before, after, pair=None):
        """Move one proof word, leaving an empty word on withdrawal."""
        # An evidence pair shares exactly the card's permission.
        offset = () if pair is None else (pair,)
        value = before[read + offset]
        if withdrawn is not None:
            value = jnp.where(withdrawn, jnp.zeros_like(value), value)
        after[write + offset] = value

    support = source.support[read]
    if withdrawn is not None:
        support = jnp.where(withdrawn, ground, support)
    target.support[write] = support
    move(source.sources.masks, target.sources.masks)
    move(source.sources.established, target.sources.established)
    for half in (0, 1):
        move(source.dependencies, target.dependencies, half)
        move(source.sources.dependencies, target.sources.dependencies, half)
        move(source.sources.readers, target.sources.readers, half)


def _handoff(previous, observers, giver, recovery, literal_self, output):
    """Move all four SELF rounds and the current owner hands in one warp.

    Args:
        previous: Full boundary to save or compact donor rows to restore.
        observers: Actual seat in each observer column.
        giver: Expected physical giver in each game.
        recovery: Current withdrawals and literal hands on restoration only.
        literal_self: Original physical masks when saving a fresh set of donors.
        output: Newly arranged support and proofs.
    """
    from jax.experimental import pallas as pl

    # Each observer has five owner hands, a giver view and four SELF rounds.
    game, column = pl.program_id(0), pl.program_id(1)
    actor, seat = giver[game], observers[game, column]
    slots = jnp.arange(4)
    row = game, column
    concealed = (*row, slots)
    number = slots[:, None]
    stages = (*row, number, slots[None, :])
    earlier = (number, *row, slots[None, :])
    owners = jnp.arange(8)[:, None]
    owner = jnp.minimum(owners, 4)
    targets = (*row, owners, slots[None, :])
    locations = (*row, owner, slots[None, :])
    mask = jnp.broadcast_to(owners < 5, (8, 4))

    if recovery is None:
        source = (*row, owner, owner * 4 + slots[None, :])
        view = (*row, actor, seat * 4 + slots)
        _move_hand(previous.concealed, output.concealed, view, concealed)
        # Each historical SELF row is withdrawn under the same final mask.
        own = previous.simplified[(*row, seat)]
        ground = literal_self[(*row, seat, seat * 4 + slots[None, :])]
        _move_hand(previous.stages, output.stages, earlier, stages, own, ground)
        output.count_masks[concealed] = jnp.where(own, 0, previous.count_masks[concealed])
        for half in (0, 1):
            key = (*concealed, half)
            output.count_proofs[key] = jnp.where(own, 0, previous.count_proofs[key])
    else:
        failed, literal, hidden = recovery
        source = locations
        own = failed[(*row, seat)]
        _move_hand(previous.concealed, output.concealed, concealed, concealed,
                   failed[(*row, actor)], hidden[(*row, actor, slots)])
        _move_hand(previous.stages, output.stages, stages, earlier,
                   own, literal[(*row, seat, slots)])
        output.count_masks[concealed] = jnp.where(own, 0, previous.count_masks[concealed])
        for half in (0, 1):
            key = (*concealed, half)
            output.count_proofs[key] = jnp.where(own, 0, previous.count_proofs[key])

    words = previous.support[source]
    if recovery is not None:
        restore = failed[(*row, owner)]
        words = jnp.where(restore, literal[locations], words)
    pl.store(output.support, targets, words, mask=mask)
    for half in (0, 1):
        proof = previous.dependencies[(*source, half)]
        if recovery is not None:
            proof = jnp.where(restore, 0, proof)
        pl.store(output.dependencies, (*targets, half), proof, mask=mask)


def _transport(previous, observers, giver, recovery=None, literal_self=None):
    """Apply a single handoff to every game and observer in parallel.

    Args:
        previous: Original owner rows or the intervening compact history.
        observers: Physical seat IDs by game and observer.
        giver: Next acting seat.
        recovery: Literal replacement inputs for the destination boundary.
        literal_self: Original physical masks for each SELF donor.

    Returns:
        The transported owner and SELF fields in the requested order.
    """
    from jax.experimental import pallas as pl

    # Carry scalar state directly. Only rearranged or recovered fields use
    # this call, with the four historical rounds returned in time order.
    batch = giver.size
    shape = empty(batch, 5, 4)._replace(giver=None, valid=None, feasible=None, simplified=None)
    if recovery is not None:
        shape = shape._replace(stages=_empty_hand((4, batch, 5, 4)))
    result = jax.tree.map(lambda x: jax.ShapeDtypeStruct(x.shape, x.dtype), shape)
    kernel = pallas_backend.call(
        _handoff, out_shape=(result,), grid=(batch, 5), name="hsm_donor_hands",
        compiler_params={"triton": {"num_warps": 1, "num_stages": 1}})
    return kernel(previous, observers, giver, recovery, literal_self)[0]


def capture(context, giver, *, keep_index=False):
    """Extract the next clue's donor inputs from an ordinary full preparation.

    Args:
        context: Validated full-observer context before the cohort projection.
        giver: Physical seats acting on the prepared boundary, one per game.
        keep_index: Whether this real boundary supplies the next preview.

    Returns:
        Game-first donor slices and the original count proof of each SELF card.
    """
    # The final owner support includes the last match. Its proof can differ
    # from every intermediate stage even when the displayed words coincide.
    batch, players = context.observer_ids.shape
    hand = context.support.shape[-1] // players
    giver = jnp.asarray(giver, jnp.int32).reshape((batch,))
    owned, concealed, stages = _indices(context.observer_ids, giver, players, hand)

    def read_giver(field):
        """Select the observer's concealed cards in the next giver's frame."""
        # Keep the identity, its dependencies and the independent reader set.
        return field[concealed]

    def read_stage(field):
        """Move the four SELF rounds behind the game and observer axes."""
        # The caller can now permute or reset a whole game in one operation.
        original = field if field.shape[3] == hand else field[stages]
        return jnp.moveaxis(original, 0, 2)

    indexed = None
    if keep_index:
        from . import index_kernel
        indexed = index_kernel.snapshot(context.geometry)
    counts = context.self_count_sources
    if counts.masks.shape[-1] != hand:
        counts = jax.tree.map(lambda value: value[stages[1:]], counts)
    final = _Hand(context.support, context.dependencies, context.sources)
    history = _Hand(context.self_support, context.self_dependencies, context.self_sources)
    if history.support.shape[-1] == 4 and players == 5 and context.support.shape[1:] == (5, 5, 20):
        source = PreviewHistory(None, None, final.support, final.dependencies,
                                final, history, None, context.simplified, counts.masks, counts.dependencies)
        moved = _transport(source, context.observer_ids, giver, literal_self=context.inputs.ground)
        return moved._replace(giver=giver, valid=jnp.all(context.physical.feasible, -1),
                              feasible=context.feasible, simplified=context.simplified,
                              indexed=indexed)
    return PreviewHistory(
        giver, jnp.all(context.physical.feasible, -1),
        context.support[owned], context.dependencies[owned],
        jax.tree.map(read_giver, final), jax.tree.map(read_stage, history),
        context.feasible, context.simplified, counts.masks, counts.dependencies, indexed)


def _restore(snapshot, data, giver):
    """Restore only the original inputs consumed by unchanged clue previews.

    Args:
        snapshot: Previous full preparation aligned with the games and giver.
        data: Records, physical frames, unary facts, inputs, geometry and seats.
        giver: Same next physical seats used during capture.

    Returns:
        Candidate input context for the full observer set.
        Replace changed readers and apply committed simplification before use.
    """
    from . import knowledge

    # Only a full shared queue can borrow from this game-first training carry.
    # The caller replaces every affected row before any reader consumes it.
    _, physical, base, inputs, geometry, observers = data
    inputs = knowledge.expand_inputs(inputs)
    batch, players = observers.shape
    hand = snapshot.support.shape[-1]
    owned, concealed, stages = _indices(observers, giver, players, hand)

    def restore_source(field):
        """Put each giver certificate back in the original reader frame."""
        # Candidate replay supplies every recipient frame before it is read.
        shape = inputs.ground.shape + field.shape[3:]
        return jnp.zeros(shape, field.dtype).at[concealed].set(field)

    def restore_stage(field):
        """Restore the round axis and original SELF card positions."""
        # Foreign imports consume only the concealed observer's own slots.
        current = jnp.moveaxis(field, 2, 0)
        shape = (current.shape[0], batch, players, players * hand) + field.shape[4:]
        return jnp.zeros(shape, field.dtype).at[stages].set(current)

    # Every untouched occupied card must have a nonempty physical witness for
    # validation. Only the original owner and giver slices supply permissions.
    hidden = snapshot.concealed
    words = inputs.ground.at[owned].set(snapshot.support)
    proof = inputs.original_dependencies.at[owned].set(snapshot.dependencies)
    history = jax.tree.map(restore_stage, snapshot.stages)
    own, _ = knowledge.scope_indices(observers, players)
    counts = knowledge.self_count_sources(knowledge.select_inputs(inputs, own))
    return knowledge.PreparedContext(
        physical, base, inputs, words.at[concealed].set(hidden.support),
        proof.at[concealed].set(hidden.dependencies),
        jax.tree.map(restore_source, hidden.sources), *history, counts,
        snapshot.feasible, observers, snapshot.simplified, geometry)


def giver_evidence(context, giver):
    """Read the one concealed witness needed by the giver and waiting rules.

    Args:
        context: Recipient preview carrying four concealed cards per observer.
        giver: Physical actor whose frame first supplied these cards.

    Returns:
        Supplier domains and both words of each independent proof.
    """
    # The giver frame may never prove a card from its own concealed hand.
    hidden = context.concealed
    source = hidden.sources
    games, columns = jnp.indices(context.observer_ids.shape)
    owner = giver[:, None, None]
    positions = owner * 4 + jnp.arange(4)
    key = games[..., None], columns[..., None], owner, positions
    concealed = provenance.union(context.inputs.bits[key], -2)
    safe = source.established & (context.observer_ids[..., None] != owner)
    safe &= ~provenance.intersects(source.readers, concealed[..., None, :])
    words = jnp.where(safe, hidden.support & source.masks, hidden.support)
    extra = source.dependencies | source.readers
    proof = hidden.dependencies | jnp.where(safe[..., None], extra, 0)
    return words, proof


def _restore_compact(snapshot, data, giver, failures):
    """Keep direct four-card rows through recovery and the entire clue preview.

    Args:
        snapshot: Current compact donor fields after processing any response.
        data: Prepared immutable premises shared by the clue workers.
        giver: Physical actor in each game.
        failures: Combined pre-pass and projected withdrawals.

    Returns:
        Original permissions and donor slices in owner-local order.
    """
    from . import knowledge, scope_recovery

    # Nothing in an unchanged preview needs arbitrary cross-owner source
    # fields. Keep the observer hand in the giver's frame as its own row.
    _, physical, base, inputs, geometry, observers = data
    valid = jnp.all(physical.feasible, -1)
    simplified = scope_recovery.decisions(snapshot.simplified, failures, valid, observers)
    recovery = simplified, physical.grounded_masks, physical.observer_masks
    moved = _transport(snapshot, observers, giver, recovery)
    counts = clue_sources.SourceProofs(
        moved.count_masks, moved.count_proofs,
        jnp.zeros_like(moved.count_proofs), jnp.zeros_like(moved.count_masks, bool))
    return knowledge.PreparedContext(
        physical, base, knowledge.expand_inputs(inputs), moved.support, moved.dependencies, None,
        *moved.stages, counts, (snapshot.feasible | simplified) & valid[:, None, None],
        observers, simplified, geometry, moved.concealed)


def _merge(current, indices, updated):
    """Replace freshly derived evidence without scattering unchanged geometry.

    Args:
        current: Donor context containing placeholders for the selected games.
        indices: Selected games, with padding one past the final game.
        updated: Complete deductions for the selected games.

    Returns:
        Fresh results at every selected row in the original game order.
    """
    def replace(old, new):
        """Update a game-first result, dropping writes for unused positions."""
        # Each real game occurs exactly once in this compact selection.
        return old.at[indices].set(new, mode="drop")

    def replace_stage(old, new):
        """Update all four rounds of a selected game's SELF evidence."""
        # These fields place rounds before games in the temporary context.
        return old.at[:, indices].set(new, mode="drop")

    # Physical frames, raw premises and geometry are already current. Only
    # derived evidence needs to be restored at the selected game positions.
    return current._replace(
        support=replace(current.support, updated.support),
        dependencies=replace(current.dependencies, updated.dependencies),
        sources=jax.tree.map(replace, current.sources, updated.sources),
        self_support=replace_stage(current.self_support, updated.self_support),
        self_dependencies=replace_stage(
            current.self_dependencies, updated.self_dependencies),
        self_sources=jax.tree.map(
            replace_stage, current.self_sources, updated.self_sources),
        self_count_sources=jax.tree.map(
            replace, current.self_count_sources, updated.self_count_sources),
        feasible=replace(current.feasible, updated.feasible),
        simplified=replace(current.simplified, updated.simplified))


def _project(state, context, changed, project):
    """Project changed observer decisions while their evidence is still local.

    Args:
        state: Tracker with actual passed response cursors and old decisions.
        context: Fully derived scopes at this refresh width.
        changed: Observer columns that need updated permissions.
        project: The caller's ordinary hand projection.

    Returns:
        The new decisions with all unaffected columns carried forward.
    """
    from . import prospective, scope_recovery, workers

    # A hypothetical pass cannot restore evidence already withdrawn at the
    # current boundary. Other observers retain their original interpretations.
    original = state.ready
    context = scope_recovery.repair(context, original.simplified)
    bank = prospective.changed_bank(state.clues, changed)
    ready = project(context, bank).ready
    return workers.select_lanes(changed, ready, original)



def _affected_rows(affected, width):
    """Number the games needing fresh decisions in their original game order.

    Args:
        affected: Whether a response can change each game's stored decisions.
        width: Number of spare rows for a small repair.

    Returns:
        Empty, narrow or full case number and the narrow case's game indices.
    """
    from jax.experimental import pallas as pl

    # Each marked row owns exactly one position. An unfilled row is assigned
    # the out-of-range index so it cannot replace another game's decisions.
    batch = affected.size

    def assign(flags, branch, rows):
        """Count changed rows and fill unused positions in the same program."""
        # A dense turn rebuilds every row and never consumes the narrow list.
        games = jnp.arange(pl.next_power_of_2(batch))
        live = pl.load(flags, (games,), mask=games < batch, other=False)
        ends = jax.lax.cumsum(live.astype(jnp.int32), axis=0)
        count = jnp.max(ends)
        branch[()] = (count > 0).astype(jnp.int32) + (count > width).astype(jnp.int32)
        # A masked lane cannot share the prior game's destination. The
        # interpreter preserves that slot by writing its previous value.
        used = live & (ends <= width)
        targets = jnp.where(used, ends - 1, width + games)
        pl.store(rows, (targets,), games, mask=used)
        pad = jnp.arange(pl.next_power_of_2(width))
        pl.store(rows, (pad,), jnp.full_like(pad, batch), mask=(pad >= count) & (pad < width))

    run = pallas_backend.call(
        assign, out_shape=(jax.ShapeDtypeStruct((), jnp.int32),
                           jax.ShapeDtypeStruct((width,), jnp.int32)),
        grid=(1,), name="hsm_response_rows",
        compiler_params={"triton": {"num_warps": 4, "num_stages": 1}})
    return run(affected)


@struct.dataclass
class _OriginalRows:
    """Locate a selected game's original clue program without copying the bank."""

    values: jax.Array
    games: jax.Array

    @property
    def shape(self):
        """Present the selected width to each ordinary geometry consumer."""
        # Only the game axis has changed in a sparse refresh.
        return self.games.shape + self.values.shape[1:]

    def __getitem__(self, key):
        """Read precisely the requested observer, clue and stage coordinates."""
        # Every response warp has one selected game throughout its work.
        return self.values[(self.games[key[0]], *key[1:])]


def _selected(data, source, compact):
    """Give sparse owners their unchanged ledger and original game address.

    Args:
        data: Physical premises, observer geometry and working evidence.
        source: Real game supplying each numerical row, including padding.
        compact: Whether all consumers read their geometry inside owner warps.

    Returns:
        Premises in sparse row order with the original historical fields.
    """
    from . import knowledge

    # The live donor and decision outputs remain compact. Original groups
    # are immutable and can be read by address throughout these owner passes.
    if not compact:
        return knowledge.select_inputs(data, source)
    fields = knowledge.select_inputs((*data[:4], data[5]), source)
    geometry = jax.tree.map(lambda values: _OriginalRows(values, source), data[4])
    return (*fields[:4], geometry, fields[4])


def _requests(snapshot, acting, changes, data, project):
    """Find the exact games and observer columns requiring a new preparation.

    Args:
        snapshot: Previous donor hands and their expected giver.
        acting: Physical current seats of the full batch.
        changes: Revised observers and games asking a clue question.
        data: Current records and physical evidence.
        project: Optional calculation of revised decisions.

    Returns:
        Prior decisions, changed observers, affected games and their givers.
    """
    # Even an unchanged response needs a new donor when a prior physical
    # failure prevented the current giver from receiving its ordinary hand.
    state, physical = data[:2]
    changed, requested = changes[:2]
    giver = jnp.argmax(acting, -1)
    failed = ~jnp.all(physical.feasible, -1)
    stale = ~snapshot.valid | (snapshot.giver != giver) | failed
    affected = requested & (stale | jnp.any(changed, -1))
    original = None
    if project is not None:
        original = state.ready
        changed |= failed[:, None]
        affected |= jnp.any(changed, -1)
    return original, changed, affected, giver


def refresh(snapshot, acting, changes, data, derive, project=None):
    """Refresh donors and optional decisions together for changed games.

    Args:
        snapshot: Inputs saved beside the preceding real transition.
        acting: One-hot acting seats on the physical boundary.
        changes: Observers changed by passing and games asking a question.
        data: Current game-first inputs for ordinary deduction.
        derive: Shared deduction over a set of game rows.
        project: Optional projection to run on the refreshed scopes.

    Returns:
        Updated donor context and, when requested, the matching decisions.
    """
    from . import knowledge, prospective
    from .turn_carry import Carry

    # An unpaired giver or incomplete capture cannot supply reliable donor
    # evidence. A changed response also needs its permissions re-evaluated.
    # Geometry has already been refreshed. Only donor hands enter sparse
    # substitutions and must share the same field layout as fresh captures.
    snapshot = snapshot._replace(indexed=None, physical=None)
    original, changed, affected, giver = _requests(snapshot, acting, changes, data, project)
    width = prospective.projection_width(affected.size)
    compact = project is not None and knowledge.packed_rounds(data[0].clues, data[4])

    if compact:
        case, slots = _affected_rows(affected, width)

    def sparse():
        """Patch all affected games together at the sparse projection width."""
        # Unchanged hands only need the saved slices and current counts.
        current = (Carry.pack(original, snapshot) if compact else
                   (_restore(snapshot, data, giver), original))

        def repair():
            """Derive once, then return both results to their physical games."""
            # Padding has no destination. It can never overwrite a real game.
            games = slots if compact else jnp.nonzero(
                affected, size=width, fill_value=affected.size)[0]
            source = jnp.minimum(games, affected.size - 1)
            inputs = _selected(data, source, compact)
            fresh = derive(*inputs)
            ready = None
            if project is not None:
                updates = _project(inputs[0], fresh, changed[source], project)
                if compact:
                    packet = Carry.pack(updates, capture(fresh, giver[source]))
                    return current.replace_rows(games, packet)
                ready = jax.tree.map(
                    lambda old, new: old.at[games].set(new, mode="drop"), original, updates)
            return _merge(current[0], games, fresh), ready

        if compact:
            return repair()
        return jax.lax.cond(jnp.any(affected), repair, lambda: current)

    def full():
        """Handle a dense response or cold start at the ordinary batch width."""
        # A cold first turn needs donors but has no prior response to settle.
        context = derive(*data)
        ready = None
        if project is not None:
            ready = jax.lax.cond(jnp.any(changed),
                                 lambda: _project(data[0], context, changed, project),
                                 lambda: original)
        if compact:
            return Carry.pack(ready, capture(context, giver))
        return context, ready

    if compact:
        result = jax.lax.switch(case, (lambda: Carry.pack(original, snapshot), sparse, full))
    else:
        result = jax.lax.cond(affected.sum() <= width, sparse, full)
    return _restore_selected(result, compact, data, giver, original)


def _restore_selected(result, compact, data, giver, original):
    """Read the complete donor inputs only once the refreshed rows are final.

    Args:
        result: Original and corrected game rows in their chosen representation.
        compact: Whether the caller accepts compact SELF donor hands.
        data: Current public premises used to restore original positions.
        giver: Physical seats acting at this boundary.
        original: Pre-pass permissions when projecting candidate clues.

    Returns:
        Donor context and any updated projected decisions.
    """
    from . import scope_recovery

    # A cold turn and a sparse repair both preserve the same game row order.
    if compact:
        ready, donors = result.unpack()
        failures = original.simplified | ready.simplified
        return _restore_compact(donors, data, giver, failures), ready
    context, ready = result
    if original is None:
        return context
    # Withdrawal is cumulative within the same physical boundary.
    return scope_recovery.repair(context, original.simplified | ready.simplified), ready
