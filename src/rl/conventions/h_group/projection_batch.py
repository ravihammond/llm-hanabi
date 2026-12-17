"""Evaluate independent owner and clue laws in one bounded parallel batch."""

from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp

from . import role_projection, scope_records


class Owner(NamedTuple):
    """Keep every immutable premise aligned with its observer and owner."""

    game: jax.Array
    observer: jax.Array
    support: jax.Array
    proof: jax.Array
    scope: scope_records.ScopeInputs
    targets: jax.Array
    original: jax.Array
    qualified: tuple
    closure: object


def _prepare(bank, geometry, game, observer, support, proof, scope, sources,
             visible, targets):
    """Prepare each owner's actual clue mask and immutable inputs once.

    Args:
        bank: Shared original clue records for the whole batch.
        geometry: Observer geometry for the same physical games.
        game: Original game index.
        observer: Observer seat within that game.
        support: Existing final identity words for this owner.
        proof: Existing dependencies for those words.
        scope: Owner-specific concealed and visible premises.
        sources: Existing independent certificates.
        visible: Final source evidence for visible-copy qualification.
        targets: Positions of the requested owner hand.

    Returns:
        Owner inputs, admitted group flags and the independent side results.
    """
    # The same focus, response and reservation checks decide which original
    # groups need a law calculation, regardless of how full the batch is.
    indices = jnp.nonzero(scope.hidden, size=2 * targets.size, fill_value=support.size)[0]
    closure = scope_records._closure_geometry(support, scope, indices)
    initial = scope_records._empty_projection(targets.shape, False, True, True)
    eligible, initial, _ = scope_records._projection_plan(
        bank, geometry, game, observer, scope, True, True,
        support, closure, targets, initial)
    order, _ = scope_records.group_order(bank.count[game], eligible)

    original = scope_records.window_readers(support, sources, scope)
    qualified = role_projection._group_supplier_inputs(proof, sources, scope, visible)
    owner = Owner(game, observer, support, proof, scope, targets, original,
                  qualified, closure)
    return owner, order, initial


def _read(bank, geometry, owner, group):
    """Read a group's laws from its frozen premises before chronological use.

    Args:
        bank: Original records shared across all owners.
        geometry: Observer geometry with no duplicated owner axis.
        owner: Frozen inputs for this group and its modeled owner.
        group: Original group index within the observer's ledger.

    Returns:
        Local roles, conditions, and inputs to the ordered proof reductions.
    """
    # Group views never read other groups' projected permissions. Only the
    # later merge needs to know whether a previous group named the same card.
    return scope_records._project_group(
        group, owner.support, owner.proof, bank, owner.game, owner.observer,
        owner.scope, owner.original, owner.qualified, False, True,
        target_indices=owner.targets, closure_indices=owner.closure.indices,
        geometry=geometry, closure_geometry=owner.closure, include_receivers=True)


def _merge(bank, owner, group, current, facts):
    """Apply the original ordered merge to a single independent law packet.

    Args:
        bank: Original records with receiver touches and accepted readings.
        owner: Owner and observer premises for the current projection.
        group: Original chronological group position.
        current: Earlier facts and independent side proofs.
        facts: This group's independent lane results.

    Returns:
        The accumulated projection after exactly this original group.
    """
    # All group reductions keep their original order, including ties between
    # equally short proofs and the withdrawal of rejected receiver readings.
    index = owner.game, owner.observer, group
    return scope_records._merge_projection(
        current, facts, bank, index, owner.scope, owner.targets, True)


def _dense(bank, geometry, owners, keep, initial):
    """Use the existing parallel owner walk when many clues remain active.

    Args:
        bank: Original shared clue records.
        geometry: Prepared observer geometry.
        owners: Frozen inputs for every owner in this batch.
        keep: Eligible groups for each owner in chronological order.
        initial: Initial permissions and independent side reservations.

    Returns:
        Finished owner facts for the entire batch.
    """
    def project(owner, flags, start):
        """Project the original groups of one modeled owner.

        Args:
            owner: Frozen owner and observer premises.
            flags: Original group eligibility.
            start: Initial side proof and permission fields.

        Returns:
            Completed owner facts after every eligible original clue.
        """
        # A busy turn still has exactly one walk for each owner.
        count = bank.count[owner.game]
        order = flags, None

        def visit(group, current):
            """Read and merge the next group's facts in chronological order."""
            # This branch needs no intermediate batch of group facts.
            facts = _read(bank, geometry, owner, group)
            return _merge(bank, owner, group, current, facts)

        result = scope_records.visit_groups(count, order, visit, start)
        return scope_records._finish_projection(result, True, True)

    return jax.vmap(project)(owners, keep, initial)


def _locations(keep, starts, capacity):
    """Pack eligible owner and group coordinates without a histogram.

    Args:
        keep: Two original 32-bit group membership words per owner.
        starts: Beginning of each owner's contiguous range in the batch.
        capacity: Guaranteed capacity for all contributing pairs.

    Returns:
        Original flattened owner and group indices in chronological order.
    """
    # Within a membership word, the number of lower set bits is exactly
    # the group's chronological offset. The high word follows the low word.
    bits = jnp.uint32(1) << jnp.arange(32, dtype=jnp.uint32)
    counts = jax.lax.population_count(keep[:, 0]).astype(jnp.int32)
    offsets = jnp.stack((starts, starts + counts), axis=1)
    lower = keep[..., None] & (bits - jnp.uint32(1))
    rank = jax.lax.population_count(lower).astype(jnp.int32)
    present = (keep[..., None] & bits) != 0

    # Each retained pair owns one distinct in-bounds destination. Padding
    # misses the output array entirely, so it never contends for an index.
    original = jnp.arange(present.size, dtype=jnp.int32)
    destination = jnp.where(present.ravel(), (offsets[..., None] + rank).ravel(),
                            capacity + original)
    result = jnp.zeros(capacity, jnp.int32)
    return result.at[destination].set(original, mode="drop", unique_indices=True)


def _compact(bank, geometry, owners, keep, initial, counts, capacity):
    """Read all participating owner and clue pairs together before merging.

    Args:
        bank: Shared original clue records.
        geometry: Observer geometry for all physical games.
        owners: Frozen inputs aligned with the flattened owner rows.
        keep: Original eligible groups in owner and chronological order.
        initial: Independent side reservations and empty permission fields.
        counts: Number of contributing original groups per owner.
        capacity: Static number of group calculations in this single pass.

    Returns:
        Finished owner facts in the original game, observer and owner order.
    """
    # Stable packing leaves each owner's groups contiguous and chronological.
    # The caller has proved they all fit. No per-owner limit is imposed.
    ends = jnp.cumsum(counts)
    flat = _locations(keep, ends - counts, capacity)
    selected, groups = flat >> 6, flat & 63
    inputs = jax.tree.map(lambda value: value[selected], owners)
    facts = jax.vmap(partial(_read, bank, geometry))(inputs, groups)

    def project(owner, start, begin, end):
        """Reduce an owner's contiguous group results in original order.

        Args:
            owner: Current owner's immutable premises.
            start: Independent side reservations and initial permissions.
            begin: Offset of this owner's first participating group.
            end: Offset after this owner's final participating group.

        Returns:
            Completed facts after this owner's original clues.
        """
        def visit(position, current):
            """Apply the next prepared group's permission and proof updates."""
            # The original ID still reads exactly its own receiver touches.
            added = jax.tree.map(lambda value: value[position], facts)
            return _merge(bank, owner, groups[position], current, added)

        # Zero-length ranges leave only side contributions in the result.
        result = jax.lax.fori_loop(begin, end, visit, start)
        return scope_records._finish_projection(result, True, True)

    return jax.vmap(project)(owners, initial, ends - counts, ends)


def project(context, bank, targets, visible):
    """Choose one full parallel projection for the entire physical batch.

    Args:
        context: All prepared owner scopes from the same physical boundary.
        bank: Original clue groups shared across the owner jobs.
        targets: Current hand positions requested from each owner scope.
        visible: Visible-copy source words and dependencies.

    Returns:
        Original facts with game, observer and owner axes restored.
    """
    # Share geometry across owner calculations before flattening only the
    # small immutable inputs and the two-dimensional group membership mask.
    shape = context.support.shape[:-1]
    games = jnp.broadcast_to(jnp.arange(shape[0])[:, None], shape[:2])
    prepare = partial(_prepare, bank, context.geometry)
    per_observer = jax.vmap(prepare, in_axes=(None, None, 0, 0, 0, 0, 0, 0))
    fields = jax.vmap(jax.vmap(per_observer))(
        games, context.observer_ids, context.support, context.dependencies,
        context.inputs, context.sources, visible, targets)
    owners, keep, initial = jax.tree.map(
        lambda value: value.reshape((-1,) + value.shape[3:]), fields)

    # One scalar choice serves all games. No game has to wait for a second
    # batch and a longer-than-average history can use any unclaimed capacity.
    counts = jax.lax.population_count(keep).sum(-1, dtype=jnp.int32)
    capacity = (25 * counts.size + 31) // 32
    args = bank, context.geometry, owners, keep, initial
    result = jax.lax.cond(
        counts.sum() <= capacity,
        partial(_compact, *args, counts, capacity),
        partial(_dense, *args))
    return jax.tree.map(lambda value: value.reshape(shape + value.shape[1:]), result)
