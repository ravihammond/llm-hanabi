"""Evaluate independent owner and clue laws in one bounded parallel batch."""

from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp

from . import provenance, role_projection, scope_records, storage


# A longer owner history still takes the complete original walk.
_MERGE_WIDTH = 12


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
    settled: jax.Array | None = None


def _schedule(initial, bank, index, scope, targets, reservations, touches):
    """Schedule side groups in their original order beside the role queue.

    Args:
        initial: Empty projection that will be initialized by the GPU.
        bank: Original observer records.
        index: Current physical game and observer.
        scope: Immutable owner information.
        targets: Requested hand positions.
        reservations: Qualifying original side proofs.
        touches: Independent side readings outside the law walk.

    Returns:
        Two chronological membership words for each independent channel.
    """
    # A side group can contribute to both channels. Both are retained.
    del initial, scope, targets
    count = bank.count[index[0]]
    return tuple(scope_records.group_order(count, flags)[0]
                 for flags in (reservations, touches))


def _owner_slots(scope, targets, observer):
    """Keep fixed hand offsets throughout the five-seat owner projection.

    Args:
        scope: Current hidden-card flags, excluding empty physical slots.
        targets: The modeled owner's four consecutive physical positions.
        observer: Observer seat whose own cards may also be concealed.

    Returns:
        Eight hand positions padded with the existing missing-card sentinel.
    """
    # Match the four deduction rounds exactly. SELF has no second concealed
    # hand, and a missing card cannot move another supplier to its old slot.
    outer = observer * 4 + jnp.arange(4)
    concealed = scope.hidden[outer] & ~scope.owned[outer]
    first = jnp.where(scope.hidden[targets], targets, scope.cards.size)
    second = jnp.where(concealed, outer, scope.cards.size)
    return jnp.concatenate((first, second))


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
    owner = Owner(game, observer, support, proof, scope, targets, None, None, None)
    packed = _owner_program(bank, geometry, owner)
    if packed and geometry.projections is not None:
        # One warp already has every physical premise needed to qualify this
        # owner and to prepare all three chronological membership words.
        return owner, (sources, visible), None
    original = scope_records.window_readers(support, sources, scope)
    qualified = role_projection._group_supplier_inputs(proof, sources, scope, visible)
    owner = owner._replace(original=original, qualified=qualified)
    if packed:
        indices = _owner_slots(scope, targets, observer)
    else:
        indices = jnp.nonzero(scope.hidden, size=2 * targets.size, fill_value=support.size)[0]
    closure = scope_records._closure_geometry(support, scope, indices)
    owner = owner._replace(closure=closure)
    collect = _schedule if packed else scope_records._collect_sides
    initial = scope_records._empty_projection(targets.shape, False, True, True)
    eligible, initial, _ = scope_records._projection_plan(
        bank, geometry, game, observer, scope, True, True,
        support, closure, targets, initial, collect_sides=collect)
    order, _ = scope_records.group_order(bank.count[game], eligible)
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


def _receiver(bank, owner, group, receiver):
    """Compute one group's independent receiver contributions.

    Args:
        bank: Shared original clue records.
        owner: Frozen observer and modeled owner for this group.
        group: Original group index for this observer.
        receiver: Group play facts, compatible readings and factual acceptance.

    Returns:
        Allowed side identities, accepted focus permissions and local beliefs.
    """
    # Starting from no earlier reading exposes the exact nonempty domains
    # and side contributions this group adds to the chronological carry.
    empty = scope_records._empty_projection(owner.targets.shape, False, True, True)
    plays, possible, accepted = receiver
    return scope_records._receiver_permissions(
        empty, plays, possible, bank, (owner.game, owner.observer, group),
        owner.scope, owner.targets, accepted)


def _roles(laws, focuses):
    """Remove just the responses superseded by later focused Plays.

    Args:
        laws: Original per-group roles, readiness and conditions in order.
        focuses: Hand positions that are each original clue's focus.

    Returns:
        Final owner roles, readiness and conditions.
    """
    # A replacement clears only older Prompt and Finesse entries. The
    # exclusive suffix leaves this group's own new response fields intact.
    roles, ready, conditions = laws
    replaced = jnp.where(focuses, roles[..., 0], 0)
    suffix = jax.lax.associative_scan(jnp.bitwise_or, replaced, reverse=True)
    later = jnp.concatenate((suffix[1:], jnp.zeros_like(suffix[:1])))

    def combine(words):
        """Apply the suffix veto only to the two response columns.

        Args:
            words: Role or readiness words in the original clue order.

        Returns:
            Accumulated words with superseded responses removed.
        """
        # Every other named role simply accumulates across groups.
        columns = jnp.arange(words.shape[-1])
        response = (columns == 1) | (columns == 2)
        veto = jnp.where(response, later[..., None], 0)
        return provenance.union(words & ~veto, 0)

    return combine(roles), combine(ready), conditions.any(0)


def _certificate(words, evidence):
    """Choose the earliest least-dependent proof for each claimed identity.

    Args:
        words: Independent useful guarantees in original clue order.
        evidence: Each group's original pair of proof words.

    Returns:
        Covered identities and the same per-identity proofs as the ordered walk.
    """
    # A real proof names at most fifty cards. Padding and unclaimed identities
    # can never displace a real proof, and argmin keeps the first equal cost.
    bits = jnp.uint32(1) << jnp.arange(25, dtype=jnp.uint32)
    present = (words[:, None] & bits) != 0
    costs = jax.lax.population_count(evidence).sum(-1)
    selected = jnp.argmin(jnp.where(present, costs[:, None], 65), axis=0)
    proof = jnp.where(present.any(0)[:, None], evidence[selected], 0)
    return provenance.union(words, 0), proof


def _beliefs(base, local):
    """Intersect receiver readings and retain the latest applicable permission.

    Args:
        base: Initial receiver facts including independent side beliefs.
        local: Separate group receiver contributions for this owner.

    Returns:
        Receiver fields after every chronological interpretation.
    """
    # A nonempty local domain marks exactly the groups that supplied a
    # reading. An empty intersection permanently withdraws that card.
    words = local.focus_domains
    here = words != 0
    excluded = provenance.union(jnp.where(here, ~words, 0), 0)
    domains = jnp.where(here.any(0), ~excluded, 0)
    withdrawn = here.any(0) & (domains == 0)
    roles = provenance.union(local.focus_roles, 0) & domains[:, None]

    # The last reading replaces the preceding focus permission. Its already
    # restricted identities can only narrow as further readings intersect.
    positions = jnp.arange(words.shape[0])[:, None]
    last = jnp.max(jnp.where(here, positions, 0), axis=0)
    slots = jnp.arange(words.shape[1])
    plays = jax.tree.map(lambda value: value[last, slots], local.focus_plays)
    return base.replace(
        focus_domains=domains, focus_roles=roles, withdrawn=withdrawn,
        focus_plays=plays.restrict(domains),
        side_beliefs=base.side_beliefs | provenance.union(local.side_beliefs, 0),
        side_exclusions=provenance.union(local.side_exclusions, 0))


def _reduce(fields, initial, start, count):
    """Combine the bounded facts of one owner without a chronological loop.

    Args:
        fields: Packed immutable contributions for all active owner groups.
        initial: This owner's independent side facts before reading any lanes.
        start: First group position for this owner in the packed arrays.
        count: Number of this owner's participating groups.

    Returns:
        The same completed owner projection as the original ordered walk.
    """
    # Positions outside this owner's contiguous slice contribute zero words.
    offsets = jnp.arange(_MERGE_WIDTH)
    valid = offsets < count
    positions = jnp.where(valid, start + offsets, 0)

    def select(values):
        """Gather the original ordered terms and neutralize every padded row.

        Args:
            values: One field of every participating group's projection.

        Returns:
            This owner's chronological slice with zero padding.
        """
        # Keep the original field shape after the compact group axis.
        use = valid.reshape(valid.shape + (1,) * (values.ndim - 1))
        return jnp.where(use, values[positions], jnp.zeros((), values.dtype))

    laws, focuses, proofs, permissions = jax.tree.map(select, fields)
    allowed, accepted, local = permissions
    result = _roles(laws, focuses) + _certificate(*proofs) + initial[5:7]
    allowed = initial[-3] | provenance.union(allowed, 0)
    accepted = jax.tree.map(lambda value: provenance.union(value, 0), accepted)
    result += allowed, accepted, _beliefs(initial[-1], local)
    return scope_records._finish_projection(result, True, True)


def _owner_program(bank, geometry, owners):
    """Recognize the prepared five-player layout supported by the GPU kernel.

    Args:
        bank: Immutable physical clue records.
        geometry: Prepared observer views, or None for direct callers.
        owners: Full-card reader frames and current hand targets.

    Returns:
        Whether the owner program can read every field in its original layout.
    """
    # Other hand sizes and original candidate layouts retain the generic walk.
    return (storage.packed(bank) and geometry is not None
            and geometry.program is not None and geometry.waits is not None
            and geometry.routes.wait_masks is not None
            and geometry.focus_position.shape[1] == bank.accepted.shape[1]
            and geometry.routes.positions.shape[-3:] == (5, 4, 4)
            and bank.touched_card_ids.shape[-1] == 4
            and owners.targets.shape[-1] == 4 and owners.support.shape[-1] == 20)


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
    # The caller has proved that all groups fit both static workspace bounds.
    ends = jnp.cumsum(counts)
    flat = _locations(keep, ends - counts, capacity)
    selected, groups = flat >> 6, flat & 63
    inputs = jax.tree.map(lambda value: value[selected], owners)
    laws, focuses, proofs, receiver = jax.vmap(partial(_read, bank, geometry))(inputs, groups)
    permissions = jax.vmap(partial(_receiver, bank))(inputs, groups, receiver)
    fields = laws, focuses, proofs[:2], permissions
    return jax.vmap(partial(_reduce, fields))(initial, ends - counts, counts)


def project(context, bank, targets, visible, query=None):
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
    if query is not None:
        from . import requested_owner
        owners, keep, initial = requested_owner.layout(context, targets, visible)
    else:
        fields = jax.vmap(jax.vmap(per_observer))(
            games, context.observer_ids, context.support, context.dependencies,
            context.inputs, context.sources, visible, targets)
        owners, keep, initial = jax.tree.map(
            lambda value: value.reshape((-1,) + value.shape[3:]), fields)

    # One scalar choice serves all games. No game has to wait for a second
    # batch and a longer-than-average history can use any unclaimed capacity.
    if initial is None:
        from . import projection_gate
        owners, keep, initial, counts = projection_gate.plan(
            bank, context.geometry, owners, keep, query)
    else:
        counts = jax.lax.population_count(keep).sum(-1, dtype=jnp.int32)
    if _owner_program(bank, context.geometry, owners):
        # Every owner can finish its own original ledger within one program.
        # No packed lane workspace, padding, scatter or overflow pass is needed.
        from . import owner_kernel, scope_recovery

        result = owner_kernel.project(
            bank, context.geometry, owners, initial, keep, counts, context.feasible.ravel(),
            query, scope_recovery.withheld(context).ravel() if query is not None else None)
        return jax.tree.map(lambda value: value.reshape(shape + value.shape[1:]), result)

    capacity = (25 * counts.size + 31) // 32
    args = bank, context.geometry, owners, keep, initial
    result = jax.lax.cond(
        (counts.sum() <= capacity) & (counts.max() <= _MERGE_WIDTH),
        partial(_compact, *args, counts, capacity),
        partial(_dense, *args))
    return jax.tree.map(lambda value: value.reshape(shape + value.shape[1:]), result)
