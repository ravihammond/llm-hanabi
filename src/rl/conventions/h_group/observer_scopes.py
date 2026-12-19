"""Share one immutable observer bank across its independent modeled owners."""

from typing import NamedTuple

import jax
import jax.numpy as jnp

from . import record_geometry
from . import clue_sources, hsm_types, projection_batch, provenance, scope_records, storage, workers


class ObserverBank(NamedTuple):
    """Retain only the original record fields read by numerical scopes."""

    count: jax.Array
    play_routes: object
    save_routes: object
    focus_card_ids: jax.Array
    accepted: jax.Array
    side_reserved_masks: jax.Array
    side_reserved_dependencies: jax.Array
    interpreted: jax.Array
    unresolved_focus_masks: jax.Array
    belief_retired: jax.Array
    touch_belief_masks: jax.Array
    touch_masks: jax.Array
    touch_strength: jax.Array
    giver: jax.Array
    target: jax.Array
    touched_card_ids: jax.Array


def live_relations(geometry, clues, observer_ids, held):
    """Keep held original supplier relations using the prepared stage flags.

    Args:
        geometry: Shared card positions, original membership and answer flags.
        clues: Original accepted records, including all five candidate slots.
        observer_ids: Actual observer seats for every requested column.
        held: Stable membership words for each physical game.

    Returns:
        Whether each observer retains any original supplier relation.
    """
    # Bit five denotes an answer by an enabled original, which is stricter
    # than retiring a duty or releasing a corrected premise.
    index = jnp.arange(observer_ids.shape[0])[:, None], observer_ids
    if getattr(geometry, "retained", None) is not None:
        # The index program read every enabled ID, including the fifth slot.
        live = jnp.arange(geometry.retained.shape[-1]) < jnp.max(clues.count)
        return jnp.any(clues.accepted[index] & geometry.retained & live, -1)
    flags = geometry.routes.flags
    routes = geometry.program
    present = (flags & hsm_types.CANDIDATE_MEMBERSHIP_MASK) != 0
    if geometry.routes.positions.shape[-1] == 4:
        # The compact execution frame uses four attempts. The fifth original
        # still counts towards retention in hand-constructed histories.
        fifth = clues.play_routes.candidate_ids[..., 4][index]
        enabled = (routes.candidate_enabled & jnp.uint8(16)) != 0
        present |= enabled & provenance.intersects(
            provenance.card_bits(fifth), held[:, None, None, None, None, :])
    pending = (flags & jnp.uint8(32)) == 0
    named = (routes.stage_roles != 0) & routes.alive[..., None]
    retained = jnp.any(present & pending & named, axis=(-1, -2))
    live = jnp.arange(retained.shape[-1]) < jnp.max(clues.count)
    return jnp.any(clues.accepted[index] & retained & live, -1)


def needed_owners(changes, state, initial, observers, giver, physical, geometry, retained):
    """Keep the original readers needed after a prospective response.

    Args:
        changes: Observer changes and requested games in the shared queue.
        state: Committed owner hands and original records after a response.
        initial: Original raw domains intersected with physical knowledge.
        observers: Actual reader seat at each game and observer position.
        giver: Current acting seat for each game.
        physical: Games whose literal frames all remained feasible.
        geometry: Prepared reader positions and original membership flags.
        retained: Observers with current factual assumptions.

    Returns:
        Original scopes still requiring support or supplier calculations.
    """
    # Every owner may supply a Prompt. A proof grows only when its card loses
    # possibilities, so unchanged final hands still have their initial proofs.
    changed, active = changes
    owners = jnp.arange(initial.shape[2])
    ready = state.ready
    need = jnp.any(initial != ready.support_masks, -1) | ready.simplified

    # Each observer borrows the giver's hidden reader for original suppliers.
    # Every target reader is independently recomputed after the new clue.
    own = owners == observers[..., None]
    need |= ~own & (owners == giver[:, None, None])

    # In SELF, a visible card starts as a singleton. Any loss there would
    # have simplified the scope. An unchanged hand thus fixes every word and
    # proof at all four stages. Only an unanswered supplier can add a packet.
    accepted = state.clues.accepted
    geometry = record_geometry.unpack_geometry(geometry)
    routes = geometry.program
    flags = geometry.routes.flags
    present = (flags & hsm_types.CANDIDATE_MEMBERSHIP_MASK) != 0
    pending = present & ((flags & (1 << hsm_types.MAX_CANDIDATES)) == 0)
    eligible = routes.alive & routes.evidence_allowed & accepted[..., None]
    suppliers = eligible & jnp.any(pending & (routes.stage_roles != 0), axis=-1)
    must_read = jnp.any(suppliers, axis=(-2, -1))

    # A discarded old assumption can also produce raw final support after
    # different temporary stages. Keep those readers on the ordinary path.
    must_read |= ~retained & jnp.any(accepted, -1)
    need |= own & must_read[..., None]
    need &= active[:, None, None]
    need |= changed[..., None] | ~physical[:, None, None]
    return need


def advance_needed(advance, needed, words, proof, inputs, bank, games, seats,
                   geometry):
    """Gather requested numerical owners while leaving original records in place.

    Args:
        advance: Shared batched scope mapper for ordinary and compact jobs.
        needed: Required foreign readers, or None for an ordinary boundary.
        words: Current numerical identity words for every foreign scope.
        proof: Dependencies behind each word.
        inputs: Immutable scope premises.
        bank: Full original clue records, shared across selected jobs.
        games: Actual game indices for the numerical scopes.
        seats: Actual observer seats for the numerical scopes.
        geometry: Original prepared positions, shared across selected jobs.

    Returns:
        Updated domains, evidence and supplier packets in original scope order.
    """
    # An ordinary boundary or busy queue still uses the existing parallel pass.
    def complete():
        """Advance every requested game and owner in a single parallel pass."""
        # Keep direct owner sharing when all scopes are needed.
        return advance(scope_records.advance, words, proof, inputs, bank,
                       games, seats, geometry)

    if needed is None:
        return complete()
    width = words.shape[0] * words.shape[1]

    def compact():
        """Run the same number of jobs as a single SELF wave."""
        # Only compact numerical fields. All record reads still address the
        # original game and observer directly, even for the final padded jobs.
        positions = jnp.nonzero(needed.reshape(-1), size=width, fill_value=needed.size)[0]
        padding = jnp.minimum(positions[0], needed.size - 1)
        kept = jnp.where(positions < needed.size, positions, padding)

        def select(values):
            """Gather one numerical field by its original scope number."""
            # All trailing card dimensions are preserved.
            return values.reshape((needed.size,) + values.shape[3:])[kept]

        def restore(values):
            """Return compact results to the same scope coordinates."""
            # Padding writes past the end and cannot replace a real result.
            flat = jnp.zeros((needed.size,) + values.shape[1:], values.dtype)
            result = flat.at[positions].set(values, mode="drop")
            return result.reshape(needed.shape + values.shape[1:])

        current = advance(scope_records.advance, select(words), select(proof),
                          jax.tree.map(select, inputs), bank, select(games),
                          select(seats), geometry)
        domains, evidence, sources = jax.tree.map(restore, current)
        return (jnp.where(needed[..., None], domains, words),
                jnp.where(needed[..., None, None], evidence, proof), sources)

    return jax.lax.cond(jnp.sum(needed) <= width, compact, complete)


def select_bank(bank, game, observer):
    """Gather one observer once before mapping its separate owner scopes.

    Args:
        bank: Immutable original clue records for the current games.
        game: Original game index for this worker.
        observer: Actual observer seat whose original records this worker
            reads.

    Returns:
        A temporary bank with singleton game and observer axes.
    """

    # The singleton axes preserve the existing scalar scope program's bank
    # interface. Its local indices are zero; every scope premise stays original.
    def select(value):
        """Keep this observer's original group axis and trailing fields.

        Args:
            value: One original record field indexed by game and observer.

        Returns:
            This observer's field with its original group axis intact.
        """
        # Select the real reader first, then give the scalar kernels local zero
        # indices without changing the original group order.
        return value[game, observer][None, None]

    fields = (
        bank.play_routes,
        bank.save_routes,
        bank.focus_card_ids,
        bank.accepted,
        bank.side_reserved_masks,
        bank.side_reserved_dependencies,
        bank.interpreted,
        bank.unresolved_focus_masks,
        bank.belief_retired,
        bank.touch_belief_masks,
        bank.touch_masks,
        bank.touch_strength,
    )
    shared = (bank.giver, bank.target, bank.touched_card_ids)
    return ObserverBank(bank.count[game][None], *jax.tree.map(select, fields),
                        *(value[game][None] for value in shared))


def select_geometry(geometry, game, observer):
    """Keep immutable metadata unmapped across this observer's owners.

    Args:
        geometry: Optional prepared original-card positions and route metadata.
        game: Original game index for this worker.
        observer: Actual observer seat whose original records this worker
            reads.

    Returns:
        Selected metadata with singleton axes, or None for generic callers.
    """
    # A full observer profile uses real seat columns. An actor-only profile
    # has just column zero, even when the actor sits elsewhere.
    if geometry is None:
        return None
    column = observer if geometry.focus_position.shape[1] > 1 else 0
    return jax.tree.map(lambda value: value[game, column][None, None], geometry,
                        is_leaf=record_geometry.original_field)


def map_owners(
    operation, support, proof, inputs, bank, games, observers, geometry
):
    """Map unchanged scope kernels with one bank gather per observer.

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
        Scope results with the original game, observer, and owner axes.
    """
    # This entry point receives [game, observer, owner, ...] scopes, with the
    # game/observer indices constant across the owner axis by construction.
    prefix, owners = support.shape[:-2], support.shape[-2]
    hand = support.shape[-1] // bank.accepted.shape[1]
    fields = (support, proof, *inputs)
    queued = [
        value.reshape((-1,) + value.shape[len(prefix) :]) for value in fields
    ]
    selected_games = games[..., 0].reshape(-1)
    selected_observers = observers[..., 0].reshape(-1)

    def run(words, evidence, game, observer, *values):
        """Close independent owners while capturing their one original bank.

        Args:
            words: Current identity words in the declared scope or queue layout.
            evidence: Original-card dependencies aligned with the current
                support.
            game: Original game index for this worker.
            observer: Actual observer seat whose original records this worker
                reads.
            *values: Immutable scope fields retaining the independent owner
                axis.

        Returns:
            The operation results for this observer's independent owners.
        """
        # All owners of this observer read the same immutable record bank.
        # Capture it before mapping their separate support calculations.
        local_bank = select_bank(bank, game, observer)
        local_geometry = select_geometry(geometry, game, observer)

        def owner(current, dependencies, *premises):
            """Retain exactly the scalar producer's scope and closure profile.

            Args:
                current: Current support for this modeled owner.
                dependencies: Evidence behind those current support words.
                *premises: The original immutable ScopeInputs fields for this
                    owner.

            Returns:
                The unchanged scalar result for one original owner scope.
            """
            # Rebuild this owner's premises and carry only its declared
            # concealed
            # cards; visible cards remain available through the unchanged scope.
            scope = scope_records.ScopeInputs(*premises)
            indices = jnp.nonzero(
                scope.hidden, size=2 * hand, fill_value=scope.cards.shape[0]
            )[0]
            return operation(
                current,
                dependencies,
                local_bank,
                0,
                0,
                scope,
                closure_indices=indices,
                geometry=local_geometry,
            )

        return jax.vmap(owner)(words, evidence, *values)

    result = workers.map_batches(
        jax.vmap(run),
        queued[0],
        queued[1],
        selected_games,
        selected_observers,
        *queued[2:],
        width=128 // owners
    )
    return jax.tree.map(
        lambda value: value.reshape(prefix + value.shape[1:]), result
    )


def project(context, bank, *, diagnostics, include_guarantees, owner_only,
            include_receivers=False, visible_sources=None, query=None):
    """Project every original owner while reading its observer's bank once.

    Args:
        context: Prepared original support, sources, and observer-specific
            premises.
        bank: Immutable original clue records for the current games.
        diagnostics: Static request for complete display roles and condition
            pairs.
        include_guarantees: Whether to return shared supplier reservation
            packets.
        owner_only: Whether the numerical output needs only each owner hand.
        include_receivers: Append rejected-clue beliefs in the same group visit.
        visible_sources: Optional final source words and dependencies for
            guarantee qualification, separate from original role sources.

    Returns:
        Role and condition fields, plus guarantees when requested.
    """
    # Keep the owner axis inside each observer job. If only hand answers are
    # needed, choose those positions before the role calculation begins.
    shape = context.support.shape
    prefix, owners, cards = shape[:2], shape[2], shape[3]
    hand = cards // owners
    fields = (context.support, context.dependencies,
              *context.inputs, *context.sources)
    # Extra source evidence reaches only the existing guarantee projection.
    # Role and diagnostic readers keep their original source packet unchanged.
    if diagnostics or not include_guarantees:
        visible_sources = None
    if visible_sources is not None:
        fields += visible_sources
    if owner_only:
        targets = jnp.arange(owners)[:, None] * hand + jnp.arange(hand)
        fields += (jnp.broadcast_to(targets[None, None], shape[:-1] + (hand,)),)
        # Compact training records retain the same proof channels when a
        # small set of changed observers needs its decisions refreshed.
        from . import requested_owner
        shared = storage.packed(bank) or (
            shape[0] > 128 and bank.accepted.shape[-1] == hsm_types.MAX_CLUES)
        if (workers.parallel_tiles() and shared and requested_owner.all_hands(context.support, context.geometry)
                and visible_sources is not None and include_receivers
                and context.geometry is not None and context.geometry.program is not None):
            return projection_batch.project(context, bank, fields[-1], visible_sources, query)
    queued = [value.reshape((-1,) + value.shape[2:]) for value in fields]
    games = jnp.broadcast_to(jnp.arange(shape[0])[:, None], prefix).reshape(-1)
    observers = context.observer_ids.reshape(-1)

    def run(support, proof, game, observer, *values):
        """Capture original records outside every owner's law calculation.

        Args:
            support: Current convention-supported identity words for each scope
                card.
            proof: Original-card dependencies behind the current support words.
            game: Original game index for this worker.
            observer: Actual observer seat whose original records this worker
                reads.
            *values: Scope premises, original sources, optional visible sources
                and optional owner-card positions.

        Returns:
            Projected fields for every owner of this original observer.
        """
        # Select this observer's original records once, then let each owner read
        # them alongside its own support and source evidence.
        local_bank = select_bank(bank, game, observer)
        geometry = select_geometry(context.geometry, game, observer)

        def owner(words, evidence, *premises):
            """Preserve the existing requested output and hidden-card profiles.

            Args:
                words: Current identity words in the declared scope or queue
                    layout.
                evidence: Original-card dependencies aligned with the current
                    support.
                *premises: Scope inputs, original source certificates, optional
                    visible sources and optional target positions.

            Returns:
                The requested role, condition, and optional guarantee fields.
            """
            # Reassemble the owner's aligned premises and certificates before
            # asking
            # the same role producer for the requested output profile.
            inputs = scope_records.ScopeInputs(*premises[:13])
            sources = clue_sources.SourceProofs(*premises[13:17])
            visible = premises[17:19] if visible_sources is not None else None
            indices = jnp.nonzero(
                inputs.hidden, size=2 * hand, fill_value=cards)[0]
            return scope_records.project_clues(
                words, evidence, sources, local_bank, 0, 0, inputs,
                diagnostics=diagnostics, include_guarantees=include_guarantees,
                target_indices=premises[-1] if owner_only else None,
                closure_indices=indices, geometry=geometry,
                include_receivers=include_receivers, visible_sources=visible)

        return jax.vmap(owner)(support, proof, *values)

    result = workers.map_batches(
        jax.vmap(run), queued[0], queued[1], games, observers, *queued[2:],
        width=128 // owners)
    return jax.tree.map(
        lambda value: value.reshape(prefix + value.shape[1:]), result)
