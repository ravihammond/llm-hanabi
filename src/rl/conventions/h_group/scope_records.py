"""Read accepted groups in chronology inside one temporary numerical scope."""

from typing import NamedTuple

import jax
import jax.numpy as jnp

from . import (
    clue_sources,
    duplicates,
    hsm_types,
    lane_closure,
    provenance,
    receiver_projection,
    record_geometry,
    role_projection,
    storage,
    support_lanes,
    support_rules,
)
from . import lane_compact, lane_stages, workers


class ScopeInputs(NamedTuple):
    """Collect immutable premises for a single observer and modeled owner."""

    cards: jax.Array
    revealed: jax.Array
    raw: jax.Array
    ground: jax.Array
    positive: jax.Array
    strong: jax.Array
    original_dependencies: jax.Array
    hidden: jax.Array
    owned: jax.Array
    capacity: jax.Array
    dead: jax.Array
    playable: jax.Array
    bits: jax.Array


def _admitted_routes(routes, admitted):
    """Select admitted alternatives without changing their original records.

    Args:
        routes: Native routes or their prepared numerical program.
        admitted: Whether this calculation may examine the group's alternatives.

    Returns:
        The same native or prepared operands with compatibility gated by admission.
    """
    # Prepared programs encode the same compatibility flag as native records.
    if hasattr(routes, "lane_words"):
        words = jnp.where(admitted, routes.lane_words,
                          routes.lane_words & jnp.uint16(0xFEFF))
        return routes._replace(lane_words=words)
    return routes.replace(alive=routes.alive & admitted)


def group_at(bank, game, observer, group, *, include_receivers=False):
    """Read one original group without broadcasting its bank over all scopes.

    Args:
        bank: Retained original clue groups, shared by independent numerical
            scopes.
        game: Original physical game index in the retained bank.
        observer: Actual observer seat whose retained meanings are being read.
        group: Original chronological clue-group index in the retained bank.
        include_receivers: Include rejected readings for compatibility checks,
            without admitting their factual consequences.

    Returns:
        Original Play routes, Save routes, focus ID and this observer's
        acceptance flag.
    """

    # Gathering inside a worker keeps the live route workspace bounded by tiles.
    def read(value):
        """Select the same original observer/group from each declared field.

        Args:
            value: One retained field whose leading axes are game, observer and
                group.

        Returns:
            The requested game/observer/group slice of this retained field.
        """

        # All route leaves share these three leading retained-record axes.
        return value[game, observer, group]

    # Only the final receiver projection also examines rejected readings.
    # Return factual acceptance separately so compatibility cannot create trust.
    accepted = bank.accepted[game, observer, group]
    admitted = accepted
    if include_receivers:
        admitted |= bank.interpreted[game, observer, group]
    return (
        _admitted_routes(jax.tree.map(read, bank.play_routes), admitted),
        _admitted_routes(jax.tree.map(read, bank.save_routes), admitted),
        bank.focus_card_ids[game, observer, group],
        accepted,
    )


def views(
    routes,
    saves,
    focus,
    support,
    proof,
    scope,
    lookup=None,
    closure_indices=None,
    geometry=None,
    closure_geometry=None,
):
    """Use one shared lane projection for support, roles and conditions.

    Args:
        routes: The original group's five retained Play alternatives.
        saves: The original group's five retained stage-free Save alternatives.
        focus: Original focus stable card ID, or -1 for an unused group.
        support: Current shared identity words [C] before this local deduction.
        proof: Original reader dependency pairs [C, 2] for the supplied words.
        scope: Immutable original premises for this observer and modeled owner.
        lookup: Optional stable-ID-to-position-plus-one table; zero means
            absent.
        closure_indices: Optional adjustable positions; C pads unused concealed
            slots.
        geometry: Optional immutable group geometry and complete original-reader
            metadata.
        closure_geometry: Optional shared capacities and fixed visible donors
            for this scope.

    Returns:
        The group's ten lane views in original Play-then-Save order.
    """

    # No consumer selects a convenient interpretation from another consumer.
    geometry = record_geometry.with_wait_sources(
        geometry, support, proof, focus, scope.playable)
    return support_lanes.group_views(
        routes,
        saves,
        focus,
        scope.cards,
        scope.revealed,
        support,
        proof,
        scope.strong,
        scope.hidden,
        scope.capacity,
        scope.dead,
        scope.playable,
        lookup,
        closure_indices,
        geometry,
        closure_geometry,
    )


def _closure_geometry(support, scope, indices):
    """Prepare capacities and fixed visible donors once per original group walk.

    Args:
        support: Current shared identity words [C] before this local deduction.
        scope: Immutable original premises for this observer and modeled owner.
        indices: Optional adjustable positions; None retains every current card
            position.

    Returns:
        Shared capacities and fixed visible donor facts for this entire group
        walk.
    """

    # Production indices cover every hidden card. All other occupied domains
    # are visible singleton-or-zero words. Chronological joins only accept a
    # changed nonempty subset, so these external words cannot change in a walk.
    # Generic component scopes include every position and have no externals.
    if indices is None:
        indices = jnp.arange(scope.cards.shape[0])
    return lane_closure.prepare(
        indices,
        scope.cards,
        support,
        scope.strong,
        scope.hidden,
        scope.capacity,
        scope.dead,
    )


def _reader_dependencies(routes, focus, proof, scope, geometry=None):
    """Retain the original readers responsible for a group's unary consequence.

    Args:
        routes: The original group's five retained Play alternatives.
        focus: Original focus stable card ID, or -1 for an unused group.
        proof: Original reader dependency pairs [C, 2] for the supplied words.
        scope: Immutable original premises for this observer and modeled owner.
        geometry: Optional immutable group geometry and complete original-reader
            metadata.

    Returns:
        The original focus and all retained reader dependencies needed by this
        group.
    """

    # A passed cursor changes response order but does not erase earlier
    # evidence.
    # Original membership is a two-word set; passed cursors remain readers just
    # as they did in the explicit candidate-by-current-card comparison.
    if geometry is None:
        positions = jnp.arange(routes.candidate_ids.shape[-1])
        enabled = ((routes.candidate_enabled[..., None] >> positions) & 1) != 0
        members = provenance.union(
            jnp.where(
                enabled[..., None],
                provenance.card_bits(routes.candidate_ids),
                0,
            ),
            (0, 1, 2),
        )
    else:
        members = geometry.reader_bits
    readers = provenance.intersects(scope.bits, members)
    readers |= (scope.cards == focus) & (focus >= 0)
    return provenance.card_bits(focus) | provenance.union(
        jnp.where(readers[:, None], proof, 0), 0
    )


def group_order(count, eligible):
    """List contributing groups in their original chronological order.

    Args:
        count: Number of clues recorded for this game.
        eligible: Flags for groups that could affect this calculation.

    Returns:
        Original indices and their used length, or packed GPU membership
        words with a missing length.
    """
    # Retain every eligible record. Padding never enters the chronological walk.
    keep = eligible & (jnp.arange(eligible.size) < count)
    if workers.parallel_tiles() and keep.size in (storage.GROUPS, hsm_types.MAX_CLUES):
        # Two words preserve every original position. Reading their lowest
        # remaining bit gives the exact chronological order without a scatter.
        bits = jnp.uint32(1) << jnp.arange(32, dtype=jnp.uint32)
        padded = jnp.pad(keep, (0, 64 - keep.size)).reshape(2, 32)
        packed = provenance.union(jnp.where(padded, bits, 0), -1)
        return packed, None
    return jnp.nonzero(keep, size=keep.size)[0], keep.sum(dtype=jnp.int32)


class _JoinOrder(NamedTuple):
    """Track every usable original and the subset with a mutable reader."""

    usable: jax.Array
    informative: jax.Array
    uncertain: jax.Array


class _ProofReaders(NamedTuple):
    """Hold original permissions until each proof walk sees its actual inputs."""

    count: jax.Array
    accepted: jax.Array
    groups: record_geometry.GroupGeometry


def _settled(support, closure):
    """Check whether repeating the existing lane closure can change any card.

    Args:
        support: Shared identity words just before the next chronological clue.
        closure: Prepared concealed positions and immutable visible donors.

    Returns:
        Whether a full physical and useful-copy pass leaves every word intact.
    """
    # A second sweep has exactly the same inputs when the first was inert.
    # Every uninformative lane then either returns those words or refutes itself.
    indices = jnp.minimum(closure.indices, support.size - 1)
    words = jnp.where(closure.valid, support[indices], 0)
    # Neither rule can restore a bit removed by the other. An unchanged
    # composition requires each rule to leave these input words intact.
    counted = lane_closure._count(words, closure.hidden, closure.capacity_words)
    useful, _ = lane_closure._strong(words, jnp.bool_(True), closure.strong, closure)
    return jnp.all((counted & useful) == words)


def supplier_focus(groups, scope, support):
    """Read each original focus from the supplier's actual visibility.

    Args:
        groups: One original group or all groups for an observer.
        scope: Immutable owner and outer-hand premises.
        support: Current card domains at this deduction stage.

    Returns:
        Focus identity words for deciding which suppliers remain possible.
    """
    # Only the modeled hand reads contextual support. The outer concealed
    # hand keeps its original restrictions and visible cards keep Grounded.
    concealed = jnp.where(scope.owned, support, scope.raw)
    view = jnp.where(scope.hidden, concealed, scope.ground)
    return record_geometry.focus_domain(groups, view)


def _proof_eligible(readers, scope, support, active_only):
    """Reject proofs that already have a counterexample at their own barrier.

    Args:
        readers: Original permissions and the group's prepared geometry.
        scope: Current reader's immutable visibility and physical facts.
        support: Exact inputs after joins or after ordinary supplier application.
        active_only: Whether the result can only exclude useful duplicates.

    Returns:
        Flags for groups that can contribute a proof.
    """
    # A join can resolve an apparent counterexample. Test the exact reader
    # used by group_proofs only after that reader has finished narrowing.
    groups = readers.groups
    masks = groups.readings
    possible = supplier_focus(groups, scope, support) & masks.possible
    candidates = masks.duties if active_only else masks.sources

    # Every compatible identity must admit a certificate. A compatible Save
    # or an identity without any eligible Play supplies an empty alternative.
    # Remaining groups still check every lane, including equal identities.
    keep = readers.accepted & (possible != 0) & ((possible & ~candidates) == 0)
    if active_only:
        # An active duty can matter only on a current singleton that could
        # remove one of at least two live identities from a strong card.
        # Keep all competing proofs of such a card, in the original order.
        live = support & ~scope.dead
        choices = scope.strong & (live != 0) & ~duplicates.singleton(live)
        useful = provenance.union(jnp.where(choices, live, 0), 0)
        donors = duplicates.singleton(support) & ((support & useful) != 0)
        bits = provenance.union(jnp.where(donors[:, None], scope.bits, 0), 0)
        keep &= (groups.focus_position >= 0)
        keep &= provenance.intersects(groups.supplier_bits, bits)
    return keep


def _proof_order(readers, scope, support, active_only):
    """Retain the same eligible proofs in chronological order.

    Args:
        readers: Original permissions and group positions.
        scope: Immutable owner premises.
        support: Current support after the preceding deduction.
        active_only: Whether to collect only useful-copy obligations.

    Returns:
        Ordered indices or two packed membership words.
    """
    # A packed proof and an ordered walk use exactly the same vetoes.
    keep = _proof_eligible(readers, scope, support, active_only)
    return group_order(readers.count, keep)


def _simple_focus(groups, support, focus):
    """Find groups with independent witnesses for every focus identity.

    Args:
        groups: Original geometry and stage-free focus identities.
        support: Words immediately after the physical and useful sweep.
        focus: Identity word for the original focus of every clue.

    Returns:
        Groups that leave settled domains intact until a new pair emerges.
    """
    # When every focus identity has a witness, no other alternative can take
    # those choices away. For a fixed focus one such witness is sufficient.
    complete = (focus & ~groups.readings.simple) == 0
    fixed = duplicates.singleton(focus)

    # A pinned identity removes at most itself from each other word. A card
    # starting with three choices stays uncertain, so no new count can
    # propagate unless another two-choice card shares the pinned identity.
    pairs = jnp.where(jax.lax.population_count(support) == 2, support, 0)
    once, twice = support_rules._repeated_donors(pairs)
    other = jnp.where(jax.lax.population_count(focus) == 2, twice, once)
    return complete & (fixed | ((focus & other) == 0))


def _reading_orders(count, accepted, groups, scope, support):
    """Select relevant original clues using the precomputed permission words.

    Args:
        count: Original clue count before compaction.
        accepted: Observer's admitted readings this round.
        groups: Prepared immutable alternatives and position words.
        scope: Owner visibility, physical premises and original card IDs.
        support: Latest identities, after the original count deduction.

    Returns:
        Chronological joins, supplier certificates and active duties.
    """
    # The current reader can only lose identities. Test all five original
    # alternatives with one intersection, without repeating their stage work.
    masks = groups.readings
    focus = record_geometry.focus_domain(groups, support)
    fixed = duplicates.singleton(focus)
    mutable = (support & (support - jnp.uint32(1))) != 0
    readers = provenance.union(jnp.where(mutable[:, None], scope.bits, 0), 0)
    alive = jnp.all((scope.cards < 0) | (support != 0))
    usable = accepted & alive & mutable.any()
    usable &= (focus & jnp.where(fixed, masks.direct, masks.possible)) != 0
    relevant = provenance.intersects(groups.supplier_bits, readers)
    informative = ~fixed | (relevant & ((focus & masks.writers) != 0))
    uncertain = informative & usable & ~_simple_focus(groups, support, focus)
    joins = _JoinOrder(group_order(count, usable)[0],
                       group_order(count, informative & usable)[0],
                       group_order(count, uncertain)[0])

    # Supplier proofs and active duties see different numerical domains.
    # Let each select its own order after its predecessors have finished.
    readers = _ProofReaders(count, accepted, groups)
    return joins, readers, readers


def _group_orders(bank, game, observer, geometry, support, scope, closure_indices):
    """Keep the original clue indices that can affect each deduction.

    Args:
        bank: Original clue records shared by all modeled owners.
        game: Game whose chronological records are being read.
        observer: Seat whose accepted interpretations govern this calculation.
        geometry: Prepared original positions and route operands, if available.
        support: Current support after the scope's initial count sweep.
        scope: Immutable premises for this reader.
        closure_indices: Concealed workspace positions, or None for full views.

    Returns:
        Separate orders for joins, historical certificates and current duties.
        Without prepared operands, each walk uses the complete original order.
    """
    # Direct callers can supply a bank without prepared group geometry.
    if geometry is None or geometry.program is None:
        return None, None, None
    groups = record_geometry.group_at(geometry, game, observer, slice(None))
    routes = groups.program
    accepted = bank.accepted[game, observer]
    count = bank.count[game]

    # An ordinary certificate requires an unanswered stage. A Prompt prefix
    # needs an unfinished stage, so an answer excludes both kinds of proof.
    flags = groups.routes.flags
    present = (flags & hsm_types.CANDIDATE_MEMBERSHIP_MASK) != 0
    answered = ((flags >> jnp.uint8(5)) & 1) != 0
    stages = present & ~answered & (routes.stage_roles != 0)
    qualified = routes.alive & routes.evidence_allowed
    compact = (workers.parallel_tiles() and closure_indices is not None
               and (accepted.size == hsm_types.MAX_CLUES or storage.packed(bank)))
    if compact:
        if groups.readings is None:
            # Small direct callers may have prepared position lookups by hand.
            saves = bank.save_routes.masks[game, observer]
            groups = groups._replace(readings=record_geometry.reading_masks(groups, saves))
        return _reading_orders(count, accepted, groups, scope, support)
    meanings = routes.alive.any(-1) | bank.save_routes.alive[game, observer].any(-1)
    joins = group_order(count, accepted & meanings)
    suppliers = jnp.any(qualified & stages.any(-1), axis=-1)

    # A duty can only exclude a live alternative from another strong card
    # while leaving that card at least one other live identity.
    active = stages & ~routes.done & ~routes.stage_retired
    duties = jnp.any(qualified & ~routes.retired & active.any(-1), axis=-1)
    duties &= groups.focus_position >= 0
    return (joins,
            group_order(count, accepted & suppliers),
            group_order(count, accepted & duties))


def _visit_packed(indices, operation, initial, *, informative=None, closure=None,
                  uncertain=None):
    """Consume the eligible original clues in order without a temporary list.

    Args:
        indices: Two membership words covering up to 64 original clues.
        operation: The existing chronological update for one eligible clue.
        initial: State before the first original clue.
        informative: Join positions that can restrict a card before closure.
        closure: Existing concealed-card premises for the chronological join.
        uncertain: Tighter reading order valid until a new pair appears.

    Returns:
        Final state after the last original clue.
    """
    def jump(low, high, current):
        """Skip only the inert prefix before the next informative clue.

        Args:
            low: Remaining original positions zero through 31.
            high: Remaining original positions 32 through 63.
            current: Latest identity and proof words or another group's carry.

        Returns:
            Membership starting at the next required group and unchanged carry.
        """
        # Proof and projection walks preserve all their own eligible groups.
        if informative is None:
            return low, high, current
        settled = _settled(current[0], closure)

        # For a nonzero word x, x | -x keeps its lowest bit and everything
        # above it. Zero clears the entire half. Keep every later clue since
        # a new focus or supplier restriction may restart ordinary propagation.
        required = informative
        if uncertain is not None:
            # Narrowing cannot invalidate the coverage of a simple focus.
            # Revert to the ordinary order if an earlier group introduced
            # a two-choice word that was absent from the original test.
            pairs = jax.lax.population_count(current[0]) == 2
            changed = (pairs & (current[0] != initial[0])).any()
            required = jnp.where(changed, informative, uncertain)
        first = low & required[0]
        second = high & required[1]
        low = jnp.where(settled, low & (first | -first), low)
        high = jnp.where(settled & (first == 0), high & (second | -second), high)
        return low, high, current

    def pending(carry):
        """Check whether any original clue remains in this scope."""
        # Other games can keep working after this reader runs out of clues.
        low, high, _ = carry
        return (low | high) != 0

    def consume(carry):
        """Read and clear the earliest membership bit before the next step."""
        # Empty readers receive a harmless placeholder under the outer vmap.
        low, high, current = carry
        first = low != 0
        word = jnp.where(first, low, high)
        offset = jnp.uint32(31) - jax.lax.clz((word & -word) | jnp.uint32(1))
        index = offset.astype(jnp.int32) + jnp.where(first, 0, 32)
        remaining = word & (word - jnp.uint32(1))
        return jump(jnp.where(first, remaining, low),
                    jnp.where(first, high, remaining), operation(index, current))

    start = jump(indices[0], indices[1], initial)
    return jax.lax.while_loop(pending, consume, start)[2]


def visit_groups(count, order, operation, initial):
    """Apply one deduction in the original order of the retained clues.

    Args:
        count: Number of original clues recorded in this game.
        order: Optional ordered index list and its used length.
        operation: Deduction consuming an original group index and prior result.
        initial: Result before the first clue.

    Returns:
        Accumulated result after the last eligible clue.
    """
    # Direct component calls can still supply a bank without prepared geometry.
    if order is None:
        return jax.lax.fori_loop(
            0, jnp.minimum(count, hsm_types.MAX_CLUES), operation, initial)
    indices, length = order
    if length is None:
        return _visit_packed(indices, operation, initial)

    def visit(position, current):
        """Read the original group at this position in the shorter walk.

        Args:
            position: Offset in the ordered list.
            current: Result from the preceding clues.

        Returns:
            Result after this original group.
        """
        # Both the record and its geometry must use the same original index.
        return operation(indices[position], current)

    return jax.lax.fori_loop(0, length, visit, initial)


def join_clues(support, proof, bank, game, observer, scope,
               closure_indices=None, geometry=None, *, order=None):
    """Meet each original group's union before reading the next clue group.

    Args:
        support: Current shared identity words [C] before this local deduction.
        proof: Original reader dependency pairs [C, 2] for the supplied words.
        bank: Retained original clue groups, shared by independent numerical
            scopes.
        game: Original physical game index in the retained bank.
        observer: Actual observer seat whose retained meanings are being read.
        scope: Immutable original premises for this observer and modeled owner.
        closure_indices: Optional adjustable positions; C pads unused concealed
            slots.
        geometry: Optional immutable group geometry and complete original-reader
            metadata.
        order: Optional original group indices and count for the join.

    Returns:
        Scope support and evidence after every accepted original group in
        chronological order.
    """

    # Alternatives join inside one group; independent groups never multiply.
    lookup = (support_lanes.current_positions(scope.cards)
              if geometry is None else None)
    closure_geometry = _closure_geometry(support, scope, closure_indices)
    compact = geometry is not None and closure_indices is not None
    stages = (lane_stages.prepare(closure_indices, scope.cards)
              if compact else None)

    def join(index, current):
        """Apply one chronological group's necessary unary consequences.

        Args:
            index: Original chronological clue-group index.
            current: Scope support words and their original reader dependencies.

        Returns:
            Support and proof after the current original group.
        """

        # An empty local interpretation supplies no fabricated contradiction
        # fix.
        words, evidence = current
        routes, saves, focus, accepted = group_at(bank, game, observer, index)
        group_geometry = record_geometry.group_at(
            geometry, game, observer, index)
        if group_geometry is not None and group_geometry.program is not None:
            # Prepared operands preserve original flags and all reader evidence.
            routes = _admitted_routes(group_geometry.program, accepted)
        dependency = _reader_dependencies(
            routes, focus, evidence, scope, group_geometry)
        if compact:
            group_geometry = record_geometry.with_wait_sources(
                group_geometry, words, evidence, focus, scope.playable)
            local = lane_compact.views(
                routes, saves, focus, scope.cards, scope.revealed, words,
                scope.playable, lookup, group_geometry, stages,
                closure_geometry)
            return lane_compact.meet(
                local, words, evidence, dependency, accepted, stages)
        local = views(routes, saves, focus, words, evidence, scope, lookup,
                      closure_indices, group_geometry, closure_geometry)
        possible = local.possible & accepted
        union = provenance.union(
            jnp.where(possible[:, None], local.domains, 0), 0)
        narrowed = words & union
        changed = possible.any() & (narrowed != 0) & (narrowed != words)
        return (jnp.where(changed, narrowed, words),
                evidence | jnp.where(changed[:, None], dependency, 0))

    if isinstance(order, _JoinOrder):
        return _visit_packed(order.usable, join, (support, proof),
                             informative=order.informative, closure=closure_geometry,
                             uncertain=order.uncertain)
    return visit_groups(bank.count[game], order, join, (support, proof))


def group_sources(bank, geometry, active_only, support, proof, scope, game,
                  observer, index, lookup=None):
    """Read a single certificate before comparing it with earlier proofs.

    Args:
        bank: Retained original clue records shared across owners.
        geometry: Optional positions and original reader flags.
        active_only: Whether to collect current useful duties only.
        support: Owner support after the preceding phase.
        proof: Evidence behind that same support.
        scope: Immutable premises for this reader.
        game: Original game in the retained clue bank.
        observer: Actual reader for these accepted interpretations.
        index: Chronological group number for this owner.
        lookup: Optional current positions for unprepared groups.

    Returns:
        Independent certificate candidates for this one original clue.
    """
    # Rejected groups cannot certify identities even if physical cards fit.
    routes, saves, focus, accepted = group_at(bank, game, observer, index)
    group_geometry = record_geometry.group_at(
        geometry, game, observer, index
    )
    if group_geometry is not None and group_geometry.program is not None:
        # Prepared operands preserve original flags and all reader evidence.
        routes = _admitted_routes(group_geometry.program, accepted)
    candidate = clue_sources.group_proofs(
        routes,
        saves,
        focus,
        scope.cards,
        scope.revealed,
        scope.raw,
        support,
        scope.ground,
        proof,
        scope.hidden,
        scope.owned,
        scope.original_dependencies,
        scope.playable,
        lookup,
        group_geometry,
        active_only=active_only,
    )
    return candidate._replace(masks=jnp.where(accepted, candidate.masks, 0))


def certify_clues(support, proof, bank, game, observer, scope, geometry=None,
                  *, active_only=False, order=None):
    """Collect independent supplier identities from the same retained records.

    Args:
        support: Current shared identity words [C] before this local deduction.
        proof: Original reader dependency pairs [C, 2] for the supplied words.
        bank: Retained original clue groups, shared by independent numerical
            scopes.
        game: Original physical game index in the retained bank.
        observer: Actual observer seat whose retained meanings are being read.
        scope: Immutable original premises for this observer and modeled owner.
        geometry: Optional immutable group geometry and complete original-reader
            metadata.
        active_only: Collect current useful duties in a separate proof pool.
        order: Fixed original positions or permissions for this proof walk.

    Returns:
        Independent supplier certificates selected across the chronological clue
        groups.
    """

    # Separate proofs may establish the same identity without sharing targets.
    if isinstance(order, _ProofReaders):
        order = _proof_order(order, scope, support, active_only)
    lookup = (
        support_lanes.current_positions(scope.cards)
        if geometry is None
        else None
    )

    def certify(index, current):
        """Keep each group's certificate under its own original readers.

        Args:
            index: Original chronological clue-group index.
            current: Independent supplier certificates retained from earlier
                groups.

        Returns:
            The earlier certificate packet after considering this accepted
            original group.
        """

        # The proof calculation reads no earlier group's candidate packet.
        candidate = group_sources(bank, geometry, active_only, support, proof,
                                  scope, game, observer, index, lookup)
        return clue_sources.choose(current, candidate)

    return visit_groups(
        bank.count[game], order, certify, clue_sources.empty(support.shape[0]))


# All preparation and candidate paths share this scalar scope program. Keeping
# its trace reusable avoids rebuilding the same group loops for every caller.
@jax.jit
def advance(
    support,
    proof,
    bank,
    game,
    observer,
    scope,
    closure_indices=None,
    geometry=None,
):
    """Apply the shared count, group and independent-certificate phase order.

    Args:
        support: Current shared identity words [C] before this local deduction.
        proof: Original reader dependency pairs [C, 2] for the supplied words.
        bank: Retained original clue groups, shared by independent numerical
            scopes.
        game: Original physical game index in the retained bank.
        observer: Actual observer seat whose retained meanings are being read.
        scope: Immutable original premises for this observer and modeled owner.
        closure_indices: Optional adjustable positions; C pads unused concealed
            slots.
        geometry: Optional immutable group geometry and complete original-reader
            metadata.

    Returns:
        Support, dependencies and independent supplier certificates for the next
        scope stage.
    """

    # A source certificate follows the group joins and remains separate
    # evidence.
    support, proof = support_rules.advance(
        support,
        proof,
        scope.strong,
        scope.hidden,
        scope.capacity,
        scope.dead,
        scope.bits,
    )
    return advance_counted(
        support, proof, bank, game, observer, scope, closure_indices, geometry)


@jax.jit
def advance_counted(support, proof, bank, game, observer, scope,
                    closure_indices=None, geometry=None):
    """Read the original meanings after one count and useful-copy sweep.

    Args:
        support: Identity words immediately after the count rules.
        proof: Dependencies after that same sweep.
        bank: Immutable original clue bank.
        game: Index of the original game.
        observer: Actual seat whose accepted meanings this reader uses.
        scope: Immutable physical and unary premises.
        closure_indices: Concealed card positions or None for full scopes.
        geometry: Prepared positions for the original clue groups, if available.

    Returns:
        Updated domains, dependencies and independent supplier certificates.
    """
    # The observer's eligibility lists are shared across every modeled owner.
    # Each owner still reads all sibling alternatives with its own premises.
    joins, suppliers, active = _group_orders(
        bank, game, observer, geometry, support, scope, closure_indices)
    support, proof = join_clues(
        support, proof, bank, game, observer, scope, closure_indices, geometry,
        order=joins)
    sources = certify_clues(
        support, proof, bank, game, observer, scope, geometry, order=suppliers)
    support, proof = clue_sources.apply(support, proof, sources)
    # Current duties and independently retained touch promises share the final
    # useful-copy refinement. Qualify each exclusion independently of its target.
    duties = certify_clues(
        support, proof, bank, game, observer, scope, geometry, active_only=True,
        order=active)
    support, proof = clue_sources.exclude_active_copies(
        support, proof, duties, scope.strong, scope.dead, scope.bits
    )
    return support, proof, sources


def window_readers(support, sources, scope):
    """Keep original outer-hidden response windows independent of SELF counts.

    Args:
        support: Current shared identity words [C] before this local deduction.
        sources: Independent original supplier certificates and their reader
            evidence.
        scope: Immutable original premises for this observer and modeled owner.

    Returns:
        Original conditional-window identity words with only permitted source
        restrictions.
    """

    # Established Play/Prompt identities may cross only permitted reader frames.
    outer = scope.hidden & ~scope.owned
    words = jnp.where(outer, scope.raw & scope.ground, support)
    concealed = provenance.union(
        jnp.where(scope.owned[:, None], scope.bits, 0), 0
    )
    safe = sources.established & ~provenance.intersects(
        sources.readers, concealed
    )
    return words & jnp.where(
        outer & safe, sources.masks, jnp.uint32((1 << 25) - 1)
    )


def _merge_projection(current, facts, bank, index, scope, targets, separate_sides):
    """Apply an already evaluated group's effects to the chronological carry.

    Args:
        current: Earlier laws, permissions and optional copy guarantees.
        facts: This group's independent role, condition and supplier facts.
        bank: Original records including side reservations and receiver clues.
        index: Physical game, observer seat and original group.
        scope: Existing card and visibility premises for this owner.
        targets: Requested hand positions, or None for all current cards.
        separate_sides: Whether independent side proofs are already complete.

    Returns:
        The original projection carry after exactly this group.
    """
    # Focus replacement and proof ties depend on original clue order. The
    # lane calculations that established these effects do not read that order.
    roles, focus_cards, certificate, receiver = facts
    result = _merge_group_roles(current, roles, focus_cards)
    if certificate is not None:
        word, evidence, active = certificate
        result += role_projection._merge_group_guarantee(current[3:5], word, evidence)
        if separate_sides:
            result += current[5:7]
        else:
            result += duplicates._merge_reserved_group(
                current[5:7], bank.side_reserved_masks[index],
                bank.side_reserved_dependencies[index], active, scope)
    if receiver is not None:
        plays, possible, accepted = receiver
        if targets is None:
            targets = jnp.arange(scope.cards.shape[0])
        result += _receiver_permissions(
            current, plays, possible, bank, index, scope, targets, accepted)
    return result


def _projection_premises(support, scope, closure, accepted, include_receivers):
    """Keep rejected readings separate from factual convention assumptions.

    Args:
        support: Current convention-supported identities for this owner view.
        scope: Its independent Grounded possibilities and public facts.
        closure: Already-prepared physical and useful-copy count premises.
        accepted: Whether the original clue supplies trusted factual evidence.
        include_receivers: Whether this projection also checks rejected readings.

    Returns:
        Identity words and count premises for the existing lane calculation.
    """
    # Pure factual projections have no rejected readings to check.
    if not include_receivers:
        return support, closure

    # Accepted clues keep their original readers. A rejected clue instead asks
    # whether its original connection still fits literal and physical facts;
    # it cannot borrow a useful-copy promise to make its interpretation true.
    words = jnp.where(accepted, support, scope.ground)
    closure = closure._replace(
        strong=closure.strong & accepted,
        external_once=jnp.where(accepted, closure.external_once, 0),
        external_twice=jnp.where(accepted, closure.external_twice, 0))
    return words, closure


def _merge_group_roles(previous, added, focus_cards):
    """Merge one clue's facts while replacing its older response labels.

    Args:
        previous: Accumulated roles, readiness and conditions from older clues.
        added: The current clue's roles, readiness and conditions.
        focus_cards: Which output cards are the current clue's original focus.

    Returns:
        Combined roles, readiness and conditions for the next original group.
    """
    # A newer focused Play replaces Prompt/Finesse labels on that card. Other
    # cards and identity alternatives keep their independently established roles.
    roles, ready, conditions = previous[:3]
    extra_roles, extra_ready, extra_conditions = added
    replaced = jnp.where(focus_cards, extra_roles[:, 0], 0)
    roles = roles.at[:, 1:3].set(roles[:, 1:3] & ~replaced[:, None])
    ready = ready.at[:, 1:3].set(ready[:, 1:3] & ~replaced[:, None])
    return roles | extra_roles, ready | extra_ready, conditions | extra_conditions


def _project_group(
    index, support, proof, bank, game, observer, scope, original,
    qualified, diagnostics, include_guarantees, lookup=None,
    target_indices=None, closure_indices=None, geometry=None,
    closure_geometry=None, include_receivers=False,
):
    """Read one group's laws and useful guarantees from the same local lanes.

    Args:
        index: Original chronological clue-group index.
        support: Current shared identity words [C] before this local deduction.
        proof: Original reader dependency pairs [C, 2] for the supplied words.
        bank: Retained original clue groups, shared by independent numerical
            scopes.
        game: Original physical game index in the retained bank.
        observer: Actual observer seat whose retained meanings are being read.
        scope: Immutable original premises for this observer and modeled owner.
        original: Original independently qualified conditional-window words.
        qualified: Original supplier qualifications prepared once for this
            scope.
        diagnostics: Static request for complete diagnostic role and condition
            words.
        include_guarantees: Static request for the private original-supplier
            guarantee packet.
        lookup: Optional stable-ID-to-position-plus-one table; zero means
            absent.
        target_indices: Optional current positions of the owner cards whose
            outputs are requested.
        closure_indices: Optional adjustable positions; C pads unused concealed
            slots.
        geometry: Optional immutable group geometry and complete original-reader
            metadata.
        closure_geometry: Optional shared capacities and fixed visible donors
            for this scope.
        include_receivers: Append alternative permissions and receiver beliefs.

    Returns:
        Independent laws, focus positions, optional guarantee evidence and
        receiver premises, ready for the original chronological reduction.
    """

    # Current compatibility and original stage lookup are shared by every law.
    routes, saves, focus, accepted = group_at(
        bank, game, observer, index, include_receivers=include_receivers)
    group_geometry = record_geometry.group_at(geometry, game, observer, index)
    words, closure = _projection_premises(
        support, scope, closure_geometry, accepted, include_receivers)
    local = views(routes, saves, focus, words, proof, scope, lookup,
                  closure_indices, group_geometry, closure)
    outer = scope.hidden & ~scope.owned & (scope.cards != focus)
    windows = jnp.where(outer[None], original[None], local.domains)
    possible = local.possible & accepted
    targets = (jnp.arange(support.shape[0]) if target_indices is None
               else target_indices)
    certificate = receiver = None
    if diagnostics:
        extra_roles, extra_ready = role_projection.group_diagnostics(
            routes, saves, focus, scope.cards, support, local.domains,
            possible, local.certified, windows, scope.playable)
    else:
        rows = role_projection._group_rows(
            routes, saves, focus, scope.cards, local.domains, local.possible,
            windows, scope.playable, target_indices, group_geometry)
        extra_roles, extra_ready = role_projection._laws_from_rows(
            rows[:2], scope.cards[targets] == focus, support[targets],
            local.domains[:, targets], possible)
        if include_guarantees:
            word, evidence = role_projection._group_guarantee(
                routes, saves, focus, possible, rows[2], qualified, scope, group_geometry)
            certificate = word, evidence, accepted & (routes.alive.any() | saves.alive.any())
    condition_operation = (role_projection.group_condition_words if diagnostics
                           else role_projection.group_conditions)
    extra_conditions = condition_operation(
        routes, saves, focus, scope.cards, support, local.domains, possible,
        windows, scope.dead, **({} if diagnostics else {
            "target_indices": target_indices, "geometry": group_geometry,
            "candidate_rows": rows[2]}))
    roles = extra_roles, extra_ready, extra_conditions
    if include_receivers:
        focus_plays = role_projection.focus_play_facts(
            routes, saves, rows[1], scope.cards[targets] == focus,
            local.domains[:, targets], local.possible, scope.playable, rows[3])
        receiver = focus_plays, local.possible, accepted
    return roles, scope.cards[targets] == focus, certificate, receiver


def _receiver_permissions(current, focus_plays, possible, bank, index, scope,
                          targets, accepted):
    """Keep each focus group's play facts beside its own evidence source.

    Args:
        current: Carry ending in allowed side words, permissions and receiver facts.
        focus_plays: Focus facts from the shared original interpretation rows.
        possible: Existing compatibility for this group's original meanings.
        bank: Original observer clue records.
        index: Game, observer and chronological group coordinates.
        scope: Existing masked premises and public playable identities.
        targets: Current owner-card positions requested by this projection.
        accepted: Whether this observer accepted the original clue as evidence.

    Returns:
        Allowed side words, accepted focus facts, and the receiver overlay.
    """
    # Source retirement leaves one current group per focus in each channel.
    # Keep the channels separate so a replacement cannot borrow an old reason.
    factual = jax.tree.map(
        lambda previous, added: previous | jnp.where(accepted, added, 0),
        current[-2], focus_plays)
    receiver, allowed = receiver_projection.add_group(
        current[-1], bank, *index, scope, targets, possible, focus_plays, current[-3])
    return allowed, factual, receiver


def _factual_lanes(groups, saves, support, scope, closure):
    """Bound the effects of a local interpretation on this owner.

    Args:
        groups: Prepared geometry and original Play operands for this reader.
        saves: Original Save alternatives for the same clues.
        support: Final shared identities used in the factual projection.
        scope: Observer and owner premises before any local interpretation.
        closure: Concealed-card workspace used by the local lanes.

    Returns:
        Potential compatibility, focus roles, links and nonfocus narrowing.
    """
    # Even a retired stage needs its original supplier until discharged.
    # Consumption and local restrictions can only refute more alternatives.
    routes = groups.program
    present = record_geometry.responders(groups)
    discharged = (groups.routes.flags & jnp.uint8(64)) != 0
    possible = ((routes.stage_roles == 0) | discharged | present).all(-1)
    focus = record_geometry.focus_domain(groups, support)
    play = possible & routes.alive & ((routes.identity_masks & focus[:, None]) != 0)
    compatible = play.any(-1) | ((saves.masks & focus) != 0)
    active = (play & ~routes.retired).any(-1) | ((saves.active_masks & focus) != 0)

    # A possible but unqualified explanation still describes its focus. It
    # never contributes a response, condition or restriction of another card.
    qualified = play & routes.evidence_allowed
    pending = ((routes.stage_roles != 0) | routes.conditional)
    pending &= ~routes.done & ~routes.stage_retired
    linked = (qualified & pending.any(-1)).any(-1)

    # A narrower local domain can change a nonfocus veto even without an
    # active response. Keep every possible source of that change.
    mutable = scope.hidden & ~duplicates.singleton(support)
    readers = provenance.union(jnp.where(mutable[:, None], scope.bits, 0), 0)
    writers = record_geometry.writer_lanes(groups, present, discharged)
    narrows = provenance.intersects(groups.supplier_bits, readers)
    narrows &= (qualified & writers).any(-1)
    narrows |= ~duplicates.singleton(focus) | ~_settled(support, closure)
    return compatible, active, linked, narrows


def _side_groups(bank, index, scope):
    """Identify independent reservations that could prove a useful copy.

    Args:
        bank: Shared original clue records.
        index: Game and observer coordinates.
        scope: Current observer and modeled-owner premises.

    Returns:
        Flags for groups containing a potentially usable reservation.
    """
    # Removed originals do not donate. For the remaining originals the
    # reservation must read a hidden member and no visible member.
    held = scope.cards >= 0
    hidden = provenance.union(jnp.where((held & scope.hidden)[:, None], scope.bits, 0), 0)
    visible = provenance.union(jnp.where((held & ~scope.hidden)[:, None], scope.bits, 0), 0)
    members = bank.side_reserved_dependencies[index]
    eligible = provenance.intersects(members, hidden)
    eligible &= ~provenance.intersects(members, visible)
    eligible &= (bank.side_reserved_masks[index] & ~scope.dead) != 0
    alive = bank.play_routes.alive[index].any(-1) | bank.save_routes.alive[index].any(-1)
    return bank.accepted[index] & alive & eligible.any(-1)


def _collect_sides(initial, bank, index, scope, targets, reservations, touches):
    """Collect independent side facts without constructing any local lanes.

    Args:
        initial: Original empty projection packets.
        bank: Original clue records shared by all readers.
        index: Current game and observer.
        scope: Existing visible and concealed card facts.
        targets: Requested owner-card positions.
        reservations: Eligible original copy groups, or None if unused.
        touches: Unreserved side touches outside the law walk, or None if unused.

    Returns:
        Initial projection with the independent side facts already included.
    """
    # Copy proofs use their original chronological tie order. A touch outside
    # the law walk can only add allowed identities or independent beliefs.
    count = bank.count[index[0]]
    if touches is not None:
        allowed, factual, receiver = initial[-3:]
        groups = jnp.arange(touches.size)
        include = touches & (groups < count)

        def positive(group):
            """Read the original side beliefs without adding a reservation.

            Args:
                group: Original group index within this observer's ledger.

            Returns:
                Rejected side beliefs and independently permitted identities.
            """
            # Every group here has already been checked for a live focus
            # reservation. Its remaining side words simply accumulate.
            sides, _, permitted = receiver_projection._side_words(
                receiver, allowed, bank, (*index, group), scope, targets, jnp.uint32(0))
            return sides, permitted

        sides, permitted = jax.vmap(positive)(groups)
        allowed |= provenance.union(jnp.where(include[:, None], permitted, 0), 0)
        beliefs = provenance.union(jnp.where(include[:, None], sides, 0), 0)
        receiver = receiver.replace(side_beliefs=receiver.side_beliefs | beliefs)
        initial = initial[:-3] + (allowed, factual, receiver)

    if reservations is None:
        return initial

    def collect(group, current):
        """Compare one eligible side proof with earlier proofs.

        Args:
            group: Original chronological group position.
            current: Earlier reservations and least-dependent certificates.

        Returns:
            Updated reservation and proof fields only.
        """
        # A tie keeps the older proof, so visit only these groups in order.
        key = (*index, group)
        return duplicates._merge_reserved_group(
            current, bank.side_reserved_masks[key],
            bank.side_reserved_dependencies[key], reservations[group], scope)

    order = group_order(count, reservations)
    proofs = visit_groups(count, order, collect, initial[5:7])
    return initial[:5] + proofs + initial[7:]


def _projection_plan(bank, geometry, game, observer, scope, guarantees, receiver,
                     support, closure, targets, initial, *,
                     collect_sides=_collect_sides):
    """Keep only records that can contribute to the ordered lane projection.

    Args:
        bank: Unchanged original clue records.
        geometry: Current card positions for each retained group.
        game: Physical game in the retained bank.
        observer: Observer whose meanings are being read.
        scope: Current cards and private support premises.
        guarantees: Whether the caller consumes copy certificates.
        receiver: Whether rejected readings can supply side beliefs.
        support: Final shared words used by the original law projection.
        closure: Concealed workspace premises, or None for full-card views.
        targets: Current card positions requested by this projection.
        initial: Empty projection packets before reading the original clues.
        collect_sides: Read the supporting side groups now or queue them for
            the same compiled pass as the contributing owner groups.

    Returns:
        Eligible groups, initialized projection and independent side proof flag.
    """
    # Preserve rejected readings that supply receiver facts. Full-card and
    # diagnostic calls retain their entire original projection walk.
    index = game, observer
    admitted = bank.accepted[index]
    if receiver:
        admitted |= bank.interpreted[index]
    if (targets is None or geometry is None or geometry.program is None
            or closure is None or not workers.parallel_tiles()):
        return admitted, initial, False

    # Rejected beliefs use independent Grounded premises. Preserve all such
    # readings on this owner, regardless of factual lane compatibility.
    groups = record_geometry.group_at(geometry, game, observer, slice(None))
    held = groups.focus_position >= 0
    position = jnp.maximum(groups.focus_position, 0)
    owned = held & scope.owned[position]
    saves = jax.tree.map(lambda field: field[index], bank.save_routes)
    compatible, active, linked, narrows = _factual_lanes(
        groups, saves, support, scope, closure)
    live = owned | (held & linked) | narrows
    reservations = touches = None
    if guarantees:
        # A visible focus cannot guarantee an unseen copy except through a
        # linked lower fallback, which was retained above.
        live |= held & active & scope.hidden[position]
        reservations = _side_groups(bank, index, scope)
    if receiver:
        # Only an accepted, present and active focus can reserve a side
        # against another reading. The other positive touches commute.
        current = provenance.union(jnp.where(scope.owned[:, None], scope.bits, 0), 0)
        present = provenance.intersects(provenance.card_bits(bank.touched_card_ids[game]), current)
        positive = bank.touch_belief_masks[index] != 0
        positive |= bank.accepted[index][..., None] & (bank.touch_strength[index] != 0)
        touches = admitted & jnp.any(present & positive, -1)
        live |= touches & held & active
    live &= bank.accepted[index] & compatible
    if receiver:
        live |= ~bank.accepted[index] & owned & ~bank.belief_retired[index]
    # Other component profiles retain their complete original law walk.
    live |= ~jnp.all(scope.owned[targets])
    if touches is not None:
        touches &= ~live
    if guarantees or receiver:
        initial = collect_sides(initial, bank, index, scope, targets, reservations, touches)
    return admitted & live, initial, True


def _empty_projection(output_shape, diagnostics, include_guarantees, include_receivers):
    """Allocate the initial role and evidence fields for a single owner.

    Args:
        output_shape: Current output cards for one owner or the whole board.
        diagnostics: Whether to retain conditions between pairs of cards.
        include_guarantees: Whether to accumulate supplier evidence.
        include_receivers: Whether to include independent receiver readings.

    Returns:
        Empty projection with exactly the requested fields.
    """
    # A group can change only the fields its caller requested.
    condition_shape = output_shape * 2 if diagnostics else output_shape
    condition_dtype = jnp.uint32 if diagnostics else jnp.bool_
    initial = (jnp.zeros((output_shape[0], 6), jnp.uint32),
               jnp.zeros((output_shape[0], 3), jnp.uint32),
               jnp.zeros(condition_shape, condition_dtype))
    if include_guarantees:
        empty_packet = (jnp.uint32(0), jnp.zeros((25, 2), jnp.uint32))
        # Keep GROUP and SIDE reductions separate throughout the projection.
        # Their final merge below retains the original global SIDE-first order.
        initial += empty_packet + empty_packet
    if include_receivers:
        empty_words = jnp.zeros(output_shape, jnp.uint32)
        initial += (empty_words,
                    hsm_types.FocusPlayFacts(empty_words, empty_words, empty_words),
                    receiver_projection.empty(output_shape))
    return initial


def _finish_projection(result, include_guarantees, include_receivers):
    """Complete a chronological projection after all groups contributed.

    Args:
        result: Laws, permissions and evidence from the eligible groups.
        include_guarantees: Whether to combine independent supplier evidence.
        include_receivers: Whether to apply the final receiver exclusions.

    Returns:
        Completed facts in the original output order.
    """
    if include_receivers:
        # Retain one compact exclusion word after every independent clue has
        # had its chance to preserve an identity on the same original card.
        receiver = result[-1].replace(
            side_exclusions=result[-1].side_exclusions & ~result[-3])
        result = result[:-3] + (result[-2], receiver)
    if not include_guarantees:
        return result
    # Finish every SIDE proof before merging GROUP proofs, so chronological
    # interleaving cannot displace an equally short SIDE reader set.
    reserved = role_projection._merge_group_guarantee(result[5:7], *result[3:5])
    return result[:3] + reserved + (result[-2:] if include_receivers else ())


def project_clues(support, proof, sources, bank, game, observer, scope, *,
                  diagnostics=False, include_guarantees=False,
                  target_indices=None,
                  closure_indices=None, geometry=None, include_receivers=False,
                  visible_sources=None):
    """Reduce original groups to semantic permissions or requested diagnostics.

    Args:
        support: Current shared identity words [C] before this local deduction.
        proof: Original reader dependency pairs [C, 2] for the supplied words.
        sources: Independent original supplier certificates and their reader
            evidence.
        bank: Retained original clue groups, shared by independent numerical
            scopes.
        game: Original physical game index in the retained bank.
        observer: Actual observer seat whose retained meanings are being read.
        scope: Immutable original premises for this observer and modeled owner.
        diagnostics: Static request for complete diagnostic role and condition
            words.
        include_guarantees: Static request for the private original-supplier
            guarantee packet.
        target_indices: Optional current positions of the owner cards whose
            outputs are requested.
        closure_indices: Optional adjustable positions; C pads unused concealed
            slots.
        geometry: Optional immutable group geometry and complete original-reader
            metadata.
        include_receivers: Append alternative permissions and rejected beliefs
            without another visit.
        visible_sources: Optional final source words and dependencies used only
            to qualify guarantees against independently visible copies.

    Returns:
        Roles, responses and conditions, the optional private guarantee packet,
        and optional accepted alternative permissions followed by receiver beliefs.
    """

    # Role-only and display callers retain three outputs. Only final knowledge
    # preparation asks for the compact packet beside the same original views.
    include_guarantees = include_guarantees and not diagnostics
    target_indices = None if diagnostics else target_indices
    output_shape = (support.shape if target_indices is None
                    else target_indices.shape)
    initial = _empty_projection(output_shape, diagnostics, include_guarantees, include_receivers)
    qualified = ()
    if include_guarantees:
        qualified = role_projection._group_supplier_inputs(
            proof, sources, scope, visible_sources=visible_sources)
    original = window_readers(support, sources, scope)
    lookup = (support_lanes.current_positions(scope.cards)
              if geometry is None else None)
    closure_geometry = _closure_geometry(support, scope, closure_indices)

    def project(index, current):
        """Share each group's current lanes without another scope traversal.

        Args:
            index: Original chronological clue-group index.
            current: Accumulated laws and optional separate supplier guarantee
                packets.

        Returns:
            The accumulated semantic or diagnostic projection after this
            original group.
        """

        # Worker-local arrays remain temporary, in the same chronological loop.
        facts = _project_group(
            index, support, proof, bank, game, observer, scope, original, qualified,
            diagnostics, include_guarantees, lookup, target_indices,
            closure_indices, geometry, closure_geometry, include_receivers)
        return _merge_projection(current, facts, bank, (game, observer, index),
                                 scope, target_indices, separate_sides)

    # Keep each original group's receiver and factual contributions together.
    eligible, initial, separate_sides = _projection_plan(
        bank, geometry, game, observer, scope, include_guarantees, include_receivers,
        support, None if closure_indices is None else closure_geometry, target_indices, initial)
    order = group_order(bank.count[game], eligible)
    result = visit_groups(bank.count[game], order, project, initial)
    return _finish_projection(result, include_guarantees, include_receivers)
