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
    support_lanes,
    support_rules,
)
from . import lane_compact, lane_stages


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
        A fixed-width list of original indices and its used length.
    """
    # Retain every eligible record. Padding never enters the chronological walk.
    keep = eligible & (jnp.arange(eligible.size) < count)
    return jnp.nonzero(keep, size=keep.size)[0], keep.sum(dtype=jnp.int32)


def _group_orders(bank, game, observer, geometry):
    """Keep the original clue indices that can affect each deduction.

    Args:
        bank: Original clue records shared by all modeled owners.
        game: Game whose chronological records are being read.
        observer: Seat whose accepted interpretations govern this calculation.
        geometry: Prepared original positions and route operands, if available.

    Returns:
        Separate orders for joins, historical certificates and current duties.
        Without prepared operands, each walk uses the complete original order.
    """
    # The geometry already identifies original candidates still in hand. Direct
    # callers without it can walk the bank without rebuilding that information.
    if geometry is None or geometry.program is None:
        return None, None, None
    groups = record_geometry.group_at(geometry, game, observer, slice(None))
    routes = groups.program
    accepted = bank.accepted[game, observer]
    count = bank.count[game]

    # Even a retired meaning can restrict an identity. Omit a join only when
    # this observer has no surviving Play or Save to contribute to its union.
    meanings = routes.alive.any(-1) | bank.save_routes.alive[game, observer].any(-1)

    # The ordinary certificate requires an unanswered stage. A Prompt prefix
    # needs an unfinished stage, so an answered stage cannot certify either way.
    flags = groups.routes.flags
    present = (flags & hsm_types.CANDIDATE_MEMBERSHIP_MASK) != 0
    answered = ((flags >> jnp.uint8(5)) & 1) != 0
    stages = present & ~answered & (routes.stage_roles != 0)
    qualified = routes.alive & routes.evidence_allowed
    suppliers = jnp.any(qualified & stages.any(-1), axis=-1)

    # Historical facts can survive retirement or focus departure. A current
    # duty needs a held focus and an open stage in the same live alternative.
    active = stages & ~routes.done & ~routes.stage_retired
    duties = jnp.any(qualified & ~routes.retired & active.any(-1), axis=-1)
    duties &= groups.focus_position >= 0
    return (group_order(count, accepted & meanings),
            group_order(count, accepted & suppliers),
            group_order(count, accepted & duties))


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

    return visit_groups(bank.count[game], order, join, (support, proof))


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
        order: Optional original group indices and count shared by both passes.

    Returns:
        Independent supplier certificates selected across the chronological clue
        groups.
    """

    # Separate proofs may establish the same identity without sharing targets.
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
        candidate = candidate._replace(
            masks=jnp.where(accepted, candidate.masks, 0)
        )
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
    # The observer's eligibility lists are shared across every modeled owner.
    # Each owner still reads all sibling alternatives with its own premises.
    joins, suppliers, active = _group_orders(bank, game, observer, geometry)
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


def _projection_sources(current, rows, routes, saves, focus, possible,
                        qualified, scope, geometry, bank, index):
    """Merge the existing factual group and side certificates together.

    Args:
        current: Previous independent group and side certificate packets.
        rows: Already-computed factual role rows and original candidates.
        routes: Accepted original Play routes.
        saves: Accepted original Save alternatives.
        focus: Original focused Stable Card ID.
        possible: Compatible accepted alternatives.
        qualified: Prepared independent supplier inputs.
        scope: Original masked factual premises.
        geometry: Prepared original group geometry.
        bank: Original records containing side reservations.
        index: Shared game, observer, and group coordinates.

    Returns:
        Combined packet with group and side reductions still separate.
    """
    # Receiver beliefs never enter either independently qualified proof pool.
    word, evidence = role_projection._group_guarantee(
        routes, saves, focus, possible, rows[2], qualified, scope, geometry)
    collective = role_projection._merge_group_guarantee(current[3:5], word, evidence)
    active = bank.accepted[index] & (jnp.any(routes.alive) | jnp.any(saves.alive))
    side = duplicates._merge_reserved_group(current[5:7],
        bank.side_reserved_masks[index], bank.side_reserved_dependencies[index], active, scope)
    return collective + side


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
    index, current, support, proof, bank, game, observer, scope, original,
    qualified, diagnostics, include_guarantees, lookup=None,
    target_indices=None, closure_indices=None, geometry=None,
    closure_geometry=None, include_receivers=False,
):
    """Read one group's laws and useful guarantees from the same local lanes.

    Args:
        index: Original chronological clue-group index.
        current: Accumulated laws plus separate group and side supplier packets.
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
        Accumulated laws and, when requested, separate group and side supplier
        packets, accepted alternative permissions, and receiver beliefs.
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
            certificates = _projection_sources(current, rows, routes, saves,
                focus, possible, qualified, scope, group_geometry, bank,
                (game, observer, index))
    condition_operation = (role_projection.group_condition_words if diagnostics
                           else role_projection.group_conditions)
    extra_conditions = condition_operation(
        routes, saves, focus, scope.cards, support, local.domains, possible,
        windows, scope.dead, **({} if diagnostics else {
            "target_indices": target_indices, "geometry": group_geometry,
            "candidate_rows": rows[2]}))
    result = _merge_group_roles(current, (extra_roles, extra_ready, extra_conditions),
                                scope.cards[targets] == focus)
    result = result + certificates if include_guarantees else result
    if include_receivers:
        focus_plays = role_projection.focus_play_facts(
            routes, saves, rows[1], scope.cards[targets] == focus,
            local.domains[:, targets], local.possible, scope.playable, rows[3])
        result += _receiver_permissions(current, focus_plays, local.possible,
            bank, (game, observer, index), scope, targets, accepted)
    return result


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
    condition_shape = output_shape * 2 if diagnostics else output_shape
    condition_dtype = jnp.uint32 if diagnostics else jnp.bool_
    initial = (jnp.zeros((output_shape[0], 6), jnp.uint32),
               jnp.zeros((output_shape[0], 3), jnp.uint32),
               jnp.zeros(condition_shape, condition_dtype))
    qualified = ()
    if include_guarantees:
        qualified = role_projection._group_supplier_inputs(
            proof, sources, scope, visible_sources=visible_sources)
        empty_packet = (jnp.uint32(0), jnp.zeros((25, 2), jnp.uint32))
        # Keep GROUP and SIDE reductions separate throughout this one visit.
        # Their final merge below retains the original global SIDE-first order.
        initial += empty_packet + empty_packet
    if include_receivers:
        empty_words = jnp.zeros(output_shape, jnp.uint32)
        initial += (empty_words,
                    hsm_types.FocusPlayFacts(empty_words, empty_words, empty_words),
                    receiver_projection.empty(output_shape))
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
        return _project_group(index, current, support, proof, bank, game,
                              observer, scope, original, qualified, diagnostics,
                              include_guarantees, lookup, target_indices,
                              closure_indices, geometry,
                              closure_geometry, include_receivers)

    # Rejected interpretations can still carry receiver beliefs. Keep every
    # admitted group, including touch contributions without a live focus lane.
    admitted = bank.accepted[game, observer]
    if include_receivers:
        admitted |= bank.interpreted[game, observer]
    count = bank.count[game]
    result = visit_groups(count, group_order(count, admitted), project, initial)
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
