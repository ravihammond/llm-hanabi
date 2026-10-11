# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Prove identity coverage using exclusions in the shared assignment solver."""

import functools
import math
from typing import NamedTuple

import jax
import jax.numpy as jnp

from rl.conventions.h_group import card_knowledge
from rl.conventions.h_group import copy_grounding
from rl.conventions.h_group import grounding_batches
from rl.conventions.h_group import hsm_types
from rl.conventions.h_group import mask_reductions
from rl.conventions.h_group import observer_state
from rl.conventions.h_group import promise_ledger
from rl.conventions.h_group import route_state


def _focus_role_flags(state, retained, public_trash):
    """Identify focus groups that establish a live role in every alternative.

    Args:
        state: Original records or one complete selected prerequisite choice.
        retained: Independent unary support in current hand order [B, V, P, H].
        public_trash: Public dead identities broadcastable to [B, V, R].

    Returns:
        Hand-shaped flags for applicable focuses and guaranteed live focuses.
    """
    # A completed group can still contain both a live role and a retired meaning.
    shape = retained.shape
    positions = route_state.card_positions(state.hand_card_ids)
    games = jnp.arange(shape[0])[:, None]
    focus = state.route_focus_card_id
    positions = positions[games, jnp.maximum(focus, 0)]
    present = (focus >= 0) & (positions >= 0)
    flat = retained.reshape(shape[:2] + (-1,))
    support = jnp.take_along_axis(flat, jnp.maximum(positions[:, None], 0), -1)
    support &= state.route_identity_mask[:, None]
    membership = observer_state.variant_membership(state.route_variant_bits, shape[1])
    compatible = membership & present[:, None] & (support != 0)
    positive = (state.route_final_kind & hsm_types.ROUTE_IDENTITY_ONLY_FLAG) == 0
    live = positive[:, None] & ((support & ~public_trash) != 0)
    uncertain = route_state.group_membership(
        route_state.group_keys(state), compatible & ~live,
    )

    # Scatter into the small hand bank; absent focuses never occupy a hand slot.
    destinations = jnp.where(present, positions, flat.shape[-1])[:, None]
    games = games[:, :, None]
    variants = jnp.arange(shape[1])[None, :, None]
    empty = jnp.zeros(flat.shape, jnp.bool_)
    applies = empty.at[games, variants, destinations].max(compatible, mode="drop")
    proven = empty.at[games, variants, destinations].max(
        compatible & live & ~uncertain, mode="drop",
    )
    return applies.reshape(shape), proven.reshape(shape)


def established_positive_roles(
    state, raw, public_trash, *, owner_domains=None, selected_prerequisites=False,
):
    """Qualify existing strong roles without changing useful-copy accounting.

    Args:
        state: Records for the same compiled observer or complete choice.
        raw: Existing promise projection before ordinary support reduction.
        public_trash: Public dead identities [B].
        owner_domains: Optional original public literal domains [B, V, P, H].
        selected_prerequisites: Whether every pending group already has one
            complete selected alternative. Only this path may use prerequisite
            meanings as independently established roles.

    Returns:
        Boolean strong-role certificates [B, V, P, H]. Weak positive meanings
        remain in the joint absence proof and never become these certificates.
    """
    # Retained identity knowledge alone does not promise a live card.
    retained = raw.local_masks if owner_domains is None else raw.local_masks & owner_domains
    dead = jnp.asarray(public_trash, jnp.uint32).reshape((-1, 1, 1))
    applies, focus = _focus_role_flags(state, retained, dead)
    independent = promise_ledger.prepare_good_touch(state, retained.shape[1]).promised
    if selected_prerequisites:
        # These lanes come from the current complete prerequisite choice, never
        # from the union of alternative pending explanations.
        reasons = raw.reason_masks
        independent |= (
            reasons[..., int(hsm_types.CardNoteKind.PROMPT)]
            | reasons[..., int(hsm_types.CardNoteKind.FINESSE)]
        ) != 0
    return raw.promised & (independent | ~applies | focus)


def exclusion_domains(domains, source_masks, identity_bits, target=None):
    """Remove queried identities from independent sources, optionally pinning a target.

    Args:
        domains: Card domains with any leading query axes.
        source_masks: Independently supported source identities on card axes.
        identity_bits: One queried identity bit per leading query coordinate.
        target: Optional Boolean target positions on card axes.

    Returns:
        Restricted domains for the same complete assignment question.
    """
    # A target never supplies its own coverage evidence.
    sources = (source_masks & identity_bits[..., None]) != 0
    if target is not None:
        sources &= ~target
        domains &= jnp.where(target, identity_bits[..., None], hsm_types.FULL_IDENTITY_MASK)
    return domains & jnp.where(sources, ~identity_bits[..., None], hsm_types.FULL_IDENTITY_MASK)


def weak_sources(
    state, grid, raw, physical, owner, *, public_trash=0, owner_domains=None,
    selected_prerequisites=False, allow_live_sources=True,
):
    """Locate positive and independently identified sources in this frame.

    Args:
        state: Observer seats and current hands.
        grid: Outer-first joint hand geometry with a singleton modeled owner.
        raw: Positive records compiled for this exact choice and omission.
        physical: Observer-visible physical identities [B, P, H].
        owner: Absolute modeled-owner seat.
        public_trash: Publicly dead identity masks [B], or zero.
        owner_domains: Original public literal domains [B, V, P, H], when available.
        selected_prerequisites: Whether pending groups have a complete selection.
        allow_live_sources: Whether unconditional live-role witnesses are safe
            under this complete choice's occurrence and relationship factors.

    Returns:
        Hidden positive masks, visible source identities, and independent hidden
        unary domains, followed by qualified strong roles. Hidden arrays
        have shape [B, V, 1, C].
    """
    # Strong records already reserve useful copies. An exact retained identity
    # also identifies a supplier, even after its positive role has been retired.
    masks = raw.reason_masks[..., int(hsm_types.CardNoteKind.GOOD_TOUCH)]
    masks = jnp.where(raw.promised, jnp.uint32(0), masks)
    dead = jnp.broadcast_to(jnp.asarray(public_trash, jnp.uint32), masks.shape[:1])
    dead = dead[:, None, None, None]
    retained = raw.local_masks if owner_domains is None else raw.local_masks & owner_domains
    roles = established_positive_roles(
        state, raw, public_trash, owner_domains=owner_domains,
        selected_prerequisites=selected_prerequisites,
    )
    roles &= jnp.asarray(allow_live_sources)
    masks |= card_knowledge.identity_witnesses(retained, roles, dead)
    outer = state.variant_outer[:, :masks.shape[1]]
    safe_outer = jnp.maximum(outer, 0)
    batch = jnp.arange(masks.shape[0])[:, None]
    variants = jnp.arange(masks.shape[1])[None]
    hidden = jnp.concatenate((
        masks[batch, variants, safe_outer][:, :, None],
        masks[:, :, owner, None],
    ), axis=-1)
    local = jnp.concatenate((
        retained[batch, variants, safe_outer][:, :, None],
        retained[:, :, owner, None],
    ), axis=-1)
    promised = jnp.concatenate((
        roles[batch, variants, safe_outer][:, :, None],
        roles[:, :, owner, None],
    ), axis=-1)
    # Public literal clues and retained facts identify a card without borrowing
    # an observer's projected count deductions about somebody else's hand.
    independent = card_knowledge.identity_witnesses(local & grid.domains, promised, dead)
    hidden |= independent
    players = jnp.arange(masks.shape[2])
    visible = (players[None, None] != outer[..., None]) & (players != owner)
    visible_masks = jnp.where(visible[..., None], masks & physical[:, None], 0)
    visible_masks = mask_reductions.union(mask_reductions.union(visible_masks, -1), -1)
    return (jnp.where(grid.valid, hidden, 0), visible_masks[..., None],
            jnp.where(grid.valid, local & grid.domains, 0), promised & grid.valid)


def _exchange_vacated_identities(problem, matching, replacement, target, source, identity):
    """Use at most the two identities vacated by pinning donor and target.

    Args:
        problem: Original independent domains and occupancy.
        matching: The existing complete assignment before pinning two cards.
        replacement: That assignment with donor and target pinned together.
        target: Queried positions on the same frame-card axes.
        source: Selected donor position.
        identity: Queried identity indices on the leading frame axes.

    Returns:
        One deterministic candidate with at most two local exchanges. The caller
        validates its complete constraints; no exchange alternatives are searched.
    """
    # Each pinned position frees exactly one old copy, never an unbounded chain.
    old_target = jnp.max(jnp.where(target, matching, -1), axis=-1)
    positions = jnp.arange(matching.shape[-1])
    capacity = jnp.take_along_axis(problem.capacities, jnp.clip(identity, 0, 24)[..., None], -1)[..., 0]
    for vacated in (matching[..., source], old_target):
        old_bit = jnp.uint32(1) << jnp.maximum(vacated, 0).astype(jnp.uint32)
        occupied = problem.card_valid & (replacement == identity[..., None])
        needs_room = jnp.sum(occupied, axis=-1) > capacity
        eligible = occupied & ~target & (positions != source) & needs_room[..., None]
        eligible &= ((problem.domains & old_bit[..., None]) != 0) & (vacated[..., None] >= 0)
        eligible &= vacated[..., None] != identity[..., None]
        chosen = jnp.argmax(eligible, axis=-1)
        exchange = eligible & (positions == chosen[..., None])
        replacement = jnp.where(exchange, vacated[..., None], replacement)
    return replacement


def _coexisting_live_sources(problem, matching, feasible, target, sources):
    """Certify live suppliers by pinning two cards in an existing witness.

    Args:
        problem: Original independent domains and all physical/useful bounds.
        matching: Existing complete assignment on the same frame coordinates.
        feasible: Whether that assignment came from a feasible original query.
        target: Occupied queried positions [..., C].
        sources: Singleton conditional live-role identities [..., C].

    Returns:
        Supplied identities whose donor can coexist with the target. This bounded
        certificate also permits at most two deterministic local exchanges and can miss
        other helpful matchings; it never starts an assignment search.
    """
    # Start from the existing assignment; any exchanges must preserve its bounds.
    positions = jnp.arange(matching.shape[-1])

    def check(source, covered):
        """Add this donor only when the two replacements form a valid witness.

        Args:
            source: Fixed source position in the at-most-ten-card frame.
            covered: Already certified identity masks on leading frame axes.

        Returns:
            Coverage including this source's verified replacement, if any.
        """
        identity = sources[..., source]
        assigned = 31 - jax.lax.clz(identity)
        replacement = jnp.where(target | (positions == source), assigned[..., None], matching)
        allowed = feasible & problem.card_valid[..., source] & ~target[..., source]
        exchanged = _exchange_vacated_identities(
            problem, matching, replacement, target, source, assigned,
        )
        # Exchanges only repair an exceeded physical count, so an already valid
        # replacement is unchanged. One complete validation covers both cases.
        fits = copy_grounding.matching_is_valid(problem, exchanged)
        allowed &= (identity != 0) & fits
        return covered | jnp.where(allowed, identity, jnp.uint32(0))

    return jax.lax.fori_loop(0, matching.shape[-1], check, jnp.zeros_like(feasible, jnp.uint32))


def independent_source_coverage(
    support, valid, target, capacities, *, self_frame=True, established_positive=False,
    public_trash=0, source_domains=0, problem, matching, feasible, self_hand_size=None,
):
    """Collect other cards independently identified in the omitted-target query.

    Args:
        support: Complete ordinary support from this target-omitted owner frame.
        valid: Occupied frame positions, excluding duplicate SELF padding.
        target: Positions belonging to the omitted target's Stable Card ID.
        capacities: Remaining physical copies in this hidden frame [..., 25].
        self_frame: Whether the outer observer is also the modeled owner.
        established_positive: Independently established roles in this same choice.
        public_trash: Publicly dead identities, broadcastable to card support.
        source_domains: Original public literal and retained unary domains.
        problem: Original independent domains and physical/useful bounds.
        matching: Existing complete ordinary assignment on frame-card axes.
        feasible: Whether that original matching is feasible.
        self_hand_size: Static real-hand width for a scheduled SELF family.

    Returns:
        Packed identities supplied by other independently known cards.
    """
    # Use the same feasible interpretation and never let a card cover itself.
    # Distinct frames borrow the outer hand's restrictions, never its knowledge.
    owner_positions = jnp.arange(support.shape[-1]) >= support.shape[-1] // 2
    owner_positions |= jnp.asarray(self_frame)[..., None]
    strict = jnp.where(owner_positions, card_knowledge.singleton_identities(support), 0)
    strict |= card_knowledge.singleton_identities(source_domains)
    live = jnp.where(owner_positions, card_knowledge.identity_witnesses(
        support, established_positive, public_trash,
    ), 0)
    live |= card_knowledge.identity_witnesses(source_domains, established_positive, public_trash)
    covered = mask_reductions.union(jnp.where(valid & ~target, strict, 0), -1)
    sources = live & ~strict
    if self_hand_size is not None:
        problem, matching, _ = copy_grounding.compact_self_problem(
            problem, matching, None, self_hand_size,
        )
        target, sources = target[..., :self_hand_size], sources[..., :self_hand_size]
    covered |= _coexisting_live_sources(problem, matching, feasible, target, sources)
    # A hidden donor and the target need distinct remaining physical copies.
    shared = mask_reductions.union(jnp.where(capacities >= 2, hsm_types.IDENTITY_BITS, 0), -1)
    return covered & shared


def absence_occurrences(target, source_masks, valid, *, target_identities=None):
    """Compile conditional supplier exclusions without fixing a target identity.

    Args:
        target: Queried positions [..., C], with C <= 10. Multiple positions, when
            supplied, must share an identity as in a pinned exclusion query.
        source_masks: Independent positive identities on the same card axes.
        valid: Occupied positions, broadcastable to the target and source axes.
        target_identities: Optional eligible identity mask on leading query axes.
            Apply it only to occurrences containing the target. None permits
            every identity; original domains and copy floors remain unchanged.

    Returns:
        Packed permitted subsets [..., 25, ceil(2**C / 32)]. A target can join
        identity j only when no other positive source joins that occurrence.
        Physical and useful bounds remain the assignment solver's constraints.
    """
    # An identity occurrence names positions, never a complete hidden hand.
    # The target's own positive evidence cannot supply its absence comparison.
    target, source_masks, valid = jnp.broadcast_arrays(target, source_masks, valid)
    positions = jnp.uint32(1) << jnp.arange(target.shape[-1], dtype=jnp.uint32)
    targets = mask_reductions.union(jnp.where(target & valid, positions, 0), -1)
    positive = (source_masks[..., None, :] & hsm_types.IDENTITY_BITS[:, None]) != 0
    sources = mask_reductions.union(jnp.where(
        positive & (valid & ~target)[..., None, :], positions, 0,
    ), -1)

    # Keep the original pinned-query meaning when a caller names several target
    # positions: either all join this identity or none do. Padding is inert.
    count = 1 << target.shape[-1]
    words = max(1, (count + 31) // 32)
    subsets = jnp.arange(words * 32, dtype=jnp.uint32)
    chosen = targets[..., None, None] & subsets
    supplied = (sources[..., None] & subsets) != 0
    eligible = (hsm_types.FULL_IDENTITY_MASK if target_identities is None
                else jnp.asarray(target_identities, dtype=jnp.uint32))
    eligible = (eligible[..., None] & hsm_types.IDENTITY_BITS) != 0
    # Eligibility belongs to the target occurrence, not to other cards using
    # this identity. Keep original strong flags so no target can rescue a floor.
    selected = (chosen == targets[..., None, None]) & ~supplied & eligible[..., None]
    allowed = (chosen == 0) | selected
    allowed &= subsets < count
    flags = jnp.uint32(1) << jnp.arange(32, dtype=jnp.uint32)
    return jnp.sum(
        allowed.reshape(allowed.shape[:-1] + (words, 32)) * flags,
        axis=-1, dtype=jnp.uint32,
    )


def prepare_absence(
    domains, valid, promised, upper, target, eligible, weak_masks, visible_weak,
    publicly_useful_bits, *, occurrence_masks=None, independent_coverage=0,
):
    """Prepare a target's absence mode from original, unprojected constraints.

    Args:
        domains: Original complete-choice card domains [..., C], C <= 10.
        valid: Occupied positions on the same card axes.
        promised: Original strong useful-copy flags, broadcastable to domains.
        upper: Original zero-or-one useful-copy ceilings [..., 25].
        target: One occupied target per query; absent padding is ignored.
        eligible: Raw target Prompt eligibility on leading query axes.
        weak_masks: Independent weak-positive source identities, or None.
        visible_weak: Visible weak-positive identities outside this hidden frame.
        publicly_useful_bits: Public live identities; None treats all as live.
        occurrence_masks: Optional original identity-local factors [..., 25, W].
        independent_coverage: Other cards' owner-safe, target-independent identities.

    Returns:
        Restricted domains and conjoined occurrence factors. Ground these with
        the ORIGINAL strong flags, floors, physical limits and pair/counter
        constraints. No target promotion or projected support is used here.
    """
    # Strong suppliers already consume the sole useful copy. A weak target
    # needs remaining room; a strong target retains its original single charge.
    live = hsm_types.FULL_IDENTITY_MASK if publicly_useful_bits is None else publicly_useful_bits
    available = mask_reductions.union(jnp.where(upper > 0, hsm_types.IDENTITY_BITS, 0), -1)
    eligible = eligible & live & available & ~jnp.asarray(visible_weak, dtype=jnp.uint32)
    eligible &= ~jnp.asarray(independent_coverage, dtype=jnp.uint32)
    weak = jnp.zeros_like(domains) if weak_masks is None else weak_masks
    sources = jnp.where(promised, domains, weak)
    target = target & valid

    # Keep domains narrow for pair/counter geometry, and retain the same target
    # restriction in the local factor consumed by symbolic actor calculations.
    restricted = domains & jnp.where(target, eligible[..., None], hsm_types.FULL_IDENTITY_MASK)
    factors = absence_occurrences(target, sources, valid, target_identities=eligible)
    if occurrence_masks is not None:
        factors &= occurrence_masks
    return restricted, factors


class _AbsenceFrame(NamedTuple):
    """Keep original constraints and supplier evidence for independent frames.

    Attributes:
        problem: Card domains and their original physical and useful-copy bounds.
        feasible: Whether the original frame remains enabled.
        matching: Existing complete assignment used only as a witness preference.
        target: Occupied positions belonging to the queried card.
        eligible: Identities the target could legitimately supply.
        weak_masks: Independent weak supplier identities, or None.
        visible_weak: Suppliers outside the hidden frame.
        occurrence_masks: Original occurrence constraints, or None.
        incompatibilities: Original observer pair exclusions, or None.
        counters: Original distinct-identity limits, or None.
        independent_coverage: Separately certified other-card suppliers.
    """

    problem: object
    feasible: object
    matching: object
    target: object
    eligible: object
    weak_masks: object
    visible_weak: object
    occurrence_masks: object
    incompatibilities: object
    counters: object
    independent_coverage: object


def _flatten_absence_frames(frame):
    """Align compact frame inputs before constructing any occurrence factors.

    Args:
        frame: Original constraints with arbitrary independent leading axes.

    Returns:
        The same inputs with one flat frame axis, preserving optional factors.
    """
    # Reuse the grounding engine's exact broadcasting and optional-value rules.
    problem = frame.problem
    leading = problem.domains.shape[:-1]
    cards = (problem.domains.shape[-1],)

    def flatten(value, trailing=()):
        """Preserve an input's card or factor axes while flattening its frames.

        Args:
            value: Original array or optional constraint tree.
            trailing: Card or factor dimensions belonging to one frame.

        Returns:
            Broadcast input with the same flat frame coordinates as the domains.
        """
        # No frame-by-subset bank is created while arranging these inputs.
        return copy_grounding._broadcast_constraint(value, leading, trailing)

    problem = copy_grounding.GroundingProblem(
        flatten(problem.domains, cards), flatten(problem.card_valid, cards),
        flatten(problem.capacities, (25,)), flatten(problem.promised, cards),
        flatten(problem.promise_capacities, (25,)), flatten(problem.promise_minimums, (25,)),
        flatten(problem.publicly_useful_bits),
    )
    pair_shape = () if frame.incompatibilities is None else frame.incompatibilities.shape[-3:]
    words = max(1, (1 << cards[0]) // 32)
    return _AbsenceFrame(
        problem, flatten(frame.feasible), flatten(frame.matching, cards),
        flatten(frame.target, cards), flatten(frame.eligible), flatten(frame.weak_masks, cards),
        flatten(frame.visible_weak), flatten(frame.occurrence_masks, (25, words)),
        flatten(frame.incompatibilities, pair_shape), flatten(frame.counters, (4,)),
        flatten(frame.independent_coverage),
    )


def _prepare_absence_request(frame, *, self_hand_size=None):
    """Prepare one absence question in its exact numerical hand geometry.

    Args:
        frame: Original domains, complete constraints and independent suppliers.
        self_hand_size: Static real-hand width for a scheduled SELF family.

    Returns:
        Complete numerical request retaining the original physical and useful bounds.
    """
    # Build the factor bank only where it is immediately consumed by the solver.
    problem, matching, occurrences = frame.problem, frame.matching, frame.occurrence_masks
    target, weak = frame.target, frame.weak_masks
    if self_hand_size is not None:
        problem, matching, occurrences = copy_grounding.compact_self_problem(
            problem, matching, occurrences, self_hand_size,
        )
        target = target[..., :self_hand_size]
        weak = None if weak is None else weak[..., :self_hand_size]
    restricted, factors = prepare_absence(
        problem.domains, problem.card_valid, problem.promised, problem.promise_capacities,
        target, frame.eligible, weak, frame.visible_weak,
        problem.publicly_useful_bits, occurrence_masks=occurrences,
        independent_coverage=frame.independent_coverage,
    )
    enabled = frame.feasible & jnp.any(target & problem.card_valid, axis=-1)
    return copy_grounding.GroundingRequest(
        problem._replace(domains=restricted), enabled, matching,
        factors, frame.incompatibilities, frame.counters,
    )


def _project_absence_frame(frame, *, self_hand_size=None):
    """Consume one prepared absence question without constructing an assignment.

    Args:
        frame: Original premises, target and independent supplier evidence.
        self_hand_size: Static real-hand width for a scheduled SELF family.

    Returns:
        Exact target identity support on this frame's original leading axes.
    """
    # The same prepared-request kernel also serves complete-choice stage loops.
    request = _prepare_absence_request(frame, self_hand_size=self_hand_size)
    grounded = copy_grounding.repair_request(request, recover_matching=None)
    target = frame.target[..., :request.problem.domains.shape[-1]]
    return mask_reductions.union(jnp.where(
        target & request.problem.card_valid, grounded.identity_masks, 0,
    ), -1)


def absence_support(
    domains, valid, capacities, promised, promise_capacities, minimums,
    feasible, matching, target, eligible, weak_masks, visible_weak,
    publicly_useful_bits, *, occurrence_masks=None, incompatibilities=None, counters=None,
    independent_coverage=0, self_hand_size=None,
):
    """Project one raw target-absence mode through the shared grounding engine.

    Args:
        domains: Complete-choice card domains [..., C].
        valid: Occupied positions on the same card axes.
        capacities: Physical-copy bounds [..., 25].
        promised: Strong useful-copy flags [..., C].
        promise_capacities: Remaining zero-or-one strong-copy bounds [..., 25].
        minimums: Required strong-copy counts [..., 25].
        feasible: Original enabled frame flags [...], including reused frames.
        matching: Previous complete assignment supplied as a witness preference
            [..., C]; the restricted query establishes its own exact support.
        target: One occupied queried card per frame, with absent padding ignored.
        eligible: Raw target Prompt eligibility on leading query axes.
        weak_masks: Independent weak-positive source identities, or None.
        visible_weak: Exact visible weak-positive identities [...].
        publicly_useful_bits: Packed public live identities; None means all live.
        occurrence_masks: Optional packed identity-local relationships retained
            unchanged while the independent suppliers are excluded.
        incompatibilities: Optional observer pair exclusions preserved by every
            absence query, including the target's original relationships.
        counters: Optional observer distinct-identity limits kept by every query.
        independent_coverage: Other cards' owner-safe, target-independent identities.
        self_hand_size: Static real-hand width for a scheduled SELF family.

    Returns:
        Identity support with a complete explanation lacking another positive copy.
    """
    # Keep all original premises; only their independent evaluation order changes.
    frame = _AbsenceFrame(
        copy_grounding.GroundingProblem(
            domains, valid, capacities, promised, promise_capacities, minimums,
            publicly_useful_bits,
        ),
        feasible, matching, target, eligible, weak_masks, visible_weak,
        occurrence_masks, incompatibilities, counters, independent_coverage,
    )
    leading = domains.shape[:-1]
    if math.prod(leading) <= 1:
        return _project_absence_frame(frame, self_hand_size=self_hand_size)

    # The outer HSM vmap keeps games parallel; this schedules the same within-game
    # frames as repair_grounding, without retaining their large factor banks.
    flat = _flatten_absence_frames(frame)
    active = flat.feasible & jnp.any(flat.target & flat.problem.card_valid, axis=-1)

    def calculate(row):
        """Construct and solve the original absence question for one active row.

        Args:
            row: Original flat frame coordinate selected by the shared scheduler.

        Returns:
            The exact target support word for this row.
        """
        # Each enabled row invokes the same solver once with the same constraints.
        return _project_absence_frame(
            jax.tree.map(lambda value: value[row], flat), self_hand_size=self_hand_size,
        )

    result = grounding_batches.map_active_rows(
        calculate, active, jnp.zeros_like(flat.feasible, dtype=jnp.uint32),
    )
    return result.reshape(leading)


def _choice_problem(choice, grid):
    """Read the original numerical premises of one complete semantic choice.

    Args:
        choice: Complete prepared constraints before any support union.
        grid: Original joint-frame geometry and physical copy limits.

    Returns:
        The existing GroundingProblem on unchanged semantic card coordinates.
    """
    # Every related question starts from these premises, never narrowed marginals.
    return copy_grounding.GroundingProblem(
        choice.domains, grid.valid, grid.capacities, choice.promised,
        choice.upper, choice.minimums, choice.live,
    )


def _prepare_choice_grounding(choice, grid, literal):
    """Prepare the ordinary question and prove exact literal-result reuse.

    Args:
        choice: Complete constraints with original positive-evidence provenance.
        grid: Singleton semantic frame and physical copy limits.
        literal: Exact original literal support and preferred assignment.

    Returns:
        Original semantic request, literal baseline and exact reuse proof.
    """
    # Unary equality alone cannot certify new relationships or useful-copy floors.
    feasible = literal.feasible & choice.visible
    reused = feasible & copy_grounding.literal_support_is_complete(
        choice.domains, choice.promised, choice.minimums, grid.valid, literal.identity_masks,
    )
    reused &= jnp.all(choice.occurrences == jnp.uint32(0xFFFFFFFF))
    reused &= ~jnp.any(choice.incompatibilities != 0)
    reused &= ~jnp.any((choice.counters.positions != 0) | (choice.counters.budgets < 0))
    problem, matching, occurrences = _choice_problem(choice, grid), literal.matching, choice.occurrences
    occurrences = jnp.broadcast_to(
        occurrences, problem.domains.shape[:-1] + occurrences.shape[-2:],
    )
    request = copy_grounding.GroundingRequest(
        problem, feasible, matching, occurrences, choice.incompatibilities, choice.counters,
    )
    baseline = copy_grounding.GroundedDomains(
        literal.identity_masks, feasible, matching,
    )
    return request, baseline, jnp.all(reused)


def _choice_request_geometry(request, self_hand_size):
    """Keep only real own-hand positions at the numerical preparation boundary.

    Args:
        request: Complete original request on semantic card coordinates.
        self_hand_size: Static real-hand width, or None for a foreign question.

    Returns:
        The same constraints on the selected numerical geometry.
    """
    # Pair restrictions and counters keep their original observer coordinates;
    # only the hand arrays and packed occurrence positions require compaction.
    if self_hand_size is None:
        return request
    problem, matching, occurrences = copy_grounding.compact_self_problem(
        request.problem, request.matching, request.occurrences, self_hand_size,
    )
    return request._replace(problem=problem, matching=matching, occurrences=occurrences)


def _choice_feasibility(request, baseline, reused, self_hand_size):
    """Solve one numerical geometry without asking for card-level answers.

    Args:
        request: Complete original semantic constraints and witness.
        baseline: Original Boolean feasibility retained by exact literal reuse.
        reused: Whether the original literal proof covers every current premise.
        self_hand_size: Static real-hand width, or None for foreign geometry.

    Returns:
        Complete Boolean feasibility on the original frame axes.
    """
    # Keep compact SELF factors next to their consumer; the existence query
    # never builds support masks or reconstructs a complete assignment.
    request = _choice_request_geometry(request, self_hand_size)
    return grounding_batches.run_if_needed(
        ~reused,
        lambda: copy_grounding.repair_request(
            request, recover_matching=None, feasibility_only=True,
        ),
        baseline,
    )


def choice_is_feasible(choice, grid, literal, self_hand_size, *, self_question=None):
    """Check one complete choice without requesting card-level answers.

    Args:
        choice: Complete restrictions of this exact explanation.
        grid: Original literal frame geometry and physical copy limits.
        literal: Original literal support and preferred assignment.
        self_hand_size: Static real-hand width, or None for a foreign frame.
        self_question: Optional shared owner phase, independent of game contents.

    Returns:
        Boolean feasibility on the original singleton frame axes.
    """
    # Reuse only an unchanged complete literal proof; new relationships still
    # enter the same exact solver used by detailed questions.
    request, baseline, reused = _prepare_choice_grounding(choice, grid, literal)
    solve = functools.partial(_choice_feasibility, request, baseline.feasible, reused)
    return (solve(self_hand_size) if self_question is None else jax.lax.cond(
        self_question, lambda: solve(self_hand_size), lambda: solve(None),
    ))


def _solve_choice_stage(
    stage, ordinary, *, request, baseline, reused, choice, grid, owner,
    eligible, sources, targets, needs_matching, self_hand_size,
):
    """Prepare and solve one ordinary or absence question at its exact width.

    Args:
        stage: Shared local index, with the ordinary question first.
        ordinary: Completed ordinary support used to certify absence suppliers.
        request: Original numerical premises before hand compaction.
        baseline: Complete literal support and preferred assignment.
        reused: Whether every original numerical premise matches the literal proof.
        choice: Complete original explanation and its retained constraints.
        grid: Original semantic hand coordinates.
        owner: Modeled owner's absolute seat.
        eligible: Original useful-card eligibility shared by target questions.
        sources: Original weak, visible, independent and role suppliers.
        targets: Requested semantic positions, empty when no targets are needed.
        needs_matching: Whether the ordinary stage needs an exact assignment.
        self_hand_size: Static real-hand width, or None for foreign geometry.

    Returns:
        Complete grounding restored to the original semantic card layout.
    """
    # Every factor is built at its actual numerical width, including SELF
    # absence factors. Preparation never pads SELF factors to foreign capacity.
    current = _choice_request_geometry(request, self_hand_size)
    width = current.problem.domains.shape[-1]
    prior = copy_grounding.GroundedDomains(
        baseline.identity_masks[..., :width], baseline.feasible, current.matching,
    )
    if targets.shape[0]:
        current = jax.lax.cond(
            stage == 0, lambda: current,
            lambda: _choice_absence_request(
                choice, grid, owner, ordinary, eligible, sources,
                targets[stage - 1], self_hand_size,
            ),
        )
    solved = grounding_batches.run_if_needed(
        ~((stage == 0) & reused),
        lambda: copy_grounding.repair_request(
            current, recover_matching=(None if needs_matching is False else
                                       (stage == 0) & needs_matching),
        ),
        prior,
    )
    return copy_grounding.restore_semantic_frame(solved, grid.valid.shape[-1])


def _choice_absence_inputs(choice, grid, physical, owner, enabled):
    """Prepare supplier facts once, only when this choice has target questions.

    Args:
        choice: Original complete choice, including evidence provenance.
        grid: Semantic frame with original literal owner domains.
        physical: Visible physical hand identities.
        owner: Absolute modeled-owner seat.
        enabled: Whether the current question requests any absence answers.

    Returns:
        Raw target eligibility and weak, visible, independent and role suppliers.
    """
    def prepare():
        """Keep target eligibility and independent suppliers on original cards.

        Returns:
            Facts shared unchanged by this complete choice's requested targets.
        """
        # Stable IDs recover raw eligibility before any support is narrowed.
        cards = jnp.concatenate((grid.outer_cards, grid.owner_cards), axis=-1)[0, 0, 0]
        eligible = jnp.where(
            cards[:, None, None] == choice.state.hand_card_ids[0, None],
            choice.raw.prompt_eligible_masks[0, 0, None], 0,
        )
        eligible = mask_reductions.union(eligible.reshape(cards.shape[0], -1), axis=-1)
        eligible &= choice.live[0, 0, 0]
        eligible = jnp.where(grid.valid[0, 0, 0], eligible, jnp.uint32(0))
        # Coupled facts require joint certificates; strict known cards still count.
        sources = weak_sources(
            choice.state, grid, choice.raw, physical, owner,
            public_trash=~choice.live[:, 0, 0],
            owner_domains=grid.owner_domains, selected_prerequisites=True,
            allow_live_sources=(
                jnp.all(choice.occurrences == jnp.uint32(0xFFFFFFFF))
                & jnp.all(choice.incompatibilities == 0) & jnp.all(choice.counters.positions == 0)
            ),
        )
        return eligible, sources

    # A support-only phase has padded target storage but no target consumer.
    empty = (
        jnp.zeros(grid.valid.shape[-1], jnp.uint32),
        (jnp.zeros_like(grid.domains), jnp.zeros(grid.valid.shape[:-1], jnp.uint32),
         jnp.zeros_like(grid.domains), jnp.zeros_like(grid.valid)),
    )
    return grounding_batches.run_if_needed(enabled, prepare, empty)


def _choice_absence_request(choice, grid, owner, repaired, eligible, sources, position,
                            self_hand_size):
    """Prepare one target question using the ordinary stage's exact assignment.

    Args:
        choice: Original complete choice, before projecting any target.
        grid: Unchanged semantic frame and physical limits.
        owner: Absolute modeled-owner seat.
        repaired: Complete ordinary support and canonical preferred assignment.
        eligible: Original useful-card eligibility by semantic position.
        sources: Shared weak, visible, independent, and established-role facts.
        position: Requested semantic position; invalid or absent means no target.
        self_hand_size: Static real-hand width, or None for foreign frames.

    Returns:
        Fully conditioned absence request on the same numerical geometry.
    """
    # Invalid positions match no card. Clipping protects only the eligibility read.
    target = (jnp.arange(grid.valid.shape[-1]) == position) & grid.valid
    card = jnp.clip(position, 0, eligible.shape[0] - 1)
    weak, visible, independent, roles = sources
    problem = _choice_problem(choice, grid)
    coverage = independent_source_coverage(
        repaired.identity_masks, grid.valid, target, grid.capacities,
        self_frame=choice.state.variant_outer[:, :, None] == owner,
        established_positive=roles, public_trash=~choice.live[..., None],
        source_domains=independent, problem=problem, matching=repaired.matching,
        feasible=repaired.feasible, self_hand_size=self_hand_size,
    )
    frame = _AbsenceFrame(
        problem, repaired.feasible, repaired.matching, target,
        jnp.broadcast_to(eligible[card], repaired.feasible.shape), weak, visible,
        choice.occurrences, choice.incompatibilities, choice.counters, coverage,
    )
    return _prepare_absence_request(frame, self_hand_size=self_hand_size)


def project_choice_support(
    choice, grid, physical, owner, literal, *, target_positions, recover_matching,
    self_hand_size=None, target_count=None, self_question=None,
):
    """Share one solver body across ordinary and requested absence questions.

    Args:
        choice: Complete original constraints and positive-evidence provenance.
        grid: Original singleton semantic frame and physical-copy limits.
        physical: Visible physical hand identities.
        owner: Absolute modeled-owner seat.
        literal: Original literal support and preferred complete assignment.
        target_positions: Requested positions in caller order, including padding.
        recover_matching: Whether the ordinary consumer needs an assignment.
            Absence questions always retain it internally for supplier proofs.
        self_hand_size: Static real-hand width, or None for foreign frames.
        target_count: Active leading target count for a fixed owner-question
            schedule, or None to visit every supplied position. Padding is not
            solved; this count must be between zero and the supplied width.
        self_question: Optional shared owner phase, independent of game contents.

    Returns:
        Complete ordinary support and requested absence masks, or None if unasked.
    """
    request, baseline, reused = _prepare_choice_grounding(choice, grid, literal)
    count = target_positions.shape[0]
    active_count = count if target_count is None else target_count
    eligible, sources = (_choice_absence_inputs(choice, grid, physical, owner, active_count > 0)
                         if count else (None, None))
    needs_matching = recover_matching | (active_count > 0)
    positions = jnp.arange(grid.valid.shape[-1])

    def visit(stage, carry):
        """Prepare, solve, and consume one question without retaining its scratch.

        Args:
            stage: Fixed local index, shared by games but independent of their data.
            carry: Completed ordinary proof and the short requested-target answers.

        Returns:
            Proof and target answers with this stage completed.
        """
        # Notes and supplier certificates need a witness; SELF premises do not.
        ordinary, answers = carry
        solve = functools.partial(
            _solve_choice_stage, stage, ordinary, request=request, baseline=baseline,
            reused=reused, choice=choice, grid=grid, owner=owner,
            eligible=eligible, sources=sources, targets=target_positions,
            needs_matching=needs_matching,
        )
        # Owner geometry is a shared phase. Keep the surrounding target loop,
        # supplier preparation and answer storage common to both hand widths.
        solved = (solve(self_hand_size=self_hand_size) if self_question is None else
            jax.lax.cond(self_question, lambda: solve(self_hand_size=self_hand_size),
                         lambda: solve(self_hand_size=None)))
        if not count:
            return solved, answers
        mask = mask_reductions.union(jnp.where(
            positions == target_positions[stage - 1], solved.identity_masks[0, 0, 0], 0,
        ))
        return jax.lax.cond(
            stage == 0, lambda: (solved, answers),
            lambda: (ordinary, answers.at[stage - 1].set(mask)),
        )

    # The loop never includes a game coordinate. One bounded solver workspace
    # serves each parallel game, and only ordinary proof plus short answers survive.
    ordinary, answers = jax.lax.fori_loop(
        0, 1 + active_count, visit,
        (literal, jnp.zeros(target_positions.shape, jnp.uint32)),
    )
    return ordinary, answers if count else None
