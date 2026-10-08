# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Prove identity coverage using exclusions in the shared assignment solver."""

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
    public_trash=0, source_domains=0, problem, matching, feasible,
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
    covered = _coexisting_live_sources(problem, matching, feasible, target, live & ~strict)
    covered |= mask_reductions.union(jnp.where(valid & ~target, strict, 0), -1)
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


def _absence_frame_support(frame):
    """Build and consume one frame's exact supplier-exclusion factors.

    Args:
        frame: Original domains, complete constraints and independent suppliers.

    Returns:
        Target support with a complete explanation lacking another positive copy.
    """
    # Build the factor bank only where it is immediately consumed by the solver.
    problem = frame.problem
    restricted, factors = prepare_absence(
        problem.domains, problem.card_valid, problem.promised, problem.promise_capacities,
        frame.target, frame.eligible, frame.weak_masks, frame.visible_weak,
        problem.publicly_useful_bits, occurrence_masks=frame.occurrence_masks,
        independent_coverage=frame.independent_coverage,
    )
    enabled = frame.feasible & jnp.any(frame.target & problem.card_valid, axis=-1)
    grounded = copy_grounding.repair_grounding(
        restricted, problem.card_valid, problem.capacities, enabled, frame.matching,
        promised=problem.promised, promise_capacities=problem.promise_capacities,
        promise_minimums=problem.promise_minimums, publicly_useful_bits=problem.publicly_useful_bits,
        occurrence_masks=factors, incompatibilities=frame.incompatibilities, counters=frame.counters,
    )
    return mask_reductions.union(jnp.where(
        frame.target & problem.card_valid, grounded.identity_masks, 0,
    ), -1)


def absence_support(
    domains, valid, capacities, promised, promise_capacities, minimums,
    feasible, matching, target, eligible, weak_masks, visible_weak,
    publicly_useful_bits, *, occurrence_masks=None, incompatibilities=None, counters=None,
    independent_coverage=0,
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
        return _absence_frame_support(frame)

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
        return _absence_frame_support(jax.tree.map(lambda value: value[row], flat))

    result = grounding_batches.map_active_rows(
        calculate, active, jnp.zeros_like(flat.feasible, dtype=jnp.uint32),
    )
    return result.reshape(leading)


def project_choice_absence(
    choice, grid, physical, owner, repaired, eligible,
):
    """Project raw absence modes inside one choice before alternative unions.

    Args:
        choice: Complete constraints and original positive-evidence provenance.
        grid: Original joint-frame geometry with singleton leading axes.
        physical: Visible physical hand identities [1, P, H].
        owner: Absolute modeled-owner seat.
        repaired: Complete ordinary support and its matching seed.
        eligible: Raw target eligibility [C], before any support projection.

    Returns:
        Absence support [C] accounting for weak and strong positive sources.
    """
    weak, visible, independent, roles = weak_sources(
        choice.state, grid, choice.raw, physical, owner,
        public_trash=~choice.live[:, 0, 0],
        owner_domains=grid.owner_domains,
        selected_prerequisites=True,
        # Coupled factors can make a donor live only while the target is absent.
        # Strict identities still qualify; conditional roles use the joint proof.
        allow_live_sources=(
            jnp.all(choice.occurrences == jnp.uint32(0xFFFFFFFF))
            & jnp.all(choice.incompatibilities == 0) & jnp.all(choice.counters.positions == 0)
        ),
    )
    positions = jnp.arange(eligible.shape[0])

    def refine(card, result):
        """Check one target against this complete explanation's other sources.

        Args:
            card: Frame-card index whose absence support is requested.
            result: Accumulated absence masks on frame-card coordinates.

        Returns:
            Masks with the current target's exact weak-positive comparison.
        """
        # Hold this target apart while testing whether the other cards cover it.
        target = (positions == card) & grid.valid
        absent = absence_support(
            choice.domains, grid.valid, grid.capacities, choice.promised,
            choice.upper, choice.minimums,
            repaired.feasible, repaired.matching, target,
            jnp.broadcast_to(eligible[card], repaired.feasible.shape), weak, visible,
            choice.live, occurrence_masks=choice.occurrences,
            incompatibilities=choice.incompatibilities, counters=choice.counters,
            independent_coverage=independent_source_coverage(
                repaired.identity_masks, grid.valid, target, grid.capacities,
                self_frame=choice.state.variant_outer[:, :, None] == owner,
                established_positive=roles,
                public_trash=~choice.live[..., None], source_domains=independent,
                problem=copy_grounding.GroundingProblem(
                    choice.domains, grid.valid, grid.capacities, choice.promised,
                    choice.upper, choice.minimums, choice.live,
                ),
                matching=repaired.matching, feasible=repaired.feasible,
            ),
        )
        return result.at[card].set(absent[0, 0, 0])

    # Strong-only queries use the same raw mode; no projected baseline is needed.
    return jax.lax.fori_loop(
        0, eligible.shape[0], refine, jnp.zeros_like(eligible),
    )
