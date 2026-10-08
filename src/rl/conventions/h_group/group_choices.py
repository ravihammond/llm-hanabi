# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Enumerate bounded, complete choices of retained conditional Clue Groups.

Choices select Route prescriptions, original prerequisite candidates, and the
safe prefix assignments required by retained conditions. They allocate no
concrete-hand table or persistent observer variants. The caller compiles each
complete choice through the existing promise machinery.
"""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp

from rl.conventions.h_group import hsm_types
from rl.conventions.h_group import dependent_prefix
from rl.conventions.h_group import mask_reductions
from rl.conventions.h_group import observer_state
from rl.conventions.h_group import occurrence_counters
from rl.conventions.h_group import promise_records
from rl.conventions.h_group import prompt_order
from rl.conventions.h_group import route_constraints
from rl.conventions.h_group import route_state

MAX_COMBINATIONS = 256

# Combine these independent facts while visiting each original active member.
_GROUP_FORCED = 1
_GROUP_UNFORCED = 2
_GROUP_PENDING = 4


class ChoicePlan(NamedTuple):
    """Keep one frame's compact route and candidate choice counts.

    Attributes:
        keys: Clue-group/focus keys [R], with independent keys for legacy rows.
        membership: Original active Route membership [R].
        conditional: Rows belonging to a group needing paired repair [R].
        groups_complete: Whether conditional membership includes entire groups.
        representatives: First active row of each conditional group [R].
        weights: Complete prerequisite choices for each Route [R].
        group_weights: Sum of Route choices in each row's group [R].
        route_ends: Exclusive end of each active Route's group choice interval [R].
        candidate_bits: Packed original connector positions [R, K].
        attempted_bits: Packed supplier-eligible response positions [R, K].
        stable: Frame-relative identities on Stable Card IDs.
        owner_domains: Supplier knowledge before choosing any connector.
        unavailable: Public played or blocked identities before the response.
        stage_counts: Candidate choice counts [R, K].
        frame_cards: Original Stable Card IDs in matching order [C].
        frame_positions: Hidden frame positions on Stable Card IDs, or -1 [50].
        prefix_certificates: Packed independent-stage and fixed-reader proofs [R].
        count: Number of complete group combinations, capped above the budget.
        overflow: Whether the complete traversal exceeds its fixed budget.
    """

    keys: jax.Array
    membership: jax.Array
    conditional: jax.Array
    groups_complete: jax.Array
    representatives: jax.Array
    weights: jax.Array
    group_weights: jax.Array
    route_ends: jax.Array
    candidate_bits: jax.Array
    attempted_bits: jax.Array
    stable: jax.Array
    owner_domains: jax.Array
    unavailable: jax.Array
    stage_counts: jax.Array
    frame_cards: jax.Array
    frame_positions: jax.Array
    prefix_certificates: jax.Array
    count: jax.Array
    overflow: jax.Array


class ChoiceCursor(NamedTuple):
    """Locate a route combination and its dependent prefix success sets.

    Attributes:
        combination: Original complete connector combination number.
        outcomes: Prefix-set ordinals on group representative and stage coordinates.
    """

    combination: jax.Array
    outcomes: jax.Array


def pending_membership_union(state, membership):
    """Identify queries or observers containing an unfinished dependency.

    Args:
        state: Current Route prerequisite counts and public cursors.
        membership: Boolean query memberships [B, ..., R], or packed observer
            memberships [B, R] using uint32 bits.

    Returns:
        Boolean query flags or packed observer bits with the Route axis removed.
        The result retains the input membership dtype.
    """
    # A pending member proves that its group needs repair. Asking whether one
    # exists does not require propagating that status to its sibling Routes.
    pending = jnp.any(route_state.evidence_prerequisites(state), axis=-1)
    shape = (pending.shape[0],) + (1,) * (membership.ndim - 2) + (pending.shape[-1],)
    return mask_reductions.union(
        jnp.where(pending.reshape(shape), membership, jnp.zeros_like(membership)), -1
    )


def conditional_membership(state, membership):
    """Find complete alternative groups containing an unfinished dependency.

    Args:
        state: Current Route roles, cursors, and group identifiers.
        membership: Applicable Route flags [B, ..., R].

    Returns:
        Boolean flags with the membership shape for complete conditional groups.
    """
    # A ready Play remains an alternative to its sibling's pending Finesse.
    # Once every supplier finishes, ordinary focus unions suffice again.
    supplier = jnp.any(route_state.evidence_prerequisites(state), axis=-1)
    shape = (
        (state.route_group_id.shape[0],) + (1,) * (membership.ndim - 2) + (-1,)
    )
    keys = jnp.broadcast_to(route_state.group_keys(state).reshape(shape), membership.shape)
    conditional = membership & supplier.reshape(shape)
    present = route_state.group_masks(keys, conditional)
    return membership & present


def _card_domains(state, frame_cards, domains, physical):
    """Put hidden domains and visible physical facts on Stable Card IDs.

    Args:
        state: One-game current hand registry.
        frame_cards: Hidden assignment card IDs [C], with -1 for absent slots.
        domains: Hidden literal domains [C].
        physical: Exact physical hand masks [P, H].

    Returns:
        Stable identity masks [MAX_CARDS] and hidden-card flags of that shape.
    """
    # Hide the complete joint frame before any supplier is checked.
    hand_ids = state.hand_card_ids[0].reshape(-1)
    slots = jnp.where(hand_ids >= 0, hand_ids, hsm_types.MAX_CARDS)
    stable = observer_state.retained_public_constants(state)[0]
    stable = stable.at[slots].set(physical.reshape(-1), mode="drop")
    slots = jnp.where(frame_cards >= 0, frame_cards, hsm_types.MAX_CARDS)
    stable = stable.at[slots].set(domains, mode="drop")
    hidden = jnp.zeros((hsm_types.MAX_CARDS,), dtype=jnp.bool_)
    return stable, hidden.at[slots].set(True, mode="drop")


def _frame_positions(frame_cards):
    """Locate each original hidden card without revisiting hand coordinates.

    Args:
        frame_cards: Unique hidden Stable Card IDs, with -1 for absent slots.

    Returns:
        Signed-byte frame positions indexed by Stable Card ID, or -1 if visible.
    """
    # Equal observer and owner seats leave one hand absent. Give every absent
    # entry its own dropped index so only unique original cards enter the table.
    positions = jnp.arange(frame_cards.size, dtype=jnp.int8)
    targets = jnp.where(
        frame_cards >= 0, frame_cards, hsm_types.MAX_CARDS + positions
    )
    result = jnp.full((hsm_types.MAX_CARDS,), -1, jnp.int8)
    return result.at[targets].set(positions, mode="drop", unique_indices=True)


def _candidate_window(cards, indices, counts, kinds):
    """Keep original candidate positions still eligible for a response.

    Args:
        cards: Original Stable Card IDs on the last axis.
        indices: First remaining position in each response.
        counts: Number of original positions in each response.
        kinds: Prerequisite kinds selecting designated finesse positions.

    Returns:
        Boolean flags preserving original position and finesse rules.
    """
    # Draws never enter the original window; a finesse names one position.
    positions = jnp.arange(cards.shape[-1])
    retained = route_state.retained_candidates(cards, indices, counts)
    designated = (kinds & hsm_types.ROUTE_KIND_MASK) == int(hsm_types.RouteKind.FINESSE)
    return retained & (~designated[..., None] | (positions == indices[..., None]))


def _route_candidate_choices(
    state, row, pending, stable, hidden, omitted_card_id, owner_domains,
):
    """Count one active Route's original candidates and supplier attempts.

    Args:
        state: One-game Route candidate bank and prerequisite roles.
        row: Original active Route index.
        pending: Remaining prerequisite flags for this Route [K].
        stable: Frame-relative card domains [MAX_CARDS].
        hidden: Flags identifying cards in the matching frame [MAX_CARDS].
        omitted_card_id: Optional target whose own supplier obligation is omitted.
        owner_domains: Supplier knowledge before choosing any connector.

    Returns:
        Connector positions, supplier attempt positions, and stage choice counts.
    """
    # Remaining original candidates can supply a stage; draws cannot join it.
    cards = state.route_candidate_card_ids[0, row]
    safe = jnp.clip(cards, 0, hsm_types.MAX_CARDS - 1)
    kinds = state.route_prerequisite_kinds[0, row]
    retained = _candidate_window(
        cards, route_constraints.starts(state)[0, row], state.route_candidate_counts[0, row], kinds
    )
    matches = (
        stable[safe] & state.route_prerequisite_identity_masks[0, row, :, None]
    ) != 0
    supplier_eligible = retained & (
        owner_domains[safe] & state.route_prerequisite_identity_masks[0, row, :, None]
    ).astype(jnp.bool_)
    prompt = route_constraints.prompt_stages(state)[0, row]
    historical = route_constraints.stages(state)[0, row]
    # Original eligibility is encoded by the saved candidate window. A later
    # literal clue must not erase the safety condition on a preceding attempt.
    supplier_eligible = jnp.where(historical[..., None], retained, supplier_eligible)
    eligible = supplier_eligible & matches
    attempted = supplier_eligible & (stable[safe] != 0) & prompt[..., None]
    eligible &= route_constraints.eligible(state)[0, row]
    visible = eligible & ~hidden[safe]
    first_visible = visible & (jnp.cumsum(visible, axis=-1) == 1)
    candidates = jnp.where(
        (~prompt & jnp.any(visible, axis=-1))[..., None], first_visible, eligible
    )
    counts = jnp.sum(candidates, axis=-1)
    required = pending & (
        ((kinds & hsm_types.ROUTE_KIND_MASK) != int(hsm_types.RouteKind.CONDITIONAL_FINESSE))
        | historical
    )
    if omitted_card_id is not None:
        # Omit only a supported supplier's own claim. Original prefix geometry
        # can retain positions that no longer supply this stage's identity.
        contains_target = jnp.any(
            retained & route_constraints.eligible(state)[0, row]
            & (cards == omitted_card_id) & (cards >= 0), axis=-1
        )
        required &= ~contains_target
    bits = jnp.uint8(1) << jnp.arange(cards.shape[-1], dtype=jnp.uint8)
    candidate_bits = mask_reductions.union(
        jnp.where(candidates & required[..., None], bits, jnp.uint8(0)), -1
    )
    attempted_bits = mask_reductions.union(
        jnp.where(attempted, bits, jnp.uint8(0)), -1
    )
    return candidate_bits, attempted_bits, jnp.where(required, counts, 1).astype(jnp.uint8)


def _candidate_choices(state, stable, hidden, omitted_card_id, owner_domains):
    """Prepare original supplier choices only for retained Route rows.

    Args:
        state: One-game original Route bank and selected observer membership.
        stable: Frame-relative identity domains on Stable Card IDs.
        hidden: Flags identifying cards in the joint hidden frame.
        omitted_card_id: Optional target exempt from its supplier obligation.
        owner_domains: Supplier knowledge before choosing any connector.

    Returns:
        Candidate bits, attempt bits, and stage counts [R, K]. Inactive rows
        contribute no candidates and keep neutral stage counts of one.
    """
    # Preserve every active row, even when its focus cannot satisfy this frame.
    pending = route_state.evidence_prerequisites(state)[0]
    zeros = jnp.zeros(pending.shape, jnp.uint8)

    def prepare(row, accumulated):
        """Retain one original Route's geometry without compacting its position.

        Args:
            row: Active original Route index.
            accumulated: Candidate, attempt, and count arrays filled so far.

        Returns:
            Arrays including this Route's complete prerequisite choices.
        """
        # Candidate windows and omission rules remain unchanged within the row.
        values = _route_candidate_choices(
            state, row, pending[row], stable, hidden, omitted_card_id, owner_domains
        )
        return jax.tree.map(lambda bank, value: bank.at[row].set(value), accumulated, values)

    return promise_records.apply_active_records(
        state.route_variant_bits[0] != 0, prepare, (zeros, zeros, jnp.ones_like(zeros))
    )


def _group_counts(keys, membership, pending, weights, forced=None):
    """Count Route choices and select one representative per conditional group.

    Args:
        keys: Group/focus keys [R].
        membership: Original Route membership [R].
        pending: Original unfinished prerequisite flags [R].
        weights: Complete prerequisite choice counts [R].
        forced: Optional row-local requests to choose alternatives separately [R].

    Returns:
        Representatives, counts, interval ends, conditional rows, and a scalar
        certificate that conditional membership includes complete groups.
    """
    # Each active Route contributes to every row with its group key, including
    # inactive rows. This preserves the full count bank without scanning padding.
    rows = jnp.arange(keys.shape[0])
    forced = jnp.zeros_like(membership) if forced is None else forced
    flags = (
        jnp.where(forced, _GROUP_FORCED, _GROUP_UNFORCED)
        | jnp.where(pending, _GROUP_PENDING, 0)
    ).astype(jnp.uint8)

    def add_member(row, carry):
        """Add one active member and exclude later representatives of its group.

        Args:
            row: Original index of an active Route.
            carry: First-member flags, counts, interval ends, and group facts [R].

        Returns:
            Updated first-member flags, counts, interval ends, and group facts.
        """
        # Any earlier active member prevents a later row leading this group,
        # even when that earlier member is not itself conditional.
        first, totals, ends, groups = carry
        same = keys == keys[row]
        ends = ends.at[row].set(totals[row] + weights[row])
        totals += jnp.where(same, weights[row], 0)
        groups |= jnp.where(same, flags[row], jnp.uint8(0))
        return first & ~(same & (rows > row)), totals, ends, groups

    # Each interval is recorded once, before the next member extends its group.
    zeros = jnp.zeros(keys.shape, dtype=jnp.int32)
    first, totals, ends, groups = promise_records.apply_active_records(
        membership, add_member,
        (membership, zeros, zeros, jnp.zeros(keys.shape, jnp.uint8)),
    )
    conditional = membership & (((groups & _GROUP_PENDING) != 0) | forced)
    # Pending groups are complete. Otherwise, mixing forced and unforced active
    # members is the only way to leave part of a group outside the choice.
    complete = jnp.all(groups != (_GROUP_FORCED | _GROUP_UNFORCED))
    return (
        first & conditional, jnp.minimum(totals, MAX_COMBINATIONS + 1), ends,
        conditional, complete,
    )


def prepare_choices(
    state, frame_cards, domains, physical, omitted_card_id=None, forced_choices=None,
    *, independent=None, unreachable=0,
):
    """Prepare complete conditional choices for one observer/owner frame.

    Args:
        state: One-game bank with the selected observer mapped to membership bit 0.
        frame_cards: Hidden Stable Card IDs [C].
        domains: Literal hidden-card masks [C].
        physical: Exact visible hand facts [P, H].
        omitted_card_id: Optional target exempt from its own focus and supplier
            constraints in a Convention Trash comparison.
        forced_choices: Optional Route membership requiring separate alternatives,
            including prospective connections without established Play stages.
        independent: Direct identity restrictions on Stable Card IDs.
        unreachable: Public played or blocked identities for this game.

    Returns:
        ChoicePlan preserving every original stage and candidate position.
    """
    # Count only structurally possible prescriptions; matching will check their
    # joint physical and useful-copy compatibility after a whole choice exists.
    membership = state.route_variant_bits[0] != 0
    pending = jnp.any(route_state.evidence_prerequisites(state)[0], axis=-1)
    stable, hidden = _card_domains(state, frame_cards, domains, physical)
    if independent is None:
        independent = jnp.full(stable.shape, hsm_types.FULL_IDENTITY_MASK)
    owner_domains = jnp.where(hidden, stable, hsm_types.FULL_IDENTITY_MASK) & independent
    candidate_bits, attempted_bits, counts = _candidate_choices(
        state, stable, hidden, omitted_card_id, owner_domains
    )
    focus = jnp.clip(state.route_focus_card_id[0], 0, hsm_types.MAX_CARDS - 1)
    compatible = (stable[focus] & state.route_identity_mask[0]) != 0
    if omitted_card_id is not None:
        compatible |= state.route_focus_card_id[0] == omitted_card_id
    weights = jnp.prod(counts, axis=-1, dtype=jnp.int32)
    weights = jnp.where(membership & compatible, weights, 0)
    keys = route_state.group_keys(state)[0]
    representatives, totals, route_ends, conditional, complete = _group_counts(
        keys, membership, pending, weights, forced_choices
    )

    def multiply(total, factor):
        """Combine bounded group counts without integer overflow.

        Args:
            total: Bounded count for one collection of groups.
            factor: Bounded count for another collection of groups.

        Returns:
            The combined count, saturated just above traversal capacity.
        """
        # Nonnegative capped products are associative, including impossible groups
        # with zero choices. Both operands stay small enough for exact int32 math.
        return jnp.minimum(total * factor, MAX_COMBINATIONS + 1)

    count = jax.lax.reduce(
        jnp.where(representatives, totals, 1), jnp.int32(1), multiply,
        dimensions=(0,),
    )
    return ChoicePlan(
        keys, membership, conditional, complete,
        representatives,
        weights,
        totals,
        route_ends,
        candidate_bits,
        attempted_bits,
        stable,
        owner_domains,
        jnp.asarray(unreachable, jnp.uint32),
        counts,
        frame_cards,
        _frame_positions(frame_cards),
        jnp.zeros(keys.shape, dtype=jnp.uint16),
        count,
        count > MAX_COMBINATIONS,
    )


def _prefix_reader_groups(state, plan, prefix, historical):
    """Index groups whose later-dependent prefixes read each original domain.

    Args:
        state: Scalar bank including prospective Route rows.
        plan: Complete original group membership and keys.
        prefix: Potential attempted prefixes on original Route-stage coordinates.
        historical: Whether each source stage retains a historical prefix.

    Returns:
        Minimum and maximum reader group keys indexed by Stable Card ID.
    """
    # Keep original readers even when another proof might later fold them. This
    # avoids using two proposed folds to justify each other through shared cards.
    reads = prefix & _later_stage_dependencies(
        plan.candidate_bits, plan.attempted_bits, historical
    )[..., None]
    minimum = jnp.full((hsm_types.MAX_CARDS,), jnp.iinfo(jnp.int32).max, jnp.int32)
    maximum = jnp.full((hsm_types.MAX_CARDS,), jnp.iinfo(jnp.int32).min, jnp.int32)

    def include(row, tables):
        """Add one retained group's domain readers to both small tables.

        Args:
            row: Original Route row, including inactive padding.
            tables: Minimum and maximum group keys indexed by Stable Card ID.

        Returns:
            Updated tables with absent cards and inactive rows contributing nothing.
        """
        # Focus meanings and fixed connectors impose assignment constraints;
        # only these prefix readers count colors from changing domain unions.
        cards = state.route_candidate_card_ids[0, row].reshape(-1)
        included = plan.membership[row] & reads[row].reshape(-1) & (cards >= 0)
        slots = jnp.where(included, cards, hsm_types.MAX_CARDS)
        keys = jnp.broadcast_to(plan.keys[row], slots.shape)
        low, high = tables
        return low.at[slots].min(keys, mode="drop"), high.at[slots].max(keys, mode="drop")

    return jax.lax.fori_loop(0, plan.keys.size, include, (minimum, maximum))


def _isolated_prefixes(state, plan):
    """Find potential prefixes with no other group's dependent domain reader.

    Args:
        state: Scalar original Route bank, including incoming alternatives.
        plan: Complete query plan before decoding any group or connector.

    Returns:
        Potential original prefixes, historical flags, and isolated-stage flags.
    """
    # Potential prefixes include every attempted card before any possible final
    # connector; consumed-card pruning can only shrink this conservative set.
    cards = state.route_candidate_card_ids[0]
    positions = jnp.arange(cards.shape[-1])
    bits = jnp.uint8(1) << positions.astype(jnp.uint8)
    connectors = (plan.candidate_bits[..., None] & bits) != 0
    last = jnp.max(jnp.where(connectors, positions, -1), axis=-1)
    prefix = ((plan.attempted_bits[..., None] & bits) != 0)
    prefix &= (positions < last[..., None]) & (cards >= 0)
    historical = route_constraints.stages(state)[0]
    minimum, maximum = _prefix_reader_groups(state, plan, prefix, historical)
    low, high = minimum[jnp.maximum(cards, 0)], maximum[jnp.maximum(cards, 0)]
    # A single reader still blocks a different group; min<max alone misses it.
    keys = plan.keys[:, None, None]
    other_reader = (low != jnp.iinfo(jnp.int32).max) & ((low != keys) | (high != keys))
    isolated = ~jnp.any(prefix & other_reader, axis=-1)
    return prefix, historical, isolated


def fold_live_prefixes(state, plan, enabled):
    """Share original reader geometry across both certified live-prefix folds.

    Args:
        state: Scalar original Route bank, including incoming alternatives.
        plan: Complete query plan before decoding any group or connector.
        enabled: Shared omission, observer, and deferred-certificate safety gate.

    Returns:
        Plan with independent unions and bounded fixed-reader counter factors.
    """
    # Both proofs read the unchanged original windows and memberships. Preparing
    # them once avoids retaining a second identical reader sweep in each query.
    prefix, historical, isolated = _isolated_prefixes(state, plan)
    # Even a potentially consumed later Prompt keeps the original paired path.
    later = _later_stage_dependencies(
        plan.candidate_bits, plan.attempted_bits, jnp.ones_like(historical)
    )
    fold = isolated & ~later & ~historical & jnp.any(prefix, axis=-1)
    fold &= (plan.membership & plan.conditional)[:, None] & enabled
    independent = dependent_prefix.pack_independent(fold)
    plan = plan._replace(prefix_certificates=independent)
    # Dependent certification still observes the final independent eligibility,
    # including query-mode exclusions; unsupported sources retain traversal.
    certificates = dependent_prefix.certificates(state, plan, isolated, enabled)
    # A rejected dependent proof must not erase independently certified stages.
    return plan._replace(prefix_certificates=independent | certificates)


def _later_stage_dependencies(candidate_bits, attempted_bits, historical):
    """Find later stages that consume a prefix's completed identities.

    Args:
        candidate_bits: Active connector positions with a final stage axis.
        attempted_bits: Possible Prompt attempts on the same stage coordinates.
        historical: Whether each source stage retains a historical prefix.

    Returns:
        Boolean dependency flags on the original source-stage coordinates.
    """
    # A historical prefix matters downstream only when another Prompt tests
    # playability. Fixed Play and Finesse connectors impose their identities
    # directly, while their consumed-card geometry is independent of identity.
    stages = jnp.arange(candidate_bits.shape[-1])
    later = (candidate_bits[..., None, :] != 0) & (stages[None] > stages[:, None])
    consumes = ~historical[..., None] | (attempted_bits[..., None, :] != 0)

    # Keep the existing live-prefix pairing until its separate equivalence
    # proof is established. Static attempts conservatively include positions
    # that earlier stages may consume; omitted stages have no candidate bits.
    return jnp.any(later & consumes, axis=-1)


def _stage_attempts(state, plan, route, position, selected, attempted, domains,
                    completed, ordinal):
    """Prepare one stage while preserving dependencies on earlier incidental plays.

    Args:
        state: Original scalar Route bank.
        plan: Prepared frame geometry and original candidates.
        route: Chosen Route row.
        position: Original prerequisite stage.
        selected: Fixed connector position in its candidate window.
        attempted: Original eligible positions not consumed by earlier stages.
        domains: Current candidate identity domains.
        completed: Exact identities supplied by earlier stages of this choice.
        ordinal: Earlier-stage prefix outcome requested by the traversal.

    Returns:
        Stage results and whether its historical distinctness must be retained.
    """
    # Keep outcomes paired through their last identity-dependent consumer.
    history = route_constraints.stages(state)[0, route]
    later = _later_stage_dependencies(
        plan.candidate_bits[route], plan.attempted_bits[route], history
    )[position]
    historical = history[position]
    unavailable = jnp.where(
        historical,
        state.route_constraint_unavailable[0, route] & hsm_types.FULL_IDENTITY_MASK,
        plan.unavailable,
    )
    required = state.route_prerequisite_identity_masks[0, route, position]
    unavailable = prompt_order.stage_unavailable_mask(state, route, position, unavailable | completed)
    certificate = plan.prefix_certificates[route]
    attempts = jax.lax.cond(
        dependent_prefix.enabled(certificate) & (position == dependent_prefix.source_stage(plan, route)),
        lambda: dependent_prefix.stage_attempts(
            certificate, attempted, selected, required, unavailable, domains,
        ),
        lambda: prompt_order.stage_attempts(
            attempted, selected, required, unavailable, domains, ordinal, later,
            historical=historical,
            fold_live_prefix=dependent_prefix.independent(certificate, position),
        ),
    )
    return attempts, historical


def _retain_historical_prefix(occurrences, prefix, positions, stable, historical, width):
    """Conjoin a fixed original prefix's all-different relation in frame order.

    Args:
        occurrences: Allowed identity occupancy subsets packed as [25, words].
        prefix: Successful original positions preceding the chosen connector.
        positions: Hidden frame positions, or -1 for visible and removed cards.
        stable: Original candidate identity masks including public constants.
        historical: Whether the prefix retains a past successful play sequence.
        width: Static hidden-frame width, at most ten cards.

    Returns:
        The original bank intersected with this prefix's exact occurrence factor.
    """
    # Visible and removed originals consume the same prefix identity capacity
    # as hidden cards. They never acquire a new hidden slot or a drawn card's ID.
    hidden = positions >= 0
    bits = jnp.uint32(1) << jnp.maximum(positions, 0).astype(jnp.uint32)
    hidden_prefix = mask_reductions.union(jnp.where(prefix & hidden, bits, 0))
    visible_counts = jnp.sum(
        (prefix & ~hidden)[:, None]
        & ((stable[:, None] & hsm_types.IDENTITY_BITS) != 0), axis=0,
    )
    subsets = jnp.arange(1 << width, dtype=jnp.uint32)
    hidden_counts = jax.lax.population_count(subsets & hidden_prefix)
    allowed = (visible_counts[:, None] + hidden_counts[None]) <= 1
    allowed = jnp.pad(allowed, ((0, 0), (0, occurrences.shape[-1] * 32 - subsets.size)),
                      constant_values=True)
    word_bits = jnp.uint32(1) << jnp.arange(32, dtype=jnp.uint32)
    packed = mask_reductions.union(jnp.where(
        allowed.reshape(occurrences.shape + (32,)), word_bits, jnp.uint32(0)
    ), -1)
    return occurrences & jnp.where(historical, packed, jnp.uint32(0xFFFFFFFF))


def _choose_stage(position, carry, state, plan, route, outcomes, group_row):
    """Decode one original candidate and restrict its hidden frame position.

    Args:
        position: Prerequisite position being visited.
        carry: Index, domains, feasibility, consumed cards, completed identities,
            counts, and packed occurrence factors.
        state: One-game Route bank.
        plan: Prepared frame choice counts.
        route: Selected Route index.
        outcomes: Chosen success-set ordinals on original stage coordinates.
        group_row: Group representative determining traversal dependency order.

    Returns:
        Updated stage state preserving the shared occurrence factors.
    """
    # Keep the original witness position even when its identity is visible.
    index, local, feasible, consumed, completed, outcome_counts, occurrences, counters = carry
    count = jnp.maximum(plan.stage_counts[route, position], 1)
    ordinal = index % count
    cards = state.route_candidate_card_ids[0, route, position]
    bits = jnp.uint8(1) << jnp.arange(cards.shape[-1], dtype=jnp.uint8)
    candidates = (plan.candidate_bits[route, position] & bits) != 0
    selected = candidates & (jnp.cumsum(candidates) - 1 == ordinal)
    safe = jnp.clip(cards, 0, hsm_types.MAX_CARDS - 1)
    attempted = (plan.attempted_bits[route, position] & bits) != 0
    attempted &= ~consumed[safe]
    positions = plan.frame_positions[safe]
    hidden = (cards >= 0) & (positions >= 0)
    frame_indices = jnp.maximum(positions, 0)
    domains = plan.stable[safe] & plan.owner_domains[safe]
    domains &= jnp.where(hidden, local[frame_indices], hsm_types.FULL_IDENTITY_MASK)
    attempts, historical = _stage_attempts(
        state, plan, route, position, selected, attempted, domains, completed,
        outcomes[group_row, position],
    )
    restrictions, played, advanced, alternatives = attempts
    counters = dependent_prefix.append(
        counters, plan.prefix_certificates[route], position == dependent_prefix.source_stage(plan, route),
        played & ~selected,
        positions, restrictions,
    )
    occurrences = _retain_historical_prefix(
        occurrences, played & ~selected, positions, plan.stable[safe], historical, local.size
    )
    # Original candidates are unique within a stage; absent and visible entries
    # receive distinct dropped indices instead of overwriting hidden restrictions.
    targets = jnp.where(hidden, positions, local.size + jnp.arange(cards.size))
    local = local.at[targets].set(
        local[frame_indices] & restrictions, mode="drop", unique_indices=True
    )
    # A dead prefix cannot acquire meaningful descendants in another group.
    outcome_counts = outcome_counts.at[group_row, position].set(
        jnp.where(feasible, alternatives, 1).astype(jnp.uint8)
    )
    feasible &= (alternatives > 0) & jnp.all(
        ~played | hidden | ((plan.stable[safe] & restrictions) != 0)
    )
    targets = jnp.where(cards >= 0, cards, hsm_types.MAX_CARDS + jnp.arange(cards.size))
    consumed = consumed.at[targets].set(
        consumed[safe] | played, mode="drop", unique_indices=True
    )
    return (index // count, local, feasible, consumed, completed | advanced,
            outcome_counts, occurrences, counters)


def decode_choice(state, plan, cursor):
    """Decode one complete combination into Route membership and restrictions.

    Args:
        state: One-game Route bank, unchanged by decoding.
        plan: Complete choice counts and original candidate coordinates.
        cursor: Original connector combination and dependent prefix-set ordinals.

    Returns:
        Selected Routes, restrictions, attempt feasibility, prefix-set counts,
        packed identity occurrence factors, and four observer count factors.
    """
    # Independent unconditional groups retain their existing inexpensive union.
    selected = plan.membership & ~plan.conditional
    local = jnp.full(plan.frame_cards.shape, hsm_types.FULL_IDENTITY_MASK)
    words = max(1, ((1 << plan.frame_cards.size) + 31) // 32)
    occurrences = jnp.full((hsm_types.NUM_IDENTITIES, words), jnp.uint32(0xFFFFFFFF))

    def choose(row, carry):
        """Select one Route and all its prerequisites for the current group.

        Args:
            row: Active group representative.
            carry: Combination index, membership, domains, feasibility, outcome
                counts, and shared occurrence factors.

        Returns:
            The same tuple after selecting this group's complete prescription.
        """
        # Weighted route intervals include every candidate combination.
        remaining, membership, restrictions, feasible, outcome_counts, factors, counters = carry
        radix = jnp.maximum(plan.group_weights[row], 1)
        ordinal = remaining % radix
        route = jnp.argmax(
            (plan.keys == plan.keys[row]) & (plan.route_ends > ordinal)
        )
        candidate_index = ordinal - (plan.route_ends[route] - plan.weights[route])
        # Omitted stages have no witness; visible Prompt witnesses still check
        # the safety of the original attempts that precede them.
        stages = plan.candidate_bits[route] != 0
        _, narrowed, feasible, _, _, outcome_counts, factors, counters = promise_records.apply_active_records(
            stages,
            lambda stage, values: _choose_stage(
                stage, values, state, plan, route, cursor.outcomes, row
            ),
            (candidate_index, restrictions, feasible,
             jnp.zeros((hsm_types.MAX_CARDS,), jnp.bool_), jnp.uint32(0), outcome_counts,
             factors, counters),
        )
        return (remaining // radix, membership.at[route].set(True), narrowed,
                feasible, outcome_counts, factors, counters)

    # Most Route rows are not group representatives. Skip their entire stage
    # decoder instead of calculating and then discarding the same restrictions.
    counters = occurrence_counters.Counters(
        jnp.zeros((4,), jnp.uint32), jnp.zeros((4,), jnp.uint32), jnp.zeros((4,), jnp.int8)
    )
    _, selected, local, feasible, counts, occurrences, counters = promise_records.apply_active_records(
        plan.representatives, choose,
        (cursor.combination, selected, local, jnp.asarray(True),
         jnp.ones_like(cursor.outcomes), occurrences, counters),
    )
    return selected, local, feasible, counts, occurrences, counters


def first_choice(plan):
    """Start a complete traversal without allocating any identity assignments.

    Args:
        plan: Original route and stage geometry for one scalar frame.

    Returns:
        The first connector combination with every prefix ordinal reset.
    """
    # The small cursor records only semantic alternatives, never a hand world.
    return ChoiceCursor(jnp.int32(0), jnp.zeros_like(plan.stage_counts, dtype=jnp.uint8))


def next_choice(cursor, counts):
    """Advance dependent prefix alternatives before the next connector choice.

    Args:
        cursor: Current complete connector and prefix-set selection.
        counts: Outcome counts computed under this selection's earlier stages.

    Returns:
        The next selection, resetting all ordinals after the changed stage.
    """
    # Later counts depend on earlier outcomes, so they cannot retain old ordinals.
    positions = jnp.arange(counts.size).reshape(counts.shape)
    available = cursor.outcomes.astype(jnp.int32) + 1 < counts
    position = jnp.max(jnp.where(available, positions, -1))
    next_outcomes = jnp.where(
        positions > position, jnp.uint8(0),
        cursor.outcomes + (positions == position).astype(jnp.uint8),
    )
    return ChoiceCursor(cursor.combination + (position < 0), next_outcomes)


def has_prefix_alternatives(state, plan):
    """Identify plans whose capacity also depends on incidental colour plays.

    Args:
        state: Original scalar route bank.
        plan: Prepared original connector choices and observer-safe domains.

    Returns:
        Whether prefix alternatives may expand the original connector count.
    """
    # Use the same dependency decision as the stage compiler: later fixed
    # connectors do not multiply a historical prefix's exact occurrence factor.
    later = _later_stage_dependencies(
        plan.candidate_bits, plan.attempted_bits, route_constraints.stages(state)[0]
    )
    needs_outcomes = later & ((plan.stage_counts > 1) | (
        route_constraints.stages(state)[0] & (plan.attempted_bits != 0)
    ))
    # This local count check decodes all stages without storing a Boolean plan leaf.
    needs_outcomes &= ~dependent_prefix.independent(
        plan.prefix_certificates[:, None], jnp.arange(needs_outcomes.shape[-1])
    )
    return jnp.any(
        (plan.membership & plan.conditional)[:, None]
        & needs_outcomes & route_constraints.prompt_stages(state)[0]
    )
