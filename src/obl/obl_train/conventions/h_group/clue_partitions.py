# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Split observer possibilities when a clue's meaning depends on a card.

Use refine_clue_variants to find the card-identity tests that can change a side
touch or connection. Search those choices, check complete clue meanings, and
save the accepted children only where they fit. Shapes use B games, V original
variants, P players, H hand slots, Q identity tests, and N=B*V rows. Each game
has MAX_OBSERVER_VARIANTS available child slots.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import NamedTuple

import jax
import jax.numpy as jnp

from obl.obl_train.conventions.h_group import clue_analysis
from obl.obl_train.conventions.h_group import clue_partition_search
from obl.obl_train.conventions.h_group import connection_semantics
from obl.obl_train.conventions.h_group import good_touch_semantics
from obl.obl_train.conventions.h_group import hsm_types
from obl.obl_train.conventions.h_group import observer_state


class _CluePredicates(NamedTuple):
    """Store card-identity tests that may change a clue's meaning.

    List the side-touch and prerequisite identities to test. Mark the observer's
    hand slots relevant to each test in eligible, and use enabled to limit the
    work to accepted outside-observer clue rows.

    Attributes:
        identities: Packed masks [B, V, Q] for side identities and
            prerequisites.
        eligible: Boolean [B, V, Q, H] observer slots eligible for each test.
        enabled: Boolean [B, V] outside-observer rows for giver-approved clues.
    """

    identities: jax.Array
    eligible: jax.Array
    enabled: jax.Array


class _ChildPlan(NamedTuple):
    """Store proposed child-hand restrictions before saving them.

    Keep each original parent's proposed guards and the flags marking which
    children to retain. Mark games without enough shared variant space in
    failed. Let the planner check these guards in temporary state before saving
    any children.

    Attributes:
        guards: Packed masks [B, V, MAX_OBSERVER_VARIANTS, H] by original parent
            and child. Entries whose valid bit is false have no meaning.
        valid: Boolean [B, V, MAX_OBSERVER_VARIANTS] retained children.
        failed: Boolean [B] indicating insufficient shared variant capacity.
    """

    guards: jax.Array
    valid: jax.Array
    failed: jax.Array


class _PartitionInputs(NamedTuple):
    """Store the original clue data and child-meaning checkers.

    Collect the original state, observer views, identity tests, and selected
    parents. Supply callbacks that check all allocated children together or
    check completed hand restrictions as the search reaches them.

    Attributes:
        state: Immutable pre-clue HSMState for B games.
        views: Safe original observer projections with leading axes [B, V].
        predicates: Identity tests and eligible slots in the original variants.
        projection: Original focus groups and literal constraints with N rows.
        selected: Boolean [B, V] original parents needing guard refinement.
        prepare_meaning: Callable(state) returning a terminal-guard validator
            with signature (state, parents, guards, selected) -> bool[B, P].
        evaluate_all_meanings: Callable(state) returning bool[B, V] acceptance
            for all independently allocated scratch variants in that state.
    """

    state: hsm_types.HSMState
    views: hsm_types.SafeProjection
    predicates: _CluePredicates
    projection: hsm_types.CluePromiseProjection
    selected: jax.Array
    prepare_meaning: Callable
    evaluate_all_meanings: Callable


def _connection_predicates(
    pre: hsm_types.PreAction,
    analysis: clue_analysis.ClueAnalysis,
    cards: jax.Array,
    gotten: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Find prerequisite identities and observer cards worth testing.

    Read prerequisites from connection plans supported by the clue's focus.
    Allow tests on cards that already count as clued. For a first prerequisite,
    also allow the observer's Finesse-position card when that player acts
    between the giver and recipient.

    Args:
        pre: Selected clue facts with N flattened observer rows.
        analysis: Unconditioned clue evidence with compact prerequisite plans.
        cards: Int Stable Card IDs [N, H] in each outer observer's hand.
        gotten: Boolean [N, H] cards already touched by a clue.

    Returns:
        A tuple of packed prerequisite masks [N, L * K] and eligible observer
        slots [N, L * K, H], where L is the compact focus-lane count and K the
        prerequisite-stage count. Gotten cards may satisfy any stage; an
        intervening player's finesse position is eligible only at the first
        stage. Unsupported focus lanes contribute zero predicates.
    """
    plan = analysis.connection_plan
    supported = (
        plan.identity_mask & pre.focus_visible_identity_mask[:, None]
    ) != 0
    masks = jnp.where(
        supported[..., None], plan.prerequisite_masks, jnp.uint32(0)
    )
    identities = masks.reshape(masks.shape[0], -1)
    candidate_cards, _, candidate_valid = (
        connection_semantics.finesse_positions(pre.view)
    )
    row = jnp.arange(cards.shape[0])
    outer = jnp.clip(pre.view.outer_observer, 0, candidate_cards.shape[1] - 1)
    players = candidate_cards.shape[1]
    distance = (outer - pre.actor) % players
    between = (distance > 0) & (
        distance < (pre.target_player - pre.actor) % players
    )
    finesse = cards == candidate_cards[row, outer, None]
    finesse &= (candidate_valid[row, outer] & between)[:, None]
    first = jnp.tile(jnp.arange(masks.shape[-1]) == 0, masks.shape[1])
    # Deferred owners are resolved by public responses, without hand branches.
    established = (
        plan.prerequisite_kinds != int(hsm_types.RouteKind.CONDITIONAL_FINESSE)
    ).reshape(identities.shape)
    eligible = gotten[:, None] | (
        first[None, :, None] & finesse[:, None] & established[..., None]
    )
    return identities, eligible


def _clue_predicates(
    views: hsm_types.SafeProjection,
    pre: hsm_types.PreAction,
    analysis: clue_analysis.ClueAnalysis,
    enabled: jax.Array,
) -> _CluePredicates:
    """Collect card tests for side touches and connection prerequisites.

    Read new non-Trash side touches and collect the identities they could have.
    Match those identities to the observer's clued cards, add the connection
    tests, and reshape the results by game and variant. Enable only active clues
    where the outer observer is not the recipient.

    Args:
        views: Safe projections with leading axes [B, V].
        pre: Selected clue facts flattened to N = B * V rows.
        analysis: Unconditioned clue evidence aligned with pre.
        enabled: Boolean [B] games whose giver accepted the original clue.

    Returns:
        Predicate masks [B, V, Q], eligible slots [B, V, Q, H], and enabled
        parents [B, V]. Q combines 25 possible side identities with the compact
        prerequisite lanes. Receiver variants and non-clue rows are disabled.
    """
    # Combine side-touch questions with the clue's established dependencies.
    batch_size, variants = views.variant_active.shape
    hand_size = views.hand_card_ids.shape[-1]
    geometry = good_touch_semantics.selected_clue_geometry(pre.view, pre)
    side = geometry.newly_touched & (
        geometry.card_ids != pre.focus_card_id[:, None]
    )
    side &= ~analysis.good_touch.known_trash_by_card
    relevant = jnp.bitwise_or.reduce(
        jnp.where(side, geometry.recipient_identity_masks, jnp.uint32(0)),
        axis=-1,
    )
    identities = jnp.where(
        (relevant[:, None] & hsm_types.IDENTITY_BITS) != 0,
        hsm_types.IDENTITY_BITS,
        jnp.uint32(0),
    )
    row = jnp.arange(pre.active.shape[0])
    outer = jnp.clip(
        pre.view.outer_observer, 0, views.hand_card_ids.shape[2] - 1
    )
    cards = pre.view.hand_card_ids[row, outer]
    gotten = (cards >= 0) & pre.view.gotten[
        row[:, None], jnp.clip(cards, 0, hsm_types.MAX_CARDS - 1)
    ]
    side_eligible = jnp.broadcast_to(
        gotten[:, None], identities.shape + (hand_size,)
    )
    prerequisites, connection_eligible = _connection_predicates(
        pre, analysis, cards, gotten
    )
    identities = jnp.concatenate((identities, prerequisites), axis=1)
    eligible = jnp.concatenate((side_eligible, connection_eligible), axis=1)
    applies = pre.active & (pre.action_kind >= 2)
    applies &= pre.view.outer_observer != pre.target_player
    return _CluePredicates(
        identities.reshape(batch_size, variants, -1),
        eligible.reshape(batch_size, variants, -1, hand_size),
        applies.reshape(batch_size, variants) & enabled[:, None],
    )


def _plan_children(
    inputs: _PartitionInputs, selected: jax.Array, evaluate_meaning: Callable
) -> _ChildPlan:
    """Search for accepted child restrictions using the supplied checker.

    Pass the original state, observer views, identity tests, and selected
    parents to the shared guard search. Wrap its returned guards, valid
    children, and capacity failures in one child plan.

    Args:
        inputs: Original projections, constraints, and semantic callbacks.
        selected: Boolean [B, V] parents allowed to refine in this planning
            pass.
        evaluate_meaning: Callable(state, parents, guards, selected) -> bool[B,
            P]. Parent indices and selection have shape [B, P]; guards are [B,
            P, H]. Each player column refers to a distinct outer observer.

    Returns:
        Proposed child guards, accepted-child masks, and per-game capacity
        failures. Persistent state is not changed.
    """
    # Let the existing planner check complete meanings before saving children.
    guards, valid, _, failed = clue_partition_search.plan_guard_children(
        inputs.state,
        inputs.views,
        inputs.predicates.identities,
        inputs.predicates.eligible,
        selected,
        inputs.projection,
        evaluate_meaning,
    )
    return _ChildPlan(guards, valid, failed)


def _allocate_children(
    state: hsm_types.HSMState, plan: _ChildPlan, selected: jax.Array
) -> tuple[hsm_types.HSMState, jax.Array]:
    """Save the selected parents' planned children in observer storage.

    Pass the planned guard masks and valid-child flags to the shared variant
    allocator. It returns updated state and the exact child membership bits,
    preserving a game's existing storage if the whole allocation does not fit.

    Args:
        state: Original HSMState for B games.
        plan: Child guards and validity indexed by original parent.
        selected: Boolean [B, V] parents whose children should be allocated.

    Returns:
        A tuple containing the resulting state and uint32 child memberships [B,
        V, MAX_OBSERVER_VARIANTS]. Membership bits identify the allocated
        storage rows. Capacity failure is recorded atomically in the returned
        state; the input state is unchanged.
    """
    # Allocate the complete plan together so a failed allocation stays atomic.
    return observer_state.split_all_variants_with_membership(
        state,
        partition_guard_masks=plan.guards,
        partition_valid=plan.valid,
        selected_parents=selected,
    )


def _single_parent_outers(inputs: _PartitionInputs) -> jax.Array:
    """Check whether each selected observer has just one active parent.

    Count active variants with the same outer observer as each original row.
    Return true for a game only when every selected parent belongs to an
    observer with exactly one active variant.

    Args:
        inputs: Original projections and boolean [B, V] selected parents.

    Returns:
        Boolean [B] allowing a packed proof only when every selected observer
        has exactly one active parent. Games with no selection also pass.
    """
    # A shared proof is safe only when each selected observer has one parent.
    outer = inputs.views.outer_observer
    same_outer = outer[:, :, None] == outer[:, None, :]
    count = jnp.sum(same_outer & inputs.views.variant_active[:, None], axis=-1)
    return jnp.all(~inputs.selected | (count == 1), axis=-1)


def _physical_leaf(
    state: hsm_types.HSMState,
    parents: jax.Array,
    guards: jax.Array,
    selected: jax.Array,
) -> jax.Array:
    """Accept the selected leaves without another meaning check.

    Return the selected flags directly and ignore the other callback arguments.
    This callback is used after physical feasibility is checked when the planner
    will check all allocated child meanings together.

    Args:
        state: Unused original state required by the terminal-validator
            contract.
        parents: Unused original parent indices [B, P].
        guards: Unused physically feasible terminal guards [B, P, H].
        selected: Boolean [B, P] terminals selected by the search.

    Returns:
        The selected mask unchanged.
    """
    del (
        state,
        parents,
        guards,
    )  # Unused; retained for the existing call signature.
    return selected


def _validate_packed_children(
    inputs: _PartitionInputs, plan: _ChildPlan, enabled: jax.Array
) -> _ChildPlan:
    """Keep planned children whose meanings survive a combined check.

    Allocate the selected plan in temporary state and evaluate all its child
    meanings. Map accepted child bits back to the parent lists and remove
    rejected children. If a selected parent loses every child, restore its
    original guard as a literal-only result.

    Args:
        inputs: Original state and a validator for all allocated scratch rows.
        plan: Complete physically feasible children for independent parents.
        enabled: Boolean [B] games eligible for the packed validation path.

    Returns:
        A plan retaining semantically accepted children. A selected parent with
        no accepted meaning keeps its original literal guard as child 0.
        Existing failure flags and unselected parents are retained. Scratch
        allocation does not modify inputs.state.
    """
    # Validate temporary children before replacing any retained interpretation.
    selected = inputs.selected & enabled[:, None]
    scratch, memberships = _allocate_children(inputs.state, plan, selected)
    meaningful = inputs.evaluate_all_meanings(scratch)
    bits = jnp.left_shift(
        jnp.uint32(1),
        jnp.arange(hsm_types.MAX_OBSERVER_VARIANTS, dtype=jnp.uint32),
    )
    accepted_bits = jnp.bitwise_or.reduce(
        jnp.where(meaningful, bits, jnp.uint32(0)), axis=-1
    )
    accepted = (memberships & accepted_bits[:, None, None]) != 0
    valid = plan.valid & (~selected[..., None] | accepted)
    literal_only = selected & ~jnp.any(valid, axis=-1)
    guards = plan.guards.at[:, :, 0].set(
        jnp.where(
            literal_only[..., None],
            inputs.state.variant_guard_masks,
            plan.guards[:, :, 0],
        )
    )
    valid = valid.at[:, :, 0].set(valid[:, :, 0] | literal_only)
    return _ChildPlan(guards, valid, plan.failed)


def _complete_child_plan(inputs: _PartitionInputs) -> _ChildPlan:
    """Choose and check the child plan for each game.

    Build a physically feasible plan for observers with one active parent and
    check its allocated children together when they fit. Search the remaining
    games with a checker prepared from their original state. Choose the
    corresponding result for each game.

    Args:
        inputs: Original witnesses, selected parents, and both semantic
            validation callbacks.

    Returns:
        Accepted guards and capacity failures for every game. Independent
        partitions that fit in scratch storage use a shared proof; remaining
        partitions validate terminal guards against the unchanged parent bank.
    """
    # Check independent parents together and leave the rest to the same planner.
    independent = _single_parent_outers(inputs)
    physical = _plan_children(
        inputs, inputs.selected & independent[:, None], _physical_leaf
    )
    packed = independent & ~physical.failed & jnp.any(inputs.selected, axis=-1)
    validated = jax.lax.cond(
        jnp.any(packed),
        lambda: _validate_packed_children(inputs, physical, packed),
        lambda: physical,
    )
    remaining = inputs.selected & ~packed[:, None]

    def stream() -> _ChildPlan:
        """Search the remaining parents with a prepared meaning checker.

        Prepare the clue-meaning checker from the original state, then use it
        while searching parents that were not checked together. Return that
        search's accepted guards and capacity failures.

        Returns:
            A child plan for the captured remaining parents, using one prepared
            semantic validator shared across the streamed search.
        """
        # Reuse one prepared checker for the parents still needing validation.
        evaluate = inputs.prepare_meaning(inputs.state)
        return _plan_children(inputs, remaining, evaluate)

    streamed = jax.lax.cond(
        jnp.any(remaining),
        stream,
        lambda: validated,
    )

    def choose(fast: jax.Array, slow: jax.Array) -> jax.Array:
        """Choose each game's result from the two planning methods.

        Repeat the enclosing per-game choice across the field's remaining axes.
        Take the combined-check result for games marked packed and the
        streamed-search result for the other games.

        Args:
            fast: One packed-plan array with leading game axis B.
            slow: Corresponding streamed-plan array with the same shape and
                dtype.

        Returns:
            An array of that shape selecting fast where the captured packed mask
            is true and slow elsewhere.
        """
        # Each game keeps the result from the method that validated its plan.
        mask = packed.reshape(packed.shape + (1,) * (fast.ndim - 1))
        return jnp.where(mask, fast, slow)

    return jax.tree.map(choose, validated, streamed)


def _refine_children(inputs: _PartitionInputs) -> hsm_types.HSMState:
    """Save complete child plans and record games that lack space.

    Build and validate the child plan, then allocate selected parents only in
    games without a planning failure. Add those failures to the returned state's
    capacity-overflow flag.

    Args:
        inputs: Original state, selected parents, and validation inputs.

    Returns:
        A new HSMState with accepted child guards in successful games. Games
        whose plan exceeds capacity retain their parent records and gain the
        sticky capacity_overflow flag.
    """
    # Commit complete plans only where their required storage fits.
    plan = _complete_child_plan(inputs)
    refined, _ = _allocate_children(
        inputs.state, plan, inputs.selected & ~plan.failed[:, None]
    )
    return refined.replace(
        capacity_overflow=refined.capacity_overflow | plan.failed
    )


def refine_clue_variants(
    state: hsm_types.HSMState,
    views: hsm_types.SafeProjection,
    pre: hsm_types.PreAction,
    analysis: clue_analysis.ClueAnalysis,
    enabled: jax.Array,
    projection: hsm_types.CluePromiseProjection,
    prepare_meaning: Callable,
    evaluate_all_meanings: Callable,
) -> tuple[hsm_types.HSMState, jax.Array]:
    """Split enabled observer variants whose clue meaning is unresolved.

    Build the side-touch and connection tests, then find parents whose cards
    still allow both outcomes. If any parent needs a split, plan and save its
    accepted children. Return the state and a flag for each game that needed
    this work.

    Args:
        state: Current bounded convention state for B games before clue
            insertion.
        views: Original exact observer views with leading axes [B, V].
        pre: Selected clue facts flattened to N = B * V rows.
        analysis: Unconditioned focus and prerequisite evidence aligned with
            pre.
        enabled: Boolean [B] games whose giver accepted the original clue.
        projection: Original validated focus groups and literal clue
            constraints, with leading axis N.
        prepare_meaning: Callable(state) producing a validator with signature
            (state, parents, guards, selected) -> bool[B, P]. Parents and
            selected have shape [B, P], guards [B, P, H]; each column belongs to
            one outer observer. The validator must retain same-observer
            alternatives from the original parent bank.
        evaluate_all_meanings: Callable(scratch_state) -> bool[B, V], validating
            all independently allocated scratch observer rows together.

    Returns:
        A tuple containing a new state and a boolean [B] refinement-request
        mask. Requested games can report overflow instead of gaining children;
        no partial allocation is committed. Games without unresolved eligible
        predicates retain the original state. Inputs are not mutated.
    """
    # Refine only interpretations whose eligible cards still allow both meanings.
    predicates = _clue_predicates(views, pre, analysis, enabled)
    selected = clue_partition_search.guard_refinement_parents(
        state,
        views,
        predicates.identities,
        predicates.eligible,
        predicates.enabled,
    )
    changed = jnp.any(selected, axis=-1)
    inputs = _PartitionInputs(
        state,
        views,
        predicates,
        projection,
        selected,
        prepare_meaning,
        evaluate_all_meanings,
    )
    refined = jax.lax.cond(
        jnp.any(changed), lambda: _refine_children(inputs), lambda: state
    )
    return refined, changed
