# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Advance accepted transitions from the shared HSM classification."""

from __future__ import annotations

from collections.abc import Callable
import functools
from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp

from obl.obl_train.conventions.h_group import action_projection
from obl.obl_train.conventions.h_group import authority as authority_lib
from obl.obl_train.conventions.h_group import batching
from obl.obl_train.conventions.h_group import clue_analysis
from obl.obl_train.conventions.h_group import clue_partitions
from obl.obl_train.conventions.h_group import clue_promises
from obl.obl_train.conventions.h_group import game_topology
from obl.obl_train.conventions.h_group import good_touch_semantics
from obl.obl_train.conventions.h_group import hsm_types
from obl.obl_train.conventions.h_group import promise_preparation
from obl.obl_train.conventions.h_group import selected_update

if TYPE_CHECKING:
    from obl.obl_train.conventions.h_group import semantic_model


def _conditional_clue_work(
    state: hsm_types.HSMState,
    authority: object,
    action_ids: jax.Array,
    legal: jax.Array,
    work: semantic_model.ClassificationWork,
    topology: game_topology.Topology,
    *,
    prepared_promises: promise_preparation.PreparedPromises | None = None,
) -> semantic_model.ClassificationWork:
    """Recheck guarded clue meanings using the original giver's trust.

    Read fresh player views from the supplied hand restrictions and recalculate
    the clue's possible meanings. Test those meanings using the original Good
    Touch trust flags, then replace the clue facts while keeping the original
    action classification.

    Args:
        state: Scratch or refined HSMState with the guards to validate.
        authority: Original batched pre-action game engine state for B games.
        action_ids: Int selected action IDs [B], one action per game.
        legal: Boolean [B] enabled selected actions.
        work: Original all-observer ClassificationWork with action width one.
            Its giver trust remains authoritative after guard conditioning.
        topology: Static geometry matching state and authority.
        prepared_promises: Optional guard-independent raw constraints prepared
            from this state's unchanged record bank. Omit after changing that
            bank or allocating children.

    Returns:
        ClassificationWork with refreshed views, PreAction, clue analysis, and
        promise projection. Original action results and other rule evidence are
        retained; this function validates conditional meanings without granting
        new giver acceptance or reclassifying the selected action.
    """
    views, actions = authority_lib.project_safe_actions(
        state,
        authority,
        action_ids[:, None],
        topology,
        all_outer=True,
        prepared_promises=prepared_promises,
    )
    pre = action_projection.build_pre(views, actions, legal[:, None])

    grounding = action_projection.action_grounding(
        views, pre, action_ids[:, None].shape
    )
    context = good_touch_semantics.good_touch_context(
        pre.view.replace(grounding=grounding),
        pre,
        variant_count=views.variant_active.shape[1],
    )
    analysis = clue_analysis.analyze_clue(pre.view, pre, topology, context)
    trusted = work.variants.clue_projection.good_touch_trusted
    projection = clue_promises.project_clue_promises(
        pre, analysis, grounding, trusted
    )
    analysis = clue_promises.condition_clue_analysis(analysis, projection)
    variants = work.variants._replace(
        pre=pre, analysis=analysis, clue_projection=projection
    )
    return work._replace(views=views, variants=variants)


def _conditional_meanings_valid(
    state: hsm_types.HSMState,
    *,
    authority: object,
    action_ids: jax.Array,
    legal: jax.Array,
    work: semantic_model.ClassificationWork,
    topology: game_topology.Topology,
    prepared_promises: promise_preparation.PreparedPromises | None = None,
) -> jax.Array:
    """Check whether each restricted variant keeps a clue meaning.

    Recalculate the clue promises for the supplied state and reshape their valid
    groups by game and variant. Return true for a variant when at least one
    meaning group has a valid card assignment.

    Args:
        state: Scratch HSMState containing the observer guards to validate.
        authority: Original batched pre-action game engine state for B games.
        action_ids: Int selected action IDs [B].
        legal: Boolean [B] enabled selected actions.
        work: Original all-observer ClassificationWork with action width one.
        topology: Static game geometry matching the boundary.
        prepared_promises: Optional raw constraints prepared from the unchanged
            record bank, reusable across guard-only scratch states.

    Returns:
        Boolean [B, MAX_OBSERVER_VARIANTS] indicating at least one feasible
        semantic clue group in each observer row. Original giver acceptance is
        retained while evaluating the guarded meanings.
    """
    conditional = _conditional_clue_work(
        state,
        authority,
        action_ids,
        legal,
        work,
        topology,
        prepared_promises=prepared_promises,
    )
    valid = conditional.variants.clue_projection.valid.reshape(
        state.variant_outer.shape + (-1,)
    )
    return jnp.any(valid, axis=-1)


def _conditional_meaning_valid(
    state: hsm_types.HSMState,
    parents: jax.Array,
    guards: jax.Array,
    selected: jax.Array,
    *,
    evaluate_all: Callable,
) -> jax.Array:
    """Check selected hand restrictions against all existing variants.

    Apply each selected restriction to every variant belonging to that same
    player in a temporary state. Evaluate all clue meanings in that state, then
    return the results for the selected parent rows.

    Args:
        state: Original HSMState before allocating conditional children.
        parents: Int original variant indices [B, P], one per outer observer;
            inactive columns may use an out-of-range sentinel.
        guards: Packed terminal observer-hand restrictions [B, P, H].
        selected: Boolean [B, P] terminals to validate. Selected parent indices
            must be valid and belong to distinct outer observers.
        evaluate_all: Callable(scratch_state) -> bool[B, MAX_OBSERVER_VARIANTS]
            performing complete conditional-meaning validation.

    Returns:
        Boolean [B, P] selected-terminal validity. Each selected guard
        constrains every original variant of its outer observer in a scratch
        state, so same-observer alternatives remain available during the proof.
        Unselected columns are false and the original state is unchanged.
    """
    batch = jnp.arange(state.variant_outer.shape[0])[:, None]
    parents = jnp.clip(parents, 0, state.variant_outer.shape[1] - 1)
    outer = state.variant_outer[batch, parents]
    same_outer = state.variant_outer[:, :, None] == outer[:, None]
    applies = same_outer & selected[:, None] & (outer[:, None] >= 0)
    restrictions = jnp.bitwise_and.reduce(
        jnp.where(
            applies[..., None], guards[:, None], hsm_types.FULL_IDENTITY_MASK
        ),
        axis=2,
    )
    conditioned = state.replace(
        variant_guard_masks=state.variant_guard_masks
        & restrictions.astype(jnp.uint32)
    )
    return evaluate_all(conditioned)[batch, parents] & selected


def _prepare_conditional_meaning(
    state: hsm_types.HSMState, *, evaluate_all: Callable
) -> Callable:
    """Prepare shared promise data for checking many hand restrictions.

    Read the promises from the unchanged card and Route records once. Return a
    function that reuses those promises when it checks temporary states with
    different hand restrictions.

    Args:
        state: Selected-clue HSMState before allocating any children.
        evaluate_all: Callable(state, prepared_promises=...) returning boolean
            validity [B, MAX_OBSERVER_VARIANTS] for every observer row.

    Returns:
        A callable(state, parents, guards, selected) -> bool[B, P] matching
        _conditional_meaning_valid. It reuses guard-independent constraints from
        this record bank and must only receive scratch states that change
        guards. Packed children and final projections require fresh constraints.
    """
    prepared = promise_preparation.prepare_promises(
        state, state.variant_outer.shape[1]
    )
    evaluate = functools.partial(evaluate_all, prepared_promises=prepared)
    return functools.partial(_conditional_meaning_valid, evaluate_all=evaluate)


def _refine_selected_clue(
    state: hsm_types.HSMState,
    authority: object,
    action_ids: jax.Array,
    legal: jax.Array,
    work: semantic_model.ClassificationWork,
    topology: game_topology.Topology,
) -> tuple[hsm_types.HSMState, semantic_model.ClassificationWork, jax.Array]:
    """Split hand restrictions after the giver accepts a clue.

    Keep the new literal clue knowledge and remove impossible old variants. Plan
    conditional child variants only for accepted following clues, restore the
    original state where they do not fit, and recheck successful new variants.

    Args:
        state: Original pre-action HSMState for B games.
        authority: Matching batched pre-action game engine state.
        action_ids: Int selected action IDs [B].
        legal: Boolean [B] accepted, non-reset selected actions.
        work: Original all-observer ClassificationWork with action width one.
        topology: Static game geometry matching the batch.

    Returns:
        A tuple containing refined state, conditional semantic_model.ClassificationWork, and
        boolean allocation failures [B]. Literal conditioning and stale-frame
        reclamation precede refinement. Successful changed games are reprojected
        with original giver trust; failed games retain their original state.
    """
    evaluate_all = functools.partial(
        _conditional_meanings_valid,
        authority=authority,
        action_ids=action_ids,
        legal=legal,
        work=work,
        topology=topology,
    )
    refined, changed = clue_partitions.refine_clue_variants(
        selected_update.prepare_selected_clue_state(state, work, legal),
        work.views,
        work.variants.pre,
        work.variants.analysis,
        legal & work.result.follows[:, 0],
        work.variants.clue_projection,
        functools.partial(
            _prepare_conditional_meaning, evaluate_all=evaluate_all
        ),
        evaluate_all,
    )
    failed = refined.capacity_overflow & ~state.capacity_overflow
    refined = batching.select_lanes(~failed, refined, state)
    conditional = jax.lax.cond(
        jnp.any(changed & ~failed),
        lambda: _conditional_clue_work(
            refined, authority, action_ids, legal, work, topology
        ),
        lambda: work,
    )
    return refined, conditional._replace(shape=work.shape), failed


def _advance_conditional_meanings(
    state: hsm_types.HSMState,
    authority: object,
    actions: jax.Array,
    work: semantic_model.ClassificationWork,
    transition: object,
    topology: game_topology.Topology,
) -> tuple[hsm_types.HSMState, jax.Array, jax.Array]:
    """Add selected meanings and undo partial additions on overflow.

    Refine any conditional clue variants, then advance existing Routes and add
    accepted meanings. If either addition fails, use the original state to
    retain only the real Route and Early Game progress, and set the overflow
    flag.

    Args:
        state: Original pre-action HSMState for B games.
        authority: Matching batched pre-action game engine state.
        actions: Int selected action IDs [B].
        work: Original all-observer ClassificationWork with action width one.
        transition: PublicTransition describing the real selected result; its
            accepted mask excludes illegal actions and reset lanes.
        topology: Static game geometry matching the batch.

    Returns:
        A tuple containing the advanced H-group state, int actor seats [B], and
        boolean failures [B]. Failure rolls back all new clue allocations while
        retaining Route lifecycle changes and public Early Game progress, and
        sets sticky overflow. Stable hand-registry advancement happens later.
    """
    refined, conditional, failed = _refine_selected_clue(
        state, authority, actions, transition.accepted, work, topology
    )
    semantic, actor, allocation_failed = (
        selected_update.advance_selected_meanings(
            refined, conditional, transition, topology, work.shape[2]
        )
    )
    failed |= allocation_failed

    def rollback() -> hsm_types.HSMState:
        """Keep real progress in games whose new meanings did not fit.

        Advance the existing Routes and Early Game facts again from the original
        state. Use that result for failed games and keep the completed semantic
        update for successful games.

        Returns:
            A new HSMState selecting lifecycle-only advancement for captured
            failed games and the completed semantic result for successful games.
            The original state supplies the lifecycle baseline, avoiding partial
            writes.
        """
        lifecycle, _ = selected_update.selected_lifecycle(
            state, work, transition
        )
        return batching.select_lanes(~failed, semantic, lifecycle)

    semantic = jax.lax.cond(
        jnp.any(failed), rollback, lambda: semantic
    ).replace(capacity_overflow=state.capacity_overflow | failed)
    return semantic, actor, failed


def advance_selected(
    machine: semantic_model.HSM,
    state: hsm_types.HSMState,
    authority_before: object,
    authority_after: object,
    selected_action_ids: jax.Array,
    selected_legal: jax.Array,
    reset_mask: jax.Array,
    work: semantic_model.ClassificationWork,
) -> hsm_types.HSMUpdate:
    """Advance a real transition using its pre-action classification.

    Read the action's actual public result and update the accepted meanings. Then update card IDs and hand
    positions, apply any resets, and return the old-state classification with
    the new state.

    Args:
        machine: Immutable HSM configuration matching state and game engine
            arrays.
        state: Original pre-action HSMState for B games.
        authority_before: Matching batched pre-action game engine state.
        authority_after: Real post-action game engine state, including reset
            states.
        selected_action_ids: Int canonical selected action IDs [B].
        selected_legal: Boolean [B] legality supplied by the game engine for
            selected actions.
        reset_mask: Boolean [B] games initialized from authority_after instead
            of advancing their old convention state.
        work: Shared pre-action classification and meaning evidence.

    Returns:
        HSMUpdate containing next_state and boolean [B] pre-action Follow,
        Violation, and overflow masks. Allocation failure suppresses both
        classifications and preserves real lifecycle progress. Illegal non-reset
        games retain their prior state; reset games receive fresh bounded state.
    """
    transition = authority_lib.project_public_transition(
        state,
        authority_before,
        authority_after,
        selected_action_ids,
        selected_legal & ~reset_mask,
        machine.topology,
    )
    semantic, actor, allocation_failed = _advance_conditional_meanings(
        state,
        authority_before,
        selected_action_ids,
        work,
        transition,
        machine.topology,
    )
    next_state = selected_update.advance_selected_registry(
        machine,
        state,
        semantic,
        transition,
        actor,
        selected_legal,
        reset_mask,
        authority_after,
    )
    overflow = work.result.capacity_overflow[:, 0] | allocation_failed
    return hsm_types.HSMUpdate(
        next_state,
        work.result.follows[:, 0] & ~overflow,
        work.result.violations[:, 0] & ~overflow,
        overflow,
    )
