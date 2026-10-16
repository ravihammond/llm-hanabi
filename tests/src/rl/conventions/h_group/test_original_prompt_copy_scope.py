"""Keep original Prompt dependencies beside independently visible copy charges.

The native records are declared component premises. The authority supplies a
real physical deal, without claiming that public moves admitted those records.
"""

import jax
import jax.numpy as jnp
import pytest

from rl.conventions.h_group import (
    duplicates, knowledge, literal, matching, provenance, records, scope_records,
)
from tests.src.rl.conventions.h_group import record_support, scenario_support


def _original_prompt_copy_state(visible_useful):
    """Keep the original Prompt and two independent useful touches.

    Args:
        visible_useful: Accept the separate visible Red3 useful promise when true.

    Returns:
        Current state with literal Red1/Red2 and the original Red3 focus.
    """
    # Original0 is literal Red1, so it cannot supply the required Red2. It is
    # still an original Prompt attempt before original1 supplies that rank.
    state = record_support.prepared_state(3)
    bank = state.clues
    old = bank.play_routes
    routes = records.make_play_routes(
        old.identities.at[0, 0, 0, 0].set(2),
        old.alive.at[0, 0, 0, 0].set(True),
        old.stage_identity_masks.at[0, 0, 0, 0, 0].set(2),
        old.stage_roles.at[0, 0, 0, 0, 0].set(2),
        old.candidate_ids.at[0, 0, 0, 0, 0, :2].set(
            jnp.asarray((0, 1), jnp.int32)), old.conditional)

    # The original Red1 and visible Red3 useful records are separate facts.
    # Their actual unary producer supplies strength and dependency ownership.
    touched = jnp.asarray((0, 10), jnp.int32)
    words = jnp.asarray((1, 4), jnp.uint32)
    bank = bank.replace(count=bank.count.at[0].set(3),
        focus_card_ids=bank.focus_card_ids.at[0, 0, 0].set(5),
        accepted=bank.accepted.at[0, 0, :3].set(
            jnp.asarray((True, True, visible_useful))), play_routes=routes,
        touched_card_ids=bank.touched_card_ids.at[0, 1:3, 0].set(touched),
        touch_masks=bank.touch_masks.at[0, 0, 1:3, 0].set(words),
        touch_strength=bank.touch_strength.at[0, 0, 1:3, 0].set(2),
        touch_dependencies=bank.touch_dependencies.at[0, 0, 1:3, 0].set(
            provenance.card_bits(touched)))
    return state.replace(clues=bank, literal_masks=state.literal_masks.at[
        0, jnp.asarray((0, 1, 5), jnp.int32)].set(jnp.asarray((1, 2, 4), jnp.uint32)))


def _original_prompt_copy_scope(state):
    """Prepare visible charges and ordinary support through current producers.

    Args:
        state: Declared original literals, Prompt and independent useful records.

    Returns:
        One actual observer0/owner1 scope with its physical pair feasibility.
    """
    # The original visible hand retains identities2/11/12/13/14. The two Red3
    # copies are physically split between hidden focus5 and visible original10.
    boundary = scenario_support.arranged_authority(3, {
        0: (0, 1, 5, 10, 15), 1: (2, 6, 16, 21, 23),
        2: (2, 11, 12, 13, 14)})
    authority = jax.tree.map(lambda value: value[None], boundary)
    observers = jnp.asarray(((0,),), jnp.int32)
    physical = literal.prepare_observers(
        authority, state.hand_card_ids, state.literal_masks, observers)
    base = knowledge._base_facts(state, observers)
    ground = knowledge._scoped_ground(state, authority, physical, observers)
    inputs = knowledge.working_inputs(state, authority, base, ground, physical, observers)
    scope = jax.tree.map(lambda value: value[0, 0, 1], inputs)
    return scope, physical.feasible[0, 1]


def _assert_original_prompt_certificate(scope, support, proof, sources, reserved, dependencies):
    """Keep the valid Prompt packet separate from the target's own evidence.

    Args:
        scope: Current physically charged observer0/owner1 premises.
        support: Shared semantic identity words from the current group reader.
        proof: Dependencies of those supported words.
        sources: Actual independently retained singleton source packets.
        reserved: Actual common identity word from the original group.
        dependencies: Original candidate dependencies of that common word.
    """
    # The literal-incompatible original still owns part of the Prompt's proof.
    # No target omission is needed to prevent that fact donating back to card0.
    assert support[jnp.asarray((0, 1, 5))].tolist() == [1, 2, 4]
    assert int(sources.masks[1]) == 2 and bool(sources.established[1])
    assert sources.dependencies[1].tolist() == [33, 0]
    assert bool(provenance.intersects(scope.bits[0], sources.dependencies[1]))
    assert int(reserved) == 6
    assert dependencies[1].tolist() == [35, 0]
    assert bool(provenance.intersects(scope.bits[0], dependencies[1]))
    cohort = matching.required(
        support, scope.hidden & scope.strong, scope.cards, proof)
    assert bool(cohort.feasible)
    duplicated = duplicates.project(
        support, scope.raw, scope.ground, scope.positive, scope.strong,
        proof, scope.bits, scope.hidden, scope.owned, scope.capacity, scope.dead,
        sources.masks, sources.dependencies, cohort.mask, cohort.dependencies,
        reserved, dependencies)
    assert int(duplicated[0]) == 0
    assert int(support[5]) == 4


@pytest.mark.jax
@pytest.mark.parametrize("visible_useful", (True, False),
    ids=("conflicting-visible-promise", "retracted-visible-promise"))
def test_original_prompt_excludes_target_dependent_sources_and_charges_visible_copy(
        visible_useful):
    """Retain the physical charge without inventing joint feasibility.

    Args:
        visible_useful: Whether the independent visible Red3 promise is accepted.
    """
    # Both controls retain exactly the same physical cards and visible charge.
    # The original compiler asserted its ceiling, never joint feasibility for
    # two independent useful Red3 promises. The current scope reports failure.
    state = _original_prompt_copy_state(visible_useful)
    scope, feasible = _original_prompt_copy_scope(state)
    assert bool(feasible)
    assert state.clues.play_routes.candidate_ids[0, 0, 0, 0, 0, :2].tolist() == [0, 1]
    assert int(state.clues.play_routes.stage_identity_masks[0, 0, 0, 0, 0]) == 2
    assert scope.raw[jnp.asarray((0, 1, 5))].tolist() == [1, 2, 4]
    assert int(scope.raw[0]) & 2 == 0
    assert scope.strong[jnp.asarray((0, 5))].tolist() == [True, True]
    assert bool(scope.strong[10]) is visible_useful
    assert int(state.clues.touch_masks[0, 0, 2, 0]) == 4
    assert int(scope.positive[10]) == (4 if visible_useful else 0)
    assert bool(scope.hidden[5]) and not bool(scope.hidden[10])
    assert int(scope.capacity[2]) == 1
    assert int(scope.ground[5]) == int(scope.ground[10]) == 4
    assert int(scope.ground[2]) & 4 == 0
    support, proof, sources = scope_records.advance(
        scope.raw & scope.ground, scope.original_dependencies, state.clues, 0, 0, scope)
    roles, ready, _, reserved, dependencies = scope_records.project_clues(
        support, proof, sources, state.clues, 0, 0, scope, include_guarantees=True)
    current = matching.support(support, scope.hidden, scope.capacity)
    if visible_useful:
        # Conflicting useful copies cannot create a fresh trusted supplier.
        assert int(support[5]) == 0 and not bool(current.feasible)
        assert not bool(sources.masks.any())
        assert int(reserved) == 0
        assert not bool(roles.any()) and not bool(ready.any())
        return

    # Retract only visible promise acceptance. The retained physical copy still
    # consumes its ordinary capacity while the original Prompt proof is valid.
    assert bool(current.feasible)
    _assert_original_prompt_certificate(
        scope, support, proof, sources, reserved, dependencies)
