"""Keep public clue restrictions when an original source premise is retracted.

These are declared component records for the original controls. Guard
retraction is an input, without claiming learned guard omission or restoring an
existence query. A native independent Play supplies the old Red1 prerequisite.
"""

import jax.numpy as jnp
import pytest

from rl.conventions.h_group import (
    duplicates, hsm_types, knowledge, matching, provenance, records, scope_records,
)
from tests.src.rl.conventions.h_group import record_support


def _public_restriction_source_state(clue, guard, excluded, independent):
    """Declare the original public clue separately from its source restriction.

    Args:
        clue: Original public Red1 or Yellow1 literal on modeled original1.
        guard: Original unrestricted word or contradictory Yellow1 source guard.
        excluded: Original0 for declared own-evidence retraction, or absent -1.
        independent: Retain the separately supplied Red1 source when true.

    Returns:
        Current state containing only original0 and modeled original1.
    """
    # A stage-free original Play represents the supplied Red1 prerequisite.
    # The target-dependent weak Yellow1 restriction remains a separate record.
    state = record_support.prepared_state(2)
    bank = state.clues
    old = bank.play_routes
    routes = records.make_play_routes(
        old.identities.at[0, 0, 0, 0].set(0),
        old.alive.at[0, 0, 0, 0].set(True), old.stage_identity_masks,
        old.stage_roles, old.candidate_ids, old.conditional)
    dependency = provenance.card_bits(jnp.int32(0))
    retracted = bool(provenance.intersects(dependency, provenance.card_bits(jnp.int32(excluded))))
    guarded = guard != hsm_types.FULL_IDENTITY_MASK
    bank = bank.replace(count=bank.count.at[0].set(2),
        focus_card_ids=bank.focus_card_ids.at[0, 0, 0].set(0),
        accepted=bank.accepted.at[0, 0, :2].set(
            jnp.asarray((independent, guarded and not retracted))), play_routes=routes,
        touched_card_ids=bank.touched_card_ids.at[0, 1, 0].set(0),
        touch_masks=bank.touch_masks.at[0, 0, 1, 0].set(guard),
        touch_strength=bank.touch_strength.at[0, 0, 1, 0].set(1 if guarded else 0),
        touch_dependencies=bank.touch_dependencies.at[0, 0, 1, 0].set(dependency))
    hands = jnp.full_like(state.hand_card_ids, -1).at[0, 0, 0].set(0).at[0, 1, 0].set(1)
    return state.replace(clues=bank, hand_card_ids=hands,
        literal_masks=state.literal_masks.at[0, :2].set(jnp.asarray((33, clue), jnp.uint32)))


def _public_restriction_scope(state):
    """Use current unary records and ordinary support at original copy counts.

    Args:
        state: Declared original registry, public literals and source controls.

    Returns:
        Actual current raw facts and their immutable two-card numerical scope.
    """
    # One Red1 and one Yellow1 remain, exactly as in the supplied original
    # frame. Literal support is computed before convention restrictions meet it.
    cards = jnp.asarray((0, 1), jnp.int32)
    capacity = jnp.zeros(25, jnp.int32).at[0].set(1).at[5].set(1)
    literal = state.literal_masks[0, cards]
    ground = matching.support(literal, jnp.ones(2, jnp.bool_), capacity)
    assert bool(ground.feasible)
    base = knowledge._base_facts(state, jnp.asarray(((0,),), jnp.int32))
    positions = jnp.asarray((0, 5), jnp.int32)
    scope = scope_records.ScopeInputs(
        cards, state.revealed_identities[0], base.raw[0, 0, positions], ground.masks,
        base.positive[0, 0, positions], base.strong[0, 0, positions],
        base.dependencies[0, 0, positions], jnp.ones(2, jnp.bool_), cards == 1,
        capacity, jnp.uint32(0), jnp.uint32(1082401), provenance.card_bits(cards))
    return scope


@pytest.mark.jax
@pytest.mark.parametrize("clue,guard,excluded,independent,coherent,guaranteed", (
    (1, hsm_types.FULL_IDENTITY_MASK, -1, True, False, 0),
    (32, 32, -1, True, False, 0),
    (32, 32, 0, True, True, 1),
    (32, 32, 0, False, True, 0)),
    ids=("public-red-one", "retained-yellow-guard", "retracted-own-guard", "no-independent-source"))
def test_public_literals_survive_original_source_dependency_retraction(
        clue, guard, excluded, independent, coherent, guaranteed):
    """Keep the exact three controls and its missing-source negative.

    Args:
        clue: Original public literal on modeled original1.
        guard: Original separately supplied source restriction.
        excluded: Original whose target-dependent restriction is retracted.
        independent: Accept the independent Red1 prerequisite record when true.
        coherent: Whether these current declared premises have nonempty support.
        guaranteed: Independently expected current useful group certificate.
    """
    # The declared retraction changes only acceptance of original0's guard.
    # Public literal words and the original guard's own payload remain intact.
    state = _public_restriction_source_state(clue, guard, excluded, independent)
    scope = _public_restriction_scope(state)
    assert state.hand_card_ids[0, :, 0].tolist() == [0, 1]
    assert state.literal_masks[0, :2].tolist() == [33, clue]
    assert int(state.clues.touch_masks[0, 0, 1, 0]) == guard
    assert state.clues.touch_dependencies[0, 0, 1, 0].tolist() == [1, 0]
    assert int(scope.ground[1]) == clue
    support, proof, sources = scope_records.advance(
        scope.raw & scope.ground, scope.original_dependencies, state.clues, 0, 0, scope)
    physical = matching.support(support, scope.hidden, scope.capacity)
    roles, ready, _, reserved, dependency = scope_records.project_clues(
        support, proof, sources, state.clues, 0, 0, scope, include_guarantees=True)
    assert bool(physical.feasible) is coherent
    assert int(reserved) == guaranteed
    assert int(support[1]) == clue
    assert not bool(sources.masks.any())
    if not coherent:
        assert int(support[0]) == 0
        assert not bool(roles.any()) and not bool(ready.any())
        return

    # Ordinary copy counts can still identify Red1 without the independent
    # useful record. They cannot manufacture that missing group's certificate.
    assert support.tolist() == [1, 32]
    assert dependency[0].tolist() == ([1, 0] if independent else [0, 0])
    assert int(roles[0, 0]) == (1 if independent else 0)
    cohort = matching.required(support, scope.strong, scope.cards, proof)
    duplicated = duplicates.project(
        support, scope.raw, scope.ground, scope.positive, scope.strong, proof,
        scope.bits, scope.hidden, scope.owned, scope.capacity, scope.dead,
        sources.masks, sources.dependencies, cohort.mask, cohort.dependencies,
        reserved, dependency)
    assert int(duplicated[0]) == 0
    assert state.literal_masks[0, :2].tolist() == [33, clue]
