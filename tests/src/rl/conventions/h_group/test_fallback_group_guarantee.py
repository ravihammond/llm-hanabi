"""Keep shared fallback promises independent of any particular supplier."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rl.conventions.h_group import provenance, record_geometry, records, scope_records
from tests.src.rl.conventions.h_group import record_support
from tests.src.rl.conventions.h_group.original_duplicate_cohort_test_support import (
    project_original_groups, read_original_source_scope,
)


G1, G2, G3 = 1 << 10, 1 << 11, 1 << 12
R1, R2 = 1, 2


def _fallback_routes(ordinary=False):
    """Declare two focus identities sharing their original fallback window.

    Args:
        ordinary: Put an ordinary G1 Prompt before the G2 fallback for G2/G3.

    Returns:
        Native local Play routes with a distinct supplier and original focus.
    """
    # Original zero may supply the lower green identity, or original one may
    # be that identity itself. Neither interpretation selects a fixed donor.
    old = records.empty_play_routes(())
    stage = int(ordinary)
    identities = jnp.asarray((11, 12) if ordinary else (10, 11), jnp.int8)
    masks = old.stage_identity_masks.at[:2, stage].set(G2 if ordinary else G1)
    roles = old.stage_roles.at[:2, stage].set(3)
    candidates = old.candidate_ids.at[:2, stage, :2].set(jnp.asarray((0, 1), jnp.int8))
    conditional = old.conditional.at[:2, stage].set(True)
    if ordinary:
        # This real Prompt remains meaningful, but cannot borrow the fallback's
        # permission to bypass the old mixed-visibility guarantee restriction.
        masks = masks.at[:2, 0].set(G1)
        roles = roles.at[:2, 0].set(2)
        candidates = candidates.at[:2, 0, 0].set(3)
    return records.make_play_routes(
        old.identities.at[:2].set(identities), old.alive.at[:2].set(True),
        masks, roles, candidates, conditional)


def _state(routes, save=False, replacement=False, ordinary=False):
    """Store the component's original routes without manufacturing conclusions.

    Args:
        routes: Original local Play interpretations.
        save: Keep an independent compatible G2 Save counterexample.
        replacement: Replace original supplier zero with newly drawn card seven.
        ordinary: Use the G2/G3 focus and separate ordinary G1 Prompt.

    Returns:
        Native tracker records and the four current stable card IDs.
    """
    # These are declared component premises, not a claim that a public clue
    # history admitted them. The production readers derive every result below.
    state = record_support.prepared_state(2)
    cards = jnp.asarray((7 if replacement else 0, 1, 2, 3), jnp.int32)
    lower, upper = (G2, G3) if ordinary else (G1, G2)
    words = jnp.asarray((lower | R1, lower | upper, lower | R1,
                         G1 | R1 if ordinary else R2), jnp.uint32)
    hands = jnp.full_like(state.hand_card_ids, -1).at[0, 0, :4].set(cards)
    bank = state.clues
    stored = jax.tree.map(lambda table, value: table.at[0, :, 0].set(value),
                         bank.play_routes, routes)
    bank = bank.replace(count=bank.count.at[0].set(1),
                        accepted=bank.accepted.at[0, :, 0].set(True),
                        focus_card_ids=bank.focus_card_ids.at[0, :, 0].set(1),
                        play_routes=stored)
    if save:
        # If the Finesse becomes impossible, this surviving Save still opposes
        # G1. A negative test therefore cannot pass merely through an empty set.
        old = records.empty_save_routes(())
        saves = records.make_save_routes(old.identities.at[0].set(11),
                                        old.kinds.at[0].set(4), old.alive.at[0].set(True))
        stored = jax.tree.map(lambda table, value: table.at[0, :, 0].set(value),
                             bank.save_routes, saves)
        bank = bank.replace(save_routes=stored)
    revealed = state.revealed_identities
    if replacement:
        revealed = revealed.at[0, 0].set(0)
    return state.replace(hand_card_ids=hands, clues=bank,
                         literal_masks=state.literal_masks.at[0, cards].set(words),
                         revealed_identities=revealed), cards


def _scope(state, cards, *, visible=True, capacity=2, ordinary=False,
           incompatible=False):
    """Read native unary facts beside explicit physical and visibility premises.

    Args:
        state: Original component state before numerical inference.
        cards: Current stable IDs, including any replacement draw.
        visible: Whether original supplier zero is visible to this reader.
        capacity: Hidden physical copies of the fallback identity.
        ordinary: Use G2 as the fallback identity instead of G1.
        incompatible: Give the original supplier visible R1 instead.

    Returns:
        Production scope with the original broad source and permitted grounding.
    """
    # A visible card is not itself a useful promise: its original raw word
    # remains broad, and only the independently visible face narrows grounding.
    identity = 11 if ordinary else 10
    counts = list((3, 2, 2, 2, 1) * 5)
    counts[identity] = capacity
    scope = read_original_source_scope(
        state, cards, jnp.arange(4), counts, (1 << 25) - 1,
        (not visible, True, True, True))
    ground = scope.ground
    if visible:
        ground = ground.at[0].set(R1 if incompatible else 1 << identity)
    playable_ones = sum(1 << (5 * suit) for suit in range(5))
    return scope._replace(ground=ground, playable=jnp.uint32(playable_ones))


def _project(state, scope, prepared):
    """Carry real group promises through the existing duplicate consumer.

    Args:
        state: Original accepted component records.
        scope: Independent physical, literal and visibility premises.
        prepared: Use prepared original-card geometry when True.

    Returns:
        Actual support, meanings, group evidence and duplicate identities.
    """
    # The same original record reaches both paths. Prepared metadata locates
    # stable IDs without copying an expected promise into any input field.
    geometry = None
    if prepared:
        routes, _, focus, _ = scope_records.group_at(state.clues, 0, 0, 0)
        group = record_geometry.prepare_group(
            routes, focus, scope.cards, scope.revealed,
            record_geometry.current_positions(scope.cards))
        geometry = jax.tree.map(lambda value: value[None, None, None], group)
    return project_original_groups(
        state, scope, geometry=geometry, initial_support=scope.raw & scope.ground)


@pytest.mark.jax
@pytest.mark.parametrize("visible", (False, True), ids=("hidden", "mixed-visible"))
@pytest.mark.parametrize("cursor", (0, 1), ids=("before-response", "passed-supplier"))
def test_fallback_group_preserves_outside_promise_without_fixed_donor(visible, cursor):
    """Keep G1 common to G1/G2 without duplicating either original reader.

    Args:
        visible: Whether the original supplier has a permitted visible face.
        cursor: Current response position in the unchanged original window.
    """
    # Both original possibilities account for G1. Only outside card two may
    # use that fact; the supplier and focus cannot donate their own proof.
    routes = _fallback_routes()
    routes = routes.replace(cursor=routes.cursor.at[:2, 0].set(cursor))
    state, cards = _state(routes)
    scope = _scope(state, cards, visible=visible)
    generic, prepared = (_project(state, scope, mode) for mode in (False, True))
    for result in (generic, prepared):
        assert int(result.guarantee) == G1
        assert int(result.duplicate[2]) & G1
        assert not int(result.duplicate[0]) & G1
        assert not int(result.duplicate[1]) & G1
        assert result.dependencies[10].tolist() == [3, 0]
        assert not bool(result.sources.established[:2].any())
        assert int(result.support[1]) == G1 | G2
    for expected, actual in zip(jax.tree.leaves(generic), jax.tree.leaves(prepared), strict=True):
        np.testing.assert_array_equal(actual, expected)


@pytest.mark.jax
@pytest.mark.parametrize("control", (
    "disabled-fallback", "retired", "unqualified", "save", "incompatible", "departed",
    "incompatible-save", "departed-save",
))
def test_fallback_group_keeps_current_counterexamples(control):
    """Withhold a shared promise when an original requirement is unsupported.

    Args:
        control: Original membership, evidence, lifecycle or supplier premise.
    """
    # Keep both kinds of failure meaningful: a surviving G2 Save vetoes G1,
    # while a sole lower focus cannot revive an unsupported fallback promise.
    routes = _fallback_routes()
    if control == "disabled-fallback":
        routes = routes.replace(candidate_enabled=routes.candidate_enabled.at[:2, 0].set(1))
    if control == "retired":
        routes = routes.replace(retired=routes.retired.at[1].set(True))
    if control == "unqualified":
        routes = routes.replace(evidence_allowed=routes.evidence_allowed.at[1].set(False))
    incompatible, departed = control.startswith("incompatible"), control.startswith("departed")
    saved = control == "save" or control.endswith("-save")
    if incompatible or departed:
        # Original three is an enabled, now-incompatible R2 reader. Its visible
        # evidence keeps the proof mixed even after original zero has departed.
        routes = routes.replace(
            candidate_ids=routes.candidate_ids.at[:2, 0, 2].set(3),
            candidate_enabled=routes.candidate_enabled.at[:2, 0].set(7))
    state, cards = _state(routes, save=saved, replacement=departed)
    scope = _scope(state, cards, incompatible=incompatible)
    if incompatible or departed:
        scope = scope._replace(hidden=scope.hidden.at[3].set(False),
                               owned=scope.owned.at[3].set(False))
    for prepared in (False, True):
        result = _project(state, scope, prepared)
        assert not int(result.guarantee) & G1
        if saved:
            assert int(result.support[1]) & G2
            assert int(result.roles[1, 4]) & G2
        elif incompatible or departed:
            assert int(result.support[1]) == G1
            assert int(result.roles[1, 0]) == G1
        else:
            assert int(result.support[1]) & G2
        if departed:
            assert int(scope.cards[0]) == 7
            assert not bool(result.roles[0, 1:3].any())


@pytest.mark.jax
def test_fallback_group_retains_existing_spare_copy_gate():
    """Keep the promise while withholding duplication of the last hidden G1."""
    # The focus can be G2 while the outside card holds the only hidden G1.
    # A useful group promise cannot spend an additional physical copy for it.
    state, cards = _state(_fallback_routes())
    scope = _scope(state, cards, capacity=1)
    for prepared in (False, True):
        result = _project(state, scope, prepared)
        assert int(result.guarantee) == G1
        assert int(result.support[2]) & G1
        assert not int(result.duplicate[2]) & G1


@pytest.mark.jax
def test_known_visible_supplier_does_not_spend_another_hidden_copy():
    """Keep outside G1 duplicated when its useful visible supplier is known."""
    # An independent literal clue identifies original zero as live G1. Its
    # visible physical copy has already been subtracted from hidden capacity;
    # the alternative G1/G2 focus does not demand another hidden G1 beside it.
    state, cards = _state(_fallback_routes())
    state = state.replace(literal_masks=state.literal_masks.at[0, 0].set(G1))
    scope = _scope(state, cards, capacity=1)
    for prepared in (False, True):
        result = _project(state, scope, prepared)
        assert int(result.support[1]) == G1 | G2
        assert int(result.support[2]) & G1
        assert int(result.duplicate[2]) & G1


@pytest.mark.jax
@pytest.mark.parametrize("transitive", (False, True), ids=("outside", "reader-only"))
def test_visible_card_outside_original_window_cannot_replace_hidden_supplier(transitive):
    """Keep the hidden G1 requirement beside an unrelated visible known G1.

    Args:
        transitive: Include the visible card only in the focus's original proof.
    """
    # Original three is visibly known G1, but only hidden originals zero and
    # one can fulfill this fallback. One hidden G1 therefore remains committed.
    state, cards = _state(_fallback_routes())
    state = state.replace(literal_masks=state.literal_masks.at[0, 3].set(G1))
    if transitive:
        # A native accepted touch records original three as evidence behind
        # the focus. Reading that card does not put it in the supplier window.
        bank = state.clues
        proof = provenance.card_bits(jnp.int32(1)) | provenance.card_bits(jnp.int32(3))
        state = state.replace(clues=bank.replace(
            touched_card_ids=bank.touched_card_ids.at[0, 0, 0].set(1),
            touch_masks=bank.touch_masks.at[0, :, 0, 0].set(G1 | G2),
            touch_strength=bank.touch_strength.at[0, :, 0, 0].set(2),
            touch_dependencies=bank.touch_dependencies.at[0, :, 0, 0].set(proof)))
    scope = _scope(state, cards, visible=False, capacity=1)
    scope = scope._replace(hidden=scope.hidden.at[3].set(False),
                           owned=scope.owned.at[3].set(False))
    for prepared in (False, True):
        result = _project(state, scope, prepared)
        assert int(result.guarantee) & G1
        assert int(scope.ground[2]) & G1
        assert not int(result.duplicate[2]) & G1
        assert bool(provenance.intersects(result.dependencies[10], scope.bits[3])) is transitive


@pytest.mark.jax
def test_mixed_fallback_cannot_expose_an_unrelated_ordinary_stage_guarantee():
    """Permit G2's fallback promise without also exposing ordinary Prompt G1."""
    # Both G2/G3 readings first use original three's G1 Prompt. Only G2 has
    # the strict original fallback which permits mixed-visibility coverage.
    state, cards = _state(_fallback_routes(ordinary=True), ordinary=True)
    scope = _scope(state, cards, ordinary=True)
    for prepared in (False, True):
        result = _project(state, scope, prepared)
        assert int(result.guarantee) == G2
        assert int(result.roles[3, 1]) & G1
        assert int(result.duplicate[2]) & G2
        assert not int(result.guarantee) & G1
