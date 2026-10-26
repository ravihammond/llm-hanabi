"""Keep protective clue evidence immutable through new evidence and reset."""

import copy

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rl.conventions.h_group import action_diagnostics, hsm_types, knowledge, records
from rl.conventions.h_group.game_topology import Topology
from tests.src.rl.conventions.h_group import (
    clue_rule_test_support, record_support, scenario_support)


def _equal_records(actual, expected):
    """Compare every typed array rather than only a visible verdict.

    Args:
        actual: Current returned arrays under examination.
        expected: Independent saved records from the original boundary.
    """
    # Comparing all leaves catches stale strength, original IDs and statuses.
    assert jax.tree.structure(actual) == jax.tree.structure(expected)
    for found, wanted in zip(jax.tree.leaves(actual), jax.tree.leaves(expected), strict=True):
        np.testing.assert_array_equal(found, wanted)


@jax.jit
def _base_touch_facts(state, boundary):
    """Read original positive and strength premises through current preparation.

    Args:
        state: Actually returned clue history with original card membership.
        boundary: Matching genuine authority supplying ordinary hidden frames.

    Returns:
        Raw words, positive words, strong flags and evidence dependencies.
    """
    # No caller replaces a prepared cache: production reconstructs these small
    # shared premises from the unchanged original records at this boundary.
    base = knowledge.prepare_context(state, boundary, Topology.standard(3)).base
    return base.raw, base.positive, base.strong, base.dependencies


@pytest.fixture(scope="module")
def protective_save_boundary():
    """Create a necessary Two Save with observer-specific side evidence.

    Returns:
        Genuine Bob boundary after the accepted bad-side Cathy Save.
    """
    # Alice and Cathy have an R2 Prompt on Bob's original6. Bob still knows
    # only R1/R2/R4 there, so his hidden card cannot prove Cathy's side R2 is
    # duplicated. Preserve this difference before admitting the new clue.
    scenario = clue_rule_test_support.double_chop_boundary(draws=(8, 13))
    before = scenario.state.ready
    assert before.support_masks[0, :, 1, 1].tolist() == [2, 11, 2]
    assert before.role_masks[0, :, 1, 1, 1].tolist() == [2, 0, 2]
    assert (before.duplicated_masks[0, :, 2, 1] & 2).tolist() == [2, 0, 2]
    ordinal = int(scenario.state.clues.count[0])
    selected = scenario.advance(26)
    assert selected.follows.tolist() == [True]
    assert selected.violations.tolist() == [False]
    assert selected.capacity_overflow.tolist() == [False]
    assert selected.unresolved.tolist() == [False]
    assert scenario.state.hand_card_ids[0, 2, :2].tolist() == [10, 11]
    bank = scenario.state.clues
    # Bob's independently clean side retains weak evidence for the possible
    # non-Blue Twos. The observers with a duplicate proof retain no side packet.
    assert bank.touch_strength[0, :, ordinal, :2].tolist() == [[1, 0], [1, 1], [1, 0]]
    assert bool((bank.save_routes.masks[0, :, ordinal] != 0).all())
    assert bool(scenario.state.literal_positive[0, 11])
    assert bank.touch_masks[0, :, ordinal, 1].tolist() == [0, 67650, 0]
    assert bank.touch_dependencies[0, :, ordinal, 1].tolist() == [[0, 0], [1 << 11, 0], [0, 0]]
    return scenario


@pytest.mark.jax
def test_new_public_evidence_does_not_mutate_old_touch_strength(protective_save_boundary):
    """Establish a useful source later without rewriting its old side evidence.

    Args:
        protective_save_boundary: Accepted protection before donor departure.
    """
    # Source strength_lifecycle116 keeps original records and reports immutable.
    # Removing Bob's R2 removes duplication; Cathy's actual unclued Chop discard
    # ends Early Game before Alice connects that surviving R2 through known R1.
    scenario = copy.copy(protective_save_boundary)
    original = scenario.state
    old_facts = _base_touch_facts(original, scenario.authority)
    assert old_facts[1][0, :, 11].tolist() == [0, 67650, 0]
    assert old_facts[2][0, :, 11].tolist() == [False] * 3
    for action in (1, 2):
        setup = scenario.advance(action)
        assert setup.capacity_overflow.tolist() == [False]
        assert setup.unresolved.tolist() == [False]
    assert scenario.state.hand_card_ids[0, 2, 1].item() == 11
    assert not bool(scenario.state.literal_positive[0, 16])
    assert int(scenario.state.ready.support_masks[0, 0, 0, 0]) == 1
    assert scenario.state.early_game.tolist() == [[False] * 3]
    verdict, diagnostic = clue_rule_test_support.inspect_clue(scenario, 15)
    assert diagnostic.focus_card_ids.tolist() == [[11]]
    assert verdict.follows.tolist() == [True]
    assert int(diagnostic.meaning_identities[0, 1]) & 2
    assert scenario.advance(15).follows.tolist() == [True]
    fresh = _base_touch_facts(scenario.state, scenario.authority)
    assert fresh[2][0, :, 11].tolist() == [True] * 3
    assert fresh[0][0, :, 11].tolist() == [2] * 3
    assert (fresh[1] & fresh[0])[0, :, 11].tolist() == [2] * 3
    assert old_facts[2][0, :, 11].tolist() == [False] * 3

    # Newly useful knowledge belongs to the new clue. The returned bank must
    # preserve every old touch, receiver belief and reservation packet exactly.
    occupied = int(original.clues.count[0])
    for name in ("touch_masks", "touch_strength", "touch_dependencies",
                 "touch_belief_masks", "side_reserved_masks",
                 "side_reserved_dependencies"):
        np.testing.assert_array_equal(
            getattr(scenario.state.clues, name)[:, :, :occupied],
            getattr(original.clues, name)[:, :, :occupied], err_msg=name)
    _equal_records(original, protective_save_boundary.state)


@pytest.mark.jax
@pytest.mark.parametrize(("full", "enabled"), ((False, False), (True, False), (True, True)))
def test_rejected_insertions_preserve_nonempty_touch_payload(protective_save_boundary, full, enabled):
    """Keep actual weak records intact when a declared insertion cannot apply.

    Args:
        protective_save_boundary: Genuine learned weak and strong focus records.
        full: Declare the current fixed bank's capacity boundary.
        enabled: Enable the component's atomic record insertion request.
    """
    # Source strength_lifecycle55 supplies allocation controls to the record
    # producer. Only the occupied ordinal is declared; its payload is genuine.
    state = protective_save_boundary.state
    if full:
        state = state.replace(clues=state.clues.replace(
            count=jnp.asarray([hsm_types.MAX_CLUES], jnp.int32)))
    masks = ((3, 0, 0, 0, 0),) * 3
    plan = record_support.touch_only_plan(state, masks, ((1, 0, 0, 0, 0),) * 3)
    actual = records.insert(state, plan, jnp.asarray([enabled]))
    expected = state.replace(
        clues=state.clues.replace(count=state.clues.count + int(enabled)),
        capacity_overflow=jnp.asarray([full and enabled]))
    _equal_records(actual, expected)
    assert bool((state.clues.touch_strength == 1).any())


@pytest.mark.jax
def test_selected_full_bank_preserves_actual_nonempty_original_meanings(protective_save_boundary):
    """Refuse a new clue atomically while carrying every real old record.

    Args:
        protective_save_boundary: Genuine accepted Two Save with a weak focus touch.
    """
    # Source single_useful_clues550 keeps nonempty old payloads, unlike an
    # overflowing initially empty bank. Only the occupied ordinal is supplied.
    scenario = copy.copy(protective_save_boundary)
    assert bool(scenario.state.clues.accepted.any())
    assert bool(scenario.state.clues.save_routes.alive.any())
    assert bool((scenario.state.clues.touch_strength == 1).any())
    occupied = int(scenario.state.clues.count[0])
    original = scenario.state.clues
    normal = copy.copy(scenario)
    baseline = normal.advance(19)
    assert (baseline.follows.tolist(), baseline.violations.tolist()) == ([True], [False])
    assert baseline.capacity_overflow.tolist() == baseline.unresolved.tolist() == [False]
    _assert_trusted_clue_pass_refutes_tentative_twos(original, normal.state.clues, occupied)
    scenario.state = scenario.state.replace(clues=scenario.state.clues.replace(
        count=jnp.asarray([hsm_types.MAX_CLUES], jnp.int32)))
    literal_before = int(scenario.state.literal_masks[0, 4])
    before_turn = int(scenario.authority.turn[0])

    # Bob's real Blue clue supplies Alice's B1 color in both branches. Only
    # the following branch can learn that Bob passed his tentative Finesses;
    # overflow has no trusted verdict and must preserve the complete old bank.
    result = scenario.advance(19)
    assert result.follows.tolist() == result.violations.tolist() == [False]
    assert result.capacity_overflow.tolist() == [True]
    assert result.unresolved.tolist() == [False]
    assert scenario.state.capacity_overflow.tolist() == [True]
    assert int(scenario.authority.turn[0]) == before_turn + 1
    assert int(scenario.state.literal_masks[0, 4]) == literal_before & (31 << 20)
    assert int(scenario.state.literal_masks[0, 4]) != literal_before
    assert scenario.state.clues.count.tolist() == [hsm_types.MAX_CLUES + 1]
    _equal_records(scenario.state.clues, original.replace(
        count=jnp.asarray([hsm_types.MAX_CLUES + 1], jnp.int32)))
    _equal_records(scenario.authority, normal.authority)
    _equal_records(scenario.state.literal_masks, normal.state.literal_masks)
    _equal_records(scenario.state.literal_positive, normal.state.literal_positive)
    assert not bool(protective_save_boundary.state.capacity_overflow[0])


def _assert_trusted_clue_pass_refutes_tentative_twos(original, normal, occupied):
    """Distinguish trusted nonresponse from an overflow's public-only update.

    Args:
        original: Genuine old alternatives before Bob's selected Blue clue.
        normal: Returned records when that clue has a trusted Follow verdict.
        occupied: Count locating the previous Rank2 clue's original group.
    """
    # Bob alone considers his hidden original8 a tentative Y1/G1/W1 supplier.
    # Following by cluing instead refutes those three Twos, retaining R2. No
    # physical reveal or literal clue on original8 can explain this difference.
    group, routes = occupied - 1, original.play_routes
    assert int(original.play_masks[0, 1, group]) == 67650
    assert routes.identities[0, 1, group, 1:4].tolist() == [6, 11, 16]
    assert routes.stage_roles[0, 1, group, 1:4, 0].tolist() == [3] * 3
    assert routes.candidate_ids[0, 1, group, 1:4, 0, 0].tolist() == [8] * 3
    assert routes.conditional[0, 1, group, 1:4, 0].tolist() == [False] * 3
    assert int(normal.play_masks[0, 1, group]) == 2


@pytest.mark.jax
def test_selected_reset_clears_actual_weak_touch_evidence(protective_save_boundary):
    """Reset the complete learned weak bank to exact fresh initialization.

    Args:
        protective_save_boundary: Genuine old game with a weak focused touch.
    """
    # Source strength_lifecycle143 keeps full reset equality, including status.
    # Empty current touch strengths are zero rather than the archived default2.
    original = protective_save_boundary.state
    stale = original.replace(capacity_overflow=jnp.asarray([True]))
    fresh = scenario_support.Scenario(
        3, {0: (4, 9, 14, 19, 24), 1: (0, 5, 10, 15, 20),
            2: (1, 6, 11, 16, 21)})
    result = protective_save_boundary.operations.selected(
        stale, protective_save_boundary.authority, fresh.authority,
        jnp.asarray([5], jnp.int32), jnp.asarray([True]), jnp.asarray([True]))
    _equal_records(result.next_state, fresh.state)
    assert not bool(result.next_state.clues.touch_strength.any())
    assert not bool(result.next_state.clues.accepted.any())
    assert result.next_state.capacity_overflow.tolist() == [False]
    assert result.next_state.unresolved.tolist() == [False]
    assert bool((original.clues.touch_strength == 1).any())


def _assert_original_red_two_survives_bad_clue(before, after):
    """Keep the independently established original R2 through a bad clue.

    Args:
        before: Genuine boundary carrying the earlier original R2 evidence.
        after: Returned state immediately after the violating Yellow clue.
    """
    # The real earlier Rank3 connection already established Bob's original6.
    # A new rejected meaning may refine literals but cannot erase that source.
    assert int(before.hand_card_ids[0, 1, 1]) == 6
    assert int(after.hand_card_ids[0, 1, 1]) == 6
    assert int(before.ready.support_masks[0, 0, 1, 1]) == 2
    routes = before.clues.play_routes
    original_source = jnp.any((routes.candidate_ids == 6)
        & (routes.stage_identity_masks[..., None] != 0), axis=(-1, -2))
    trusted = before.clues.accepted[..., None] & routes.alive
    assert bool((original_source & trusted).any())

    # A known duplicate need not remain useful. Preserve the actual prior
    # meanings and current facts without assigning a new useful R2 promise.
    occupied = int(before.clues.count[0])
    for field in ("candidate_ids", "stage_identity_masks"):
        np.testing.assert_array_equal(getattr(routes, field)[:, :, :occupied],
            getattr(after.clues.play_routes, field)[:, :, :occupied])
    for field in ("support_masks", "good_touch_masks", "duplicated_masks",
                  "role_masks", "ready_masks", "condition_flags",
                  "useful_copy_guaranteed"):
        np.testing.assert_array_equal(getattr(before.ready, field)[0, :, 1, 1],
                                      getattr(after.ready, field)[0, :, 1, 1])


@pytest.mark.jax
def test_executed_bad_color_clue_adds_literal_information_without_trust():
    """Keep the bad Yellow mark while rejecting its later duplicate Two Save."""
    # Source semantic_examples108 supplies Bob's known R2 initially. The shared
    # genuine history produces that premise, so its earlier records remain valid;
    # only the incoming violating clue must add no new trusted group or touch.
    scenario = clue_rule_test_support.double_chop_boundary(draws=(8, 13))
    original = scenario.state
    ordinal = int(scenario.state.clues.count[0])
    literal_before = int(scenario.state.literal_masks[0, 5])
    selected = scenario.advance(11)
    assert selected.follows.tolist() == [False]
    assert selected.violations.tolist() == [True]
    assert selected.capacity_overflow.tolist() == [False]
    assert selected.unresolved.tolist() == [False]
    # Earlier real Rank3 and Rank5 clues excluded those ranks from this Y2.
    # Yellow adds its color while preserving both original negative clues.
    assert literal_before & 992 == 352
    assert int(scenario.state.literal_masks[0, 5]) == 352
    assert bool(scenario.state.literal_positive[0, 5])
    assert not bool(scenario.state.clues.accepted[0, :, ordinal].any())
    assert not bool(scenario.state.clues.touch_masks[0, :, ordinal].any())
    assert not bool(scenario.state.clues.play_routes.alive[0, :, ordinal].any())
    assert not bool(scenario.state.clues.save_routes.alive[0, :, ordinal].any())
    _assert_original_red_two_survives_bad_clue(original, scenario.state)
    for action in (11, 21):
        verdict, diagnostic = clue_rule_test_support.inspect_clue(scenario, action)
        assert verdict.follows.tolist() == [False]
        assert verdict.violations.tolist() == [True]
        if action == 21:
            for name in ("two_save_meaning", "save_principle"):
                column = action_diagnostics.ACTION_FACT_NAMES.index(name)
                assert diagnostic.facts[..., column].tolist() == [False]

    # Publicly playing the other Y2 makes Bob's original card Trash. A later
    # rank-two clue supplies its independent literal identity, without rewriting
    # the old bad clue into trusted evidence or fabricating a dead-card cache.
    # Bob refunds the later rank clue by discarding only his fresh Y4. His
    # original Y2/R2 survive, and no replacement inherits their evidence.
    for action, tokens in zip((3, 20, 6, 4, 5, 21), (2, 1, 1, 2, 2, 1), strict=True):
        setup = scenario.advance(action)
        assert setup.capacity_overflow.tolist() == [False]
        assert setup.unresolved.tolist() == [False]
        assert int(scenario.authority.info_tokens.sum()) == tokens
    assert scenario.state.hand_card_ids[0, 1, 0].item() == 5
    assert scenario.authority.fireworks.sum(axis=-1).tolist()[0][1] == 2
    assert int(scenario.state.literal_masks[0, 5]) == 64
    verdict = scenario.evaluate((0,))
    assert verdict.follows.tolist() == [[True]]
    assert verdict.violations.tolist() == [[False]]
