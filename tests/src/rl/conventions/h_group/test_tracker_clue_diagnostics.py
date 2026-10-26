# Copyright (c) 2026 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Project current actor meanings without borrowing excluded observer records."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rl.conventions.h_group import (
    action_diagnostics, clue_rules, conditioning, connection_rules, hsm_types,
    records, save_rules,
)
from rl.conventions.h_group.rule_hierarchy import RuleKind
from tests.src.rl.conventions.h_group import record_support, scenario_support
from tests.src.rl.hsm_profiler.profiler_generation_test_support import catalogue_for


def original_diagnostic_context(active):
    """Declare a valid original recipient beside a reordered observer profile.

    Args:
        active: Public legal-clue flag; inactive clues publish no evidence.

    Returns:
        Current typed context whose actor is column one, not column zero.
    """
    # Original5 through9 belong to the same real initial owner. Foreign focus5
    # and inactive focus6 cannot replace the actor's original9 in this projection.
    recipient = jnp.asarray(((5, 6, 7, 8, 9),), jnp.int32)
    clue = hsm_types.PublicClue(
        jnp.asarray((0,), jnp.int32), jnp.asarray((1,), jnp.int32),
        jnp.asarray((0,), jnp.int8), jnp.asarray((0,), jnp.int8),
        jnp.asarray((31,), jnp.uint32), recipient,
        jnp.ones((1, 5), jnp.bool_), recipient, jnp.asarray((active,), jnp.bool_))
    words = jnp.zeros((1, 3, 3, 5), jnp.uint32)
    support = conditioning.ConditionedSupport(
        words, words, words, jnp.zeros((1, 3, 3), jnp.uint32),
        jnp.ones((1, 3), jnp.bool_), jnp.zeros((1, 3, 3), jnp.bool_))
    ready = record_support.prepared_state(3).ready
    return clue_rules.ClueContext(
        clue, support, jnp.zeros((1, 3, 3, 5), jnp.bool_),
        jnp.zeros((1, 3, 3, 5), jnp.bool_), words,
        jnp.zeros((1, 3, 3, 5, 2), jnp.uint32),
        jnp.asarray(((0, 4, 1),), jnp.int32), jnp.zeros((1,), jnp.uint32),
        jnp.asarray(([3, 2, 2, 2, 1] * 5,), jnp.int32),
        jnp.asarray(((1, 0, 2),), jnp.int32), ready, ready)


def original_diagnostic_routes(mode, poison_column=0, poison_role=3):
    """Keep current local alternatives separate from foreign and inactive poison.

    Args:
        mode: Actor alternatives: every category, Play plus Save, or Save only.
        poison_column: Foreign active column zero or inactive column two.
        poison_role: Play, Prompt or Finesse kind on that excluded route.

    Returns:
        Current typed connection and Save results without any generated-fact claim.
    """
    # All identities fit the same Red clue codebook. The old arbitrary union of
    # mixed-color whole variants is replaced by these declared local alternatives.
    play = records.empty_play_routes((1, 3))
    if mode != "save":
        play = play.replace(
            identities=play.identities.at[0, 1, 0].set(jnp.int8(0)),
            alive=play.alive.at[0, 1, 0].set(True))
    if mode == "all":
        play = play.replace(
            identities=play.identities.at[0, 1, 1].set(jnp.int8(2)),
            alive=play.alive.at[0, 1, 1].set(True),
            stage_roles=play.stage_roles.at[0, 1, 1, :2].set(
                jnp.asarray((2, 3), jnp.uint8)),
            stage_identity_masks=play.stage_identity_masks.at[0, 1, 1, :2].set(
                jnp.asarray((1, 2), jnp.uint32)),
            candidate_ids=play.candidate_ids.at[0, 1, 1, 0, 0].set(10)
                .at[0, 1, 1, 1, 0].set(11))
    play = play.replace(
        identities=play.identities.at[0, poison_column, 0].set(jnp.int8(3)),
        alive=play.alive.at[0, poison_column, 0].set(poison_column == 0),
        stage_roles=play.stage_roles.at[0, poison_column, 0, 0].set(jnp.uint8(poison_role)),
        stage_identity_masks=play.stage_identity_masks.at[0, poison_column, 0, 0].set(jnp.uint32(4)),
        candidate_ids=play.candidate_ids.at[0, poison_column, 0, 0, 0].set(12))
    saves = records.empty_save_routes((1, 3))
    ids, kinds = ((4, 1, 2), (3, 4, 5)) if mode == "all" else ((1,), (4,))
    saves = saves.replace(
        identities=saves.identities.at[0, 1, :len(ids)].set(jnp.asarray(ids, jnp.int8)),
        kinds=saves.kinds.at[0, 1, :len(ids)].set(jnp.asarray(kinds, jnp.uint8)),
        alive=saves.alive.at[0, 1, :len(ids)].set(True))
    zero = jnp.zeros((1, 3), jnp.uint32)
    return (connection_rules.Result(play, play.masks, play.masks, zero, zero),
            save_rules.SaveResult(saves, saves.masks, zero))


def original_diagnostic_interpretation(mode, *, recognized=True, active=True,
                                     blocked=None, poison_column=0, poison_role=3):
    """Supply the current completed interpretation consumed by public projection.

    Args:
        mode: Actor's declared alternative family.
        recognized: Completed actor recognition, independently supplied here.
        active: Actual public legal-clue flag for the declared context.
        blocked: Independent Good Touch or Finesse response veto, if present.
        poison_column: Foreign or inactive excluded observer-column position.
        poison_role: Named supplier kind offered only by that excluded column.

    Returns:
        Declared current Interpretation; numerical rule generation is separate.
    """
    # A formatter input is not evidence that convention rules generated it.
    # These tests check the existing consumer's actor filter and reason retention.
    context = original_diagnostic_context(active)
    connected, saved = original_diagnostic_routes(mode, poison_column, poison_role)
    no = jnp.zeros((1, 3), jnp.bool_)
    yes = jnp.ones((1, 3), jnp.bool_)
    hand_no = jnp.zeros((1, 3, 5), jnp.bool_)
    touch = clue_rules.TouchFacts(
        hand_no, jnp.zeros((1, 3, 5), jnp.uint32), hand_no, hand_no,
        no, no, no, yes, hand_no)
    good_veto = jnp.asarray((blocked == RuleKind.GOOD_TOUCH,), jnp.bool_)
    response_veto = jnp.asarray((blocked == RuleKind.FINESSE_RESPONSE,), jnp.bool_)
    recognition = jnp.asarray((int(recognized),), jnp.uint32)
    judgement = clue_rules.ClueJudgement(
        jnp.asarray((31,), jnp.uint32), recognition, jnp.ones((1,), jnp.bool_),
        response_veto, jnp.zeros((1,), jnp.bool_), jnp.ones((1,), jnp.bool_),
        jnp.zeros((1,), jnp.bool_), jnp.asarray((recognized,), jnp.bool_),
        jnp.asarray((not recognized,), jnp.bool_), ~good_veto, good_veto)
    classification = hsm_types.HSMClassification(
        jnp.asarray((active and recognized and blocked is None,), jnp.bool_),
        jnp.asarray((active and blocked is not None,), jnp.bool_),
        jnp.zeros((1,), jnp.bool_), jnp.zeros((1,), jnp.bool_))
    return clue_rules.Interpretation(
        context, touch, connected, saved, classification,
        jnp.zeros((1,), jnp.bool_), jnp.ones((1,), jnp.bool_), judgement)


@pytest.mark.jax
@pytest.mark.parametrize(
    "recognized, active, expected",
    ((True, True, True), (False, True, False), (False, True, False), (True, False, False)),
    ids=("actor-complete", "actor-unproved", "foreign-only", "inactive-clue"))
def test_completed_actor_recognition_gates_every_projected_meaning(
    recognized: bool, active: bool, expected: bool,
) -> None:
    """Keep this fixture actor/proof exclusions without retired whole-variant union.

    Args:
        recognized: Completed current actor recognition supplied to projection.
        active: Current public clue legality, replacing an absent actor profile.
        expected: Independent requirement for meanings and all route categories.
    """
    # The foreign profile always carries a real nonzero route. It cannot rescue
    # absent actor evidence, even when the actor's own alternative rows are full.
    result = original_diagnostic_interpretation("all", recognized=recognized, active=active)
    diagnostic = action_diagnostics.clue(result, 5)
    assert diagnostic.meaning_identities.tolist() == [[1, 4, 16, 2, 4] if expected else [0] * 5]
    for name in ("play_meaning", "five_save_meaning", "two_save_meaning", "critical_save_meaning",
                 "direct_route", "prompt_route", "finesse_route"):
        assert diagnostic.facts[:, action_diagnostics.ACTION_FACT_NAMES.index(name)].tolist() == [expected]
    assert diagnostic.focus_card_ids.tolist() == [[9 if active else -1]]
    assert diagnostic.complete.tolist() == [True]


@pytest.mark.jax
@pytest.mark.parametrize("blocking_rule", (RuleKind.GOOD_TOUCH, RuleKind.FINESSE_RESPONSE))
def test_projected_play_and_save_survive_each_independent_frozen_veto(
    blocking_rule: RuleKind,
) -> None:
    """Retain the exact meanings and raw reason under both known vetoes.

    Args:
        blocking_rule: Independent already-computed rule veto in the supplied result.
    """
    # Numerical veto generation is covered by native rule histories. This slice
    # checks that its public consumer does not erase distinct recognized meanings.
    result = original_diagnostic_interpretation("mixed", blocked=blocking_rule)
    diagnostic = action_diagnostics.clue(result, 5)
    assert diagnostic.meaning_identities.tolist() == [[1, 0, 0, 2, 0]]
    assert bool(diagnostic.rule_violations[0, int(blocking_rule)])
    assert bool(diagnostic.rule_follows[0, int(RuleKind.FOCUSED_CLUE)])
    for name in ("play_meaning", "two_save_meaning", "direct_route"):
        assert diagnostic.facts[:, action_diagnostics.ACTION_FACT_NAMES.index(name)].tolist() == [True]
    assert diagnostic.complete.tolist() == [True]


@pytest.mark.jax
@pytest.mark.parametrize("poison_column", (0, 2), ids=("foreign", "inactive"))
@pytest.mark.parametrize("route_kind", (1, 2, 3), ids=("play", "prompt", "finesse"))
def test_excluded_observer_route_cannot_add_to_actor_save_diagnostics(
    poison_column: int, route_kind: int,
) -> None:
    """Preserve every this fixture excluded-view and supplier-kind counterexample.

    Args:
        poison_column: Active foreign row or inactive original route row.
        route_kind: The excluded Play, Prompt or Finesse supplier kind.
    """
    # A nonzero excluded identity and stage remain in the input. Empty expected
    # output therefore depends on actual filtering, not a pre-erased fixture.
    result = original_diagnostic_interpretation(
        "save", poison_column=poison_column, poison_role=route_kind)
    assert int(result.connected.routes.identities[0, poison_column, 0]) == 3
    assert int(result.connected.routes.stage_roles[0, poison_column, 0, 0]) == route_kind
    diagnostic = action_diagnostics.clue(result, 5)
    assert diagnostic.meaning_identities.tolist() == [[0, 0, 0, 2, 0]]
    for name in ("direct_route", "prompt_route", "finesse_route"):
        assert diagnostic.facts[:, action_diagnostics.ACTION_FACT_NAMES.index(name)].tolist() == [False]
    assert diagnostic.focus_card_ids.tolist() == [[9]]
    assert diagnostic.complete.tolist() == [True]


@pytest.mark.jax
def test_single_current_actor_focus_keeps_its_original_id_and_slot_pair():
    """Keep the actor focus filter with the current singleton focus axis."""
    # The source's two actor whole-variant focuses no longer exist. The current
    # actor's slot4 must map to original9, while foreign slot0 and1 stay excluded.
    result = original_diagnostic_interpretation("mixed")
    assert result.context.observer_ids.tolist() == [[1, 0, 2]]
    assert result.context.focus_slots.tolist() == [[0, 4, 1]]
    assert result.context.clue.recipient_card_ids.tolist() == [[5, 6, 7, 8, 9]]
    diagnostic = action_diagnostics.clue(result, 5)
    assert diagnostic.focus_card_ids.tolist() == [[9]]
    assert diagnostic.focus_bad_touch_card_ids.tolist() == [[-1]]
    assert diagnostic.side_bad_touch_card_ids.tolist() == [[-1] * 5]


@pytest.mark.jax
def test_bad_focus_and_side_references_stay_with_their_original_actor_evidence():
    """Keep this fixture adverse references without foreign or inactive additions."""
    # Current actor column one retains original9 as its bad focus and originals6
    # and8 as bad sides. Poison from the other columns must keep its own IDs.
    result = original_diagnostic_interpretation("mixed", blocked=RuleKind.GOOD_TOUCH)
    bad_focus = jnp.ones((1, 3), jnp.bool_)
    sides = jnp.zeros((1, 3, 5), jnp.bool_)
    sides = sides.at[0, 1, jnp.asarray((1, 3))].set(True)
    sides = sides.at[0, 0, 0].set(True).at[0, 2, 2].set(True)
    result = result._replace(touch=result.touch._replace(
        focus_bad=bad_focus, side_bad_slots=sides))
    diagnostic = action_diagnostics.clue(result, 5)
    names = action_diagnostics.ACTION_FACT_NAMES
    assert diagnostic.facts[:, names.index("focus_bad_touch")].tolist() == [True]
    assert diagnostic.facts[:, names.index("focus_good_touch")].tolist() == [False]
    assert diagnostic.focus_bad_touch_card_ids.tolist() == [[9]]
    assert diagnostic.side_bad_touch_card_ids.tolist() == [[-1, 6, -1, 8, -1]]
    assert diagnostic.facts[:, names.index("necessary_save_exception")].tolist() == [False]


@pytest.mark.jax
@pytest.mark.parametrize(
    "focus_proved, active, expected",
    ((True, True, True), (False, True, False), (True, False, False)),
    ids=("foreign-independent", "actor-unproved", "inactive-clue"))
def test_positive_focus_needs_its_own_current_actor_certificate(
    focus_proved: bool, active: bool, expected: bool,
) -> None:
    """Keep this fixture positive proof separate from the mere absence of badness.

    Args:
        focus_proved: Independently supplied current actor focus-valid certificate.
        active: Legal-clue status replacing the retired absent actor-profile case.
        expected: Required positive focus fact after both current consumer gates.
    """
    # Both excluded profiles remain positive. Their proof cannot supply a missing
    # actor certificate, and the actor has no bad-focus fact in any control.
    result = original_diagnostic_interpretation("mixed", active=active)
    valid = result.touch.valid.at[0, 1].set(focus_proved)
    result = result._replace(touch=result.touch._replace(valid=valid))
    diagnostic = action_diagnostics.clue(result, 5)
    names = action_diagnostics.ACTION_FACT_NAMES
    assert diagnostic.facts[:, names.index("focus_good_touch")].tolist() == [expected]
    assert diagnostic.facts[:, names.index("focus_bad_touch")].tolist() == [False]
    assert diagnostic.complete.tolist() == [True]


@pytest.mark.jax
def test_public_unresolved_clue_cannot_publish_either_focus_polarity():
    """Keep this fixture incomplete giver evidence neutral through actual inspection."""
    # The complete Red clue is genuinely useful. Only the existing declared
    # operational state flag changes, so empty evidence cannot disguise Bad Touch.
    game = scenario_support.Scenario(
        2, {0: (5, 8, 13, 17, 22), 1: (0, 6, 12, 18, 24)})
    _, _, legal = scenario_support._actor_inputs(game.authority, game.environment)
    mask = legal[None].astype(jnp.bool_)
    catalogue = catalogue_for(2)
    complete = catalogue(game.state, game.authority, mask)
    assert bool(complete.result.follows[0, 10])
    assert bool(complete.evidence.focus_good_touch[0, 10])
    assert not bool(complete.evidence.focus_bad_touch[0, 10])
    failed = game.state.replace(unresolved=jnp.asarray((True,), jnp.bool_))
    original = [np.asarray(value).copy() for value in jax.tree.leaves(failed)]
    inspected = catalogue(failed, game.authority, mask)
    assert bool(inspected.result.unresolved[0, 10])
    assert not bool(inspected.result.follows[0, 10])
    assert not bool(inspected.result.violations[0, 10])
    assert not bool(inspected.result.capacity_overflow[0, 10])
    assert not bool(inspected.evidence.focus_good_touch[0, 10])
    assert not bool(inspected.evidence.focus_bad_touch[0, 10])
    column = action_diagnostics.ACTION_FACT_NAMES.index("focus_good_touch")
    assert not bool(inspected.evidence.completeness.facts[0, 10, column])
    for before, after in zip(original, jax.tree.leaves(failed), strict=True):
        np.testing.assert_array_equal(before, after)
