"""Keep independent response permissions and original finesse interpretations."""

from functools import partial

import jax
import jax.numpy as jnp
import pytest

from rl.conventions.h_group import (
    HSM, action_diagnostics, card_rules, discard_rules, knowledge, records)
from rl.conventions.h_group.game_topology import Topology
from rl.conventions.h_group.rule_hierarchy import RuleKind
from tests.src.rl.conventions.h_group import (
    assertion_support, record_support, scenario_support)


_evaluate = jax.jit(HSM(Topology.standard(2)).evaluate_actions)
_prepare_three = jax.jit(partial(knowledge.prepare_ready, topology=Topology.standard(3)))


def _genuine_blue_response_boundary(*, white_focus=False):
    """Admit Bob's original blind B1 through Alice's real clue to Cathy's B2.

    Args:
        white_focus: Give Cathy W2 for a separately declared White response.

    Returns:
        Actual Bob turn with the original Blue Finesse, before either refusal.
    """
    # A third player can give this blind connection without needing to know
    # their own concealed connector. Both later R2 draws fit the actual deck.
    scenario = scenario_support.Scenario(3, {
        0: (6, 11, 16, 21, 7), 1: (0, 5, 10, 15, 20),
        2: (21, 8, 12, 16 if white_focus else 17, 3),
    }, draws=(1, 1))
    selected = scenario.advance(19)
    assert selected.follows.tolist() == [True]
    assert selected.violations.tolist() == [False]
    assert selected.capacity_overflow.tolist() == selected.unresolved.tolist() == [False]
    assert int(scenario.authority.cur_player_idx[0].argmax()) == 1
    assert int(scenario.state.ready.ready_masks[0, 1, 1, 4, 2]) == 1 << 20
    return scenario


def _independent_white_response_boundary(white_kind):
    """Place the source's declared White group beside the genuinely earned Blue.

    Args:
        white_kind: Original Prompt1 or Finesse2 for Bob's held W1original8.

    Returns:
        Actual Bob boundary with typed White premises and produced shared facts.
    """
    # This fixture itself supplies this independent relationship. Its Prompt also
    # supplies a prior White literal clue; no resulting role or readiness is set.
    scenario = _genuine_blue_response_boundary(white_focus=True)
    state = scenario.state
    if white_kind == 1:
        white = (jnp.arange(25) // 5 == 3).astype(scenario.authority.card_knowledge.dtype)
        scenario.authority = scenario.authority.replace(
            card_knowledge=scenario.authority.card_knowledge.at[0, 1, 3].set(white),
            colors_revealed=scenario.authority.colors_revealed.at[0, 1, 3, 3].set(1))
        state = state.replace(literal_masks=state.literal_masks.at[0, 8].set(31 << 15),
                              literal_positive=state.literal_positive.at[0, 8].set(True))

    # The stored original W1source8 connects only to CathyW2focus13. Every
    # observer retains this independent group, never a global interpretation.
    bank = state.clues
    assert int(bank.count[0]) == 1
    empty = records.empty_play_routes((1, 3))
    white = records.make_play_routes(
        empty.identities.at[..., 0].set(16), empty.alive.at[..., 0].set(True),
        empty.stage_identity_masks.at[..., 0, 0].set(1 << 15),
        empty.stage_roles.at[..., 0, 0].set(white_kind + 1),
        empty.candidate_ids.at[..., 0, 0, 0].set(8), empty.conditional)
    routes = jax.tree.map(lambda table, value: table.at[:, :, 1].set(value),
                          bank.play_routes, white)
    bank = bank.replace(count=bank.count.at[0].set(2),
        giver=bank.giver.at[0, 1].set(0), target=bank.target.at[0, 1].set(2),
        kind=bank.kind.at[0, 1].set(0), value=bank.value.at[0, 1].set(3),
        touched_card_ids=bank.touched_card_ids.at[0, 1, 0].set(13),
        focus_card_ids=bank.focus_card_ids.at[0, :, 1].set(13),
        accepted=bank.accepted.at[0, :, 1].set(True), play_routes=routes)
    state = state.replace(clues=bank)
    prepared = _prepare_three(state, scenario.authority)
    assert prepared.unresolved.tolist() == [False]
    scenario.state = state.replace(ready=prepared.ready, unresolved=prepared.unresolved)
    return scenario


def _assert_blue_actions(scenario, actions, expected, finesse_actions):
    """Check ordinary verdicts beside each original Finesse response reason.

    Args:
        scenario: Actual Bob turn carrying the unchanged original Blue duty.
        actions: Legal card actions from the original source's control matrix.
        expected: Independently specified following flags in that request order.
        finesse_actions: Original Finesse plays expected among these actions.
    """
    # Genuine legality and the canonical evaluator supply every verdict. The
    # local producers keep ordinary permissions separate from Finesse reasons.
    ids = jnp.asarray([actions], jnp.int32)
    _, _, actual_legal = scenario_support._actor_inputs(
        scenario.authority, scenario.environment)
    legal = actual_legal[ids[0]][None].astype(jnp.bool_)
    assert legal.tolist() == [[True] * len(actions)]
    verdict = scenario.evaluate(actions)
    assert verdict.follows.tolist() == [expected]
    assert verdict.violations.tolist() == [[not follows for follows in expected]]
    assert verdict.capacity_overflow.tolist() == verdict.unresolved.tolist() == [
        [False] * len(actions)]
    topology = Topology.standard(3)
    plays = card_rules.prepare_plays(scenario.state, scenario.authority, ids, legal, topology)
    discards = discard_rules.prepare_discards(
        scenario.state, scenario.authority, ids, legal, topology)

    # An actually following B1 play already proves action availability. No
    # hypothetical clues or assumed Early Game flag are needed for diagnostics.
    available = jnp.any(verdict.follows & (ids >= 5), axis=-1)
    assert available.tolist() == [True]
    diagnostic = action_diagnostics.merge(
        action_diagnostics.play(plays, verdict, 5),
        action_diagnostics.discard(discards, verdict, available, 5))
    assert diagnostic.rule_follows[..., RuleKind.FINESSE_RESPONSE].tolist() == [
        [action in finesse_actions for action in actions]]
    assert diagnostic.rule_violations[..., RuleKind.FINESSE_RESPONSE].tolist() == [
        [False] * len(actions)]


@pytest.mark.jax
def test_ready_finesse_keeps_ordinary_chop_and_rejects_unsupported_actions():
    """Allow original B1 and ordinary Chop while other cards lack permission."""
    # Early Game has ended, so Chop is independently permitted. The remaining
    # unknown cards receive no permission merely because B1 is ready.
    state, boundary = record_support.required_response_boundary()
    actions, legal = jnp.arange(10)[None], jnp.ones((1, 10), jnp.bool_)
    verdict = _evaluate(state, boundary, actions, legal)
    assert verdict.follows.tolist() == [[True] + [False] * 8 + [True]]
    assert verdict.violations.tolist() == [[False] + [True] * 8 + [False]]
    assert verdict.capacity_overflow.tolist() == [[False] * 10]
    assert verdict.unresolved.tolist() == [[False] * 10]

    # Only B1 carries the positive Finesse reason. Unsupported actions retain
    # their ordinary violations without inventing a Finesse blocker.
    topology = Topology.standard(2)
    plays = card_rules.prepare_plays(state, boundary, actions, legal, topology)
    discarded = discard_rules.prepare_discards(state, boundary, actions, legal, topology)
    diagnostic = action_diagnostics.merge(
        action_diagnostics.play(plays, verdict, 5),
        action_diagnostics.discard(discarded, verdict, jnp.asarray([False]), 5))
    assert diagnostic.rule_violations[..., RuleKind.FINESSE_RESPONSE].tolist() == [
        [False] * 10]
    assert diagnostic.rule_follows[..., RuleKind.FINESSE_RESPONSE].tolist() == [
        [False] * 9 + [True]]


@pytest.mark.jax
@pytest.mark.parametrize("white_kind", (1, 2), ids=("ready-prompt", "other-finesse"))
def test_ready_blue_finesse_allows_the_independent_white_response(white_kind):
    """Allow original B1 beside either independently ready W1 response kind.

    Args:
        white_kind: The Prompt or the other ready Finesse.
    """
    # Both responses are independently ready. Their current positions preserve
    # the response ordering without making either permitted play a violation.
    state, boundary = record_support.required_response_boundary(white_kind)
    assert int(state.ready.ready_masks[0, 0, 0, 3, white_kind]) == 1 << 15
    assert int(state.ready.ready_masks[0, 0, 0, 4, 2]) == 1 << 20
    actions = jnp.asarray([[8, 9]], jnp.int32)
    legal = jnp.ones((1, 2), jnp.bool_)
    verdict = _evaluate(state, boundary, actions, legal)
    assert verdict.follows.tolist() == [[True, True]]
    assert verdict.violations.tolist() == [[False, False]]
    assert verdict.capacity_overflow.tolist() == verdict.unresolved.tolist() == [[False, False]]
    facts = card_rules.prepare_plays(state, boundary, actions, legal, Topology.standard(2))
    diagnostic = action_diagnostics.play(facts, verdict, 5)
    assert diagnostic.rule_violations[..., RuleKind.FINESSE_RESPONSE].tolist() == [[False, False]]
    assert diagnostic.rule_follows[..., RuleKind.FINESSE_RESPONSE].tolist() == [[white_kind == 2, True]]
    assert diagnostic.rule_follows[..., RuleKind.PROMPT_RESPONSE].tolist() == [[white_kind == 1, False]]


@pytest.mark.jax
def test_possible_finesse_does_not_block_an_unobligated_local_meaning():
    """Allow ordinary Chop when an original Save can avoid the Finesse."""
    # The interpretation without the obligation is represented by one
    # current same-clue Save lane. The local producer derives no compulsory R1;
    # no cached false priority flag is supplied merely to force the answer.
    state, evidence = record_support.response_group_state(False, False)
    assert evidence.play_possible is True
    assert int(state.ready.ready_masks[0, 0, 0, 0, 2]) == 1
    state, evidence = record_support.response_group_state(True, False)
    assert evidence.play_possible is True
    assert int(state.ready.role_masks[0, 0, 0, 4, 4]) == 2
    assert int(state.ready.ready_masks[0, 0, 0, 0, 2]) == 0
    raw = scenario_support.arranged_authority(
        2, {0: (0, 5, 10, 15, 1), 1: (2, 6, 11, 16, 20)})
    boundary = jax.tree.map(lambda value: value[None], raw)
    boundary = boundary.replace(info_tokens=jnp.zeros_like(boundary.info_tokens))
    state = state.replace(early_game=jnp.zeros((1, 2), jnp.bool_))
    actions, legal = jnp.asarray([[0]], jnp.int32), jnp.asarray([[True]])
    verdict = _evaluate(state, boundary, actions, legal)
    assert verdict.follows.tolist() == [[True]]
    assert verdict.violations.tolist() == [[False]]
    assert verdict.capacity_overflow.tolist() == verdict.unresolved.tolist() == [[False]]
    facts = discard_rules.prepare_discards(state, boundary, actions, legal, Topology.standard(2))
    diagnostic = action_diagnostics.discard(facts, verdict, jnp.asarray([False]), 5)
    assert diagnostic.rule_violations[..., RuleKind.FINESSE_RESPONSE].tolist() == [[False]]


@pytest.mark.jax
def test_skipped_original_finesse_remains_ready_through_two_real_rotations():
    """Retain original B1 through both an Early Game violation and later Chop."""
    # Source finesse_responses188 supplied a two-player duty. A real third
    # giver now creates Bob's original B1 through the accepted Blue-to-Cathy clue.
    scenario = _genuine_blue_response_boundary()
    assert scenario.state.hand_card_ids[0, 1].tolist() == [5, 6, 7, 8, 9]
    assert int(scenario.authority.player_hands[0, 1, 4].argmax()) == 20
    _assert_blue_actions(scenario, tuple(range(10)), [False] * 9 + [True], (9,))

    # The same original9 survives each skipped response. Real Cathy and Alice
    # turns return Bob's opportunity without moving its duty onto either draw.
    for rotation, slot in ((0, 3), (1, 2)):
        refused = scenario.advance(0)
        assert refused.follows.tolist() == [rotation > 0]
        assert refused.violations.tolist() == [rotation == 0]
        assert refused.capacity_overflow.tolist() == refused.unresolved.tolist() == [False]
        for action in (11, 17):
            update = scenario.advance(action)
            assert update.capacity_overflow.tolist() == update.unresolved.tolist() == [False]
        assert int(scenario.authority.cur_player_idx[0].argmax()) == 1
        assert assertion_support.card_location(scenario.state, 9) == (1, slot)
        assert int(scenario.state.hand_card_ids[0, 2, 0]) == 10
        assert int(scenario.state.ready.ready_masks[0, 1, 1, slot, 2]) == 1 << 20
        assert int(scenario.state.hand_card_ids[0, 1, 4]) == 15 + rotation
        assert int(scenario.authority.player_hands[0, 1, 4].argmax()) == 1
        assert not bool(scenario.state.literal_positive[0, 15 + rotation])
        assert int(scenario.state.ready.ready_masks[0, 1, 1, 4, 2]) == 0

        # The first discard ends Early Game, allowing the later ordinary Chop.
        # The original B1 keeps its own reason as its hand slot moves left.
        actions = tuple(range(10)) if rotation == 0 else (7, 8)
        follows = [True] + [False] * 7 + [True, False] if rotation == 0 else [True, False]
        _assert_blue_actions(scenario, actions, follows, (slot + 5,))


@pytest.mark.jax
@pytest.mark.parametrize("white_kind", (1, 2), ids=("deferred-prompt", "deferred-finesse"))
def test_answering_original_blue_finesse_preserves_its_independent_white_response(white_kind):
    """Return to the same W1 after answering the independent original B1.

    Args:
        white_kind: The archived independent White Prompt or Finesse premise.
    """
    # Source finesse_responses239 explicitly injected its separate White group.
    # Keep that premise typed, while genuine Blue admission and every later
    # physical response use the real authority and canonical selected operation.
    scenario = _independent_white_response_boundary(white_kind)
    assert assertion_support.card_location(scenario.state, 8) == (1, 3)
    assert int(scenario.state.ready.ready_masks[0, 1, 1, 3, white_kind]) == 1 << 15
    finesse_actions = (8, 9) if white_kind == 2 else (9,)
    _assert_blue_actions(scenario, (8, 9), [True, True], finesse_actions)

    # A true B1 success removes only original9. The unrelated partner turns
    # cannot consume the independent original8 or give its new R2 draw a role.
    answered = scenario.advance(9)
    assert answered.follows.tolist() == [True]
    assert answered.violations.tolist() == [False]
    assert answered.capacity_overflow.tolist() == answered.unresolved.tolist() == [False]
    assert int(scenario.state.revealed_identities[0, 9]) == 20
    assert int(scenario.authority.fireworks[0, 4].sum()) == 1
    for action in (11, 17):
        update = scenario.advance(action)
        assert update.capacity_overflow.tolist() == update.unresolved.tolist() == [False]
    assert int(scenario.authority.cur_player_idx[0].argmax()) == 1
    assert assertion_support.card_location(scenario.state, 8) == (1, 3)
    assert int(scenario.state.hand_card_ids[0, 1, 4]) == 15
    assert not bool(scenario.state.literal_positive[0, 15])
    assert scenario.state.ready.role_masks[0, 1, 1, 4, 1:3].tolist() == [0, 0]
    assert int(scenario.state.ready.ready_masks[0, 1, 1, 3, white_kind]) == 1 << 15
    assert scenario.state.clues.play_routes.candidate_ids[0, :, 1, 0, 0].tolist() == [
        [8, -1, -1, -1, -1]] * 3

    # Preserve the original final White-versus-draw permission control for both
    # role kinds. A retained name alone would not prove the response still works.
    verdict = scenario.evaluate((8, 9))
    assert verdict.follows.tolist() == [[True, False]]
    assert verdict.violations.tolist() == [[False, True]]
    assert verdict.capacity_overflow.tolist() == verdict.unresolved.tolist() == [[False, False]]
