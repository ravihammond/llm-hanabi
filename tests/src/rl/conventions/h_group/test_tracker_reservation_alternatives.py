"""Require the single-useful side waiver to survive same-clue alternatives."""

from functools import partial

import jax
import jax.numpy as jnp
import pytest

from rl.conventions.h_group import (
    action_diagnostics, knowledge, records, role_projection, scope_records)
from rl.conventions.h_group.game_topology import Topology
from tests.src.rl.conventions.h_group import (
    clue_rule_test_support, completion_test_support, scenario_support)


_prepare = jax.jit(partial(knowledge.prepare_ready, topology=Topology.standard(2)))
_context = jax.jit(partial(knowledge.prepare_context, topology=Topology.standard(2)))


def _two_supplier_boundary(blue=False):
    """Admit the same actual Play-Two/Critical-Three history in either color.

    Args:
        blue: Use the Blue donor and physical B2 side instead of White.

    Returns:
        Genuine Alice boundary with the original unmarked Two side and G2 focus.
    """
    # Alternating real One/Two plays establish the this fixture stacks. Bob's W3
    # discard keeps White at1. The Blue control swaps those colored plays and
    # draws the original B2 side instead, without changing event order or IDs.
    own = (0, 5, 20, 15, 10) if blue else (0, 5, 15, 20, 10)
    other = (1, 6, 22, 16, 3) if blue else (1, 6, 17, 21, 3)
    draws = ((21, 21, 2, 11, 7, 8, 12, 23, 17) if blue
             else (16, 1, 2, 11, 7, 8, 12, 23, 22))
    scenario = scenario_support.Scenario(
        2, {0: own, 1: other}, draws=draws)
    actions = (13 if blue else 14, 15, 5, 5, 5, 5, 5, 0, 5, 5, 5,
               14 if blue else 13)
    tokens = (7, 6, 6, 6, 6, 6, 6, 7, 7, 7, 7, 6)
    for turn, (action, expected_tokens) in enumerate(zip(actions, tokens, strict=True)):
        selected = scenario.advance(action)
        assert selected.capacity_overflow.tolist() == [False], turn
        assert selected.unresolved.tolist() == [False], turn
        assert int(scenario.authority.info_tokens.sum()) == expected_tokens, turn
        if turn == 11:
            assert selected.follows.tolist() == [True]
            assert selected.violations.tolist() == [False]

    # Only the final accepted color touches the fresh Two. None of the departed
    # Ones can pass their earlier clue membership to its stable original10.
    physical = scenario.authority.player_hands[0].reshape((2, 5, 25)).argmax(-1)
    expected = ([[21, 2, 7, 12, 17], [3, 21, 11, 8, 23]] if blue
                else [[16, 2, 7, 12, 22], [3, 1, 11, 8, 23]])
    assert physical.tolist() == expected
    heights = [2, 2, 1, 2, 1] if blue else [2, 2, 1, 1, 2]
    assert scenario.authority.fireworks.sum(axis=-1).tolist() == [heights]
    color = 4 if blue else 3
    assert int(scenario.authority.discard_pile[0, :, color, 2].sum()) == 1
    assert scenario.state.hand_card_ids[0, 0].tolist() == [10, 12, 14, 16, 18]
    assert scenario.state.hand_card_ids[0, 1].tolist() == [9, 11, 13, 15, 17]
    assert int(scenario.state.literal_masks[0, 10]) == 31 << (5 * color)
    assert not bool(scenario.state.literal_positive[0, 11])
    assert scenario.state.ready.role_masks[0, 0, 1, 1].tolist() == [0] * 6
    assert int(scenario.authority.cur_player_idx[0].argmax()) == 0
    return scenario


def _ambiguous_white_supplier_boundary():
    """Keep the original genuine White history unchanged.

    Returns:
        Actual W2 Play/W3 Critical Save boundary before the Rank2 request.
    """
    # The default history is identical to the first independently verified case.
    return _two_supplier_boundary()


def _ambiguous_blue_supplier_with_known_focus_boundary():
    """Keep the explicit unmarked G2 literal beside a generated donor.

    Returns:
        Actual B2/B3 supplier boundary with the original supplied G2 premise.
    """
    # This fixture supplied this singleton without a positive clue. Preserve only
    # that current literal input; ordinary and semantic outputs remain computed.
    scenario = _two_supplier_boundary(blue=True)
    assert not bool(scenario.state.literal_positive[0, 13])
    scenario.authority = scenario.authority.replace(card_knowledge=
        scenario.authority.card_knowledge.at[0, 1, 2].set(
            jax.nn.one_hot(11, 25, dtype=scenario.authority.card_knowledge.dtype)))
    state = scenario.state.replace(literal_masks=
        scenario.state.literal_masks.at[0, 13].set(jnp.uint32(2048)))
    result = _prepare(state, scenario.authority)
    assert result.unresolved.tolist() == [False]
    scenario.state = state.replace(ready=result.ready, unresolved=result.unresolved)
    return scenario


def _add_optional_original_finesse(state):
    """Declare one original Rank3 group with G3-connected and direct W3 Plays.

    Args:
        state: Current literal boundary with actual original19 as the focus.

    Returns:
        Current records containing the two original alternatives and their index.
    """
    # This fixture supplied its prior Finesse record. These native component
    # premises keep an explicit sibling without that duty, never world variants.
    bank = state.clues
    group = int(bank.count[0])
    old = records.empty_play_routes((1, 2))
    routes = records.make_play_routes(
        old.identities.at[..., :2].set(jnp.asarray((12, 17), jnp.int8)),
        old.alive.at[..., :2].set(True),
        old.stage_identity_masks.at[..., 0, 0].set(2048),
        old.stage_roles.at[..., 0, 0].set(3),
        old.candidate_ids.at[..., 0, 0, 0].set(9), old.conditional)
    stored = jax.tree.map(lambda table, value: table.at[:, :, group].set(value),
                          bank.play_routes, routes)
    bank = bank.replace(count=bank.count.at[0].set(group + 1),
        giver=bank.giver.at[0, group].set(1), target=bank.target.at[0, group].set(0),
        kind=bank.kind.at[0, group].set(1), value=bank.value.at[0, group].set(2),
        touched_card_ids=bank.touched_card_ids.at[0, group, 4].set(19),
        focus_card_ids=bank.focus_card_ids.at[0, :, group].set(19),
        accepted=bank.accepted.at[0, :, group].set(True), play_routes=stored)
    return state.replace(clues=bank), group


def _original_finesse_lane_evidence(scenario, group):
    """Read actual compatibility and the original candidate's per-lane reply.

    Args:
        scenario: Declared current records beside their genuine physical boundary.
        group: Original clue-group index containing the optional G2 Finesse.

    Returns:
        Compatible lanes and their actual original9 Finesse role/reply words.
    """
    # Alice's SELF scope sees Bob's original G2, while her G3/W3 focus remains
    # concealed. This gives each native interpretation its real candidate domain.
    context = _context(scenario.state, scenario.authority)
    scope = knowledge.select_inputs(context.inputs, (0, 0, 0))
    routes, saves, focus, accepted = scope_records.group_at(
        scenario.state.clues, 0, 0, group)
    assert bool(accepted)
    assert scope.cards[4].item() == 19
    assert scope.cards[5].item() == 9
    local = scope_records.views(routes, saves, focus, context.support[0, 0, 0],
                                 context.dependencies[0, 0, 0], scope)
    # No conditional window is declared, so native local domains are also the
    # exact reader inputs used for this original candidate's response words.
    role, ready, _, _ = role_projection._stage_words(
        routes, focus, scope.cards, local.domains[:5], local.domains[:5], scope.playable)
    return local.possible, role[:, 5, 2], ready[:, 5, 2]


def _optional_finesse_focus_boundary(focus_is_white=False):
    """Keep two unmarked G2 originals beside one explicitly optional old duty.

    Args:
        focus_is_white: Draw a genuine W3 and supply its singleton literal.

    Returns:
        Scenario, public baseline verdict and computed original lane evidence.
    """
    # The default shared factory is unchanged. Only this case reserves the
    # later focus draw, then uses a real Red filler compatible with G3 and W3.
    identity = 17 if focus_is_white else 12
    word = 131072 if focus_is_white else 135168
    scenario = completion_test_support.duplicate_twos_boundary(
        pair_at_chop=True, extra_draws=(identity,))
    for action in (2, 10):
        selected = scenario.advance(action)
        assert selected.capacity_overflow.tolist() == [False]
        assert selected.unresolved.tolist() == [False]
    assert scenario.state.hand_card_ids[0, 0].tolist() == [10, 12, 16, 18, 19]
    assert int(scenario.authority.player_hands[0, 0, 4].argmax()) == identity
    assert int(scenario.state.literal_masks[0, 19]) & word == word

    # Like the archived injected route, the G3/W3 unary is a declared component
    # premise. No test supplies a role, readiness bit or alternative answer.
    bits = jnp.uint32(1) << jnp.arange(25, dtype=jnp.uint32)
    allowed = ((bits & jnp.uint32(word)) != 0).astype(
        scenario.authority.card_knowledge.dtype)
    scenario.authority = scenario.authority.replace(card_knowledge=
        scenario.authority.card_knowledge.at[0, 0, 4].set(allowed))
    state = scenario.state.replace(literal_masks=
        scenario.state.literal_masks.at[0, 19].set(jnp.uint32(word)))
    original = _prepare(state, scenario.authority)
    assert original.unresolved.tolist() == [False]
    scenario.state = state.replace(ready=original.ready, unresolved=original.unresolved)
    baseline = scenario.evaluate((16,))
    state, group = _add_optional_original_finesse(scenario.state)
    projected = _prepare(state, scenario.authority)
    assert projected.unresolved.tolist() == [False]
    scenario.state = state.replace(ready=projected.ready, unresolved=projected.unresolved)
    possible, role, reply = _original_finesse_lane_evidence(scenario, group)
    return scenario, baseline, possible, role, reply


@pytest.mark.jax
def test_useful_white_two_in_a_save_alternative_vetoes_the_side_waiver():
    """Keep the live side W2 when its donor is not independently W2."""
    # A genuine White clue retains Play W2 and Critical Save W3 on original10.
    # Its W3 interpretation supplies no W2, so that identity remains useful on
    # the next clue's original R2 side rather than becoming an independent Dup.
    scenario = _ambiguous_white_supplier_boundary()
    group = int(scenario.state.clues.count[0]) - 1
    bank = scenario.state.clues
    assert int(bank.focus_card_ids[0, 0, group]) == 10
    assert bool(bank.accepted[0, 0, group])
    assert int(bank.play_routes.masks[0, 0, group]) == 65536
    assert int(bank.save_routes.masks[0, 0, group]) == 131072
    facts = scenario.state.ready
    assert int(facts.support_masks[0, 0, 0, 0]) == 196608
    assert int(facts.good_touch_masks[0, 0, 0, 0]) == 196608
    assert int(facts.role_masks[0, 0, 0, 0, 0]) == 65536
    assert int(facts.role_masks[0, 0, 0, 0, 5]) == 131072
    assert facts.ready_masks[0, 0, 0, 0].tolist() == [0] * 3
    assert not int(facts.duplicated_masks[0, 0, 1, 2]) & 65536
    assert int(facts.support_masks[0, 0, 1, 1]) & 65536
    assert not bool(scenario.state.literal_positive[0, 11])
    assert int(facts.good_touch_masks[0, 0, 1, 1]) == 0

    # Red2 is publicly played, while W2 is live. Without a shared W2 donor the
    # new Rank2 cannot treat its R2 side as expendable, despite its good G2 focus.
    verdict, diagnostic = clue_rule_test_support.inspect_clue(scenario, 16)
    assert diagnostic.focus_card_ids.tolist() == [[13]]
    good_touch = action_diagnostics.ACTION_FACT_NAMES.index("good_touch")
    assert diagnostic.facts[..., good_touch].tolist() == [False]
    assert diagnostic.side_bad_touch_card_ids.tolist() == [[-1, 11, -1, -1, -1]]
    assert verdict.follows.tolist() == [False]
    assert verdict.violations.tolist() == [True]
    assert verdict.capacity_overflow.tolist() == [False]
    assert verdict.unresolved.tolist() == [False]


@pytest.mark.jax
def test_blue_two_side_is_not_trash_when_one_local_meaning_has_no_blue_two_donor():
    """Retain the live B2 side beside its independently known G2 focus."""
    # The same genuine clue history produces Play B2 or Critical Save B3 on
    # original10. Only the original source's unmarked singleton G2 is supplied
    # as a literal component premise; every resulting card fact is calculated.
    scenario = _ambiguous_blue_supplier_with_known_focus_boundary()
    bank = scenario.state.clues
    group = int(bank.count[0]) - 1
    assert int(bank.focus_card_ids[0, 0, group]) == 10
    assert int(bank.play_routes.masks[0, 0, group]) == 2097152
    assert int(bank.save_routes.masks[0, 0, group]) == 4194304
    facts = scenario.state.ready
    assert int(facts.support_masks[0, 0, 0, 0]) == 6291456
    assert int(facts.good_touch_masks[0, 0, 0, 0]) == 6291456
    assert int(facts.role_masks[0, 0, 0, 0, 0]) == 2097152
    assert int(facts.role_masks[0, 0, 0, 0, 5]) == 4194304
    assert facts.ready_masks[0, 0, 0, 0].tolist() == [0] * 3
    assert int(scenario.state.literal_masks[0, 13]) == 2048
    assert int(facts.grounded_masks[0, 0, 1, 2]) == 2048
    assert int(facts.support_masks[0, 0, 1, 2]) == 2048
    assert not int(facts.duplicated_masks[0, 0, 1, 1]) & 2097152
    assert int(facts.support_masks[0, 0, 1, 1]) & 2097152
    assert not bool(scenario.state.literal_positive[0, 11])
    assert not bool(scenario.state.literal_positive[0, 13])
    assert facts.role_masks[0, 0, 1, 1].tolist() == [0] * 6

    # An exact G2 does not settle whether another original supplies B2. The
    # compatible Save B3 interpretation leaves this newly touched B2 useful.
    verdict, diagnostic = clue_rule_test_support.inspect_clue(scenario, 16)
    assert diagnostic.focus_card_ids.tolist() == [[13]]
    good_touch = action_diagnostics.ACTION_FACT_NAMES.index("good_touch")
    assert diagnostic.facts[..., good_touch].tolist() == [False]
    assert diagnostic.side_bad_touch_card_ids.tolist() == [[-1, 11, -1, -1, -1]]
    assert verdict.follows.tolist() == [False]
    assert verdict.violations.tolist() == [True]
    assert verdict.capacity_overflow.tolist() == [False]
    assert verdict.unresolved.tolist() == [False]


@pytest.mark.jax
def test_optional_original_finesse_cannot_certify_one_new_focus_reservation():
    """Retain the uncertain newness without creating observer variants."""
    # The ordinary two-G2 clue follows. One declared original Rank3 group then
    # permits G3 through FinG2 on original9 or immediate W3 with no supplier.
    # Both rows must be genuinely compatible; an immutable candidate alone is
    # not evidence of possible Finesse or uncertainty about the new clue.
    scenario, baseline, possible, fin_roles, fin_replies = (
        _optional_finesse_focus_boundary())
    assert baseline.follows.tolist() == [[True]]
    assert baseline.violations.tolist() == [[False]]
    assert baseline.capacity_overflow.tolist() == [[False]]
    assert baseline.unresolved.tolist() == [[False]]
    assert possible[:2].tolist() == [True, True]
    assert fin_roles[:2].tolist() == [2048, 0]
    assert fin_replies[:2].tolist() == [2048, 0]
    assert scenario.state.hand_card_ids[0, 1, :2].tolist() == [9, 11]
    assert not bool(scenario.state.literal_positive[0, 9])
    assert not bool(scenario.state.literal_positive[0, 11])
    facts = scenario.state.ready
    assert facts.role_masks[0, 0, 1, :2, 2].tolist() == [0, 0]
    assert facts.ready_masks[0, 0, 1, :2, 2].tolist() == [0, 0]
    assert facts.good_touch_masks[0, 0, 1, :2].tolist() == [0, 0]

    # The absent universal duty does not erase the first original's possible
    # old Finesse. It cannot certify one fresh reservation across both meanings.
    verdict, diagnostic = clue_rule_test_support.inspect_clue(scenario, 16)
    assert diagnostic.focus_card_ids.tolist() == [[9]]
    good_touch = action_diagnostics.ACTION_FACT_NAMES.index("good_touch")
    assert diagnostic.facts[..., good_touch].tolist() == [False]
    assert verdict.follows.tolist() == [False]
    assert verdict.violations.tolist() == [True]
    assert verdict.capacity_overflow.tolist() == [False]
    assert verdict.unresolved.tolist() == [False]


@pytest.mark.jax
def test_refuted_original_finesse_cannot_block_a_new_focus_reservation():
    """Ignore a stale G3 lane when the same held focus is independently W3."""
    # The original records still contain FinG2 on original9. A genuinely drawn
    # W3 and its supplied singleton literal refute that G3 interpretation while
    # preserving the stage-free W3 sibling, rather than inventing a completion.
    scenario, baseline, possible, _, _ = _optional_finesse_focus_boundary(
        focus_is_white=True)
    assert baseline.follows.tolist() == [[True]]
    assert baseline.violations.tolist() == [[False]]
    assert baseline.capacity_overflow.tolist() == [[False]]
    assert baseline.unresolved.tolist() == [[False]]
    assert possible[:2].tolist() == [False, True]
    group = int(scenario.state.clues.count[0]) - 1
    routes = scenario.state.clues.play_routes
    assert routes.alive[0, 0, group, :2].tolist() == [True, True]
    assert int(routes.stage_roles[0, 0, group, 0, 0]) == 3
    assert int(routes.candidate_ids[0, 0, group, 0, 0, 0]) == 9
    assert int(scenario.state.hand_card_ids[0, 0, 4]) == 19
    assert int(scenario.authority.player_hands[0, 0, 4].argmax()) == 17
    assert int(scenario.state.literal_masks[0, 19]) == 131072
    assert int(scenario.state.ready.support_masks[0, 0, 0, 4]) == 131072
    assert not bool(scenario.state.literal_positive[0, 9])
    assert not bool(scenario.state.literal_positive[0, 11])

    # Only compatibility changed. The same two new G2 copies still permit the
    # original single-useful reservation; an incompatible stored row cannot veto.
    verdict, diagnostic = clue_rule_test_support.inspect_clue(scenario, 16)
    assert diagnostic.focus_card_ids.tolist() == [[9]]
    good_touch = action_diagnostics.ACTION_FACT_NAMES.index("good_touch")
    assert diagnostic.facts[..., good_touch].tolist() == [True]
    assert verdict.follows.tolist() == [True]
    assert verdict.violations.tolist() == [False]
    assert verdict.capacity_overflow.tolist() == [False]
    assert verdict.unresolved.tolist() == [False]
