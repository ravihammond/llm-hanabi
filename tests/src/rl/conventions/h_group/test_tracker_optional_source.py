"""Require independent source evidence beyond a possible local Finesse."""

import jax.numpy as jnp
import pytest

from rl.conventions.h_group import action_diagnostics, knowledge, records, scope_records
from rl.conventions.h_group.game_topology import Topology
from rl.conventions.h_group.rule_hierarchy import RuleKind
from tests.src.rl.conventions.h_group import clue_rule_test_support, scenario_support


def _optional_source_public_board(profile):
    """Keep both original semantic cases beside their genuine public facts.

    Args:
        profile: Original pure-live R2 or dead-R1/live-Y1 control.

    Returns:
        Alice's actual turn with source0, focus4 and untouched target5 retained.
    """
    # Bob publicly discards the spare R3 and plays R1 in the first control.
    # The second needs only that R1 play, keeping R1 as a dead alternative.
    if profile == "live-two":
        hands = {0: (1, 7, 12, 18, 2), 1: (1, 11, 17, 2, 0)}
        draws, history = (23, 20), (12, 3, 12, 8)
    else:
        assert profile == "dead-one"
        hands = {0: (5, 7, 12, 18, 6), 1: (5, 11, 17, 23, 0)}
        draws, history = (12,), (18, 9)
    scenario = scenario_support.Scenario(2, hands, draws=draws)
    for action in history:
        update = scenario.advance(action)
        assert update.capacity_overflow.tolist() == [False]
        assert update.unresolved.tolist() == [False]

    # All convention records below are declared component premises. These
    # setup events establish only the real board, copies and stable geometry.
    assert scenario.authority.fireworks.sum(axis=-1).tolist() == [[1, 0, 0, 0, 0]]
    assert int(scenario.authority.discard_pile.reshape((1, -1, 25))[0, :, 2].sum()) == (
        1 if profile == "live-two" else 0)
    assert scenario.state.hand_card_ids[0, 0].tolist() == list(range(5))
    assert int(scenario.state.hand_card_ids[0, 1, 0]) == 5
    assert not bool(scenario.state.literal_positive[0, 5])
    return scenario


def _optional_source_records(state, profile, established):
    """Declare one avoidable original Finesse and an independent Play control.

    Args:
        state: Current real stable-card and public-literal ledger.
        profile: R2 before critical R3, or Y1 before saved Y2.
        established: Whether a separate original Play identifies source0.

    Returns:
        Current state with declared typed records, without supplied ready facts.
    """
    # The first group can save focus4 without asking source0 to answer. A
    # second independent group, when supplied, positively identifies source0.
    live, focus, save_kind = (1, 2, 5) if profile == "live-two" else (5, 6, 4)
    bank = records.empty(1, Topology.standard(2))
    original = bank.play_routes
    identities = original.identities.at[0, :, 0, 0].set(focus)
    alive = original.alive.at[0, :, 0, 0].set(True)
    identities = identities.at[0, :, 1, 0].set(live)
    alive = alive.at[0, :, 1, 0].set(established)
    play = records.make_play_routes(
        identities, alive,
        original.stage_identity_masks.at[0, :, 0, 0, 0].set(1 << live),
        original.stage_roles.at[0, :, 0, 0, 0].set(3),
        original.candidate_ids.at[0, :, 0, 0, 0, 0].set(0),
        original.conditional.at[0, :, 0, 0, 0].set(True))
    original_save = bank.save_routes
    saves = records.make_save_routes(
        original_save.identities.at[0, :, 0, 0].set(focus),
        original_save.kinds.at[0, :, 0, 0].set(save_kind),
        original_save.alive.at[0, :, 0, 0].set(True))
    bank = bank.replace(
        count=bank.count.at[0].set(1 + int(established)),
        giver=bank.giver.at[0, :2].set(1), target=bank.target.at[0, :2].set(0),
        kind=bank.kind.at[0, :2].set(1),
        value=bank.value.at[0, :2].set(jnp.asarray(
            (focus % 5, live % 5), bank.value.dtype)),
        accepted=bank.accepted.at[0, :, 0].set(True).at[0, :, 1].set(established),
        focus_card_ids=bank.focus_card_ids.at[0, :, 0].set(4).at[0, :, 1].set(0),
        play_routes=play, save_routes=saves)
    source, target = (66, 2) if profile == "live-two" else (33, 33)
    literal = state.literal_masks.at[0, 0].set(source).at[0, 5].set(target)
    return state.replace(clues=bank, literal_masks=literal)


def _original_optional_source_boundary(profile, established):
    """Prepare every projected fact from the declared original local groups.

    Args:
        profile: Original pure-live or mixed dead/live semantic control.
        established: Whether source0 has a separate original accepted Play.

    Returns:
        Real physical scenario carrying facts produced by current knowledge.
    """
    # Both original meanings must actually fit; an alive flag alone would
    # not prove that the Save remains a counterexample to a supplier duty.
    scenario = _optional_source_public_board(profile)
    topology = Topology.standard(2)
    state = _optional_source_records(scenario.state, profile, established)
    context = knowledge.prepare_context(state, scenario.authority, topology)
    scope = knowledge.select_inputs(context.inputs, (0, 0, 0))
    routes, saves, focus, accepted = scope_records.group_at(
        state.clues, jnp.int32(0), jnp.int32(0), jnp.int32(0))
    local = scope_records.views(routes, saves, focus, context.support[0, 0, 0],
                                context.dependencies[0, 0, 0], scope)
    assert bool(accepted)
    assert bool(local.possible[0]) and bool(local.possible[5])

    # The actual producer owns support, positivity, duplication and roles.
    # Only its result becomes the supplied boundary for the new clue consumer.
    result = knowledge.project_ready(context, state.clues, topology)
    assert result.unresolved.tolist() == [False]
    scenario.state = state.replace(ready=result.ready, unresolved=result.unresolved)
    return scenario


@pytest.mark.jax
@pytest.mark.parametrize(
    ("profile", "established", "original_word", "live_word", "target_word", "action"),
    (("live-two", False, 66, 2, 2, 16),
     ("live-two", True, 66, 2, 2, 16),
     ("dead-one", False, 33, 32, 33, 15),
     ("dead-one", True, 33, 32, 33, 15)),
)
def test_optional_finesse_cannot_supply_an_independent_good_touch_source(
    profile, established, original_word, live_word, target_word, action,
):
    """Count a useful source only after independent accepted evidence supplies it.

    Args:
        profile: Original live-R2 or dead-R1/live-Y1 semantic control.
        established: Whether a separate accepted Play identifies the source.
        original_word: Source possibilities before its local lane is selected.
        live_word: Identity requested by the original conditional Finesse.
        target_word: Original new target's pure-live or mixed dead/live support.
        action: Actual requested Rank2 or Rank1 clue to Bob's original target.
    """
    # Source bounded_clue_rules188's 0/2 parameters selected different game
    # rows, not different card slots. Keep their two semantic premises explicit.
    scenario = _original_optional_source_boundary(profile, established)
    state, bank = scenario.state, scenario.state.clues
    assert int(state.literal_masks[0, 0]) == original_word
    assert not bool(state.literal_positive[0, 0])
    assert int(state.ready.support_masks[0, 0, 0, 0]) == (
        live_word if established else original_word)
    assert int(state.ready.role_masks[0, 0, 0, 0, 2]) == 0
    assert int(state.ready.role_masks[0, 0, 0, 0, 0]) == (
        live_word if established else 0)
    assert int(state.ready.support_masks[0, 0, 1, 0]) == target_word
    assert not bool(state.literal_positive[0, 5])
    assert bool(bank.accepted[0, 0, 0])
    assert int(bank.focus_card_ids[0, 0, 0]) == 4
    assert int(bank.play_routes.stage_identity_masks[0, 0, 0, 0, 0]) == live_word
    assert bool(bank.play_routes.conditional[0, 0, 0, 0, 0])
    assert bool(bank.save_routes.alive[0, 0, 0, 0])

    # The Save sibling avoids the possible Finesse. Only a separate original
    # accepted Play can make this an existing protected copy for the new touch.
    verdict, diagnostic = clue_rule_test_support.inspect_clue(scenario, action)
    assert diagnostic.focus_card_ids.tolist() == [[5]]
    good_touch = action_diagnostics.ACTION_FACT_NAMES.index("good_touch")
    assert diagnostic.facts[..., good_touch].tolist() == [not established]
    assert diagnostic.rule_follows[..., RuleKind.GOOD_TOUCH].tolist() == [not established]
    assert diagnostic.rule_violations[..., RuleKind.GOOD_TOUCH].tolist() == [established]
    assert verdict.follows.tolist() == [not established]
    assert verdict.violations.tolist() == [established]
    assert verdict.capacity_overflow.tolist() == [False]
    assert verdict.unresolved.tolist() == [False]
