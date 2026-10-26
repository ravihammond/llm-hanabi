"""Keep actor calculations independent of the actor's concealed physical card."""

import copy

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rl.conventions.h_group import knowledge
from rl.conventions.h_group.game_topology import Topology
from tests.src.rl.conventions.h_group import assertion_support, scenario_support
from tests.src.rl.hsm_profiler import profiler_generation_test_support


@jax.jit
def _named_categories(state, boundary):
    """Read each observer's named meanings through current scoped projection.

    Args:
        state: Actual selected records at the same genuine public boundary.
        boundary: Matching physical authority, with concealed scopes unchanged.

    Returns:
        Diagnostic named role words for all actual observer and owner scopes.
    """
    # A stored possible row is not sufficient: the current local projection
    # must still support the named identity within its own observer frame.
    topology = Topology.standard(state.hand_card_ids.shape[1])
    context = knowledge.prepare_context(state, boundary, topology)
    roles, _, _ = knowledge.project_diagnostics(context, state.clues)
    return roles


def _actor_profile(scenario):
    """Inspect the whole original actor catalogue with genuine legality.

    Args:
        scenario: Real authority and returned original tracker carried together.

    Returns:
        Current profiled calculation with every original requested result field.
    """
    # The existing profiler helper specializes only standard geometry. Actual
    # cards, masks and retained meanings remain ordinary runtime arguments.
    players = scenario.state.hand_card_ids.shape[1]
    _, _, legal = scenario_support._actor_inputs(
        scenario.authority, scenario.environment)
    operation = profiler_generation_test_support.catalogue_for(players)
    return operation(scenario.state, scenario.authority, legal[None].astype(jnp.bool_))


def _assert_all_following_clues_retain_the_actual_focus(scenario, profiled):
    """Advance every following clue independently and retain its actual meaning.

    Args:
        scenario: One unchanged original genuine giver boundary.
        profiled: Completed actor catalogue from that same boundary.
    """
    # Each branch starts from the same returned state. Advancing one hypothetical
    # clue never changes the knowledge used to judge another candidate clue.
    following = np.flatnonzero(np.asarray(profiled.result.follows[0]))
    for action in following[following >= 10]:
        focus = int(profiled.evidence.focus_card_ids[0, action, 0])
        owner, slot = assertion_support.card_location(scenario.state, focus)
        assert int(scenario.state.hand_card_ids[0, owner, slot]) == focus
        physical = scenario.authority.player_hands[0, owner, slot].reshape(25)
        identity = int(jnp.argmax(physical))
        selected_scenario = copy.copy(scenario)
        selected = selected_scenario.advance(int(action))
        assert selected.follows.tolist() == [True]
        assert selected.violations.tolist() == [False]
        assert selected.capacity_overflow.tolist() == [False]
        assert selected.unresolved.tolist() == [False]
        meanings = _named_categories(selected_scenario.state, selected_scenario.authority)
        for observer in range(3):
            words = np.asarray(meanings[0, observer, owner, owner * 5 + slot])
            assert int(np.bitwise_or.reduce(words)) & (1 << identity), (
                int(action), observer, focus)


@pytest.mark.jax
def test_two_save_actor_catalogue_ignores_hidden_giver_truth():
    """Keep all original actor fields and every admitted clue across a true swap."""
    # Source clue_knowledge_boundaries179's Two case exchanges only Alice's
    # unknown One with an undealt physical copy. Visible hands and public inputs
    # remain equal; other observers may legitimately know different copies.
    hands = {0: (5, 10, 15, 20, 6), 1: (7, 11, 16, 21, 3),
             2: (1, 8, 12, 17, 22)}
    original = scenario_support.Scenario(3, hands)
    changed = scenario_support.Scenario(3, {**hands, 0: (15, 10, 15, 20, 6)})
    np.testing.assert_array_equal(original.authority.player_hands[:, 1:],
                                  changed.authority.player_hands[:, 1:])
    before = [np.asarray(value).copy() for value in jax.tree.leaves(original.state)]
    profiled, swapped = _actor_profile(original), _actor_profile(changed)
    assert bool(profiled.evidence.two_save_meaning[0, 26])
    assert not np.asarray(profiled.result.capacity_overflow).any()
    assert not np.asarray(profiled.result.unresolved).any()
    for actual, other in zip(jax.tree.leaves(profiled), jax.tree.leaves(swapped), strict=True):
        np.testing.assert_array_equal(actual, other)
    _assert_all_following_clues_retain_the_actual_focus(original, profiled)
    for earlier, later in zip(before, jax.tree.leaves(original.state), strict=True):
        np.testing.assert_array_equal(earlier, later)


# Every other this fixture control reaches its board and literal evidence through
# real events. In each deal Alice's oldest One stays concealed and unplayed;
# exchanging it with an undealt W1 changes no observation available to Alice.
_CATALOGUE_HISTORIES = {
    "direct": (
        (5, 10, 0, 1, 18), (7, 11, 16, 21, 1), (2, 8, 12, 17, 22),
        (23, 8), (7, 28, 23, 7, 28, 23)),
    "finesse": (
        (5, 10, 0, 18, 23), (7, 11, 16, 21, 1), (2, 8, 12, 17, 22),
        (8,), (7, 28, 23)),
    "prompt": (
        (5, 10, 0, 18, 23), (7, 11, 16, 21, 1), (2, 8, 12, 17, 22),
        (8,), (10, 28, 23, 7, 28, 23)),
    "established": (
        (5, 10, 0, 18, 23), (7, 11, 16, 21, 1), (2, 8, 12, 17, 22),
        (8, 13), (21, 28, 1, 10, 28, 23, 7, 28, 23)),
    "five": (
        (5, 10, 0, 18, 23), (7, 11, 16, 21, 1), (4, 8, 12, 17, 22),
        (8,), (7, 28, 23)),
    "critical": (
        (5, 10, 0, 2, 18), (7, 11, 16, 21, 1), (2, 8, 12, 17, 22),
        (8, 13), (10, 27, 23, 3, 25, 23, 7, 28, 23)),
    "bad_touch": (
        (5, 10, 0, 18, 23), (7, 11, 16, 21, 0), (2, 8, 12, 17, 22),
        (8,), (7, 28, 23)),
    "giver_one": (
        (0, 7, 13, 18, 22), (1, 8, 12, 17, 23), (2, 9, 14, 19, 24),
        (), (29, 25, 23)),
    "known_trash": (
        (5, 10, 10, 18, 23), (7, 11, 16, 21, 1), (2, 8, 12, 17, 22),
        (8,), (7, 17, 20)),
}


def _catalogue_history(kind, changed):
    """Reach one original rule boundary with an actually concealed exchange.

    Args:
        kind: Original rule family whose independent premise must hold.
        changed: Whether Alice receives the undealt W1 instead of her One.

    Returns:
        Genuine selected history ending on Alice's next acting turn.
    """
    # Arrange real copies first. Setup clues may violate conventions while
    # still supplying their truthful public literal information to both games.
    alice, bob, cathy, draws, actions = _CATALOGUE_HISTORIES[kind]
    if changed:
        alice = (15,) + alice[1:]
    scenario = scenario_support.Scenario(
        3, {0: alice, 1: bob, 2: cathy}, draws=draws)
    for action in actions:
        selected = scenario.advance(action)
        assert selected.capacity_overflow.tolist() == [False]
        assert selected.unresolved.tolist() == [False]

    # The tested actor always retains the original hidden card. Public stacks,
    # original IDs and currently visible hands are produced by the authority.
    assert int(scenario.authority.cur_player_idx[0].argmax()) == 0
    assert int(scenario.state.hand_card_ids[0, 0, 0]) == 0
    assert int(scenario.authority.player_hands[0, 0, 0].argmax()) == alice[0]
    return scenario


@pytest.mark.jax
@pytest.mark.parametrize("kind, check, action", [
    ("direct", "direct_route", 15), ("finesse", "finesse_route", 15),
    ("prompt", "prompt_route", 15), ("established", "direct_route", 15),
    ("five", "five_save_meaning", 29),
    ("critical", "critical_save_meaning", 15),
    ("bad_touch", "focus_bad_touch", 10),
    ("giver_one", "two_save_meaning", 21),
    ("known_trash", "known_trash", 1),
])
def test_all_actor_rule_families_ignore_hidden_giver_truth(kind, check, action):
    """Keep all original profiled results and actual observer clue admission.

    Args:
        kind: Each remaining original this fixture independent rule family.
        check: Source-specific diagnostic that must genuinely be active.
        action: Original requested action with that diagnostic premise.
    """
    # This extends the first verified Two Save control without hiding a missing
    # rule premise behind an otherwise equal empty or inactive catalogue.
    original = _catalogue_history(kind, False)
    changed = _catalogue_history(kind, True)
    np.testing.assert_array_equal(original.authority.player_hands[:, 1:],
                                  changed.authority.player_hands[:, 1:])
    before = [np.asarray(value).copy() for value in jax.tree.leaves(original.state)]
    profiled, swapped = _actor_profile(original), _actor_profile(changed)
    assert bool(getattr(profiled.evidence, check)[0, action]), kind
    assert not np.asarray(profiled.result.capacity_overflow).any()
    assert not np.asarray(profiled.result.unresolved).any()
    for actual, other in zip(jax.tree.leaves(profiled), jax.tree.leaves(swapped), strict=True):
        np.testing.assert_array_equal(actual, other, err_msg=kind)
    _assert_all_following_clues_retain_the_actual_focus(original, profiled)
    for earlier, later in zip(before, jax.tree.leaves(original.state), strict=True):
        np.testing.assert_array_equal(earlier, later)


@pytest.mark.jax
def test_rank_three_literal_sides_preserve_the_actual_new_finesse_focus():
    """Retain R3 for every observer when Rank3 excludes the side-card R2 risk."""
    # The genuine Finesse boundary has Red1 played and original Bob9
    # ready to supply Red2. Its Rank3 clue excludes Red2 from every touched
    # Cathy side; those old broad domains cannot invent another Red2 promise.
    scenario = _catalogue_history("finesse", False)
    assert scenario.state.hand_card_ids[0, 1, 4].item() == 9
    assert scenario.state.hand_card_ids[0, 2, 0].item() == 10
    original = scenario.evaluate((27,))
    assert original.follows.tolist() == [[True]]
    assert original.violations.tolist() == [[False]]

    # The selected public clue must retain its physically true original focus
    # in Cathy's own knowledge as well as the two observers who can see it.
    selected = scenario.advance(27)
    assert selected.follows.tolist() == [True]
    assert selected.violations.tolist() == [False]
    assert selected.capacity_overflow.tolist() == [False]
    assert selected.unresolved.tolist() == [False]
    assert scenario.state.hand_card_ids[0, 2, 0].item() == 10
    assert scenario.state.ready.role_masks[0, :, 2, 0, 0].tolist() == [4, 4, 4]
