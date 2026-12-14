"""Keep a white finesse attached to its original focus through later clues."""

from functools import partial

import jax
import jax.numpy as jnp
import pytest

from rl.conventions.h_group import card_rules, knowledge, receiver_decisions
from rl.conventions.h_group.game_topology import Topology
from rl.hsm_profiler.snapshot import identity_codes

from tests.src.rl.conventions.h_group.scenario_support import Scenario
from tests.src.rl.hsm_profiler.profiler_generation_test_support import (
    catalogue_for, inspect_scenario_report, runtime_for,
)


WHITE_CLUE_PREFIX = (38, 22, 22, 5, 4, 4, 17, 34, 5, 0, 0, 26)
_prepare_ready = jax.jit(partial(knowledge.prepare_ready, topology=Topology.standard(5)))


def _advance(runtime, actions):
    """Apply the real public history without prescribing incidental verdicts.

    Args:
        runtime: Public profiler carrying the actual authority and HSM state.
        actions: Legal actions in their original chronological order.
    """
    # The environment supplies each reveal and draw; only returned state survives.
    for action in actions:
        runtime.advance(action)
        assert runtime.state.unresolved.tolist() == [False]
        assert runtime.state.capacity_overflow.tolist() == [False]


def _alice_cards(snapshot):
    """Read Alice's original white side and focus from the canonical snapshot.

    Args:
        snapshot: Completed public profiler snapshot at the current boundary.

    Returns:
        Original side and focus records, independent of their current slots.
    """
    # Stable IDs keep these assertions meaningful after another card leaves.
    alice = next(hand for hand in snapshot["hands"] if hand["seat"] == 0)
    cards = {card["card_id"]: card for card in alice["cards"]}
    return cards[22], cards[25]


@jax.jit
def _alice_decisions(state, authority):
    """Read Alice's own current decisions while another player is acting.

    Args:
        state: Returned all-observer tracker at the genuine boundary.
        authority: Matching unbatched authority, with its actual actor unchanged.

    Returns:
        Alice's current decision facts from the production decision reader.
    """
    # Canonical snapshots follow the actual actor. Supplement those assertions
    # with Alice's cached perspective, without inventing a different game turn.
    boundary = jax.tree.map(lambda value: value[None], authority)
    facts = jax.tree.map(lambda value: value[:, 0], state.ready)
    clued = state.literal_positive[0, jnp.maximum(state.hand_card_ids, 0)]
    return receiver_decisions.current(
        facts, card_rules.dead_mask(boundary), card_rules.playable_mask(boundary),
        card_rules.remaining_copies(boundary), clued=clued)


def _assert_alice_reading(runtime, focus, side):
    """Check the two original white cards in Alice's own decision context.

    Args:
        runtime: Genuine seeded runtime at the current boundary.
        focus: Expected Play identity codes on original slot three.
        side: Expected Good Touch identity codes on original slot two.
    """
    # Neither white card moves during this immediate-response trajectory.
    facts = _alice_decisions(runtime.state, runtime.authority)
    assert identity_codes(int(facts.role_masks[0, 0, 3, 0])) == focus
    assert identity_codes(int(facts.good_touch_masks[0, 0, 2])) == side
    assert not bool(facts.known_trash[0, 0, 3])


@pytest.mark.jax
def test_passed_supplier_without_focus_fallback_releases_red_three():
    """Remove R3 when the passed original leaves no possible R2 supplier."""
    runtime = runtime_for(5)
    runtime.reset(1)
    # Alice passes her original R2 and draws the other copy. Bob cannot supply
    # R2, and Cathy's rank-three focus was never a lower R2 fallback.
    _advance(runtime, (28, 4, 21, 45, 7, 6))
    for actions in ((), (5,)):
        _advance(runtime, actions)
        snapshot = runtime.snapshot()
        cathy = next(hand for hand in snapshot["hands"] if hand["seat"] == 2)
        focus = next(card for card in cathy["cards"] if card["card_id"] == 10)
        assert focus["physical_identity"] == "W3"
        assert focus["meanings"]["good_touch"] == ["W3"]
        assert focus["meanings"]["play"] == ["W3"]
        assert focus["note_identities"] == ["W3"]
        assert "R3" in focus["grounded"]


@pytest.mark.jax
def test_later_three_clue_preserves_the_confirmed_white_two():
    """Keep Alice's W2 playable after Cathy's response and Emily's delayed clue."""
    # This is the reported seed, including the blind W1 and subsequent R1 play.
    runtime = runtime_for(5)
    runtime.reset(16)
    _advance(runtime, WHITE_CLUE_PREFIX[:-1])
    _assert_alice_reading(runtime, [], [])
    _advance(runtime, WHITE_CLUE_PREFIX[-1:])
    _assert_alice_reading(runtime, ["W1", "W2"], ["W2", "W4", "W5"])
    for action in (7, 5, 35):
        _advance(runtime, (action,))
        _assert_alice_reading(runtime, ["W2"], ["W4", "W5"])
    snapshot = runtime.snapshot()
    side, focus = _alice_cards(snapshot)

    # The new W3 depends on the existing focus; it cannot prompt the W4 side.
    assert focus["physical_identity"] == "W2"
    assert focus["meanings"]["play"] == ["W2"]
    assert focus["meanings"]["good_touch"] == ["W2"]
    assert focus["ready"]["play"] == ["W2"]
    assert focus["known_trash"] is False
    assert side["meanings"]["good_touch"] == ["W4", "W5"]
    assert side["meanings"]["prompt"] == []
    assert side["grounded"] == ["W1", "W2", "W4", "W5"]
    actions = {row["action_id"]: row for row in snapshot["actions"]}
    assert actions[7]["follows"] and not actions[7]["violations"]
    assert not actions[6]["follows"] and actions[6]["violations"]
    assert not actions[3]["follows"] and actions[3]["violations"]


@pytest.mark.jax
def test_initial_white_side_excludes_the_shared_one_reservation():
    """Reserve W1 across both focus readings without changing literal knowledge."""
    # The lower reading supplies W1 at the focus; the higher supplies it through
    # the finesse. The other touched white card cannot promise that same W1.
    runtime = runtime_for(5)
    runtime.reset(16)
    _advance(runtime, WHITE_CLUE_PREFIX)
    snapshot = runtime.snapshot()
    side, focus = _alice_cards(snapshot)
    assert focus["meanings"]["play"] == ["W1", "W2"]
    assert side["meanings"]["good_touch"] == ["W2", "W4", "W5"]
    assert side["grounded"] == ["W1", "W2", "W4", "W5"]

    # Cathy models Alice with both hands hidden, leaving room for another W1.
    # Alice herself sees Cathy's two W1s, so the shared promise uses her last copy.
    assert snapshot["observer_seat"] == 2
    assert side["meanings"]["duplicated"] == ["W1"]
    alice = _alice_decisions(runtime.state, runtime.authority)
    assert "W1" not in identity_codes(int(alice.duplicated_masks[0, 0, 2]))


@pytest.mark.jax
def test_passed_original_can_confirm_the_higher_focus_on_a_later_turn():
    """Keep W2 possible while allowing W1, then recognize Cathy's late reply."""
    runtime = runtime_for(5)
    runtime.reset(16)
    # Cathy keeps her original W1 while discarding another card. Donald and
    # Emily play their unrelated cards before Alice's first response opportunity.
    _advance(runtime, WHITE_CLUE_PREFIX + (0, 5, 6))
    snapshot = runtime.snapshot()
    side, focus = _alice_cards(snapshot)
    assert focus["meanings"]["play"] == ["W1", "W2"]
    assert side["meanings"]["good_touch"] == ["W2", "W4", "W5"]
    play = next(row for row in snapshot["actions"] if row["action_id"] == 7)
    assert play["follows"] and not play["violations"]
    assert play["rules"]["play_response"]["follows"] is True

    # Alice postpones the uncertain play. Cathy's same original W1 has moved
    # to slot two after her discard, and still answers the original white clue.
    _advance(runtime, (0, 0))
    assert runtime.advance(6) == {"follows": True, "violations": False}
    _advance(runtime, (4, 4))
    snapshot = runtime.snapshot()
    side, focus = _alice_cards(snapshot)
    assert focus["meanings"]["play"] == ["W2"]
    assert focus["ready"]["play"] == ["W2"]
    assert focus["known_trash"] is False
    # A later draw exposes the sole W5 in another hand, so ordinary copy
    # knowledge now narrows the side further than at the original boundary.
    assert any(card["physical_identity"] == "W5"
               for hand in snapshot["hands"] if hand["seat"] != 0
               for card in hand["cards"])
    assert "W5" not in side["grounded"]
    assert side["meanings"]["good_touch"] == ["W4"]
    play = next(row for row in snapshot["actions"] if row["action_id"] == 6)
    assert play["follows"] and not play["violations"]


@pytest.mark.jax
def test_departed_focus_releases_its_side_reservation():
    """Restore the original side's R1 belief when the held focus is discarded."""
    game = Scenario(5, {
        0: (5, 6, 11, 21), 1: (0, 1, 18, 13), 2: (7, 12, 22, 15),
        3: (3, 9, 14, 10), 4: (2, 23, 17, 16),
    })
    # Bob's chopped R1 focuses Alice's Red clue, reserving R1 away from its side.
    game.advance(8)
    before = inspect_scenario_report(game, [8], catalogue_for(5)).snapshot
    bob = next(hand for hand in before["hands"] if hand["seat"] == 1)
    assert bob["cards"][1]["meanings"]["good_touch"] == ["R2", "R3", "R4", "R5"]
    assert "R1" in bob["cards"][1]["grounded"]

    # A real discard removes that original focus without playing the rank.
    # Its independent side survives, while the new draw inherits no clue.
    game.advance(0)
    after = inspect_scenario_report(game, [8, 0], catalogue_for(5)).snapshot
    bob = next(hand for hand in after["hands"] if hand["seat"] == 1)
    side = bob["cards"][0]
    assert side["card_id"] == 5
    assert side["meanings"]["good_touch"] == ["R1", "R2", "R3", "R4", "R5"]
    assert bob["cards"][-1]["literal_clued"] is False


def _negative_clue_boundary():
    """Reach Bob's late W1 after a negative clue excludes the lower focus.

    Returns:
        Genuine scenario and public history before Bob's second opportunity.
    """
    game = Scenario(5, {
        0: (1, 6, 11, 21), 1: (7, 12, 22, 15), 2: (2, 8, 13, 5),
        3: (3, 9, 14, 10), 4: (0, 23, 18, 16),
    })
    # Bob postpones his W1 by cluing Emily's R1. That clue excludes W1 from
    # her white focus, while the following real turns pass the other originals.
    history = [26, 38, 10, 28, 4, 20]
    for action in history:
        update = game.advance(action)
        assert update.unresolved.tolist() == update.capacity_overflow.tolist() == [False]
    return game, history


@pytest.mark.jax
def test_late_original_completes_after_negative_clue_excludes_the_focus():
    """Complete W1 when negative information leaves no unpassed candidate."""
    # Original enabled membership survives the public negative clue.
    game, history = _negative_clue_boundary()
    before = inspect_scenario_report(game, history, catalogue_for(5)).snapshot
    emily = next(hand for hand in before["hands"] if hand["seat"] == 4)
    focus = next(card for card in emily["cards"] if card["card_id"] == 19)
    assert "W1" not in focus["grounded"]
    assert focus["meanings"]["play"] == ["W2"]
    assert focus["ready"]["play"] == []

    # The same original W1 now answers the old clue; no replacement or re-clue
    # supplies the completion that makes the existing white focus ready.
    response = game.advance(7)
    assert response.follows.tolist() == [True]
    assert response.violations.tolist() == [False]
    after = inspect_scenario_report(game, history + [7], catalogue_for(5)).snapshot
    emily = next(hand for hand in after["hands"] if hand["seat"] == 4)
    focus = next(card for card in emily["cards"] if card["card_id"] == 19)
    assert focus["meanings"]["play"] == ["W2"]
    assert focus["ready"]["play"] == ["W2"]


@pytest.mark.jax
@pytest.mark.parametrize("fallback,ordinary,completed", (
    (True, False, True), (False, False, False), (False, True, True),
), ids=("enabled-fallback", "disabled-fallback", "ordinary-completion"))
def test_late_completion_requires_enabled_focus_fallback(fallback, ordinary, completed):
    """Respect explicit fallback withdrawal without blocking ordinary completion.

    Args:
        fallback: Keep the observer's original focus candidate enabled.
        ordinary: Supply an unpassed original as a component progress control.
        completed: Whether the actual W1 can complete this original stage.
    """
    game, _ = _negative_clue_boundary()
    bank, routes = game.state.clues, game.state.clues.play_routes
    groups = bank.accepted[0, 2] & (bank.focus_card_ids[0, 2] == 19)
    matching = groups[:, None] & routes.alive[0, 2] & (routes.identities[0, 2] == 16)
    assert int(matching.sum()) == 1
    group, lane = map(int, jnp.argwhere(matching)[0])
    stage = int(jnp.argmax(routes.stage_identity_masks[0, 2, group, lane] == 1 << 15))
    index = (0, 2, group, lane, stage)
    originals = routes.candidate_ids[index].tolist()
    assert originals[0] == 7 and int(routes.cursor[index]) > 0

    # Declare only Cathy’s observer-local membership/progress premise. Bob's
    # actor records stay intact; these controls do not claim a different history.
    membership = int(routes.candidate_enabled[index])
    if not fallback:
        membership &= ~(1 << originals.index(19))
    routes = routes.replace(
        candidate_enabled=routes.candidate_enabled.at[index].set(membership),
        cursor=routes.cursor.at[index].set(0 if ordinary else routes.cursor[index]))
    game.state = game.state.replace(clues=bank.replace(play_routes=routes))
    prepared = _prepare_ready(game.state, game.authority)
    assert not bool(prepared.unresolved.any())
    game.state = game.state.replace(ready=prepared.ready, unresolved=prepared.unresolved)

    # The real next play uses freshly derived permissions and records its own
    # public reveal. A passed original needs the enabled structural fallback.
    response = game.advance(7)
    assert response.follows.tolist() == [True]
    assert bool(game.state.clues.play_routes.done[index]) is completed
    assert int(game.state.clues.play_routes.fulfilled_by[index]) == (7 if completed else -1)
