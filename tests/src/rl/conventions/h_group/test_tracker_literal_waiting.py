"""Separate strict clue admission from legacy original-response consumption."""

from functools import partial

import jax
import jax.numpy as jnp
import pytest

from rl.conventions.h_group import knowledge, records
from rl.conventions.h_group.game_topology import Topology
from rl.game.game_layout import extract_deck_order
from tests.src.rl.conventions.h_group.scenario_support import Scenario
from tests.src.rl.hsm_profiler.profiler_generation_test_support import (
    advance_following,
    assert_runtime_complete,
    catalogue_for,
    inspect_boundary,
    original_stage,
    runtime_for,
)


_prepare_five = jax.jit(partial(knowledge.prepare_ready, topology=Topology.standard(5)))


def _seed_one_rejected_three_clue():
    """Reach Emily's actual turn after Donald's rejected Rank3 clue.

    Returns:
        Canonical runtime whose real selected clue remains a violation.
    """
    # The real prefix establishes G1 and accounts for W3. The incoming clue
    # supplies literal rank, but Emily cannot answer G2 before Bob's next turn.
    runtime = runtime_for(5)
    runtime.reset(1)
    for action in (28, 4, 21, 45, 7, 6, 5, 33):
        runtime.advance(action)
        assert_runtime_complete(runtime)
    clue = runtime.snapshot()["actions"][40]
    assert clue["follows"] is False and clue["violations"] is True
    assert runtime.advance(40) == {"follows": False, "violations": True}
    assert_runtime_complete(runtime)
    return runtime


def _retained_rank_three_routes():
    """Declare original response windows for the isolated legacy consumer tests.

    Returns:
        Original Red/Yellow/Green/Blue alternatives with their observer scopes.
    """
    # These are typed component premises, never a claim that the current builder
    # admits them. Alice and Cathy retain their hidden Yellow/Green possibilities;
    # Emily additionally retains Blue, while Bob and Donald see only Red/Green.
    empty = records.empty_play_routes((1, 5))
    alive = empty.alive.at[..., 0].set(True).at[..., 2].set(True)
    alive = alive.at[0, jnp.asarray((0, 2, 4)), 1].set(True).at[0, 4, 4].set(True)
    masks = empty.stage_identity_masks.at[..., 0, 0].set(2)
    masks = masks.at[..., 1, :2].set(jnp.asarray((32, 64), jnp.uint32))
    masks = masks.at[..., 2, :2].set(jnp.asarray((1024, 2048), jnp.uint32))
    masks = masks.at[..., 4, 0].set(1 << 21)
    roles = empty.stage_roles.at[..., 0, 0].set(3).at[..., 4, 0].set(3)
    roles = roles.at[..., 1, :2].set(jnp.asarray((1, 3), jnp.uint8))
    roles = roles.at[..., 2, :2].set(jnp.asarray((1, 3), jnp.uint8))
    candidates = empty.candidate_ids.at[..., 0, 0, 0].set(22)
    candidates = candidates.at[..., 1, 0, 0].set(7).at[..., 2, 0, 0].set(18)
    candidates = candidates.at[0, :, 1, 1, 0].set(
        jnp.asarray((22, -1, 11, -1, 21), jnp.int8))
    candidates = candidates.at[..., 2, 1, 0].set(21).at[0, 4, 4, 0, 0].set(21)
    candidates = candidates.at[0, jnp.asarray((0, 2)), 2, 1, :3].set(
        jnp.asarray((21, 22, 11), jnp.int8))
    conditional = empty.conditional.at[0, jnp.asarray((0, 2)), 2, 1].set(True)
    return records.make_play_routes(
        empty.identities.at[...].set(jnp.asarray((2, 7, 12, 17, 22), jnp.int8)), alive,
        masks, roles, candidates, conditional)


def _seed_one_with_retained_three_relationship():
    """Supply legacy original relationships after the genuine rejected clue.

    Returns:
        Real physical boundary with explicitly declared old clue-bank inputs.
    """
    # The action above remains a violation. These separate consumer tests begin
    # from an original bank premise and ask only what later genuine events teach.
    runtime = _seed_one_rejected_three_clue()
    bank = runtime.state.clues
    group = int(bank.count[0]) - 1
    assert 23 in bank.touched_card_ids[0, group].tolist()
    assert bank.focus_card_ids[0, :, group].tolist() == [23] * 5
    routes = _retained_rank_three_routes()
    # The declared original clue also promised a useful focus. Keep that typed
    # touch premise tied to original23, independently of later derived notes.
    bank = bank.replace(
        accepted=bank.accepted.at[0, :, group].set(True),
        interpreted=bank.interpreted.at[0, :, group].set(True),
        unresolved_focus_masks=bank.unresolved_focus_masks.at[0, :, group].set(0),
        focus_card_ids=bank.focus_card_ids.at[0, :, group].set(23),
        touch_masks=bank.touch_masks.at[0, :, group, 3].set(routes.masks[0]),
        touch_strength=bank.touch_strength.at[0, :, group, 3].set(jnp.uint8(2)),
        touch_dependencies=bank.touch_dependencies.at[0, :, group, 3, 0].set(
            jnp.uint32(1 << 23)),
        play_routes=jax.tree.map(lambda table, value: table.at[:, :, group].set(value),
                                 bank.play_routes, routes))
    state = runtime.state.replace(clues=bank)
    authority = jax.tree.map(lambda value: value[None], runtime.authority)
    prepared = _prepare_five(state, authority)
    assert prepared.unresolved.tolist() == [False]
    runtime.state = state.replace(ready=prepared.ready, unresolved=prepared.unresolved)
    return runtime


def _original_card(snapshot, card_id):
    """Locate one original card in an already computed canonical snapshot.

    Args:
        snapshot: Canonical report at the actual current boundary.
        card_id: Stable original ID, independent of later hand compaction.

    Returns:
        The original card's existing report row.
    """
    # Successful plays and replacement draws move slots, not original IDs.
    return next(card for hand in snapshot["hands"] for card in hand["cards"]
                if card["card_id"] == card_id)


def _seed_one_with_red_focus():
    """Exchange Bob's later Three with an undealt R3 before initializing play.

    Returns:
        A genuine Scenario preserving seed one's full deck copies and roster.
    """
    # Original23 is the fourth replacement draw. Exchange only physical cards
    # before any clue exists, so every learned fact comes from the real history.
    source = runtime_for(5)
    source.reset(1)
    pairs = extract_deck_order(source.authority, num_players=5, hand_size=4)
    deck = [5 * color + rank for color, rank in pairs]
    replacement = deck.index(2, 24)
    deck[23], deck[replacement] = deck[replacement], deck[23]
    hands = {seat: tuple(deck[4 * seat:4 * (seat + 1)]) for seat in range(5)}
    roster = tuple(map(int, source.authority.seat_order.tolist()))
    return Scenario(5, hands, draws=tuple(deck[20:]), roster_by_seat=roster)


@pytest.mark.jax
def test_rejected_seed_one_three_cannot_leave_a_late_green_response():
    """Keep the actual illegal clue from creating Emily's later blind G2 duty."""
    # Both before and after the actual G1 play, the rejected Three has no
    # admissible response window containing Emily's original21 as a blind G2.
    runtime = _seed_one_rejected_three_clue()
    group = int(runtime.state.clues.count[0]) - 1
    for action in (None, 6):
        if action is not None:
            runtime.advance(action)
            assert_runtime_complete(runtime)
        routes = runtime.state.clues.play_routes
        green = routes.alive[0, :, group, :, None]
        green &= routes.stage_identity_masks[0, :, group] == 1 << 11
        green &= routes.stage_roles[0, :, group] == 3
        assert not bool((green[..., None] & (
            routes.candidate_ids[0, :, group] == 21)).any())
        assert "G2" not in _original_card(runtime.snapshot(), 21)["ready"]["finesse"]


@pytest.mark.jax
def test_retained_receiver_waits_for_the_second_original_green_response():
    """Consume an explicitly retained G3 chain through its two original ranks."""
    # Emily spends her first opportunity on G1. It cannot also consume the
    # later G2 response, and Bob still has his independent R3 interpretation.
    runtime = _seed_one_with_retained_three_relationship()
    advance_following(runtime, (6,))
    after_one = runtime.snapshot()
    assert after_one["observer_seat"] == 0
    # Alice's current report is a different scope; Bob's own returned records
    # preserve his concealed focus's alternatives until his actual next turn.
    assert int(runtime.state.ready.role_masks[0, 1, 1, 3, 0]) == (1 << 2) | (1 << 12)
    assert original_stage(runtime.state, 1, 23, 2, 1) == {
        "role": 3, "candidates": (22,), "done": False, "fulfilled_by": -1,
    }
    assert original_stage(runtime.state, 1, 23, 12, 10) == {
        "role": 1, "candidates": (18,), "done": True, "fulfilled_by": 18,
    }
    assert original_stage(runtime.state, 1, 23, 12, 11) == {
        "role": 3, "candidates": (21,), "done": False, "fulfilled_by": -1,
    }

    # Alice's applicable ordinary clue declines R2. Bob now knows the Green
    # reading and keeps waiting while the other players take their real turns.
    advance_following(runtime, (41,))
    waiting = runtime.snapshot()
    assert waiting["observer_seat"] == 1
    assert _original_card(waiting, 23)["meanings"]["play"] == ["G3"]
    assert _original_card(waiting, 23)["ready"]["play"] == []
    for action in (5, 6, 19):
        runtime.advance(action)
        assert_runtime_complete(runtime)
    responding = runtime.snapshot()
    assert responding["observer_seat"] == 4
    assert _original_card(responding, 21)["ready"]["finesse"] == ["G2"]
    assert _original_card(responding, 23)["ready"]["play"] == []

    # Emily's second actual response discharges original21, finally releasing
    # Bob's same original23. No replacement draw supplies either old stage.
    advance_following(runtime, (6,))
    after_two = runtime.snapshot()
    assert _original_card(after_two, 23)["ready"]["play"] == ["G3"]
    assert original_stage(runtime.state, 1, 23, 12, 11) == {
        "role": 3, "candidates": (21,), "done": True, "fulfilled_by": 21,
    }


@pytest.mark.jax
def test_original_red_response_identifies_the_receivers_actual_red_three():
    """Let Alice's trusted original R2 response establish Bob's real R3."""
    # The same public prefix reaches the same clue, with a physical R3
    # in Bob's drawn focus. No active authority or learned knowledge is edited.
    game = _seed_one_with_red_focus()
    for action in (28, 4, 21, 45, 7, 6, 5, 33, 40, 6):
        update = game.advance(action)
        assert update.capacity_overflow.tolist() == [False]
        assert update.unresolved.tolist() == [False]
        if action == 40:
            assert update.follows.tolist() == [True]
            assert update.violations.tolist() == [False]
    catalogue = catalogue_for(5)
    before = inspect_boundary(game.state, game.authority, catalogue, 10)
    assert before["observer_seat"] == 0
    assert _original_card(before, 23)["physical_identity"] == "R3"
    assert before["actions"][7]["follows"] is True
    assert before["actions"][7]["violations"] is False

    # Alice answers with the originally prescribed card. Bob's actual next
    # boundary then confirms the Red interpretation and its play permission.
    answered = game.advance(7)
    assert answered.follows.tolist() == [True]
    assert answered.violations.tolist() == [False]
    assert answered.capacity_overflow.tolist() == [False]
    assert answered.unresolved.tolist() == [False]
    assert original_stage(game.state, 1, 23, 2, 1) == {
        "role": 3, "candidates": (22,), "done": True, "fulfilled_by": 22,
    }
    after = inspect_boundary(game.state, game.authority, catalogue, 11)
    assert after["observer_seat"] == 1
    assert _original_card(after, 23)["meanings"]["play"] == ["R3"]
    assert _original_card(after, 23)["ready"]["play"] == ["R3"]
    assert after["actions"][7]["follows"] is True
    assert after["actions"][7]["violations"] is False


@pytest.mark.jax
def test_retained_delayed_supplier_preserves_original_ambiguous_attribution():
    """Keep supplier certainty separate from choosing an original explanation."""
    # Emily's original G1 answer establishes her later G2, although the clue
    # originally allowed hidden alternatives. Alice's next clue gives Donald
    # the independent G4/W4 reading present in the approved game.
    runtime = _seed_one_with_retained_three_relationship()
    advance_following(runtime, (6, 41))
    for action in (5, 6, 19):
        runtime.advance(action)
        assert_runtime_complete(runtime)
    assert _original_card(runtime.snapshot(), 21)["ready"]["finesse"] == ["G2"]

    # G2 answers both Bob's G3 connection and Donald's ordinary G4 prerequisite.
    # Knowing its supplier does not make one original group uniquely explain
    # the play. Alice's existing baseline reading already retains G4/W4 here.
    advance_following(runtime, (6,))
    alice = runtime.snapshot()
    assert alice["observer_seat"] == 0
    original = _original_card(alice, 13)
    assert original["meanings"]["play"] == ["G4", "W4"]
    assert original["ready"]["play"] == ["W4"]

    # Cathy's declared original window is conditional too. Preserve that same
    # attribution rule after its membership narrows, instead of promoting the
    # supplier certificate into permission to erase another clue's W4 reading.
    for action in (19, 7):
        runtime.advance(action)
        assert_runtime_complete(runtime)
    after = runtime.snapshot()
    assert after["observer_seat"] == 2
    focus = _original_card(after, 13)
    assert focus["meanings"]["good_touch"] == ["G4", "W4"]
    assert focus["meanings"]["play"] == ["G4", "W4"]
    assert focus["ready"]["play"] == ["W4"]
    assert focus["note_identities"] == ["G4", "W4"]


@pytest.mark.jax
def test_postponed_retained_green_one_keeps_the_original_delayed_response():
    """Keep the G2 opportunity pending while Emily postpones her known G1."""
    # A real Yellow clue to Bob uses Emily's turn without playing either Green
    # original. Other players then take their genuine intervening moves.
    runtime = _seed_one_with_retained_three_relationship()
    for action in (14, 42):
        clue = runtime.snapshot()["actions"][action]
        assert clue["follows"] is True, clue
        advance_following(runtime, (action,))
    for action in (5, 6, 19):
        runtime.advance(action)
        assert_runtime_complete(runtime)
    waiting = runtime.snapshot()
    assert waiting["observer_seat"] == 4
    assert _original_card(waiting, 21)["ready"]["finesse"] == []
    assert int(runtime.state.ready.role_masks[0, 1, 1, 2, 0]) == 1 << 12
    assert original_stage(runtime.state, 1, 23, 12, 10) == {
        "role": 1, "candidates": (18,), "done": False, "fulfilled_by": -1,
    }
    assert original_stage(runtime.state, 1, 23, 12, 11) == {
        "role": 3, "candidates": (21,), "done": False, "fulfilled_by": -1,
    }

    # Playing the postponed G1 answers only its own recorded stage. The next
    # original G2 stays available for Emily's later opportunity.
    advance_following(runtime, (6,))
    assert original_stage(runtime.state, 1, 23, 12, 10) == {
        "role": 1, "candidates": (18,), "done": True, "fulfilled_by": 18,
    }
    assert original_stage(runtime.state, 1, 23, 12, 11) == {
        "role": 3, "candidates": (21,), "done": False, "fulfilled_by": -1,
    }
    after = runtime.snapshot()
    assert _original_card(after, 23)["ready"]["play"] == []


@pytest.mark.jax
def test_missed_retained_green_two_restores_literal_fallback_and_keeps_old_save():
    """Keep Bob's refusal inference separate from Emily's ordinary clue verdict."""
    # Alice's independent Five Save declines R2 without adding another Green
    # connection. Bob therefore waits on only the original G1-to-G2 route.
    runtime = _seed_one_with_retained_three_relationship()
    advance_following(runtime, (6, 42))
    before = runtime.snapshot()
    assert before["observer_seat"] == 1
    assert _original_card(before, 23)["meanings"]["play"] == ["G3"]
    saved = _original_card(before, 12)["meanings"]["five_save"]
    assert saved
    for action in (5, 6, 19):
        runtime.advance(action)
        assert_runtime_complete(runtime)

    # Emily has a ready G2 response. Repeating Five still receives its ordinary
    # clue verdict, while Bob can independently interpret the missed response.
    ready = runtime.snapshot()
    literals = int(runtime.state.literal_masks[0, 23])
    assert ready["observer_seat"] == 4
    assert _original_card(ready, 21)["ready"]["finesse"] == ["G2"]
    missed = ready["actions"][47]
    assert missed["legal"] is True
    assert missed["follows"] is False
    assert missed["violations"] is True
    assert missed["rules"]["finesse_response"]["violations"] is False
    assert runtime.advance(47) == {"follows": False, "violations": True}
    assert_runtime_complete(runtime)
    assert int(runtime.state.literal_masks[0, 23]) == literals

    # One actual Alice discard returns the canonical report to Bob's own view.
    # His original Three keeps the real literal clue and ordinary uncertainty,
    # while Donald's earlier Save remains independently established.
    runtime.advance(0)
    assert_runtime_complete(runtime)
    after = runtime.snapshot()
    assert after["observer_seat"] == 1
    focus = _original_card(after, 23)
    assert focus["meanings"]["play"] == []
    assert focus["ready"]["play"] == []
    # Donald's intervening Yellow clue supplies a real negative literal too.
    assert focus["literal_candidates"] == ["R3", "G3", "W3", "B3"]
    assert {"R3", "G3"}.issubset(focus["meanings"]["good_touch"])
    assert _original_card(after, 12)["meanings"]["five_save"] == saved
