"""Withdraw a missed delayed interpretation without excusing the actual action."""

from functools import partial

import jax
import pytest

from rl.conventions.h_group import knowledge, records
from rl.conventions.h_group.game_topology import Topology
from rl.conventions.h_group.hsm_types import CardNoteKind
from tests.src.rl.conventions.h_group import retained_blue_test_support
from tests.src.rl.hsm_profiler.profiler_generation_test_support import (
    catalogue_for,
    inspect_boundary,
    original_stage,
    runtime_for,
)


_prepare_five = jax.jit(partial(knowledge.prepare_ready, topology=Topology.standard(5)))


@pytest.mark.jax
def test_required_delayed_finesse_is_withdrawn_after_its_available_response_is_missed():
    """Keep Bob's refusal a violation while releasing his original delayed B3."""
    # A declared legacy record and Bob's real B2 reply establish his later B3.
    # This tests its consumer; today's builder does not admit that same-owner wait.
    game = retained_blue_test_support.established_blue_three(extra_draws=(6, 10, 22))
    for action in (37, 0, 28, 0):
        selected = game.advance(action)
        assert selected.capacity_overflow.tolist() == selected.unresolved.tolist() == [False]

    before = game.inspect_cards()
    assert int(game.authority.cur_player_idx[0].argmax()) == 1
    assert game.state.hand_card_ids[0, 1, 2].item() == 21
    assert before.ready_masks[0, 1, 2].tolist() == [0, 0, 1 << 22]
    assert before.prioritized_finesse_card_id.tolist() == [21]
    snapshot = inspect_boundary(game.state, game.authority, catalogue_for(5), 16)
    assert snapshot["hands"][4]["cards"][1]["meanings"]["play"] == ["B4"]
    assert snapshot["hands"][4]["cards"][0]["meanings"]["five_save"] == ["G5", "W5"]

    # Bob instead repeats Rank5 to Emily. Its frozen verdict must still report
    # the required response he missed, even though that old interpretation ends.
    preview = game.evaluate((42,))
    assert preview.follows.tolist() == [[False]]
    assert preview.violations.tolist() == [[True]]
    selected = game.advance(42)
    for name in ("follows", "violations", "capacity_overflow", "unresolved"):
        assert getattr(selected, name).tolist() == getattr(preview, name)[:, 0].tolist()

    after = game.inspect_cards()
    assert game.state.hand_card_ids[0, 1, 2].item() == 21
    assert int(after.ready_masks[0, 1, 2, 2]) == 0
    assert int(after.card_note_masks[0, 1, 2, CardNoteKind.FINESSE]) == 0
    assert int(game.state.literal_masks[0, 21]) == (1 << 25) - 1

    # The canonical focus report loses its connected Play, while its earlier
    # literal B4 and the separate Five Save remain independently understood.
    snapshot = inspect_boundary(game.state, game.authority, catalogue_for(5), 17)
    focus = snapshot["hands"][4]["cards"][1]
    assert focus["card_id"] == 19
    assert focus["grounded"] == focus["literal_candidates"] == ["B4"]
    assert focus["meanings"]["play"] == []
    assert focus["ready"]["play"] == []
    assert snapshot["hands"][4]["cards"][0]["meanings"]["five_save"] == ["G5", "W5"]


@pytest.mark.jax
def test_delayed_white_refusal_preserves_the_original_lower_conditional_window():
    """Withdraw W3 without consuming its independent lower W2 response window."""
    # Bob's real White clue retains Cathy's W2/W3 alternatives. Cathy answers
    # the ordinary W1 prerequisite before Alice reaches her blind W2 opportunity.
    runtime = runtime_for(5)
    runtime.reset(14)
    for action in (20, 28, 5, 4, 9, 6, 11, 6, 9, 7):
        runtime.advance(action)
        assert runtime.state.capacity_overflow.tolist() == [False]
        assert runtime.state.unresolved.tolist() == [False]

    before = runtime.snapshot()
    assert before["observer_seat"] == 0
    assert before["hands"][0]["cards"][3]["ready"]["finesse"] == ["W2"]
    focus = before["hands"][2]["cards"][1]["card_id"]
    group = runtime.state.clues.focus_card_ids[0, 0].tolist().index(focus)
    routes = runtime.state.clues.play_routes
    lower = routes.identities[0, 0, group].tolist().index(16)
    higher = routes.identities[0, 0, group].tolist().index(17)
    stage = routes.stage_identity_masks[0, 0, group, lower].tolist().index(1 << 16)
    cursor = int(routes.cursor[0, 0, group, lower, stage])
    assert bool(routes.alive[0, 0, group, lower])
    assert bool(routes.conditional[0, 0, group, lower, stage])

    # Any legal clue to Emily misses this duty without touching Cathy's focus.
    # Legality selects the action; its convention verdict remains a violation.
    action = next(row for row in before["actions"] if row["legal"]
                  and row["action_id"] >= 8 and row["focus"]
                  and row["focus"][0]["seat"] == 4)
    assert action["follows"] is False and action["violations"] is True
    assert runtime.advance(action["action_id"]) == {"follows": False, "violations": True}

    after = runtime.state.clues.play_routes
    assert not bool(after.alive[0, 0, group, higher])
    assert bool(after.alive[0, 0, group, lower])
    assert int(after.cursor[0, 0, group, lower, stage]) == cursor
    assert not bool(after.done[0, 0, group, lower, stage])
    assert after.candidate_ids[0, 0, group, lower].tolist() == routes.candidate_ids[
        0, 0, group, lower].tolist()
    snapshot = runtime.snapshot()
    assert snapshot["hands"][2]["cards"][1]["literal_candidates"] == before[
        "hands"][2]["cards"][1]["literal_candidates"]


def _blue_response_with_independent_red_finesse():
    """Add a declared original Red connection beside the retained delayed Blue.

    Returns:
        Actual Bob boundary with both duties derived by production preparation.
    """
    # The declared Blue relationship is consumed by the real original B2 play.
    # Intervening turns retain Bob's newer R1original23 beside that card.
    game = retained_blue_test_support.established_blue_three(
        cathy_identity=1, extra_draws=(6, 10, 22))
    for action in (37, 0, 28, 0):
        selected = game.advance(action)
        assert selected.capacity_overflow.tolist() == selected.unresolved.tolist() == [False]
    assert int(game.state.hand_card_ids[0, 2, 3]) == 11
    assert int(game.authority.player_hands[0, 2, 3].argmax()) == 1

    # The fixture supplies an independent original R1-to-R2 relationship.
    # It does not claim that a new clue can admit another finesse while owed;
    # its symbolic stage role is an input. Production derives the displayed
    # roles, permissions and readiness from the complete original bank.
    state = game.state
    bank = state.clues
    group = int(bank.count[0])
    empty = records.empty_play_routes((1, 5))
    red = records.make_play_routes(
        empty.identities.at[..., 0].set(1), empty.alive.at[..., 0].set(True),
        empty.stage_identity_masks.at[..., 0, 0].set(1),
        empty.stage_roles.at[..., 0, 0].set(3),
        empty.candidate_ids.at[..., 0, 0, 0].set(23), empty.conditional)
    routes = jax.tree.map(lambda table, value: table.at[:, :, group].set(value),
                          bank.play_routes, red)
    bank = bank.replace(count=bank.count.at[0].set(group + 1),
        giver=bank.giver.at[0, group].set(0), target=bank.target.at[0, group].set(2),
        kind=bank.kind.at[0, group].set(0), value=bank.value.at[0, group].set(0),
        touched_card_ids=bank.touched_card_ids.at[0, group, 0].set(11),
        focus_card_ids=bank.focus_card_ids.at[0, :, group].set(11),
        accepted=bank.accepted.at[0, :, group].set(True), play_routes=routes)
    state = state.replace(clues=bank)
    prepared = _prepare_five(state, game.authority)
    assert prepared.unresolved.tolist() == [False]
    game.state = state.replace(ready=prepared.ready, unresolved=prepared.unresolved)
    return game


@pytest.mark.jax
def test_higher_priority_finesse_defers_the_completed_prerequisite_blue_response():
    """Answer Bob's newer R1 while preserving his required original delayed B3."""
    # Both duties are ready on Bob's actual turn. The original B2 was already
    # answered, so this exercises the new delayed-refusal rule's priority gate.
    game = _blue_response_with_independent_red_finesse()
    assert int(game.authority.cur_player_idx[0].argmax()) == 1
    assert game.state.hand_card_ids[0, 1, 2:].tolist() == [21, 23]
    assert int(game.authority.player_hands[0, 1, 3].argmax()) == 0
    before = game.inspect_cards()
    assert before.ready_masks[0, 1, 2:, 2].tolist() == [1 << 22, 1]
    assert before.prioritized_finesse_card_id.tolist() == [23]
    assert original_stage(game.state, 1, 19, 23, 21) == {
        "role": 1, "candidates": (4,), "done": True, "fulfilled_by": 4,
    }

    # Canonical preview and selected execution choose R1 before B3. This real
    # successful response must defer Blue, rather than treating it as refusal.
    snapshot = inspect_boundary(game.state, game.authority, catalogue_for(5), 16)
    assert snapshot["actions"][6]["follows"] is False
    assert snapshot["actions"][7]["follows"] is True
    preview = game.evaluate((6, 7))
    assert preview.follows.tolist() == [[False, True]]
    assert preview.violations.tolist() == [[True, False]]
    selected = game.advance(7)
    for name in ("follows", "violations", "capacity_overflow", "unresolved"):
        assert getattr(selected, name).tolist() == getattr(preview, name)[:, 1].tolist()
    assert selected.capacity_overflow.tolist() == selected.unresolved.tolist() == [False]
    assert int(game.state.revealed_identities[0, 23]) == 0

    # The same original B3 stays held and required; Emily's independent B4
    # interpretation still waits for that response after Red has completed.
    after = inspect_boundary(game.state, game.authority, catalogue_for(5), 17)
    assert after["hands"][1]["cards"][2]["card_id"] == 21
    assert after["hands"][1]["cards"][2]["ready"]["finesse"] == ["B3"]
    assert after["hands"][4]["cards"][1]["card_id"] == 19
    assert after["hands"][4]["cards"][1]["meanings"]["play"] == ["B4"]
    assert after["hands"][4]["cards"][1]["ready"]["play"] == []
