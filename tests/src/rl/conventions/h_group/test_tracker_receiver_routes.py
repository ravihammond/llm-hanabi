"""Preserve possible receiver readings without inventing response evidence."""

import pytest

from hanabi_live.profiler_notes import format_card_note
from tests.src.rl.conventions.h_group.test_tracker_owner_beliefs import (
    PREFIX,
    _card,
)
from tests.src.rl.hsm_profiler.profiler_generation_test_support import (
    assert_runtime_complete,
    runtime_for,
)
from tests.src.rl.conventions.h_group.test_tracker_seed_five_recovery import (
    _assert_adapters,
)


def _before_bobs_response():
    """Replay the actual clue and waiting turn before Bob answers.

    Returns:
        The real seed-three runtime at boundary 46.
    """
    # Only the public history establishes the uncertain receiver reading.
    runtime = runtime_for(5)
    runtime.reset(3)
    for action in PREFIX[:46]:
        runtime.advance(action)
    assert_runtime_complete(runtime)
    return runtime


def _green_route_coordinates(runtime):
    """Locate the original hypothetical G4 route in Bob's retained history.

    Args:
        runtime: Actual boundary after Emily's green clue to original Cathy44.

    Returns:
        Original group, alternative and prerequisite-stage indices.
    """
    # Read stable record coordinates without reconstructing their meanings.
    bank = runtime.state.clues
    group = bank.focus_card_ids[0, 1].tolist().index(44)
    lane = bank.play_routes.identities[0, 1, group].tolist().index(13)
    masks = bank.play_routes.stage_identity_masks[0, 1, group, lane].tolist()
    return group, lane, masks.index(1 << 12)


@pytest.mark.jax
def test_observer_keeps_higher_receiver_reading_without_a_prompt():
    """Keep Cathy's possible G4 reading separate from Bob's actual duties."""
    # Bob cannot see whether his clued three connects Cathy's green card. His
    # model must retain both receiver readings, even though Cathy sees his B3.
    runtime = _before_bobs_response()
    snapshot = runtime.snapshot()
    _assert_adapters(snapshot, runtime.inspect())
    focus = _card(snapshot, 2, 3)
    assert focus["meanings"]["play"] == ["G3", "G4"]
    assert focus["meanings"]["good_touch"] == ["G3", "G4"]
    assert focus["note_identities"] == ["G3", "G4"]
    assert format_card_note(focus) == "g3,g4"

    # Possible receiver interpretations neither identify Bob's hidden card nor
    # promise its usefulness. Cathy herself sees the actual connecting hands.
    ready = runtime.state.ready
    green_three = 1 << 12
    assert int(ready.support_masks[0, 1, 1, 0]) == green_three | (1 << 22)
    assert not int(ready.required_masks[0, 1, 1]) & green_three
    assert not bool(ready.useful_copy_guaranteed[0, 1, 1, 1])
    assert int(ready.role_masks[0, 1, 1, :, 1:].sum()) == 0
    assert int(ready.role_masks[0, 2, 2, 3, 0]) == green_three
    assert not int(ready.ready_masks[0, 1, 2, 3, 0]) & (1 << 13)
    assert snapshot["required_finesse_cards"] == []

    # Playing the independently known Y4 is not a refusal of an invented Prompt.
    assert runtime.advance(6) == {"follows": True, "violations": False}
    assert_runtime_complete(runtime)
    assert int(runtime.state.ready.role_masks[0, 1, 2, 3, 0]) == (
        green_three | (1 << 13))


@pytest.mark.jax
def test_public_external_copy_completes_an_unqualified_original_stage():
    """Record Cathy's public G3 even though Bob's hidden Prompt was unproved."""
    runtime = _before_bobs_response()
    group, lane, stage = _green_route_coordinates(runtime)
    routes = runtime.state.clues.play_routes
    original = routes.candidate_ids[0, 1, group, lane].tolist()
    assert 7 in original[stage]
    assert 44 not in original[stage]
    assert not bool(routes.evidence_allowed[0, 1, group, lane])

    # Bob's ordinary Y4 preserves the reading. Cathy then supplies the public
    # prerequisite from outside its candidate window by playing her actual G3.
    for action in (6, 7):
        assert runtime.advance(action) == {"follows": True, "violations": False}
        assert_runtime_complete(runtime)
    routes = runtime.state.clues.play_routes
    assert bool(routes.done[0, 1, group, lane, stage])
    assert int(routes.fulfilled_by[0, 1, group, lane, stage]) == 44
    assert routes.candidate_ids[0, 1, group, lane].tolist() == original
    assert not bool(routes.evidence_allowed[0, 1, group, lane])

    # The same reveal refutes G4 as the focus's identity. Its replacement is a
    # new original card and inherits none of the old focus or supplier meanings.
    assert int(runtime.state.revealed_identities[0, 44]) == 12
    assert not bool(routes.alive[0, 1, group, lane])
    assert bool(routes.retired[0, 1, group, lane])
    replacement = int(runtime.state.hand_card_ids[0, 2, 3])
    assert replacement != 44
    assert not bool(runtime.state.literal_positive[0, replacement])
    assert int(runtime.state.ready.role_masks[0, :, 2, 3].sum()) == 0


@pytest.mark.jax
@pytest.mark.parametrize("action", (0, 4), ids=("discard", "failed-play"))
def test_revealed_wrong_original_refutes_a_hypothesis_without_using_its_draw(action):
    """Keep a new draw outside the departed hypothetical G3 connector window.

    Args:
        action: Legal discard or premature play of Bob's actual B3.
    """
    runtime = _before_bobs_response()
    group, lane, stage = _green_route_coordinates(runtime)
    routes = runtime.state.clues.play_routes
    original = routes.candidate_ids[0, 1, group, lane].tolist()
    assert 7 in original[stage]
    assert not bool(routes.evidence_allowed[0, 1, group, lane])
    lives = int(runtime.authority.life_tokens.sum())

    # Both moves reveal B3, so Bob no longer needs the possible G3 connector.
    # The failed play costs a life; the discard remains a distinct public event.
    runtime.advance(action)
    assert_runtime_complete(runtime)
    assert int(runtime.state.revealed_identities[0, 7]) == 22
    assert int(runtime.authority.life_tokens.sum()) == lives - (action == 4)
    assert int(runtime.state.ready.role_masks[0, 1, 2, 3, 0]) == 1 << 12
    assert int(runtime.state.ready.good_touch_masks[0, 1, 2, 3]) == 1 << 12

    # Public progress may differ between discard and play, but neither changes
    # the original window or turns its hypothetical connector into evidence.
    routes = runtime.state.clues.play_routes
    assert routes.candidate_ids[0, 1, group, lane].tolist() == original
    assert not bool(routes.evidence_allowed[0, 1, group, lane])
    replacement = int(runtime.state.hand_card_ids[0, 1, 3])
    assert replacement != 7
    assert all(replacement not in window for window in original)
    assert not bool(runtime.state.literal_positive[0, replacement])
    assert int(runtime.state.ready.role_masks[0, :, 1, 3, 1:].sum()) == 0
