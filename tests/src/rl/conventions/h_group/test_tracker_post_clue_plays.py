# Copyright (c) 2026 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Recognize ordinary dependencies established by the actual incoming clue."""

import copy

import pytest

from tests.src.rl.hsm_profiler.profiler_generation_test_support import (
    assert_runtime_complete,
    runtime_for,
)


SEED_EIGHT_PREFIX = (
    12, 4, 38, 24, 37, 7, 13, 4, 29, 13, 4, 30, 4, 5, 1, 42,
    5, 5, 1, 2, 40, 2, 25, 10, 4, 0, 7, 42, 2, 2, 33, 12,
    6, 2, 4, 11, 5, 2, 8, 21, 1, 5, 32, 3,
)

# Each row states the action and its immediate Play, delayed Play and Save
# identities. Emily's negative Four reveals G2; clues to other hands do not.
EXPECTED_CLUES = {
    30: ((46, ("R4",), ("G4",), ("B4",)),),
    31: ((41, ("R4",), ("G4",), ("B4",)),),
    35: ((46, ("R4",), ("G4",), ("B4",)),),
    37: ((36, ("R4",), ("G4", "W4"), ("B4",)),
         (41, (), ("W4",), ("G4",))),
    38: ((31, ("R4",), ("G4",), ("B4",)),
         (36, (), ("W4",), ("G4",)),
         (46, (), ("W4",), ("G4",))),
    44: ((25, (), ("G4",), ()),
         (46, (), ("G4", "B4"), ("G4", "B4",))),
}


def _assert_ordinary_clue(snapshot, expected):
    """Check the complete named meanings of one prospective ordinary clue.

    Args:
        snapshot: Canonical facts from the real current decision boundary.
        expected: Action ID and its immediate, delayed and Critical Save identities.
    """
    # Expected words come from the reviewed convention cases, never from a
    # second inference calculation or the old approved snapshot's answers.
    action, immediate, delayed, saved = expected
    clue = snapshot["actions"][action]
    meanings = dict(zip(
        ("immediate_play", "delayed_play", "critical_save"),
        (immediate, delayed, saved), strict=True))
    assert clue["meaning_identities"] == {
        name: list(identities) for name, identities in meanings.items() if identities
    }, (snapshot["boundary"], action)
    assert clue["legal"] is True
    assert clue["follows"] is True
    assert clue["violations"] is False
    assert clue["direct_route"] is True
    assert clue["prompt_route"] is False
    assert clue["finesse_route"] is False


@pytest.fixture(scope="module")
def seed_eight_boundaries():
    """Keep genuine returned boundaries for independent clue branches.

    Returns:
        Runtime holders at the six reviewed boundaries of one public history.
    """
    # Arrays and compiled operations are immutable. Copies share those values,
    # while each later real action replaces only its holder's returned state.
    runtime = runtime_for(5)
    runtime.reset(8)
    runtime.warmup()
    boundaries = {}
    for boundary in range(len(SEED_EIGHT_PREFIX) + 1):
        assert_runtime_complete(runtime)
        if boundary in EXPECTED_CLUES:
            boundaries[boundary] = copy.copy(runtime)

        # Setup actions establish public history without assuming every filler
        # follows conventions. No inferred fact is installed in the tracker.
        if boundary < len(SEED_EIGHT_PREFIX):
            runtime.advance(SEED_EIGHT_PREFIX[boundary])
    return boundaries


@pytest.mark.jax
def test_seed_eight_post_clue_knowledge_restores_only_ordinary_dependencies(
        seed_eight_boundaries):
    """Restore Emily and Donald's delayed Plays without changing Save controls.

    Args:
        seed_eight_boundaries: Real returned states from the shared public replay.
    """
    # Every prospective clue goes through the canonical live-play snapshot.
    for boundary, runtime in seed_eight_boundaries.items():
        snapshot = runtime.snapshot()
        assert snapshot["boundary"] == boundary
        for expected in EXPECTED_CLUES[boundary]:
            _assert_ordinary_clue(snapshot, expected)


def _original_card(snapshot, original):
    """Find a retained original through the canonical current-hand records.

    Args:
        snapshot: Canonical facts for the naturally acting observer.
        original: Stable original card ID whose slot may have moved.

    Returns:
        That original card's current canonical record.
    """
    # Slot changes after departure cannot transfer meanings to a replacement.
    matches = [card for hand in snapshot["hands"] for card in hand["cards"]
               if card["card_id"] == original]
    assert len(matches) == 1
    return matches[0]


@pytest.mark.jax
def test_saved_two_does_not_identify_an_independently_playable_hidden_one():
    """Keep a saved Two from assigning a colour to an already playable One."""
    # Alice's One clue protects Emily's two Ones. Bob then clues Cathy's Two;
    # Emily can play either One without knowing which would supply that Two.
    runtime = runtime_for(5)
    runtime.reset(3)
    _advance_complete(runtime, (43, 29, 12, 5))
    snapshot = runtime.snapshot()
    assert snapshot["observer_seat"] == 4
    supplier = _original_card(snapshot, 17)
    assert supplier["physical_identity"] == "R1"
    assert supplier["meanings"]["play"] == []
    assert supplier["ready"]["play"] == []


@pytest.mark.jax
def test_saved_identity_survives_a_disproved_ordinary_connector():
    """Keep independent protection after a hypothetical supplier reveals R1."""
    # Donald's Two can save Emily's W2 or connect it to her possible W1. The
    # real supplier subsequently plays R1, disproving only that connection.
    runtime = runtime_for(5)
    runtime.reset(3)
    _advance_complete(runtime, (43, 29, 12, 5, 4, 47, 0, 2))
    clue = runtime.snapshot()["actions"][29]
    assert clue["follows"] is True
    assert "W2" in clue["meaning_identities"]["delayed_play"]
    assert clue["meaning_identities"]["two_save"] == ["R2", "W2"]
    assert runtime.advance(29) == {"follows": True, "violations": False}
    _advance_complete(runtime, (4,))
    saved = _original_card(runtime.snapshot(), 19)
    assert saved["physical_identity"] == "W2"
    assert "W2" in saved["meanings"]["good_touch"]
    assert "W2" in saved["grounded"]

    # Carry the resulting knowledge through later accepted events. Keeping W2
    # must not reinstate the unsafe White/4 Prompt through Bob's newer B3.
    _advance_complete(runtime, (0, 0, 2, 17, 21, 13, 7, 7))
    assert runtime.snapshot()["actions"][40]["follows"] is True
    _advance_complete(runtime, (40, 5, 8, 13))
    snapshot = runtime.snapshot()
    assert snapshot["boundary"] == 22
    for action in (16, 36):
        assert snapshot["actions"][action]["violations"] is True


def _select_previewed_clue(runtime, action):
    """Branch a real boundary and compare selected feedback with its catalogue.

    Args:
        runtime: Genuine returned state before the new clue.
        action: Physically legal clue from the current player's catalogue.

    Returns:
        Independent runtime holder after the actual selected clue.
    """
    # Both paths consume identical original facts. Only the selected path
    # advances the public event and learns its positive and negative literals.
    branch = copy.copy(runtime)
    clue = branch.snapshot()["actions"][action]
    assert branch.advance(action) == {
        "follows": clue["follows"], "violations": clue["violations"],
    }
    assert_runtime_complete(branch)
    return branch


def _assert_ordinary_green_four(snapshot, original, *, ready, saved=False):
    """Keep an ordinary G4 dependency separate from its possible Save reading.

    Args:
        snapshot: Canonical current facts from the real selected history.
        original: Original focused Four, even after its hand slot changes.
        ready: Whether the actual Green prerequisites have now departed in play.
        saved: Whether this observer retained the original Save interpretation.
    """
    # Conditional identity is allowed; its readiness must follow the public
    # board rather than the mere existence of a connecting interpretation.
    focus = _original_card(snapshot, original)
    assert "G4" in focus["meanings"]["play"]
    assert ("G4" in focus["meanings"]["critical_save"]) is saved
    assert focus["meanings"]["prompt"] == []
    assert focus["meanings"]["finesse"] == []
    assert ("G4" in focus["ready"]["play"]) is ready


@pytest.mark.jax
def test_selected_emily_four_reveals_the_older_two_without_prompting(
        seed_eight_boundaries):
    """Retain the direct delayed Four after its negative clue identifies G2.

    Args:
        seed_eight_boundaries: Real returned states from the shared public replay.
    """
    # Alice's Four leaves original26 untouched, ruling out its G4 alternative.
    # The focused original32 still has other identities and cannot yet play G4.
    branch = _select_previewed_clue(seed_eight_boundaries[30], 46)
    snapshot = branch.snapshot()
    _assert_ordinary_green_four(snapshot, 32, ready=False)
    focus = _original_card(snapshot, 32)
    assert "B4" in focus["meanings"]["critical_save"]
    assert _original_card(snapshot, 26)["meanings"]["good_touch"] == ["G2"]
    for original in (26, 15):
        supplier = _original_card(snapshot, original)
        assert supplier["meanings"]["prompt"] == []
        assert supplier["meanings"]["finesse"] == []


def _advance_complete(runtime, actions):
    """Apply real fillers without assuming their convention verdicts.

    Args:
        runtime: Independent holder of the actual branched public history.
        actions: Physically legal moves for the naturally acting players.
    """
    # Discards return tokens and rotate the actor without adding a new clue
    # that could independently teach the focused Four or its prerequisites.
    for action in actions:
        runtime.advance(action)
        assert_runtime_complete(runtime)


@pytest.mark.jax
@pytest.mark.parametrize("action", (25, 46), ids=("green", "four"))
def test_donalds_delayed_four_becomes_ready_after_original_suppliers_play(
        seed_eight_boundaries, action):
    """Keep conditional dependencies ordinary through real supplier departures.

    Args:
        seed_eight_boundaries: Real returned states from the shared public replay.
        action: Emily's Green clue or rank-Four clue to Donald.
    """
    # Both clues establish the same ordinary G4 dependency. The Four leaves
    # the older Three's colour conditional instead of identifying it as Green.
    branch = _select_previewed_clue(seed_eight_boundaries[44], action)
    _assert_ordinary_green_four(branch.snapshot(), 44, ready=False)
    _advance_complete(branch, (0, 0, 0, 0))
    before_two = branch.snapshot()
    assert before_two["observer_seat"] == 4
    assert before_two["hands"][4]["cards"][0]["card_id"] == 26
    assert before_two["actions"][4]["follows"] is True
    _advance_complete(branch, (4,))
    after_two = branch.snapshot()
    assert after_two["board"]["fireworks"]["G"] == 2
    _assert_ordinary_green_four(after_two, 44, ready=False)

    # Donald discarded only his older B5, so original15 is now his slot zero.
    # Playing that original completes the retained prefix without a new clue.
    _advance_complete(branch, (0, 0, 0))
    before_three = branch.snapshot()
    assert before_three["observer_seat"] == 3
    assert before_three["hands"][3]["cards"][0]["card_id"] == 15
    assert before_three["actions"][4]["follows"] is True
    if action == 46:
        # Donald's own scope still retains the Save, even though the Three
        # can play ordinarily. Another observer's certificate cannot erase it.
        focus = _original_card(before_three, 44)
        assert focus["meanings"]["critical_save"] == ["G4"]
        assert focus["ready"]["play"] == []
    _advance_complete(branch, (4,))
    after_three = branch.snapshot()
    assert after_three["board"]["fireworks"]["G"] == 3
    _assert_ordinary_green_four(after_three, 44, ready=True, saved=action == 46)
    current_ids = {card["card_id"] for hand in after_three["hands"]
                   for card in hand["cards"]}
    assert 26 not in current_ids
    assert 15 not in current_ids
