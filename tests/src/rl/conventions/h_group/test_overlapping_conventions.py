# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Keep overlapping clue promises consistent through the seed-two continuation."""

import dataclasses

import jax.numpy as jnp
import pytest

from rl.conventions.h_group import hsm_types
from rl.hsm_profiler import boundary_inspection
from rl.hsm_profiler.runtime import BoundaryRuntime
from tests.src.rl.conventions.h_group import semantic_test_fixtures
from tests.src.rl.hsm_profiler import profiler_test_support


PREFIX = (
    9, 4, 13, 14, 7, 26, 7, 37, 26, 5, 4, 26, 6, 9, 1, 5,
    6, 41, 0, 6, 44, 5, 8, 1, 6, 20, 0, 27, 4, 1,
)


def _replay_prefix(suffix=(), *, turn=30):
    """Replay the reported game through Alice's turn and an optional continuation.

    Args:
        suffix: Real actions following the first thirty supplied actions.
        turn: Number of original prefix actions to replay before the suffix.

    Returns:
        The production runtime at the requested unchanged decision boundary.
    """
    # Every assertion starts from the same public history and physical deal.
    config = dataclasses.replace(
        profiler_test_support.boundary_config(num_players=5), seed=2
    )
    runtime = BoundaryRuntime(config, measure=False)
    for action in PREFIX[:turn] + suffix:
        runtime.advance(action)
    return runtime


@pytest.mark.jax
def test_earlier_clues_preserve_legitimate_observer_uncertainty():
    """Keep Play/Save ambiguity and the identities hidden from each observer."""
    # Observe each original boundary before taking its supplied real action.
    runtime = _replay_prefix(turn=26)
    for boundary, action in zip(range(26, 30), (0, 27, 4, None)):
        snapshot = runtime.snapshot()
        assert snapshot["boundary"] == boundary
        assert snapshot["observer_seat"] == boundary % 5
        donald = snapshot["hands"][3]["cards"]
        focus_slot, side_slot = (0, 2) if boundary == 29 else (1, 3)
        focus = donald[focus_slot]["meanings"]
        assert focus["good_touch"] == ["G1", "G2"]
        assert focus["play"] == ["G1"]
        assert focus["critical_save"] == ["G2"]
        # The original response window delays the possible Play through Cathy.
        assert donald[focus_slot]["ready"]["play"] == (
            [] if boundary < 28 else ["G1"]
        )

        # Emily cannot see her own G3 or saved B5, so her model stays broader.
        side = donald[side_slot]["meanings"]["good_touch"]
        assert side == (["G1", "G2", "G3", "G5"] if boundary == 29
                        else ["G1", "G2", "G5"])
        if boundary >= 28:
            blue = snapshot["hands"][1]["cards"]
            assert blue[3]["meanings"]["play"] == ["B1", "B2"]
            assert blue[1]["meanings"]["good_touch"] == (
                ["B1", "B2", "B3", "B5"] if boundary == 29
                else ["B1", "B2", "B3"]
            )
        if action is not None:
            runtime.advance(action)


@pytest.mark.jax
def test_giver_retains_original_side_touch_exclusion():
    """Keep Alice's possible G4 from returning in Donald's useful green card."""
    # Follow the real game until Alice again models her earlier green clue.
    runtime = _replay_prefix()

    # The clue excludes G4 conventionally, while literal knowledge still allows it.
    snapshot = runtime.snapshot()
    assert snapshot["observer_seat"] == 0
    donald = snapshot["hands"][3]["cards"][2]
    assert donald["card_id"] == 32
    assert "G4" in donald["grounded"]
    assert donald["meanings"]["good_touch"] == ["G1", "G2", "G3", "G5"]


@pytest.mark.jax
@pytest.mark.parametrize("boundary, action", ((27, 10), (30, 20)))
def test_repeated_green_clue_does_not_invent_a_self_prompt(boundary, action):
    """Retain the earlier Play dependency without creating a new self-Prompt.

    Args:
        boundary: Cathy's or Alice's turn after the original green clue.
        action: That actor's repeated green clue to Donald.
    """
    # Either giver can identify Donald's newer green card as the playable G1.
    runtime = _replay_prefix(turn=boundary)
    snapshot = runtime.snapshot()
    clue = snapshot["actions"][action]
    meanings = clue["meaning_identities"]

    # Delayed G2 can wait for the earlier G1 meaning, but cannot force its play.
    assert meanings.get("immediate_play", []) == ["G1"]
    assert meanings.get("delayed_play", []) == ["G2"]
    assert clue["direct_route"] is True
    assert clue["prompt_route"] is False
    assert clue["finesse_route"] is False

    # The selected clue must agree with the catalogue's normalized direct Play.
    assert runtime.advance(action) == {"follows": True, "violations": False}

    # Storing the clue must preserve the ambiguity without a new Prompt note.
    focus_slot = 3 if boundary == 27 else 2
    donald = runtime.snapshot()["hands"][3]["cards"]
    assert donald[focus_slot]["meanings"]["play"] == ["G1", "G2"]
    assert all(card["meanings"]["prompt"] == [] for card in donald)


@pytest.mark.jax
def test_new_side_touch_identifies_bobs_older_blue_card_immediately():
    """Let Emily's useful B3 exclude Bob's duplicate before Bob plays his B1."""
    # Alice's three clue touches Emily's G3 focus and her useful blue side card.
    snapshot = _replay_prefix((45,)).snapshot()
    assert snapshot["observer_seat"] == 1
    bob = snapshot["hands"][1]["cards"]

    # Both independent promises constrain Bob at this same boundary.
    assert bob[3]["meanings"]["good_touch"] == ["B1"]
    assert "B3" in bob[1]["grounded"]
    assert bob[1]["meanings"]["good_touch"] == ["B2"]


@pytest.mark.jax
def test_ordered_prompt_identifies_donalds_green_cards():
    """Resolve Donald's prompt order without treating a possible Play as certain."""
    # Bob answers his established blue clue and Cathy discards before Donald acts.
    runtime = _replay_prefix((45, 7, 0))
    snapshot = runtime.snapshot()
    assert snapshot["observer_seat"] == 3
    donald = snapshot["hands"][3]["cards"]

    # The leftmost green supplies G1; the earlier saved green waits with G2.
    assert donald[2]["meanings"]["good_touch"] == ["G1"]
    assert donald[0]["meanings"]["good_touch"] == ["G2"]
    assert donald[2]["ready"]["prompt"] == ["G1"]
    assert donald[0]["ready"]["prompt"] == []
    assert donald[0]["ready"]["play"] == []
    assert snapshot["actions"][6]["follows"]

    # The real selected transition must agree with the catalogue's ready prompt.
    assert runtime.advance(6) == {"follows": True, "violations": False}


@pytest.mark.jax
def test_prompt_response_resolves_emilys_focus_and_side_touch():
    """Use Donald's original prompted G1 to distinguish Emily's two threes."""
    # Bob's independently established B1 does not explain which three was focused.
    runtime = _replay_prefix((45, 7, 0))
    before = runtime.snapshot()["hands"][4]["cards"]
    assert before[1]["meanings"]["play"] == ["G3", "B3"]

    # Donald's ordered prompt supplies evidence before his original card leaves.
    assert runtime.advance(6) == {"follows": True, "violations": False}
    snapshot = runtime.snapshot()
    assert snapshot["boundary"] == 34
    assert snapshot["observer_seat"] == 4
    emily = snapshot["hands"][4]["cards"]
    assert emily[1]["meanings"]["good_touch"] == ["G3"]
    assert emily[1]["meanings"]["play"] == ["G3"]
    assert emily[2]["meanings"]["good_touch"] == ["B3"]

    # Learning the identities cannot skip either missing two on the fireworks.
    assert all(not identities for card in emily[1:3]
               for identities in card["ready"].values())
    assert snapshot["actions"][5]["follows"] is False
    assert snapshot["actions"][6]["follows"] is False


@pytest.mark.jax
def test_overlapping_meanings_agree_at_the_same_boundary():
    """Keep shared deductions consistent without advancing between observers."""
    # All four observers can see Emily's newly clued blue three at boundary 31.
    runtime = _replay_prefix((45,))
    views, _ = semantic_test_fixtures.project_views(
        runtime.state, boundary_inspection.batch(runtime.authority),
        jnp.asarray([[7]], jnp.int32), runtime.topology, all_outer=True,
        variant_limit=runtime.state.variant_outer.shape[1],
    )
    good_touch = int(hsm_types.CardNoteKind.GOOD_TOUCH)
    for observer in (0, 1, 2, 3):
        notes, ready = semantic_test_fixtures.observer_card_notes(views, observer)

        # The same useful-copy and prompt constraints apply to every safe view.
        assert int(notes[1, 1, good_touch]) == 1 << 21  # Bob's B2.
        assert int(notes[1, 3, good_touch]) == 1 << 20  # Bob's B1.
        assert int(notes[3, 0, good_touch]) == 1 << 11  # Donald's G2.
        assert int(notes[3, 2, good_touch]) == 1 << 10  # Donald's G1.
        assert int(ready[3, 2, 1]) == 1 << 10
        assert int(ready[3, 0, 1]) == 0
