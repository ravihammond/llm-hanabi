# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Check clues that settle an earlier player's finesse response condition."""

import dataclasses

import jax
import jax.numpy as jnp
import pytest

from rl.hsm_profiler.runtime import BoundaryRuntime
from rl.hsm_profiler import boundary_inspection
from tests.src.rl.hsm_profiler import profiler_test_support


def _reported_boundary(*, exchange_hidden_card=False):
    """Replay Donald's clue boundary with an optional unseen deck exchange.

    Args:
        exchange_hidden_card: Whether to swap Donald's Y3 with an undrawn G1.

    Returns:
        A fresh runtime at boundary three with the same public history.
    """
    # Each example starts with independent state and the same seeded deal.
    config = dataclasses.replace(profiler_test_support.boundary_config(), seed=1)
    runtime = BoundaryRuntime(config, measure=False)
    if exchange_hidden_card:
        # Keep Bob's first draw and every card Donald can see unchanged.
        authority = runtime.authority
        undrawn = authority.deck[21:].reshape(-1, 25)
        replacement_slot = 21 + int(jnp.argmax(undrawn[:, 10]))
        assert bool(undrawn[replacement_slot - 21, 10])
        original = authority.player_hands[3, 3]
        replacement = authority.deck[replacement_slot]
        runtime.authority = authority.replace(
            player_hands=authority.player_hands.at[3, 3].set(replacement),
            deck=authority.deck.at[replacement_slot].set(original),
        )
        runtime.state = runtime.machine.initialize(
            boundary_inspection.batch(runtime.authority)
        )

    for action_id in (28, 4, 21):
        runtime.advance(action_id)
    return runtime


@pytest.mark.jax
def test_rank_one_focuses_the_card_beside_the_resolved_finesse() -> None:
    """Focus Emily's G1 when Donald's clue settles her W1 response condition."""
    # Replay the reported game until Donald can see Emily's waiting W1.
    runtime = _reported_boundary()
    report = runtime.inspect()

    # Giving a clue passes Donald's opportunity, leaving Emily's G1 as new focus.
    action = next(
        item for item in report.snapshot["actions"] if item["action_id"] == 28
    )
    green_one = report.snapshot["hands"][4]["cards"][2]
    assert green_one["physical_identity"] == "G1"
    assert action["focus"] == [{
        "card_id": green_one["card_id"], "seat": 4, "hand_slot": 2,
    }]


@pytest.mark.jax
def test_clue_rejects_a_duplicate_of_the_resolved_finesse() -> None:
    """Reject Bob's W1 clue after Donald's nonresponse protects Emily's W1."""
    # The original clue already connects Emily's W1 to Alice's W2.
    runtime = _reported_boundary()
    report = runtime.inspect()

    # Donald's clue passes his opportunity, making Bob's duplicate bad touch.
    action = next(
        item for item in report.snapshot["actions"] if item["action_id"] == 21
    )
    assert action["good_touch"] is False
    assert action["rules"]["good_touch"] == {
        "follows": False, "violations": True,
    }
    assert action["follows"] is False
    assert action["violations"] is True

    # Selecting that same legal clue must retain the catalogue's classification.
    assert runtime.advance(21) == {"follows": False, "violations": True}


@pytest.mark.jax
def test_recluing_the_resolved_finesse_has_no_minimum_value() -> None:
    """Keep Emily's repeated W1 clue valid without counting the finesse twice."""
    # Donald's white clue settles the same original response as any other clue.
    runtime = _reported_boundary()
    report = runtime.inspect()

    # Her already-connected W1 adds no new value, which alone is not a violation.
    action = next(
        item for item in report.snapshot["actions"] if item["action_id"] == 11
    )
    assert action["minimum_value"] is False
    assert action["follows"] is True
    assert action["violations"] is False

    # The real selected clue obeys the same convention judgment as inspection.
    assert runtime.advance(11) == {"follows": True, "violations": False}


@pytest.mark.jax
def test_clue_preserves_the_original_finesse_until_emily_plays_it() -> None:
    """Keep Emily's original W1 obligation after Donald clues her other one."""
    # Keep the reported boundary untouched while inspecting its candidate clues.
    runtime = _reported_boundary()
    before = runtime.state
    report = runtime.inspect()
    original = report.snapshot["hands"][4]["cards"][3]["card_id"]
    assert report.snapshot["required_finesse_cards"] == []
    assert runtime.inspect().snapshot == report.snapshot
    for actual, expected in zip(jax.tree.leaves(runtime.state), jax.tree.leaves(before)):
        assert jnp.array_equal(actual, expected)
    assert runtime.played_actions == (28, 4, 21)

    # The real clue passes Donald's response and leaves the original W1 required.
    assert runtime.advance(28) == {"follows": True, "violations": False}
    emily = runtime.inspect()
    assert emily.snapshot["required_finesse_cards"] == [{
        "card_id": original, "seat": 4, "hand_slot": 3,
    }]
    actions = {action["action_id"]: action for action in emily.snapshot["actions"]}
    assert actions[7]["follows"] is True
    assert actions[7]["violations"] is False

    # Answering that obligation plays W1 and cannot transfer its ID to the draw.
    assert runtime.advance(7) == {"follows": True, "violations": False}
    after = runtime.inspect()
    assert after.snapshot["board"]["fireworks"]["W"] == 1
    assert all(
        card["card_id"] != original
        for hand in after.snapshot["hands"] for card in hand["cards"]
    )


@pytest.mark.jax
def test_clue_resolution_does_not_reveal_donalds_hidden_card() -> None:
    """Give Donald identical clue judgments in two indistinguishable deals."""
    # A real copy-preserving exchange changes only Donald's card and the deck.
    judgments = []
    for exchange in (False, True):
        runtime = _reported_boundary(exchange_hidden_card=exchange)
        report = runtime.inspect()
        assert report.snapshot["hands"][3]["cards"][3]["physical_identity"] == (
            "G1" if exchange else "Y3"
        )

        # Focus, Good Touch, value, and classification cannot use that hidden fact.
        judgments.append([
            action for action in report.snapshot["actions"]
            if action["action_id"] in (11, 21, 28)
        ])
    assert judgments[0] == judgments[1]


@pytest.mark.jax
def test_clue_reuses_the_resolved_finesse_as_an_existing_connector() -> None:
    """Build Alice's W2 clue on Emily's original W1 without another finesse."""
    # The same resolved evidence that protects W1 can connect the higher card.
    runtime = _reported_boundary()
    report = runtime.inspect()
    original = report.snapshot["hands"][4]["cards"][3]["card_id"]
    action = next(
        item for item in report.snapshot["actions"] if item["action_id"] == 16
    )
    assert action["play_meaning"] is True
    assert action["direct_route"] is True
    assert action["finesse_route"] is False
    assert action["follows"] is True
    assert action["violations"] is False

    # Giving that clue must still leave Emily responsible for her original card.
    assert runtime.advance(16) == {"follows": True, "violations": False}
    assert runtime.inspect().snapshot["required_finesse_cards"] == [{
        "card_id": original, "seat": 4, "hand_slot": 3,
    }]
