# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Resolve a recipient's competing clues from the connecting player's response."""

import dataclasses

import jax.numpy as jnp
import pytest

from rl.conventions.h_group import hsm_types
from rl.hsm_profiler import boundary_inspection
from rl.hsm_profiler.runtime import BoundaryRuntime
from tests.src.rl.conventions.h_group import semantic_test_fixtures
from tests.src.rl.hsm_profiler import profiler_test_support


@pytest.fixture(scope="module")
def compiled_runtime() -> BoundaryRuntime:
    """Reuse the production executables across independent seeded examples.

    Returns:
        A five-player runtime whose compiled operations survive seed resets.
    """
    # Only compiled operations are shared; each test resets its actual game.
    config = dataclasses.replace(profiler_test_support.boundary_config(), seed=1)
    return BoundaryRuntime(config, measure=False)


@pytest.fixture
def runtime(compiled_runtime: BoundaryRuntime) -> BoundaryRuntime:
    """Start each example from the same independent seed-one deal.

    Args:
        compiled_runtime: Module runtime retaining the production executables.

    Returns:
        The reset runtime with no played actions or retained game meanings.
    """
    # Reset all authority and convention state while retaining compiled operations.
    compiled_runtime.reset(1)
    return compiled_runtime


@pytest.mark.jax
def test_donalds_three_keeps_both_initial_explanations(
    runtime: BoundaryRuntime,
) -> None:
    """Retain R3 and W3 before Alice has responded to the ambiguous clue.

    Args:
        runtime: Fresh seed-one game using the real profiler boundary interface.
    """
    # Donald first reaches the boundary with Emily's original white connection.
    for action_id in (28, 4, 21):
        runtime.advance(action_id)
    report = runtime.inspect()

    # Cluing Cathy's three must not prematurely prefer either complete explanation.
    clue = next(row for row in report.snapshot["actions"] if row["action_id"] == 45)
    assert clue["meaning_identities"]["delayed_play"] == ["R3", "W3"]
    assert clue["follows"] is True
    assert clue["violations"] is False


@pytest.mark.jax
def test_cathys_three_preserves_emilys_original_white_finesse(
    runtime: BoundaryRuntime,
) -> None:
    """Require Emily's original W1 and complete it after Donald clues Cathy.

    Args:
        runtime: Fresh seed-one game using the real profiler boundary interface.
    """
    # Keep the original supplier's stable identity before Donald gives the clue.
    for action_id in (28, 4, 21):
        runtime.advance(action_id)
    original = runtime.inspect().snapshot["hands"][4]["cards"][3]["card_id"]
    runtime.advance(45)

    # Cathy's alternatives must leave Emily's earlier obligation intact.
    report = runtime.inspect()
    assert report.observer_seat == 4
    assert report.snapshot["required_finesse_cards"] == [
        {"card_id": original, "seat": 4, "hand_slot": 3}
    ]
    supplier = report.snapshot["hands"][4]["cards"][3]
    assert supplier["meanings"]["finesse"] == ["W1"]
    assert supplier["ready"]["finesse"] == ["W1"]

    # Answering the duty plays the original W1 and does not transfer it to a draw.
    assert runtime.advance(7) == {"follows": True, "violations": False}
    after = runtime.inspect().snapshot
    assert after["board"]["fireworks"]["W"] == 1
    assert all(
        card["card_id"] != original
        for hand in after["hands"] for card in hand["cards"]
    )


@pytest.mark.jax
@pytest.mark.parametrize(
    ("alice_action", "expected_identity"), [(6, 17), (7, 2)],
    ids=["white", "red"],
)
def test_alice_response_resolves_cathy_before_bobs_turn(
    runtime: BoundaryRuntime, alice_action: int, expected_identity: int
) -> None:
    """Resolve Cathy's own inference immediately after Alice's response.

    Args:
        runtime: Fresh seed-one game using the production boundary interface.
        alice_action: Alice's ordinary W2 play or original R2 blind play.
        expected_identity: Zero-based identity of Cathy's remaining meaning.
    """
    # Bob remains the actual actor while we inspect Cathy's observer projection.
    for action_id in (28, 4, 21, 45, 7, alice_action):
        runtime.advance(action_id)
    views, _ = semantic_test_fixtures.project_views(
        runtime.state, boundary_inspection.batch(runtime.authority),
        jnp.asarray([[0]], dtype=jnp.int32), runtime.topology, all_outer=True,
        variant_limit=runtime.state.variant_outer.shape[1],
    )

    # Cathy's retained meaning narrows without waiting for her own turn.
    notes, _ = semantic_test_fixtures.observer_card_notes(views, 2)
    assert int(notes[2, 2, hsm_types.CardNoteKind.GOOD_TOUCH]) == 1 << expected_identity
    assert int(notes[2, 2, hsm_types.CardNoteKind.PLAY]) == 1 << expected_identity
    assert not bool(jnp.any(views.capacity_overflow))


@pytest.mark.jax
@pytest.mark.parametrize(
    ("alice_action", "expected_identity"),
    [(6, "W3"), (7, "R3")],
    ids=["passes_tentative_finesse", "demonstrates_tentative_finesse"],
)
def test_alice_response_resolves_cathys_three(
    runtime: BoundaryRuntime, alice_action: int, expected_identity: str
) -> None:
    """Keep only the focus meaning supported by Alice's observed response.

    Args:
        runtime: Fresh seed-one game using the real profiler boundary interface.
        alice_action: Alice's W2 play or her original candidate's R2 play.
        expected_identity: Cathy's remaining conventional focus identity.
    """
    # Replay the same opening and change only Alice's response to the ambiguity.
    for action_id in (28, 4, 21, 45, 7, alice_action, 5):
        runtime.advance(action_id)

    # Cathy cannot see her actual W3, so even a misleading R2 resolves her belief.
    report = runtime.inspect()
    assert report.observer_seat == 2
    focus = report.snapshot["hands"][2]["cards"][2]
    assert focus["meanings"]["good_touch"] == [expected_identity]
    assert focus["meanings"]["play"] == [expected_identity]
    assert focus["ready"]["play"] == [expected_identity]

    # The ordinary white response must leave no obsolete red duty on Alice.
    if alice_action == 6:
        assert all(
            "R2" not in card["meanings"]["finesse"]
            for card in report.snapshot["hands"][0]["cards"]
        )

    # Her shared classifier must permit playing the single remaining identity.
    play = next(row for row in report.actions if row["action_id"] == 6)
    assert play["follows"] is True
    assert play["violations"] is False


def _exchange_hidden_card(runtime, seat, slot, identity):
    """Exchange one initial card with an undrawn card, preserving the full deck.

    Args:
        runtime: Fresh seed-one runtime before any actions.
        seat: Owner of the initial card to exchange.
        slot: Current hand position of that card.
        identity: Zero-based identity to find in the undrawn deck.
    """
    # Keep Bob's first draw and every other starting card unchanged.
    authority = runtime.authority
    undrawn = authority.deck[21:].reshape(-1, 25)
    replacement = 21 + int(jnp.argmax(undrawn[:, identity]))
    assert bool(undrawn[replacement - 21, identity])
    runtime.authority = authority.replace(
        player_hands=authority.player_hands.at[seat, slot].set(authority.deck[replacement]),
        deck=authority.deck.at[replacement].set(authority.player_hands[seat, slot]),
    )
    runtime.state = runtime.machine.initialize(boundary_inspection.batch(runtime.authority))


@pytest.mark.jax
def test_genuine_red_finesse_resolves_cathys_red_three(
    runtime: BoundaryRuntime,
) -> None:
    """Identify a physical R3 when Alice answers its genuine R2 finesse.

    Args:
        runtime: Fresh seed-one game before exchanging Cathy's hidden card.
    """
    # Exchange Cathy's W3 for an undrawn R3 while preserving physical copy counts.
    _exchange_hidden_card(runtime, 2, 2, 2)

    # Alice sees the real R3, so her original R2 response follows conventions.
    for action_id in (28, 4, 21, 45, 7):
        runtime.advance(action_id)
    assert runtime.advance(7) == {"follows": True, "violations": False}
    runtime.advance(5)

    # Cathy identifies and can successfully play the physical red three.
    report = runtime.inspect()
    focus = report.snapshot["hands"][2]["cards"][2]
    assert focus["physical_identity"] == "R3"
    assert focus["meanings"]["good_touch"] == ["R3"]
    assert focus["meanings"]["play"] == ["R3"]
    assert focus["ready"]["play"] == ["R3"]
    assert runtime.advance(6) == {"follows": True, "violations": False}
    assert runtime.inspect().snapshot["board"]["fireworks"]["R"] == 3


@pytest.mark.jax
def test_another_red_two_and_a_failed_original_play_do_not_confirm_r3(runtime):
    """Keep both explanations when Emily supplies R2 and Alice's copy then fails.

    Args:
        runtime: Fresh seed-one game before exchanging Emily's non-finesse card.
    """
    # Emily gains the other R2 away from her original W1 finesse position.
    _exchange_hidden_card(runtime, 4, 2, 1)
    for action in (28, 4, 21, 45):
        runtime.advance(action)

    # A different supplier advances red; Alice's original R2 subsequently bombs.
    for action, remaining_lives in ((6, 3), (7, 2)):
        runtime.advance(action)
        views, _ = semantic_test_fixtures.project_views(
            runtime.state, boundary_inspection.batch(runtime.authority),
            jnp.asarray([[0]], dtype=jnp.int32), runtime.topology, all_outer=True,
            variant_limit=runtime.state.variant_outer.shape[1],
        )
        notes, _ = semantic_test_fixtures.observer_card_notes(views, 2)
        assert int(notes[2, 2, hsm_types.CardNoteKind.PLAY]) == (1 << 2) | (1 << 17)
        board = runtime.inspect().snapshot["board"]
        assert board["fireworks"]["R"] == 2
        assert board["life_tokens"] == remaining_lives
