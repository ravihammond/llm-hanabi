# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Preserve prompt deductions when an observer models another player's hand."""

import dataclasses

import jax
import jax.numpy as jnp
import pytest

from rl.conventions import h_group
from rl.conventions.h_group import game_topology
from rl.conventions.h_group import hsm_types
from rl.hsm_profiler import boundary_inspection
from rl.hsm_profiler.runtime import BoundaryRuntime
from tests.src.rl.conventions.h_group import semantic_test_fixtures
from tests.src.rl.hsm_profiler import profiler_test_support


@pytest.mark.jax
def test_good_touch_transfers_knowledge_without_a_retained_route():
    """Carry Alice's Y3 deduction into Bob's hand using Good Touch alone."""
    # Both yellow cards have useful Y2/Y3 support from earlier clues.
    authority = semantic_test_fixtures.authority_boundary(
        3, {0: (7, 0, 10, 15, 20), 1: (6, 1, 11, 16, 21),
            2: (8, 2, 12, 17, 22)}, fireworks=(0, 1, 0, 0, 0),
    )
    topology = game_topology.Topology.standard(3)
    state = h_group.HSM(topology).initialize(authority)
    yellow_pair = (1 << 6) | (1 << 7)
    state = state.replace(
        good_touch_card_id=state.good_touch_card_id.at[0, :2].set(
            state.hand_card_ids[0, :2, 0]
        ),
        good_touch_identity_mask=state.good_touch_identity_mask.at[0, :2].set(yellow_pair),
        good_touch_variant_bits=state.good_touch_variant_bits.at[0, :2].set(7),
    )

    # Alice sees Bob's Y2, deduces her Y3, and carries that into her model of Bob.
    views, _ = semantic_test_fixtures.project_views(
        state, authority, jnp.asarray([[0]], jnp.int32), topology, variant_limit=3,
    )
    notes, _ = semantic_test_fixtures.observer_card_notes(views, 0)
    assert int(notes[0, 0, hsm_types.CardNoteKind.GOOD_TOUCH]) == 1 << 7
    assert int(notes[1, 0, hsm_types.CardNoteKind.GOOD_TOUCH]) == 1 << 6
    # Omitting Bob's own fact reopens Alice's Y2, so Bob's Y3 is not Duplicated.
    assert not int(notes[1, 0, hsm_types.CardNoteKind.DUPLICATED]) & (1 << 7)
    assert not bool(jnp.any(views.capacity_overflow))


@pytest.mark.jax
def test_empty_observer_hand_cannot_transfer_an_impossible_explanation():
    """Keep every dependent owner infeasible when the observer has no witness."""
    # Alice has exhausted her hand and sees a Y2 contradicting a retained Y3 fact.
    authority = semantic_test_fixtures.authority_boundary(
        2, {0: (0, 10, 15, 20, 11), 1: (6, 1, 12, 16, 21)},
        fireworks=(0, 0, 0, 0, 0),
    )
    topology = game_topology.Topology.standard(2)
    state = h_group.HSM(topology).initialize(authority)
    authority = authority.replace(player_hands=authority.player_hands.at[0, 0].set(0))
    state = state.replace(
        hand_card_ids=state.hand_card_ids.at[0, 0].set(-1),
        good_touch_card_id=state.good_touch_card_id.at[0, 0].set(5),
        good_touch_identity_mask=state.good_touch_identity_mask.at[0, 0].set(1 << 7),
        good_touch_variant_bits=state.good_touch_variant_bits.at[0, 0].set(1),
    )

    # Empty card masks cannot convey failure; the dependent query needs feasibility.
    views, _ = semantic_test_fixtures.project_views(
        state, authority, jnp.asarray([[0]], jnp.int32), topology, variant_limit=1,
    )
    assert not bool(views.grounding.owners.feasible[0, 0, 0])
    assert not bool(views.grounding.owners.feasible[0, 0, 1])


@pytest.mark.jax
@pytest.mark.parametrize("independent", (False, True))
@pytest.mark.parametrize("strong", (False, True), ids=("weak", "strong"))
def test_prompt_skips_only_independently_excluded_cards(independent, strong):
    """Distinguish an established Y5 from a hypothetical guard assigning Y5.

    Args:
        independent: Whether a prior positive-touch fact independently names Y5.
        strong: Whether that fact also requires a distinct useful copy.
    """
    # The original prompt window contains two yellow cards before Bob's Y4.
    state, authority, topology = semantic_test_fixtures.prompt_projection_case(False)
    yellow = (jnp.arange(25) // 5 == 1).astype(jnp.float32)
    authority = authority.replace(
        card_knowledge=authority.card_knowledge.at[0, 0, :2].set(yellow),
        player_hands=authority.player_hands.at[0, 0, 0].set(
            semantic_test_fixtures.card(9)
        ).at[0, 0, 1].set(semantic_test_fixtures.card(7))
        .at[0, 1, 0].set(semantic_test_fixtures.card(8)),
        fireworks=authority.fireworks.at[0, 1, :2].set(1),
    )
    state = state.replace(
        route_identity_mask=state.route_identity_mask.at[0, 0].set(1 << 8),
        route_prerequisite_identity_masks=(
            state.route_prerequisite_identity_masks.at[0, 0, 0].set(1 << 7)
        ),
        variant_guard_masks=state.variant_guard_masks.at[0, 0, :2].set(
            jnp.asarray([1 << 9, hsm_types.FULL_IDENTITY_MASK], jnp.uint32)
        ),
        good_touch_card_id=state.good_touch_card_id.at[0, 0].set(0),
        good_touch_identity_mask=state.good_touch_identity_mask.at[0, 0].set(1 << 9),
        good_touch_variant_bits=state.good_touch_variant_bits.at[0, 0].set(int(independent)),
        good_touch_evidence_kind=(
            state.good_touch_evidence_kind.at[0, 0].set(
                int(hsm_types.EvidenceKind.STRONG_POSITIVE) if strong
                else int(hsm_types.EvidenceKind.WEAK_POSITIVE)
            )
        ),
    )

    # A hypothetical assignment cannot invent permission to skip an unsafe card.
    views, _ = semantic_test_fixtures.project_views(
        state, authority, jnp.asarray([[0]], jnp.int32), topology, variant_limit=1,
    )
    assert bool(views.variant_active[0, 0]) is independent
    if independent:
        assert int(views.semantic_identity_masks[0, 0, 0, 1]) == 1 << 7
    assert not bool(jnp.any(views.capacity_overflow))


@pytest.mark.jax
def test_bob_models_emilys_yellow_four_after_the_prompt():
    """Carry Bob's own prompt deductions through both intervening actions."""
    # Donald's yellow clue prompts Bob before Emily discards and Alice plays.
    config = dataclasses.replace(
        profiler_test_support.boundary_config(num_players=5), seed=2
    )
    runtime = BoundaryRuntime(config, measure=False)
    prefix = (9, 4, 13, 14, 7, 26, 7, 37, 26, 5, 4, 26, 6, 9, 1, 5)
    for boundary, action in enumerate(prefix, start=1):
        runtime.advance(action)
        if boundary < 14:
            continue

        # Read Bob's fixed perspective without changing the actual acting seat.
        views, _ = semantic_test_fixtures.project_views(
            runtime.state, boundary_inspection.batch(runtime.authority),
            jnp.asarray([[0]], dtype=jnp.int32), runtime.topology,
            all_outer=True, variant_limit=runtime.state.variant_outer.shape[1],
        )
        # Emily and Alice retain the same deductions as Bob's fixed perspective.
        for observer in (1, 4, 0):
            notes, _ = semantic_test_fixtures.observer_card_notes(views, observer)
            good_touch = hsm_types.CardNoteKind.GOOD_TOUCH
            assert int(notes[1, 2, good_touch]) == 1 << 7
            assert int(notes[1, 1, good_touch]) == 1 << 9
            emily_slot = 3 if boundary == 14 else 2
            assert int(notes[4, emily_slot, good_touch]) == 1 << 8
            assert int(notes[4, emily_slot, hsm_types.CardNoteKind.PLAY]) == 1 << 8
        assert not bool(jnp.any(views.capacity_overflow))

    # The acting observer's canonical snapshot publishes the same deductions.
    snapshot = runtime.snapshot()
    hands = {hand["seat"]: hand["cards"] for hand in snapshot["hands"]}
    assert hands[1][2]["meanings"]["good_touch"] == ["Y3"]
    assert hands[1][1]["meanings"]["good_touch"] == ["Y5"]
    assert hands[4][2]["meanings"]["good_touch"] == ["Y4"]
    assert hands[1][2]["ready"]["prompt"] == ["Y3"]
    assert hands[1][2]["grounded"] == ["Y2", "Y3", "Y4", "Y5"]
    assert hands[4][2]["grounded"] == ["Y2", "Y3", "Y4", "Y5"]


@pytest.mark.jax
def test_prompt_response_moves_cards_without_moving_the_obligation():
    """Agree on Bob's response and retire its original card after the play."""
    # Replay the reported boundary through the same real transition interface.
    config = dataclasses.replace(
        profiler_test_support.boundary_config(num_players=5), seed=2
    )
    runtime = BoundaryRuntime(config, measure=False)
    for action in (9, 4, 13, 14, 7, 26, 7, 37, 26, 5, 4, 26, 6, 9, 1, 5):
        runtime.advance(action)
    before = runtime.snapshot()
    hands = {hand["seat"]: hand["cards"] for hand in before["hands"]}
    prompted_card = hands[1][2]["card_id"]
    moved_card = hands[1][3]["card_id"]
    response = next(row for row in before["actions"] if row["action_id"] == 6)

    # A ready prompt permits this play without imposing a mandatory finesse.
    assert before["required_finesse_cards"] == []
    assert response["follows"] is True
    narrow = jax.jit(runtime.machine.evaluate_actions)(
        runtime.state, boundary_inspection.batch(runtime.authority),
        jnp.asarray([[6]], jnp.int32), jnp.asarray([[True]]),
    )
    assert narrow.follows.tolist() == [[True]]
    assert narrow.violations.tolist() == [[False]]
    assert not bool(jnp.any(narrow.capacity_overflow))
    assert runtime.advance(6) == {"follows": True, "violations": False}

    # The replacement draw and shifted old card cannot inherit the old response.
    after = runtime.snapshot()
    hands = {hand["seat"]: hand["cards"] for hand in after["hands"]}
    assert prompted_card not in {card["card_id"] for card in hands[1]}
    assert hands[1][2]["card_id"] == moved_card
    assert hands[1][3]["card_id"] not in {prompted_card, moved_card}
    assert all(card["meanings"]["prompt"] == [] for card in hands[1])
    assert hands[1][3]["meanings"]["good_touch"] == []
    assert hands[1][1]["meanings"]["good_touch"] == ["Y5"]
    assert hands[4][2]["ready"]["play"] == ["Y4"]
