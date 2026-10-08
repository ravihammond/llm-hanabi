# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Preserve ambiguous-clue connections and conditional finesse ownership."""


import dataclasses

import jax
import jax.numpy as jnp
import pytest

from rl.conventions.h_group import candidate_storage
from rl.conventions.h_group import semantic_model
from rl.hsm_profiler import report_text
from rl.hsm_profiler.runtime import BoundaryRuntime
from tests.src.rl.hsm_profiler import (
    profiler_test_support as profiler_cases,
)
from tests.src.rl.conventions.h_group import (
    finesse_connection_test_support as finesse_cases,
)
from tests.src.rl.conventions.h_group.finesse_boundary_test_support import (
    _red_clue_boundary,
)
from tests.src.rl.hsm_profiler.finesse_report_test_support import _profile_current_boundary


@pytest.mark.jax
def test_seed_one_white_clue_keeps_its_bad_touch_check() -> None:
    """Preserve Bob's failed Good Touch check after Alice's opening clue."""
    # The first approved seed-one boundary already distinguishes positive
    # connector possibilities from identities safe for a fresh Good Touch.
    config = dataclasses.replace(
        profiler_cases.boundary_config(num_players=5), seed=1
    )
    runtime = BoundaryRuntime(config, measure=False)
    runtime.advance(28)
    report = runtime.inspect()
    assert report.snapshot["observer_seat"] == 1

    # Locate the user-facing clue, then assert its unchanged canonical rule
    # result rather than reconstructing semantic checks in the presentation.
    action_id = next(
        row["action_id"] for row in report.actions
        if row["description"] == "Clue White to Alice"
    )
    clue = next(
        row for row in report.snapshot["actions"] if row["action_id"] == action_id
    )
    assert action_id == 26
    assert clue["legal"] is True
    assert clue["good_touch"] is False
    assert clue["rules"]["good_touch"] == {"follows": False, "violations": True}
    assert not report.existing_capacity_overflow


@pytest.mark.jax
def test_seed_one_white_clue_keeps_its_supported_blind_connector() -> None:
    """Keep the genuine W1 finesse when clued alternatives cannot supply it."""
    # Cathy sees Bob's old clued cards and can exclude them as W1 suppliers.
    # Their owners' broader possibilities must not erase this proven finesse.
    config = dataclasses.replace(
        profiler_cases.boundary_config(num_players=5), seed=1
    )
    runtime = BoundaryRuntime(config, measure=False)
    runtime.advance(28)
    runtime.advance(4)
    before = runtime.inspect()
    assert before.snapshot["observer_seat"] == 2
    bob = next(hand["cards"] for hand in before.snapshot["hands"] if hand["seat"] == 1)
    assert [bob[slot]["physical_identity"] for slot in (1, 2)] == ["B1", "Y1"]
    for slot in (1, 2):
        assert bob[slot]["literal_clued"] is True
        assert "W1" in bob[slot]["meanings"]["good_touch"]
    clue = next(row for row in before.snapshot["actions"] if row["action_id"] == 21)
    assert clue["legal"] is True
    assert clue["follows"] is True
    assert clue["violations"] is False
    assert clue["finesse_route"] is True
    assert not before.existing_capacity_overflow

    # The accepted clue must retain the real connection in the next canonical
    # snapshot, including the blind supplier's immediate response obligation.
    assert runtime.advance(21) == {"follows": True, "violations": False}
    after = runtime.inspect()
    hands = {hand["seat"]: hand["cards"] for hand in after.snapshot["hands"]}
    supplier = hands[4][3]
    assert supplier["physical_identity"] == "W1"
    assert supplier["literal_clued"] is False
    assert supplier["meanings"]["finesse"] == ["W1"]
    assert supplier["ready"]["finesse"] == ["W1"]
    assert "W2" in hands[0][2]["meanings"]["play"]
    assert not after.existing_capacity_overflow


@pytest.mark.jax
def test_seed_three_clued_white_two_prevents_an_unclued_finesse() -> None:
    """Identify Emily's clued W2 from the visible W3 without a blind finesse."""
    # Replay Donald's accepted rank-three clue through the actual game boundary.
    config = dataclasses.replace(
        profiler_cases.boundary_config(num_players=5), seed=3
    )
    runtime = BoundaryRuntime(config, measure=False)
    prefix = (43, 29, 12, 5, 4, 47, 0, 2, 29, 4, 0, 0, 2, 17, 21, 13, 7, 7)
    for action_id in prefix:
        runtime.advance(action_id)
    before = _snapshot_for_observer(runtime, 4)
    emily = next(hand["cards"] for hand in before["hands"] if hand["seat"] == 4)
    assert emily[1]["meanings"]["good_touch"] == ["W2", "B2"]
    assert runtime.advance(40) == {"follows": True, "violations": False}

    # Emily sees the W3 focus, whose explanation requires her clued W2.
    # A B2 assignment cannot explain the clue or invent a blind replacement.
    report = runtime.inspect()
    hands = {hand["seat"]: hand["cards"] for hand in report.snapshot["hands"]}
    connector, blind = hands[4][1], hands[4][3]
    assert report.snapshot["observer_seat"] == 4
    assert "W3" in hands[1][0]["meanings"]["play"]
    assert connector["literal_clued"] is True
    assert connector["meanings"]["good_touch"] == ["W2"]
    assert "W2" in connector["meanings"]["play"]
    assert "B2" not in connector["meanings"]["play"]
    assert blind["literal_clued"] is False
    assert "W2" not in blind["meanings"]["finesse"]
    assert "W2" not in blind["ready"]["finesse"]
    play = next(row for row in report.snapshot["actions"] if row["action_id"] == 5)
    assert play["follows"] is True
    assert play["violations"] is False

    # Emily sees both independent R3 copies. Removing the unsupported branch
    # restores symmetric duplication without erasing established Play meanings.
    for slot in (1, 3):
        assert "R3" not in hands[1][slot]["meanings"]["good_touch"]
        assert "R3" in hands[1][slot]["meanings"]["duplicated"]
    cathy = hands[2][2]["meanings"]
    assert "R3" not in cathy["good_touch"]
    assert "R3" in cathy["play"]
    assert "R3" in cathy["duplicated"]
    assert not report.existing_capacity_overflow
    _assert_duplicate_knowledge_for_card_owners(runtime)


def _snapshot_for_observer(runtime: BoundaryRuntime, observer: int) -> dict:
    """Inspect one seat without advancing the game or exposing its hidden hand.

    Args:
        runtime: Replayed boundary with the normal canonical snapshot adapter.
        observer: Seat whose convention knowledge should be projected.

    Returns:
        That seat's canonical snapshot with the runtime restored afterward.
    """
    # Only the perspective changes; all cards and retained meanings stay put.
    original = runtime.authority
    try:
        runtime.authority = original.replace(cur_player_idx=jax.nn.one_hot(observer, 5))
        return runtime.snapshot()
    finally:
        runtime.authority = original


@pytest.mark.jax
def test_packed_and_searched_clue_refinement_keep_the_same_snapshot():
    """Preserve a clue's meaning when equivalent parents require searched repair."""
    # This blue clue splits Emily's possible two into distinct interpretations.
    # One original parent permits packed repair; two require searched repair.
    config = dataclasses.replace(
        profiler_cases.boundary_config(num_players=5), seed=3
    )
    packed, searched = (BoundaryRuntime(config, measure=False) for _ in range(2))
    for runtime in (packed, searched):
        for action in (43, 29, 12, 5, 4, 47, 0, 2, 29, 4, 0, 0, 2):
            runtime.advance(action)
        assert runtime.state.variant_outer[0, :6].tolist() == [0, 1, 2, 3, 4, -1]

    # Copy Emily's complete interpretation, including every retained membership.
    state = searched.state
    memberships = {}
    for name in ("route_variant_bits", "good_touch_variant_bits"):
        bits = getattr(state, name)
        memberships[name] = bits | jnp.where((bits & 16) != 0, jnp.uint32(32), 0)
    searched.state = candidate_storage.update(state,
        variant_outer=state.variant_outer.at[0, 5].set(4),
        variant_guard_masks=state.variant_guard_masks.at[0, 5].set(
            state.variant_guard_masks[0, 4]
        ),
        **memberships,
    )
    assert packed.snapshot() == searched.snapshot()

    # Both paths must retain the same split knowledge and canonical verdicts.
    for runtime in (packed, searched):
        assert runtime.advance(17) == {"follows": True, "violations": False}
        assert int(jnp.sum(runtime.state.variant_outer == 4)) == 2
        assert not bool(jnp.any(runtime.state.capacity_overflow))
    assert packed.snapshot() == searched.snapshot()


def _assert_duplicate_knowledge_for_card_owners(runtime: BoundaryRuntime) -> None:
    """Check conditional duplicate knowledge through each owner's snapshot.

    Args:
        runtime: Replayed seed-three boundary after the accepted rank-three clue.
    """
    # Each owner sees only their own modeled uncertainty, without advancing.
    for observer in (1, 2):
        snapshot = _snapshot_for_observer(runtime, observer)
        assert snapshot["observer_seat"] == observer
        hands = {hand["seat"]: hand["cards"] for hand in snapshot["hands"]}
        if observer == 1:
            assert hands[1][0]["meanings"]["good_touch"] == ["W3", "B3"]
        for slot in (1, 3):
            card = hands[1][slot]
            assert "R3" not in card["meanings"]["good_touch"]
            assert "R3" in card["meanings"]["duplicated"]
            assert "B3" in card["meanings"]["good_touch"]
            assert "B3" not in card["meanings"]["duplicated"]
            assert card["known_trash"] is False

        # Cathy can see the independent duplicate. Bob cannot conclude
        # that one of his still-ambiguous cards certainly supplies R3.
        cathy = hands[2][2]
        assert ("R3" in cathy["meanings"]["good_touch"]) == (observer == 1)
        assert "R3" in cathy["meanings"]["play"]
        assert ("R3" in cathy["meanings"]["duplicated"]) == (observer == 2)
        assert cathy["known_trash"] == (observer == 2)


@pytest.mark.jax
def test_profiled_ambiguous_clue_reports_a_finesse_connection() -> None:
    """Explain Alice's accepted red clue as a finesse with a pending responder."""
    # Three visible R1 positions support Emily's R2 before anyone must respond.
    machine, authority, state = finesse_cases.three_responder_boundary()
    profiled = jax.jit(
        semantic_model.evaluate_actions_profiled, static_argnames=("topology",)
    )(
        state,
        authority,
        jnp.asarray([[23]], dtype=jnp.int32),
        jnp.asarray([[True]]),
        topology=machine.topology,
    )

    # Pending ownership changes response timing while retaining Finesse meaning.
    assert profiled.result.follows.tolist() == [[True]]
    assert profiled.result.violations.tolist() == [[False]]
    assert profiled.evidence.finesse_route.tolist() == [[True]]
    assert profiled.evidence.prompt_route.tolist() == [[False]]
    assert profiled.evidence.direct_route.tolist() == [[False]]


@pytest.mark.jax
def test_profiled_clue_retains_the_conditional_owner_and_blocking_card() -> (
    None
):
    """Carry Bob's actual conditional inference through one profiler call."""
    # The actual clue transition supplies the connection shown in the report.
    topology, authority, state = _red_clue_boundary()
    report = _profile_current_boundary(topology, authority, state)
    belief = next(
        row
        for row in report.beliefs
        if row["seat"] == 3 and row["hand_slot"] == 3
    )

    # Donald's possible R1 stays paired with Cathy's original blocking card.
    note = profiler_cases.note(belief, "Conditional Finesse")
    assert note == {
        "label": "Conditional Finesse",
        "identity_mask": 1,
        "possibilities": "R1",
        "condition": {
            "kind": "non_response",
            "card_id": int(state.hand_card_ids[0, 2, 3]),
            "seat": 2,
            "hand_slot": 3,
        },
    }
    assert "  Conditional Finesse: R1 if Cathy does not play card 3" in (
        report_text.render_boundary(report)
    )
    assert all(not action["finesse_blocked"] for action in report.actions)
    assert report.hsm_call_count == 1
