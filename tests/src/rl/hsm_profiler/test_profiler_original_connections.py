# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Keep original scoped supplier chains beside genuine public clue histories."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from hanabi_live import profiler_notes
from rl.conventions.h_group import knowledge
from rl.conventions.h_group import authority as authority_tools
from rl.conventions.h_group.game_topology import Topology
from rl.hsm_profiler import boundary_inspection
from tests.src.rl.hsm_profiler.profiler_generation_test_support import (
    advance_following,
    assert_runtime_complete,
    runtime_for,
)

GREEN_WAITING_PREFIX = (28, 4, 21, 45, 7, 6, 5, 33, 40)


@jax.jit
def bob_supplier_readers(state, authority):
    """Read Bob's original supplier words in Alice's and Emily's own scopes.

    Args:
        state: Actual returned five-player tracker at a public boundary.
        authority: Matching batched authority from the same genuine history.

    Returns:
        Original supplier words, hidden flags and feasibility for both observers.
    """
    # Prepare the same original scopes consumed by clue planning. Only the
    # two worked supplier questions leave this test's numerical calculation.
    context = knowledge.prepare_context(state, authority, Topology.standard(5))
    readers = knowledge.supplier_readers(context)
    return tuple((readers[0, observer, 0, 3, 1],
                  context.inputs.hidden[0, observer, 1, 3],
                  context.feasible[0, observer, 1]) for observer in (0, 4))


def assert_original_rank_three_targets(state, authority, topology):
    """Check actual requested clue geometry before using its semantic premise.

    Args:
        state: Returned P9 tracker carrying original Cathy10 and Donald15.
        authority: Matching batched physical boundary with Emily acting.
        topology: Actual standard five-player action and hand dimensions.
    """
    # Canonical action codes begin after all play/discard slots. Decode through
    # production so a mislabeled number cannot silently change the scenario.
    for action, target, original in ((40, 2, 10), (45, 3, 15)):
        clue = authority_tools.decode_clue(
            state, authority, jnp.asarray((action,), jnp.int32),
            jnp.asarray((True,), jnp.bool_), topology)
        assert clue.giver.tolist() == [4]
        assert clue.target.tolist() == [target]
        assert clue.kind.tolist() == [1]
        assert clue.value.tolist() == [2]
        assert clue.identity_mask.tolist() == [4329604]
        touched = np.asarray(clue.recipient_card_ids)[np.asarray(clue.touched)]
        assert original in touched.tolist()


@pytest.mark.jax
def test_original_supplier_readers_keep_each_observers_hidden_hand():
    """Keep Alice's R2/Y2 uncertainty separate from Emily's visible original R2."""
    # The helper hid Alice22 while she modeled Bob, but Emily could
    # see that same original. Real P9/P10 moves establish both prerequisites.
    runtime = runtime_for(5)
    runtime.reset(1)
    advance_following(runtime, GREEN_WAITING_PREFIX)
    for before in (True, False):
        if not before:
            advance_following(runtime, (6,))
        assert int(runtime.state.hand_card_ids[0, 0, 3]) == 22
        assert int(runtime.state.hand_card_ids[0, 1, 1]) == 7
        assert int(runtime.state.hand_card_ids[0, 1, 3]) == 23
        authority = boundary_inspection.batch(runtime.authority)
        assert int(authority.player_hands[0, 0, 3].argmax()) == 1
        original = runtime.state
        alice, emily = bob_supplier_readers(original, authority)

        # Bob's relationship cannot reveal Alice's own physical connector.
        # Emily legitimately sees only Red2 outside the two concealed hands.
        assert bool(alice[1]) and bool(alice[2])
        assert int(alice[0]) & ((1 << 1) | (1 << 6)) == (1 << 1) | (1 << 6)
        assert int(alice[0]) != 1 << 1
        assert not bool(emily[1]) and bool(emily[2])
        assert int(emily[0]) == 1 << 1
        assert runtime.state is original


@pytest.mark.jax
def test_two_stage_clue_previews_preserve_distinct_original_observer_facts():
    """Keep the observer isolation during mixed requested previews."""
    # The old variant packing is retired. Real P9 instead supplies an
    # accepted Y1-to-Y2 chain for Alice and no admitted Yellow3 for Emily.
    runtime = runtime_for(5)
    runtime.reset(1)
    advance_following(runtime, GREEN_WAITING_PREFIX)
    state = runtime.state
    focus = int(state.hand_card_ids[0, 1, 3])
    assert focus == 23
    yellow = (7, ((1 << 5, 1, (7,)), (1 << 6, 3, (22,))))
    assert yellow in original_chains(state, 0, focus)
    assert int(state.ready.role_masks[0, 0, 1, 3, 0]) == 4228
    assert int(state.ready.role_masks[0, 4, 1, 3, 0]) == 4100
    authority = boundary_inspection.batch(runtime.authority)
    assert_original_rank_three_targets(state, authority, runtime.topology)
    original = [np.asarray(value).copy() for value in jax.tree.leaves((state, authority))]

    # Rank3 clues to Cathy and Donald neighbor Emily's actual G1 response.
    # The final copy of Cathy's clue is independently disabled by its caller.
    actions = jnp.asarray(((40, 45, 6, 40),), jnp.int32)
    enabled = jnp.asarray(((True, True, True, False),), jnp.bool_)
    _, _, legal = boundary_inspection.acting_legal(runtime.environment, runtime.authority)
    assert legal[actions[0]].tolist() == [True] * 4
    evaluate = jax.jit(runtime.machine.evaluate_actions)
    result = evaluate(state, authority, actions, enabled)
    assert bool(result.follows[0, 2]) and not bool(result.violations[0, 2])
    assert not bool(result.capacity_overflow.any())
    assert not bool(result.unresolved.any())
    for column in range(4):
        single = evaluate(state, authority, actions[:, column:column + 1],
                          enabled[:, column:column + 1])
        for actual, expected in zip(jax.tree.leaves(result), jax.tree.leaves(single), strict=True):
            np.testing.assert_array_equal(actual[:, column:column + 1], expected)
            assert not bool(actual[0, 3])

    # Previewing a clue supplies no new observer meaning or source membership.
    for before, after in zip(original, jax.tree.leaves((runtime.state, authority)), strict=True):
        np.testing.assert_array_equal(before, after)


@pytest.mark.jax
def test_public_literal_refreshes_original_observer_meanings_without_replacing_sources():
    """Refresh the scoped meanings while keeping their original suppliers."""
    # Real P9 retains different accepted alternatives in Alice's and Emily's
    # scopes. Bob23's public Rank3 does not itself choose any particular color.
    runtime = runtime_for(5)
    runtime.reset(1)
    advance_following(runtime, GREEN_WAITING_PREFIX)
    state = runtime.state
    focus = int(state.hand_card_ids[0, 1, 3])
    assert focus == 23
    assert int(state.literal_masks[0, focus]) == 4329604
    assert int(state.ready.support_masks[0, 0, 1, 3]) == 4228
    assert int(state.ready.support_masks[0, 4, 1, 3]) == 4100
    assert int(state.ready.role_masks[0, 0, 1, 3, 0]) == 4228
    assert int(state.ready.role_masks[0, 4, 1, 3, 0]) == 4100
    authority = boundary_inspection.batch(runtime.authority)
    clue = authority_tools.decode_clue(
        state, authority, jnp.asarray((15,), jnp.int32),
        jnp.asarray((True,), jnp.bool_), runtime.topology)
    assert clue.giver.tolist() == [4]
    assert clue.target.tolist() == [1]
    assert clue.kind.tolist() == [0]
    assert clue.value.tolist() == [2]
    assert clue.identity_mask.tolist() == [31744]
    assert focus in clue.touched_card_ids[0].tolist()
    occupied = int(state.clues.count[0])
    original_hands = np.asarray(state.hand_card_ids).copy()
    original_candidates = np.asarray(state.clues.play_routes.candidate_ids[:, :, :occupied]).copy()
    original_identities = np.asarray(state.clues.play_routes.identities[:, :, :occupied]).copy()

    # This real Green message narrows the old Rank3 original to Green3. Its
    # public literal effect is required independently of the new clue's verdict.
    runtime.advance(15)
    assert_runtime_complete(runtime)
    fresh = runtime.state
    assert int(fresh.literal_masks[0, focus]) == 4096
    assert fresh.ready.grounded_masks[0, :, 1, 3].tolist() == [4096] * 5
    assert fresh.ready.support_masks[0, :, 1, 3].tolist() == [4096] * 5
    assert fresh.ready.good_touch_masks[0, :, 1, 3].tolist() == [4096] * 5
    assert fresh.ready.role_masks[0, :, 1, 3, 0].tolist() == [4096] * 5
    assert fresh.ready.ready_masks[0, :, 1, 3, 0].tolist() == [0] * 5

    # Unsupported red/yellow meanings disappear from current knowledge without
    # rewriting their original local alternatives or supplier identities.
    np.testing.assert_array_equal(fresh.hand_card_ids, original_hands)
    np.testing.assert_array_equal(
        fresh.clues.play_routes.candidate_ids[:, :, :occupied], original_candidates)
    np.testing.assert_array_equal(
        fresh.clues.play_routes.identities[:, :, :occupied], original_identities)
    assert int(state.literal_masks[0, focus]) == 4329604
    assert int(state.ready.support_masks[0, 0, 1, 3]) == 4228
    assert int(state.ready.support_masks[0, 4, 1, 3]) == 4100


def original_chains(state, observer: int, focus: int):
    """Read original immutable supplier geometry without reconstructing meanings.

    Args:
        state: Returned current tracker records from genuine selected operations.
        observer: Physical observer whose accepted local clue records are read.
        focus: Original focus card ID, independent of its current hand position.

    Returns:
        Focus identities paired with ordered original mask, role and candidate IDs.
    """
    # Current records expose originals directly; no worlds or choice products exist.
    clues = state.clues
    routes = clues.play_routes
    chains = set()
    for group in range(int(clues.count[0])):
        if not bool(clues.accepted[0, observer, group]):
            continue
        if int(clues.focus_card_ids[0, observer, group]) != focus:
            continue
        alive = np.asarray(routes.alive[0, observer, group])
        retired = np.asarray(routes.retired[0, observer, group])
        for lane in np.flatnonzero(alive & ~retired):
            masks = np.asarray(routes.stage_identity_masks[0, observer, group, lane])
            roles = np.asarray(routes.stage_roles[0, observer, group, lane])
            cards = np.asarray(routes.candidate_ids[0, observer, group, lane])
            stages = tuple(
                (int(mask), int(role), tuple(map(int, candidates[candidates >= 0])))
                for mask, role, candidates in zip(masks, roles, cards)
                if mask and role
            )
            chains.add((int(routes.identities[0, observer, group, lane]), stages))
    return chains


@pytest.mark.jax
def test_alices_fallback_resolves_on_the_original_green_supplier() -> None:
    """Clear Alice's original conditional fallback after Emily supplies G1."""
    # The exact public history creates original Emily-before-Alice G2 candidates.
    runtime = runtime_for(5)
    runtime.reset(1)
    advance_following(runtime, GREEN_WAITING_PREFIX)
    candidate = int(runtime.state.hand_card_ids[0, 0, 3])
    blocker = int(runtime.state.hand_card_ids[0, 4, 3])
    focus = int(runtime.state.hand_card_ids[0, 1, 3])
    assert bool(runtime.state.ready.condition_flags[0, 0, 0, 3])
    assert int(runtime.state.ready.role_masks[0, 0, 0, 3, 2]) == 0
    assert int(runtime.state.ready.ready_masks[0, 0, 0, 3, 2]) == 0
    assert int(runtime.state.ready.role_masks[0, 0, 4, 3, 2]) == 0
    green = [stages for identity, stages in original_chains(runtime.state, 0, focus)
             if identity == 12]
    assert len(green) == 1
    assert (1 << 11, 3, (blocker, candidate)) in green[0]

    # G1 changes the blocker slot but never establishes a blind Alice fallback duty.
    advance_following(runtime, (6,))
    assert int(runtime.state.hand_card_ids[0, 4, 2]) == blocker
    assert not bool(runtime.state.ready.condition_flags[0, 0, 0, 3])
    assert int(runtime.state.ready.role_masks[0, 0, 0, 3, 2]) == 0
    assert int(runtime.state.ready.ready_masks[0, 0, 0, 3, 2]) == 0
    assert int(runtime.state.ready.role_masks[0, 0, 4, 2, 2]) == 1 << 11
    snapshot = runtime.inspect().snapshot
    alice = snapshot["hands"][0]["cards"][3]
    assert alice["card_id"] == candidate
    assert alice["conditions"] == []
    assert snapshot["required_finesse_cards"] == []
    assert profiler_notes.format_card_note(alice) == ""
    action = next(row for row in snapshot["actions"] if row["action_id"] == 7)
    assert action["follows"] is False


@pytest.mark.jax
def test_bobs_local_chains_remain_complete_and_observer_specific() -> None:
    """Preserve Alice-only yellow and shared red chains without leaking cards."""
    # Capture original suppliers from their actual current hands, not route outputs.
    runtime = runtime_for(5)
    runtime.reset(1)
    advance_following(runtime, GREEN_WAITING_PREFIX)
    focus = int(runtime.state.hand_card_ids[0, 1, 3])
    alice = int(runtime.state.hand_card_ids[0, 0, 3])
    yellow_one = int(runtime.state.hand_card_ids[0, 1, 1])
    emily = int(runtime.state.hand_card_ids[0, 4, 3])
    assert (focus, alice, yellow_one, emily) == (23, 22, 7, 21)
    red_chain = (2, ((1 << 1, 3, (alice,)),))
    yellow_chain = (7, ((1 << 5, 1, (yellow_one,)), (1 << 6, 3, (alice,))))
    emily_hypothesis = (7, ((1 << 5, 1, (yellow_one,)), (1 << 6, 3, (emily,))))

    # Both genuine boundaries retain these local alternatives and original order.
    for before in (True, False):
        if not before:
            advance_following(runtime, (6,))
        snapshot = runtime.inspect().snapshot
        assert snapshot["observer_seat"] == (4 if before else 0)
        assert snapshot["board"]["fireworks"] == {
            "R": 1, "Y": 0, "G": 0 if before else 1, "W": 2, "B": 1,
        }
        assert snapshot["hands"][0]["cards"][3]["physical_identity"] == "R2"
        donor = snapshot["hands"][1]["cards"][1]
        assert donor["card_id"] == yellow_one
        assert donor["meanings"]["good_touch"] == ["Y1"]
        assert donor["meanings"]["play"] == ([] if before else ["Y1"])
        assert donor["ready"]["play"] == ([] if before else ["Y1"])
        dead = (1 << 0) | (1 << 15) | (1 << 16) | (1 << 20)
        dead |= 0 if before else 1 << 10
        for observer in (0, 4):
            expected = (1 << 2) | (1 << 12) | ((1 << 7) if observer == 0 else 0)
            ready = runtime.state.ready
            assert int(ready.support_masks[0, observer, 1, 3]) == expected
            assert int(ready.good_touch_masks[0, observer, 1, 3]) == expected
            assert int(ready.role_masks[0, observer, 1, 3, 0]) == expected
            assert int(ready.ready_masks[0, observer, 1, 3, 0]) == 0
            # Current support retains dead possibilities. Its entire live part
            # is exactly useful Y1, without requiring the retired joint domain.
            assert int(ready.support_masks[0, observer, 1, 1]) & ~dead == 1 << 5
            assert int(ready.good_touch_masks[0, observer, 1, 1]) == 1 << 5
            stored = {chain for chain in original_chains(runtime.state, observer, focus)
                      if chain[0] in (2, 7)}
            # Original hypotheses are not admitted scoped meanings. Alice's
            # supported Y3 uses her hidden22; Emily's retained Y3 instead tried
            # her original21 and never grants Y3 through the public Play word.
            if observer == 4 and before:
                assert emily_hypothesis in stored
                assert yellow_chain not in stored
            play = int(ready.role_masks[0, observer, 1, 3, 0])
            found = {chain for chain in stored if play & (1 << chain[0])}
            assert found == ({red_chain, yellow_chain} if observer == 0 else {red_chain})


@pytest.mark.jax
def test_prospective_clues_reuse_the_original_white_supplier_chain() -> None:
    """Use one public boundary for three previews and the original W1-to-W2 chain."""
    # Approved owner W1 replaces the old observed-only premise at this same prefix.
    runtime = runtime_for(5)
    runtime.reset(1)
    advance_following(runtime, (28, 4, 21))
    state = runtime.state
    before = runtime.inspect().snapshot
    assert runtime.state is state
    white_one = before["hands"][4]["cards"][3]["card_id"]
    white_two = before["hands"][0]["cards"][2]["card_id"]
    focus = before["hands"][2]["cards"][2]["card_id"]
    supplier = before["hands"][4]["cards"][3]
    assert supplier["meanings"]["finesse"] == ["W1"]
    assert supplier["ready"]["finesse"] == ["W1"]
    assert supplier["conditions"] == []
    actions = {row["action_id"]: row for row in before["actions"]}

    # The protected W1 adds no new value; rank one and three each add a new card.
    for action, seat, slot, original, minimum in (
        (11, 4, 3, white_one, False),
        (28, 4, 2, before["hands"][4]["cards"][2]["card_id"], True),
        (45, 2, 2, focus, True),
    ):
        clue = actions[action]
        assert clue["focus"] == [{"card_id": original, "seat": seat, "hand_slot": slot}]
        assert clue["minimum_value"] is minimum
        assert clue["good_touch"] is True
        assert clue["play_meaning"] is True
        assert clue["follows"] is True
        assert clue["violations"] is False

    # Commit the preview, then verify its retained ordered established originals.
    assert runtime.advance(45) == {"follows": True, "violations": False}
    assert_runtime_complete(runtime)
    white_chain = (17, ((1 << 15, 1, (white_one,)), (1 << 16, 1, (white_two,))))
    assert white_chain in original_chains(runtime.state, 3, focus)
    established = runtime.inspect().snapshot
    assert established["required_finesse_cards"] == [{
        "card_id": white_one, "seat": 4, "hand_slot": 3,
    }]
    advance_following(runtime, (7,))
    after = runtime.inspect().snapshot
    assert after["board"]["fireworks"]["W"] == 1
    assert not np.any(np.asarray(runtime.state.hand_card_ids) == white_one)
    alice = after["hands"][0]["cards"][2]
    assert alice["card_id"] == white_two
    assert alice["meanings"]["play"] == alice["ready"]["play"] == ["W2"]
    assert "W3" in after["hands"][2]["cards"][2]["meanings"]["play"]
