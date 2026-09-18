# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Check when a rank-two clue means Play, two Save, or both.

Build positions with known, uncertain, and unclued prerequisite cards and
inspect their clue evidence. Compare stored Play routes and recipient Save masks
when an established connection makes only some twos playable later.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import jaxmarl
import pytest

from rl import game_seed
from rl.conventions import h_group
from rl.conventions.h_group import game_topology
from rl.conventions.h_group import hsm_types
from rl.conventions.h_group import profiler_evidence
from rl.conventions.h_group import semantic_model
from rl.conventions.h_group.profiler import boundary_inspection
from rl.conventions.h_group.profiler import compilation
from rl.conventions.h_group.profiler import configuration
from tests.rl.conventions.h_group import (
    semantic_test_fixtures as semantic_cases,
)

_profile_actions = jax.jit(
    semantic_model.evaluate_actions_profiled, static_argnames=("topology",)
)


def _profile_action(
    authority: object, action_id: int, state: hsm_types.HSMState | None = None
) -> profiler_evidence.ProfiledClassification:
    """Evaluate one action with detailed evidence in a three-player game.

    Initialize the standard three-player HSM unless a state is supplied. Pass
    one valid action through the compiled profiled evaluator and return its
    classification and card-note evidence.

    Args:
        authority: One-game three-player authority state at the boundary to
            inspect.
        action_id: Environment action ID to evaluate.
        state: Existing HSM state for the boundary, or None to initialize a new
            state.

    Returns:
        The profiled classification for a single game and a single action.
    """

    # Evaluate the requested three-player action and retain its detailed connection
    # evidence.
    machine = h_group.HSM(game_topology.Topology.standard(3))
    return _profile_actions(
        machine.initialize(authority) if state is None else state,
        authority,
        jnp.asarray([[action_id]], dtype=jnp.int32),
        jnp.asarray([[True]]),
        machine.topology,
    )


def _stored_two_save_mask(authority, action_id, *, target):
    """Read accepted two-Save identities through selected advancement and notes.

    Args:
        authority: Three-player boundary before a rank-two clue.
        action_id: Canonical rank-two clue to the target.
        target: Recipient seat whose chop receives the clue.

    Returns:
        Packed two-Save identities in the giver's model of the recipient.
    """
    # Store the real clue, then inspect its meanings from the original giver.
    machine = h_group.HSM(game_topology.Topology.standard(3))
    after = semantic_cases.after_clue(authority, target=target, rank=1)
    clue = machine.step_selected(
        machine.initialize(authority), authority, after,
        jnp.asarray([action_id]), jnp.asarray([True]), jnp.asarray([False]),
    )
    assert clue.follows.tolist() == [True]
    assert clue.capacity_overflow.tolist() == [False]
    inspected = after.replace(cur_player_idx=authority.cur_player_idx)
    result = _profile_action(inspected, 0, clue.next_state)
    return int(result.evidence.card_note_masks[
        0, target, 0, int(hsm_types.CardNoteKind.TWO_SAVE)
    ])


@pytest.fixture(scope="module")
def donald_clue_states() -> tuple[hsm_types.HSMState, hsm_types.HSMState]:
    """Replay the states before and after the rank-two clue to Donald.

    Reset the five-player seed-zero game and compile its selected-step function.
    Replay actions 28, 7, 9, 4, and 14, then apply action 39 with the same
    replay state and random key.

    Returns:
        A pair containing the HSM states immediately before and after action 39.
    """

    # Replay the recorded prefix and retain the states around Donald’s rank-two clue.
    environment = jaxmarl.make("hanabi", num_agents=5)
    _, authority = environment.reset(game_seed.key_from_game_seed(0))
    machine = h_group.HSM(game_topology.Topology.standard(5))
    batched = jax.tree.map(lambda value: value[None], authority)
    state = machine.initialize(batched)
    selected_step = compilation.compile_selected_step(machine, state, batched)
    authority, before, rng = boundary_inspection.replay_prefix(
        environment,
        selected_step,
        authority,
        state,
        (28, 7, 9, 4, 14),
        game_seed.runtime_key_from_game_seed(0),
    )
    _, after, _ = boundary_inspection.replay_prefix(
        environment, selected_step, authority, before, (39,), rng
    )
    return before, after


@pytest.mark.jax
def test_established_blue_one_preserves_other_recipient_two_saves() -> None:
    """Check a rank-two clue backed by an established blue-one play.

    Inspect action 39 after the fixed five-action history. Compare its direct
    Play, Good Touch, Save checks, focus, and classification flags. Other colors
    retain recipient two-Save meanings, with one catalogue HSM call.
    """
    # Keep the established connection while checking the recipient's alternatives.
    config = configuration.parse_args(
        [
            "--inspect-boundary",
            "--preset-actions",
            "28,7,9,4,14",
            "--num-players",
            "5",
            "--seed",
            "0",
            "--turn",
            "5",
        ]
    )
    report = boundary_inspection.inspect_boundary(config)
    action = next(row for row in report.actions if row["action_id"] == 39)
    expected = {
        "focus_slot": 0,
        "follows": True,
        "violations": False,
        "capacity_overflow": False,
        "play_meaning": True,
        "prompt_route": False,
        "direct_route": True,
        "finesse_route": False,
        "five_save_meaning": False,
        "two_save_meaning": True,
        "critical_save_meaning": False,
        "good_touch": True,
        "save_principle": True,
    }

    assert {name: action[name] for name in expected} == expected
    assert report.hsm_call_count == 1


@pytest.mark.jax
def test_selected_two_clue_preserves_established_play_without_alice_save(
    donald_clue_states: tuple[hsm_types.HSMState, hsm_types.HSMState],
) -> None:
    """Check Alice's stored connection after the two clue to Donald.

    Find Alice's routes to Donald's blue-two focus after action 39. Require a
    Play through Bob's blue-one card, no two-Save flag on those focus routes,
    and no capacity overflow.

    Args:
        donald_clue_states: Fixture containing the HSM states before and after
            action 39 in the fixed seed-zero history.
    """

    # Accept Donald’s clue and inspect Alice’s established connection without inventing
    # a Save.
    before, after = donald_clue_states
    alice_membership = jnp.bitwise_or.reduce(
        jnp.where(
            after.variant_outer[0] == 0,
            jnp.uint32(1)
            << jnp.arange(after.variant_outer.shape[1], dtype=jnp.uint32),
            jnp.uint32(0),
        )
    )
    focus_routes = (
        (after.route_variant_bits[0] & alice_membership != 0)
        & (after.route_focus_card_id[0] == before.hand_card_ids[0, 3, 0])
        & (after.route_identity_mask[0] & (1 << 21) != 0)
    )
    play_routes = focus_routes & (
        after.route_final_kind[0] & hsm_types.ROUTE_KIND_MASK
        == int(hsm_types.RouteKind.PLAY)
    )
    bob_connector = jnp.any(
        after.route_candidate_card_ids[0, :, 0]
        == before.hand_card_ids[0, 1, 2],
        axis=1,
    )

    assert bool(jnp.any(play_routes & bob_connector))
    assert bool(
        jnp.any(
            play_routes
            & (
                after.route_prerequisite_kinds[0, :, 0]
                == int(hsm_types.RouteKind.PLAY)
            )
            & (after.route_prerequisite_identity_masks[0, :, 0] == 1 << 20)
        )
    )
    assert not bool(
        jnp.any(
            focus_routes
            & (after.route_final_kind[0] & hsm_types.SAVE_TWO_FLAG != 0)
        )
    )
    assert not bool(jnp.any(after.capacity_overflow))


@pytest.mark.jax
def test_collectively_known_ones_establish_delayed_play() -> None:
    """Check a delayed Play supported by jointly known ones.

    Give the actor two cards that each allow red one or yellow one in a position
    whose copy counts establish the needed red one. Preserve those uncertain
    Grounded masks while requiring an established Play without Prompt. Green
    two remains a Save through the existing double-chop exception.
    """
    # Establish the two ones jointly without making either card individually exact.
    authority = semantic_cases.authority_boundary(
        3,
        {
            0: (0, 5, 12, 17, 22),
            1: (1, 0, 0, 5, 5),
            2: (11, 12, 16, 17, 21),
        },
        fireworks=(0, 0, 0, 0, 0),
    )
    red_or_yellow_one = jax.nn.one_hot(0, 25) + jax.nn.one_hot(5, 25)
    authority = authority.replace(
        card_knowledge=authority.card_knowledge.at[0, 0, :2].set(
            red_or_yellow_one
        ),
        ranks_revealed=authority.ranks_revealed.at[0, 0, :2, 0].set(1),
    )

    profiled = _profile_action(authority, 21)

    grounded = profiled.evidence.card_note_masks[
        0, 0, :2, int(hsm_types.CardNoteKind.GROUNDED)
    ]
    assert grounded.tolist() == [(1 << 0) | (1 << 5)] * 2
    assert profiled.result.follows.tolist() == [[True]]
    assert profiled.result.violations.tolist() == [[False]]
    assert profiled.result.capacity_overflow.tolist() == [[False]]
    assert profiled.evidence.play_meaning.tolist() == [[True]]
    assert profiled.evidence.prompt_route.tolist() == [[False]]
    assert profiled.evidence.direct_route.tolist() == [[True]]
    assert profiled.evidence.two_save_meaning.tolist() == [[True]]
    assert _stored_two_save_mask(authority, 21, target=1) == 1 << 11


@pytest.mark.jax
def test_collectively_known_one_still_requires_ready_candidates() -> None:
    """Check that uncertain readiness keeps a two Save possible.

    Give two red-clued actor cards red-one-or-red-three knowledge and adjust the
    discard count to require a red one somewhere. Keep both Grounded masks
    uncertain and require the rank-two clue to retain Prompt and two-Save
    meanings.
    """

    # Keep collective rank-one knowledge while varying readiness of the actual
    # connection candidates.
    authority = semantic_cases.authority_boundary(
        3,
        {
            0: (0, 2, 8, 13, 24),
            1: (1, 0, 0, 6, 11),
            2: (16, 21, 7, 12, 17),
        },
        fireworks=(0, 0, 0, 0, 0),
    )
    red_one_or_three = jax.nn.one_hot(0, 25) + jax.nn.one_hot(2, 25)
    authority = authority.replace(
        card_knowledge=authority.card_knowledge.at[0, 0, :2].set(
            red_one_or_three
        ),
        colors_revealed=authority.colors_revealed.at[0, 0, :2, 0].set(1),
        discard_pile=authority.discard_pile.at[0, 0, 0, 2].set(1),
    )

    profiled = _profile_action(authority, 21)

    grounded = profiled.evidence.card_note_masks[
        0, 0, :2, int(hsm_types.CardNoteKind.GROUNDED)
    ]
    assert grounded.tolist() == [(1 << 0) | (1 << 2)] * 2
    assert profiled.result.follows.tolist() == [[True]]
    assert profiled.evidence.prompt_route.tolist() == [[True]]
    assert profiled.evidence.two_save_meaning.tolist() == [[True]]


@pytest.mark.jax
@pytest.mark.parametrize("owner_knows_one", [False, True])
def test_visible_connector_requires_owner_play_readiness(
    owner_knows_one: bool,
) -> None:
    """Check whether a visible connector removes its own two Save.

    Place a visible red one before the rank-two clue recipient and vary whether
    its owner knows it is a one. Require the clue to follow in both cases,
    retaining other-color Saves in both cases. Only R2 Save depends on whether
    the red-one connector is known ready.

    Args:
        owner_knows_one: Whether the connector owner knows exact red one instead
            of red one or red two.
    """
    # Only the connector owner's readiness changes between these two boundaries.
    authority = semantic_cases.authority_boundary(
        3,
        {
            0: (2, 8, 13, 18, 23),
            1: (0, 7, 12, 17, 22),
            2: (1, 6, 11, 16, 21),
        },
        fireworks=(0, 0, 0, 0, 0),
    )
    knowledge = jax.nn.one_hot(0, 25)
    if not owner_knows_one:
        knowledge += jax.nn.one_hot(1, 25)
    authority = authority.replace(
        card_knowledge=authority.card_knowledge.at[0, 1, 0].set(knowledge),
        colors_revealed=authority.colors_revealed.at[0, 1, 0, 0].set(1),
    )

    profiled = _profile_action(authority, 26)

    assert profiled.result.follows.tolist() == [[True]]
    assert profiled.result.capacity_overflow.tolist() == [[False]]
    assert profiled.evidence.two_save_meaning.tolist() == [[True]]
    rank_twos = sum(1 << identity for identity in range(1, 25, 5))
    expected = rank_twos ^ ((1 << 1) if owner_knows_one else 0)
    assert _stored_two_save_mask(authority, 26, target=2) == expected


@pytest.mark.jax
def test_unclued_finesse_candidate_preserves_two_save() -> None:
    """Check rank and color clues beside an unclued blue-one candidate.

    Put an unclued blue one in the intervening hand and a blue-two chop in the
    recipient's hand. Require the rank-two clue to be a two Save and the blue
    clue to follow as a Finesse without two Save.
    """

    # Compare rank and color clues with the unclued blue-one supplier still available.
    authority = semantic_cases.authority_boundary(
        3,
        {
            0: (3, 8, 13, 18, 23),
            1: (2, 7, 12, 17, 20),
            2: (21, 1, 6, 11, 16),
        },
        fireworks=(0, 0, 0, 0, 0),
    )

    rank_clue = _profile_action(authority, 26)
    blue_clue = _profile_action(authority, 19)

    assert rank_clue.result.follows.tolist() == [[True]]
    assert rank_clue.evidence.two_save_meaning.tolist() == [[True]]
    assert blue_clue.result.follows.tolist() == [[True]]
    assert blue_clue.evidence.finesse_route.tolist() == [[True]]
    assert blue_clue.evidence.two_save_meaning.tolist() == [[False]]


@pytest.mark.jax
@pytest.mark.parametrize("hidden_one", [0, 5], ids=["red", "yellow"])
def test_uncertain_hidden_connector_preserves_two_save(hidden_one: int) -> None:
    """Check a two Save with an uncertain hidden red-one connector.

    Give the actor one rank-clued card that could be red one or yellow one and
    vary its actual identity. Require the rank-two clue to retain two Save
    without Prompt or overflow in either deal.

    Args:
        hidden_one: Physical identity of the hidden card: zero for red one or
            five for yellow one.
    """

    # Keep the hidden red-one connector uncertain and inspect the surviving two-Save
    # meaning.
    authority = semantic_cases.authority_boundary(
        3,
        {
            0: (hidden_one, 2, 12, 17, 22),
            1: (1, 6, 11, 16, 21),
            2: (3, 8, 13, 18, 23),
        },
        fireworks=(0, 0, 0, 0, 0),
    )
    red_or_yellow_one = jax.nn.one_hot(0, 25) + jax.nn.one_hot(5, 25)
    authority = authority.replace(
        card_knowledge=authority.card_knowledge.at[0, 0, 0].set(
            red_or_yellow_one
        ),
        ranks_revealed=authority.ranks_revealed.at[0, 0, 0, 0].set(1),
    )

    profiled = _profile_action(authority, 21)

    assert profiled.result.follows.tolist() == [[True]]
    assert profiled.result.capacity_overflow.tolist() == [[False]]
    assert profiled.evidence.two_save_meaning.tolist() == [[True]]
    assert profiled.evidence.prompt_route.tolist() == [[False]]


@pytest.mark.jax
def test_delayed_play_preserves_other_recipient_save_identities() -> None:
    """Check that a delayed red-two Play keeps the other two Saves.

    Give the actor exact red-one knowledge and apply a rank-two clue to the next
    player. Keep every two in the focus's Grounded mask, with only red two
    marked Play and the remaining twos marked two Save.
    """

    # Install the delayed red-two Play and retain the recipient’s other rank-two Save
    # identities.
    authority = semantic_cases.authority_boundary(
        3,
        {
            0: (0, 2, 3, 14, 19),
            1: (1, 24, 23, 22, 20),
            2: (7, 8, 12, 13, 17),
        },
        fireworks=(0, 0, 0, 0, 0),
    )
    authority = authority.replace(
        card_knowledge=authority.card_knowledge.at[0, 0, 0].set(
            jax.nn.one_hot(0, 25)
        ),
        ranks_revealed=authority.ranks_revealed.at[0, 0, 0, 0].set(1),
    )
    machine = h_group.HSM(game_topology.Topology.standard(3))
    after = semantic_cases.after_clue(authority, target=1, rank=1)
    update = machine.step_selected(
        machine.initialize(authority),
        authority,
        after,
        jnp.asarray([21], dtype=jnp.int32),
        jnp.asarray([True]),
        jnp.asarray([False]),
    )

    profiled = _profile_action(after, 5, update.next_state)

    bob_focus = profiled.evidence.card_note_masks[0, 1, 0]
    rank_twos = sum(1 << identity for identity in (1, 6, 11, 16, 21))
    red_two = 1 << 1
    assert update.follows.tolist() == [True]
    assert update.capacity_overflow.tolist() == [False]
    assert int(bob_focus[int(hsm_types.CardNoteKind.GROUNDED)]) == rank_twos
    assert int(bob_focus[int(hsm_types.CardNoteKind.PLAY)]) == red_two
    assert (
        int(bob_focus[int(hsm_types.CardNoteKind.TWO_SAVE)])
        == rank_twos ^ red_two
    )
