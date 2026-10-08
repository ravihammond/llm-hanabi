# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Keep Save focus identities and existing clean/Bad-Touch behavior intact."""

import jax
import jax.numpy as jnp
import pytest

from rl.conventions import h_group
from rl.conventions.h_group import game_topology
from rl.conventions.h_group import hsm_types
from rl.conventions.h_group import semantic_model
from rl.hsm_profiler import snapshot
from tests.src.rl.conventions.h_group import (
    semantic_test_fixtures as semantic_cases,
)


def _assert_two_save_survives(clue, cathy_y2: int, cathy_r2: int) -> None:
    """Keep the Save focus and positive information on its bad side touch.

    Args:
        clue: Selected-action update after the necessary bad-side-touch Save.
        cathy_y2: Original Stable Card ID of Cathy's yellow-two chop.
        cathy_r2: Original Stable Card ID of Cathy's duplicated red-two side.
    """
    # Save acceptance preserves the focused card despite the bad side touch.
    active_save = (
        (clue.next_state.route_variant_bits[0] != 0)
        & (
            clue.next_state.route_final_kind[0] & hsm_types.ROUTE_KIND_MASK
            == int(hsm_types.RouteKind.SAVE)
        )
        & (clue.next_state.route_final_kind[0] & hsm_types.SAVE_TWO_FLAG != 0)
        & (clue.next_state.route_focus_card_id[0] == cathy_y2)
    )
    assert clue.follows.tolist() == [True]
    assert clue.violations.tolist() == [False]
    assert bool(jnp.any(active_save))

    # Both touches keep positive rank-two information without promising two
    # distinct useful copies. The duplicate red two remains a supported meaning.
    state = clue.next_state
    rank_twos = jnp.uint32(sum(1 << identity for identity in (1, 6, 11, 16, 21)))
    for card_id, identity in ((cathy_y2, 6), (cathy_r2, 1)):
        active = (state.good_touch_variant_bits[0] != 0) & (
            state.good_touch_card_id[0] == card_id
        )
        masks = state.good_touch_identity_mask[0]
        assert bool(jnp.any(active))
        assert not bool(jnp.any(
            active & (state.good_touch_evidence_kind[0]
                      == int(hsm_types.EvidenceKind.STRONG_POSITIVE))
        ))
        assert bool(jnp.all(~active | ((masks != 0) & ((masks & ~rank_twos) == 0))))
        assert bool(jnp.any(active & ((masks & jnp.uint32(1 << identity)) != 0)))


@pytest.mark.jax
def test_double_chop_twos_allow_clean_and_side_bad_saves() -> None:
    """Keep both yellow-two focuses and their existing Save classifications."""
    # Compare two rank clues against the unchanged shared worked example.
    machine, authority, state = semantic_cases.double_chop_twos()
    actions = jnp.asarray([[21, 26]], dtype=jnp.int32)
    profiled = semantic_model.evaluate_actions_profiled(
        state,
        authority,
        actions,
        jnp.ones_like(actions, dtype=jnp.bool_),
        machine.topology,
    )

    # Every retained alternative names the same slot-zero focus for each Save.
    assert tuple(
        int(jnp.argmax(authority.player_hands[0, player, 0]))
        for player in (1, 2)
    ) == (6, 6)
    focus_ids = profiled.evidence.focus_card_ids[0].tolist()
    assert [{card for card in ids if card >= 0} for ids in focus_ids] == [
        {5},
        {10},
    ]
    assert [
        jnp.argwhere(state.hand_card_ids[0] == card_id).tolist()
        for card_id in (5, 10)
    ] == [[[1, 0]], [[2, 0]]]
    assert profiled.evidence.two_save_meaning.tolist() == [[True, True]]
    assert profiled.evidence.save_principle.tolist() == [[True, True]]
    assert profiled.evidence.good_touch.tolist() == [[True, False]]
    assert profiled.result.follows.tolist() == [[True, True]]
    assert profiled.result.violations.tolist() == [[False, False]]

    # The necessary bad-side-touch clue still creates a two-Save prescription.
    clue = machine.step_selected(
        state,
        authority,
        semantic_cases.after_clue(authority, next_player=1, target=2, rank=1),
        jnp.asarray([26], dtype=jnp.int32),
        jnp.asarray([True]),
        jnp.asarray([False]),
    )
    _assert_two_save_survives(
        clue, int(state.hand_card_ids[0, 2, 0]), int(state.hand_card_ids[0, 2, 1])
    )


@pytest.mark.jax
@pytest.mark.parametrize("connection_kind", ["finesse", "prompt", "established"])
@pytest.mark.parametrize("duplicate", [False, True], ids=["unique", "duplicate"])
def test_connected_chop_play_keeps_independent_save_principle(
    connection_kind, duplicate,
) -> None:
    """Protect only a unique red-three chop while retaining each connection.

    Args:
        connection_kind: Knowledge that makes red two a finesse, prompt, or play.
        duplicate: Whether Bob also holds an unclued red three on chop.
    """
    # Red one is played, Bob can finesse red two, and Cathy holds red three.
    authority = semantic_cases.authority_boundary(
        3,
        {
            0: (5, 10, 15, 20, 6),
            1: (2 if duplicate else 7, 11, 16, 21, 1),
            2: (2, 8, 12, 17, 22),
        },
        fireworks=(1, 0, 0, 0, 0),
    )
    if connection_kind != "finesse":
        # A red clue permits a Prompt; an exact identity establishes a Play.
        identities = (
            jnp.arange(25) < 5
            if connection_kind == "prompt"
            else jax.nn.one_hot(1, 25)
        )
        authority = authority.replace(
            card_knowledge=authority.card_knowledge.at[0, 1, 4].set(identities),
            colors_revealed=authority.colors_revealed.at[0, 1, 4, 0].set(1),
        )
    machine = h_group.HSM(game_topology.Topology.standard(3))
    profiled = jax.jit(
        semantic_model.evaluate_actions_profiled, static_argnames=("topology",)
    )(
        machine.initialize(authority), authority, jnp.asarray([[15]]),
        jnp.asarray([[True]]), machine.topology,
    )

    # A duplicate removes protection, not the independent connected Play meaning.
    assert profiled.result.follows.tolist() == [[True]]
    assert profiled.evidence.finesse_route.tolist() == [[connection_kind == "finesse"]]
    assert profiled.evidence.prompt_route.tolist() == [[connection_kind == "prompt"]]
    assert profiled.evidence.direct_route.tolist() == [[connection_kind == "established"]]
    assert int(profiled.evidence.meaning_identities.delayed_play[0, 0]) & 4
    assert profiled.evidence.save_principle.tolist() == [[not duplicate]]
    assert not bool(jnp.any(profiled.evidence.meaning_identities.two_save & 4))
    assert not bool(jnp.any(profiled.evidence.meaning_identities.critical_save & 4))
    assert profiled.result.capacity_overflow.tolist() == [[False]]


@pytest.mark.jax
@pytest.mark.parametrize(
    "duplicate_location", ["none", "recipient", "other", "other_chop", "hidden"],
)
def test_direct_chop_play_protection_uses_only_known_duplicates(duplicate_location):
    """Use observable copies without revealing the giver's hidden physical card.

    Args:
        duplicate_location: Another R3's position, or none for the unique control.
    """
    # Only red three remains useful, so its duplicate side has the usual exception.
    authority = semantic_cases.authority_boundary(
        3,
        {0: (7, 10, 15, 20, 6), 1: (2, 8, 12, 17, 22),
         2: (3, 11, 16, 21, 1)},
        fireworks=(2, 3, 3, 3, 3),
    )
    positions = {"recipient": (1, 1), "other": (2, 1),
                 "other_chop": (2, 0), "hidden": (0, 0)}
    if duplicate_location in positions:
        owner, slot = positions[duplicate_location]
        authority = authority.replace(
            player_hands=authority.player_hands.at[0, owner, slot].set(
                semantic_cases.card(2)
            ),
        )
    machine = h_group.HSM(game_topology.Topology.standard(3))
    profiled = jax.jit(
        semantic_model.evaluate_actions_profiled, static_argnames=("topology",)
    )(
        machine.initialize(authority), authority, jnp.asarray([[22]]),
        jnp.asarray([[True]]), machine.topology,
    )

    # Unclued duplicates leave the focus valid but remove its Play protection.
    protected = duplicate_location in ("none", "hidden")
    assert profiled.evidence.save_principle.tolist() == [[protected]]
    assert profiled.evidence.focus_bad_touch.tolist() == [[False]]
    assert profiled.evidence.direct_route.tolist() == [[True]]
    assert int(profiled.evidence.meaning_identities.immediate_play[0, 0]) & 4
    assert profiled.result.capacity_overflow.tolist() == [[False]]
    assert profiled.result.follows.tolist() == [[True]]
    if protected:
        # Both physical deals leave Alice unsure whether her own card is R3.
        grounded = int(profiled.evidence.card_note_masks[
            0, 0, 0, hsm_types.CardNoteKind.GROUNDED
        ])
        assert grounded & 4 and grounded != 4


def _playable_chop_with_known_trash():
    """Arrange a playable red chop beside unknown and known trash.

    Returns:
        The two-player HSM, authority boundary, and initialized convention state.
    """
    # Bob can discard his known Y1, but his playable R2 still deserves protection.
    authority = semantic_cases.authority_boundary(
        2,
        {0: (8, 12, 17, 22, 9), 1: (1, 0, 5, 12, 18)},
        fireworks=(1, 1, 0, 0, 0),
    )
    authority = authority.replace(
        card_knowledge=authority.card_knowledge.at[0, 1, 2].set(
            jax.nn.one_hot(5, 25)
        ),
        colors_revealed=authority.colors_revealed.at[0, 1, 2, 1].set(1),
    )
    machine = h_group.HSM(game_topology.Topology.standard(2))
    return machine, authority, machine.initialize(authority)


@pytest.mark.jax
def test_chop_play_protection_survives_known_trash_and_clean_alternative() -> None:
    """Protect playable chop even with a trash discard and a cleaner clue."""
    # Inspect the same protected chop through its red and rank-two clues.
    machine, authority, state = _playable_chop_with_known_trash()
    profiled = jax.jit(
        semantic_model.evaluate_actions_profiled, static_argnames=("topology",)
    )(
        state, authority, jnp.asarray([[10, 16]]),
        jnp.asarray([[True, True]]), machine.topology,
    )

    # Red catches trash R1; the clean rank-two alternative cannot veto protection.
    assert profiled.evidence.direct_route.tolist() == [[True, True]]
    assert profiled.evidence.good_touch.tolist() == [[False, True]]
    assert profiled.evidence.save_principle.tolist() == [[True, True]]
    assert profiled.result.follows.tolist() == [[True, True]]
    assert profiled.result.violations.tolist() == [[False, False]]
    assert not bool(jnp.any(profiled.evidence.meaning_identities.two_save & 2))
    assert profiled.result.capacity_overflow.tolist() == [[False, False]]


@pytest.mark.jax
def test_save_exception_agrees_across_public_paths_without_promising_side_trash():
    """Accept the protective clue consistently while retaining only useful facts."""
    # Both action evaluators inspect the same red clue before it is selected.
    machine, authority, state = _playable_chop_with_known_trash()
    actions, legal = jnp.asarray([[10]]), jnp.asarray([[True]])
    profile = jax.jit(
        semantic_model.evaluate_actions_profiled, static_argnames=("topology",)
    )
    catalogue = jnp.arange(machine.topology.action_count)[None]
    catalogue_legal = catalogue == 10
    inspected = profile(
        state, authority, catalogue, catalogue_legal, machine.topology,
    )
    trained = jax.jit(machine.evaluate_actions)(state, authority, actions, legal)
    assert trained.follows.tolist() == [[True]]
    assert bool(inspected.result.follows[0, 10])
    assert trained.violations.tolist() == [[False]]

    # The canonical snapshot preserves raw bad touch beside independent protection.
    recorded = snapshot.project_snapshot(
        jax.tree.map(lambda value: value[0], authority), state, inspected,
        catalogue_legal[0], boundary=0,
    )
    action = recorded["actions"][10]
    assert action["action_id"] == 10
    assert action["follows"] is True
    assert action["good_touch"] is False
    assert action["save_principle"] is True
    assert action["rules"]["good_touch"] == {"follows": False, "violations": True}
    assert action["necessary_save_exception"] is True
    assert action["violations"] is False

    # Apply the clue's literal information without granting its side R1 a promise.
    after = semantic_cases.after_clue(authority, target=1, color=0, next_player=1)
    selected = jax.jit(machine.step_selected)(
        state, authority, after, actions[:, 0], legal[:, 0], jnp.asarray([False]),
    )
    assert selected.follows.tolist() == [True]
    assert selected.violations.tolist() == [False]
    assert selected.capacity_overflow.tolist() == [False]
    updated = profile(
        selected.next_state, after, jnp.asarray([[0]]), legal, machine.topology,
    )
    notes = updated.evidence.card_note_masks[0, 1]
    assert int(notes[0, hsm_types.CardNoteKind.PLAY]) & 2
    assert int(notes[1, hsm_types.CardNoteKind.GOOD_TOUCH]) == 0
    assert int(notes[1, hsm_types.CardNoteKind.PLAY]) == 0


@pytest.mark.jax
def test_trash_focus_has_no_protection_from_recipient_play_alternatives():
    """Reject chop protection when the giver sees a trash focus."""
    # Bob can imagine a useful red focus, but Alice sees his actual played R1.
    machine, authority, _ = _playable_chop_with_known_trash()
    authority = authority.replace(
        player_hands=authority.player_hands.at[0, 1, 0].set(
            semantic_cases.card(0)
        ).at[0, 1, 1].set(semantic_cases.card(1)),
    )
    profiled = jax.jit(
        semantic_model.evaluate_actions_profiled, static_argnames=("topology",)
    )(
        machine.initialize(authority), authority, jnp.asarray([[10]]),
        jnp.asarray([[True]]), machine.topology,
    )

    # A hypothetical recipient Play cannot turn the known bad focus into a Save.
    assert profiled.evidence.focus_bad_touch.tolist() == [[True]]
    assert profiled.result.follows.tolist() == [[False]]
    assert profiled.result.violations.tolist() == [[True]]
    assert profiled.evidence.save_principle.tolist() == [[False]]
    assert profiled.result.capacity_overflow.tolist() == [[False]]


@pytest.mark.jax
def test_promised_duplicate_focus_cannot_borrow_an_alternative_play_for_protection():
    """Reject chop protection for a duplicate of another hand's promised red two."""
    # Bob already knows his playable R2; Cathy's actual R2 is therefore redundant.
    authority = semantic_cases.authority_boundary(
        3,
        {0: (5, 10, 15, 20, 6), 1: (1, 7, 11, 16, 21),
         2: (1, 8, 12, 17, 22)},
        fireworks=(1, 0, 0, 0, 0),
    )
    authority = authority.replace(
        card_knowledge=authority.card_knowledge.at[0, 1, 0].set(
            jax.nn.one_hot(1, 25)
        ),
        colors_revealed=authority.colors_revealed.at[0, 1, 0, 0].set(1),
        ranks_revealed=authority.ranks_revealed.at[0, 1, 0, 1].set(1),
    )
    machine = h_group.HSM(game_topology.Topology.standard(3))
    profiled = jax.jit(
        semantic_model.evaluate_actions_profiled, static_argnames=("topology",)
    )(
        machine.initialize(authority), authority, jnp.asarray([[15]]),
        jnp.asarray([[True]]), machine.topology,
    )

    # Cathy's hypothetical R3 connection cannot protect her physically bad R2 focus.
    assert profiled.evidence.focus_bad_touch.tolist() == [[True]]
    assert profiled.result.follows.tolist() == [[False]]
    assert profiled.result.violations.tolist() == [[True]]
    assert profiled.evidence.save_principle.tolist() == [[False]]
    assert profiled.result.capacity_overflow.tolist() == [[False]]


def _alternative_protection_boundary():
    """Retain one protective clue interpretation and one duplicate-focus case.

    Returns:
        The machine, authority, and state with two live actor interpretations.
    """
    # Alice's hidden useful card might be G2 or the second R2. Bob's red clue
    # protects his R2 chop only in the interpretation where Alice holds G2.
    machine, authority, state = _playable_chop_with_known_trash()
    authority = authority.replace(
        player_hands=authority.player_hands.at[0, 0, 0].set(
            semantic_cases.card(11)
        ),
    )
    guards = state.variant_guard_masks.at[0, 2].set(
        state.variant_guard_masks[0, 0]
    )
    guards = guards.at[0, 0, 0].set(1 << 11).at[0, 2, 0].set(1 << 1)
    state = state.replace(
        variant_outer=state.variant_outer.at[0, 2].set(0),
        variant_guard_masks=guards,
        good_touch_card_id=state.good_touch_card_id.at[0, :2].set(
            state.hand_card_ids[0, 0, 0]
        ),
        good_touch_identity_mask=state.good_touch_identity_mask.at[0, :2].set(
            jnp.asarray([1 << 11, 1 << 1], dtype=jnp.uint32)
        ),
        good_touch_variant_bits=state.good_touch_variant_bits.at[0, :2].set(
            jnp.asarray([1, 4], dtype=jnp.uint32)
        ),
    )
    return machine, authority, state


@pytest.mark.jax
def test_save_exception_cannot_cross_actor_interpretations():
    """Keep a bad focus disqualifying despite another interpretation's Save."""
    # Prove each branch independently before asking the actor to retain both.
    machine, authority, mixed = _alternative_protection_boundary()
    protected = mixed.replace(variant_outer=mixed.variant_outer.at[0, 2].set(-1))
    duplicate = mixed.replace(variant_outer=mixed.variant_outer.at[0, 0].set(-1))
    profile = jax.jit(
        semantic_model.evaluate_actions_profiled, static_argnames=("topology",)
    )
    inspected = [
        profile(state, authority, jnp.asarray([[10]]), jnp.asarray([[True]]),
                machine.topology)
        for state in (protected, duplicate, mixed)
    ]

    # Protection in the G2 branch cannot excuse the R2 branch's duplicate focus.
    assert [bool(result.result.follows[0, 0]) for result in inspected] == [
        True, False, False,
    ]
    assert [bool(result.result.violations[0, 0]) for result in inspected] == [
        False, True, True,
    ]
    assert bool(inspected[0].evidence.save_principle[0, 0])
    assert not bool(inspected[1].evidence.save_principle[0, 0])
    assert bool(inspected[1].evidence.focus_bad_touch[0, 0])
    for result in inspected:
        assert result.evidence.good_touch.tolist() == [[False]]
        assert result.result.capacity_overflow.tolist() == [[False]]
