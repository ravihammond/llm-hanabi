"""Keep learned identity exclusions after an independent supplier becomes public."""

import jax
import jax.numpy as jnp
import pytest

from rl.conventions.h_group import authority, lifecycle
from rl.conventions.h_group.game_topology import Topology
from tests.src.rl.conventions.h_group import (
    assertion_support, deferred_blue_test_support, scenario_support,
)


def _learned_yellow_before_red_supplier_play():
    """Earn independent Rank1 meanings before Bob plays his original Red1.

    Returns:
        Genuine Bob boundary with Alice's Yellow1 learned from current evidence.
    """
    # This fixture supplied these two initial unary domains and useful-copy claims.
    # Keep its exact cards and domains, then earn the claims through real clues.
    game = scenario_support.Scenario(3, {
        0: (5, 1, 6, 11, 16), 1: (0, 2, 7, 12, 17),
        2: (10, 3, 8, 13, 18)}, draws=(0,))
    words = jnp.asarray((33, 1048577), jnp.uint32)
    allowed = ((words[:, None] >> jnp.arange(25, dtype=jnp.uint32)) & 1) != 0
    game.authority = game.authority.replace(card_knowledge=
        game.authority.card_knowledge.at[0, jnp.arange(2), 0].set(
            allowed.astype(game.authority.card_knowledge.dtype)))
    game.state = game.operations.initialize(game.authority)
    for action in (20, 12, 20):
        update = game.advance(action)
        assert update.follows.tolist() == [True]
        assert update.violations.tolist() == [False]
        assert update.capacity_overflow.tolist() == update.unresolved.tolist() == [False]

    # A legal Rank4 to Cathy returns Bob's turn without touching either original
    # Rank1. Its public literals are real; no new trusted meaning is assumed.
    clue = authority.decode_clue(
        game.state, game.authority, jnp.asarray((28,), jnp.int32),
        jnp.asarray((True,), jnp.bool_), Topology.standard(3))
    assert tuple(int(getattr(clue, name)[0]) for name in
                 ("giver", "target", "kind", "value")) == (0, 2, 1, 3)
    filler = game.advance(28)
    assert filler.capacity_overflow.tolist() == filler.unresolved.tolist() == [False]
    return game


@pytest.mark.jax
def test_played_strong_supplier_does_not_revive_excluded_actor_identity():
    """Keep Alice's learned Y1 when Bob's original R1 becomes public Trash."""
    # Source actor_raw_family188 supplies strong records and raw branch guards.
    # This counterpart instead requires actual accepted clues to earn both facts.
    scenario = _learned_yellow_before_red_supplier_play()
    assert int(scenario.authority.cur_player_idx[0].argmax()) == 1
    assert int(scenario.state.hand_card_ids[0, 0, 0]) == 0
    assert int(scenario.state.hand_card_ids[0, 1, 0]) == 5
    assert int(scenario.state.literal_masks[0, 0]) == 33
    assert int(scenario.state.ready.grounded_masks[0, 0, 0, 0]) == 33
    assert int(scenario.state.ready.support_masks[0, 0, 0, 0]) == 32
    assert int(scenario.state.ready.support_masks[0, 1, 1, 0]) == 1048577
    assert int(scenario.state.ready.good_touch_masks[0, 1, 1, 0]) == 1048577
    original_ids = scenario.state.hand_card_ids[0, 0].tolist()
    original_knowledge = scenario.authority.card_knowledge[0, 0].tolist()
    replacement = int(scenario.authority.num_cards_dealt[0])
    preview = scenario.evaluate((5,))
    assert preview.follows.tolist() == [[True]]
    assert preview.violations.tolist() == [[False]]

    # Bob's ordinary known-playable R1/B1 justifies the actual R1 play. The
    # revealing event retires his role without reviving Alice's excluded R1.
    selected = scenario.advance(5)
    for name in ("follows", "violations", "capacity_overflow", "unresolved"):
        assert getattr(selected, name).tolist() == getattr(preview, name)[:, 0].tolist()
    assert selected.capacity_overflow.tolist() == selected.unresolved.tolist() == [False]
    assert scenario.authority.fireworks.sum(axis=-1).tolist() == [[1, 0, 0, 0, 0]]
    assert int(scenario.state.revealed_identities[0, 5]) == 0
    assert scenario.state.hand_card_ids[0, 0].tolist() == original_ids
    assert scenario.authority.card_knowledge[0, 0].tolist() == original_knowledge
    assert int(scenario.state.literal_masks[0, 0]) == 33
    assert int(scenario.state.ready.grounded_masks[0, 0, 0, 0]) == 33
    assert int(scenario.state.ready.support_masks[0, 0, 0, 0]) == 32

    # The genuine replacement is another physical R1, with a new stable ID.
    # Its matching identity never grants Bob's old note or response permission.
    assert int(scenario.state.hand_card_ids[0, 1, 4]) == replacement
    assert replacement != 5
    assert int(scenario.authority.player_hands[0, 1, 4].argmax()) == 0
    assert not bool(scenario.state.literal_positive[0, replacement])
    assert int(scenario.state.literal_masks[0, replacement]) == (1 << 25) - 1
    assert scenario.state.ready.role_masks[0, :, 1, 4].tolist() == [[0] * 6] * 3
    assert scenario.state.ready.ready_masks[0, :, 1, 4].tolist() == [[0] * 3] * 3
    assert scenario.state.ready.good_touch_masks[0, :, 1, 4].tolist() == [0] * 3


@jax.jit
def _cathys_frozen_deferred_readers(state, before):
    """Read original candidates through the actual deferred-response producer.

    Args:
        state: Frozen facts immediately before the real original response.
        before: Matching genuine authority with Cathy's own hand concealed.

    Returns:
        Production observer-safe original identity words for Cathy.
    """
    # The producer sees Donald's W4, while Cathy's original11 keeps her own
    # prepared uncertainty. Its actual B3 face is never supplied to this read.
    actors = jnp.argmax(before.cur_player_idx, axis=-1)
    lookup = lifecycle._response_lookup(state, before, actors)
    lookup = jax.tree.map(lambda value: value[0], lookup)
    return lifecycle._deferred_readers(state, before, 0, 2, lookup)


def _cathys_original_blue_three_window(game, group):
    """Read stored and reader-compatible original IDs in Cathy's B3 stage.

    Args:
        game: Actual pre-response or returned post-response boundary.
        group: Original Rank4 clue whose B3 supplier window remains retained.

    Returns:
        Stored enabled IDs and their observer-safe compatible subset.
    """
    # The native conditional label and original candidates stay immutable. Only
    # a trusted response may certify which enabled original supplies this stage.
    routes = game.state.clues.play_routes
    window = routes.conditional[0, 2, group]
    window &= routes.alive[0, 2, group, :, None]
    window &= routes.stage_identity_masks[0, 2, group] == 1 << 22
    window &= routes.stage_roles[0, 2, group] == 3
    enabled = ((routes.candidate_enabled[0, 2, group, ..., None]
                >> jnp.arange(5, dtype=jnp.uint32)) & 1) != 0
    candidates = routes.candidate_ids[0, 2, group]
    stored = window[..., None] & enabled & (candidates >= 0)
    readers = _cathys_frozen_deferred_readers(game.state, game.authority)
    possible = (readers[jnp.maximum(candidates, 0)] & (1 << 22)) != 0
    return set(candidates[stored].tolist()), set(candidates[stored & possible].tolist())


def _cathys_original_blue_three_after_trusted_prerequisite():
    """Certify Bob's original B3 from its actual preceding B2 response.

    Returns:
        Actual Cathy boundary preserving the original conditional stage payload.
    """
    # Before Bob answers, Cathy legitimately retains her own hidden original11
    # beside Bob21. His real B2 response certifies Bob21, without revealing hers.
    game = deferred_blue_test_support.before_blue_two_response(
        cathy_identity=22, focus_action=46, emily_replacement=2,
        expected_minimum_value=False)
    group = int(game.state.clues.count[0]) - 1
    assert bool(game.state.clues.accepted[0, 2, group])
    stored, possible = _cathys_original_blue_three_window(game, group)
    assert {11, 21}.issubset(stored)
    assert {11, 21}.issubset(possible)
    assert any(original != 21 for original in possible)
    assert 15 not in possible
    assert int(_cathys_frozen_deferred_readers(game.state, game.authority)[15]) == 1 << 18
    original = game.state.clues.play_routes.candidate_ids[0, 2, group].tolist()
    assert int(game.state.literal_masks[0, 11]) == (1 << 25) - 1
    assert not bool(game.state.literal_positive[0, 11])
    deferred_blue_test_support._play_known_original(game, 4, 4, 21)
    assert _cathys_original_blue_three_window(game, group) == ({21}, {21})
    assert game.state.clues.play_routes.candidate_ids[0, 2, group].tolist() == original
    assert int(game.state.literal_masks[0, 11]) == (1 << 25) - 1
    assert not bool(game.state.literal_positive[0, 11])
    return game


@pytest.mark.jax
def test_established_deferred_identity_survives_another_original_blue_three_play():
    """Keep Bob's learned original B3 after Cathy's other physical B3 plays."""
    # The hidden-copy control already has a genuine shared producer.
    # Its real B1, Rank4 and original B2 response establish Bob21 in Cathy's view.
    game = _cathys_original_blue_three_after_trusted_prerequisite()
    assert int(game.authority.cur_player_idx[0].argmax()) == 2
    assert assertion_support.card_location(game.state, 21) == (1, 2)
    assert assertion_support.card_location(game.state, 11) == (2, 3)
    assert int(game.state.literal_masks[0, 21]) == (1 << 25) - 1
    assert int(game.state.ready.grounded_masks[0, 2, 1, 2]) != 1 << 22
    assert int(game.state.ready.support_masks[0, 2, 1, 2]) == 1 << 22
    assert int(game.state.ready.role_masks[0, 2, 1, 2, 2]) == 1 << 22
    assert int(game.state.ready.ready_masks[0, 2, 1, 2, 2]) == 1 << 22
    original_hands = game.state.hand_card_ids[0, 1].tolist()
    original_literal = int(game.state.literal_masks[0, 21])
    original_knowledge = game.authority.card_knowledge[0, 1].tolist()
    replacement = int(game.authority.num_cards_dealt[0])
    preview = game.evaluate((7,))

    # Cathy's public success completes Blue3, even if her own blind play was
    # untrusted. It retires Bob's useful duty, without erasing his learned face.
    selected = game.advance(7)
    for name in ("follows", "violations", "capacity_overflow", "unresolved"):
        assert getattr(selected, name).tolist() == getattr(preview, name)[:, 0].tolist()
    assert selected.capacity_overflow.tolist() == selected.unresolved.tolist() == [False]
    assert int(game.authority.fireworks[0, 4].sum()) == 3
    assert int(game.state.revealed_identities[0, 11]) == 22
    assert not bool((game.state.hand_card_ids == 11).any())
    assert game.state.hand_card_ids[0, 1].tolist() == original_hands
    assert int(game.state.literal_masks[0, 21]) == original_literal
    assert game.authority.card_knowledge[0, 1].tolist() == original_knowledge
    assert int(game.state.ready.support_masks[0, 2, 1, 2]) == 1 << 22
    assert game.state.ready.role_masks[0, 2, 1, 2].tolist() == [0] * 6
    assert game.state.ready.ready_masks[0, 2, 1, 2].tolist() == [0] * 3
    assert int(game.state.hand_card_ids[0, 2, 3]) == replacement
    assert not bool(game.state.literal_positive[0, replacement])
    assert game.state.ready.role_masks[0, :, 2, 3].tolist() == [[0] * 6] * 5
