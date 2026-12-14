"""Preserve an observer's knowledge across physically distinct hidden deals."""

import jax.numpy as jnp
import pytest

from rl.conventions.h_group import authority
from rl.conventions.h_group.game_topology import Topology
from rl.conventions.h_group.hsm_types import CardNoteKind
from tests.src.rl.conventions.h_group import (
    clue_rule_test_support, deferred_blue_test_support, scenario_support)
from tests.src.rl.hsm_profiler.profiler_generation_test_support import catalogue_for


def _assert_clue_geometry(game, action, expected):
    """Check the real cyclic recipient and touched originals before a clue.

    Args:
        game: Genuine authority and returned tracker before the selected clue.
        action: Environment clue action to decode through production.
        expected: Giver, recipient, kind, value and touched original IDs.
    """
    # A clue number depends on its giver. Read the actual public decoder so a
    # plausible label cannot hide a different recipient or an illegal request.
    _, _, masks = scenario_support._actor_inputs(game.authority, game.environment)
    actions = jnp.asarray([action], jnp.int32)
    clue = authority.decode_clue(game.state, game.authority, actions,
        masks[actions].astype(jnp.bool_), Topology.standard(5))
    assert clue.active.tolist() == [True]
    touched = [original for original in clue.touched_card_ids[0].tolist() if original >= 0]
    assert (int(clue.giver[0]), int(clue.target[0]), int(clue.kind[0]),
            int(clue.value[0]), touched) == expected


def _donald_after_original_red_waits(hidden_identity):
    """Reach Donald's actual turn without showing him his own original color.

    Args:
        hidden_identity: R1 or Y1 held by Donald's original last card15.

    Returns:
        Genuine selected history preserving the source's original R1 response.
    """
    # Source conditional_finesse_lifecycle325 changes Donald's original15 only.
    # Bob's Y1 is the negative candidate. His accepted Two Save permits a
    # trusted pass; Cathy's later public departure removes her original R1.
    # The same reserved R2 replacement is visible to Donald in both worlds.
    game = scenario_support.Scenario(5, {
        0: (6, 11, 16, 21), 1: (7, 12, 17, 5),
        2: (8, 13, 18, 0), 3: (9, 14, 19, hidden_identity),
        4: (1, 22, 23, 24),
    }, draws=(1,))
    for turn, action in enumerate((23, 44, 3)):
        if turn == 0:
            _assert_clue_geometry(game, action, (0, 4, 0, 0, [16]))
        if turn == 1:
            _assert_clue_geometry(game, action, (1, 0, 1, 1, [0, 1, 2, 3]))
        update = game.advance(action)
        assert update.capacity_overflow.tolist() == update.unresolved.tolist() == [False]
        if turn == 0:
            assert update.follows.tolist() == [True]
            assert update.violations.tolist() == [False]
            assert bool(game.state.clues.accepted[0, 3, 0])
            originals = game.state.clues.play_routes.candidate_ids[0, 3, 0]
            assert bool((originals == 15).any())
        if turn == 1:
            assert update.follows.tolist() == [True]
            assert update.violations.tolist() == [False]
            saves = game.state.clues.save_routes
            assert bool((saves.alive[0, 3, 1] & (saves.kinds[0, 3, 1] == 4)).any())
    assert int(game.authority.cur_player_idx[0].argmax()) == 3
    assert int(game.state.hand_card_ids[0, 3, 3]) == 15
    assert int(game.authority.player_hands[0, 3, 3].argmax()) == hidden_identity
    assert not bool((game.state.hand_card_ids == 11).any())
    assert int(game.state.revealed_identities[0, 11]) == 0
    assert int(game.state.hand_card_ids[0, 2, 3]) == 20
    assert int(game.authority.player_hands[0, 2, 3].argmax()) == 1
    assert int(game.state.ready.ready_masks[0, 3, 3, 3, 2]) == 1, (
        f"Donald hidden identity {hidden_identity} must retain the original R1 response")
    return game


def _profile_actual_card_requests(game):
    """Inspect the eight real card requests through canonical profiler outputs.

    Args:
        game: Genuine current authority with its returned convention tracker.

    Returns:
        Actual card decisions, independent rule columns and boundary diagnostics.
    """
    # The real environment owns legality. Unrequested clue columns stay disabled
    # so the observer comparison does not calculate an unrelated clue catalogue.
    _, _, legal = scenario_support._actor_inputs(game.authority, game.environment)
    legal = legal.astype(jnp.bool_).at[8:].set(False)
    return catalogue_for(5)(game.state, game.authority, legal[None])


@pytest.mark.jax
def test_donalds_same_visible_waits_cannot_reveal_his_hidden_red_or_yellow_one():
    """Require the original R1 response equally under both hidden physical colors."""
    # Source conditional_finesse_lifecycle325 retains both original R1/Y1
    # controls. The same accepted clues and public departure earn the response.
    observations = []
    games = [_donald_after_original_red_waits(identity) for identity in (0, 5)]
    for game in games:
        result = game.evaluate(tuple(range(8)))
        assert result.follows.tolist() == [[False] * 7 + [True]]
        assert result.violations.tolist() == [[True] * 7 + [False]]
        assert result.capacity_overflow.tolist() == result.unresolved.tolist() == [[False] * 8]
        profile = _profile_actual_card_requests(game)
        evidence = profile.evidence
        assert profile.result.follows[:, :8].tolist() == result.follows.tolist()
        assert profile.result.violations[:, :8].tolist() == result.violations.tolist()
        assert bool(evidence.completeness.boundary.card_notes.all())
        assert bool(evidence.completeness.boundary.ready.all())
        assert int(evidence.card_note_masks[0, 3, 3, CardNoteKind.FINESSE]) == 1
        assert int(evidence.ready_masks[0, 3, 3, 2]) == 1
        assert evidence.required_finesse_card_ids.tolist() == [[-1, -1, -1, 15]]
        observations.append((evidence.card_note_masks[0, 3].tolist(),
            evidence.ready_masks[0, 3].tolist(), evidence.rule_violations[:, :8].tolist(),
            evidence.required_finesse_card_ids.tolist(),
            evidence.prioritized_finesse_card_id.tolist()))
    assert observations[0] == observations[1]


@pytest.mark.jax
def test_cathys_hidden_white_or_blue_three_preserves_the_same_original_blue_inference():
    """Keep Cathy's full conclusions equal under both original W3/B3 controls."""
    # Swap only Cathy's untouched original11 with an undrawn copy. Bob's real
    # B2 precedes Emily's blind B3 before Alice returns to her original B4.
    observations = []
    for identity in (17, 22):
        game, originals = deferred_blue_test_support.blue_three_before_intervening_observers(
            cathy_identity=identity, mark_observers=False)
        assert int(game.authority.cur_player_idx[0].argmax()) == 2
        assert int(game.state.hand_card_ids[0, 2, 3]) == 11
        assert int(game.authority.player_hands[0, 2, 3].argmax()) == identity
        assert int(game.state.literal_masks[0, 11]) == (1 << 25) - 1
        assert not bool(game.state.literal_positive[0, 11])
        assert int(game.state.hand_card_ids[0, 4, 3]) == originals.blind
        # Alice sees the extra B3 only in its physical counterfactual. Cathy's
        # own hidden scope must retain the same conditional window in both.
        routes = game.state.clues.play_routes
        matching = (routes.stage_identity_masks[0, 0] == 1 << 22)
        matching &= routes.alive[0, 0, ..., None] & (routes.stage_roles[0, 0] == 3)
        matching = matching.any(axis=(-1, -2))
        matching &= game.state.clues.focus_card_ids[0, 0] == originals.focus
        group = matching.tolist().index(True)
        stages = routes.stage_identity_masks[0, 0, group] == 1 << 22
        candidates = routes.candidate_ids[0, 0, group]
        assert bool((stages & routes.conditional[0, 0, group]).any()) is (identity == 22)
        assert bool((stages[..., None] & (candidates == 20)).any())
        assert bool((stages[..., None] & (candidates == 11)).any()) is (identity == 22)

        # Playing another owner's B2 does not choose Emily's B3 for Cathy.
        # Canonical notes and the actual clue verdict cannot read her hidden face.
        _assert_clue_geometry(game, 31, (2, 3, 1, 3, [12, 13, 14, 15]))
        verdict, diagnostic = clue_rule_test_support.inspect_clue(game, 31)
        assert verdict.capacity_overflow.tolist() == verdict.unresolved.tolist() == [False]
        profile = _profile_actual_card_requests(game)
        evidence = profile.evidence
        assert bool(evidence.completeness.boundary.card_notes.all())
        assert bool(evidence.completeness.boundary.ready.all())
        assert int(evidence.card_note_masks[0, 4, 3, CardNoteKind.FINESSE]) == 0
        assert int(evidence.ready_masks[0, 4, 3, 2]) == 0
        assert not bool(profile.result.capacity_overflow.any())
        assert not bool(profile.result.unresolved.any())
        observations.append((evidence.card_note_masks.tolist(), evidence.ready_masks.tolist(),
            evidence.required_finesse_card_ids.tolist(), verdict.follows.tolist(),
            verdict.violations.tolist(), diagnostic.facts.tolist()))
    assert observations[0] == observations[1]
