"""Keep receiver play permissions separate from a Save's physical side promises."""

import jax
import jax.numpy as jnp
import pytest

from rl.conventions.h_group import action_diagnostics, card_rules
from rl.conventions.h_group.game_topology import Topology
from rl.conventions.h_group.hsm_types import CardNoteKind
from tests.src.rl.conventions.h_group import (
    clue_rule_test_support, retained_clue_test_support, scenario_support,
)


def _public_playable_blue_two_before_the_original_save():
    """Build the original Green1/White1/Blue1 board through actual card plays.

    Returns:
        Genuine Alice boundary with both original Y2 Chops and Cathy's R2/B2.
    """
    # Rank4 setup preserves the original side's R2/B2. The source's known
    # initial Ones are component unaries, consistent with every observed clue.
    game = clue_rule_test_support.double_chop_boundary(
        draws=(2, 7, 12, 17, 22, 3, 8, 13, 18),
        preparation_clues=(23, 23), initial_side_word=2097154)
    known = jax.nn.one_hot(jnp.asarray((10, 15, 20)), 25,
                           dtype=game.authority.card_knowledge.dtype)
    game.authority = game.authority.replace(card_knowledge=
        game.authority.card_knowledge.at[0, 0, 2:5].set(known))
    game.state = game.state.replace(literal_masks=
        game.state.literal_masks.at[0, 2:5].set(
            jnp.asarray((1024, 32768, 1048576), jnp.uint32)))
    retained_clue_test_support.refresh(game)

    # Alice genuinely plays each known One. Bob and Cathy discard other
    # originals, preserving both Y2 Chops, the R2 donor and the ambiguous side.
    for original in (2, 3, 4):
        assert int(game.state.hand_card_ids[0, 0, 2]) == original
        preview = game.evaluate((7,))
        assert preview.follows.tolist() == [[True]]
        selected = game.advance(7)
        for name in ("follows", "violations", "capacity_overflow", "unresolved"):
            assert getattr(selected, name).tolist() == getattr(preview, name)[:, 0].tolist()
        for action in (2, 2):
            filler = game.advance(action)
            assert filler.capacity_overflow.tolist() == filler.unresolved.tolist() == [False]
        assert game.state.hand_card_ids[0, 1, :2].tolist() == [5, 6]
        assert game.state.hand_card_ids[0, 2, :2].tolist() == [10, 11]
    assert game.authority.fireworks.sum(-1).tolist() == [[0, 0, 1, 1, 1]]
    assert int(game.state.literal_masks[0, 11]) == 2097154
    return game


def _actual_protective_rank_two_before_cathys_response():
    """Accept the necessary Save before reading the receiver's own decision.

    Returns:
        Actual Cathy boundary with the accepted original protective clue.
    """
    # The giver sees the duplicate side. Save Principle preserves the necessary
    # protection without making the side's possible B2 unconditionally useful.
    game = _public_playable_blue_two_before_the_original_save()
    preview, diagnostic = clue_rule_test_support.inspect_clue(game, 26)
    facts = dict(zip(action_diagnostics.ACTION_FACT_NAMES, diagnostic.facts[0].tolist()))
    assert not facts["good_touch"]
    assert facts["save_principle"] and facts["necessary_save_exception"]
    assert preview.follows.tolist() == [True]
    assert preview.violations.tolist() == [False]
    selected = game.advance(26)
    for name in ("follows", "violations", "capacity_overflow", "unresolved"):
        assert getattr(selected, name).tolist() == getattr(preview, name).tolist()
    assert selected.capacity_overflow.tolist() == selected.unresolved.tolist() == [False]
    filler = game.advance(2)
    assert filler.capacity_overflow.tolist() == filler.unresolved.tolist() == [False]
    assert int(game.authority.cur_player_idx[0].argmax()) == 2
    return game


@pytest.mark.jax
def test_necessary_save_preserves_the_receivers_mistaken_good_touch_play():
    """Accept Cathy's ordinary Blue2 reading before revealing the actual Red2."""
    # Blue2 is playable, but the necessary Save permits a duplicated R2 side.
    # Cathy retains both physical identities without a useful-copy promise,
    # while her receiver interpretation still regards the Blue2 as useful.
    game = _actual_protective_rank_two_before_cathys_response()
    assert int(game.authority.player_hands[0, 2, 1].argmax()) == 1
    assert int(game.authority.fireworks[0, 0].sum()) == 0
    assert int(game.authority.fireworks[0, 4].sum()) == 1
    assert int(game.state.literal_masks[0, 11]) == 2097154
    assert int(game.state.ready.support_masks[0, 2, 2, 1]) == 2097154
    group = int(game.state.clues.count[0]) - 1
    assert int(game.state.clues.save_routes.masks[0, 2, group]) & (1 << 6)
    assert int(game.state.clues.touch_masks[0, 2, group, 1]) == 0
    assert int(game.state.clues.touch_strength[0, 2, group, 1]) == 0
    assert not bool(game.state.clues.touch_dependencies[0, 2, group, 1].any())
    report = game.inspect_cards()
    assert int(report.card_note_masks[0, 2, 1, CardNoteKind.DUPLICATED]) == 2
    assert int(report.card_note_masks[0, 2, 1, CardNoteKind.GOOD_TOUCH]) == 1 << 21
    _, _, legal = scenario_support._actor_inputs(game.authority, game.environment)
    facts = card_rules.prepare_plays(game.state, game.authority,
        jnp.asarray(((6,),), jnp.int32), legal[6].reshape((1, 1)), Topology.standard(3))
    assert facts.good_playable.tolist() == [[True]]
    preview = game.evaluate((6,))
    assert preview.follows.tolist() == [[True]]
    assert preview.violations.tolist() == [[False]]

    # Public failure consumes the same original side. The Follow verdict came
    # from Cathy's knowledge and cannot be revised using the revealed identity.
    selected = game.advance(6)
    for name in ("follows", "violations", "capacity_overflow", "unresolved"):
        assert getattr(selected, name).tolist() == getattr(preview, name)[:, 0].tolist()
    assert selected.capacity_overflow.tolist() == selected.unresolved.tolist() == [False]
    assert int(game.state.revealed_identities[0, 11]) == 1
    assert not bool((game.state.hand_card_ids == 11).any())
    assert int(game.authority.fireworks[0, 0].sum()) == 0
    assert int(game.authority.life_tokens.sum()) == 2
