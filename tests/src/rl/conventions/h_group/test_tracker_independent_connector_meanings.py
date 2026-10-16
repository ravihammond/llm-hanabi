"""Keep an uncertain connector beside a separately sufficient clue meaning."""

import jax.numpy as jnp
import pytest

from rl.conventions.h_group import provenance, records
from rl.conventions.h_group.game_topology import Topology
from tests.src.rl.conventions.h_group import (
    assertion_support, clue_rule_test_support, established_supplier_test_support,
    scenario_support,
)


def _weak_original_connector(game):
    """Supply the archive's weak W2/B2 touch without a named response.

    Args:
        game: Genuine public source history with Cathy's original12 still held.
    """
    # Original group3 is the actual Rank2 Cathy clue. The archive supplies only
    # its weak source evidence; public ordinals and touched originals stay real.
    public = game.state.clues
    assert int(public.touched_card_ids[0, 3, 0]) == 12
    empty = records.empty(1, Topology.standard(3))
    names = ("count", "giver", "target", "kind", "value", "touched_card_ids")
    bank = empty.replace(**{name: getattr(public, name) for name in names})
    bank = bank.replace(
        accepted=bank.accepted.at[0, :, 3].set(True),
        touch_masks=bank.touch_masks.at[0, :, 3, 0].set(jnp.uint32(2162688)),
        touch_strength=bank.touch_strength.at[0, :, 3, 0].set(jnp.uint8(1)),
        touch_dependencies=bank.touch_dependencies.at[0, :, 3, 0].set(
            provenance.card_bits(jnp.int32(12))))
    game.state = game.state.replace(clues=bank)


def _independent_explanation_boundary(known_white):
    """Produce the shared board and a real other-copy discard or held White2.

    Args:
        known_white: Independently known W2 instead of the public B3 discard.

    Returns:
        Genuine Alice turn with the archive's explicitly supplied source inputs.
    """
    # These are the same seven genuine precursor plays as the established-source
    # family. Only unused originals change: a real B3 is discarded in one case;
    # the other retains a separate original W2 after the actual Rank2 source clue.
    game = scenario_support.Scenario(
        3, {0: (0, 10, 20, 3, 22 if known_white else 7),
            1: (5, 11, 17 if known_white else 22, 8, 9),
            2: (6, 15, 21, 16 if known_white else 22, 24)},
        draws=(13, 4, 13, 18, 8, 19, 23))
    # After seven public plays Bob acts, so Cathy is his first relative target.
    history = (24, 24, 29) + (5,) * 7 + (21, 23 if known_white else 1)
    for turn, action in enumerate(history):
        selected = game.advance(action)
        assert selected.capacity_overflow.tolist() == selected.unresolved.tolist() == [False]
        if turn == 10:
            assert selected.follows.tolist() == [True]
            assert selected.violations.tolist() == [False]
    assert game.authority.fireworks.sum(-1).tolist() == [[1, 2, 2, 1, 1]]
    assert int(game.authority.discard_pile.sum()) == (0 if known_white else 1)
    if not known_white:
        assert int(game.authority.discard_pile[0, 0, 4, 2]) == 1
    assert int(game.authority.cur_player_idx[0].argmax()) == 0
    assert assertion_support.card_location(game.state, 7) == (1, 0)
    assert assertion_support.card_location(game.state, 12) == (2, 0)
    _weak_original_connector(game)
    originals, words = ((12, 13), (2162688, 65536)) if known_white else ((12,), (2162688,))
    established_supplier_test_support.declare_original_source_words(game, originals, words)
    return game


@pytest.mark.jax
@pytest.mark.parametrize(
    "known_white", (False, True), ids=("independent-critical-save", "independent-white-two"))
def test_independent_focus_explanation_keeps_the_original_connector_ambiguous(known_white):
    """Keep Cathy's uncertain identity beside Save or an independent White2.

    Args:
        known_white: Other held White2 connection, or the actual other B3 discard.
    """
    # The public Critical Save and the separate known W2 each
    # explain the incoming clue without identifying Cathy's original12.
    game = _independent_explanation_boundary(known_white)
    # A separately identified W2 now qualifies as an independent donor. Keep
    # both identities possible, but exclude duplicated W2 from useful Good Touch.
    useful = 2097152 if known_white else 2162688
    assertion_support.assert_card_facts(
        game.state, 2, 12, grounded=2162688, support=2162688, good_touch=useful)
    if known_white:
        assertion_support.assert_card_facts(game.state, 2, 13, grounded=65536)
        assert int(game.state.ready.duplicated_masks[0, 2, 2, 0]) & 65536
    preview, diagnostic = clue_rule_test_support.inspect_clue(game, 22)
    assert int(diagnostic.meaning_identities[0, 1 if known_white else 4]) & (
        131072 if known_white else 4194304)
    selected = game.advance(22)
    for name in ("follows", "violations", "capacity_overflow", "unresolved"):
        assert getattr(selected, name).tolist() == getattr(preview, name).tolist()
    assert selected.follows.tolist() == [True]
    assert selected.violations.tolist() == [False]
    assert selected.capacity_overflow.tolist() == selected.unresolved.tolist() == [False]
    assertion_support.assert_card_facts(
        game.state, 2, 12, grounded=2162688, support=2162688,
        good_touch=useful, prompt=0, finesse=0)

    # Reach Cathy through Bob's real unrelated Five clue. Her old original is
    # still playable without changing the public acting seat for inspection.
    filler = game.advance(24)
    assert filler.capacity_overflow.tolist() == filler.unresolved.tolist() == [False]
    assert int(game.authority.cur_player_idx[0].argmax()) == 2
    assert assertion_support.card_location(game.state, 12) == (2, 0)
    playable = game.evaluate((5,))
    assert playable.follows.tolist() == [[True]]
    assert playable.violations.tolist() == [[False]]
    assert playable.capacity_overflow.tolist() == playable.unresolved.tolist() == [[False]]
