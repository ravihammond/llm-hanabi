"""Preserve independent hidden originals through trusted public discard and play."""

import jax.numpy as jnp
import pytest

from rl.conventions.h_group import discard_rules
from rl.conventions.h_group.hsm_types import CardNoteKind
from tests.src.rl.conventions.h_group import discard_history_test_support


def _assert_original_pair_stays_independent(game, word):
    """Keep each original private source word without manufactured duplication.

    Args:
        game: Actual returned boundary while Bob still holds both originals.
        word: Original weak two- or three-identity alternatives.
    """
    # Both original IDs survive Alpha's unrelated discard. Their own observer
    # must not borrow Alpha's physical sight of either concealed face.
    assert game.state.hand_card_ids[0, 1, :2].tolist() == [5, 6]
    assert game.state.literal_masks[0, 5:7].tolist() == [word, word]
    assert game.state.ready.support_masks[0, 1, 1, :2].tolist() == [word, word]
    assert game.state.ready.duplicated_masks[0, 1, 1, :2].tolist() == [0, 0]


def _assert_surviving_original_and_replacement(game, word):
    """Read the surviving original's meanings separately from its fresh R2 draw.

    Args:
        game: Actual returned boundary after Bob publicly plays original5 R1.
        word: The surviving original6's retained weak alternative word.
    """
    # R1 is now public Trash, while the original still allows its useful colors.
    # Replacement12 has a new identity and never belonged to the old source pair.
    facts = game.state.ready
    assert game.authority.fireworks.sum(-1).tolist() == [[1, 0, 0, 0, 1]]
    assert game.state.hand_card_ids[0, 1].tolist() == [6, 7, 8, 9, 12]
    assert int(game.state.revealed_identities[0, 5]) == 0
    assert int(facts.support_masks[0, 1, 1, 0]) == word
    assert int(facts.duplicated_masks[0, 1, 1, 0]) == 0
    assert int(facts.good_touch_masks[0, 1, 1, 0]) == word & ~1
    assert int(game.authority.player_hands[0, 1, 4].argmax()) == 1
    assert int(game.state.literal_masks[0, 12]) == (1 << 25) - 1
    assert not bool(game.state.literal_positive[0, 12])
    for slot in (0, 4):
        assert facts.role_masks[0, 1, 1, slot].tolist() == [0] * 6
        assert facts.ready_masks[0, 1, 1, slot].tolist() == [0] * 3
    assert int(facts.good_touch_masks[0, 1, 1, 4]) == 0
    if word == 1057:
        assert int(facts.grounded_masks[0, 1, 1, 4]) & (1 << 10)

    # Bob has just played, so select his observer only for this read. His
    # original keeps its whole word while canonical notes prefer useful colors.
    observed = game.authority.replace(cur_player_idx=jnp.asarray(
        ((0, 1),), game.authority.cur_player_idx.dtype))
    report = game.operations.inspect_cards(game.state, observed)
    assert int(facts.grounded_masks[0, 1, 1, 0]) == word
    assert bool(report.complete.card_notes[0, 1, 0].all())
    assert bool(report.complete.note_identities[0, 1, 0])
    assert int(report.card_note_masks[0, 1, 0, CardNoteKind.GROUNDED]) == word
    assert int(report.card_note_masks[0, 1, 0, CardNoteKind.TRASH]) == 1
    assert int(report.card_note_masks[0, 1, 0, CardNoteKind.GOOD_TOUCH]) == word & ~1
    assert int(report.card_note_masks[0, 1, 0, CardNoteKind.DUPLICATED]) == 0
    assert int(report.note_identities[0, 1, 0]) == word & ~1


@pytest.mark.jax
@pytest.mark.parametrize(
    "word,mixed,unrelated_strong",
    ((1025, False, False), (1025, False, True),
     (1057, False, False), (1025, True, False)),
    ids=("weak-only", "unrelated-strong", "three-identities", "different-physical-originals"),
)
def test_actual_trash_discard_and_original_play_keep_each_hidden_source_independent(
        word, mixed, unrelated_strong):
    """Keep all original discard/source controls without joint-world queries.

    Args:
        word: This fixture word1025 or the wider1057.
        mixed: The physical R1/G1 originals.
        unrelated_strong: The separate strong original R3 control.
    """
    # The genuine board and explicit prior native records precede both events.
    # A visible mixed source pair additionally permits the earlier duplicate.
    game = discard_history_test_support.independent_sources_after_public_blue_one(
        word, mixed, unrelated_strong)
    _assert_original_pair_stays_independent(game, word)
    if mixed:
        facts = discard_rules.actor_facts(game.state, game.authority)
        assert facts.known[0, 0, :2].tolist() == [True, True]
        assert game.evaluate((0, 1)).follows.tolist() == [[True, True]]
    before, groups = game.authority, int(game.state.clues.count[0])
    preview = game.evaluate((1,))
    assert preview.follows.tolist() == [[True]]
    assert preview.violations.tolist() == [[False]]
    discarded = game.advance(1)
    for name in ("follows", "violations", "capacity_overflow", "unresolved"):
        assert getattr(discarded, name).tolist() == getattr(preview, name)[:, 0].tolist()
    assert int(game.state.revealed_identities[0, 1]) == 20
    assert game.state.hand_card_ids[0, 0].tolist() == [0, 2, 3, 10, 11]
    assert int(game.authority.player_hands[0, 0, 4].argmax()) == 1
    assert jnp.array_equal(game.authority.fireworks, before.fireworks)
    assert int(game.authority.discard_pile[0, :, 4, 0].sum()) == 1
    _assert_original_pair_stays_independent(game, word)

    # Bob now really reveals and plays the first original R1. That public fact
    # can retire R1 usefulness without binding either the survivor or its draw.
    preview = game.evaluate((5,))
    assert preview.follows.tolist() == [[True]]
    played = game.advance(5)
    for name in ("follows", "violations", "capacity_overflow", "unresolved"):
        assert getattr(played, name).tolist() == getattr(preview, name)[:, 0].tolist()
    assert played.capacity_overflow.tolist() == played.unresolved.tolist() == [False]
    assert int(game.state.clues.count[0]) == groups
    _assert_surviving_original_and_replacement(game, word)
