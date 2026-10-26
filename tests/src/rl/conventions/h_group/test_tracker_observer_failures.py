"""Keep ordinary observers and independent evidence beyond a failed meaning."""

from functools import partial

import jax
import jax.numpy as jnp
import pytest

from rl.conventions.h_group import authority, knowledge, provenance
from rl.conventions.h_group.game_topology import Topology
from rl.conventions.h_group.hsm_types import CardNoteKind
from tests.src.rl.conventions.h_group import clue_rule_test_support, scenario_support


_PREPARE_THREE = jax.jit(partial(knowledge.prepare_ready, topology=Topology.standard(3)))
_CONTEXT_THREE = jax.jit(partial(knowledge.prepare_context, topology=Topology.standard(3)))


def _green_and_blue_two_boundary():
    """Reach the original three-player focus through genuine public plays.

    Returns:
        Alice's real turn with Green2/Blue2 and untouched original suppliers.
    """
    # Source conditional_side473 supplies the old promises separately. Actual
    # plays earn its needed Green2/Blue2 board; unrelated R/Y/W progress is
    # omitted. The original G3 and B3 copy budgets remain unchanged.
    game = scenario_support.Scenario(3, {
        0: (0, 5, 10, 15, 20), 1: (1, 22, 13, 16, 21),
        2: (12, 22, 3, 8, 18),
    }, draws=(11, 2, 6, 16))
    for action in (7, 25, 20, 8, 9, 20, 8, 25, 20):
        selected = game.advance(action)
        assert selected.capacity_overflow.tolist() == selected.unresolved.tolist() == [False]
    assert game.authority.fireworks.sum(-1).tolist() == [[0, 0, 2, 0, 2]]
    assert int(game.authority.cur_player_idx[0].argmax()) == 0
    assert game.state.hand_card_ids[0, 1, :3].tolist() == [5, 6, 7]
    assert game.state.hand_card_ids[0, 2, :2].tolist() == [10, 11]
    return game


def _retain_original_private_promises(game):
    """Supply the source's literal pairs and observer-specific old touch inputs.

    Args:
        game: Genuine Green2/Blue2 authority before the actual Rank3 clue.
    """
    # Both literal pairs include their real physical faces. Only Bob's old
    # private Green promise says G3; other observers still allow his actual G4.
    state, bank = game.state, game.state.clues
    bits = jnp.uint32(1) << jnp.arange(25, dtype=jnp.uint32)
    # The source also supplies Bob5's R2 and Cathy's G3 as ordinary knowledge.
    # Neither unary premise supplies a positive touch or convention permission.
    for original, owner, slot, word in ((5, 1, 0, 2), (10, 2, 0, 4096)):
        state = state.replace(literal_masks=state.literal_masks.at[0, original].set(word))
        game.authority = game.authority.replace(card_knowledge=
            game.authority.card_knowledge.at[0, owner, slot].set(
                ((bits & word) != 0).astype(game.authority.card_knowledge.dtype)))
    for original, word, private, color in ((6, 12582912, 12582912, 4), (7, 12288, 4096, 2)):
        slot, group = original - 5, int(bank.count[0])
        state = state.replace(literal_masks=state.literal_masks.at[0, original].set(word),
                              literal_positive=state.literal_positive.at[0, original].set(True))
        game.authority = game.authority.replace(card_knowledge=
            game.authority.card_knowledge.at[0, 1, slot].set(
                ((bits & word) != 0).astype(game.authority.card_knowledge.dtype)),
            colors_revealed=game.authority.colors_revealed.at[0, 1, slot, color].set(1))
        words = jnp.asarray((word, private, word) if original == 6 else (0, private, 0),
                            jnp.uint32)
        bank = bank.replace(count=bank.count.at[0].add(1),
            giver=bank.giver.at[0, group].set(0), target=bank.target.at[0, group].set(1),
            kind=bank.kind.at[0, group].set(0), value=bank.value.at[0, group].set(color),
            touched_card_ids=bank.touched_card_ids.at[0, group, slot].set(original),
            accepted=bank.accepted.at[0, :, group].set(words != 0),
            touch_masks=bank.touch_masks.at[0, :, group, slot].set(words),
            touch_strength=bank.touch_strength.at[0, :, group, slot].set(
                jnp.where(words != 0, 2, 0).astype(jnp.uint8)),
            touch_dependencies=bank.touch_dependencies.at[0, :, group, slot].set(
                provenance.card_bits(jnp.int32(original))))

    # Only current native inputs enter the producer. The returned support,
    # roles, permissions and operational status are calculated by production.
    state = state.replace(clues=bank)
    prepared = _PREPARE_THREE(state, game.authority)
    assert prepared.unresolved.tolist() == [False]
    assert int(prepared.ready.support_masks[0, 1, 1, 1]) == 12582912
    # Cathy's independently known G3 duplicates Bob's private G3 without
    # erasing that supported promise or selecting his actual physical G4.
    assert int(prepared.ready.support_masks[0, 1, 1, 2]) == 4096
    assert int(prepared.ready.duplicated_masks[0, 1, 1, 2]) == 4096
    assert int(prepared.ready.good_touch_masks[0, 1, 1, 2]) == 0
    group = int(bank.count[0]) - 1
    assert bank.touch_masks[0, :, group, 2].tolist() == [0, 4096, 0]
    assert bank.touch_strength[0, :, group, 2].tolist() == [0, 2, 0]
    assert bank.accepted[0, :, group].tolist() == [False, True, False]
    assert int(game.authority.player_hands[0, 1, 2].argmax()) == 13
    assert int(prepared.ready.support_masks[0, 0, 1, 2]) == 12288
    assert int(state.literal_masks[0, 5]) == 2
    assert int(prepared.ready.grounded_masks[0, 1, 1, 0]) == 2
    assert int(prepared.ready.support_masks[0, 1, 1, 0]) == 2
    assert int(state.literal_masks[0, 10]) == 4096
    assert state.literal_positive[0, jnp.asarray((5, 10))].tolist() == [False, False]
    game.state = state.replace(ready=prepared.ready, unresolved=prepared.unresolved)


@pytest.mark.jax
def test_failed_new_focus_meanings_preserve_bobs_original_literal_possibilities():
    """Keep the possible Bob frame after an independently following clue."""
    # The old explicit promises are component premises. The incoming clue,
    # selected verdict and next observer's actual report use public operations.
    game = _green_and_blue_two_boundary()
    _retain_original_private_promises(game)
    players, actions, legal = clue_rule_test_support._clue_request(game, 27)
    clue = authority.decode_clue(game.state, game.authority, actions, legal,
                                Topology.standard(players))
    assert (int(clue.giver[0]), int(clue.target[0]), int(clue.kind[0]),
            int(clue.value[0])) == (0, 2, 1, 2)
    assert clue.touched_card_ids.tolist() == [[10, 11, -1, -1, -1]]
    preview, diagnostic = clue_rule_test_support.inspect_clue(game, 27)
    assert diagnostic.focus_card_ids.tolist() == [[10]]
    assert preview.follows.tolist() == [True]
    assert preview.violations.tolist() == [False]
    selected = game.advance(27)
    for name in ("follows", "violations", "capacity_overflow", "unresolved"):
        assert getattr(selected, name).tolist() == getattr(preview, name).tolist()
    assert selected.capacity_overflow.tolist() == selected.unresolved.tolist() == [False]
    group = int(game.state.clues.count[0]) - 1
    assert bool(game.state.clues.accepted[0, 1, group])
    assert int(game.state.clues.focus_masks[0, 1, group]) == 0
    assert int(game.state.clues.touch_masks[0, 1, group, 0]) == 0
    # An empty local interpretation set cannot reserve every identity through
    # vacuous intersection, even when another observer accepted the clue.
    assert not bool(game.state.clues.play_routes.alive[0, 1, group].any())
    assert not bool(game.state.clues.save_routes.alive[0, 1, group].any())
    assert not bool(game.state.clues.side_reserved_masks[0, 1, group].any())
    assert not bool(game.state.clues.side_reserved_dependencies[0, 1, group].any())
    assert int(game.state.ready.role_masks[0, 0, 2, 0, 0]) == 4096
    assert int(game.state.ready.good_touch_masks[0, 0, 2, 0]) == 4096

    # Bob's own possible literal frame survives losing the new G3 meaning.
    # A separate side consequence must never be mistaken for focus permission.
    context = _CONTEXT_THREE(game.state, game.authority,
                             observer_ids=jnp.asarray(((1,),), jnp.int32))
    assert bool(context.feasible[0, 0, 1])
    assert int(game.state.ready.support_masks[0, 1, 1, 1]) == 12582912
    assert int(game.state.literal_masks[0, 6]) == 12582912
    inspection = game.inspect_cards()
    assert bool(inspection.complete.card_notes.all())
    assert int(inspection.card_note_masks[0, 1, 1, CardNoteKind.GROUNDED]) == 12582912
    assert int(inspection.card_note_masks[0, 2, 0, CardNoteKind.GOOD_TOUCH]) == 0
    assert game.state.ready.role_masks[0, 1, 2, 0].tolist() == [0] * 6
