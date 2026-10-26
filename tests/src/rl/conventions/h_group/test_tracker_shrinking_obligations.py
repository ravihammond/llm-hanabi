"""Condition original meanings before real draw and no-draw hand movement."""

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rl.conventions.h_group import discard_rules, knowledge, records
from rl.conventions.h_group.game_topology import Topology
from tests.src.rl.conventions.h_group import scenario_support
from tests.src.rl.conventions.h_group.shrinking_hand_test_support import (
    advance_complete as _advance_complete,
    exhausted_two_player_game,
)


_prepare_ready = jax.jit(partial(knowledge.prepare_ready, topology=Topology.standard(2)))


def _supply_original_focus_meanings(game):
    """Translate the archive's supplied interpretations into one current group.

    Args:
        game: Actual authority and returned tracker at Alice's original turn.

    Returns:
        The same holder and ordinal of its declared component evidence.
    """
    # The source explicitly installs its own interpretation premises. Preserve
    # that seam without pretending an actual clue admitted these two meanings.
    bank = game.state.clues
    group = int(bank.count[0])
    supplied = records.empty_play_routes(())
    supplied = records.make_play_routes(
        supplied.identities.at[:2].set(jnp.asarray((1, 4), jnp.int8)),
        supplied.alive.at[:2].set(True), supplied.stage_identity_masks,
        supplied.stage_roles, supplied.candidate_ids, supplied.conditional)
    routes = jax.tree.map(
        lambda old, new: old.at[0, 0, group].set(new), bank.play_routes, supplied)
    bank = bank.replace(
        count=bank.count.at[0].set(group + 1),
        giver=bank.giver.at[0, group].set(1),
        target=bank.target.at[0, group].set(0),
        touched_card_ids=bank.touched_card_ids.at[0, group, 0].set(0),
        focus_card_ids=bank.focus_card_ids.at[0, 0, group].set(0),
        accepted=bank.accepted.at[0, 0, group].set(True), play_routes=routes)
    game.state = game.state.replace(clues=bank)

    # Production prepares the original card facts once from those records. No
    # cached role mask or selected verdict is supplied by the fixture itself.
    prepared = _prepare_ready(game.state, game.authority)
    assert prepared.unresolved.tolist() == [False]
    game.state = game.state.replace(ready=prepared.ready, unresolved=prepared.unresolved)
    return game, group


def _original_reveal_boundary(revealed, draw):
    """Arrange both original reveals through real draw and exhausted-deck cases.

    Args:
        revealed: Original first-card identity, Red2 or Red5.
        draw: Whether a genuine replacement remains available.

    Returns:
        Actual game and the separately declared current focus-evidence group.
    """
    # Unlike the archive's three-Red2 physical hand, each arranged deal respects
    # standard copy counts. The current retained law is original-focus reveal
    # conditioning, not exact survival of a removed global interpretation guard.
    assert revealed == (4 if draw else 1)
    if draw:
        game = scenario_support.Scenario(
            2, {0: (4, 1, 1, 2, 3), 1: (0, 0, 0, 5, 5)}, draws=(20,))
    else:
        game = exhausted_two_player_game()
    return _supply_original_focus_meanings(game)


@pytest.mark.jax
@pytest.mark.parametrize(
    "action,revealed,draw",
    ((0, 1, False), (5, 4, True)), ids=("discard-without-draw", "play-with-draw"))
def test_original_focus_reveal_precedes_draw_and_no_draw_compaction(
        action, revealed, draw):
    """Keep both original event controls without restoring old guard storage.

    Args:
        action: Original canonical discard0 or play5 event.
        revealed: Original departing Red2 or Red5 identity.
        draw: Whether the genuine authority still has a replacement card.
    """
    # Source route_storage654 supplies interpretation premises directly. The
    # current equivalent retains its two original focus meanings, while a real
    # public event owns the reveal, compaction and optional replacement draw.
    game, group = _original_reveal_boundary(revealed, draw)
    before = game.state
    routes = before.clues.play_routes
    assert before.hand_card_ids[0, 0].tolist() == [0, 1, 2, 3, 4]
    assert int(before.clues.focus_card_ids[0, 0, group]) == 0
    assert routes.identities[0, 0, group, :2].tolist() == [1, 4]
    assert routes.alive[0, 0, group, :2].tolist() == [True, True]
    drawn = int(game.authority.num_cards_dealt[0]) if draw else -1
    preview = game.evaluate((action,))

    # The selected verdict uses the unchanged original hand. Only afterward may
    # the authority's departing original condition meanings and close its slot.
    selected = game.advance(action)
    for field in ("follows", "violations", "capacity_overflow", "unresolved"):
        np.testing.assert_array_equal(getattr(selected, field),
                                      getattr(preview, field)[:, 0])
    assert selected.capacity_overflow.tolist() == [False]
    assert selected.unresolved.tolist() == [False]
    assert game.state.hand_card_ids[0, 0].tolist() == [1, 2, 3, 4, drawn]
    assert int(game.state.revealed_identities[0, 0]) == revealed
    assert int(game.authority.num_cards_dealt[0]) == (drawn + 1 if draw else 50)

    # The surviving slot0 is a different original card. It cannot stand in for
    # the removed focus or rescue that focus's incompatible retained meaning.
    routes = game.state.clues.play_routes
    assert int(game.state.clues.focus_card_ids[0, 0, group]) == 0
    assert routes.alive[0, 0, group, :2].tolist() == [revealed == 1, revealed == 4]
    assert routes.retired[0, 0, group, :2].tolist() == [True, True]
    if draw:
        assert not bool(game.state.literal_positive[0, drawn])
        assert int(game.state.literal_masks[0, drawn]) == (1 << 25) - 1
    else:
        assert not np.any(np.asarray(game.authority.player_hands[0, 0, 4]))


@pytest.mark.jax
def test_actual_empty_unclued_position_cannot_become_chop():
    """Keep the empty-slot rejection after genuinely clued originals shrink."""
    # Source discard_semantics347 marks every surviving card and leaves its
    # last position empty. Here actual deck exhaustion, removal and Bob's next
    # Red clue create that geometry without changing hands or the acting seat.
    game, _ = _original_reveal_boundary(1, False)
    _advance_complete(game, (0, 10))
    assert game.state.hand_card_ids[0, 0].tolist() == [1, 2, 3, 4, -1]
    assert int(jnp.argmax(game.authority.cur_player_idx[0])) == 0
    assert int(game.authority.last_round_count[0]) == 3
    assert bool(game.authority.terminal[0])
    assert game.state.literal_positive[0, 1:5].tolist() == [True] * 4
    assert jnp.any(game.authority.colors_revealed[0, 0] != 0, axis=-1).tolist() == [
        True, True, True, True, False]

    # Public discard facts must exclude the absent original independently of
    # the action mask. With every occupied position clued, there is no Chop.
    facts = discard_rules.actor_facts(game.state, game.authority)
    assert facts.occupied.tolist() == [[True, True, True, True, False]]
    assert facts.chop.tolist() == [[False] * 5]
    raw = jax.tree.map(lambda value: value[0], game.authority)
    legal = game.environment.get_legal_moves(raw)[game.environment.agents[0]]
    assert not bool(legal[4])
    prepared = discard_rules.prepare_discards(
        game.state, game.authority, jnp.asarray([[4]], jnp.int32),
        jnp.asarray([[False]]), Topology.standard(2))
    assert prepared.chop.tolist() == [[False]]
    assert prepared.active.tolist() == [[False]]
    preview = game.evaluate((4,))
    assert preview.follows.tolist() == [[False]]
    assert preview.violations.tolist() == [[False]]

    # This genuine boundary is also terminal. The actor-facts assertions above
    # independently test the empty-slot law; public rejection alone cannot
    # distinguish that law from termination. No environment action is attempted.
    selected = game.operations.selected(
        game.state, game.authority, game.authority, jnp.asarray([4], jnp.int32),
        jnp.asarray([False]), jnp.asarray([False]))
    for field in ("follows", "violations", "capacity_overflow", "unresolved"):
        np.testing.assert_array_equal(getattr(selected, field),
                                      getattr(preview, field)[:, 0])
    for found, wanted in zip(jax.tree.leaves(selected.next_state),
                             jax.tree.leaves(game.state), strict=True):
        np.testing.assert_array_equal(found, wanted)
