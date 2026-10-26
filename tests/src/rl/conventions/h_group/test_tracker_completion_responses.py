"""Resolve an admitted Blue completion through actual original responses."""

import jax.numpy as jnp
import pytest

from rl.conventions.h_group import discard_rules, hsm_types
from rl.conventions.h_group.game_topology import Topology
from tests.src.rl.conventions.h_group import scenario_support


def _original_blue_completion_response_boundary(side_and_focus):
    """Build Blue3 without removing the recipient's B4/B5 alternative.

    Args:
        side_and_focus: Cathy's physical Blue side and focused identities.

    Returns:
        Genuine Bob boundary after Alice's accepted Blue completion clue.
    """
    # Alice supplies each lower Blue rank. Bob's real unmarked W4 discard ends
    # Early Game and draws his original B4; later nonresponse is genuinely allowed.
    side, focus = side_and_focus
    scenario = scenario_support.Scenario(
        3, {0: (20, 21, 22, 0, 5), 1: (18, 1, 7, 11, 16),
            2: (2, 17, side, focus, 12)}, draws=(23, 10, 15, 6))
    for turn, action in enumerate((12, 0, 20, 5, 25, 20, 5, 25, 20, 5, 25, 20)):
        assert int(scenario.authority.cur_player_idx[0].argmax()) == turn % 3
        selected = scenario.advance(action)
        assert selected.capacity_overflow.tolist() == selected.unresolved.tolist() == [False]
    assert scenario.authority.fireworks.sum(axis=-1).tolist() == [[0, 0, 0, 0, 3]]
    assert int(scenario.authority.info_tokens.sum()) == 1
    assert scenario.state.early_game.tolist() == [[False] * 3]
    assert scenario.state.hand_card_ids[0, 1].tolist() == [6, 7, 8, 9, 15]
    assert scenario.state.hand_card_ids[0, 2].tolist() == [10, 11, 12, 13, 14]
    assert not bool(scenario.state.literal_positive[0, 15])
    assert scenario.state.literal_positive[0, 12:14].tolist() == [False, False]

    # Unlike the prior isolated-B5 completion fixture, no Rank4 clue has
    # removed B4. Cathy retains the actual direct/connected focus alternatives.
    group = int(scenario.state.clues.count[0])
    clue = scenario.advance(19)
    assert clue.follows.tolist() == [True]
    assert clue.violations.tolist() == [False]
    assert clue.capacity_overflow.tolist() == clue.unresolved.tolist() == [False]
    assert int(scenario.authority.cur_player_idx[0].argmax()) == 1
    assert int(scenario.state.literal_masks[0, 13]) == 31 << 20
    bank = scenario.state.clues
    assert bool(bank.accepted[0, 2, group])
    assert int(bank.focus_card_ids[0, 2, group]) == 13
    assert int(bank.play_routes.masks[0, 2, group]) & ((1 << 23) | (1 << 24)) == (
        (1 << 23) | (1 << 24))
    return scenario


@pytest.mark.jax
@pytest.mark.parametrize("response", ("supply", "refuse", "fallback"))
def test_actual_completion_response_preserves_its_permitted_original_focus(response):
    """Keep success, violating refusal and ordinary nonresponse distinct.

    Args:
        response: Original B4 play, refusal of B5, or direct-B4 nonresponse.
    """
    # Sources conditional_side913/935/954 share one genuine admitted clue.
    # A correlated side table is retired; no response may manufacture its GT.
    cards = (24, 23) if response == "fallback" else (20, 24)
    scenario = _original_blue_completion_response_boundary(cards)
    action = 9 if response == "supply" else 0
    preview = scenario.evaluate((action,))
    assert preview.capacity_overflow.tolist() == preview.unresolved.tolist() == [[False]]
    if response != "fallback":
        assert preview.follows.tolist() == [[response == "supply"]]
        assert preview.violations.tolist() == [[response == "refuse"]]
    else:
        # The real earlier discard ended Early Game. This is a permitted
        # nonresponse, rather than learning from an unrelated rule violation.
        assert preview.follows.tolist() == [[True]]
        assert preview.violations.tolist() == [[False]]
        facts = discard_rules.prepare_discards(
            scenario.state, scenario.authority, jnp.asarray([[0]], jnp.int32),
            jnp.asarray([[True]]), Topology.standard(3))
        assert facts.required.tolist() == [[False]]
    selected = scenario.advance(action)
    for name in ("follows", "violations", "capacity_overflow", "unresolved"):
        assert getattr(selected, name).tolist() == getattr(preview, name)[:, 0].tolist()

    # Cathy now reads her own concealed focus through canonical inspection.
    # Violating refusal cannot establish its direct lower-rank alternative.
    boundary = scenario.inspect_cards()
    notes = boundary.card_note_masks[0, 2, 3]
    play = int(notes[hsm_types.CardNoteKind.PLAY])
    ready = int(scenario.state.ready.ready_masks[0, 2, 2, 3, 0])
    assert int(scenario.state.hand_card_ids[0, 2, 3]) == 13
    if response == "refuse":
        assert play & (1 << 24)
        assert play != 1 << 23
    else:
        assert play == ready == 1 << (23 if response == "fallback" else 24)
        if response == "supply":
            assert int(boundary.card_note_masks[0, 2, 2, hsm_types.CardNoteKind.GOOD_TOUCH]) == 0


@pytest.mark.jax
@pytest.mark.parametrize("side_and_focus", ((23, 24), (24, 23)))
def test_completion_preserves_reserved_copy_when_checking_side_evidence(
        side_and_focus):
    """Keep the B4 reservation while admitting only a compatible useful side.

    Args:
        side_and_focus: Actual B4/B5 side and focus, in either physical order.
    """
    # Bob's original B4 supplies the completion; Cathy's focus can still be B4.
    scenario = _original_blue_completion_response_boundary(side_and_focus)
    bank = scenario.state.clues
    group = int(bank.count[0]) - 1
    assert scenario.state.unresolved.tolist() == [False]

    # Alice sees the side. Once B4 is reserved, only a real B5 can support her
    # new useful-side promise; rejecting B4 must preserve its independent proof.
    expected_touch = 1 << 24 if side_and_focus[0] == 24 else 0
    assert int(bank.touch_masks[0, 0, group, 2]) == expected_touch
    assert int(bank.side_reserved_masks[0, 0, group, 2]) == 1 << 23
    proof = int(bank.side_reserved_dependencies[0, 0, group, 2, 0])
    assert proof & ((1 << 13) | (1 << 15)) == (1 << 13) | (1 << 15)
    assert int(bank.focus_masks[0, 0, group]) & (1 << side_and_focus[1])
