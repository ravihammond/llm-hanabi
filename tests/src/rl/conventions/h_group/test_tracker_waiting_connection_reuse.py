"""Reuse original established Plays while admitting at most one new blind gap."""

import pytest

from rl.conventions.h_group import action_diagnostics
from rl.conventions.h_group.hsm_types import CardNoteKind
from tests.src.rl.conventions.h_group import (
    assertion_support, clue_rule_test_support, waiting_connection_test_support)


@pytest.mark.jax
@pytest.mark.parametrize("missing_rank", (2, 3, 4), ids=("before", "between", "after"))
def test_one_new_blind_card_fills_each_original_established_chain_gap(missing_rank):
    """Keep all three rank positions with actual new Fin admission.

    Args:
        missing_rank: Original Green2, Green3 or Green4 absent from prior Plays.
    """
    # The same generic producer preserves the source's literal/old-Play inputs
    # and obtains Green1 from an actual play, never a fabricated public stack.
    game, action, original = waiting_connection_test_support.level_one_gap(missing_rank)
    assert original == 15
    assert assertion_support.card_location(game.state, original) == (3, 3)
    assert not bool(game.state.literal_positive[0, original])
    preview, diagnostic = clue_rule_test_support.inspect_clue(game, action)
    assert preview.follows.tolist() == [True]
    for name, expected in (("finesse_route", True), ("prompt_route", False)):
        column = action_diagnostics.ACTION_FACT_NAMES.index(name)
        assert diagnostic.facts[..., column].tolist() == [expected]
    selected = game.advance(action)
    assert selected.follows.tolist() == [True]
    assert selected.violations.tolist() == [False]
    assert selected.capacity_overflow.tolist() == selected.unresolved.tolist() == [False]
    for name in ("follows", "violations", "capacity_overflow", "unresolved"):
        assert getattr(selected, name).tolist() == getattr(preview, name).tolist()
    assert assertion_support.card_location(game.state, original) == (3, 3)
    inspected = game.inspect_cards()
    assert bool(inspected.complete.card_notes.all())
    expected = 1 << (missing_rank + 9)
    assert int(game.state.ready.role_masks[0, 3, 3, 3, 2]) == expected
    assert int(game.state.ready.ready_masks[0, 3, 3, 3, 2]) == (
        expected if missing_rank == 2 else 0)
    # Bob sees the immediate window before his own hidden position is excluded.
    # Donald can see that card's actual B2, so his own duty is already definite.
    observed = 0 if missing_rank == 2 else expected
    assert int(inspected.card_note_masks[0, 3, 3, CardNoteKind.FINESSE]) == observed
    assert int(inspected.ready_masks[0, 3, 3, 2]) == 0
    if missing_rank == 2:
        conditional = inspected.conditional_finesses
        assert bool(((conditional.card_ids == original) & (conditional.blocker_card_ids == 7)
                     & (conditional.identity_masks == expected)).any())


@pytest.mark.jax
@pytest.mark.parametrize("excluded", ("self", "reverse", "multiple", "prompt"))
def test_level_one_rejects_each_original_unsupported_chain_extension(excluded):
    """Keep the four distinct rejected meanings and no new blind duties.

    Args:
        excluded: Original self, reverse, two-new-blind or new-Prompt exclusion.
    """
    # Each negative retains the useful G5 and its original missing Green3.
    # The specific excluded geometry must block both preview and actual learning.
    game, action, original = waiting_connection_test_support.level_one_gap(excluded=excluded)
    assert not bool(game.state.literal_positive[0, original])
    preview, diagnostic = clue_rule_test_support.inspect_clue(game, action)
    finesse = action_diagnostics.ACTION_FACT_NAMES.index("finesse_route")
    assert diagnostic.facts[..., finesse].tolist() == [False]
    assert preview.follows.tolist() == [False]
    assert preview.violations.tolist() == [True]
    selected = game.advance(action)
    for name in ("follows", "violations", "capacity_overflow", "unresolved"):
        assert getattr(selected, name).tolist() == getattr(preview, name).tolist()
    assert selected.capacity_overflow.tolist() == selected.unresolved.tolist() == [False]
    inspected = game.inspect_cards()
    assert bool(inspected.complete.card_notes.all())
    assert not bool((inspected.card_note_masks[..., CardNoteKind.FINESSE] != 0).any())
