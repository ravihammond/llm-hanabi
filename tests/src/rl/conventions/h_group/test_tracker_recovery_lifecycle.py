"""Keep public responses separate from withdrawn convention assumptions."""

import jax.numpy as jnp
import pytest

from rl.conventions.h_group.hsm_types import CardNoteKind
from rl.conventions.h_group import records
from tests.src.rl.conventions.h_group import (
    retained_blue_test_support, record_support, response_learning_test_support,
    retained_clue_test_support, scenario_support,
)


def _simplify_response_knowledge(game, scope):
    """Supply a simplified pre-response boundary to the public selected operation.

    Args:
        game: Actual Bob turn carrying the explicitly supplied Blue relationship.
        scope: Simplify Cathy's model of Bob or Bob's own observer scopes.
    """
    # This is a declared consumer premise, like an operational-status control.
    # The production update still judges and advances Bob's real public play.
    ready = game.state.ready
    index = (0, 2, 1) if scope == "observer" else (0, 1, slice(None))
    changes = {
        "support_masks": ready.support_masks.at[index].set(
            ready.grounded_masks[index]
        ),
        "simplified": ready.simplified.at[index].set(True),
    }
    for name in (
        "good_touch_masks", "duplicated_masks", "role_masks", "ready_masks",
        "condition_flags", "useful_copy_guaranteed", "required_masks",
    ):
        field = getattr(ready, name)
        changes[name] = field.at[index].set(jnp.zeros_like(field[index]))
    game.state = game.state.replace(ready=ready.replace(**changes))


@pytest.mark.jax
@pytest.mark.parametrize("scope", ("observer", "actor"))
def test_simplified_response_keeps_public_progress_without_selecting_finesse(scope):
    """Let a Grounded-safe play finish without attributing withdrawn duties.

    Args:
        scope: Whether the observing model or the actor required simplification.
    """
    # Bob's original B2 is literally known. The supplied original relationship
    # could identify his B3; that extra inference still requires conventions.
    game = retained_blue_test_support.before_blue_two_response()
    group = int(game.state.clues.count[0]) - 1
    assert int(game.state.literal_masks[0, 4]) == 1 << 21
    _simplify_response_knowledge(game, scope)

    result = game.advance(4)
    assert result.follows.tolist() == [True]
    assert result.violations.tolist() == [False]
    assert result.unresolved.tolist() == result.capacity_overflow.tolist() == [False]
    assert int(game.authority.fireworks[0, 4].sum()) == 2
    assert int(game.state.revealed_identities[0, 4]) == 21
    assert not bool((game.state.hand_card_ids == 4).any())

    # Public completion remains recorded in Cathy's original clue even when
    # she cannot treat this response as a choice of its later Finesse meaning.
    routes = game.state.clues.play_routes
    completed = routes.stage_identity_masks[0, 2, group] == 1 << 21
    completed &= routes.alive[0, 2, group, :, None]
    assert bool(completed.any())
    assert bool((~completed | routes.done[0, 2, group]).all())
    assert bool((~completed | (routes.fulfilled_by[0, 2, group] == 4)).all())

    inspected = game.inspect_cards()
    assert bool(inspected.complete.card_notes.all())
    assert int(inspected.card_note_masks[0, 1, 2, CardNoteKind.FINESSE]) == 0
    assert int(inspected.ready_masks[0, 1, 2, 2]) == 0
    assert int(game.state.hand_card_ids[0, 1, 2]) == 21
    assert int(game.state.hand_card_ids[0, 1, 3]) == 23
    assert int(inspected.card_note_masks[0, 1, 3, CardNoteKind.FINESSE]) == 0


@pytest.mark.jax
def test_rejected_extra_touch_cannot_remove_an_independent_play_explanation():
    """Keep an ordinary R2 response from selecting Cathy's optional R3 meaning."""
    # The genuine history supplies Alice's R2 response beside an independent
    # weak R2 touch. Cathy still allows both R3 and W3 for her original focus.
    game = response_learning_test_support.original_response_boundary("good-touch")
    assert int(game.state.hand_card_ids[0, 0, 2]) == 3
    assert int(game.state.ready.role_masks[0, 2, 2, 2, 0]) == 131076

    # Declare an incompatible later Y2 touch as a component input. Its atomic
    # rejection preserves the original R2 fact without simplifying either view.
    plan = record_support.touch_only_plan(game.state, (0, 0, 64, 0), (0, 0, 1, 0))
    state = records.insert(game.state, plan, plan.classification.follows)
    prepared = response_learning_test_support.prepare_response_notes(state, game.authority)
    game.state = state.replace(ready=prepared.ready, unresolved=prepared.unresolved)
    assert prepared.unresolved.tolist() == [False]
    assert not bool(game.state.ready.simplified[0, 0, 0])
    assert not bool(game.state.ready.simplified[0, 2, 0])
    assert int(game.state.ready.good_touch_masks[0, 2, 0, 2]) == 2

    result = game.advance(6)
    assert result.follows.tolist() == [True]
    assert result.violations.tolist() == [False]
    assert result.unresolved.tolist() == result.capacity_overflow.tolist() == [False]
    assert int(game.state.revealed_identities[0, 3]) == 1
    assert int(game.authority.fireworks[0, 0].sum()) == 2

    # Withdrawing the contradictory touch cannot revive it as evidence that
    # Alice needed Cathy's Prompt. Both original focus meanings still survive.
    assert int(game.state.hand_card_ids[0, 2, 2]) == 10
    assert int(game.state.ready.role_masks[0, 2, 2, 2, 0]) == 131076
    assert game.state.clues.play_routes.alive[0, 2, 8, :2].tolist() == [True, True]


@pytest.mark.jax
def test_prospective_clue_cannot_restore_a_withdrawn_giver_connector():
    """Keep a simplified hidden R1 from certifying a fresh off-Chop R2 clue."""
    game = scenario_support.Scenario(
        2, {0: (0, 5, 10, 15, 20), 1: (7, 1, 12, 17, 22)})
    empty = records.empty_play_routes((1, 2))
    play = records.make_play_routes(
        empty.identities.at[..., 0].set(0), empty.alive.at[..., 0].set(True),
        empty.stage_identity_masks, empty.stage_roles, empty.candidate_ids,
        empty.conditional)
    game.state, group = retained_clue_test_support.append_original_group(
        game.state, play, records.empty_save_routes((1, 2)), 0, 1, 0)
    retained_clue_test_support.refresh(game)
    assert int(game.state.ready.role_masks[0, 0, 0, 0, 0]) == 1
    assert int(game.state.ready.grounded_masks[0, 0, 0, 0]) != 1
    assert game.evaluate((10,)).follows.tolist() == [[True]]

    # Supply a boundary where Alice's own convention support was withdrawn.
    # Retain the original record for future real boundaries, but the current
    # hypothetical pass must keep that same decision across its preparation.
    ready = game.state.ready
    changes = {
        "support_masks": ready.support_masks.at[0, 0].set(
            ready.grounded_masks[0, 0]),
        "simplified": ready.simplified.at[0, 0].set(True),
    }
    for name in (
        "good_touch_masks", "duplicated_masks", "role_masks", "ready_masks",
        "condition_flags", "useful_copy_guaranteed", "required_masks",
    ):
        field = getattr(ready, name)
        changes[name] = field.at[0, 0].set(jnp.zeros_like(field[0, 0]))
    game.state = game.state.replace(ready=ready.replace(**changes))

    result = game.evaluate((10,))
    assert result.unresolved.tolist() == result.capacity_overflow.tolist() == [[False]]
    assert result.follows.tolist() == [[False]]
    assert result.violations.tolist() == [[True]]
    assert bool(game.state.clues.play_routes.alive[0, 0, group, 0])
    assert int(game.state.clues.play_routes.identities[0, 0, group, 0]) == 0
