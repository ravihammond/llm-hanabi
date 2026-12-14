"""Keep original conditional responders separate from their replacement cards."""

import jax
import jax.numpy as jnp
import pytest

from rl.conventions.h_group import knowledge, role_projection, scope_records
from rl.conventions.h_group.game_topology import Topology
from rl.conventions.h_group.hsm_types import CardNoteKind
from tests.src.rl.conventions.h_group import scenario_support


def _yellow_excluded_original_boundary():
    """Reach Cathy's turn after her original candidate receives a Yellow clue.

    Returns:
        Actual five-player boundary retaining Alice's original Red clue group.
    """
    # Bob and Donald hold the two visible R1 copies around Cathy's actual Y1.
    # Emily's third R1 also permits the original Red clue's direct meaning.
    # Cathy's chop is not Yellow, so Bob's clue focuses her playable Y1.
    scenario = scenario_support.Scenario(5, {
        0: (6, 11, 16, 21), 1: (7, 12, 17, 0),
        2: (13, 8, 18, 5), 3: (9, 14, 19, 0),
        4: (0, 22, 23, 24),
    })
    clue = scenario.advance(23)
    assert clue.follows.tolist() == [True]
    assert clue.violations.tolist() == [False]
    assert clue.capacity_overflow.tolist() == clue.unresolved.tolist() == [False]

    # Bob's real Yellow clue tells every observer that Cathy11 cannot be R1.
    # It changes public literal evidence without removing or replacing any card.
    excluded = scenario.advance(9)
    assert excluded.follows.tolist() == [True]
    assert excluded.violations.tolist() == [False]
    assert excluded.capacity_overflow.tolist() == excluded.unresolved.tolist() == [False]
    assert int(scenario.authority.cur_player_idx[0].argmax()) == 2
    assert scenario.state.hand_card_ids[0, 2].tolist() == [8, 9, 10, 11]
    assert int(scenario.authority.player_hands[0, 2, 3].argmax()) == 5
    assert int(scenario.state.literal_masks[0, 11]) == 31 << 5
    assert bool(scenario.state.literal_positive[0, 11])
    return scenario


@jax.jit
def _original_red_window_readers(state, authority):
    """Read Emily's original candidates through the current local-scope producer.

    Args:
        state: Retained original clue records after the genuine public events.
        authority: Matching physical state with its independent game dimension.

    Returns:
        Actual compatible local meanings and original stage-reader flags.
    """
    # The shared preparation supplies both conditional readers and local lane
    # domains. Reuse the production packet rather than testing a copied reducer.
    context = knowledge.prepare_context(state, authority, Topology.standard(5))
    scope = jax.tree.map(lambda value: value[0, 4, 4], context.inputs)
    support, proof = context.support[0, 4, 4], context.dependencies[0, 4, 4]
    sources = jax.tree.map(lambda value: value[0, 4, 4], context.sources)
    routes, saves, focus, accepted = scope_records.group_at(state.clues, 0, 4, 0)
    local = scope_records.views(routes, saves, focus, support, proof, scope)
    original = scope_records.window_readers(support, sources, scope)
    outer = scope.hidden & ~scope.owned & (scope.cards != focus)
    windows = jnp.where(outer[None], original[None], local.domains)
    readers = jnp.where(routes.conditional[..., None],
                        windows[:5, None], local.domains[:5, None])
    _, compatible, _ = role_projection._original_candidates(routes, scope.cards, readers)
    return local.possible & accepted, compatible


@pytest.mark.jax
def test_later_yellow_clue_skips_the_middle_original_conditional_candidate():
    """Permit R1 while retaining R2 after the compatible originals pass."""
    # Source conditional_finesse_lifecycle43 uses actual clues throughout. The
    # current bank keeps original positions and filters Cathy's original11
    # through its reader; the old solver erased that candidate ID from its row.
    scenario = _yellow_excluded_original_boundary()
    routes = scenario.state.clues.play_routes
    assert bool((routes.identities[0, 4, 0] == 1).any())
    lane = int((routes.identities[0, 4, 0] == 1).argmax())
    assert bool(routes.alive[0, 4, 0, lane])
    assert routes.candidate_ids[0, 4, 0, lane, 0].tolist() == [7, 11, 15, 16, -1]
    assert int(routes.candidate_enabled[0, 4, 0, lane, 0]) == 15
    assert int(routes.cursor[0, 4, 0, lane, 0]) == 1
    possible, compatible = _original_red_window_readers(scenario.state, scenario.authority)
    assert bool(possible[lane])
    assert compatible[lane, 0].tolist() == [False, False, True, False, False]

    # Cathy saves Donald's Fives, then Donald repeats Cathy's playable Yellow.
    # Both pass without changing Emily's focus or removing an original supplier.
    for action in (32, 24):
        update = scenario.advance(action)
        assert update.follows.tolist() == [True]
        assert update.violations.tolist() == [False]
        assert update.capacity_overflow.tolist() == update.unresolved.tolist() == [False]
    assert int(scenario.authority.cur_player_idx[0].argmax()) == 4
    assert scenario.state.hand_card_ids[0, 4].tolist() == [16, 17, 18, 19]
    assert int(scenario.state.clues.play_routes.cursor[0, 4, 0, lane, 0]) == 3
    possible, _ = _original_red_window_readers(scenario.state, scenario.authority)
    assert bool(possible[lane])
    inspection = scenario.inspect_cards()
    assert bool(inspection.complete.card_notes.all())
    assert int(inspection.card_note_masks[0, 4, 0, CardNoteKind.PLAY]) == 3
    assert inspection.ready_masks[0, 4, 0].tolist() == [1, 0, 0]
    assert int(inspection.card_note_masks[0, 4, 0, CardNoteKind.FINESSE]) == 0
    conditions = inspection.conditional_finesses
    assert not bool(((conditions.card_ids == 16) & (conditions.blocker_card_ids == 15)).any())
    verdict = scenario.evaluate((4,))
    assert verdict.follows.tolist() == [[True]]
    assert verdict.violations.tolist() == [[False]]
    assert verdict.capacity_overflow.tolist() == verdict.unresolved.tolist() == [[False]]


def _matching_red_draw_boundary():
    """Reach Donald's original required R1 through the source's real waiting turns.

    Returns:
        Actual five-player scenario before Donald discards original15.
    """
    # Bob's Y1 leaves one undealt R1. Cathy's first draw consumes the remaining R2,
    # so Donald's later matching draw is genuinely the other physical R1.
    scenario = scenario_support.Scenario(5, {
        0: (6, 11, 16, 21), 1: (7, 12, 17, 5),
        2: (8, 13, 18, 0), 3: (9, 14, 19, 0),
        4: (1, 22, 23, 24),
    }, draws=(1, 0))

    # Alice's accepted Red clue creates the original response window. Bob's
    # following Rank2 Save passes his candidate before Cathy reveals hers.
    clue = scenario.advance(23)
    assert clue.follows.tolist() == [True]
    assert clue.violations.tolist() == [False]
    assert clue.capacity_overflow.tolist() == clue.unresolved.tolist() == [False]
    for action in (44, 3):
        update = scenario.advance(action)
        assert update.capacity_overflow.tolist() == update.unresolved.tolist() == [False]
        if action == 44:
            assert update.follows.tolist() == [True]
            assert update.violations.tolist() == [False]
    assert int(scenario.authority.cur_player_idx[0].argmax()) == 3
    assert not bool((scenario.state.hand_card_ids == 11).any())
    assert int(scenario.state.revealed_identities[0, 11]) == 0
    assert int(scenario.state.hand_card_ids[0, 2, 3]) == 20
    assert int(scenario.authority.player_hands[0, 2, 3].argmax()) == 1
    assert int(scenario.state.ready.ready_masks[0, 3, 3, 3, 2]) == 1
    assert bool((scenario.state.clues.play_routes.candidate_ids[0, 3, 0] == 15).any())
    return scenario


@pytest.mark.jax
def test_discarded_original_finesse_does_not_pass_to_a_matching_draw():
    """Retire Donald's original R1 reply when his real replacement is also R1."""
    # Source conditional_finesse_lifecycle362 establishes its waiting window
    # through actual clues and turns. The helper may not supply cached roles.
    scenario = _matching_red_draw_boundary()
    assert scenario.state.hand_card_ids[0, 3].tolist() == [12, 13, 14, 15]
    assert int(scenario.authority.player_hands[0, 3, 3].argmax()) == 0

    # A real refusal reveals original15 and draws another physical R1. Its
    # new stable ID, rather than the shared identity, determines membership.
    refusal = scenario.advance(3)
    assert refusal.follows.tolist() == [False]
    assert refusal.violations.tolist() == [True]
    assert refusal.capacity_overflow.tolist() == refusal.unresolved.tolist() == [False]
    assert scenario.state.hand_card_ids[0, 3].tolist() == [12, 13, 14, 21]
    assert not bool((scenario.state.hand_card_ids == 15).any())
    assert int(scenario.state.revealed_identities[0, 15]) == 0
    assert int(scenario.authority.player_hands[0, 3, 3].argmax()) == 0
    assert int(scenario.state.literal_masks[0, 21]) == (1 << 25) - 1
    assert not bool(scenario.state.literal_positive[0, 21])

    # Emily's canonical card report reads the new original21 without granting
    # Donald's departed response or adding a new conditional supplier pair.
    inspection = scenario.inspect_cards()
    assert bool(inspection.complete.card_notes.all())
    assert int(inspection.card_note_masks[0, 3, 3, CardNoteKind.FINESSE]) == 0
    assert int(inspection.ready_masks[0, 3, 3, 2]) == 0
    assert not bool((inspection.conditional_finesses.card_ids == 21).any())
