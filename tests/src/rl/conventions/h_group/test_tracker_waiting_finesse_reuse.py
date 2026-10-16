"""Reuse already earned waiting suppliers without recounting blind obligations."""

import copy

import jax.numpy as jnp
import pytest

from rl.conventions.h_group import action_diagnostics
from rl.conventions.h_group.hsm_types import CardNoteKind
from tests.src.rl.conventions.h_group import (
    assertion_support, clue_rule_test_support, scenario_support,
    waiting_connection_test_support)
from tests.src.rl.hsm_profiler.profiler_generation_test_support import (
    catalogue_for, inspect_boundary)


@pytest.fixture(scope="module")
def waiting_green_two():
    """Share one real first clue without sharing mutable later scenario holders.

    Returns:
        Actual Bob turn with his original7 waiting G2 and Cathy's original11 G3.
    """
    # Only the original input G1 is supplied. The production selected clue
    # creates the G2 duty which both independent reuse cases must preserve.
    return waiting_connection_test_support.waiting_green_two()


def _finesse_originals(game, identity):
    """Read retained physical duties without counting duplicate observer rows.

    Args:
        game: Scenario carrying actual returned native clue records.
        identity: Exact original prerequisite whose geometry is compared.

    Returns:
        Distinct focus and ordered-original tuples for live Finesse stages.
    """
    # These are recorded original memberships, not a new solver or prediction.
    # A later established Play must not create another blind duty for the card.
    bank, obligations = game.state.clues, set()
    routes = bank.play_routes
    stages = routes.alive[..., None] & (routes.stage_roles == 3)
    stages &= routes.stage_identity_masks == 1 << identity
    for _, observer, group, lane, stage in jnp.argwhere(stages).tolist():
        focus = int(bank.focus_card_ids[0, observer, group])
        originals = tuple(routes.candidate_ids[0, observer, group, lane, stage].tolist())
        obligations.add((focus, originals))
    return obligations


def _assert_original_green_two_is_reused(game, focus):
    """Check the later group uses the same G2 as PlainPlay, never a new Fin.

    Args:
        game: Actual returned state after the later following clue.
        focus: Independently expected original new G4 or G5 focus.
    """
    # Every compatible new G2 stage must name the same stable supplier7. This
    # retains the source's semantic contract without old obligation-row counts.
    group = int(game.state.clues.count[0]) - 1
    bank = game.state.clues
    routes = bank.play_routes
    assert bank.focus_card_ids[0, :, group].tolist() == [focus] * 5
    stages = routes.alive[0, :, group, :, None]
    stages &= routes.stage_identity_masks[0, :, group] == 1 << 11
    assert bool(stages.any())
    assert bool(jnp.all(jnp.where(stages, routes.stage_roles[0, :, group] == 1, True)))
    candidates = routes.candidate_ids[0, :, group]
    assert bool(jnp.all(jnp.where(stages, candidates[..., 0] == 7, True)))
    assert bool(jnp.all(jnp.where(stages[..., None], candidates[..., 1:] == -1, True)))


@pytest.mark.jax
def test_later_clue_reuses_original_waiting_green_two_and_adds_only_green_four(
        waiting_green_two):
    """Preserve the earned G2, one new G4 and both waiting responses.

    Args:
        waiting_green_two: Shared genuine returned first-clue boundary.
    """
    # Replacing immutable arrays in a copied holder cannot alter the module's
    # first-clue boundary consumed by the independent reuse-only control.
    game = copy.copy(waiting_green_two)
    before = game.inspect_cards()
    finesse = CardNoteKind.FINESSE
    assert int(before.card_note_masks[0, 1, 3, finesse]) == 1 << 11
    assert int(before.ready_masks[0, 1, 3, 2]) == 0
    original_duties = _finesse_originals(game, 11)
    assert original_duties
    preview, diagnostic = clue_rule_test_support.inspect_clue(game, 42)
    assert preview.follows.tolist() == [True]
    assert diagnostic.facts[..., action_diagnostics.ACTION_FACT_NAMES.index(
        "finesse_route")].tolist() == [True]
    waiting_connection_test_support.advance_following(game, 42)
    assert assertion_support.card_location(game.state, 7) == (1, 3)
    assert _finesse_originals(game, 11) == original_duties
    _assert_original_green_two_is_reused(game, 19)
    waiting_connection_test_support.advance_following(game, 0)
    assert int(game.authority.cur_player_idx[0].argmax()) == 3
    after = game.inspect_cards()
    assert bool(after.complete.card_notes.all())
    assert int(after.card_note_masks[0, 1, 3, finesse]) == 1 << 11
    assert int(after.card_note_masks[0, 3, 3, finesse]) == 1 << 13
    assert after.ready_masks[0, (1, 3), 3, 2].tolist() == [0, 0]
    assert game.state.capacity_overflow.tolist() == [False]


@pytest.mark.jax
def test_reuse_only_clue_does_not_recount_the_original_waiting_finesse(waiting_green_two):
    """Preserve the established route and repeated-clue value controls.

    Args:
        waiting_green_two: Shared genuine returned first-clue boundary.
    """
    # G1/G2/G3 already connect Donald's original15G4. The new clue must reuse
    # original7 without presenting it as a newly discovered blind supplier.
    game = copy.copy(waiting_green_two)
    duties = _finesse_originals(game, 11)
    preview, diagnostic = clue_rule_test_support.inspect_clue(game, 36)
    assert preview.follows.tolist() == [True]
    for name, expected in (("direct_route", True), ("finesse_route", False),
                           ("minimum_value", True)):
        assert diagnostic.facts[..., action_diagnostics.ACTION_FACT_NAMES.index(
            name)].tolist() == [expected]
    waiting_connection_test_support.advance_following(game, 36)
    assert _finesse_originals(game, 11) == duties
    _assert_original_green_two_is_reused(game, 15)
    repeated, diagnostic = clue_rule_test_support.inspect_clue(game, 31)
    assert repeated.follows.tolist() == [True]
    for name in ("finesse_route", "minimum_value"):
        assert diagnostic.facts[..., action_diagnostics.ACTION_FACT_NAMES.index(
            name)].tolist() == [False]
    assert repeated.capacity_overflow.tolist() == repeated.unresolved.tolist() == [False]


@pytest.mark.jax
def test_old_green_one_finesse_cannot_license_two_new_blind_connectors():
    """Preserve the G1 reuse beside the rejected new G3/G4 meanings."""
    # The first actual clue earns Cathy's original11G1. Donald's clued G2 and
    # that old duty leave two new blind gaps, which Level1 must still reject.
    game = waiting_connection_test_support.old_green_one_without_two_more_blinds()
    assert assertion_support.card_location(game.state, 11) == (2, 3)
    before = game.inspect_cards()
    assert int(before.card_note_masks[0, 2, 3, CardNoteKind.FINESSE]) == 1 << 10
    preview, diagnostic = clue_rule_test_support.inspect_clue(game, 42)
    assert preview.follows.tolist() == [False]
    assert preview.violations.tolist() == [True]
    finesse = action_diagnostics.ACTION_FACT_NAMES.index("finesse_route")
    assert diagnostic.facts[..., finesse].tolist() == [False]
    selected = game.advance(42)
    for name in ("follows", "violations", "capacity_overflow", "unresolved"):
        assert getattr(selected, name).tolist() == getattr(preview, name).tolist()
    assert selected.capacity_overflow.tolist() == selected.unresolved.tolist() == [False]
    assert not _finesse_originals(game, 12)
    assert not _finesse_originals(game, 13)


@pytest.mark.jax
def test_resolved_original_conditional_green_three_supplies_a_later_waiting_clue():
    """Keep the resolved original G3 usable without issuing a new Fin."""
    # The shared, already exercised public history earns Alpha's G2. The actual
    # Green4 clue and Bob's actual departure then resolve Cathy11 as sole G3.
    game, originals = waiting_connection_test_support._waiting_game()
    assert originals == (1, 4, 11)
    assert int(game.state.literal_masks[0, 1]) == 1 << 11
    waiting_connection_test_support.advance_following(game, 25)
    waiting_connection_test_support.advance_following(game, 0)
    assert not bool((game.state.hand_card_ids == 4).any())
    assert assertion_support.card_location(game.state, 11) == (2, 3)
    assert assertion_support.card_location(game.state, 13) == (3, 1)
    assert int(game.authority.fireworks[0, 2].sum()) == 1
    before = game.inspect_cards()
    assert bool(before.complete.card_notes.all())
    assert int(before.card_note_masks[0, 2, 3, CardNoteKind.FINESSE]) == 1 << 12
    assert int(before.ready_masks[0, 2, 3, 2]) == 0
    assert not bool((before.conditional_finesses.card_ids == 11).any())

    # Cathy's real Green clue reaches Donald's same G5 through the established
    # G3 and Emily's old G4; it must not charge for another blind supplier.
    preview, diagnostic = clue_rule_test_support.inspect_clue(game, 10)
    assert preview.follows.tolist() == [True]
    for name, expected in (("play_meaning", True), ("finesse_route", False)):
        column = action_diagnostics.ACTION_FACT_NAMES.index(name)
        assert diagnostic.facts[..., column].tolist() == [expected]
    waiting_connection_test_support.advance_following(game, 10)
    bank = game.state.clues
    group = int(bank.count[0]) - 1
    assert bank.focus_card_ids[0, :, group].tolist() == [13] * 5
    routes = bank.play_routes
    stages = routes.alive[0, :, group, :, None]
    stages &= routes.stage_identity_masks[0, :, group] == 1 << 12
    assert bool(stages.any())
    assert bool(jnp.all(jnp.where(stages, routes.stage_roles[0, :, group] == 1, True)))
    assert bool(jnp.all(jnp.where(stages,
        routes.candidate_ids[0, :, group, ..., 0] == 11, True)))
    assert bool(jnp.all(jnp.where(stages[..., None],
        routes.candidate_ids[0, :, group, ..., 1:] == -1, True)))


@pytest.mark.jax
def test_unresolved_original_green_three_cannot_supply_a_later_established_chain():
    """Keep the original blocker after a real unrelated Chop discard."""
    # The shared real history changes two unrelated fillers to leave original4
    # as unmarked Y3 Chop. The original7 G3 stays the earlier response candidate.
    game, originals = waiting_connection_test_support._waiting_game(keep_bob_candidate=True)
    assert originals == (1, 7, 11)
    assert not bool(game.state.literal_positive[0, 4])
    assert not bool(game.state.literal_positive[0, 7])
    waiting_connection_test_support.advance_following(game, 25)

    # The same future window is not ready on either hand. Bob's
    # unrelated discard must preserve its cursor rather than pass original7.
    waiting = game.inspect_cards()
    assert not bool((waiting.ready_masks[0, 1:3, :, 2] != 0).any())
    assert not bool((waiting.required_finesse_card_ids >= 0).any())
    group = int(game.state.clues.count[0]) - 1
    routes = game.state.clues.play_routes
    future = routes.conditional[0, :, group] & (routes.stage_roles[0, :, group] == 3)
    future &= routes.stage_identity_masks[0, :, group] == 1 << 12
    assert bool(future.any())
    original_cursor = routes.cursor[0, :, group]
    waiting_connection_test_support.advance_following(game, 0)
    current_cursor = game.state.clues.play_routes.cursor[0, :, group]
    assert bool(jnp.all(jnp.where(future, current_cursor == original_cursor, True)))
    assert int(game.state.revealed_identities[0, 4]) == 7
    assert assertion_support.card_location(game.state, 7) == (1, 2)
    assert assertion_support.card_location(game.state, 11) == (2, 3)
    assert int(game.authority.fireworks[0, 2].sum()) == 1
    before = game.inspect_cards()
    assert bool(before.complete.card_notes.all())
    assert int(before.card_note_masks[0, 2, 3, CardNoteKind.FINESSE]) == 0
    conditional = before.conditional_finesses
    assert bool(((conditional.card_ids == 11) & (conditional.blocker_card_ids == 7)
                 & (conditional.identity_masks == 1 << 12)).any())

    # Cathy cannot use the still-dependent G3 as her own independent guarantee.
    # Donald is next, so there is no eligible new blind supplier before his G5.
    preview, diagnostic = clue_rule_test_support.inspect_clue(game, 10)
    assert preview.follows.tolist() == [False]
    assert preview.violations.tolist() == [True]
    for name in ("play_meaning", "finesse_route"):
        assert diagnostic.facts[..., action_diagnostics.ACTION_FACT_NAMES.index(
            name)].tolist() == [False]
    selected = game.advance(10)
    for name in ("follows", "violations", "capacity_overflow", "unresolved"):
        assert getattr(selected, name).tolist() == getattr(preview, name).tolist()
    assert selected.capacity_overflow.tolist() == selected.unresolved.tolist() == [False]


@pytest.mark.jax
def test_bobs_intervening_clue_cannot_pass_cathys_original_response_opportunity():
    """Keep the later Donald R1 conditional while Cathy still precedes him."""
    # This is the original physical source deal, with Donald's extra G1 arranged
    # before initialization. No later deck exchange or inferred notes are supplied.
    game = scenario_support.Scenario(5, {
        0: (6, 11, 16, 21), 1: (7, 12, 17, 5),
        2: (8, 13, 18, 0), 3: (9, 14, 10, 0),
        4: (1, 22, 23, 24),
    })
    waiting_connection_test_support.advance_following(game, 23)
    assert int(game.authority.cur_player_idx[0].argmax()) == 1
    assert assertion_support.card_location(game.state, 11) == (2, 3)
    assert assertion_support.card_location(game.state, 15) == (3, 3)
    before = game.inspect_cards()
    assert bool(before.complete.card_notes.all())
    assert int(before.card_note_masks[0, 3, 3, CardNoteKind.FINESSE]) == 0
    conditions = before.conditional_finesses
    assert bool(((conditions.card_ids == 15) & (conditions.blocker_card_ids == 11)
                 & (conditions.identity_masks == 1)).any())

    # Inspecting Bob's real Rank1-to-Donald request may pass only Bob. Cathy11
    # still blocks Donald15; the source does not require selecting the new clue.
    preview, diagnostic = clue_rule_test_support.inspect_clue(game, 33)
    assert diagnostic.focus_card_ids.tolist() == [[15]]
    assert preview.capacity_overflow.tolist() == preview.unresolved.tolist() == [False]
    assert int(game.state.clues.count[0]) == 1
    assert int(game.state.ready.role_masks[0, 1, 3, 3, 2]) == 0


@pytest.mark.jax
def test_reused_green_two_and_new_green_four_wait_for_their_real_lower_plays(
        waiting_green_two):
    """Keep the two original duties and their separate actual release points.

    Args:
        waiting_green_two: Shared actual first-clue boundary, copied before moves.
    """
    # The two actual clues earn Bob7G2 and Donald15G4 while Green is empty.
    # Three unrelated discards compact G4; only Alice's actual G1 releases G2.
    game = copy.copy(waiting_green_two)
    for action in (42, 0, 0, 0, 4):
        waiting_connection_test_support.advance_following(game, action)
    assert int(game.state.revealed_identities[0, 0]) == 10
    assert int(game.authority.fireworks[0, 2].sum()) == 1
    assert assertion_support.card_location(game.state, 7) == (1, 3)
    assert assertion_support.card_location(game.state, 15) == (3, 2)
    bob = inspect_boundary(game.state, game.authority, catalogue_for(5), 6)
    assert bob["hands"][1]["cards"][3]["ready"]["finesse"] == ["G2"]
    assert bob["hands"][3]["cards"][2]["ready"]["finesse"] == []
    assert bob["actions"][0]["rules"]["finesse_response"]["violations"] is True
    assert bob["actions"][7]["follows"] is True
    assert game.evaluate((0, 7)).follows.tolist() == [[False, True]]

    # Real G2 and G3 responses, rather than another rotation, release G4.
    for action in (7, 6):
        waiting_connection_test_support.advance_following(game, action)
    assert int(game.state.revealed_identities[0, 7]) == 11
    assert int(game.state.revealed_identities[0, 11]) == 12
    assert int(game.authority.fireworks[0, 2].sum()) == 3
    assert assertion_support.card_location(game.state, 15) == (3, 2)
    donald = inspect_boundary(game.state, game.authority, catalogue_for(5), 8)
    assert donald["hands"][3]["cards"][2]["ready"]["finesse"] == ["G4"]
    assert donald["actions"][0]["rules"]["finesse_response"]["violations"] is True
    assert donald["actions"][6]["follows"] is True
    assert game.evaluate((0, 6)).follows.tolist() == [[False, True]]


@pytest.mark.jax
@pytest.mark.parametrize("removal", (3, 7), ids=("discard", "failed_play"))
def test_removed_reused_green_two_never_recruits_the_matching_new_original(removal):
    """Keep the actual discard and failed-play removal controls.

    Args:
        removal: Real removal of original7 before the prerequisite G1 is played.
    """
    # Reserving all five replacements up front preserves complete physical copy
    # counts; the final replacement really is the other G2, original24.
    game = waiting_connection_test_support.waiting_green_two(draws=(0, 5, 15, 20, 11))
    for action in (42, 0, 0, 0, 1):
        waiting_connection_test_support.advance_following(game, action)
    assert assertion_support.card_location(game.state, 7) == (1, 3)
    assert int(game.authority.fireworks[0, 2].sum()) == 0
    preview = game.evaluate((removal,))
    assert preview.follows.tolist() == [[False]]
    assert preview.violations.tolist() == [[True]]
    selected = game.advance(removal)
    for name in ("follows", "violations", "capacity_overflow", "unresolved"):
        assert getattr(selected, name).tolist() == getattr(preview, name)[:, 0].tolist()
    assert selected.capacity_overflow.tolist() == selected.unresolved.tolist() == [False]
    assert not bool((game.state.hand_card_ids == 7).any())
    assert int(game.state.revealed_identities[0, 7]) == 11
    assert int(game.state.hand_card_ids[0, 1, 3]) == 24
    assert int(game.authority.player_hands[0, 1, 3].argmax()) == 11
    inspected = game.inspect_cards()
    assert bool(inspected.complete.card_notes.all())
    for owner, slot, role in ((1, 3, CardNoteKind.FINESSE), (2, 2, CardNoteKind.PLAY),
                              (3, 2, CardNoteKind.FINESSE), (4, 2, CardNoteKind.PLAY)):
        assert int(inspected.card_note_masks[0, owner, slot, role]) == 0
    following = game.evaluate((37,))
    assert following.follows.tolist() == [[False]]
    assert following.capacity_overflow.tolist() == following.unresolved.tolist() == [[False]]


@pytest.mark.jax
def test_removed_waiting_green_three_cannot_pass_its_duty_to_a_matching_draw():
    """Keep the unready original, matching draw and dependent-focus checks."""
    # Cathy's unrelated Y1 frees the second G3 copy. The source's real Bob Chop
    # removal now draws that reserved G3 as a new original22, without deck edits.
    game, originals = waiting_connection_test_support._waiting_game(
        cathy_connector=False, extra_draws=(12,))
    assert originals == (1, 4, 11)
    waiting_connection_test_support.advance_following(game, 25)
    before = game.inspect_cards()
    assert int(before.card_note_masks[0, 1, 0, CardNoteKind.FINESSE]) == 1 << 12
    assert int(before.ready_masks[0, 1, 0, 2]) == 0
    waiting_connection_test_support.advance_following(game, 0)
    assert not bool((game.state.hand_card_ids == 4).any())
    assert int(game.state.revealed_identities[0, 4]) == 12
    assert int(game.state.hand_card_ids[0, 1, 3]) == 22
    assert int(game.authority.player_hands[0, 1, 3].argmax()) == 12
    assert int(game.state.literal_masks[0, 22]) == (1 << 25) - 1
    assert not bool(game.state.literal_positive[0, 22])

    # The genuine prefix marked Cathy's Y4/R4 and the unrelated Y1. Yellow
    # alone does not guarantee Y1, so its play cannot replace the old harmless
    # discard. Original10 W4 is the actual unmarked Chop, as in the
    # independently checked public geometry; removing it preserves this window.
    assert game.state.hand_card_ids[0, 2].tolist() == [8, 9, 10, 11]
    assert game.state.literal_positive[0, (8, 9, 10, 11)].tolist() == [True, True, False, True]
    assert int(game.authority.player_hands[0, 2, 2].argmax()) == 18
    for action in (2, 15, 0):
        waiting_connection_test_support.advance_following(game, action)
    assert int(game.authority.cur_player_idx[0].argmax()) == 0
    inspected = game.inspect_cards()
    assert bool(inspected.complete.card_notes.all())
    assert int(inspected.card_note_masks[0, 1, 3, CardNoteKind.FINESSE]) == 0
    assert int(inspected.ready_masks[0, 1, 3, 2]) == 0
    assert not bool((inspected.conditional_finesses.card_ids == 22).any())
    owner, slot = assertion_support.card_location(game.state, 19)
    assert (owner, slot) == (4, 1)
    assert int(inspected.card_note_masks[0, owner, slot, CardNoteKind.PLAY]) == 0
