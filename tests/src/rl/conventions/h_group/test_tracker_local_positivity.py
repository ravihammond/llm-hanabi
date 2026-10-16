"""Keep one admitted clue's optional role separate from useful-touch evidence."""

import jax
import jax.numpy as jnp
import pytest

from rl.conventions.h_group import hsm_types, knowledge, role_projection, scope_records
from rl.conventions.h_group.game_topology import Topology
from tests.src.rl.conventions.h_group import completion_test_support, scenario_support


@jax.jit
def _captured_lane_finesse_role(routes, saves, focus, scope, shared, local, lane):
    """Read source9's actual role in one already captured compatible meaning.

    Args:
        routes: Actual selected clue's original Play alternatives.
        saves: Its actual selected Save alternatives.
        focus: Stable original Cathy focus ID.
        scope: Bob's original SELF reader and physical-copy premises.
        shared: Bob's supported words before selecting a local meaning.
        local: Actual current lane domains and compatibility flags.
        lane: Original compatible Play or Save index to inspect.

    Returns:
        The native role reducer's Finesse word for original Bob9.
    """
    # A single-lane question uses that lane's actual supported domain. Keeping
    # broad shared possibilities here would make excluded identities vacuous.
    # This diagnostic read never edits the group's returned shared permissions.
    selected = local.possible & (jnp.arange(local.possible.size) == lane)
    conditioned = shared & local.domains[lane]
    roles, _ = role_projection.group_laws(
        routes, saves, focus, scope.cards, conditioned, local.domains, selected,
        local.domains, scope.playable)
    return roles[9, 2]


def _original_admitted_play_save_boundary():
    """Admit one genuine R2 clue with an optional original R1 Finesse.

    Returns:
        Actual next Bob boundary, two native lane roles and Save's source word.
    """
    # Bob's newest unmarked card is physically R1. Cathy can interpret her
    # original Chop R2 as a delayed Play or an independent Two Save.
    scenario = scenario_support.Scenario(
        3, {0: (3, 8, 13, 18, 23), 1: (7, 11, 16, 21, 0),
            2: (1, 8, 13, 17, 22)})
    selected = scenario.advance(26)
    assert selected.follows.tolist() == [True]
    assert selected.violations.tolist() == [False]
    assert selected.capacity_overflow.tolist() == selected.unresolved.tolist() == [False]

    # Read the actual next actor's current scope, preserving his concealed
    # source rather than importing Alice's sight of Bob's physical R1.
    context = knowledge.prepare_context(
        scenario.state, scenario.authority, Topology.standard(3),
        jnp.asarray(((1,),), jnp.int32))
    scope = knowledge.select_inputs(context.inputs, (0, 0, 1))
    routes, saves, focus, accepted = scope_records.group_at(
        scenario.state.clues, jnp.int32(0), jnp.int32(1), jnp.int32(0))
    shared = context.support[0, 0, 1]
    local = scope_records.views(routes, saves, focus, shared,
                                context.dependencies[0, 0, 1], scope)
    plays = routes.alive & (routes.identities == 1)
    saved = saves.alive & (saves.identities == 1)
    play_lane = jnp.argmax(plays)
    save_lane = routes.identities.size + jnp.argmax(saved)
    assert bool(accepted) and bool(plays.any()) and bool(saved.any())
    assert bool(local.possible[play_lane]) and bool(local.possible[save_lane])
    assert int(routes.stage_identity_masks[play_lane, 0]) == 1
    assert int(routes.stage_roles[play_lane, 0]) == 3
    assert routes.candidate_ids[play_lane, 0].tolist() == [9, -1, -1, -1, -1]
    play_role = _captured_lane_finesse_role(
        routes, saves, focus, scope, shared, local, play_lane)
    save_role = _captured_lane_finesse_role(
        routes, saves, focus, scope, shared, local, save_lane)
    return scenario, int(play_role), int(save_role), int(local.domains[save_lane, 9])


def _original_clued_expendable_duplicate_boundary():
    """Produce a clued expendable G2 side through the shared actual game.

    Returns:
        Actual next Bob boundary after the admitted original Rank2 clue.
    """
    # Existing colored-play setup fixes the public stacks and the two original
    # G2 cards. The actual clue creates positivity and independently reserves13.
    scenario = completion_test_support.duplicate_twos_boundary()
    selected = scenario.advance(16)
    assert selected.follows.tolist() == [True]
    assert selected.violations.tolist() == [False]
    assert selected.capacity_overflow.tolist() == selected.unresolved.tolist() == [False]
    return scenario


@pytest.mark.jax
def test_admitted_play_save_cannot_turn_an_optional_supplier_into_good_touch():
    """Keep native per-lane R1 protection from becoming a shared useful touch."""
    # Sources duplicate_semantics180/inspection_boundary101 replace global
    # variants with one genuinely admitted R2 Play-or-Two-Save clue to Cathy.
    scenario, play_role, save_role, save_support = (
        _original_admitted_play_save_boundary())
    state, bank = scenario.state, scenario.state.clues
    assert int(state.hand_card_ids[0, 1, 4]) == 9
    assert int(state.literal_masks[0, 9]) == hsm_types.FULL_IDENTITY_MASK
    assert not bool(state.literal_positive[0, 9])
    assert bool(bank.accepted[0, 1, 0])
    assert int(bank.focus_card_ids[0, 1, 0]) == 10
    assert int(bank.play_routes.masks[0, 1, 0]) & 2
    assert int(bank.save_routes.masks[0, 1, 0]) & 2
    assert play_role == 1
    assert save_role == 0
    assert save_support & 1

    # The Play lane names R1; the Save lane permits that live identity without
    # prescribing it. Joining those facts cannot create unconditional GT.
    facts = state.ready
    assert int(facts.support_masks[0, 1, 1, 4]) & 1
    assert int(facts.role_masks[0, 1, 1, 4, 2]) == 0
    assert int(facts.good_touch_masks[0, 1, 1, 4]) == 0
    assert int(facts.duplicated_masks[0, 1, 1, 4]) & 1 == 0
    boundary = scenario.inspect_cards()
    notes = boundary.card_note_masks[0, 1, 4]
    assert int(notes[hsm_types.CardNoteKind.GOOD_TOUCH]) == 0
    assert int(notes[hsm_types.CardNoteKind.DUPLICATED]) & 1 == 0
    assert state.capacity_overflow.tolist() == state.unresolved.tolist() == [False]


@pytest.mark.jax
def test_genuinely_clued_expendable_duplicate_keeps_its_compact_identity():
    """Keep a positive literal clue's G2 duplicate note without inventing GT."""
    # The positive control uses real colored plays and the actual accepted
    # Rank2 clue. Its focused G2 independently supplies the older side's copy.
    scenario = _original_clued_expendable_duplicate_boundary()
    state = scenario.state
    assert state.hand_card_ids[0, 1, 1:3].tolist() == [11, 13]
    assert bool(state.literal_positive[0, 11])
    assert int(state.literal_masks[0, 11]) == 2164802
    facts = state.ready
    support = int(facts.support_masks[0, 1, 1, 1])
    assert support & 2048
    assert support & ~(2162754 | 2048) == 0
    assert int(facts.good_touch_masks[0, 1, 1, 1]) == 0
    assert int(facts.duplicated_masks[0, 1, 1, 1]) & 2048
    assert int(facts.good_touch_masks[0, 1, 1, 2]) == 2048

    # Canonical inspection consumes those produced facts. The side has no
    # useful GT, yet every supported alternative is dead or duplicated.
    boundary = scenario.inspect_cards()
    notes = boundary.card_note_masks[0, 1, 1]
    assert int(notes[hsm_types.CardNoteKind.GOOD_TOUCH]) == 0
    assert int(notes[hsm_types.CardNoteKind.DUPLICATED]) & 2048
    assert int(boundary.note_identities[0, 1, 1]) == 2048
    assert bool(boundary.known_trash_by_card[0, 1, 1])
    assert state.capacity_overflow.tolist() == state.unresolved.tolist() == [False]


@pytest.mark.jax
@pytest.mark.parametrize(
    "own_duplicate,foreign_duplicate,expected_note,expected_expendable",
    ((2048, 0, 2048, True), (0, 2048, 0, False)),
    ids=("foreign-absence-cannot-clear-own-proof", "foreign-proof-cannot-create-own-proof"),
)
def test_other_observers_cannot_supply_or_clear_the_inspected_duplicate_note(
        own_duplicate, foreign_duplicate, expected_note, expected_expendable):
    """Keep an inspecting observer's duplicate evidence in its own scope.

    Args:
        own_duplicate: Declared G2 evidence for Bob, the inspecting observer.
        foreign_duplicate: Opposite evidence declared for the other observers.
        expected_note: Independently specified compact identity for Bob.
        expected_expendable: Whether Bob's supplied facts establish expendability.
    """
    # The preceding tests establish real clue admission and duplicate production.
    # This separate consumer control supplies conflicting observer facts so a
    # foreign absence cannot erase Bob's proof, or replace his missing proof.
    scenario = _original_clued_expendable_duplicate_boundary()
    original = scenario.state
    assert int(jnp.argmax(scenario.authority.cur_player_idx[0])) == 1
    assert int(original.hand_card_ids[0, 1, 1]) == 11
    assert bool(original.literal_positive[0, 11])
    assert int(original.ready.good_touch_masks[0, 1, 1, 1]) == 0
    duplicates = original.ready.duplicated_masks.at[0, :, 1, 1].set(foreign_duplicate)
    duplicates = duplicates.at[0, 1, 1, 1].set(own_duplicate)
    declared = original.replace(ready=original.ready.replace(duplicated_masks=duplicates))

    # Only the production inspection consumes these explicit current records.
    # They are not passed through a move or presented as newly learned facts.
    boundary = scenario.operations.inspect_cards(declared, scenario.authority)
    notes = boundary.card_note_masks[0, 1, 1]
    assert int(notes[hsm_types.CardNoteKind.GOOD_TOUCH]) == 0
    assert int(notes[hsm_types.CardNoteKind.DUPLICATED]) == own_duplicate
    assert int(boundary.note_identities[0, 1, 1]) == expected_note
    assert bool(boundary.known_trash_by_card[0, 1, 1]) == expected_expendable
