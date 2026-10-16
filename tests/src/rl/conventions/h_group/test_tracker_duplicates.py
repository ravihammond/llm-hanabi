"""Preserve original duplicate knowledge through genuine public game histories."""

import numpy as np
import pytest

from rl.conventions.h_group import hsm_types, literal
from tests.src.rl.conventions.h_group import scenario_support


@pytest.mark.jax
def test_original_public_copy_counts_subtract_both_a_red_play_and_discard():
    """Keep the original public Red copy palette in every actual hidden frame."""
    # Source identity_masks13 supplies Red1 played and one Red2 discarded.
    # Three legal events establish that exact board with the physical authority.
    scenario = scenario_support.Scenario(
        2, {0: (1, 6, 11, 16, 21), 1: (0, 7, 12, 17, 22)}, draws=(5, 10))
    for turn, action in enumerate((15, 5, 0)):
        update = scenario.advance(action)
        assert update.capacity_overflow.tolist() == [False], (turn, action)
        assert update.unresolved.tolist() == [False], (turn, action)
        assert scenario.state.unresolved.tolist() == [False], (turn, action)
    assert int(scenario.authority.fireworks[0, 0].sum()) == 1
    assert int(scenario.authority.discard_pile[0, :, 0, 1].sum()) == 1
    assert [int(scenario.state.revealed_identities[0, card])
            for card in (5, 0)] == [0, 1]
    physical = literal.prepare(scenario.authority, scenario.state.hand_card_ids,
                               scenario.state.literal_masks)
    public = (2, 1, 2, 2, 1) + (3, 2, 2, 2, 1) * 4
    assert tuple(physical.capacities[0, 0, 1].tolist()) == public
    assert tuple(physical.capacities[0, 1, 0].tolist()) == public

    # A SELF frame additionally subtracts just its visible opposite hand.
    # Both foreign frames hide both hands and keep every public copy instead.
    for owner, visible in ((0, (7, 12, 17, 22, 5)),
                           (1, (6, 11, 16, 21, 10))):
        counts = list(public)
        for identity in visible:
            counts[identity] -= 1
        assert physical.capacities[0, owner, owner].tolist() == counts
    assert physical.feasible.tolist() == [[True, True, True]]


def _literal_duplicate_ones():
    """Identify the original cross-hand R1 copies through genuine public clues.

    Returns:
        A three-player scenario carrying its fifth selected-update result.
    """
    # Preserve the historical physical hands and reserve a different identity
    # for Alice's later replacement. JAXMARL deals every remaining actual copy.
    scenario = scenario_support.Scenario(
        3, {0: (0, 6, 11, 16, 21), 1: (0, 7, 12, 17, 22),
            2: (5, 8, 13, 18, 23)}, draws=(24,))
    history = []
    for index, action in enumerate((10, 15, 20, 20, 25)):
        if index == 2:
            # The target is independently duplicated before its accepted
            # literal refinement. That cannot reserve a second useful R1.
            assert scenario.state.ready.duplicated_masks[0, :, 0, 0].tolist() == [1] * 3
        update = scenario.advance(action)
        history.append((index, action, update.follows.tolist(),
                        update.violations.tolist(), scenario.state.unresolved.tolist()))
        status = repr(history)
        assert update.capacity_overflow.tolist() == [False], status
        assert update.unresolved.tolist() == [False], status
        assert scenario.state.unresolved.tolist() == [False], status
        if index in (0, 2, 3):
            # Preserve the actual frozen acceptance independently of capture:
            # the old useful role survives, and no repeated copy is reserved.
            assert update.follows.tolist() == [True]
            assert update.violations.tolist() == [False]

    # Alice's public identity has no borrowed convention role. Both originals
    # remain in their original slots; no authority or tracker field was edited.
    assert scenario.state.ready.role_masks[0, :, 0, 0].tolist() == [[0] * 6] * 3
    assert scenario.state.ready.role_masks[0, :, 1, 0, 0].tolist() == [1] * 3
    return scenario


def _known_r3_duplicate():
    """Build the original R3 distinction from actual clues and public reveals.

    Returns:
        A three-player scenario with Cathy retaining duplicated original R3.
    """
    # The genuine deck reserves every initial R1 and both R3 originals. Four
    # explicit replacement draws keep the history reproducible without peeking.
    scenario = scenario_support.Scenario(
        3, {0: (0, 0, 2, 16, 21), 1: (0, 1, 5, 11, 22),
            2: (2, 6, 12, 17, 23)}, draws=(24, 19, 20, 9))
    history = []
    for index, action in enumerate((5, 25, 25, 0, 0, 15, 21, 5, 21, 15, 27, 10)):
        update = scenario.advance(action)
        history.append((index, action, update.follows.tolist(),
                        update.violations.tolist(), scenario.state.unresolved.tolist()))
        status = repr(history)
        assert update.capacity_overflow.tolist() == [False], status
        assert update.unresolved.tolist() == [False], status
        assert scenario.state.unresolved.tolist() == [False], status
        if index in (5, 6, 7, 9):
            # Only these accepted R2/R3 producers supply the trusted roles.
            # Other genuine setup events contribute their literal public truth.
            assert update.follows.tolist() == [True], status
            assert update.violations.tolist() == [False], status

    # Alice becomes an independently literal-known donor only after Cathy's
    # original Play clue was admitted; no donor note was injected by the fixture.
    assert int(scenario.state.hand_card_ids[0, 0, 0]) == 2
    assert int(scenario.state.literal_masks[0, 2]) == 4
    return scenario


def _joint_physical_history():
    """Produce a useful R3 beside an unprotected ambiguous physical cohort.

    Returns:
        A genuine three-player boundary with a fresh target after R3 admission.
    """
    # Negative rank/color clues constrain Cathy's untouched original R3/R5
    # cards. Separate public R1/R2 plays make Alice's later direct R3 clue valid.
    scenario = scenario_support.Scenario(
        3, {0: (2, 6, 23, 14, 16), 1: (3, 12, 17, 22, 1),
            2: (2, 4, 1, 11, 18)},
        draws=(5, 21, 20, 10, 15, 7, 7, 0, 10, 8, 10, 5, 15, 22))
    actions = (21, 26, 24, 28, 12, 23, 10, 21, 2, 25, 0, 2, 16, 13,
               3, 19, 0, 2, 1, 29, 4, 20, 29, 9, 1, 7, 10, 2, 0, 2)
    history = []
    for index, action in enumerate(actions):
        if index == 25:
            # Bob knows his original R2 from literal rank and color events.
            # Its strict accepted Play supplies the real public predecessor.
            assert int(scenario.state.literal_masks[0, 9]) == 2
        update = scenario.advance(action)
        history.append((index, action, update.follows.tolist(),
                        update.violations.tolist(), scenario.state.unresolved.tolist()))
        status = repr(history)
        assert update.capacity_overflow.tolist() == [False], status
        assert update.unresolved.tolist() == [False], status
        assert scenario.state.unresolved.tolist() == [False], status
        if index in (25, 26):
            # Only proved producer acceptance supplies the useful R3 record.
            # Other genuine setup actions contribute their literal public truth.
            assert update.follows.tolist() == [True], status
            assert update.violations.tolist() == [False], status
    return scenario


def _owner_count_red_twos():
    """Exhaust public R1 through real events while Bob keeps both original R2s.

    Returns:
        A genuine Bob boundary with literal R1/R2 words and exhausted public R1.
    """
    # Keep the historical initial hands. Opening clues spend tokens before any
    # discard, and the eight actual draws contain every later publicly revealed R1.
    scenario = scenario_support.Scenario(
        3, {0: (5, 6, 11, 16, 21), 1: (1, 1, 12, 17, 22),
            2: (10, 8, 13, 18, 23)}, draws=(0, 23, 0, 0, 24, 11, 9, 19))
    actions = (22, 23, 27, 4, 4, 27, 23, 25, 4, 3, 3, 29, 10, 20, 9,
               3, 23, 20, 3)
    rank_one_word = sum(1 << (5 * color) for color in range(5))
    history = []
    for index, action in enumerate(actions):
        if index == 14:
            # Cathy's original draw17 received a real rank1 clue. Every literal
            # possibility is playable on the untouched stacks, without seeing it.
            assert int(scenario.state.hand_card_ids[0, 2, 4]) == 17
            assert int(scenario.state.literal_masks[0, 17]) == rank_one_word
            assert int(scenario.authority.fireworks[0].sum()) == 0
            grounded = int(scenario.state.ready.grounded_masks[0, 2, 2, 4])
            assert grounded != 0 and grounded & rank_one_word == grounded

        update = scenario.advance(action)
        history.append((index, action, update.follows.tolist(),
                        update.violations.tolist(), scenario.state.unresolved.tolist()))
        status = repr(history)
        assert update.capacity_overflow.tolist() == [False], status
        assert update.unresolved.tolist() == [False], status
        assert scenario.state.unresolved.tolist() == [False], status
        if index == 14:
            # The successful known Play provides the real public stack entry.
            # Other setup events contribute their permitted public truth only.
            assert update.follows.tolist() == [True], status
            assert update.violations.tolist() == [False], status

    # Bob now acts with his two untouched originals, after the other two R1
    # copies were genuinely discarded and the third was successfully played.
    return scenario


def _advance_last_copy_history(scenario, actions, known_plays, source_clue):
    """Advance genuine last-copy histories with independently declared producers.

    Args:
        scenario: Genuine initial deal carrying the original cards and real draws.
        actions: Chronological environment action IDs for the selected history.
        known_plays: Action index to original Bob ID and pre-Play literal word.
        source_clue: Action index admitting Alice's direct useful-copy source.

    Returns:
        The actual final authority and tracker boundary carried by the scenario.
    """
    # Both retained controls obtain public predecessors through Bob's known
    # Plays. Their exact initial cards, clues and departure order stay separate.
    history = []
    for index, action in enumerate(actions):
        if index in known_plays:
            # Real literal events establish the exact declared original before
            # every Play. The first rank1 word is playable on the empty board.
            original, literal_word = known_plays[index]
            assert int(scenario.state.hand_card_ids[0, 1, 0]) == original
            assert int(scenario.state.literal_masks[0, original]) == literal_word
            assert int(scenario.authority.fireworks[0, 0].sum()) == original - 5
            if original == 5:
                assert int(scenario.authority.fireworks[0].sum()) == 0

        update = scenario.advance(action)
        history.append((index, action, update.follows.tolist(),
                        update.violations.tolist(), scenario.state.unresolved.tolist()))
        status = repr(history)
        assert update.capacity_overflow.tolist() == [False], status
        assert update.unresolved.tolist() == [False], status
        assert scenario.state.unresolved.tolist() == [False], status
        if index in known_plays or index == source_clue:
            # Known predecessor Plays and the later direct clue are trusted
            # producers. Other legal events supply their public truth only.
            assert update.follows.tolist() == [True], status
            assert update.violations.tolist() == [False], status
    return scenario


def _last_remaining_r3():
    """Produce the sole surviving R3 through real predecessor plays and clues.

    Returns:
        An Alice boundary with its accepted R3 source and an untouched target.
    """
    # Preserve the verified R3 history, including Cathy's actual spare discard.
    # Sharing advancement never changes its initial deal or chronological draws.
    scenario = scenario_support.Scenario(
        3, {0: (2, 6, 11, 16, 21), 1: (0, 1, 3, 9, 14),
            2: (2, 8, 13, 18, 23)}, draws=(20, 21, 10, 5))
    actions = (20, 5, 15, 21, 5, 0, 24, 23, 10, 1, 23, 29)
    rank_one_word = sum(1 << (5 * color) for color in range(5))
    return _advance_last_copy_history(
        scenario, actions, {1: (5, rank_one_word), 4: (6, 2)}, 8)


def _last_remaining_r5():
    """Produce the unique R5 after four genuine known Red predecessor Plays.

    Returns:
        An Alice boundary with its accepted R5 source and fresh untouched target.
    """
    # The only standard R5 starts with Alice. Bob's originals supply every real
    # predecessor, while the six chronological draws respect all physical copies.
    scenario = scenario_support.Scenario(
        3, {0: (4, 6, 11, 16, 21), 1: (0, 1, 2, 3, 9),
            2: (0, 8, 13, 18, 23)}, draws=(20, 21, 22, 23, 5, 10))
    actions = (20, 5, 15, 21, 5, 27, 24, 5, 28, 24, 5, 10, 1, 23, 0)
    rank_one_word = sum(1 << (5 * color) for color in range(5))
    return _advance_last_copy_history(
        scenario, actions,
        {1: (5, rank_one_word), 4: (6, 2), 7: (7, 4), 10: (8, 8)}, 11)


def _target_dependent_red_ones():
    """Produce literal count knowledge without accepted source or target roles.

    Returns:
        An Alice boundary retaining genuine target-dependent R1/R2 possibilities.
    """
    # Older unmarked prefixes keep the original R1/R2 cards off Chop. Temporary
    # fillers provide true negative clues before fresh Trash focuses are drawn.
    scenario = scenario_support.Scenario(
        3, {0: (6, 0, 11, 16, 21), 1: (5, 1, 12, 17, 22),
            2: (1, 8, 13, 18, 23)},
        draws=(2, 2, 23, 3, 19, 14, 9, 3, 4, 20))
    actions = (22, 23, 27, 4, 4, 22, 22, 23, 22, 4, 4, 23, 23, 23, 23,
               4, 4, 24, 24, 23, 4, 4, 4, 10, 10, 23, 4)
    low_ranks = sum(3 << (5 * color) for color in range(5))
    history = []
    for index, action in enumerate(actions):
        if index in (23, 24):
            # Both true Red clues touch an old side and a newest unmarked focus.
            # That focus is actually public Trash; no Chop or side waiver applies.
            owner = index - 23
            prefix, original, focus = ((0, 1, 22), (5, 6, 23))[owner]
            assert scenario.state.hand_card_ids[0, owner, [0, 1, 4]].tolist() == [
                prefix, original, focus]
            assert not any(bool(scenario.state.literal_positive[0, card])
                           for card in (prefix, original, focus))
            assert int(scenario.state.literal_masks[0, original]) == low_ranks
            assert int(scenario.state.literal_masks[0, focus]) == hsm_types.FULL_IDENTITY_MASK
            assert int(scenario.authority.discard_pile[0, :, 0, 2].sum()) == 2
            verdict = scenario.evaluate((action,))
            assert verdict.follows.tolist() == [[False]]
            assert verdict.violations.tolist() == [[True]]

        update = scenario.advance(action)
        history.append((index, action, update.follows.tolist(),
                        update.violations.tolist(), scenario.state.unresolved.tolist()))
        status = repr(history)
        assert update.capacity_overflow.tolist() == [False], status
        assert update.unresolved.tolist() == [False], status
        assert scenario.state.unresolved.tolist() == [False], status
        if index in (23, 24):
            # Preserve the actual frozen rejection while admitting its public
            # literal information. Neither side receives a trusted useful role.
            assert update.follows.tolist() == [False], status
            assert update.violations.tolist() == [True], status
    return scenario


@pytest.mark.jax
def test_literal_cross_hand_copies_are_duplicated_for_every_observer():
    """Know both original R1 copies even outside an observer's hidden-hand pair."""

    # Public color and rank events identify the same originals in both hands.
    # Neither observing a physical card nor assigning tracker notes supplies them.
    scenario = _literal_duplicate_ones()
    state = scenario.state
    assert state.hand_card_ids[0, :2, 0].tolist() == [0, 5]
    assert [int(state.literal_masks[0, card]) for card in (0, 5)] == [1, 1]

    # Preserve the original complete matrix: three inspecting observers, two
    # modeled owners. Knowing an identity does not also make it useful.
    np.testing.assert_array_equal(state.ready.grounded_masks[0, :, :2, 0],
                                  np.ones((3, 2), np.uint32))
    np.testing.assert_array_equal(state.ready.support_masks[0, :, :2, 0],
                                  np.ones((3, 2), np.uint32))
    np.testing.assert_array_equal(state.ready.duplicated_masks[0, :, :2, 0],
                                  np.ones((3, 2), np.uint32))
    np.testing.assert_array_equal(state.ready.good_touch_masks[0, :, :2, 0],
                                  np.zeros((3, 2), np.uint32))
    assert state.capacity_overflow.tolist() == [False]
    assert state.unresolved.tolist() == [False]

    # The actual current observer receives the same published categories from
    # canonical inspection, including the two clued expendable identity notes.
    boundary = scenario.inspect_cards()
    notes = boundary.card_note_masks[0, :2, 0]
    assert notes[:, hsm_types.CardNoteKind.GROUNDED].tolist() == [1, 1]
    assert notes[:, hsm_types.CardNoteKind.DUPLICATED].tolist() == [1, 1]
    assert notes[:, hsm_types.CardNoteKind.GOOD_TOUCH].tolist() == [0, 0]
    assert boundary.note_identities[0, :2, 0].tolist() == [1, 1]
    assert boundary.known_trash_by_card[0, :2, 0].tolist() == [True, True]


@pytest.mark.jax
@pytest.mark.parametrize("action", (0, 5), ids=("discard", "successful-play"))
def test_original_supplier_departure_restores_usefulness_or_public_trash(action):
    """Keep Bob's original R1 after Alice discards or successfully plays hers.

    Args:
        action: Original Alice discard0 or successful Play5 control.
    """

    # The same public producer establishes both independent original copies.
    scenario = _literal_duplicate_ones()
    filler = scenario.advance(20)
    assert filler.capacity_overflow.tolist() == [False]
    assert filler.unresolved.tolist() == [False]
    assert scenario.state.unresolved.tolist() == [False]
    assert int(scenario.state.hand_card_ids[0, 1, 0]) == 5
    assert scenario.state.ready.duplicated_masks[0, :, 1, 0].tolist() == [1] * 3

    # The frozen original verdict must agree with selected advancement. The
    # public reveal belongs to removed original0, never the new B5 original15.
    verdict = scenario.evaluate((action,))
    update = scenario.advance(action)
    assert verdict.follows.tolist() == [[True]]
    assert verdict.violations.tolist() == [[False]]
    assert update.follows.tolist() == [True]
    assert update.violations.tolist() == [False]
    assert update.capacity_overflow.tolist() == update.unresolved.tolist() == [False]
    assert scenario.state.unresolved.tolist() == [False]
    assert int(scenario.state.revealed_identities[0, 0]) == 0
    assert not np.asarray(scenario.state.hand_card_ids == 0).any()
    assert int(scenario.state.hand_card_ids[0, 0, 4]) == 15
    assert int(scenario.state.literal_masks[0, 15]) == hsm_types.FULL_IDENTITY_MASK
    assert not bool(scenario.state.literal_positive[0, 15])

    # Bob's old ID and useful role survive a discard. A played R1 instead
    # becomes public Trash, while both departures clear independent duplication.
    assert int(scenario.state.hand_card_ids[0, 1, 0]) == 5
    assert scenario.state.ready.support_masks[0, :, 1, 0].tolist() == [1] * 3
    assert scenario.state.ready.duplicated_masks[0, :, 1, 0].tolist() == [0] * 3
    assert scenario.state.ready.good_touch_masks[0, :, 1, 0].tolist() == [action == 0] * 3
    notes = scenario.inspect_cards().card_note_masks[0, 1, 0]
    assert int(notes[hsm_types.CardNoteKind.TRASH]) == int(action == 5)
    assert int(notes[hsm_types.CardNoteKind.DUPLICATED]) == 0
    assert int(notes[hsm_types.CardNoteKind.GOOD_TOUCH]) == int(action == 0)


@pytest.mark.jax
def test_original_r3_play_keeps_duplicate_identity_separate_from_public_trash():
    """Retain Cathy's established R3 while ordinary R2 remains public Trash."""

    # Genuine reveals build the Red stack to two before Cathy's fresh Play
    # clue. A later independent literal source makes that original R3 redundant.
    scenario = _known_r3_duplicate()
    state = scenario.state
    assert int(scenario.authority.fireworks[0, 0].sum()) == 2
    assert int(state.hand_card_ids[0, 2, 0]) == 10
    assert state.ready.grounded_masks[0, :, 2, 0].tolist() == [30] * 3
    assert state.ready.support_masks[0, :, 2, 0].tolist() == [4] * 3
    assert state.ready.role_masks[0, :, 2, 0, 0].tolist() == [4] * 3
    assert state.ready.ready_masks[0, :, 2, 0, 0].tolist() == [4] * 3
    assert state.ready.duplicated_masks[0, :, 2, 0].tolist() == [4] * 3
    assert state.ready.good_touch_masks[0, :, 2, 0].tolist() == [0] * 3
    assert state.capacity_overflow.tolist() == state.unresolved.tolist() == [False]

    # Canonical inspection preserves the identity, role and expendability
    # categories separately. Diagnostic R2 never replaces the established R3.
    boundary = scenario.inspect_cards()
    notes = boundary.card_note_masks[0, 2, 0]
    assert int(notes[hsm_types.CardNoteKind.GROUNDED]) == 30
    assert int(notes[hsm_types.CardNoteKind.TRASH]) == 2
    assert int(notes[hsm_types.CardNoteKind.DUPLICATED]) == 4
    assert int(notes[hsm_types.CardNoteKind.GOOD_TOUCH]) == 0
    assert int(notes[hsm_types.CardNoteKind.PLAY]) == 4
    assert int(boundary.ready_masks[0, 2, 0, 0]) == 4
    assert int(boundary.note_identities[0, 2, 0]) == 4
    assert bool(boundary.known_trash_by_card[0, 2, 0])


@pytest.mark.jax
def test_original_independently_known_r3_can_play_without_good_touch():
    """Permit Cathy's exact established R3 even when its Good Touch is empty."""

    # Keep the proven R3 producer, then advance two genuine literal fillers to
    # Cathy without revealing either her card or Alice's independent supplier.
    scenario = _known_r3_duplicate()
    for action in (22, 26):
        update = scenario.advance(action)
        assert update.capacity_overflow.tolist() == update.unresolved.tolist() == [False]
        assert scenario.state.unresolved.tolist() == [False]
    assert int(scenario.state.hand_card_ids[0, 2, 0]) == 10
    assert scenario.state.ready.support_masks[0, :, 2, 0].tolist() == [4] * 3
    assert scenario.state.ready.duplicated_masks[0, :, 2, 0].tolist() == [4] * 3
    assert scenario.state.ready.good_touch_masks[0, :, 2, 0].tolist() == [0] * 3

    # The actual inspection and selected action agree on a strict known play.
    # Good Touch supplies no permission, and the revealed original is real R3.
    before = scenario.inspect_cards()
    assert int(before.card_note_masks[0, 2, 0, hsm_types.CardNoteKind.GOOD_TOUCH]) == 0
    verdict = scenario.evaluate((5,))
    update = scenario.advance(5)
    assert verdict.follows.tolist() == [[True]]
    assert verdict.violations.tolist() == [[False]]
    assert update.follows.tolist() == [True]
    assert update.violations.tolist() == [False]
    assert update.capacity_overflow.tolist() == update.unresolved.tolist() == [False]
    assert scenario.state.unresolved.tolist() == [False]
    assert int(scenario.state.revealed_identities[0, 10]) == 2
    assert int(scenario.authority.fireworks[0, 0].sum()) == 3


@pytest.mark.jax
@pytest.mark.parametrize("observer", (0, 2), ids=("SELF", "foreign-Cathy"))
def test_public_established_r3_cannot_ignore_unprotected_copy_cohort(observer):
    """Keep ordinary target possibilities separate from incompatible R3 support.

    Args:
        observer: Alice's SELF frame or Cathy's two-hidden-hand owner frame.
    """

    # The exact synthetic word36 control remains in test_duplicate_sources.
    # This analogue establishes a direct useful R3 and unprotected R3/R5
    # physical cohort through genuine events, then draws an untouched target.
    scenario = _joint_physical_history()
    state = scenario.state
    assert int(scenario.authority.fireworks[0, 0].sum()) == 2
    assert int(state.revealed_identities[0, 22]) == 0
    assert int(state.revealed_identities[0, 9]) == 1
    assert int(state.hand_card_ids[0, 0, 0]) == 0
    assert int(state.hand_card_ids[0, 0, 4]) == 26
    assert state.hand_card_ids[0, 2, :2].tolist() == [10, 11]
    assert state.literal_masks[0, 10:12].tolist() == [20, 20]
    assert state.literal_positive[0, 10:12].tolist() == [False, False]
    assert int(state.literal_masks[0, 26]) == hsm_types.FULL_IDENTITY_MASK
    assert not bool(state.literal_positive[0, 26])

    # Cathy's ambiguous originals consume one R3 without supplying a positive
    # role. Its ordinary possibility cannot coexist with the useful R3 source.
    assert int(state.ready.support_masks[0, observer, 0, 0]) == 4
    assert int(state.ready.good_touch_masks[0, observer, 0, 0]) == 4
    assert int(state.ready.grounded_masks[0, observer, 0, 4]) & 4
    assert not int(state.ready.support_masks[0, observer, 0, 4]) & 4
    assert not int(state.ready.duplicated_masks[0, observer, 0, 4]) & 4
    assert state.capacity_overflow.tolist() == state.unresolved.tolist() == [False]

    # Canonical current-owner inspection publishes the same exact source Good
    # Touch and physically possible target, without assigning any tracker notes.
    boundary = scenario.inspect_cards()
    assert int(boundary.card_note_masks[0, 0, 0, hsm_types.CardNoteKind.GOOD_TOUCH]) == 4
    assert int(boundary.card_note_masks[0, 0, 4, hsm_types.CardNoteKind.GROUNDED]) & 4
    assert not int(boundary.card_note_masks[0, 0, 4, hsm_types.CardNoteKind.DUPLICATED]) & 4


@pytest.mark.jax
def test_original_owner_count_knowledge_survives_every_inspecting_observer():
    """Recognize both original Bob R2 copies from genuinely exhausted public R1."""

    # The original initial hands are retained. Genuine draws, one R1 Play and
    # two R1 discards provide the old public counts without editing authority.
    scenario = _owner_count_red_twos()
    state = scenario.state
    assert state.hand_card_ids[0, 1, :2].tolist() == [5, 6]
    assert state.literal_masks[0, 5:7].tolist() == [3, 3]
    assert int(scenario.authority.fireworks[0, 0].sum()) == 1
    assert int(scenario.authority.discard_pile[0, :, 0, 0].sum()) == 2
    assert [int(state.revealed_identities[0, card]) for card in (15, 17, 18)] == [0] * 3

    # Every observer preserves Bob's own count knowledge, including the two
    # foreign frames that cannot see Bob's physical R2 cards as their evidence.
    np.testing.assert_array_equal(state.ready.grounded_masks[0, :, 1, :2],
                                  np.full((3, 2), 2, np.uint32))
    np.testing.assert_array_equal(state.ready.duplicated_masks[0, :, 1, :2],
                                  np.full((3, 2), 2, np.uint32))
    assert state.capacity_overflow.tolist() == state.unresolved.tolist() == [False]

    # Bob is now the actual acting observer. Canonical diagnostics expose the
    # same grounded and duplicated words independently of his useful roles.
    boundary = scenario.inspect_cards()
    assert boundary.card_note_masks[0, 1, :2, hsm_types.CardNoteKind.GROUNDED].tolist() == [2, 2]
    assert boundary.card_note_masks[0, 1, :2, hsm_types.CardNoteKind.DUPLICATED].tolist() == [2, 2]


@pytest.mark.jax
@pytest.mark.parametrize("identity, discarded, target_id", [
    (2, 1, 18), (4, 0, 19),
], ids=("last-r3", "only-r5"))
def test_last_remaining_red_copy_stays_possible_without_false_duplication(
    identity, discarded, target_id,
):
    """Keep an untouched target's ordinary option beside the last useful copy.

    Args:
        identity: Original last-copy R3 or R5 identity index.
        discarded: Original publicly discarded-copy count, one R3 or zero R5.
        target_id: Fresh target's original stable ID after genuine source setup.
    """
    # , last-remaining-copy function.
    # Actual predecessor Plays admit a direct source. The R3 control really
    # discards its spare; R5 has only one standard copy without any discard.
    scenario = _last_remaining_r3() if identity == 2 else _last_remaining_r5()
    state = scenario.state
    word = 1 << identity
    assert int(scenario.authority.fireworks[0, 0].sum()) == identity
    assert int(scenario.authority.discard_pile[0, :, 0, identity].sum()) == discarded
    assert int(state.revealed_identities[0, 10]) == (identity if discarded else 0)
    assert int(state.hand_card_ids[0, 0, 0]) == 0
    assert int(state.hand_card_ids[0, 0, 4]) == target_id
    assert int(state.literal_masks[0, 0]) == 31
    assert int(state.literal_masks[0, target_id]) == hsm_types.FULL_IDENTITY_MASK
    assert not bool(state.literal_positive[0, target_id])

    # Every inspecting observer keeps the original's useful role separately
    # from a target possibility that cannot coexist with another useful copy.
    assert state.ready.good_touch_masks[0, :, 0, 0].tolist() == [word] * 3
    assert [int(value) & word for value in state.ready.grounded_masks[0, :, 0, 4]] == [word] * 3
    assert [int(value) & word for value in state.ready.duplicated_masks[0, :, 0, 4]] == [0] * 3
    assert state.capacity_overflow.tolist() == state.unresolved.tolist() == [False]

    # Canonical acting-owner diagnostics publish the same physically possible
    # identity without describing the sole surviving copy as duplicated.
    notes = scenario.inspect_cards().card_note_masks[0, 0]
    assert int(notes[0, hsm_types.CardNoteKind.GOOD_TOUCH]) == word
    assert int(notes[4, hsm_types.CardNoteKind.GROUNDED]) & word
    assert not int(notes[4, hsm_types.CardNoteKind.DUPLICATED]) & word


@pytest.mark.jax
def test_original_target_dependent_count_cannot_donate_to_hidden_target():
    """Keep Bob's R1/R2 uncertainty when Alice's R1 count uses Bob's own card."""

    # Old unmarked prefixes keep both focal originals off Chop. Fresh public
    # Trash focuses make the two real Red clues violate, preserving literal facts.
    scenario = _target_dependent_red_ones()
    state = scenario.state
    assert int(state.hand_card_ids[0, 0, 1]) == 1
    assert int(state.hand_card_ids[0, 1, 1]) == 6
    assert int(state.hand_card_ids[0, 2, 0]) == 10
    assert [int(state.literal_masks[0, card]) for card in (1, 6)] == [3, 3]
    assert int(scenario.authority.fireworks[0, 0].sum()) == 0
    assert int(scenario.authority.discard_pile[0, :, 0, 1].sum()) == 0

    # The newest newly touched originals are actual public Trash, never the
    # useful side originals. Rejected clues retain no accepted meanings.
    assert state.clues.giver[0, 14:16].tolist() == [2, 0]
    assert state.clues.target[0, 14:16].tolist() == [0, 1]
    assert state.clues.focus_card_ids[0, :, 14:16].tolist() == [[22, 23]] * 3
    assert state.clues.touched_card_ids[0, 14:16].tolist() == [
        [-1, 1, -1, -1, 22], [-1, 6, -1, -1, 23]]
    assert state.clues.accepted[0, :, 14:16].tolist() == [[False, False]] * 3
    assert state.clues.touch_masks[0, :, 14:16].tolist() == [[[0] * 5] * 2] * 3

    # Alice's SELF count knows R1 only because Bob and Cathy visibly hold the
    # two R2s. Concealing Bob restores both his grounded and supported identities.
    assert int(state.ready.grounded_masks[0, 0, 0, 1]) == 1
    assert int(state.ready.grounded_masks[0, 1, 0, 1]) == 3
    assert int(state.ready.support_masks[0, 1, 0, 1]) == 3
    assert state.ready.grounded_masks[0, :, 1, 1].tolist() == [3] * 3
    assert state.ready.support_masks[0, :, 1, 1].tolist() == [3] * 3
    assert state.ready.good_touch_masks[0, :, 0, 1].tolist() == [0] * 3
    assert state.ready.role_masks[0, :, 0, 1].tolist() == [[0] * 6] * 3
    assert state.ready.role_masks[0, :, 1, 1].tolist() == [[0] * 6] * 3
    assert [int(word) & 1 for word in state.ready.duplicated_masks[0, :, 1, 1]] == [0] * 3
    assert state.capacity_overflow.tolist() == state.unresolved.tolist() == [False]

    # The actual acting Alice receives the same honest Bob diagnostic scope.
    # No supported R1 is silently removed to make the negative duplicate trivial.
    boundary = scenario.inspect_cards()
    assert int(boundary.card_note_masks[0, 1, 1, hsm_types.CardNoteKind.GROUNDED]) == 3
    assert not int(boundary.card_note_masks[0, 1, 1, hsm_types.CardNoteKind.DUPLICATED]) & 1
