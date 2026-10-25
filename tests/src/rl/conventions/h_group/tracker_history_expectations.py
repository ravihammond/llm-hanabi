"""Check public history and stated convention facts without a second tracker."""

import numpy as np

from tests.src.rl.conventions.h_group import assertion_support


ONES = 1_082_401
THREES = 4_329_604
YELLOW = 31 << 5


def assert_public_records(state, authority):
    """Compare every held original with the real environment's literal evidence.

    Args:
        state: Canonical singleton tracker after a genuine selected transition.
        authority: Corresponding unbatched JAXMARL authority.
    """
    # JAXMARL owns literal clues. These sums only encode its identity indicators;
    # they do not calculate convention support, matching, roles or readiness.
    cards = np.asarray(state.hand_card_ids[0])
    knowledge = np.asarray(authority.card_knowledge).reshape(5, 4, 25)
    weights = np.asarray([1 << identity for identity in range(25)], np.uint32)
    literal = (knowledge * weights).sum(-1, dtype=np.uint32)
    positive = np.any((np.asarray(authority.colors_revealed) != 0)
                      | (np.asarray(authority.ranks_revealed) != 0), axis=-1)
    literal_ledger = np.asarray(state.literal_masks[0])
    positive_ledger = np.asarray(state.literal_positive[0])
    support = np.asarray(state.ready.support_masks[0])
    ground = np.asarray(state.ready.grounded_masks[0])
    good = np.asarray(state.ready.good_touch_masks[0])
    held = cards[cards >= 0]
    assert len(set(held.tolist())) == len(held)
    for owner, slot in np.ndindex(cards.shape):
        original = int(cards[owner, slot])
        if original < 0:
            assert not np.asarray(state.ready.role_masks[0, :, owner, slot]).any()
            assert not np.asarray(state.ready.ready_masks[0, :, owner, slot]).any()
            continue
        assert int(literal_ledger[original]) == int(literal[owner, slot])
        assert bool(positive_ledger[original]) == bool(positive[owner, slot])
        for observer in range(5):
            supported = int(support[observer, owner, slot])
            grounded = int(ground[observer, owner, slot])
            useful = int(good[observer, owner, slot])
            assert supported & ~grounded == 0, (observer, original)
            assert useful & ~supported == 0, (observer, original)


def assert_original_transition(previous, current, before, after, action):
    """Check real reveals, original membership and fresh draws for every observer.

    Args:
        previous: Original pre-action tracker state.
        current: Returned next tracker state.
        before: Real unbatched authority before the action.
        after: Real unbatched authority after the action.
        action: Actual canonical selected action ID.
    """
    # Stable IDs follow the physical deal counter. A draw never inherits the
    # departed original's clue membership, named response or useful-touch note.
    expected = np.asarray(previous.hand_card_ids[0]).copy()
    if action < 8:
        actor, slot = int(np.argmax(before.cur_player_idx)), action % 4
        original = int(expected[actor, slot])
        identity = int(np.asarray(before.player_hands[actor, slot]).argmax())
        assert int(current.revealed_identities[0, original]) == identity
        remaining = [card for position, card in enumerate(expected[actor])
                     if position != slot and card >= 0]
        if int(after.num_cards_dealt) > int(before.num_cards_dealt):
            drawn = int(before.num_cards_dealt)
            remaining.append(drawn)
            assert int(current.literal_masks[0, drawn]) == (1 << 25) - 1
            assert not bool(current.literal_positive[0, drawn])
            draw_slot = len(remaining) - 1
            for field in ("good_touch_masks", "role_masks", "ready_masks",
                          "condition_flags", "useful_copy_guaranteed"):
                assert not np.asarray(getattr(current.ready, field)[0, :, actor, draw_slot]).any()
        expected[actor] = remaining + [-1] * (4 - len(remaining))
        np.testing.assert_array_equal(current.clues.play_routes.candidate_ids,
                                      previous.clues.play_routes.candidate_ids)
        np.testing.assert_array_equal(current.clues.play_routes.record_ids,
                                      previous.clues.play_routes.record_ids)
    np.testing.assert_array_equal(current.hand_card_ids[0], expected)
    assert_public_records(current, after)


def assert_focus_identity(state, original, identity, *, literal):
    """Require the stated useful Play identity in each observer's original focus.

    Args:
        state: Canonical state produced by the specified public clue history.
        original: Independently specified original focus card ID.
        identity: Independently specified zero-based useful physical identity.
        literal: Complete independently stated literal color or rank word.
    """
    # The scenarios specify this true useful meaning, while other compatible
    # interpretations may remain. Do not equate physical identity with certainty.
    owner, slot = assertion_support.card_location(state, original)
    word = 1 << identity
    for observer in range(5):
        assertion_support.assert_card_facts(state, observer, original,
                                           literal=literal, positive=True)
        for field in ("support_masks", "good_touch_masks"):
            assert int(getattr(state.ready, field)[0, observer, owner, slot]) & word
        assert int(state.ready.role_masks[0, observer, owner, slot, 0]) & word
        assert int(state.ready.role_masks[0, observer, owner, slot, 0]) & ~literal == 0


def assert_opening_knowledge(state, seed):
    """Keep original focus permissions separate from the opening side touches.

    Args:
        state: Canonical state immediately after the original first clue.
        seed: One of the three fixed public history controls.
    """
    # Rank1 has five immediately playable meanings. Only its chosen original
    # focus is named Play; the other touched Ones acquire Good Touch alone.
    if seed in (0, 1):
        focus, side = (7, (6,)) if seed == 0 else (4, (6, 7))
        for observer in range(5):
            assertion_support.assert_card_facts(
                state, observer, focus, literal=ONES, positive=True,
                support=ONES, good_touch=ONES, play=ONES, ready_play=ONES,
                prompt=0, finesse=0, ready_prompt=0, ready_finesse=0)
            for original in side:
                assertion_support.assert_card_facts(
                    state, observer, original, literal=ONES, positive=True,
                    support=ONES, good_touch=ONES, play=0, prompt=0, finesse=0)
    else:
        # The Yellow clue touches Bob's original Y1/Y5/Y3. It must retain its
        # true Y1 Play without silently identifying the other yellow originals.
        assert_focus_identity(state, 4, 5, literal=YELLOW)
        for observer in range(5):
            for original in (6, 7):
                assertion_support.assert_card_facts(state, observer, original,
                                                   literal=YELLOW, positive=True)


def assert_first_response(state, seed):
    """Keep the unplayed original side information after the first focus leaves.

    Args:
        state: Canonical state following the original opening clue and play.
        seed: Original public seed selecting the fixed side-touch identities.
    """
    # Publicly played G1/R1/Y1 becomes permanently useless, while the original
    # B1, Y1, Y5 or Y3 side card keeps its independent useful identity.
    focus, sides, dead = ((7, ((6, 20),), 10),
                          (4, ((6, 20), (7, 5)), 0),
                          (4, ((6, 9), (7, 7)), 5))[seed]
    assert focus not in np.asarray(state.hand_card_ids)
    for original, identity in sides:
        owner, slot = assertion_support.card_location(state, original)
        for observer in range(5):
            good = int(state.ready.good_touch_masks[0, observer, owner, slot])
            assert good & (1 << identity)
            assert not good & (1 << dead)
            assertion_support.assert_card_facts(state, observer, original,
                                               play=0, prompt=0, finesse=0)


def assert_next_focus(state, seed):
    """Check each new original clue's actual useful focus in every observer.

    Args:
        state: Canonical state following the third public move.
        seed: Original public seed selecting its independently stated focus.
    """
    # The three genuine clues focus Donald's Y1, Alice's W2 and Emily's R1.
    # Their color literals remain broader than their independently useful roles.
    original, identity, literal = ((12, 5, YELLOW),
                                   (2, 16, 31 << 15), (19, 0, 31))[seed]
    assert_focus_identity(state, original, identity, literal=literal)


def assert_fourth_move(state, seed):
    """Retain the first connected response and the following original meaning.

    Args:
        state: Canonical state following the fourth public move.
        seed: Fixed public seed selecting the response-chain control.
    """
    if seed == 0:
        # Donald answered his original Y1. The untouched Y3 side card keeps
        # useful information rather than acquiring that departed Play duty.
        assert 12 not in np.asarray(state.hand_card_ids)
        for observer in range(5):
            assertion_support.assert_card_facts(state, observer, 14,
                                               literal=YELLOW, positive=True, play=0)
            assert int(state.ready.good_touch_masks[0, observer, 3, 1]) & (1 << 7)
    elif seed == 1:
        # Cathy's own reading and Emily's foreign model retain both original
        # Red3/White3 meanings. The W1 response has not yet selected between them.
        assert_focus_identity(state, 10, 17, literal=THREES)
        for observer in (2, 4):
            assertion_support.assert_card_facts(state, observer, 10,
                                               play=(1 << 2) | (1 << 17))
    else:
        # Original Y1 is public; the new Yellow clue must retain Alice's Y2.
        assert_focus_identity(state, 0, 6, literal=YELLOW)


def assert_history_checkpoint(state, seed, boundary):
    """Apply only independently stated local expectations at named boundaries.

    Args:
        state: Canonical returned tracker state, never an expected-answer source.
        seed: Original public game seed.
        boundary: Number of genuine moves selected in that game.
    """
    # These original prefixes have no discard at all. Each observer therefore
    # independently remains in Early Game; later histories may end it differently.
    if boundary <= 5:
        assert state.early_game.tolist() == [[True] * 5]
    if boundary == 1:
        assert_opening_knowledge(state, seed)
    elif boundary == 2:
        assert_first_response(state, seed)
    elif boundary == 3:
        assert_next_focus(state, seed)
    elif boundary == 4:
        assert_fourth_move(state, seed)
    elif seed == 1 and boundary == 5:
        # The original Emily W1 has left; Cathy and Emily still retain both
        # Threes. Alice's future untrusted Red play cannot choose one for them.
        assert 19 not in np.asarray(state.hand_card_ids)
        assert_focus_identity(state, 10, 17, literal=THREES)
        for observer in (2, 4):
            assertion_support.assert_card_facts(state, observer, 10,
                                               play=(1 << 2) | (1 << 17))
