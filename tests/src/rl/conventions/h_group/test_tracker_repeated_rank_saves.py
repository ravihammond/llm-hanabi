"""Replace focused Saves while keeping the original delayed Play alternatives."""

import pytest

from tests.src.rl.conventions.h_group import (
    clue_rule_test_support, recipient_meaning_test_support,
)


def _advance_complete(game, action):
    """Carry one legal real event without assuming that every filler follows.

    Args:
        game: Genuine authority and its returned current tracker state.
        action: Actual action for the natural current player.

    Returns:
        Complete selected verdict after carrying the returned public state.
    """
    # Unrelated discards refund tokens and move seats. Their convention verdict
    # is not a premise of the repeated clue's independent acceptance rule.
    selected = game.advance(action)
    assert selected.capacity_overflow.tolist() == selected.unresolved.tolist() == [False]
    return selected


def _accepted_original_save_boundary(save_class, rank):
    """Admit the first original rank clue beside its genuinely learned supplier.

    Args:
        save_class: Original Two, Five or Critical protection class.
        rank: Zero-based rank of the original and repeated focus clues.

    Returns:
        Actual Bob boundary after Alice's accepted original focus clue.
    """
    # Two retains the source's independent nonpositive Cathy W2 premise. Its
    # established duplicate exclusion must not be reversed by a repeated clue.
    if save_class == "two":
        game = recipient_meaning_test_support.unknown_one_with_declared_white_two()
    else:
        # Every reserved Five draw is already publicly dead at this boundary.
        # These still available copies keep later genuine draws from removing
        # a unique future Five merely because the old fixture never moved hands.
        draws = (16, 21, 2, 7, 12, 17, 22, 8, 13) if save_class == "five" else ()
        game = recipient_meaning_test_support.established_save_boundary(
            save_class, giver_owned=False, future_draws=draws)
    preview = game.evaluate((20 + rank,))
    selected = _advance_complete(game, 20 + rank)
    for name in ("follows", "violations", "capacity_overflow", "unresolved"):
        assert getattr(selected, name).tolist() == getattr(preview, name)[:, 0].tolist()
    assert selected.follows.tolist() == [True]
    assert selected.violations.tolist() == [False]
    return game


def _assert_focus_meanings(game, focus, play, ready, saved, category):
    """Read the same original focus's meanings without changing the actor.

    Args:
        game: Genuine current authority and returned selected tracker state.
        focus: Stable original Bob focus whose hand position remains zero.
        play: Independently expected admitted immediate and delayed Play word.
        ready: Independently expected currently ready subset of that Play.
        saved: Independently expected remaining named protection word.
        category: Original Five, Two or Critical role index.
    """
    # All three observers keep separate scopes; a repeated focus must not borrow
    # another card's old meaning or convert a delayed identity into permission.
    assert int(game.state.hand_card_ids[0, 1, 0]) == focus
    categories, readiness = recipient_meaning_test_support.recipient_categories(
        game.state, game.authority)
    assert categories[0, :, 0, 0].tolist() == [play] * 3
    assert categories[0, :, 0, category].tolist() == [saved] * 3
    assert readiness[0, :, 0, 0].tolist() == [ready] * 3
    assert game.state.capacity_overflow.tolist() == game.state.unresolved.tolist() == [False]


@pytest.mark.jax
@pytest.mark.parametrize(
    ("save_class", "repeats", "rank", "focus", "play", "ready", "saved", "category"),
    (("two", 1, 1, 5, 2099266, 2112, 2097154, 4),
     ("five", 1, 4, 19, 17318416, 16896, 17301520, 3),
     ("critical", 1, 2, 8, 4329604, 4224, 4194308, 5),
     ("five", 4, 4, 19, 17318416, 16896, 17301520, 3)),
    ids=("two", "five", "critical", "three-further-equivalent-five-reclues"))
def test_repeated_rank_retires_only_save_and_preserves_delayed_plays(
        save_class, repeats, rank, focus, play, ready, saved, category):
    """Keep all original admitted Plays after each genuine same-focus reclue.

    Args:
        save_class: Every original this fixture named protection class.
        repeats: First retirement, plus the three equivalent repeats.
        rank: Zero-based original and repeated rank-clue value.
        focus: Stable original Bob focus throughout the complete history.
        play: Complete admitted Play word, retaining current duplicate policy.
        ready: Ready subset that never authorizes the delayed alternatives.
        saved: Original independent named Save word before the first repeat.
        category: Original Five, Two or Critical role index.
    """
    # This fixture preserves three Save families. Its old W2 Play is superseded by
    # the independently known W2 duplicate rule already retained in this fixture.
    game = _accepted_original_save_boundary(save_class, rank)
    _assert_focus_meanings(game, focus, play, ready, saved, category)
    for repeat in range(repeats):
        if repeat:
            # Cathy's unchanged hand contains only public-dead Ones. This real
            # clue spends a token without moving Bob's originals or granting a
            # useful role, so repeated rotations cannot fill the token bank.
            _advance_complete(game, 25)
        _advance_complete(game, 4)
        assert int(game.authority.cur_player_idx[0].argmax()) == 2
        preview, diagnostic = clue_rule_test_support.inspect_clue(game, 25 + rank)
        assert diagnostic.focus_card_ids.tolist() == [[focus]]
        selected = _advance_complete(game, 25 + rank)
        for name in ("follows", "violations", "capacity_overflow", "unresolved"):
            assert getattr(selected, name).tolist() == getattr(preview, name).tolist()
        assert selected.follows.tolist() == [True]
        assert selected.violations.tolist() == [False]
        _assert_focus_meanings(game, focus, play, ready, 0, category)
        bank = game.state.clues
        same_focus = bank.accepted & (bank.focus_card_ids == focus)
        active_saves = bank.save_routes.alive & ~bank.save_routes.retired
        assert not bool((active_saves & same_focus[..., None]).any())

    # Actual Alice discards a side card to reach Bob's natural turn. Retiring a
    # Save does not make the still delayed Red/White/Blue Plays immediately safe.
    _advance_complete(game, 4)
    assert int(game.authority.cur_player_idx[0].argmax()) == 1
    _assert_focus_meanings(game, focus, play, ready, 0, category)
    verdict = game.evaluate((5,))
    assert verdict.follows.tolist() == [[False]]
    assert verdict.violations.tolist() == [[True]]
    assert verdict.capacity_overflow.tolist() == verdict.unresolved.tolist() == [[False]]
