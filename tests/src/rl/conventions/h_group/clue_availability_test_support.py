"""Reach the original public-Trash board beside an independently useful clue."""

import copy
from functools import lru_cache

import jax.numpy as jnp

from tests.src.rl.conventions.h_group import scenario_support


@lru_cache
def _public_known_trash_boundary(early):
    """Earn both original phase controls without moving Alice's known Red1.

    Args:
        early: Preserve opening phase, or end it by Bob's actual live Chop discard.

    Returns:
        Genuine Alice turn with the original physical hand and public Red1 stack.
    """
    # The source explicitly supplied exact unmarked R1 knowledge. A real Bob
    # play makes it Trash; the later control also removes an extra original R4.
    other = (1, 7, 13, 19, 0) if early else (3, 1, 7, 13, 0)
    draws = (20,) if early else (19, 20)
    game = scenario_support.Scenario(
        2, {0: (0, 6, 12, 18, 24), 1: other}, draws=draws)
    public = game.authority
    game.authority = public.replace(card_knowledge=
        public.card_knowledge.at[0, 0, 0].set(
            (jnp.arange(25) == 0).astype(public.card_knowledge.dtype)))
    game.state = game.operations.initialize(game.authority)
    for action in ((11, 9) if early else (11, 9, 11, 0)):
        selected = game.advance(action)
        assert selected.capacity_overflow.tolist() == selected.unresolved.tolist() == [False]

    # Public movement produces the same final hands in both controls. Only the
    # real nonexpendable Chop removal changes each observer's retained phase.
    assert game.authority.fireworks.sum(-1).tolist() == [[1, 0, 0, 0, 0]]
    assert game.authority.player_hands[0, 1].reshape(5, 25).argmax(-1).tolist() == [1, 7, 13, 19, 20]
    assert game.state.hand_card_ids[0, 0].tolist() == [0, 1, 2, 3, 4]
    assert game.state.ready.support_masks[0, :, 0, 0].tolist() == [1, 1]
    assert not bool(game.state.literal_positive[0, 0])
    assert game.state.early_game.tolist() == [[early, early]]
    return game


def known_trash_boundary(early, clue_available):
    """Keep the original phase and zero/one-token controls independent.

    Args:
        early: Public phase earned by the cached genuine event prefix.
        clue_available: Original public token premise enabling the useful Red2 clue.

    Returns:
        Independent event holder with shared immutable original public inputs.
    """
    # Token availability was an explicit source input, not learned knowledge.
    # Copy only the holder so a later actual selected event cannot edit its peer.
    game = copy.copy(_public_known_trash_boundary(early))
    tokens = jnp.zeros_like(game.authority.info_tokens).at[0, 0].set(int(clue_available))
    game.authority = game.authority.replace(info_tokens=tokens)
    return game
