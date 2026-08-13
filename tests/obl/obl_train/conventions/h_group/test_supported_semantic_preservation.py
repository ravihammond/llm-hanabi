"""Short supported-seam preservation proofs for Level-1 H-Group meaning.

Each case starts from a real JAXMARL authority state, records accepted actions
through ``CanonicalReplay``, and evaluates only the final authority-legal
candidate through the selected runtime. This avoids compiling every prefix
action while preserving the same normalization, reduction, preparation,
exact-solve, and final-projection ownership used during training.
"""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import jaxmarl
import pytest

from llm_hanabi.game_seed import keys_from_game_seed_range
from obl.obl_train.conventions.h_group.replay import CanonicalReplay
from obl.obl_train.conventions.h_group.runtime import (
    evaluate_h_group_selected_action,
)


def _standard_identity_deck() -> tuple[int, ...]:
    """Return a complete standard deck as physical identity indices."""

    return tuple(
        identity for identity in range(25) for _ in range((3, 2, 2, 2, 1)[identity % 5])
    )


def _deck_with_prefix(identities: tuple[int, ...]) -> tuple[int, ...]:
    """Move exact physical identities to the front of a standard deck."""

    deck = list(_standard_identity_deck())
    for destination, identity in enumerate(identities):
        source = deck.index(identity, destination)
        deck[destination], deck[source] = deck[source], deck[destination]
    return tuple(deck)


def _replace_authority_deck(state: Any, identities: tuple[int, ...]) -> Any:
    """Return a real authority state with one physically valid deck order."""

    cards = jnp.stack(
        [
            jnp.outer(
                jax.nn.one_hot(identity // 5, 5),
                jax.nn.one_hot(identity % 5, 5),
            )
            for identity in _deck_with_prefix(identities)
        ]
    )
    dealt = state.player_hands.shape[0] * state.player_hands.shape[1]
    return state.replace(
        player_hands=cards[:dealt].reshape(state.player_hands.shape),
        deck=jnp.zeros_like(state.deck).at[dealt:].set(cards[dealt:]),
        cur_player_idx=jax.nn.one_hot(0, state.player_hands.shape[0]),
        seat_order=jnp.arange(state.player_hands.shape[0], dtype=jnp.int32),
    )


def _classify_after_replay(
    *,
    game_seed: int,
    num_players: int,
    accepted_action_ids: tuple[int, ...],
    candidate_action_id: int,
    dealt_prefix: tuple[int, ...] | None = None,
) -> tuple[bool, bool]:
    """Classify one candidate after canonical replay of accepted chronology."""

    reset_key = keys_from_game_seed_range(game_seed, 1)[0]
    authority = jaxmarl.make("hanabi", num_agents=num_players)
    _, authority_state = authority.reset(reset_key)
    if dealt_prefix is not None:
        authority_state = _replace_authority_deck(authority_state, dealt_prefix)

    replay = CanonicalReplay()
    lane = replay.initialize_from_authority(
        generation_id=replay.generation_id(reset_key),
        authority_state=authority_state,
    )
    for action_id in accepted_action_ids:
        lane = replay.advance(
            lane,
            selected_action_id=jnp.asarray(action_id, dtype=jnp.int32),
        )
    result = evaluate_h_group_selected_action(
        lane,
        selected_action_id=jnp.asarray(candidate_action_id, dtype=jnp.int32),
        num_players=num_players,
    )
    return bool(result.follows), bool(result.violates)


@pytest.mark.jax
def test_dead_suit_trash_survives_canonical_replay() -> None:
    """Dead-suit evidence licenses a non-chop discard after long chronology."""

    assert _classify_after_replay(
        game_seed=0,
        num_players=2,
        dealt_prefix=(0, 4, 10, 15, 20, 0, 3, 1, 2, 5, 0, 6, 7),
        accepted_action_ids=(10, 0, 18, 4, 17, 15, 0),
        candidate_action_id=0,
    ) == (True, False)


@pytest.mark.jax
def test_duplicate_trash_survives_canonical_replay() -> None:
    """Duplicate-copy evidence licenses discard independently of chop geometry."""

    assert _classify_after_replay(
        game_seed=0,
        num_players=2,
        dealt_prefix=(3, 5, 6, 7, 8, 3, 10, 11, 12, 13),
        accepted_action_ids=(18, 18, 10, 10),
        candidate_action_id=0,
    ) == (True, False)


@pytest.mark.jax
def test_prompt_unique_owner_survives_canonical_replay() -> None:
    """A uniquely owned Prompt meaning licenses the prompted action."""

    assert _classify_after_replay(
        game_seed=7,
        num_players=3,
        accepted_action_ids=(20, 13),
        candidate_action_id=26,
    ) == (True, False)


@pytest.mark.jax
def test_prompt_split_owner_is_rejected_after_canonical_replay() -> None:
    """A split Prompt ownership domain rejects the ambiguous action."""

    assert _classify_after_replay(
        game_seed=7,
        num_players=3,
        accepted_action_ids=(20, 25),
        candidate_action_id=26,
    ) == (False, True)


@pytest.mark.jax
def test_prompt_response_survives_canonical_replay() -> None:
    """The ordered response to an established Prompt remains licensed."""

    assert _classify_after_replay(
        game_seed=7,
        num_players=3,
        accepted_action_ids=(20, 13, 26, 18),
        candidate_action_id=7,
    ) == (True, False)


@pytest.mark.jax
def test_finesse_response_survives_canonical_replay() -> None:
    """A live Finesse Source licenses its ordered response."""

    assert _classify_after_replay(
        game_seed=10,
        num_players=3,
        accepted_action_ids=(18,),
        candidate_action_id=9,
    ) == (True, False)


@pytest.mark.jax
def test_finesse_retraction_survives_canonical_replay() -> None:
    """Retracting the Finesse Source removes the response license."""

    assert _classify_after_replay(
        game_seed=10,
        num_players=3,
        accepted_action_ids=(18, 4, 10, 10),
        candidate_action_id=9,
    ) == (False, True)
