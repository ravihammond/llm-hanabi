"""Highest-level semantic validation for Preset Game Corpus v1."""

from __future__ import annotations

from dataclasses import asdict

import jax.numpy as jnp
import jaxmarl
import numpy as np

from hanabi_live.adapters.jaxmarl_layout import resolve_seeded_initial_layout
from llm_hanabi.game_seed import key_from_game_seed, runtime_key_from_game_seed
from willflame_interface.bridge import fireworks_score

from ..replay import CanonicalReplay
from .corpus_types import PresetGame, PresetGameCorpus
from .preset import ProfileStepState
from .transition import accept_transition

DECK_SIZE = 50


def validate_corpus_semantics(corpus: PresetGameCorpus) -> None:
    """Direct-reset and replay every game through both production owners."""

    for game in corpus.games:
        _validate_game(corpus, game)


def _validate_game(corpus: PresetGameCorpus, game: PresetGame) -> None:
    """Validate one complete game, its chronology, and exact terminal truth."""

    layout = resolve_seeded_initial_layout(game.game_seed, num_players=5)
    if tuple(layout.deck_order) != game.deck_order:
        raise ValueError(f"Game Index {game.game_index} Deck Order diverged.")
    if tuple(layout.seat_order) != game.seat_order:
        raise ValueError(f"Game Index {game.game_index} Seat Order diverged.")
    authority = jaxmarl.make("hanabi", num_agents=corpus.num_players)
    replay = CanonicalReplay()
    reset_key = key_from_game_seed(game.game_seed)
    _, authority_state = authority.reset(reset_key)
    lane = replay.initialize_from_authority(
        generation_id=replay.generation_id(reset_key),
        authority_state=authority_state,
    )
    state = ProfileStepState(
        authority_state,
        lane,
        runtime_key_from_game_seed(game.game_seed),
        jnp.asarray(True),
        jnp.asarray(True),
    )
    for index, action_id in enumerate(game.canonical_action_ids):
        state = _validate_action(authority, replay, state, game, index, action_id)
    observed = _terminal_document(state)
    if observed != asdict(game.terminal_facts):
        raise ValueError(
            f"Game Index {game.game_index} terminal facts diverged: "
            f"expected {asdict(game.terminal_facts)!r}, observed {observed!r}."
        )


def _validate_action(
    authority: object,
    replay: CanonicalReplay,
    state: ProfileStepState,
    game: PresetGame,
    index: int,
    action_id: int,
) -> ProfileStepState:
    """Check one pre-action boundary and advance both owners exactly once."""

    before_boundary = int(state.hsm_lane.archive.transition_count)
    if before_boundary != index or int(state.authority_state.turn) != index:
        raise ValueError(f"Game Index {game.game_index} boundary {index} diverged.")
    result = accept_transition(
        authority,
        replay,
        authority_state=state.authority_state,
        hsm_lane=state.hsm_lane,
        rng=state.rng,
        action_id=jnp.asarray(action_id, dtype=jnp.int32),
    )
    final = index == len(game.canonical_action_ids) - 1
    if not bool(result.evidence.accepted & result.evidence.archive_consistent):
        raise ValueError(
            f"Game Index {game.game_index} action {action_id} is invalid at boundary {index}."
        )
    if bool(result.evidence.returned_episode) != final:
        raise ValueError(f"Game Index {game.game_index} terminal chronology diverged.")
    if int(result.hsm_lane.archive.transition_count) != index + 1:
        raise ValueError(f"Game Index {game.game_index} archive did not advance once.")
    if int(result.authority_state.turn) != index + 1:
        raise ValueError(
            f"Game Index {game.game_index} authority did not advance once."
        )
    return ProfileStepState(
        result.authority_state,
        result.hsm_lane,
        result.rng,
        ~result.evidence.returned_episode,
        result.evidence.archive_consistent,
    )


def _terminal_document(state: ProfileStepState) -> dict[str, object]:
    """Project terminal facts from independently advanced production state."""

    authority = state.authority_state
    archive = state.hsm_lane.archive
    transition_count = int(archive.transition_count)
    heights = tuple(int(value) for value in np.asarray(authority.fireworks).sum(axis=1))
    return {
        "authority_turn_count": int(authority.turn),
        "canonical_transition_count": transition_count,
        "raw_jaxmarl_score": int(authority.score),
        "physical_fireworks_score": fireworks_score(authority.fireworks),
        "firework_heights": heights,
        "information_tokens": int(np.asarray(authority.info_tokens).sum()),
        "life_tokens": int(np.asarray(authority.life_tokens).sum()),
        "remaining_deck_count": max(0, DECK_SIZE - int(authority.num_cards_dealt)),
        "raw_last_round_count": int(authority.last_round_count),
        "life_exhausted": bool(authority.out_of_lives),
        "fireworks_complete": sum(heights) == 25,
        "deck_exhausted": int(authority.num_cards_dealt) >= DECK_SIZE,
        "authority_terminal": bool(authority.terminal),
        "archive_terminal": bool(archive.terminal[transition_count]),
    }
