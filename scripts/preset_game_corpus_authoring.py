"""Generate one temporary offline Willflame corpus candidate."""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping

import jax.numpy as jnp
import jaxmarl
import numpy as np

from hanabi_live.adapters.jaxmarl_layout import resolve_seeded_initial_layout
from llm_hanabi.game_seed import key_from_game_seed, runtime_key_from_game_seed
from willflame_interface.bridge import (
    ACTION_END,
    HandOrderTracker,
    bot_action_to_jax,
    extract_deck_order,
    fireworks_score,
    pairs_to_bot_deck,
)
from willflame_interface.native_self_play import run_native_self_play

from obl.obl_train.conventions.h_group.replay import CanonicalReplay
from obl.obl_train.conventions.h_group.profiler.preset import ProfileStepState
from obl.obl_train.conventions.h_group.profiler.transition import accept_transition

NUM_PLAYERS = 5
HAND_SIZE = 4
MAX_NATURAL_ACTION_ID = 47
MAX_TRANSITIONS = 72
DECK_SIZE = 50
ARTIFACT_KIND = "temporary_generation_candidate"
CORPUS_GENERATION_TIMEOUT_SECONDS = 600.0


@dataclass(frozen=True)
class CandidateTerminalFacts:
    """Terminal facts retained separately from the natural action history."""

    authority_turn_count: int
    canonical_transition_count: int
    raw_jaxmarl_score: int
    physical_fireworks_score: int
    firework_heights: tuple[int, ...]
    information_tokens: int
    life_tokens: int
    remaining_deck_count: int
    raw_last_round_count: int
    life_exhausted: bool
    fireworks_complete: bool
    deck_exhausted: bool
    authority_terminal: bool
    archive_terminal: bool


@dataclass(frozen=True)
class GeneratedGameCandidate:
    """One validated in-memory candidate, never a published corpus record."""

    artifact_kind: str
    game_seed: int
    deck_order: tuple[tuple[int, int], ...]
    seat_order: tuple[int, ...]
    roster_players_by_seat: tuple[str, ...]
    canonical_action_ids: tuple[int, ...]
    native_score: int
    terminal_facts: CandidateTerminalFacts


def generate_game_candidate(game_seed: int) -> GeneratedGameCandidate:
    """Generate and validate one five-player Level-1 Willflame game offline."""

    layout = resolve_seeded_initial_layout(game_seed, num_players=NUM_PLAYERS)
    authority, replay, state = _initialize_authorities(game_seed)
    if extract_deck_order(
        state.authority_state,
        num_players=NUM_PLAYERS,
        hand_size=HAND_SIZE,
    ) != layout.deck_order:
        raise RuntimeError("Direct-reset authority Deck Order diverged from Game Seed layout.")
    if np.asarray(state.authority_state.seat_order).tolist() != layout.seat_order:
        raise RuntimeError("Direct-reset authority Seat Order diverged from Game Seed layout.")

    players = tuple(f"Roster Player {index}" for index in layout.seat_order)
    bot_deck = pairs_to_bot_deck(layout.deck_order)
    native = run_native_self_play(
        deck=bot_deck,
        players=list(players),
        convention="HGroup",
        level=1,
        variant="No Variant",
        timeout_seconds=CORPUS_GENERATION_TIMEOUT_SECONDS,
    )
    natural_actions = _remove_final_end(native.get("actions"))
    final_state, action_ids = _replay_natural_actions(
        authority, replay, state, natural_actions
    )
    terminal = _terminal_facts(final_state)
    native_score = _non_boolean_int(native.get("score"), "native score")
    if native_score != terminal.physical_fireworks_score:
        raise RuntimeError("Willflame and raw authority physical scores diverged.")
    return GeneratedGameCandidate(
        artifact_kind=ARTIFACT_KIND,
        game_seed=game_seed,
        deck_order=tuple(layout.deck_order),
        seat_order=tuple(layout.seat_order),
        roster_players_by_seat=players,
        canonical_action_ids=action_ids,
        native_score=native_score,
        terminal_facts=terminal,
    )


def _initialize_authorities(
    game_seed: int,
) -> tuple[Any, CanonicalReplay, ProfileStepState]:
    """Direct-reset Game Authority and initialize its canonical archive."""

    authority = jaxmarl.make("hanabi", num_agents=NUM_PLAYERS)
    replay = CanonicalReplay()
    reset_key = key_from_game_seed(game_seed)
    _, authority_state = authority.reset(reset_key)
    hsm_lane = replay.initialize_from_authority(
        generation_id=replay.generation_id(reset_key),
        authority_state=authority_state,
    )
    return authority, replay, ProfileStepState(
        authority_state=authority_state,
        hsm_lane=hsm_lane,
        rng=runtime_key_from_game_seed(game_seed),
        active=jnp.asarray(True, dtype=jnp.bool_),
        replay_valid=jnp.asarray(True, dtype=jnp.bool_),
    )


def _remove_final_end(raw_actions: Any) -> tuple[Mapping[str, int], ...]:
    """Remove exactly one trailing Willflame END without translating it."""

    if not isinstance(raw_actions, list) or not raw_actions:
        raise RuntimeError("Willflame returned no action history.")
    end_positions = [
        index
        for index, action in enumerate(raw_actions)
        if isinstance(action, dict) and action.get("type") == ACTION_END
    ]
    if end_positions != [len(raw_actions) - 1]:
        raise RuntimeError("Willflame history must contain exactly one final END marker.")
    natural = tuple(raw_actions[:-1])
    if not natural or len(natural) > MAX_TRANSITIONS:
        raise RuntimeError("Willflame returned an empty or oversized natural history.")
    return natural


def _replay_natural_actions(
    authority: Any,
    replay: CanonicalReplay,
    initial_state: ProfileStepState,
    actions: tuple[Mapping[str, int], ...],
) -> tuple[ProfileStepState, tuple[int, ...]]:
    """Convert and accept every natural action once through both owners."""

    state = initial_state
    tracker = HandOrderTracker(num_players=NUM_PLAYERS, hand_size=HAND_SIZE)
    action_ids: list[int] = []
    for index, action in enumerate(actions):
        actor = int(np.argmax(np.asarray(state.authority_state.cur_player_idx)))
        action_id = bot_action_to_jax(action, actor=actor, tracker=tracker)
        if not 0 <= action_id <= MAX_NATURAL_ACTION_ID:
            raise RuntimeError(f"Willflame action converted to sentinel ID {action_id}.")
        result = accept_transition(
            authority,
            replay,
            authority_state=state.authority_state,
            hsm_lane=state.hsm_lane,
            rng=state.rng,
            action_id=jnp.asarray(action_id, dtype=jnp.int32),
        )
        is_final = index == len(actions) - 1
        if not bool(result.evidence.accepted & result.evidence.archive_consistent):
            raise RuntimeError(f"Action {index} is not authority-valid at its boundary.")
        if bool(result.evidence.returned_episode) != is_final:
            raise RuntimeError(f"Action {index} has incorrect terminal chronology.")
        tracker.apply_bot_action(actor=actor, action=action)
        action_ids.append(action_id)
        state = ProfileStepState(
            result.authority_state,
            result.hsm_lane,
            result.rng,
            ~result.evidence.returned_episode,
            result.evidence.archive_consistent,
        )
    return state, tuple(action_ids)


def _terminal_facts(state: ProfileStepState) -> CandidateTerminalFacts:
    """Project matching terminal authority and archive facts."""

    authority = state.authority_state
    archive = state.hsm_lane.archive
    transition_count = int(archive.transition_count)
    firework_heights = tuple(
        int(value) for value in np.asarray(authority.fireworks).sum(axis=1).tolist()
    )
    authority_terminal = bool(authority.terminal)
    archive_terminal = bool(archive.terminal[transition_count])
    if not authority_terminal or not archive_terminal:
        raise RuntimeError("Retained final action did not terminate both state owners.")
    return CandidateTerminalFacts(
        authority_turn_count=int(authority.turn),
        canonical_transition_count=transition_count,
        raw_jaxmarl_score=int(authority.score),
        physical_fireworks_score=fireworks_score(authority.fireworks),
        firework_heights=firework_heights,
        information_tokens=int(np.asarray(authority.info_tokens).sum()),
        life_tokens=int(np.asarray(authority.life_tokens).sum()),
        remaining_deck_count=max(0, DECK_SIZE - int(authority.num_cards_dealt)),
        raw_last_round_count=int(authority.last_round_count),
        life_exhausted=bool(authority.out_of_lives),
        fireworks_complete=sum(firework_heights) == 25,
        deck_exhausted=int(authority.num_cards_dealt) >= DECK_SIZE,
        authority_terminal=authority_terminal,
        archive_terminal=archive_terminal,
    )


def _non_boolean_int(value: Any, name: str) -> int:
    """Normalize a JSON integer without accepting Boolean aliases."""

    if isinstance(value, bool) or not isinstance(value, int):
        raise RuntimeError(f"Willflame {name} must be an integer.")
    return value


def build_trusted_action_sequences(
    candidates: Iterable[GeneratedGameCandidate],
) -> list[list[int]]:
    """Project ten ordered generated games into the trusted runtime asset."""

    ordered = list(candidates)
    if len(ordered) != 10:
        raise ValueError("Preset Game authoring requires exactly ten candidates.")
    if any(candidate.game_seed != index for index, candidate in enumerate(ordered)):
        raise ValueError("Generated candidates must be ordered by Game Seed.")
    return [list(candidate.canonical_action_ids) for candidate in ordered]


def canonical_asset_bytes(action_sequences: list[list[int]]) -> bytes:
    """Encode reviewed trusted action sequences as compact deterministic JSON."""

    return (json.dumps(action_sequences, separators=(",", ":")) + "\n").encode("utf-8")


def publish_asset_bytes(payload: bytes, destination: Path) -> None:
    """Atomically replace the reviewed trusted asset without runtime validation."""

    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        dir=destination.parent,
        prefix=f".{destination.name}.",
    )
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary_name, destination)
    except BaseException:
        Path(temporary_name).unlink(missing_ok=True)
        raise
