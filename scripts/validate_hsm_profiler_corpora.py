"""Independently validate every committed HSM profiler corpus game."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
import sys
from typing import Any, Sequence

import jax
import jax.numpy as jnp
import jaxmarl
import numpy as np

from hanabi_live.adapters.jaxmarl_layout import resolve_seeded_initial_layout
from rl.game.game_seed import key_from_game_seed, runtime_key_from_game_seed
from rl.hsm_profiler.corpus import load_corpus
from willflame_interface.bridge import extract_deck_order, fireworks_score


_EXPECTED_WILLFLAME_SCORES = {
    2: (25, 25, 22, 22, 25, 23, 25, 25, 25, 22),
    3: (25, 25, 24, 22, 25, 23, 25, 25, 22, 24),
    4: (23, 25, 24, 22, 23, 24, 21, 25, 23, 22),
    5: (23, 22, 22, 19, 22, 23, 23, 23, 23, 20),
}


@dataclass(frozen=True)
class GameValidation:
    """Audited seed facts printed by the external validator."""

    num_players: int
    game_seed: int
    deck_digest: str
    initial_hand_digest: str
    seat_order: tuple[int, ...]
    action_count: int
    terminal_score: int


def _digest(value: Sequence[Any]) -> str:
    """Return a stable SHA-256 digest for one JSON-compatible sequence.

    Args:
        value: Sequence whose compact JSON representation is hashed.

    Returns:
        Hexadecimal digest of the encoded sequence.
    """

    # Encode the sequence consistently before hashing its bytes.
    payload = json.dumps(value, separators=(",", ":"))
    return sha256(payload.encode("utf-8")).hexdigest()


def _validate_document(document: Any, num_players: int) -> list[list[int]]:
    """Validate the topology corpus's compact list-of-action-lists schema.

    Args:
        document: Decoded corpus document.
        num_players: Player count used to identify invalid corpus entries.

    Returns:
        The validated action histories in their original order.
    """

    # Check the corpus shape before inspecting each saved action history.
    if not isinstance(document, list) or len(document) != 10:
        raise ValueError(f"{num_players}p corpus must contain exactly 10 games")
    for game_seed, actions in enumerate(document):
        if not isinstance(actions, list) or not actions:
            raise ValueError(f"{num_players}p seed {game_seed} has no action history")
        if any(isinstance(action, bool) or not isinstance(action, int) for action in actions):
            raise ValueError(f"{num_players}p seed {game_seed} has a non-integer action")
    return document


def _environment_actions(
    environment: Any, acting_roster: int, action_id: int
) -> dict[str, jax.Array]:
    """Place one action on the acting roster coordinate and no-op elsewhere.

    Args:
        environment: Authority environment defining agents and action coordinates.
        acting_roster: Roster player receiving the selected action.
        action_id: Natural action selected for the current turn.

    Returns:
        An action array for every roster agent.
    """

    # Give the acting player its move and fill other roster positions with no-ops.
    return {
        agent: jnp.asarray(
            action_id if roster == acting_roster else environment.num_moves - 1,
            dtype=jnp.int32,
        )
        for roster, agent in enumerate(environment.agents)
    }


def _validate_history(
    environment: Any,
    state: Any,
    actions: list[int],
    *,
    num_players: int,
    game_seed: int,
) -> Any:
    """Replay one history and enforce legality and exact terminal chronology.

    Args:
        environment: Authority environment used for the replay.
        state: Initial authority state for this game.
        actions: Saved natural actions in chronological order.
        num_players: Player count included in error messages.
        game_seed: Seed supplying the runtime random-key stream.

    Returns:
        The authority state after the complete action history.
    """

    # Replay actions with the established key stream and reject invalid turn boundaries.
    rng = runtime_key_from_game_seed(game_seed)
    for turn, action_id in enumerate(actions):
        if not 0 <= action_id < environment.num_moves - 1:
            raise ValueError(
                f"{num_players}p seed {game_seed} turn {turn}: "
                f"action {action_id} is outside the natural action range"
            )

        acting_seat = int(np.argmax(np.asarray(state.cur_player_idx)))
        acting_roster = int(np.asarray(state.seat_order)[acting_seat])
        legal = environment.get_legal_moves(state)[environment.agents[acting_roster]]
        if not bool(np.asarray(legal)[action_id]):
            raise ValueError(
                f"{num_players}p seed {game_seed} turn {turn}: "
                f"action {action_id} is illegal for roster player {acting_roster}"
            )

        rng, step_key = jax.random.split(rng)
        _, state, _, done, _ = environment.step_env(
            step_key,
            state,
            _environment_actions(environment, acting_roster, action_id),
        )

        terminal = bool(np.asarray(done["__all__"]))
        final_action = turn + 1 == len(actions)
        if terminal != final_action:
            chronology = "before the final action" if terminal else "after history end"
            raise ValueError(
                f"{num_players}p seed {game_seed} turn {turn}: terminal {chronology}"
            )
    return state


def validate_game(
    num_players: int, game_seed: int, actions: list[int]
) -> GameValidation:
    """Validate one committed game against layout, authority, and score facts.

    Args:
        num_players: Player count of the saved game.
        game_seed: Seed identifying its layout and runtime key stream.
        actions: Saved natural actions in chronological order.

    Returns:
        Validated layout digests, seating, action count, and terminal score.
    """

    # Reconstruct the seeded layout before replaying and checking the terminal score.
    environment = jaxmarl.make("hanabi", num_agents=num_players)
    layout = resolve_seeded_initial_layout(game_seed, num_players=num_players)
    _, initial_state = environment.reset(key_from_game_seed(game_seed))
    hand_size = environment.hand_size
    deck = tuple(
        extract_deck_order(
            initial_state, num_players=num_players, hand_size=hand_size
        )
    )
    seat_order = tuple(int(value) for value in np.asarray(initial_state.seat_order))
    if deck != tuple(layout.deck_order):
        raise ValueError(f"{num_players}p seed {game_seed}: deck does not match layout")
    if seat_order != tuple(layout.seat_order):
        raise ValueError(f"{num_players}p seed {game_seed}: seat order does not match layout")

    state = _validate_history(
        environment,
        initial_state,
        actions,
        num_players=num_players,
        game_seed=game_seed,
    )
    if not bool(np.asarray(state.terminal)):
        raise ValueError(f"{num_players}p seed {game_seed}: authority is not terminal")
    score = fireworks_score(state.fireworks)
    expected_score = _EXPECTED_WILLFLAME_SCORES[num_players][game_seed]
    if score != expected_score:
        raise ValueError(
            f"{num_players}p seed {game_seed}: terminal score {score} "
            f"does not match Willflame score {expected_score}"
        )

    dealt_count = num_players * hand_size
    return GameValidation(
        num_players=num_players,
        game_seed=game_seed,
        deck_digest=_digest(deck),
        initial_hand_digest=_digest(deck[:dealt_count]),
        seat_order=seat_order,
        action_count=len(actions),
        terminal_score=score,
    )


def validate_all_corpora() -> tuple[GameValidation, ...]:
    """Load and independently validate all forty committed games.

    Returns:
        Validation reports in player-count and seed order.
    """

    # Walk each committed corpus in its established order and retain every game report.
    reports = []
    for num_players in range(2, 6):
        document = _validate_document(load_corpus(num_players), num_players)
        reports.extend(
            validate_game(num_players, game_seed, actions)
            for game_seed, actions in enumerate(document)
        )
    return tuple(reports)


def _render(report: GameValidation) -> str:
    """Render one concise generation-audit-compatible result row.

    Args:
        report: Validated game facts to print.

    Returns:
        One formatted validation row.
    """

    # Render seating alongside the saved game identity and independently checked facts.
    seats = ",".join(str(seat) for seat in report.seat_order)
    return (
        f"{report.num_players}p seed={report.game_seed} "
        f"deck={report.deck_digest} initial_hands={report.initial_hand_digest} "
        f"seats={seats} actions={report.action_count} "
        f"score={report.terminal_score}"
    )


def main() -> int:
    """Run validation and return a process status suitable for CI.

    Returns:
        Zero for valid corpora or one for a validation failure.
    """

    # Report the first validation failure or print all successful game summaries.
    try:
        reports = validate_all_corpora()
    except ValueError as exc:
        print(f"Corpus validation failed: {exc}", file=sys.stderr)
        return 1
    for report in reports:
        print(_render(report))
    print(f"Validated {len(reports)} corpus games.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
