"""Generate authority-legal five-player games at the 72-action envelope."""

from __future__ import annotations

import argparse
import contextlib
import io
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from llm_hanabi.game_seed import key_from_game_seed
from obl.obl_train.conventions.h_group.profiler.preset import acting_legal_actions
from obl.obl_train.conventions.h_group.profiler.transition import accept_transition
from obl.obl_train.conventions.h_group.replay import CanonicalReplay


def _choose_action(environment, authority_state) -> tuple[int, int]:
    """Spend every clue token, otherwise take the first legal discard."""

    actor, legal = acting_legal_actions(environment, authority_state)
    legal_host = np.asarray(legal, dtype=np.bool_)
    clue_start = 2 * environment.hand_size
    clue_stop = environment.num_moves - 1
    clues = np.flatnonzero(legal_host[clue_start:clue_stop]) + clue_start
    discards = np.flatnonzero(legal_host[: environment.hand_size])
    if clues.size:
        return int(actor), int(clues[0])
    if discards.size:
        return int(actor), int(discards[0])
    raise AssertionError("max-history policy found neither a clue nor discard")


def _generate_game(environment, seed: int) -> dict:
    """Generate and validate one complete maximal-length legal game."""

    replay = CanonicalReplay()
    key = key_from_game_seed(seed)
    _, authority = environment.reset(key)
    lane = replay.initialize_from_authority(
        generation_id=replay.generation_id(key), authority_state=authority
    )
    runtime_key = key
    actions = []
    transitions = []
    while not bool(authority.terminal):
        boundary = int(lane.archive.transition_count)
        actor, action = _choose_action(environment, authority)
        transitions.append(
            {
                "boundary": boundary,
                "actor": actor,
                "action_id": action,
                "information_tokens_before": int(jnp.sum(authority.info_tokens)),
                "cards_dealt_before": int(authority.num_cards_dealt),
                "last_round_count_before": int(authority.last_round_count),
            }
        )
        result = accept_transition(
            environment,
            replay,
            authority_state=authority,
            hsm_lane=lane,
            rng=runtime_key,
            action_id=jnp.asarray(action, dtype=jnp.int32),
        )
        evidence = jax.device_get(result.evidence)
        if not bool(evidence.accepted and evidence.archive_consistent):
            raise AssertionError(f"seed {seed} rejected boundary {boundary}")
        authority = result.authority_state
        lane = result.hsm_lane
        runtime_key = result.rng
        actions.append(action)
        if len(actions) > 72:
            raise AssertionError("game exceeded audited five-player capacity")
    final_count = int(lane.archive.transition_count)
    if len(actions) != 72 or final_count != 72:
        raise AssertionError(
            f"seed {seed} produced {len(actions)} actions and {final_count} rows"
        )
    if transitions[-1]["boundary"] != 71:
        raise AssertionError("last selected action must execute at boundary 71")
    return {
        "game_seed": seed,
        "canonical_action_ids": actions,
        "action_count": len(actions),
        "last_selected_boundary": transitions[-1]["boundary"],
        "final_transition_count": final_count,
        "terminal": bool(authority.terminal),
        "final_score": int(authority.score),
        "final_life_tokens": int(jnp.sum(authority.life_tokens)),
        "final_information_tokens": int(jnp.sum(authority.info_tokens)),
        "transitions": transitions,
    }


def main() -> None:
    """Generate deterministic seeds and write one machine-readable corpus."""

    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", default="0,1,2,3")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    seeds = [int(value) for value in args.seeds.split(",")]
    with contextlib.redirect_stdout(io.StringIO()):
        import jaxmarl

    environment = jaxmarl.make("hanabi", num_agents=5)
    games = [_generate_game(environment, seed) for seed in seeds]
    payload = {
        "status": "AUTHORITY_VALIDATED_MAX_HISTORY_CORPUS",
        "topology": {"num_players": 5, "hand_size": 4},
        "policy": "spend the first legal clue when possible; else discard slot 0",
        "expected_action_count": 72,
        "games": games,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, separators=(",", ":")) + "\n")
    print(
        json.dumps(
            {
                "status": payload["status"],
                "output": str(args.output),
                "game_count": len(games),
                "action_counts": [game["action_count"] for game in games],
            }
        )
    )


if __name__ == "__main__":
    main()
