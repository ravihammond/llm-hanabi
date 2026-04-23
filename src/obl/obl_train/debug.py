#!/usr/bin/env python3
"""
Debug utilities for inspecting and replaying games in a .safetensors dataset.

Usage:
    # Inspect raw game data:
    python debug.py --dataset <path> --game-id <id>

    # Replay game through JAXmarl and check for legal move mismatches:
    python debug.py --dataset <path> --game-id <id> --replay
"""

import argparse
import numpy as np
from safetensors.numpy import load_file


def inspect_game(dataset_path: str, game_id: int):
    data = load_file(dataset_path)

    matches = np.where(data["game_ids"] == game_id)[0]
    if len(matches) == 0:
        print(f"Game ID {game_id} not found in dataset.")
        return
    idx = int(matches[0])

    actions = data["actions"][idx]        # (89, 2)
    deck    = data["decks"][idx]          # (50, 2)
    score   = int(data["scores"][idx])
    n_acts  = int(data["num_actions"][idx])

    print(f"=== Game {game_id} (dataset index {idx}) ===")
    print(f"  score:       {score}")
    print(f"  num_actions: {n_acts}")
    print(f"  action min/max:   {actions.min()} / {actions.max()}")
    print(f"  unique actions:   {np.unique(actions)}")
    print(f"  deck (color, rank):\n{deck}")
    print(f"  actions (turn, player):\n{actions}")

    if actions.max() > 20:
        bad = np.argwhere(actions > 20)
        print(f"\n  WARNING: {len(bad)} action(s) out of range [0,20]:")
        for turn, player in bad:
            print(f"    turn={turn} player={player} action={actions[turn, player]}")

    if len(deck) < 50 or (deck < 0).any():
        print(f"\n  WARNING: deck looks malformed (shape={deck.shape})")


def replay_game(dataset_path: str, game_id: int):
    import jax
    import jax.numpy as jnp
    from jaxmarl import make

    data = load_file(dataset_path)
    matches = np.where(data["game_ids"] == game_id)[0]
    if len(matches) == 0:
        print(f"Game ID {game_id} not found in dataset.")
        return
    idx = int(matches[0])

    deck    = jnp.array(data["decks"][idx])      # (50, 2)
    actions = jnp.array(data["actions"][idx])    # (89, 2)
    n_acts  = int(data["num_actions"][idx])
    num_players = int(data["num_players"])
    hand_size = 5 if num_players <= 3 else 4
    NOOP = 20

    env = make("hanabi", hand_size=hand_size, num_agents=num_players)
    rng = jax.random.PRNGKey(0)

    obs, state = env.reset_from_deck_of_pairs(deck)

    print(f"=== Replaying game {game_id} ({n_acts} actions) ===")
    mismatches = 0
    for turn in range(n_acts):
        current_player = turn % num_players
        action = int(actions[turn, current_player])
        legal = env.get_legal_moves(state)
        legal_arr = np.array(legal[f"agent_{current_player}"])

        if not legal_arr[action]:
            print(f"  ILLEGAL action at turn={turn:3d} player={current_player}: "
                  f"action={action} legal={np.where(legal_arr)[0].tolist()}")
            mismatches += 1

        # Step with current player's action, others play NOOP
        env_act = {f"agent_{p}": jnp.array(actions[turn, p]) for p in range(num_players)}
        rng, _rng = jax.random.split(rng)
        obs, state, _, dones, _ = env.step_env(_rng, state, env_act)

        if dones["__all__"]:
            print(f"  Game ended at turn {turn}")
            break

    if mismatches == 0:
        print("  No illegal actions found — mismatch must be elsewhere.")
    else:
        print(f"\n  Total illegal actions: {mismatches}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, help="Path to .safetensors file")
    parser.add_argument("--game-id", type=int, required=True, help="game_id to inspect")
    parser.add_argument("--replay", action="store_true", help="Replay through JAXmarl and check legal moves")
    args = parser.parse_args()

    if args.replay:
        replay_game(args.dataset, args.game_id)
    else:
        inspect_game(args.dataset, args.game_id)
