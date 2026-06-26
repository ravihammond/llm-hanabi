#!/usr/bin/env python3
"""
Convert will-hanabi-bot self-play JSON replays to the .safetensors format
expected by HanabiLiveGamesDataset.

Usage:
    python willflame/convert_bot_games.py \
        --input-dir  /path/to/seeds/ \
        --output     /path/to/bot_games.safetensors \
        [--min-score 0] [--max-games 10000]

The input directory should contain JSON replay files produced by:
    npm run self-play -- players=2 games=N seed=S convention=HGroup level=1

Output schema (matches _Games in ah2ac2/datasets/dataset.py):
    game_ids    int32  (N,)
    scores      int32  (N,)
    decks       int32  (N, 50, 2)   — (color, rank) 0-indexed
    actions     int32  (N, 89, 2)   — per-player action at each timestep, no-op=20
    num_actions int32  (N,)
    num_players int32  scalar

JAXmarl action encoding (2 players, hand_size=5):
    0–4   discard hand-position i
    5–9   play    hand-position i
    10–14 color-hint suit index 0–4
    15–19 rank-hint  rank 0–4 (0-indexed)
    20    no-op / padding
"""

import json
import argparse
import numpy as np
from pathlib import Path
from safetensors.numpy import save_file

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

NUM_COLORS = 5
NUM_RANKS = 5
HAND_SIZE = 5        # 2-player always uses hand_size 5
MAX_GAME_LEN = 89    # matches existing datasets
NOOP_ACTION = 20
NUM_PLAYERS = 2


def _discard(pos):  return pos
def _play(pos):     return HAND_SIZE + pos
def _color(suit):   return 2 * HAND_SIZE + suit
def _rank(rank_1):  return 2 * HAND_SIZE + NUM_COLORS + (rank_1 - 1)  # bot rank is 1-indexed


# ---------------------------------------------------------------------------
# Hand tracker
# ---------------------------------------------------------------------------

class HandTracker:
    """
    Tracks each player's hand as an ordered list of card `order` values.

    will-hanabi-bot play/discard actions reference cards by their global
    `order` (0-49). JAXmarl uses hand position (0-4). This class simulates
    the draw sequence to convert between the two.

    Dealing order matches JAXmarl reset_game_from_deck_of_pairs:
        player 0: deck[0 .. hand_size-1]
        player 1: deck[hand_size .. 2*hand_size-1]
        draw order continues from index num_players * hand_size onward
    """

    def __init__(self, deck: list):
        # Card "order" is its index in the deck array.
        self.hands = [
            [p * HAND_SIZE + i for i in range(HAND_SIZE)]
            for p in range(NUM_PLAYERS)
        ]
        self.next_draw = NUM_PLAYERS * HAND_SIZE
        self._deck = deck

    def find_pos(self, player: int, card_order: int) -> int:
        try:
            return self.hands[player].index(card_order)
        except ValueError:
            raise ValueError(
                f"Card order {card_order} not in player {player}'s hand {self.hands[player]}"
            )

    def remove_and_draw(self, player: int, pos: int):
        # JAXmarl shifts left and appends new card at the end of the hand.
        del self.hands[player][pos]
        if self.next_draw < len(self._deck):
            self.hands[player].append(self.next_draw)
            self.next_draw += 1
        else:
            self.hands[player].append(-1)  # deck exhausted, slot unused


# Bot action type constants (from hanabi-bot/src/constants.js)
ACTION_PLAY    = 0
ACTION_DISCARD = 1
ACTION_COLOUR  = 2
ACTION_RANK    = 3
ACTION_END     = 4


# ---------------------------------------------------------------------------
# Score from replay
# ---------------------------------------------------------------------------

def _score_from_replay(deck_raw: list, actions_raw: list) -> int:
    """Compute final score by simulating play_stacks from play events."""
    stacks = [0] * NUM_COLORS
    strikes = 0
    for ev in actions_raw:
        if ev.get("type") != ACTION_PLAY:
            continue
        card_order = int(ev["target"])
        card = deck_raw[card_order]
        suit = int(card["suitIndex"])
        rank = int(card["rank"])  # 1-indexed in bot JSON
        if rank == stacks[suit] + 1:
            stacks[suit] += 1
        else:
            strikes += 1
            if strikes >= 3:
                return 0
    return sum(stacks)


# ---------------------------------------------------------------------------
# Parse one replay file
# ---------------------------------------------------------------------------

def parse_replay(path: Path) -> dict | None:
    try:
        with open(path) as f:
            replay = json.load(f)
    except Exception as e:
        print(f"  SKIP {path.name}: {e}")
        return None

    deck_raw = replay.get("deck", [])
    actions_raw = replay.get("actions", [])

    if len(deck_raw) < 50:
        print(f"  SKIP {path.name}: deck has {len(deck_raw)} cards (expected 50)")
        return None

    # Build (50, 2) deck_pairs — 0-indexed (color, rank)
    deck_pairs = np.array(
        [[int(c["suitIndex"]), int(c["rank"]) - 1] for c in deck_raw[:50]],
        dtype=np.int32,
    )

    tracker = HandTracker(deck_raw)
    actions_out = np.full((MAX_GAME_LEN, NUM_PLAYERS), NOOP_ACTION, dtype=np.int32)
    turn = 0

    for ev in actions_raw:
        etype = ev.get("type")

        # END_GAME marker — stop processing
        if etype == ACTION_END:
            break

        if turn >= MAX_GAME_LEN:
            break

        # Current player alternates each turn (no explicit turn events in this format)
        current_player = turn % NUM_PLAYERS

        if etype == ACTION_PLAY:
            pos = tracker.find_pos(current_player, int(ev["target"]))
            actions_out[turn, current_player] = _play(pos)
            tracker.remove_and_draw(current_player, pos)
            turn += 1

        elif etype == ACTION_DISCARD:
            pos = tracker.find_pos(current_player, int(ev["target"]))
            actions_out[turn, current_player] = _discard(pos)
            tracker.remove_and_draw(current_player, pos)
            turn += 1

        elif etype == ACTION_COLOUR:
            actions_out[turn, current_player] = _color(int(ev["value"]))
            turn += 1

        elif etype == ACTION_RANK:
            actions_out[turn, current_player] = _rank(int(ev["value"]))
            turn += 1

    if turn == 0:
        print(f"  SKIP {path.name}: no player actions found")
        return None

    return {
        "deck_pairs": deck_pairs,
        "actions": actions_out,
        "num_actions": turn,
        "score": _score_from_replay(deck_raw, actions_raw),
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input-dir",  required=True,
                        help="Directory containing JSON replay files")
    parser.add_argument("--output",     required=True,
                        help="Output .safetensors file path")
    parser.add_argument("--min-score",  type=int, default=0,
                        help="Drop games with score below this (default: 0)")
    parser.add_argument("--max-games",  type=int, default=None,
                        help="Cap number of converted games")
    parser.add_argument("--recursive",  action="store_true",
                        help="Search subdirectories recursively for JSON files")
    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    glob_pattern = "**/*.json" if args.recursive else "*.json"
    json_files = sorted(input_dir.glob(glob_pattern))
    if not json_files:
        print(f"No JSON files found in {input_dir}")
        return

    total = len(json_files)
    print(f"Found {total} replay files")

    game_ids, scores, decks, actions, num_actions = [], [], [], [], []
    skipped = 0
    log_interval = max(1, total // 20)  # print progress ~20 times

    for i, path in enumerate(json_files):
        if args.max_games is not None and len(game_ids) >= args.max_games:
            break
        result = parse_replay(path)
        if result is None or result["score"] < args.min_score:
            skipped += 1
        else:
            game_ids.append(i)
            scores.append(result["score"])
            decks.append(result["deck_pairs"])
            actions.append(result["actions"])
            num_actions.append(result["num_actions"])

        if (i + 1) % log_interval == 0 or (i + 1) == total:
            converted = len(game_ids)
            pct = 100.0 * (i + 1) / total
            avg = (sum(scores) / converted) if converted else 0.0
            print(f"  [{i+1:>6}/{total}  {pct:5.1f}%]  converted={converted}  skipped={skipped}  score_avg={avg:.2f}",
                  flush=True)

    n = len(game_ids)
    print(f"\nTotal: converted {n} games, skipped {skipped}")
    if n == 0:
        print("Nothing to save.")
        return

    score_arr = np.array(scores, dtype=np.int32)
    score_counts = np.bincount(score_arr, minlength=26)
    print(f"Score distribution:")
    for s, cnt in enumerate(score_counts):
        if cnt > 0:
            print(f"  {s:2d}: {cnt:6d}  ({100*cnt/n:.1f}%)")
    print(f"Score: min={score_arr.min()}  max={score_arr.max()}  mean={score_arr.mean():.2f}  median={int(np.median(score_arr))}")

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    save_file(
        {
            "game_ids":    np.array(game_ids, dtype=np.int32),
            "scores":      score_arr,
            "decks":       np.stack(decks).astype(np.int32),
            "actions":     np.stack(actions).astype(np.int32),
            "num_actions": np.array(num_actions, dtype=np.int32),
            "num_players": np.array(NUM_PLAYERS, dtype=np.int32),
        },
        str(output),
    )
    print(f"Saved → {output}")


if __name__ == "__main__":
    main()
