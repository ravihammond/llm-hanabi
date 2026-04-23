#!/usr/bin/env python3
"""
Validate a converted bot-games .safetensors file by replaying games
in JAXmarl using vmap for high-throughput batch validation.

Usage (from src/obl/obl_train/):
    python wilflame/validate_dataset.py --dataset /path/to/bot_games.safetensors
        [--n N]              # games to validate (default: all)
        [--batch-size N]     # vmap batch size (default: 1000)
        [--verbose]          # print every mismatch with details
"""

import argparse
import sys
import os
import time
import numpy as np
import jax
import jax.numpy as jnp
from jax import lax
from functools import partial

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from safetensors.numpy import load_file
from jaxmarl import make

MAX_STEPS = 89
COLOR_NAMES = ["R", "Y", "G", "W", "B"]
ACTION_NAMES = (
    [f"discard({i})" for i in range(5)] +
    [f"play({i})"    for i in range(5)] +
    [f"clue_color({c})" for c in COLOR_NAMES] +
    [f"clue_rank({r+1})" for r in range(5)] +
    ["noop"]
)

def action_name(a):
    a = int(a)
    return ACTION_NAMES[a] if 0 <= a < len(ACTION_NAMES) else f"action({a})"


def make_batch_runner(env):
    """
    Returns a jit+vmap'd function:
        run_batch(decks, actions) -> scores   shape (N,)

    Runs all N games fully in parallel on the accelerator.
    Each game uses lax.scan over MAX_STEPS timesteps with a done-mask
    so that finished games are frozen in place.
    """

    def run_one(deck, actions_seq, num_actions):
        """Replay a single game; returns final score (bomb-0)."""
        _, state = env.reset_from_deck_of_pairs(deck)

        def step(carry, t):
            state, done = carry
            act_dict = {
                agent: actions_seq[t, idx]
                for idx, agent in enumerate(env.agents)
            }
            _, new_state, _, dones, _ = env.step_env(
                jax.random.PRNGKey(0), state, act_dict
            )
            new_done = dones["__all__"]
            # Freeze once the game is done OR once we've exhausted recorded turns.
            # dones["__all__"] fires one step AFTER the last real action for
            # deck-exhaustion endings, so we must also freeze on t >= num_actions.
            should_freeze = done | (t >= num_actions)
            state = jax.tree_util.tree_map(
                lambda a, b: jnp.where(should_freeze, a, b),
                state, new_state,
            )
            return (state, done | new_done | (t >= num_actions)), None

        (final_state, _), _ = lax.scan(
            step, (state, jnp.array(False)), jnp.arange(MAX_STEPS)
        )
        return final_state.score  # bomb-0: 0 if all lives lost

    return jax.jit(jax.vmap(run_one))


def make_illegal_action_checker(env):
    """
    Returns a jit+vmap'd function:
        check_illegal(decks, actions, num_actions) -> n_illegal  shape (N,)

    Returns the number of illegal actions taken per game (padding excluded).
    Only checks the current player's action at each turn.
    """

    def run_one(deck, actions_seq, num_actions):
        _, state = env.reset_from_deck_of_pairs(deck)

        def step(carry, t):
            state, done, n_illegal = carry

            legal_moves  = env.get_legal_moves(state)
            legal_stacked = jnp.stack([legal_moves[a] for a in env.agents])  # (P, A)
            cur_player   = jnp.argmax(state.cur_player_idx)
            act          = actions_seq[t, cur_player]
            legal_for_cur = legal_stacked[cur_player]

            is_padding  = t >= num_actions
            is_illegal  = (legal_for_cur[act] == 0) & ~is_padding & ~done
            n_illegal   = n_illegal + is_illegal.astype(jnp.int32)

            act_dict = {agent: actions_seq[t, idx] for idx, agent in enumerate(env.agents)}
            _, new_state, _, dones, _ = env.step_env(
                jax.random.PRNGKey(0), state, act_dict
            )
            new_done = dones["__all__"]
            should_freeze = done | (t >= num_actions)
            state = jax.tree_util.tree_map(
                lambda a, b: jnp.where(should_freeze, a, b), state, new_state,
            )
            return (state, done | new_done | (t >= num_actions), n_illegal), None

        (_, _, n_illegal), _ = lax.scan(
            step,
            (state, jnp.array(False), jnp.array(0, dtype=jnp.int32)),
            jnp.arange(MAX_STEPS),
        )
        return n_illegal

    return jax.jit(jax.vmap(run_one))


def make_bomb_turn_finder(env):
    """
    Returns a jit+vmap'd function:
        find_bomb_turns(decks, actions) -> first_bomb_turns  shape (N,)

    -1 means no bomb in that game.
    """

    def run_one(deck, actions_seq, num_actions):
        _, state = env.reset_from_deck_of_pairs(deck)

        def step(carry, t):
            state, done, first_bomb_t = carry
            act_dict = {
                agent: actions_seq[t, idx]
                for idx, agent in enumerate(env.agents)
            }
            _, new_state, _, dones, _ = env.step_env(
                jax.random.PRNGKey(0), state, act_dict
            )
            new_done = dones["__all__"]
            bombed = jnp.sum(new_state.life_tokens) < jnp.sum(state.life_tokens)
            new_first_bomb_t = jnp.where(
                (~done) & bombed & (first_bomb_t == -1), t, first_bomb_t
            )
            should_freeze = done | (t >= num_actions)
            state = jax.tree_util.tree_map(
                lambda a, b: jnp.where(should_freeze, a, b), state, new_state
            )
            return (state, done | new_done | (t >= num_actions), new_first_bomb_t), None

        (_, _, first_bomb_t), _ = lax.scan(
            step, (state, jnp.array(False), jnp.array(-1)), jnp.arange(MAX_STEPS)
        )
        return first_bomb_t

    return jax.jit(jax.vmap(run_one))


def decode_hand(player_hands, player_idx, num_colors=5, num_ranks=5):
    """Return list of (color, rank) 0-indexed pairs for a player's hand."""
    hand = np.array(player_hands[player_idx])  # (H, C, R)
    result = []
    for h in range(hand.shape[0]):
        card = hand[h]  # (C, R)
        if card.sum() == 0:
            result.append(("?", "?"))
        else:
            c = int(np.argmax(card.sum(axis=1)))
            r = int(np.argmax(card.sum(axis=0)))
            result.append((COLOR_NAMES[c], r + 1))
    return result


def replay_one_verbose(env, deck, actions, num_acts):
    """Single-game turn-by-turn replay for mismatch diagnosis."""
    _, state = env.reset_from_deck_of_pairs(deck)
    rng = jax.random.PRNGKey(0)

    def hand_str(pidx):
        cards = decode_hand(state.player_hands, pidx)
        return "  ".join(f"[{c}{r}]" for c, r in cards)

    fw = np.array(state.fireworks)
    fw_str = " ".join(f"{COLOR_NAMES[c]}:{int(fw[c].sum())}" for c in range(5))
    print(f"  start: fw=[{fw_str}]  lives={int(jnp.sum(state.life_tokens))}  info={int(jnp.sum(state.info_tokens))}")
    print(f"         P0 hand: {hand_str(0)}")
    print(f"         P1 hand: {hand_str(1)}")

    for t in range(num_acts):
        rng, _rng = jax.random.split(rng)
        aidx = int(jnp.nonzero(state.cur_player_idx, size=1)[0][0])
        act  = int(actions[t, aidx])

        # For play/discard, show which card is at that position before stepping.
        extra = ""
        if 0 <= act < 10:
            pos = act % 5
            cards = decode_hand(state.player_hands, aidx)
            extra = f"  card@{pos}={cards[pos][0]}{cards[pos][1]}"

        act_dict = {agent: actions[t, idx] for idx, agent in enumerate(env.agents)}
        prev_lives = int(jnp.sum(state.life_tokens))
        _, state, rewards, dones, _ = env.step_env(_rng, state, act_dict)
        fw = np.array(state.fireworks)
        fw_str = " ".join(f"{COLOR_NAMES[c]}:{int(fw[c].sum())}" for c in range(5))
        rew = float(rewards.get(env.agents[aidx], 0))
        bombed = int(jnp.sum(state.life_tokens)) < prev_lives
        flag = "  *** BOMB ***" if bombed else ""
        print(f"  t={t:3d} p{aidx} {action_name(act):22s}{extra:14s}  rew={rew:+.0f}  "
              f"fw=[{fw_str}]  lives={int(jnp.sum(state.life_tokens))}{flag}")
        if bombed or dones["__all__"]:
            print(f"         P0 hand: {hand_str(0)}")
            print(f"         P1 hand: {hand_str(1)}")
            if dones["__all__"]:
                break
    print(f"  final score (bomb-0): {int(state.score)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset",    required=True)
    parser.add_argument("--n",          type=int, default=0,
                        help="Games to validate (0 = all, default: all)")
    parser.add_argument("--batch-size", type=int, default=1000,
                        help="vmap batch size (default: 1000)")
    parser.add_argument("--verbose",         action="store_true",
                        help="Print turn-by-turn for each mismatch")
    parser.add_argument("--check-legality", action="store_true",
                        help="Check per-turn action legality (catches illegal moves even if score matches)")
    args = parser.parse_args()

    data        = load_file(args.dataset)
    num_players = int(data["num_players"])
    hand_size   = 5 if num_players <= 3 else 4
    N_total     = len(data["game_ids"])
    n_games     = N_total if args.n == 0 else min(args.n, N_total)

    print(f"Dataset : {args.dataset}")
    print(f"Games   : validating {n_games} / {N_total}  (num_players={num_players}  hand_size={hand_size})")
    print(f"Backend : {jax.default_backend()}  devices={jax.device_count()}")
    print(f"Batch   : {args.batch_size}")

    env             = make("hanabi", hand_size=hand_size, num_agents=num_players)
    run_batch       = make_batch_runner(env)
    find_bomb_turns = make_bomb_turn_finder(env)
    if args.check_legality:
        check_illegal = make_illegal_action_checker(env)

    stored_all   = np.array(data["scores"][:n_games])
    decks_all    = data["decks"][:n_games]
    actions_all  = data["actions"][:n_games]
    num_acts_all = data["num_actions"][:n_games]

    replayed_all = []
    t0 = time.time()

    for start in range(0, n_games, args.batch_size):
        end     = min(start + args.batch_size, n_games)
        batch_d = jnp.array(decks_all[start:end])
        batch_a = jnp.array(actions_all[start:end])
        batch_n = jnp.array(num_acts_all[start:end])
        scores  = np.array(run_batch(batch_d, batch_a, batch_n))
        replayed_all.append(scores)
        elapsed = time.time() - t0
        rate    = end / elapsed
        print(f"  [{end:>7}/{n_games}]  {elapsed:6.1f}s  {rate:.0f} games/s", flush=True)

    replayed = np.concatenate(replayed_all)
    elapsed  = time.time() - t0

    if args.check_legality:
        print(f"\n--- Legality check ---")
        illegal_counts = []
        t0_leg = time.time()
        for start in range(0, n_games, args.batch_size):
            end     = min(start + args.batch_size, n_games)
            batch_d = jnp.array(decks_all[start:end])
            batch_a = jnp.array(actions_all[start:end])
            batch_n = jnp.array(num_acts_all[start:end])
            counts  = np.array(check_illegal(batch_d, batch_a, batch_n))
            illegal_counts.append(counts)
            print(f"  [{end:>7}/{n_games}]  {time.time()-t0_leg:.1f}s", flush=True)
        illegal_counts = np.concatenate(illegal_counts)
        n_bad_games    = int((illegal_counts > 0).sum())
        n_bad_actions  = int(illegal_counts.sum())
        bad_game_ids   = np.array(data["game_ids"][:n_games])[illegal_counts > 0]
        print(f"Games with ≥1 illegal action : {n_bad_games} / {n_games} "
              f"({100*n_bad_games/n_games:.3f}%)")
        print(f"Total illegal actions        : {n_bad_actions}")
        if n_bad_games > 0:
            print(f"Bad game_ids (first 20)      : {bad_game_ids[:20].tolist()}")

    mismatch_idx = np.where(replayed != stored_all)[0]
    n_ok         = n_games - len(mismatch_idx)

    print(f"\nResult  : {n_ok}/{n_games} matched  ({len(mismatch_idx)} mismatches)  "
          f"total={elapsed:.1f}s  ({n_games/elapsed:.0f} games/s)")

    if len(mismatch_idx) > 0:
        diffs = replayed[mismatch_idx] - stored_all[mismatch_idx]
        print(f"Errors  : mean={diffs.mean():+.2f}  min={diffs.min():+d}  max={diffs.max():+d}")

        # Breakdown by (stored, replayed) pair
        from collections import Counter
        counts = Counter(zip(stored_all[mismatch_idx].tolist(),
                             replayed[mismatch_idx].tolist()))
        print("Top mismatch pairs (stored→replayed):")
        for (s, r), cnt in counts.most_common(10):
            print(f"  stored={s:2d} → replayed={r:2d}  x{cnt}")

        # For games that bomb in replay but not in stored, find the first bomb turn.
        bomb_mask = (replayed[mismatch_idx] == 0) & (stored_all[mismatch_idx] > 0)
        bomb_game_idx = mismatch_idx[bomb_mask]
        if len(bomb_game_idx) > 0:
            print(f"\nBomb-turn analysis ({len(bomb_game_idx)} games bombed in replay):")
            tb0 = time.time()
            bomb_turns_list = []
            for start in range(0, len(bomb_game_idx), args.batch_size):
                end = min(start + args.batch_size, len(bomb_game_idx))
                idx = bomb_game_idx[start:end]
                bt = np.array(find_bomb_turns(
                    jnp.array(decks_all[idx]),
                    jnp.array(actions_all[idx]),
                    jnp.array(num_acts_all[idx]),
                ))
                bomb_turns_list.append(bt)
            bomb_turns = np.concatenate(bomb_turns_list)
            print(f"  (computed in {time.time()-tb0:.1f}s)")

            valid = bomb_turns[bomb_turns >= 0]
            print(f"  First bomb turn — mean={valid.mean():.1f}  median={np.median(valid):.0f}  "
                  f"min={valid.min()}  max={valid.max()}")

            # Histogram bucketed by 5-turn windows
            buckets = np.arange(0, MAX_STEPS + 5, 5)
            hist, edges = np.histogram(valid, bins=buckets)
            print("  Turn histogram (first bomb per 5-turn bucket):")
            for i, c in enumerate(hist):
                if c > 0:
                    print(f"    turns {edges[i]:3d}-{edges[i+1]-1:3d}:  {c:5d}  "
                          f"{'#' * min(c * 40 // max(hist), 40)}")

        # Always replay the first mismatch game in detail.
        first_i = int(mismatch_idx[0])
        s, r = int(stored_all[first_i]), int(replayed[first_i])
        print(f"\n{'='*60}")
        print(f"Detailed replay: game {first_i}  stored={s}  replayed={r}")
        print(f"{'='*60}")
        replay_one_verbose(env,
                           jnp.array(decks_all[first_i]),
                           jnp.array(actions_all[first_i]),
                           int(num_acts_all[first_i]))

        if args.verbose:
            for i in mismatch_idx[1:5]:  # 4 more after the first
                s, r = int(stored_all[i]), int(replayed[i])
                print(f"\n{'='*60}")
                print(f"Detailed replay: game {i}  stored={s}  replayed={r}")
                print(f"{'='*60}")
                replay_one_verbose(env,
                                   jnp.array(decks_all[i]),
                                   jnp.array(actions_all[i]),
                                   int(num_acts_all[i]))

        sys.exit(1)


if __name__ == "__main__":
    main()
