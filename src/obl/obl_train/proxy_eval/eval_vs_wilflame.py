#!/usr/bin/env python3
"""
Evaluate a JAX policy against the will-hanabi-bot via WebSocket crossplay.

Usage:
    # Start the bot server first (in a separate terminal / container):
    #   cd src/obl/obl_train/hanabi-bot && npm run server -- port=8765
    #
    # Then run:
    python eval_vs_wilflame.py \
        --policy-cfg eval_configs/obl_bi_combined_prompt_l4.yaml \
        --bot-url ws://localhost:8765 \
        --num-games 100 \
        --bot-seat 0 \
        --convention HGroup --level 1
"""

import argparse
import asyncio
import json
import sys
import os
os.environ.setdefault("JAX_PLATFORMS", "cpu")
from pathlib import Path

import yaml
import jax
import jax.numpy as jnp
import numpy as np
import websockets

import jaxmarl
from jaxmarl.wrappers.baselines import LogWrapper

PROXY_EVAL_DIR = Path(__file__).parent.resolve()
sys.path.insert(0, str(PROXY_EVAL_DIR))

from sample_crossplay import (
    unwrap_state,
    RLConvPolicy,
    ensure_train_code_on_path,
    load_yaml_dict_resolved,
    maybe_wrap_env_with_conventions,
    normalize_policy_type,
)
from manual_game import build_policy_from_cfg, init_hidden


class BotError(Exception):
    """The wilflame bot reported an internal error (e.g. inference contradiction
    in player-elim.js). The current game is unrecoverable; the next init_game
    creates a fresh GameSession on the bot side, so the loop can continue."""
    pass


# ---------------------------------------------------------------------------
# Deck extraction: JAX state → bot deck format
# ---------------------------------------------------------------------------

def extract_deck_for_bot(raw_state, base_env):
    """
    Extract the full deck (including dealt cards) from JAX state as
    [{suitIndex, rank}, ...] in deal order.

    In JAX, the deck is one-hot encoded: (deck_size, num_colors, num_ranks).
    Cards at positions 0..num_cards_dealt-1 have already been dealt (zeroed in state.deck
    but present in player_hands). We reconstruct the original deck from the initial
    state before any cards are played.
    """
    # The initial deck is stored as one-hot in state.deck, but dealt cards are zeroed.
    # player_hands holds the dealt cards. We need the original deal order.
    # Fortunately, the game deals cards sequentially from deck[0], deck[1], ...
    # and state stores the full original deck (dealt positions are zeroed after dealing).

    # Actually, get_first_state deals from deck[0] onward.
    # After reset, state.deck still has the full one-hot deck but dealt positions are zeroed.
    # We need the full original deck. We can reconstruct it:
    # - Cards in player_hands were dealt in order (player 0 card 0, player 0 card 1, ..., player 1 card 0, ...)
    # - Remaining deck cards follow.

    hands = np.asarray(raw_state.player_hands)  # (N, H, C, R)
    deck_remaining = np.asarray(raw_state.deck)  # (deck_size, C, R)
    num_agents = base_env.num_agents
    hand_size = base_env.hand_size
    num_dealt = num_agents * hand_size

    full_deck = []

    # Dealt cards: interleaved across players
    # Deal order in JAX: for each card slot, for each player (or vice versa)
    # Looking at get_first_state: it deals per agent, hand_size cards each
    # Actually, looking at the code: _deal_cards is vmapped over aidx with hand_size iterations
    # The deal order is: agent 0 gets deck[0..hand_size-1], agent 1 gets deck[hand_size..2*hand_size-1], etc.
    for p in range(num_agents):
        for i in range(hand_size):
            card_onehot = hands[p, i]  # (C, R)
            if card_onehot.any():
                c = int(np.argmax(card_onehot.sum(axis=1)))
                r = int(np.argmax(card_onehot.sum(axis=0)))
                full_deck.append({"suitIndex": c, "rank": r + 1})  # bot uses 1-indexed rank
            else:
                # Empty slot (shouldn't happen at start)
                full_deck.append({"suitIndex": 0, "rank": 1})

    # Remaining deck cards (not yet dealt)
    for idx in range(deck_remaining.shape[0]):
        card = deck_remaining[idx]
        if card.any():
            c = int(np.argmax(card.sum(axis=1)))
            r = int(np.argmax(card.sum(axis=0)))
            full_deck.append({"suitIndex": c, "rank": r + 1})

    return full_deck


# ---------------------------------------------------------------------------
# Action conversion
# ---------------------------------------------------------------------------

def bot_action_to_jax(perform_action, hand_orders, hand_size, num_colors, num_agents):
    """Convert bot PerformAction {type, target, value} → JAX action index."""
    atype = perform_action["type"]
    target = perform_action["target"]

    if atype == 0:  # PLAY — target is card order
        pos = hand_orders.index(target)
        return hand_size + pos  # play actions start at hand_size
    elif atype == 1:  # DISCARD — target is card order
        pos = hand_orders.index(target)
        return pos  # discard actions are 0..hand_size-1
    elif atype == 2:  # COLOUR hint — target is player, value is color index
        # In 2P, there's only one hint target, so offset = 0
        return 2 * hand_size + perform_action["value"]
    elif atype == 3:  # RANK hint — target is player, value is rank (1-indexed)
        return 2 * hand_size + num_colors + (perform_action["value"] - 1)
    else:
        raise ValueError(f"Unknown bot action type: {atype}")


def jax_action_to_bot(action_idx, player_index, hand_orders, hand_size, num_colors,
                      raw_state, base_env, deck_for_bot):
    """Convert JAX action index → bot PerformAction {type, target, value}."""
    if action_idx < hand_size:
        # Discard: action_idx is the hand position
        order = hand_orders[action_idx]
        return {"type": 1, "target": order, "value": 0}
    elif action_idx < 2 * hand_size:
        # Play: action_idx - hand_size is the hand position
        pos = action_idx - hand_size
        order = hand_orders[pos]
        return {"type": 0, "target": order, "value": 0}
    elif action_idx < 2 * hand_size + num_colors:
        # Color hint: value is the color index
        color = action_idx - 2 * hand_size
        # Target is the other player (in 2P, target = 1 - player_index)
        target = 1 - player_index
        return {"type": 2, "target": target, "value": color}
    else:
        # Rank hint: value is the rank (1-indexed for bot)
        rank_0idx = action_idx - 2 * hand_size - num_colors
        target = 1 - player_index
        return {"type": 3, "target": target, "value": rank_0idx + 1}


# ---------------------------------------------------------------------------
# Hand order tracking
# ---------------------------------------------------------------------------

class HandOrderTracker:
    """
    Track the mapping between hand positions (JAX) and card orders (bot).

    The bot uses a global card counter ('order') to identify each card.
    JAX uses hand position indices. This tracker maintains the mapping.
    """

    def __init__(self, num_agents, hand_size):
        self.num_agents = num_agents
        self.hand_size = hand_size
        # orders[player][pos] = card order at that hand position
        # Initial deal: agent p gets orders [p*hand_size .. (p+1)*hand_size - 1]
        self.orders = {}
        for p in range(num_agents):
            self.orders[p] = list(range(p * hand_size, (p + 1) * hand_size))
        self.next_order = num_agents * hand_size

    def get_orders(self, player):
        """Get the list of card orders for a player's hand."""
        return self.orders[player]

    def on_play_or_discard(self, player, pos):
        """A card was played/discarded from hand position `pos`. A new card is drawn."""
        # Remove the card at position pos, shift remaining cards down,
        # and add the new card at the end (highest position)
        old_orders = self.orders[player]
        old_orders.pop(pos)
        old_orders.append(self.next_order)
        self.next_order += 1


# ---------------------------------------------------------------------------
# Main evaluation loop
# ---------------------------------------------------------------------------

def describe_jax_action(action_idx, hand_size, num_colors):
    """Human-readable description of a JAX action index."""
    if action_idx < hand_size:
        return f"DISCARD pos={action_idx}"
    elif action_idx < 2 * hand_size:
        return f"PLAY pos={action_idx - hand_size}"
    elif action_idx < 2 * hand_size + num_colors:
        color = action_idx - 2 * hand_size
        return f"HINT color={color}"
    else:
        rank = action_idx - 2 * hand_size - num_colors
        return f"HINT rank={rank + 1}"


def describe_bot_action(perform_action):
    """Human-readable description of a bot PerformAction."""
    types = {0: "PLAY", 1: "DISCARD", 2: "COLOUR", 3: "RANK", 4: "END_GAME"}
    t = types.get(perform_action["type"], "?")
    return f"{t} target={perform_action.get('target')} value={perform_action.get('value')}"


async def play_one_game(ws, base_env, env, policy, bot_seat, rng, eval_mode="greedy",
                        verbose=False):
    """Play one game: JAX policy vs wilflame bot. Returns the final score."""
    policy_seat = 1 - bot_seat  # 2-player only
    num_agents = base_env.num_agents
    hand_size = base_env.hand_size
    num_colors = base_env.num_colors

    # Reset JAX env
    rng, _rng = jax.random.split(rng)
    obs, env_state = env.reset(_rng)
    raw_state = unwrap_state(env_state)
    legal_moves = env.get_legal_moves(raw_state)

    # Extract deck for bot
    deck_for_bot = extract_deck_for_bot(raw_state, base_env)

    if verbose:
        print(f"  Deck (first 15): {deck_for_bot[:15]}")
        # Show initial hands
        hands_np = np.asarray(raw_state.player_hands)
        for p in range(num_agents):
            cards = []
            for i in range(hand_size):
                mat = hands_np[p, i]
                if mat.any():
                    c = int(np.argmax(mat.sum(axis=1)))
                    r = int(np.argmax(mat.sum(axis=0)))
                    cards.append(f"{base_env.color_map[c]}{r+1}")
                else:
                    cards.append("--")
            print(f"  P{p} hand: {cards}")

    # Initialize hand order tracker
    tracker = HandOrderTracker(num_agents, hand_size)

    # Init bot game
    await ws.send(json.dumps({
        "type": "init_game",
        "deck": deck_for_bot,
        "players": ["P0", "P1"],
        "bot_seat": bot_seat,
        "convention": "HGroup",
        "level": 1,
    }))
    resp = json.loads(await ws.recv())
    if resp["type"] == "error":
        raise BotError(f"init: {resp['message']}")
    if resp["type"] != "ready":
        raise RuntimeError(f"Bot init failed: {resp}")

    # Init policy hidden state
    hidden_state = init_hidden(policy, num_agents=num_agents)

    done = False
    t = 0
    last_info = {}

    while not done:
        cur_player = int(np.argmax(np.asarray(raw_state.cur_player_idx)))
        lives_before = int(np.asarray(raw_state.life_tokens).sum())

        if cur_player == bot_seat:
            # --- Bot's turn ---
            await ws.send(json.dumps({"type": "action_request"}))
            resp = json.loads(await ws.recv())
            if resp["type"] == "error":
                raise BotError(f"action_request: {resp['message']}")
            if resp["type"] != "action_response":
                raise RuntimeError(f"Expected action_response, got: {resp}")

            bot_perform = resp["action"]
            bot_hand_orders = tracker.get_orders(bot_seat)

            if verbose:
                print(f"  T{t}: P{cur_player}(bot) {describe_bot_action(bot_perform)} "
                      f"orders={bot_hand_orders}")

            # Convert bot action to JAX action index
            jax_action = bot_action_to_jax(
                bot_perform, bot_hand_orders, hand_size, num_colors, num_agents
            )

            if verbose:
                print(f"    -> JAX action {jax_action} = {describe_jax_action(jax_action, hand_size, num_colors)}")

            # Track hand changes
            if bot_perform["type"] in (0, 1):  # play or discard
                pos = bot_hand_orders.index(bot_perform["target"])
                tracker.on_play_or_discard(bot_seat, pos)

            # Notify bot about its own action (for state update + draw)
            await ws.send(json.dumps({
                "type": "notify_action",
                "perform_action": bot_perform,
                "playerIndex": bot_seat,
            }))
            ack = json.loads(await ws.recv())
            if ack.get("type") == "error":
                raise BotError(f"notify_action (bot): {ack['message']}")

        else:
            # --- Policy's turn ---
            rng_policy = jax.random.fold_in(rng, t)

            legal_for_policy = legal_moves
            if hasattr(policy, "mask_legal_moves"):
                legal_for_policy = policy.mask_legal_moves(env, env_state, legal_moves)

            if isinstance(policy, RLConvPolicy):
                action_vec, hidden_state = policy.act(
                    obs, done, legal_for_policy, rng_policy, hidden_state,
                    env_state=env_state, eval_mode=eval_mode,
                )
            else:
                action_vec, hidden_state = policy.act(
                    obs, done, legal_for_policy, rng_policy, hidden_state,
                    eval_mode=eval_mode,
                )

            jax_action = int(np.asarray(action_vec)[policy_seat])
            policy_hand_orders = tracker.get_orders(policy_seat)

            if verbose:
                print(f"  T{t}: P{cur_player}(policy) JAX={jax_action} "
                      f"= {describe_jax_action(jax_action, hand_size, num_colors)} "
                      f"orders={policy_hand_orders}")

            # Check action is legal
            legal_vec = np.asarray(legal_moves[env.agents[policy_seat]])
            if not legal_vec[jax_action]:
                print(f"  WARNING: policy chose illegal action {jax_action}! "
                      f"Legal: {list(np.where(legal_vec == 1)[0])}")

            # Convert JAX action to bot format and notify
            bot_perform = jax_action_to_bot(
                jax_action, policy_seat, policy_hand_orders,
                hand_size, num_colors, raw_state, base_env, deck_for_bot,
            )

            if verbose:
                print(f"    -> bot: {describe_bot_action(bot_perform)}")

            # Track hand changes
            if jax_action < hand_size:  # discard
                tracker.on_play_or_discard(policy_seat, jax_action)
            elif jax_action < 2 * hand_size:  # play
                tracker.on_play_or_discard(policy_seat, jax_action - hand_size)

            await ws.send(json.dumps({
                "type": "notify_action",
                "perform_action": bot_perform,
                "playerIndex": policy_seat,
            }))
            ack = json.loads(await ws.recv())
            if ack.get("type") == "error":
                raise BotError(f"notify_action (policy): {ack['message']}")

        # Step JAX env
        actions = {
            agent: jnp.array(
                jax_action if i == cur_player
                else int(np.argmax(np.asarray(legal_moves[agent])))  # legal no-op for non-acting
            )
            for i, agent in enumerate(env.agents)
        }
        rng, _rng = jax.random.split(rng)
        obs, env_state, _reward, dones, last_info = env.step(_rng, env_state, actions)
        raw_state = unwrap_state(env_state)
        legal_moves = env.get_legal_moves(raw_state)
        done = bool(dones["__all__"])
        t += 1

        lives_after = int(np.asarray(raw_state.life_tokens).sum())
        if verbose:
            step_reward = float(_reward["__all__"]) if isinstance(_reward, dict) else float(_reward)
            status = ""
            if step_reward > 0:
                status = f" +score"
            if lives_after < lives_before:
                status = f" STRIKE! lives={lives_after}"
            if done:
                status += f" DONE"
            if status:
                print(f"    {status}")

        # Also update policy hidden state on bot turns (policy needs to see all obs)
        if cur_player == bot_seat:
            rng_policy = jax.random.fold_in(rng, t)
            legal_for_policy = legal_moves
            if hasattr(policy, "mask_legal_moves"):
                legal_for_policy = policy.mask_legal_moves(env, env_state, legal_moves)
            if isinstance(policy, RLConvPolicy):
                _, hidden_state = policy.act(
                    obs, done, legal_for_policy, rng_policy, hidden_state,
                    env_state=env_state, eval_mode=eval_mode,
                )
            else:
                _, hidden_state = policy.act(
                    obs, done, legal_for_policy, rng_policy, hidden_state,
                    eval_mode=eval_mode,
                )

    # LogWrapper accumulates step rewards: +1 per successful play, -score on bomb-out.
    # So returned_episode_returns = episode score for normal ends, 0 for bomb-outs.
    return int(np.asarray(last_info["returned_episode_returns"])[0])


async def run_eval(args):
    # Build env
    env_kwargs = {}
    base_env = jaxmarl.make("hanabi", **env_kwargs)

    # Wrap with conventions if policy needs it
    pol_cfg = load_yaml_dict_resolved(args.policy_cfg)
    ptype = normalize_policy_type(pol_cfg.get("type", "rl_bc"))

    if ptype == "rl_conv":
        conv_cfg_path = PROXY_EVAL_DIR / "eval_configs/conv.yaml"
        with open(conv_cfg_path) as f:
            conv_cfg = yaml.safe_load(f)
        dummy_cfg = dict(pol_cfg)
        dummy_cfg.update(conv_cfg)
        dummy_cfg["R_MIX"] = None
        base_env_conv, has_conv, conv_strs = maybe_wrap_env_with_conventions(base_env, dummy_cfg)
        env = LogWrapper(base_env_conv)
    else:
        env = LogWrapper(base_env)

    # Build policy
    rng0 = jax.random.PRNGKey(0)
    obs0, state0 = env.reset(rng0)
    raw0 = unwrap_state(state0)
    legal0 = env.get_legal_moves(raw0)
    action_dim = int(legal0[list(env.agents)[0]].shape[-1])

    policy = build_policy_from_cfg(args.policy_cfg, base_env, action_dim=action_dim, eval_mode=args.eval_mode)

    print(f"Policy: {args.policy_cfg}")
    print(f"Bot:    {args.convention} L{args.level} (seat {args.bot_seat})")
    print(f"Games:  {args.num_games}")
    print(f"Connecting to {args.bot_url}...")

    scores = []
    base_rng = jax.random.PRNGKey(args.seed)
    bot_error_count = 0

    ws = await websockets.connect(args.bot_url)
    try:
        for i in range(args.num_games):
            if i > 0 and i % 50 == 0:
                jax.clear_caches()
            rng = jax.random.fold_in(base_rng, i)
            try:
                score = await play_one_game(
                    ws, base_env, env, policy, args.bot_seat, rng, args.eval_mode,
                    verbose=args.verbose,
                )
            except BotError as e:
                bot_error_count += 1
                score = 0
                print(f"  [{i+1}/{args.num_games}] BOT_ERROR ({e}); scoring 0 and reconnecting")
                try:
                    await ws.close()
                except Exception:
                    pass
                ws = await websockets.connect(args.bot_url)
            scores.append(score)
            mean = np.mean(scores)
            sem = np.std(scores, ddof=1) / np.sqrt(len(scores)) if len(scores) > 1 else 0.0
            bor = np.mean(np.array(scores) == 0)
            print(f"  [{i+1}/{args.num_games}] score={score}  mean={mean:.3f} ± {sem:.3f}  bor={bor:.4f}")
    finally:
        try:
            await ws.close()
        except Exception:
            pass

    scores = np.array(scores)
    mean = np.mean(scores)
    stderr = np.std(scores, ddof=1) / np.sqrt(len(scores)) if len(scores) > 1 else 0.0
    bor = np.mean(scores == 0)
    print(f"\nFinal: {mean:.3f} ± {stderr:.3f}  (bomb-out rate: {bor:.4f})")
    if bot_error_count > 0:
        print(f"Bot errors: {bot_error_count} / {len(scores)} games scored 0 due to bot crashes")
    print(f"Scores: min={scores.min()}, max={scores.max()}, median={np.median(scores):.1f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--policy-cfg", required=True, help="Policy config YAML")
    parser.add_argument("--bot-url", default="ws://localhost:8765", help="Bot WS URL")
    parser.add_argument("--num-games", type=int, default=1000)
    parser.add_argument("--bot-seat", type=int, default=0, choices=[0, 1])
    parser.add_argument("--convention", default="HGroup")
    parser.add_argument("--level", type=int, default=1)
    parser.add_argument("--eval-mode", default="greedy", choices=["greedy", "sample"])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--gpu", default=None)
    parser.add_argument("--verbose", action="store_true", help="Print per-turn details")
    args = parser.parse_args()

    if args.gpu is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu

    ensure_train_code_on_path()
    asyncio.run(run_eval(args))


if __name__ == "__main__":
    main()
