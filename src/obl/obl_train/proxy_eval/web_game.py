"""
Web-based Hanabi UI: human vs trained JAX policy bot.

Usage (outside Docker):
    cd src/obl/obl_train/proxy_eval
    python web_game.py --human-player 1 --player0-cfg eval_configs/bc1.yaml --port 8765
    # Open http://localhost:8765

Usage (via Docker / Makefile):
    make play-web

Dependencies: fastapi, uvicorn[standard]
    pip install fastapi 'uvicorn[standard]'
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import jax
import jax.numpy as jnp
import numpy as np

try:
    from fastapi import FastAPI, WebSocket, WebSocketDisconnect
    from fastapi.responses import HTMLResponse
    from fastapi.staticfiles import StaticFiles
    import uvicorn
except ImportError:
    print(
        "Missing dependencies. Run:  pip install fastapi 'uvicorn[standard]'",
        file=sys.stderr,
    )
    sys.exit(1)

from jaxmarl import make
from jaxmarl.wrappers.baselines import LogWrapper

from manual_game import (
    PlayerController,
    RLConvPolicy,
    _first_legal_action,
    build_env_kwargs,
    build_policy_from_cfg,
    get_action_encoding,
    init_hidden,
)
from sample_crossplay import unwrap_state

STATIC_DIR = Path(__file__).parent / "static"
STATIC_DIR.mkdir(exist_ok=True)


# ---------------------------------------------------------------------------
# State serialisation — the new render()
# ---------------------------------------------------------------------------

def state_to_dict(
    state,
    base_env,
    human_player: int,
    legal_moves_dict: dict,
    game_log: List[str],
    is_human_turn: bool,
    card_id_map: dict = None,
) -> dict:
    """Convert raw JAX State arrays → JSON-serialisable dict for the browser."""
    color_map  = base_env.color_map
    hand_size  = base_env.hand_size
    num_colors = base_env.num_colors
    num_ranks  = base_env.num_ranks
    num_agents = base_env.num_agents
    s          = state

    # ---- scalars ----
    turn        = int(s.turn)
    score       = int(s.score)
    info_tokens = int(np.asarray(s.info_tokens).sum())
    life_tokens = int(np.asarray(s.life_tokens).sum())
    deck_size   = int(np.asarray(s.remaining_deck_size).sum())
    cur_player  = int(np.argmax(np.asarray(s.cur_player_idx)))
    terminal    = bool(s.terminal)

    # ---- fireworks ----
    # state.fireworks is (num_colors, num_ranks) thermometer per color row
    fireworks = {
        color_map[c]: int(np.asarray(s.fireworks[c]).sum())
        for c in range(num_colors)
    }

    # ---- hands ----
    hands_np      = np.asarray(s.player_hands)    # (N, H, C, R)
    colors_rev_np = np.asarray(s.colors_revealed)  # (N, H, C)
    ranks_rev_np  = np.asarray(s.ranks_revealed)   # (N, H, R)
    know_np       = np.asarray(s.card_knowledge).reshape(
        num_agents, hand_size, num_colors, num_ranks
    )  # (N, H, C, R)

    # v0 belief: remaining card counts for normalization
    full_deck_np = np.asarray(base_env.get_full_deck()).sum(axis=0)  # (C, R)
    discards_np  = np.asarray(s.discard_pile).sum(axis=0)            # (C, R)
    fireworks_np = np.asarray(s.fireworks)                           # (C, R)
    remaining    = full_deck_np - discards_np - fireworks_np         # (C, R)

    hands = []
    for p in range(num_agents):
        cards = []
        for i in range(hand_size):
            mat = hands_np[p, i]           # (C, R)
            if not mat.any():
                cards.append({
                    "pos": i, "empty": True, "card_id": None,
                    "color": None, "rank": None,
                    "color_hint": None, "rank_hint": None,
                    "possible_colors": [], "possible_ranks": [],
                })
                continue

            c_idx = int(np.argmax(mat.sum(axis=1)))
            r_idx = int(np.argmax(mat.sum(axis=0)))

            # Unique card_id from session tracker (each physical card instance gets its own ID)
            card_id = card_id_map.get((p, i)) if card_id_map else f"{color_map[c_idx]}{r_idx + 1}"
            is_self = (p == human_player)

            cr = colors_rev_np[p, i]  # (C,)
            rr = ranks_rev_np[p, i]   # (R,)
            color_hint = color_map[int(np.argmax(cr))] if cr.any() else None
            rank_hint  = int(np.argmax(rr)) + 1        if rr.any() else None

            kn = know_np[p, i]  # (C, R)
            possible_colors = [color_map[c] for c in range(num_colors) if kn[c].any()]
            possible_ranks  = [int(r) + 1   for r in range(num_ranks)  if kn[:, r].any()]

            # Compute v0 belief for this card (normalized probability over C×R)
            belief = []
            if not is_self:
                raw_belief = kn * remaining  # (C, R)
                total = raw_belief.sum()
                if total > 0:
                    norm_belief = raw_belief / total
                    for c in range(num_colors):
                        for r in range(num_ranks):
                            prob = float(norm_belief[c, r])
                            if prob > 0.01:
                                belief.append({"color": color_map[c], "rank": r + 1, "prob": round(prob, 3)})

            cards.append({
                "pos": i, "empty": False, "card_id": card_id,
                "color": None if is_self else color_map[c_idx],
                "rank":  None if is_self else r_idx + 1,
                "color_hint":     color_hint,
                "rank_hint":      rank_hint,
                "possible_colors": possible_colors,
                "possible_ranks":  possible_ranks,
                "belief":         belief,
            })
        hands.append({"player": p, "is_self": p == human_player, "cards": cards})

    # ---- discard pile ----
    # state.discard_pile: (deck_size, C, R) — same shape as deck; non-zero = discarded card
    discard_pile = []
    for card in np.asarray(s.discard_pile):
        if card.any():
            c = int(np.argmax(card.sum(axis=1)))
            r = int(np.argmax(card.sum(axis=0)))
            discard_pile.append({"color": color_map[c], "rank": r + 1})

    # ---- legal moves for current player ----
    cur_agent = base_env.agents[cur_player]
    legal_vec  = np.asarray(legal_moves_dict[cur_agent])
    legal_moves = [int(i) for i in np.where(legal_vec == 1)[0]]

    # ---- hint action → int mappings (for frontend buttons) ----
    color_hint_start = 2 * hand_size
    rank_hint_start  = color_hint_start + (num_agents - 1) * num_colors
    # In 2P there is only one target (P1 relative), so offset = 0 per convention.
    color_hint_actions = {color_map[c]: int(color_hint_start + c) for c in range(num_colors)}
    rank_hint_actions  = {str(r + 1): int(rank_hint_start + r)    for r in range(num_ranks)}

    ae = get_action_encoding(base_env)
    action_encoding_json = {str(k): v for k, v in ae.items()} if ae else {}

    return {
        "type":            "state",
        "turn":            turn,
        "score":           score,
        "info_tokens":     info_tokens,
        "max_info_tokens": int(base_env.max_info_tokens),
        "life_tokens":     life_tokens,
        "max_life_tokens": int(base_env.max_life_tokens),
        "deck_size":       deck_size,
        "cur_player":      cur_player,
        "human_player":    human_player,
        "is_human_turn":   is_human_turn,
        "fireworks":       fireworks,
        "hands":           hands,
        "discard_pile":    discard_pile,
        "legal_moves":     legal_moves,
        "color_hint_actions": color_hint_actions,
        "rank_hint_actions":  rank_hint_actions,
        "action_encoding": action_encoding_json,
        "game_log":        game_log[-15:],
        "terminal":        terminal,
        "color_map":       list(color_map),
        "hand_size":       hand_size,
        "num_colors":      num_colors,
        "num_ranks":       num_ranks,
    }


# ---------------------------------------------------------------------------
# Game session
# ---------------------------------------------------------------------------

@dataclass
class GameSession:
    base_env:     Any
    env:          Any
    controllers:  List[PlayerController]
    human_player: int
    eval_mode:    str
    seed:         int

    rng:          Any                = None
    obs:          Any                = None
    env_state:    Any                = None
    legal_moves:  Any                = None
    done:         bool               = False
    t:            int                = 0
    game_log:     List[str]          = field(default_factory=list)
    state_history: List[dict]        = field(default_factory=list)
    _card_id_counter: int            = 0
    _card_id_map: dict               = field(default_factory=dict)   # (player, pos) -> card_id str
    _prev_hands_sig: dict            = field(default_factory=dict)   # (player, pos) -> (c_idx, r_idx)

    def _assign_card_ids(self):
        """Compare current hands to previous snapshot, assign stable IDs to each card."""
        raw = unwrap_state(self.env_state)
        hands_np = np.asarray(raw.player_hands)
        num_agents = self.base_env.num_agents
        hand_size = self.base_env.hand_size
        color_map = self.base_env.color_map

        new_sig = {}
        new_id_map = {}

        for p in range(num_agents):
            for i in range(hand_size):
                mat = hands_np[p, i]
                if not mat.any():
                    continue
                c_idx = int(np.argmax(mat.sum(axis=1)))
                r_idx = int(np.argmax(mat.sum(axis=0)))
                sig = (c_idx, r_idx)
                new_sig[(p, i)] = sig

                # Check if same card was here before
                if self._prev_hands_sig.get((p, i)) == sig and (p, i) in self._card_id_map:
                    new_id_map[(p, i)] = self._card_id_map[(p, i)]
                else:
                    # New card in this slot — assign fresh ID
                    self._card_id_counter += 1
                    new_id_map[(p, i)] = f"c{self._card_id_counter}"

        self._prev_hands_sig = new_sig
        self._card_id_map = new_id_map

    def get_card_id(self, player, pos):
        return self._card_id_map.get((player, pos))

    def reset(self, seed: Optional[int] = None):
        if seed is not None:
            self.seed = seed
        self.rng = jax.random.PRNGKey(self.seed)
        self.rng, _rng = jax.random.split(self.rng)
        self.obs, self.env_state = self.env.reset(_rng)
        self.legal_moves = self.env.get_legal_moves(unwrap_state(self.env_state))
        self.done = False
        self.t = 0
        self.game_log = []
        self.state_history = []
        self._card_id_counter = 0
        self._card_id_map = {}
        self._prev_hands_sig = {}
        self._assign_card_ids()
        for c in self.controllers:
            if c.kind == "ai":
                c.hidden_state = init_hidden(c.policy, num_agents=len(self.env.agents))

    def cur_player(self) -> int:
        raw = unwrap_state(self.env_state)
        return int(np.argmax(np.asarray(raw.cur_player_idx)))

    def run_ai_agents(self) -> Dict[int, np.ndarray]:
        """Run ALL AI agents forward (updates hidden states). Returns per-player action arrays."""
        ai_actions: Dict[int, np.ndarray] = {}
        for i, c in enumerate(self.controllers):
            if c.kind != "ai":
                continue
            legal_for_policy = self.legal_moves
            if hasattr(c.policy, "mask_legal_moves"):
                legal_for_policy = c.policy.mask_legal_moves(
                    self.env, self.env_state, self.legal_moves
                )
            rng_i = jax.random.PRNGKey(self.seed + self.t * 10 + i)
            if isinstance(c.policy, RLConvPolicy):
                action_vec, new_h = c.policy.act(
                    self.obs, self.done, legal_for_policy, rng_i, c.hidden_state,
                    env_state=self.env_state, eval_mode=self.eval_mode,
                )
            else:
                action_vec, new_h = c.policy.act(
                    self.obs, self.done, legal_for_policy, rng_i, c.hidden_state,
                    eval_mode=self.eval_mode,
                )
            c.hidden_state = new_h
            ai_actions[i] = np.asarray(action_vec)
        return ai_actions

    def step(self, actions_np: np.ndarray):
        actions = {
            agent: jnp.array(actions_np[i])
            for i, agent in enumerate(self.env.agents)
        }
        self.rng, _rng = jax.random.split(self.rng)
        self.obs, self.env_state, _reward, dones, _ = self.env.step(
            _rng, self.env_state, actions
        )
        self.legal_moves = self.env.get_legal_moves(unwrap_state(self.env_state))
        self.done = bool(dones["__all__"])
        self.t += 1
        self._assign_card_ids()

    def state_dict(self) -> dict:
        raw = unwrap_state(self.env_state)
        cur_p = self.cur_player()
        sd = state_to_dict(
            raw, self.base_env, self.human_player,
            self.legal_moves, self.game_log,
            is_human_turn=(cur_p == self.human_player),
            card_id_map=self._card_id_map,
        )
        self.state_history.append(sd)
        sd["history_index"] = len(self.state_history) - 1
        sd["history_length"] = len(self.state_history)
        return sd

    def is_legal(self, action: int) -> bool:
        cur_p  = self.cur_player()
        agent  = self.env.agents[cur_p]
        vec    = np.asarray(self.legal_moves[agent])
        return bool(vec[action]) if 0 <= action < len(vec) else False

    def log(self, player: int, action: int):
        ae = get_action_encoding(self.base_env)
        action_str = ae.get(action, str(action)) if ae else str(action)
        self.game_log.append(f"T{self.t}: P{player} → {action_str}")


# ---------------------------------------------------------------------------
# FastAPI app
# ---------------------------------------------------------------------------

app = FastAPI()

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

_args: Optional[argparse.Namespace] = None  # set in main()
_game_count: int = 0  # auto-incremented for each new game


@app.get("/")
async def root():
    html_path = STATIC_DIR / "game.html"
    if html_path.exists():
        return HTMLResponse(html_path.read_text())
    return HTMLResponse(
        "<h1>game.html not found</h1>"
        "<p>Expected at: proxy_eval/static/game.html</p>"
    )


def _make_session() -> GameSession:
    args = _args
    env_kwargs = build_env_kwargs(
        args.num_players, [args.player0_cfg, args.player1_cfg]
    )
    base_env = make("hanabi", **env_kwargs)
    env      = LogWrapper(base_env)

    # Probe action_dim
    rng0 = jax.random.PRNGKey(args.seed)
    obs0, state0 = env.reset(rng0)
    legal0 = env.get_legal_moves(unwrap_state(state0))
    action_dim = int(legal0[list(env.agents)[0]].shape[-1])

    # Build per-seat controllers
    cfgs = [args.player0_cfg, args.player1_cfg]
    controllers: List[PlayerController] = []
    for i in range(args.num_players):
        if i == args.human_player:
            controllers.append(PlayerController(kind="human"))
        else:
            policy = build_policy_from_cfg(
                cfgs[i], env, action_dim=action_dim, eval_mode=args.eval_mode
            )
            controllers.append(PlayerController(kind="ai", policy=policy))

    session = GameSession(
        base_env=base_env,
        env=env,
        controllers=controllers,
        human_player=args.human_player,
        eval_mode=args.eval_mode,
        seed=args.seed,
    )
    session.reset()
    return session


@app.websocket("/ws")
async def ws_endpoint(websocket: WebSocket):
    await websocket.accept()
    session = _make_session()

    # Send initial board
    await websocket.send_json(session.state_dict())

    try:
        while True:
            cur_p = session.cur_player()

            if cur_p == session.human_player:
                # ---- Human turn: wait for browser message ----
                msg = await websocket.receive_json()

                if msg.get("type") == "new_game":
                    session.reset()
                    await websocket.send_json(session.state_dict())
                    continue

                if msg.get("type") == "get_history":
                    idx = int(msg.get("index", 0))
                    if 0 <= idx < len(session.state_history):
                        hist = dict(session.state_history[idx])
                        hist["type"] = "history_state"
                        await websocket.send_json(hist)
                    continue

                action = int(msg.get("action", -1))
                if not session.is_legal(action):
                    await websocket.send_json({
                        "type": "error",
                        "message": f"Action {action} is not legal.",
                    })
                    continue

                # Update all AI hidden states (they must see every observation)
                ai_actions = session.run_ai_agents()

                # Build actions array: human's action for acting seat, legal default elsewhere
                actions_np = np.array(
                    [_first_legal_action(np.asarray(session.legal_moves[a]))
                     for a in session.env.agents],
                    dtype=np.int32,
                )
                actions_np[cur_p] = action
                session.log(cur_p, action)
                session.step(actions_np)

            else:
                # ---- Bot turn ----
                await websocket.send_json({"type": "bot_thinking", "player": cur_p})

                ai_actions = session.run_ai_agents()
                bot_action_vec = ai_actions[cur_p]  # (num_agents,) — only cur_p's action matters
                bot_action = int(bot_action_vec[cur_p])

                # Build actions array: bot's action for acting seat, legal default elsewhere
                actions_np = np.array(
                    [_first_legal_action(np.asarray(session.legal_moves[a]))
                     for a in session.env.agents],
                    dtype=np.int32,
                )
                actions_np[cur_p] = bot_action

                ae = get_action_encoding(session.base_env)
                action_str = ae.get(bot_action, str(bot_action)) if ae else str(bot_action)

                session.log(cur_p, bot_action)
                session.step(actions_np)

                await websocket.send_json({
                    "type":       "action_result",
                    "player":     cur_p,
                    "action":     bot_action,
                    "action_str": action_str,
                })

            # Send updated board state
            sd = session.state_dict()
            await websocket.send_json(sd)

            if session.done:
                raw    = unwrap_state(session.env_state)
                reason = (
                    "bombed"       if raw.bombed       else
                    "out_of_lives" if raw.out_of_lives else
                    "deck_empty"
                )
                # Reuse score from state_dict (already computed and shown in header)
                await websocket.send_json({
                    "type":      "game_over",
                    "score":     sd["score"],
                    "max_score": session.base_env.num_colors * session.base_env.num_ranks,
                    "reason":    reason,
                })
                # Wait for "new_game" before resuming loop (allow history requests)
                while True:
                    msg = await websocket.receive_json()
                    if msg.get("type") == "get_history":
                        idx = int(msg.get("index", 0))
                        if 0 <= idx < len(session.state_history):
                            hist = dict(session.state_history[idx])
                            hist["type"] = "history_state"
                            await websocket.send_json(hist)
                        continue
                    if msg.get("type") == "new_game":
                        session.reset()
                        break
                    await websocket.send_json(session.state_dict())

    except WebSocketDisconnect:
        pass
    except Exception as exc:
        try:
            await websocket.send_json({"type": "error", "message": str(exc)})
        except Exception:
            pass


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--human-player", type=int, default=1, choices=[0, 1],
                   help="Which seat is the human (default: 1)")
    p.add_argument("--player0-cfg", type=str, default=None,
                   help="Policy config YAML for player 0 (required when player 0 is AI)")
    p.add_argument("--player1-cfg", type=str, default=None,
                   help="Policy config YAML for player 1 (required when player 1 is AI)")
    p.add_argument("--port",        type=int,   default=8765)
    p.add_argument("--host",        type=str,   default="0.0.0.0")
    p.add_argument("--seed",        type=int,   default=0)
    p.add_argument("--eval-mode",   type=str,   choices=["greedy", "sample"], default="greedy")
    p.add_argument("--num-players", type=int,   default=2)
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()

    # Validate: every non-human seat must have a policy cfg
    cfgs = [args.player0_cfg, args.player1_cfg]
    for i in range(args.num_players):
        if i != args.human_player and not cfgs[i]:
            print(
                f"Error: --player{i}-cfg is required (player {i} is AI).",
                file=sys.stderr,
            )
            sys.exit(1)

    _args = args
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")
