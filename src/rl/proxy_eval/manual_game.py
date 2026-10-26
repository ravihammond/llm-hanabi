"""
Interactive manual Hanabi game for proxy-eval policies.

Supports the same per-player YAML schema as `sample_crossplay.py`:
- rl_bc / rl_vae: actor-only checkpoints (+ optional z for vae)
- rl_conv: ActorCritic checkpoints (ippo / obl / obl_conv style)

Example (2P: you vs BC):
uv run python -m rl.proxy_eval.manual_game \
  --num_players 2 --seed 0 --use_jit 0 --eval_mode greedy \
  --player0 human \
  --player1_cfg src/rl/proxy_eval/eval_configs/bc1.yaml

Example (2P: you vs OBL-CONV, and show convention rates):
uv run python -m rl.proxy_eval.manual_game \
  --num_players 2 --seed 0 --use_jit 0 --eval_mode greedy \
  --player0 human \
  --player1_cfg src/rl/proxy_eval/eval_configs/oblconv_full.yaml \
  --convention_metrics

Compatibility: you can also pass `--pol1_cfg/--pol2_cfg` (like `sample_crossplay.py`),
which maps to player0/player1 AI configs (both seats become AI unless you set --player0/--player1).
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import jax
import jax.numpy as jnp
import numpy as np

from jaxmarl import make
from jaxmarl.wrappers.baselines import LogWrapper

from rl.game.game_seed import key_from_game_seed, runtime_key_from_game_seed

# Reuse policy-building code from sample_crossplay to avoid divergence.
from rl.proxy_eval.sample_crossplay import (  # noqa: E402
    Agent as BcVaeAgent,
    ActorLstm,
    ActorLstmPolicyOut,
    RLConvPolicy,
    actor_uses_policy_out,
    infer_convention_cfg_from_policy_cfg,
    infer_z_required_for_rl_vae,
    load_actor_vars_for_rl,
    load_yaml_dict_resolved,
    maybe_wrap_env_with_conventions,
    normalize_policy_type,
    parse_policy_cfg,
    unwrap_state,
)


from rl.proxy_eval.policy_builders import build_actor_module


def _first_legal_action(legal_moves_vec: np.ndarray) -> int:
    """Select the first legal action or the established zero fallback.

    Args:
        legal_moves_vec: Legal-action mask for one player.

    Returns:
        First legal action ID, or zero if none is legal.
    """

    # Choose the first allowed action from the current legal-action mask.

    idxs = np.where(np.asarray(legal_moves_vec) == 1)[0]
    return int(idxs[0]) if len(idxs) else 0


@dataclass
class PlayerController:
    kind: str  # "human" or "ai"
    policy: Optional[Any] = None
    hidden_state: Optional[Any] = None


def build_env_kwargs(num_players: int, player_cfgs: List[Optional[str]]) -> dict:
    """Try to honor ENV_KWARGS for conv policies, then force num_agents from CLI.

    Args:
        num_players: Number of players requested by the command.
        player_cfgs: Optional policy configuration paths in player order.

    Returns:
        Merged environment settings with the requested player count.
    """
    # Merge only convention-policy topology fields and reject conflicting values.
    env_kwargs: dict = {}
    for p in player_cfgs:
        if not p:
            continue
        cfg = parse_policy_cfg(p)
        ptype = normalize_policy_type(cfg.get("type") or cfg.get("policy_type"))
        if ptype != "rl_conv":
            continue
        train_cfg = cfg.get("train_config", None)
        if train_cfg is None:
            train_yaml = cfg.get("train_config_yaml_path") or cfg.get("config_yaml_path") or cfg.get("config_yaml")
            if train_yaml:
                train_cfg = load_yaml_dict_resolved(train_yaml)
        if isinstance(train_cfg, dict):
            for k, v in dict(train_cfg.get("ENV_KWARGS", {})).items():
                if k in env_kwargs and env_kwargs[k] != v:
                    raise ValueError(f"Conflicting ENV_KWARGS between player cfgs for '{k}': {env_kwargs[k]} vs {v}")
                env_kwargs[k] = v

    env_kwargs["num_agents"] = int(num_players)
    env_kwargs.setdefault("hand_size", 5 if num_players <= 3 else 4)
    return env_kwargs


def build_policy_from_cfg(cfg_path: str, env, action_dim: int, eval_mode: str) -> Any:
    """Build a manual-play policy from its configuration file.

    Args:
        cfg_path: Policy configuration file path.
        env: Raw or wrapped Hanabi environment.
        action_dim: Number of available action IDs.
        eval_mode: Greedy or sampled policy execution mode.

    Returns:
        Configured manual-play policy.
    """

    pol_cfg = parse_policy_cfg(cfg_path)
    ptype = normalize_policy_type(pol_cfg.get("type") or pol_cfg.get("policy_type"))

    # Full ActorCritic checkpoints use the training-policy adapter.
    if ptype == "rl_conv":
        params_path = pol_cfg.get("params_path") or pol_cfg.get("params") or pol_cfg.get("checkpoint")
        cfg_yaml = pol_cfg.get("config_yaml_path") or pol_cfg.get("train_config_yaml_path") or pol_cfg.get("config_yaml")
        cfg_dict = pol_cfg.get("train_config", None)
        return RLConvPolicy(
            cfg_yaml,
            env,
            eval_mode=eval_mode,
            params_path=params_path,
            config_dict=cfg_dict,
        )

    return _build_manual_actor_policy(cfg_path, pol_cfg, ptype, env, action_dim)


def init_hidden(policy, num_agents: int):
    """Initialize recurrent state using the policy family calling convention.

    Args:
        policy: Policy whose recurrent state is initialized.
        num_agents: Number of environment agents.

    Returns:
        Initialized recurrent carry, or None for a human controller.
    """

    # Initialize the selected policy carry for the current environment batch.

    if policy is None:
        return None
    if isinstance(policy, RLConvPolicy):
        return policy.initialize_hidden_state(num_agents)
    return policy.initialize_hidden_state()


def get_action_encoding(env) -> Optional[dict]:
    """Try to find the underlying Hanabi `action_encoding` dict {int: str} through wrappers.

    Args:
        env: Raw or wrapped Hanabi environment.

    Returns:
        The action encoding mapping, or None when unavailable.
    """

    # Translate the requested action using the existing environment action layout.
    e = env
    for _ in range(10):
        enc = getattr(e, "action_encoding", None)
        if isinstance(enc, dict):
            return enc
        e = getattr(e, "_env", None)
        if e is None:
            break
    return None


def prompt_human_action(env, legal_moves_dict, curr_player: int, action_encoding: Optional[dict]) -> int:
    """Prompt until the user selects a currently legal action.

    Args:
        env: Raw or wrapped Hanabi environment.
        legal_moves_dict: Legal-action masks indexed by environment agent.
        curr_player: Index of the player acting this turn.
        action_encoding: Optional mapping from action IDs to display codes.

    Returns:
        Selected legal action ID.
    """

    lm = np.stack([np.asarray(legal_moves_dict[a]) for a in env.agents])
    valid = np.where(lm[curr_player] == 1)[0]

    if isinstance(action_encoding, dict):
        print("valid actions:", [(int(a), action_encoding[int(a)]) for a in valid])
        # Map both the full verbose string and a short prefix code.
        # Example values include:
        # - "D0", "P4", "N"
        # - "HR to P1 relative"  -> accept "HR"
        # - "H1 to P1 relative"  -> accept "H1"
        rev: Dict[str, int] = {}
        for k, v in action_encoding.items():
            full = str(v).upper()
            rev[full] = int(k)
            prefix = full.split()[0] if full else full
            if prefix:
                rev.setdefault(prefix, int(k))
    else:
        print("valid actions:", [int(a) for a in valid])
        rev = {}

    while True:
        try:
            raw = input("Insert manual action (idx or code like D0/P4/HR/H3/N): ").strip()
        except KeyboardInterrupt:
            raise
        except Exception:
            print("Invalid input.")
            continue

        # Allow either integer action id or short action code (case-insensitive).
        action: Optional[int] = None
        if raw.isdigit() or (raw.startswith("-") and raw[1:].isdigit()):
            try:
                action = int(raw)
            except Exception:
                action = None
        else:
            action = rev.get(raw.upper(), None)

        if action is None:
            print("Invalid action. Enter an integer id or a code like D0/P4/HR/H3/N.")
            continue
        if action in valid:
            return int(action)
        print("Invalid action (not legal).")


def main():
    """Run the command using its configured policies and environment.

    Returns:
        None.
    """

    args = _parse_arguments()

    _resolve_controllers(args)

    seed = int(args.seed)
    print(f"{'-'*10}\nStarting new game with seed: {seed}\n")

    # Resolve checkpoint topology before adding metric and logging wrappers.
    env_kwargs = build_env_kwargs(args.num_players, [args.player0_cfg, args.player1_cfg])
    base_env = make("hanabi", **env_kwargs)

    base_env = _configure_metrics(args, base_env)

    env = LogWrapper(base_env)

    # Infer action_dim
    rng0 = key_from_game_seed(seed)
    obs0, env_state0 = env.reset(rng0)
    legal0 = env.get_legal_moves(unwrap_state(env_state0))
    first_agent = list(env.agents)[0]
    action_dim = int(legal0[first_agent].shape[-1])

    controllers = _build_controllers(args, env, action_dim)

    _run_game(args, env, seed, controllers)


def _build_manual_actor_policy(cfg_path, pol_cfg, ptype, env, action_dim):
    """Build a manual-play actor with its established defaults.

    Args:
        cfg_path: Policy configuration file path.
        pol_cfg: Optional parsed policy configuration.
        ptype: Policy type or supported alias.
        env: Raw or wrapped Hanabi environment.
        action_dim: Number of available action IDs.

    Returns:
        Configured manual-play actor policy.
    """

    # Actor-only checkpoints share architecture defaults and latent resolution.
    params_path = pol_cfg.get("params_path") or pol_cfg.get("params") or pol_cfg.get("checkpoint")
    if not params_path:
        raise ValueError(f"{ptype} requires params_path in cfg: {cfg_path}")

    actor_vars = load_actor_vars_for_rl(params_path)
    actor_params = actor_vars["params"]

    # Architecture (must match checkpoint). Default to sample_crossplay defaults.
    net = pol_cfg.get("network", pol_cfg)
    pre = net.get("preprocessing_features", [1024])
    lstm = net.get("lstm_features", [512])
    post = net.get("postprocessing_features", [256])
    act_fn = net.get("act_fn", "gelu")
    dropout = float(net.get("dropout", 0.0))

    actor_mod = build_actor_module(actor_params, pre, lstm, post, action_dim, dropout, act_fn)

    if ptype == "rl_bc":
        z = jnp.zeros((0,), dtype=jnp.float32)
    elif ptype == "rl_vae":
        if "sampled_z" in pol_cfg:
            z = jnp.array(pol_cfg["sampled_z"], dtype=jnp.float32)
        else:
            z = infer_z_required_for_rl_vae(
                z_npy=pol_cfg.get("z_npy"),
                yaml_with_z=pol_cfg.get("yaml_with_z"),
            )
    else:
        raise ValueError(f"Unknown policy type in cfg {cfg_path}: {ptype}")

    return BcVaeAgent(actor_mod, actor_vars, z, num_agents=len(env.agents), action_dim=action_dim)


def _parse_arguments():
    """Parse the command with its established argument defaults.

    Returns:
        Parsed command arguments.
    """

    parser = argparse.ArgumentParser(description="Manual Hanabi game with proxy-eval agents.")
    parser.add_argument("--num_players", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--use_jit", type=int, default=0)
    parser.add_argument("--eval_mode", type=str, choices=["greedy", "sample"], default="greedy")
    parser.add_argument("--max_steps", type=int, default=200)

    # Per-seat controller selection (2P default)
    parser.add_argument("--player0", type=str, choices=["human", "ai"], default="human")
    parser.add_argument("--player1", type=str, choices=["human", "ai"], default="ai")
    parser.add_argument("--player0_cfg", type=str, default=None, help="Policy cfg yaml for player0 (if player0=ai)")
    parser.add_argument("--player1_cfg", type=str, default=None, help="Policy cfg yaml for player1 (if player1=ai)")

    # Aliases matching `sample_crossplay.py`
    parser.add_argument("--pol1_cfg", type=str, default=None, help="Alias for --player0_cfg (policy cfg yaml).")
    parser.add_argument("--pol2_cfg", type=str, default=None, help="Alias for --player1_cfg (policy cfg yaml).")

    # Convention metrics (optional)
    parser.add_argument("--convention_metrics", action="store_true", help="Wrap env with convention wrapper and print convention stats each step.")
    parser.add_argument("--convention_cfg", type=str, default=None, help="Optional YAML providing VERIFIER_TYPE / CONVENTIONS / R_MIX.")

    args = parser.parse_args()
    return args


def _resolve_controllers(args):
    """Resolve controller aliases and enforce required policy paths.

    Args:
        args: Parsed command options and derived evaluation settings.

    Returns:
        None.
    """

    if args.num_players != 2:
        raise ValueError("This manual game currently supports num_players=2 only.")

    # Map crossplay-style args to per-seat args.
    if args.pol1_cfg and not args.player0_cfg:
        args.player0_cfg = args.pol1_cfg
        # The legacy alias promotes the default human seat to AI.
        if args.player0 == "human":
            args.player0 = "ai"
    if args.pol2_cfg and not args.player1_cfg:
        args.player1_cfg = args.pol2_cfg
        if args.player1 == "human":
            args.player1 = "ai"

    # If a player cfg is provided directly (player0_cfg/player1_cfg), assume AI unless the
    # user explicitly set --player{0,1} human.
    argv = set(sys.argv[1:])
    if args.player0_cfg and ("--player0" not in argv) and args.player0 == "human":
        args.player0 = "ai"
    if args.player1_cfg and ("--player1" not in argv) and args.player1 == "human":
        args.player1 = "ai"

    if args.player0 == "ai" and not args.player0_cfg:
        raise ValueError("--player0_cfg is required when --player0 ai")
    if args.player1 == "ai" and not args.player1_cfg:
        raise ValueError("--player1_cfg is required when --player1 ai")


def _configure_metrics(args, base_env):
    """Apply the command-specific convention metric configuration.

    Args:
        args: Parsed command options and derived evaluation settings.
        base_env: Hanabi environment before logging is added.

    Returns:
        Environment after optional convention wrapping.
    """

    # Optionally wrap with convention wrapper (metrics only; keep r_mix=0 for score semantics)
    if args.convention_metrics:
        conv_cfg = None
        if args.convention_cfg:
            raw = load_yaml_dict_resolved(args.convention_cfg)
            if isinstance(raw, dict) and raw.get("VERIFIER_TYPE") is not None and raw.get("CONVENTIONS") is not None:
                conv_cfg = {
                    "VERIFIER_TYPE": raw.get("VERIFIER_TYPE"),
                    "CONVENTIONS": raw.get("CONVENTIONS"),
                    "R_MIX": [0.0, 0.0, 0.0],
                }
            else:
                # Allow passing a policy cfg (e.g., eval_configs/conv.yaml) and infer conventions from it.
                conv_cfg = infer_convention_cfg_from_policy_cfg(args.convention_cfg)
                if conv_cfg is None:
                    raise ValueError(
                        "--convention_cfg must either contain VERIFIER_TYPE+CONVENTIONS, "
                        "or be a policy cfg from which we can infer them."
                    )
                conv_cfg = dict(conv_cfg)
                conv_cfg["R_MIX"] = [0.0, 0.0, 0.0]
        else:
            conv_cfg = infer_convention_cfg_from_policy_cfg(args.player0_cfg) or infer_convention_cfg_from_policy_cfg(args.player1_cfg)
            if conv_cfg is None:
                conv_cfg = {"VERIFIER_TYPE": "legacy-h-group-flat", "CONVENTIONS": ["play"], "R_MIX": [0.0, 0.0, 0.0]}
            else:
                conv_cfg = dict(conv_cfg)
                conv_cfg["R_MIX"] = [0.0, 0.0, 0.0]
        base_env, _ = maybe_wrap_env_with_conventions(base_env, conv_cfg)
    return base_env


def _build_controllers(args, env, action_dim):
    """Construct the requested controllers and initialize their carries.

    Args:
        args: Parsed command options and derived evaluation settings.
        env: Raw or wrapped Hanabi environment.
        action_dim: Number of available action IDs.

    Returns:
        Initialized controllers in seat order.
    """

    # Construct policies first, then initialize carries for each AI seat.
    controllers: List[PlayerController] = []
    cfgs = [args.player0_cfg, args.player1_cfg]
    kinds = [args.player0, args.player1]
    for i in range(args.num_players):
        if kinds[i] == "human":
            controllers.append(PlayerController(kind="human"))
        else:
            policy = build_policy_from_cfg(cfgs[i], env, action_dim=action_dim, eval_mode=args.eval_mode)
            controllers.append(PlayerController(kind="ai", policy=policy))

    for c in controllers:
        if c.kind == "ai":
            c.hidden_state = init_hidden(c.policy, num_agents=len(env.agents))
    return controllers


def _ai_actions(controllers, env, env_state, legal_moves, obs, done, seed, t, args):
    """Advance every AI controller and collect its proposed actions.

    Args:
        controllers: Human and AI controllers in seat order.
        env: Raw or wrapped Hanabi environment.
        env_state: Current raw or wrapped environment state.
        legal_moves: Legal-action masks indexed by environment agent.
        obs: Current observations indexed by environment agent.
        done: Episode completion flag.
        seed: Authoritative Game Seed.
        t: Zero-based turn index.
        args: Parsed command options and derived evaluation settings.

    Returns:
        Action vectors indexed by AI controller seat.
    """

    # Update all AI hidden states by running their policy forward (like sample_crossplay).
    ai_actions: Dict[int, np.ndarray] = {}
    for i, c in enumerate(controllers):
        if c.kind != "ai":
            continue
        # Optional convention masking for rl_conv policies.
        legal_for_policy = legal_moves
        if hasattr(c.policy, "mask_legal_moves"):
            legal_for_policy = c.policy.mask_legal_moves(env, env_state, legal_moves)
        if isinstance(c.policy, RLConvPolicy):
            action_vec, new_h = c.policy.act(
                obs,
                done,
                legal_for_policy,
                jax.random.PRNGKey(seed + t + i),
                c.hidden_state,
                env_state=env_state,
                eval_mode=args.eval_mode,
            )
        else:
            action_vec, new_h = c.policy.act(
                obs,
                done,
                legal_for_policy,
                jax.random.PRNGKey(seed + t + i),
                c.hidden_state,
                eval_mode=args.eval_mode,
            )
        c.hidden_state = new_h
        ai_actions[i] = np.asarray(action_vec)
    return ai_actions


def _prepare_turn(env, env_state, legal_moves, obs, done, seed, t, args, controllers):
    """Render the current turn and advance every AI controller.

    Args:
        env: Raw or wrapped Hanabi environment.
        env_state: Current raw or wrapped environment state.
        legal_moves: Legal-action masks indexed by environment agent.
        obs: Current observations indexed by environment agent.
        done: Episode completion flag.
        seed: Authoritative Game Seed.
        t: Zero-based turn index.
        args: Parsed command options and derived evaluation settings.
        controllers: Human and AI controllers in seat order.

    Returns:
        Acting player index and proposals from all AI controllers.
    """

    # Try authority-state rendering before falling back to the wrapped state.
    try:
        env.render(unwrap_state(env_state))
    except Exception:
        try:
            env.render(env_state)
        except Exception:
            pass

    raw_state = unwrap_state(env_state)
    curr_player = int(np.argmax(np.asarray(raw_state.cur_player_idx)))
    print(f"\nTurn {t} | curr_player={curr_player}\n")

    ai_actions = _ai_actions(controllers, env, env_state, legal_moves, obs, done, seed, t, args)
    return curr_player, ai_actions


def _turn_actions(controllers, curr_player, legal_moves, env, action_encoding, ai_actions):
    """Choose the acting controller proposal and print its action.

    Args:
        controllers: Human and AI controllers in seat order.
        curr_player: Index of the player acting this turn.
        legal_moves: Legal-action masks indexed by environment agent.
        env: Raw or wrapped Hanabi environment.
        action_encoding: Optional mapping from action IDs to display codes.
        ai_actions: Action vectors proposed by each AI controller.

    Returns:
        Action dictionary indexed by environment agent.
    """

    # Human input overrides one legal default; AI supplies a full action vector.
    if controllers[curr_player].kind == "human":
        # Start with a fully-legal default action dict, then override acting player.
        actions_np = np.array([_first_legal_action(np.asarray(legal_moves[a])) for a in env.agents], dtype=np.int32)
        human_action = prompt_human_action(env, legal_moves, curr_player, action_encoding)
        actions_np[curr_player] = human_action
    else:
        # Use the acting player's policy's proposal for all agents (matches sample_crossplay).
        actions_np = ai_actions[curr_player].astype(np.int32)

    # Print played action
    if isinstance(action_encoding, dict):
        print(f"Action played: {action_encoding[int(actions_np[curr_player])]}")
    else:
        print(f"Action idx played: {int(actions_np[curr_player])}")

    actions = {agent: jnp.array(actions_np[i]) for i, agent in enumerate(env.agents)}
    return actions


def _score_turn(args, infos, reward, cum_rew):
    """Accumulate raw reward and print requested convention metrics.

    Args:
        args: Parsed command options and derived evaluation settings.
        infos: Information returned by the environment step.
        reward: Reward dictionary from the environment step.
        cum_rew: Cumulative raw environment reward.

    Returns:
        Updated cumulative raw reward.
    """

    # True env reward if convention wrapper is present; else reward["__all__"].
    if args.convention_metrics and isinstance(infos, dict) and "env_reward" in infos:
        step_rew = float(infos["env_reward"][0])
    else:
        step_rew = float(reward["__all__"])
    cum_rew += step_rew

    if args.convention_metrics and isinstance(infos, dict) and "convention_action_taken" in infos:
        print(
            f"conv_applies={float(infos['convention_applies'][0]):.0f}, "
            f"conv_played={float(infos['convention_played'][0]):.0f}, "
            f"conv_broken={float(infos['convention_broken'][0]):.0f}, "
            f"conv_taken={float(infos['convention_action_taken'][0]):.0f}"
        )
    return cum_rew


def _run_game(args, env, seed, controllers):
    """Run and render the manual game with the original RNG schedule.

    Args:
        args: Parsed command options and derived evaluation settings.
        env: Raw or wrapped Hanabi environment.
        seed: Authoritative Game Seed.
        controllers: Human and AI controllers in seat order.

    Returns:
        None.
    """

    # Reset from the Game Seed and keep runtime draws on their separate key.
    use_jit = bool(args.use_jit)
    with jax.disable_jit(not use_jit):
        rng = runtime_key_from_game_seed(seed)
        obs, env_state = env.reset(key_from_game_seed(seed))
        legal_moves = env.get_legal_moves(unwrap_state(env_state))

        done = False
        cum_rew = 0.0
        t = 0

        action_encoding = get_action_encoding(env)
        print("\n" + "=" * 60 + "\n")
        print("Action encoding:")
        if isinstance(action_encoding, dict):
            print(action_encoding)
        else:
            print("<could not resolve action_encoding; only integer ids will be accepted>")
        print("\n" + "=" * 60 + "\n")

        while (not done) and (t < args.max_steps):
            curr_player, ai_actions = _prepare_turn(env, env_state, legal_moves, obs, done, seed, t, args, controllers)

            actions = _turn_actions(controllers, curr_player, legal_moves, env, action_encoding, ai_actions)

            rng, _rng = jax.random.split(rng)
            obs, env_state, reward, dones, infos = env.step(_rng, env_state, actions)
            legal_moves = env.get_legal_moves(unwrap_state(env_state))

            cum_rew = _score_turn(args, infos, reward, cum_rew)

            done = bool(dones["__all__"])
            t += 1

            print("\n" + "=" * 60 + "\n")

        print("Game Ended. Score:", cum_rew)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(0)
