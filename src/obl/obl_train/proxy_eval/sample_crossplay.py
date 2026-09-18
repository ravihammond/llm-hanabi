"""Evaluate proxy policies and preserve the established public imports."""

import argparse
from typing import Optional
import jax.numpy as jnp
from jaxmarl import make
from jaxmarl.wrappers.baselines import LogWrapper
from rl.game_seed import key_from_game_seed, keys_from_game_seed_range
from obl.obl_train.proxy_eval.multi_layer_lstm import LstmCellWithHiddenStateReset
from obl.obl_train.proxy_eval.policy_config import (
    unwrap_state,
    ensure_train_code_on_path,
    load_yaml_dict,
    deep_update,
    load_yaml_dict_resolved,
    normalize_policy_type,
    parse_policy_cfg,
    infer_convention_cfg_from_policy_cfg,
    maybe_wrap_env_with_conventions,
    load_flax_safetensors,
    load_actor_vars_for_rl,
    actor_uses_policy_out,
    infer_z_required_for_rl_vae,
)
from obl.obl_train.proxy_eval.actor_policy import (
    zeros_lstm_carry,
    ActorLstm,
    ActorLstmPolicyOut,
    Agent,
)
from obl.obl_train.proxy_eval.convention_policy import (
    RLConvPolicy,
)
from obl.obl_train.proxy_eval.policy_builders import (
    get_agents,
)
from obl.obl_train.proxy_eval.rollout import (
    _convention_metric_rows,
    play_game,
    play_games,
    play_game_parameterized,
    evaluate_joint_policies_batched,
    evaluate_seeds_vs_bot,
    evaluate_inter_seed_xp,
)


def main():
    """Run the command using its configured policies and environment.

    Returns:
        None.
    """

    args = _parse_arguments()

    # Back-compat: if no cfg files, require explicit policy types.
    if args.pol1_cfg is None and args.pol1_type is None:
        raise ValueError("Must provide --pol1_cfg or --pol1_type.")
    if args.pol2_cfg is None and args.pol2_type is None:
        raise ValueError("Must provide --pol2_cfg or --pol2_type.")

    # Build environment & infer action_dim.
    #
    # If a conv policy config is provided, honor its ENV_KWARGS (num_colors, tokens, etc.)
    # to avoid silent observation/action-space mismatches.
    base_env = _build_base_environment(args)

    base_env = _configure_metrics(args, base_env)

    env = LogWrapper(base_env)

    rng0 = key_from_game_seed(args.seed)
    obs0, env_state0 = env.reset(rng0)
    legal0 = env.get_legal_moves(unwrap_state(env_state0))
    first_agent = list(env.agents)[0]
    args.action_dim = int(legal0[first_agent].shape[-1])

    # Evaluate consecutive Game Seeds and report their aggregate scores.
    rng_keys = keys_from_game_seed_range(args.seed, args.num_rollouts)
    mean, sem, bomb_out_rate, metrics = play_games(rng_keys, args, env)
    _print_results(args, mean, sem, bomb_out_rate, metrics)


def _add_network_arguments(parser):
    """Register environment and actor architecture arguments.

    Args:
        parser: Command argument parser to extend.

    Returns:
        None.
    """

    # Configure the game topology, seeded rollout batch, and JIT mode.
    parser.add_argument("--num_players", type=int, default=2)
    parser.add_argument("--num_rollouts", type=int, default=128)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--use_jit", type=int, default=1)

    # Network architecture (must match checkpoints)
    parser.add_argument("--preprocessing_features", type=int, nargs="+", default=[1024])
    parser.add_argument("--lstm_features", type=int, nargs="+", default=[512])
    parser.add_argument("--postprocessing_features", type=int, nargs="+", default=[256])
    parser.add_argument("--dropout", type=float, default=0.0)

    parser.add_argument(
        "--act_fn", type=str, choices=["relu", "gelu"], default="gelu",
        help="Global fallback activation; overridden by --pol{1,2}_act_fn."
    )
    parser.add_argument("--pol1_act_fn", type=str, choices=["relu", "gelu"], default=None)
    parser.add_argument("--pol2_act_fn", type=str, choices=["relu", "gelu"], default=None)

    # Optional per-policy architecture overrides
    parser.add_argument("--pol1_preprocessing_features", type=int, nargs="+", default=None)
    parser.add_argument("--pol1_lstm_features", type=int, nargs="+", default=None)
    parser.add_argument("--pol1_postprocessing_features", type=int, nargs="+", default=None)

    parser.add_argument("--pol2_preprocessing_features", type=int, nargs="+", default=None)
    parser.add_argument("--pol2_lstm_features", type=int, nargs="+", default=None)
    parser.add_argument("--pol2_postprocessing_features", type=int, nargs="+", default=None)


def _add_policy_arguments(parser):
    """Register per-policy configuration and checkpoint arguments.

    Args:
        parser: Command argument parser to extend.

    Returns:
        None.
    """

    # Accept configuration files before resolving explicit policy-type fallbacks.
    parser.add_argument(
        "--pol1_cfg",
        type=str,
        default=None,
        help="Preferred: policy config yaml (bc/vae/conv). If set, overrides most --pol1_* flags.",
    )
    parser.add_argument(
        "--pol2_cfg",
        type=str,
        default=None,
        help="Preferred: policy config yaml (bc/vae/conv). If set, overrides most --pol2_* flags.",
    )

    parser.add_argument("--pol1_type", type=str, choices=["rl_bc", "rl_vae", "rl_conv"], required=False)
    parser.add_argument("--pol2_type", type=str, choices=["rl_bc", "rl_vae", "rl_conv"], required=False)

    # RL checkpoints (required for rl_bc/rl_vae; optional for rl_conv)
    parser.add_argument("--pol1_params", type=str, default=None)
    parser.add_argument("--pol2_params", type=str, default=None)

    # rl_vae requires z explicitly
    parser.add_argument("--pol1_z_npy", type=str, default=None)
    parser.add_argument("--pol1_yaml_with_z", type=str, default=None)
    parser.add_argument("--pol2_z_npy", type=str, default=None)
    parser.add_argument("--pol2_yaml_with_z", type=str, default=None)

    # rl_conv requires the training config yaml (for ActorCritic architecture + verifier settings)
    parser.add_argument("--pol1_config_yaml", type=str, default=None)
    parser.add_argument("--pol2_config_yaml", type=str, default=None)


def _add_evaluation_arguments(parser):
    """Register execution-mode and convention-metric arguments.

    Args:
        parser: Command argument parser to extend.

    Returns:
        None.
    """

    # Select deterministic or sampled actions before enabling optional metrics.
    parser.add_argument(
        "--eval_mode", type=str, choices=["greedy", "sample"], default="greedy",
        help="greedy: argmax over masked logits; sample: draw from Categorical(logits)."
    )

    # Convention metrics (optional, works for any policy types)
    parser.add_argument(
        "--convention_metrics",
        action="store_true",
        help=(
            "If set, wrap the env with the convention wrapper and print convention rates "
            "(play_rate, action_taken_rate, applies_rate, broken_rate)."
        ),
    )
    parser.add_argument(
        "--convention_cfg",
        type=str,
        default=None,
        help=(
            "Optional YAML providing VERIFIER_TYPE / CONVENTIONS / R_MIX for convention metrics. "
            "If omitted but --convention_metrics is set, defaults to VERIFIER_TYPE='legacy-h-group-flat', CONVENTIONS=['play']."
        ),
    )


def _parse_arguments():
    """Parse the command with its established argument defaults.

    Returns:
        Parsed command arguments.
    """

    parser = argparse.ArgumentParser(description="Cross-play evaluation (rl_bc / rl_vae / rl_conv).")

    _add_network_arguments(parser)

    _add_policy_arguments(parser)

    _add_evaluation_arguments(parser)

    args = parser.parse_args()
    return args


def infer_env_kwargs_from_policy_cfg(cfg_path: Optional[str]) -> Optional[dict]:
    """Read environment settings from a convention policy configuration.

    Args:
        cfg_path: Policy configuration file path.

    Returns:
        Environment keyword arguments, or None without a convention config.
    """

    # Only convention policies carry the training environment configuration.
    if not cfg_path:
        return None
    pol_cfg = parse_policy_cfg(cfg_path)
    ptype = normalize_policy_type(pol_cfg.get("type") or pol_cfg.get("policy_type"))
    if ptype != "rl_conv":
        return None
    train_cfg = pol_cfg.get("train_config", None)
    if train_cfg is None:
        train_yaml = (
            pol_cfg.get("train_config_yaml_path")
            or pol_cfg.get("config_yaml_path")
            or pol_cfg.get("config_yaml")
        )
        if train_yaml:
            train_cfg = load_yaml_dict_resolved(train_yaml)
    if not isinstance(train_cfg, dict):
        return None
    return dict(train_cfg.get("ENV_KWARGS", {}))


def _build_base_environment(args):
    """Build Hanabi with consistent policy environment settings.

    Args:
        args: Parsed command options and derived evaluation settings.

    Returns:
        Hanabi environment with the resolved topology.
    """

    env_kwargs_1 = infer_env_kwargs_from_policy_cfg(args.pol1_cfg)
    env_kwargs_2 = infer_env_kwargs_from_policy_cfg(args.pol2_cfg)

    env_kwargs = {}
    for d in (env_kwargs_1, env_kwargs_2):
        if not d:
            continue
        # Ensure consistency between pol1/pol2 if both specify ENV_KWARGS.
        for k, v in d.items():
            if k in env_kwargs and env_kwargs[k] != v:
                raise ValueError(f"pol1/pol2 ENV_KWARGS conflict for key '{k}': {env_kwargs[k]} vs {v}")
            env_kwargs[k] = v

    # Always force num_agents from CLI.
    env_kwargs["num_agents"] = int(args.num_players)
    # Ensure hand_size is set (some JaxMARL versions accept it explicitly).
    env_kwargs.setdefault("hand_size", 5 if args.num_players <= 3 else 4)

    base_env = make("hanabi", **env_kwargs)
    return base_env


def _configure_metrics(args, base_env):
    """Apply the command-specific convention metric configuration.

    Args:
        args: Parsed command options and derived evaluation settings.
        base_env: Hanabi environment before logging is added.

    Returns:
        Environment after optional convention wrapping.
    """

    # Convention wrapper for metrics (mirrors `obl_train/eval.py`).
    # IMPORTANT: Only wrap the env when the user explicitly requests metrics; otherwise
    # we avoid changing reward semantics / info keys for standard score evaluation.
    args.collect_convention_metrics = False
    if args.convention_metrics:
        # Priority:
        # - explicit --convention_cfg
        # - inferred from conv policy cfg (if present)
        # - default legacy-h-group-flat/play
        conv_cfg = None
        if args.convention_cfg:
            conv_raw = load_yaml_dict_resolved(args.convention_cfg)
            if conv_raw.get("VERIFIER_TYPE") == "h-group":
                conv_cfg = {"VERIFIER_TYPE": "h-group"}
            else:
                r_mix = conv_raw.get("R_MIX")
                if r_mix is False:
                    r_mix = None
                conv_cfg = {
                    "VERIFIER_TYPE": conv_raw.get("VERIFIER_TYPE"),
                    "CONVENTIONS": conv_raw.get("CONVENTIONS"),
                    "R_MIX": r_mix,
                }
                if conv_cfg["VERIFIER_TYPE"] is None or conv_cfg["CONVENTIONS"] is None:
                    raise ValueError(
                        "legacy --convention_cfg must contain "
                        "VERIFIER_TYPE and CONVENTIONS"
                    )
        else:
            conv_cfg = infer_convention_cfg_from_policy_cfg(args.pol1_cfg) or infer_convention_cfg_from_policy_cfg(args.pol2_cfg)
            if conv_cfg is None:
                conv_cfg = {"VERIFIER_TYPE": "legacy-h-group-flat", "CONVENTIONS": ["play"], "R_MIX": None}

        # Metrics do not require reward shaping; pass None so wrapper uses [(0,0,0)]*n_verifiers.
        conv_cfg = dict(conv_cfg)
        if conv_cfg["VERIFIER_TYPE"] != "h-group":
            conv_cfg["R_MIX"] = None

        base_env, has_conv_wrapper, convention_strs = maybe_wrap_env_with_conventions(base_env, conv_cfg)
        args.collect_convention_metrics = bool(has_conv_wrapper)
        args.convention_strs = convention_strs if convention_strs else []
        args.num_verifiers = len(args.convention_strs)
    else:
        args.convention_strs = []
        args.num_verifiers = 0
    return base_env


def _print_results(args, mean, sem, bomb_out_rate, metrics):
    """Print cross-play scores and optional convention statistics.

    Args:
        args: Parsed command options and derived evaluation settings.
        mean: Mean cumulative game score.
        sem: Standard error of the cumulative game scores.
        bomb_out_rate: Fraction of games with zero cumulative reward.
        metrics: Optional aggregate convention statistics.

    Returns:
        None.
    """

    print(f"Cross-play result over {args.num_rollouts} rollouts: {float(mean):.3f} ± {float(sem):.3f}")
    print(f"Bomb-out rate: {float(bomb_out_rate):.4f}")
    if metrics is not None:
        conv_mean = metrics["conv_mean"]   # (num_verifiers, 4)
        conv_sem = metrics["conv_sem"]
        convention_strs = metrics.get("convention_strs") or []
        print("Convention rates (mean ± sem over rollouts):")
        # Indices: [applies_rate, play_rate, broken_rate, action_taken_rate]
        for i, name in enumerate(convention_strs):
            if i < conv_mean.shape[0]:
                m, s = conv_mean[i], conv_sem[i]
                print(
                    f"  {name}: applies_rate={float(m[0]):.3f}±{float(s[0]):.3f}, "
                    f"action_taken_rate={float(m[3]):.3f}±{float(s[3]):.3f}, "
                    f"play_rate={float(m[1]):.3f}±{float(s[1]):.3f}, "
                    f"broken_rate={float(m[2]):.3f}±{float(s[2]):.3f}"
                )
        if conv_mean.shape[0] > 0:
            # Aggregate "All" (mean across verifiers)
            m_all = jnp.mean(conv_mean, axis=0)
            s_all = jnp.sqrt(jnp.sum(conv_sem ** 2, axis=0)) / max(1, conv_mean.shape[0] ** 0.5)
            print(
                "  All: applies_rate={:.3f}±{:.3f}, action_taken_rate={:.3f}±{:.3f}, "
                "play_rate={:.3f}±{:.3f}, broken_rate={:.3f}±{:.3f}".format(
                    float(m_all[0]), float(s_all[0]), float(m_all[3]), float(s_all[3]),
                    float(m_all[1]), float(s_all[1]), float(m_all[2]), float(s_all[2]),
                )
            )


if __name__ == "__main__":
    main()
