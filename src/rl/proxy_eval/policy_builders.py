"""Construct proxy policies from command arguments and policy files."""
import jax.numpy as jnp
from rl.proxy_eval.actor_policy import Agent, ActorLstm, ActorLstmPolicyOut
from rl.proxy_eval.convention_policy import RLConvPolicy
from rl.proxy_eval.policy_config import (
    actor_uses_policy_out, infer_z_required_for_rl_vae,
    load_actor_vars_for_rl, normalize_policy_type, parse_policy_cfg,
)


def get_agents(args, env, action_dim: int):
    """Construct the two policies used by the cross-play command.

    Args:
        args: Parsed command options and derived evaluation settings.
        env: Raw or wrapped Hanabi environment.
        action_dim: Number of available action IDs.

    Returns:
        Two configured policies in command order.
    """

    # Build each player from its configuration while preserving player order.

    agents = []
    for idx in (1, 2):
        pol_cfg, ptype, params_path, pre, lstm, post, act_fn_name, dropout = _policy_settings(args, idx)
        if ptype == "rl_conv":
            policy = _build_convention_policy(args, env, idx, pol_cfg, params_path)
        else:
            policy = _build_actor_policy(args, env, action_dim, idx, pol_cfg, ptype, params_path, pre, lstm, post, act_fn_name, dropout)
        agents.append(policy)
    return agents


def build_actor_module(actor_params, pre, lstm, post, action_dim, dropout, act_fn_name):
    """Construct the actor with the output-head name found in its checkpoint.

    Args:
        actor_params: Actor parameter subtree used to identify its output head.
        pre: Preprocessing layer widths.
        lstm: Recurrent layer widths.
        post: Postprocessing layer widths.
        action_dim: Number of available action IDs.
        dropout: Configured actor dropout rate.
        act_fn_name: Activation function name from the policy configuration.

    Returns:
        Actor network with checkpoint-compatible head naming.
    """

    # Choose module head naming based on checkpoint
    if actor_uses_policy_out(actor_params):
        return ActorLstmPolicyOut(
            preprocessing_features=pre,
            lstm_features=lstm,
            postprocessing_features=post,
            action_dim=action_dim,
            dropout_rate=dropout,
            activation_fn_name=act_fn_name,
        )
    else:
        return ActorLstm(
            preprocessing_features=pre,
            lstm_features=lstm,
            postprocessing_features=post,
            action_dim=action_dim,
            dropout_rate=dropout,
            activation_fn_name=act_fn_name,
        )


def _policy_settings(args, idx):
    """Resolve file-based or command-line settings for one policy.

    Args:
        args: Parsed command options and derived evaluation settings.
        idx: One-based policy option index.

    Returns:
        Policy config, type, checkpoint, layer widths, activation, and dropout.
    """

    # File settings use global defaults; explicit flags apply without a file.
    pol_cfg_path = getattr(args, f"pol{idx}_cfg")
    if pol_cfg_path:
        pol_cfg = parse_policy_cfg(pol_cfg_path)
        ptype = normalize_policy_type(pol_cfg.get("type") or pol_cfg.get("policy_type"))
        params_path = pol_cfg.get("params_path") or pol_cfg.get("params") or pol_cfg.get("checkpoint")

        net = pol_cfg.get("network", pol_cfg)
        pre = net.get("preprocessing_features", args.preprocessing_features)
        lstm = net.get("lstm_features", args.lstm_features)
        post = net.get("postprocessing_features", args.postprocessing_features)
        act_fn_name = net.get("act_fn", args.act_fn)
        dropout = float(net.get("dropout", args.dropout))
    else:
        pol_cfg = None
        pre = getattr(args, f"pol{idx}_preprocessing_features") or args.preprocessing_features
        lstm = getattr(args, f"pol{idx}_lstm_features") or args.lstm_features
        post = getattr(args, f"pol{idx}_postprocessing_features") or args.postprocessing_features

        act_fn_name = getattr(args, f"pol{idx}_act_fn") or args.act_fn
        ptype = getattr(args, f"pol{idx}_type")
        params_path = getattr(args, f"pol{idx}_params")
        dropout = float(args.dropout)

    return pol_cfg, ptype, params_path, pre, lstm, post, act_fn_name, dropout


def _build_convention_policy(args, env, idx, pol_cfg, params_path):
    """Build a convention policy with the command configuration fallbacks.

    Args:
        args: Parsed command options and derived evaluation settings.
        env: Raw or wrapped Hanabi environment.
        idx: One-based policy option index.
        pol_cfg: Optional parsed policy configuration.
        params_path: Optional checkpoint file path.

    Returns:
        Configured convention policy.
    """

    if pol_cfg is not None:
        cfg_yaml = (
            pol_cfg.get("config_yaml_path")
            or pol_cfg.get("train_config_yaml_path")
            or pol_cfg.get("config_yaml")
        )
        cfg_dict = pol_cfg.get("train_config", None)
        # If no explicit config yaml/dict sub-key, the pol_cfg itself is the training config.
        if cfg_dict is None and cfg_yaml is None:
            cfg_dict = pol_cfg
        return (
            RLConvPolicy(
                cfg_yaml,
                env,
                eval_mode=args.eval_mode,
                params_path=params_path,
                config_dict=cfg_dict,
            )
        )
    else:
        cfg_yaml = getattr(args, f"pol{idx}_config_yaml")
        return (RLConvPolicy(cfg_yaml, env, eval_mode=args.eval_mode, params_path=params_path))


def _build_actor_policy(args, env, action_dim, idx, pol_cfg, ptype, params_path, pre, lstm, post, act_fn_name, dropout):
    """Build an actor-only policy from resolved command settings.

    Args:
        args: Parsed command options and derived evaluation settings.
        env: Raw or wrapped Hanabi environment.
        action_dim: Number of available action IDs.
        idx: One-based policy option index.
        pol_cfg: Optional parsed policy configuration.
        ptype: Policy type or supported alias.
        params_path: Optional checkpoint file path.
        pre: Preprocessing layer widths.
        lstm: Recurrent layer widths.
        post: Postprocessing layer widths.
        act_fn_name: Activation function name from the policy configuration.
        dropout: Configured actor dropout rate.

    Returns:
        Configured actor-only policy.
    """

    if params_path is None:
        raise ValueError(f"--pol{idx}_params is required for {ptype}")
    # Choose checkpoint-compatible architecture before attaching a policy latent.
    actor_vars = load_actor_vars_for_rl(params_path)
    actor_params = actor_vars["params"]

    actor_mod = build_actor_module(actor_params, pre, lstm, post, action_dim, dropout, act_fn_name)

    if ptype == "rl_bc":
        z = jnp.zeros((0,), dtype=jnp.float32)
    elif ptype == "rl_vae":
        if pol_cfg is not None and "sampled_z" in pol_cfg:
            z = jnp.array(pol_cfg["sampled_z"], dtype=jnp.float32)
        else:
            z = infer_z_required_for_rl_vae(
                z_npy=(pol_cfg.get("z_npy") if pol_cfg is not None else getattr(args, f"pol{idx}_z_npy")),
                yaml_with_z=(
                    pol_cfg.get("yaml_with_z") if pol_cfg is not None else getattr(args, f"pol{idx}_yaml_with_z")
                ),
            )
    else:
        raise ValueError(f"Unknown policy type: {ptype}")

    return (Agent(actor_mod, actor_vars, z, num_agents=len(env.agents), action_dim=action_dim))
