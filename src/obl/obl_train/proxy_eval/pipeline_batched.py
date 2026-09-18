"""Batched seed evaluation for the proxy pipeline."""

import os
import numpy as np


def _prepare_batched_models(checkpoint_dir, seed_files, proxy_eval_dir):
    """Load seed parameters and construct the shared evaluation skeleton.

    Args:
        checkpoint_dir: Directory containing checkpoint files and saved configuration.
        seed_files: Ordered seed checkpoint paths.
        proxy_eval_dir: Directory containing package-owned proxy resources.

    Returns:
        Base environment, wrapped environment, verifier count, policy, and parameters.
    """
    from sample_crossplay import RLConvPolicy, maybe_wrap_env_with_conventions
    from jaxmarl.wrappers.baselines import LogWrapper
    from safetensors.flax import load_file as st_load_flax
    from flax.traverse_util import unflatten_dict
    import jaxmarl

    if __package__:
        from .pipeline_config import load_model_config
    else:
        from pipeline_config import load_model_config
    model_cfg = load_model_config(checkpoint_dir, proxy_eval_dir)

    model_cfg["type"] = "rl_conv"
    model_cfg["EVAL_POLICY"] = True
    model_cfg["EVAL_BELIEF_MODEL"] = False
    model_cfg["GREEDY_EVAL"] = True
    if model_cfg.get("OBL"):
        model_cfg["PUBLIC_RNN"] = True
        model_cfg["ACTOR_FF_STREAM"] = True
        model_cfg["CRITIC_FF_STREAM"] = True

    # Use the checkpoint topology for both policy construction and rollouts.
    env_kwargs = model_cfg.get("ENV_KWARGS", {})
    base_env = jaxmarl.make(model_cfg.get("ENV_NAME", "hanabi"), **env_kwargs)

    # Wrap with conventions (null out R_MIX — we only need metrics, not reward shaping)
    model_cfg["R_MIX"] = None
    base_env, has_conv_wrapper, convention_strs = maybe_wrap_env_with_conventions(base_env, model_cfg)
    num_verifiers = len(convention_strs) if convention_strs else 0
    env = LogWrapper(base_env)

    # Build model skeleton (one RLConvPolicy, params will be swapped)
    # Use first seed file just to construct the skeleton
    model_cfg["params_path"] = str(seed_files[0])
    model_cfg["ACTOR_CRITIC_FOLDER"] = False
    pol1_skeleton = RLConvPolicy(
        config_yaml_path=None, env=base_env, eval_mode="greedy",
        params_path=str(seed_files[0]), config_dict=model_cfg,
    )

    # Load all seed params
    seed_params_list = []
    for sf in seed_files:
        flat = st_load_flax(str(sf))
        params = unflatten_dict(flat, sep=",")
        seed_params_list.append(params)
    print(f"  Loaded {len(seed_params_list)} seed params for vmapped eval")

    return base_env, env, num_verifiers, pol1_skeleton, seed_params_list


def _batched_self_play(seed_files, seed_params_list, pol1_skeleton, env, num_verifiers, num_rollouts):
    """Evaluate all seeds in self-play using the initial evaluation key.

    Args:
        seed_files: Ordered seed checkpoint paths.
        seed_params_list: Ordered parameter trees for seed checkpoints.
        pol1_skeleton: Shared policy architecture used with each seed parameter tree.
        env: Evaluation environment.
        num_verifiers: Number of convention metrics exposed by the environment.
        num_rollouts: Number of evaluation rollouts; None preserves command defaults where supported.

    Returns:
        Advanced RNG, per-seed scores, and bomb-out rates.
    """
    import jax
    from sample_crossplay import evaluate_joint_policies_batched

    # Pair every seed with itself before consuming keys for bot cross-play.
    print("  Running self-play (vmapped over seeds)...")
    rng = jax.random.PRNGKey(0)
    rng, _rng = jax.random.split(rng)
    sp_joint_params = [(sp, sp) for sp in seed_params_list]
    sp_scores, sp_bors = evaluate_joint_policies_batched(
        _rng, sp_joint_params, pol1_skeleton, pol1_skeleton, env,
        "greedy", num_verifiers, num_rollouts,
    )
    sp_scores = [float(sp_scores[i]) for i in range(len(seed_files))]
    sp_bors = [float(sp_bors[i]) for i in range(len(seed_files))]
    for i, (sc, bor) in enumerate(zip(sp_scores, sp_bors)):
        print(f"    seed_{i} vs self: score = {sc:.3f}, bor = {bor:.4f}")

    return rng, sp_scores, sp_bors


def _prepare_bot_agent(bot_cfg, bot_cfg_path, base_env, seed_files, build_bot_agent):
    """Prepare the legacy bot arguments and build its agent.

    Args:
        bot_cfg: Parsed bot configuration mapping.
        bot_cfg_path: Package-owned bot configuration path.
        base_env: Environment before logging wrapper construction.
        seed_files: Ordered seed checkpoint paths.
        build_bot_agent: Caller-owned bot-construction callable.

    Returns:
        Bot agent for batched cross-play.
    """
    # Preserve legacy argument setup before delegating checkpoint construction.
    from sample_crossplay import get_agents
    # Create a minimal args namespace for the bot
    class _BotArgs:
        pass
    bot_args = _BotArgs()
    bot_args.num_players = base_env.num_agents
    bot_args.eval_mode = "greedy"
    bot_args.use_jit = 1
    bot_args.preprocessing_features = [1024]
    bot_args.lstm_features = [512]
    bot_args.postprocessing_features = [256]
    bot_args.act_fn = "gelu"
    bot_args.dropout = 0.0
    bot_args.action_dim = int(base_env.action_space(base_env.agents[0]).n)
    # Set pol2 config for bot
    bot_args.pol2_cfg = bot_cfg_path
    bot_args.pol1_cfg = None
    bot_args.pol2_preprocessing_features = None
    bot_args.pol2_lstm_features = None
    bot_args.pol2_postprocessing_features = None
    bot_args.pol2_act_fn = None
    # We only need the bot agent (pol2)
    bot_args.pol1_type = "rl_conv"
    bot_args.pol1_params = str(seed_files[0])
    bot_args.pol1_config_yaml = None

    # Build bot agent directly from config
    return build_bot_agent(bot_cfg, base_env, bot_args.action_dim)


def _batched_bot_evals(rng, seed_files, seed_params_list, pol1_skeleton, base_env, env, num_verifiers, num_rollouts, proxy_eval_dir, bot_configs, build_bot_agent, seed_summaries, seed_bomb_outs):
    """Evaluate each bot in order and update the per-seed summaries.

    Args:
        rng: Current JAX evaluation random key.
        seed_files: Ordered seed checkpoint paths.
        seed_params_list: Ordered parameter trees for seed checkpoints.
        pol1_skeleton: Shared policy architecture used with each seed parameter tree.
        base_env: Environment before logging wrapper construction.
        env: Evaluation environment.
        num_verifiers: Number of convention metrics exposed by the environment.
        num_rollouts: Number of evaluation rollouts; None preserves command defaults where supported.
        proxy_eval_dir: Directory containing package-owned proxy resources.
        bot_configs: Ordered bot names and relative configuration paths.
        build_bot_agent: Caller-owned bot-construction callable.
        seed_summaries: Mutable per-seed score dictionaries.
        seed_bomb_outs: Mutable per-seed bomb-out dictionaries.

    Returns:
        RNG after one split per bot.
    """
    import jax
    from sample_crossplay import evaluate_seeds_vs_bot, load_yaml_dict_resolved

    # Preserve bot order because each evaluation consumes the next random split.
    for bot_name, bot_cfg_rel in bot_configs.items():
        bot_cfg_path = proxy_eval_dir / bot_cfg_rel
        bot_cfg = load_yaml_dict_resolved(str(bot_cfg_path))
        bot_type = bot_cfg.get("type", "rl_bc")

        bot_agent = _prepare_bot_agent(bot_cfg, bot_cfg_path, base_env, seed_files, build_bot_agent)

        print(f"  Running {bot_name} evals (vmapped over {len(seed_files)} seeds)...")
        rng, _rng = jax.random.split(rng)
        scores, bors = evaluate_seeds_vs_bot(
            _rng, seed_params_list, bot_agent, pol1_skeleton, env,
            "greedy", num_verifiers, num_rollouts,
        )
        for i in range(len(seed_files)):
            sc, bor = float(scores[i]), float(bors[i])
            seed_summaries[i][bot_name] = sc
            seed_bomb_outs[i][bot_name] = bor
            print(f"    seed_{i} vs {bot_name}: score = {sc:.3f}, bor = {bor:.4f}")

    return rng


def _batched_inter_seed(rng, seed_files, seed_params_list, pol1_skeleton, env, num_verifiers, num_rollouts):
    """Evaluate distinct seed pairs with the next RNG split.

    Args:
        rng: Current JAX evaluation random key.
        seed_files: Ordered seed checkpoint paths.
        seed_params_list: Ordered parameter trees for seed checkpoints.
        pol1_skeleton: Shared policy architecture used with each seed parameter tree.
        env: Evaluation environment.
        num_verifiers: Number of convention metrics exposed by the environment.
        num_rollouts: Number of evaluation rollouts; None preserves command defaults where supported.

    Returns:
        Inter-seed score mean, sample SEM, and mean bomb-out rate.
    """
    import jax
    from sample_crossplay import evaluate_inter_seed_xp

    # Leave inter-seed aggregates absent when only one checkpoint is available.
    inter_seed_xp_mean = None
    inter_seed_xp_sem = None
    inter_seed_bor_mean = None
    n_seeds = len(seed_files)
    if n_seeds > 1:
        print(f"  Running inter-seed XP ({n_seeds} seeds, {n_seeds*(n_seeds-1)} pairs, vmapped)...")
        rng, _rng = jax.random.split(rng)
        xp_scores, xp_bors, pairs = evaluate_inter_seed_xp(
            _rng, seed_params_list, pol1_skeleton, env,
            "greedy", num_verifiers, num_rollouts,
        )
        xp_scores_list = [float(xp_scores[i]) for i in range(len(pairs))]
        xp_bors_list = [float(xp_bors[i]) for i in range(len(pairs))]
        inter_seed_xp_mean = float(np.mean(xp_scores_list))
        inter_seed_xp_sem = float(np.std(xp_scores_list, ddof=1) / np.sqrt(len(xp_scores_list))) if len(xp_scores_list) > 1 else 0.0
        inter_seed_bor_mean = float(np.mean(xp_bors_list))
        for (i, j), sc in zip(pairs, xp_scores_list):
            print(f"    seed_{i} vs seed_{j}: score = {sc:.3f}")
        print(f"    inter-seed XP: {inter_seed_xp_mean:.3f} ± {inter_seed_xp_sem:.3f}")

    return inter_seed_xp_mean, inter_seed_xp_sem, inter_seed_bor_mean


def run_batched_evals(checkpoint_dir, model_results, seed_files, num_rollouts, gpu, resume, proxy_eval_dir, bot_configs, build_bot_agent):
    """Evaluate all seeds in self-play, against bots, and against other seeds.

    Args:
        checkpoint_dir: Directory containing checkpoint files and saved configuration.
        model_results: Artifact destination retained for compatibility; unused here.
        seed_files: Ordered seed checkpoint paths.
        num_rollouts: Number of evaluation rollouts; None preserves command defaults where supported.
        gpu: CUDA device selection, or None to inherit the environment.
        resume: Resume flag retained for compatibility; unused in this batched path.
        proxy_eval_dir: Directory containing package-owned proxy resources.
        bot_configs: Ordered bot names and relative configuration paths.
        build_bot_agent: Caller-owned bot-construction callable.

    Returns:
        Per-seed scores, bomb-out rates, and inter-seed mean, SEM, and rate.
    """
    import sys as _sys
    _sys.path.insert(0, str(proxy_eval_dir))

    # Preserve legacy dependency initialization before the GPU override.
    from sample_crossplay import (
        RLConvPolicy, Agent as BotAgent,
        evaluate_seeds_vs_bot, evaluate_inter_seed_xp,
        evaluate_joint_policies_batched,
        play_game_parameterized, unwrap_state,
        maybe_wrap_env_with_conventions, load_yaml_dict_resolved, ensure_train_code_on_path,
    )
    from jaxmarl.wrappers.baselines import LogWrapper
    ensure_train_code_on_path()
    from safetensors.flax import load_file as st_load_flax
    from flax.traverse_util import unflatten_dict
    import jax
    import jax.numpy as jnp
    import jaxmarl

    if gpu is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = gpu

    base_env, env, num_verifiers, pol1_skeleton, seed_params_list = _prepare_batched_models(
        checkpoint_dir, seed_files, proxy_eval_dir,
    )

    rng, sp_scores, sp_bors = _batched_self_play(
        seed_files, seed_params_list, pol1_skeleton, env, num_verifiers, num_rollouts,
    )

    # Seed score dictionaries with self-play before adding named bot results.
    seed_summaries = [{"sp": sc} for sc in sp_scores]
    seed_bomb_outs = [{"sp": bor} for bor in sp_bors]

    # Thread the same key through self-play, each bot, then inter-seed play.
    rng = _batched_bot_evals(
        rng, seed_files, seed_params_list, pol1_skeleton, base_env, env,
        num_verifiers, num_rollouts, proxy_eval_dir, bot_configs, build_bot_agent,
        seed_summaries, seed_bomb_outs,
    )

    inter_seed_xp_mean, inter_seed_xp_sem, inter_seed_bor_mean = _batched_inter_seed(
        rng, seed_files, seed_params_list, pol1_skeleton, env, num_verifiers, num_rollouts,
    )

    return seed_summaries, seed_bomb_outs, inter_seed_xp_mean, inter_seed_xp_sem, inter_seed_bor_mean

